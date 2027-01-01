// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared whole values and byte-bounded cached expression evaluations kept between scans.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use vortex_array::ArrayRef;

use crate::plan::PlanByPtr;
use crate::plan::PlanRef;

/// Identifies a cached expression evaluation over one plan and contiguous row range.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EvalKey {
    plan: PlanByPtr,
    rows: Range<u64>,
}

struct CachedEval {
    array: ArrayRef,
    bytes: u64,
    /// Whether this entry was hit since it was last queued, for second-chance LRU eviction.
    used: AtomicBool,
}

/// Per-entry metadata and queue overhead charged against `eval_budget` in addition to retained
/// buffer capacity.
const EVAL_ENTRY_OVERHEAD_BYTES: u64 = (size_of::<EvalKey>() + size_of::<CachedEval>()) as u64;

#[derive(Default)]
struct EvalState {
    entries: FxHashMap<EvalKey, CachedEval>,
    queue: VecDeque<EvalKey>,
    bytes: u64,
}

struct Inner {
    /// Whole values (such as dictionary values) shared by `Share` and `Take` plans.
    shared: Mutex<FxHashMap<PlanByPtr, ArrayRef>>,
    /// Byte budget for cached `Eval` outputs; zero disables expression evaluation caching.
    eval_budget: u64,
    eval: RwLock<EvalState>,
}

/// Values kept between the scans that share this cache: whole values (such as dictionary values)
/// and, when configured with a nonzero byte budget, evaluated expression outputs evicted in
/// approximate least-recently-used order.
///
/// Expression cache hits take only a shared read lock and mark the entry used with a relaxed
/// atomic write. Eviction gives marked entries a second chance at the back of the queue without
/// write-locking on hits.
#[derive(Clone)]
pub struct ValueCache(Arc<Inner>);

impl Default for ValueCache {
    fn default() -> Self {
        Self::with_eval_cache_bytes(0)
    }
}

impl ValueCache {
    /// Creates a cache that retains up to `eval_budget` bytes of evaluated expression outputs in
    /// addition to shared whole values. Zero disables expression evaluation caching.
    pub fn with_eval_cache_bytes(eval_budget: u64) -> Self {
        Self(Arc::new(Inner {
            shared: Mutex::default(),
            eval_budget,
            eval: RwLock::default(),
        }))
    }

    /// Returns whether expression evaluation caching is enabled.
    pub(crate) fn eval_cache_enabled(&self) -> bool {
        self.0.eval_budget > 0
    }

    /// Byte budget for cached expression evaluations.
    pub(crate) fn eval_budget(&self) -> u64 {
        self.0.eval_budget
    }

    /// The whole values `plan` produced earlier.
    pub(crate) fn get(&self, plan: &PlanRef) -> Option<ArrayRef> {
        self.0.shared.lock().get(&PlanByPtr(plan.clone())).cloned()
    }

    /// Records the whole values of `plan`, keeping the first when two race.
    pub(crate) fn insert(&self, plan: &PlanRef, values: ArrayRef) -> ArrayRef {
        self.0
            .shared
            .lock()
            .entry(PlanByPtr(plan.clone()))
            .or_insert(values)
            .clone()
    }

    /// Returns a cached expression output covering `rows` of `plan` and the local slice within
    /// that array corresponding to `rows`.
    ///
    /// Probes the whole-domain entry `0..plan.row_count()` first so any sub-range can reuse a
    /// whole-plan evaluation, then falls back to an exact-range match for `rows`.
    pub(crate) fn get_eval(
        &self,
        plan: &PlanRef,
        rows: &Range<u64>,
    ) -> Option<(ArrayRef, Range<usize>)> {
        if !self.eval_cache_enabled() {
            return None;
        }
        let full = 0..plan.row_count();
        let state = self.0.eval.read();
        let full_key = EvalKey {
            plan: PlanByPtr(plan.clone()),
            rows: full.clone(),
        };
        if let Some(entry) = state.entries.get(&full_key) {
            let start = usize::try_from(rows.start).ok()?;
            let end = usize::try_from(rows.end).ok()?;
            mark_used(entry);
            return Some((entry.array.clone(), start..end));
        }
        if *rows != full {
            let range_key = EvalKey {
                plan: PlanByPtr(plan.clone()),
                rows: rows.clone(),
            };
            if let Some(entry) = state.entries.get(&range_key) {
                let len = usize::try_from(rows.end - rows.start).ok()?;
                mark_used(entry);
                return Some((entry.array.clone(), 0..len));
            }
        }
        None
    }

    /// Records the evaluated output of `plan` over `rows` if its retained backing memory fits
    /// within `eval_budget` and matches the expected row count, keeping the first entry when two
    /// scans race.
    pub(crate) fn insert_eval(
        &self,
        plan: &PlanRef,
        rows: Range<u64>,
        values: ArrayRef,
    ) -> ArrayRef {
        let budget = self.0.eval_budget;
        let expected_rows = rows.end.saturating_sub(rows.start);
        if budget == 0 || values.len() as u64 != expected_rows {
            return values;
        }
        let retained = retained_bytes(&values);
        // Bufferless outputs (e.g. Null) carry no decoded payload to amortize.
        if retained == 0 {
            return values;
        }
        let bytes = retained.saturating_add(EVAL_ENTRY_OVERHEAD_BYTES);
        if bytes > budget {
            return values;
        }
        let key = EvalKey {
            plan: PlanByPtr(plan.clone()),
            rows,
        };
        let mut state = self.0.eval.write();
        if let Some(existing) = state.entries.get(&key) {
            mark_used(existing);
            return existing.array.clone();
        }
        state.entries.insert(
            key.clone(),
            CachedEval {
                array: values.clone(),
                bytes,
                used: AtomicBool::new(false),
            },
        );
        state.queue.push_back(key.clone());
        state.bytes = state.bytes.saturating_add(bytes);
        evict(&mut state, budget, &key);
        values
    }
}

/// Returns the total retained backing bytes across all buffers in `array`, using
/// `backing_capacity()` for host buffers so zero-copy slices of large allocations are accounted
/// at their true retained memory footprint.
fn retained_bytes(array: &ArrayRef) -> u64 {
    let mut total = 0u64;
    for node in array.depth_first_traversal() {
        for handle in node.buffer_handles() {
            let bytes = match handle.as_host_opt() {
                Some(host) => host.backing_capacity().max(host.len()),
                None => handle.len(),
            };
            total = total.saturating_add(bytes as u64);
        }
    }
    total
}

fn mark_used(entry: &CachedEval) {
    if !entry.used.load(Ordering::Relaxed) {
        entry.used.store(true, Ordering::Relaxed);
    }
}

/// Evicts entries from `state` until its bytes fit `budget`, never evicting `keep`.
fn evict(state: &mut EvalState, budget: u64, keep: &EvalKey) {
    let mut visits = 2 * state.queue.len();
    while visits > 0 && state.bytes > budget {
        visits -= 1;
        let Some(oldest) = state.queue.pop_front() else {
            break;
        };
        let Some(entry) = state.entries.get(&oldest) else {
            continue;
        };
        if &oldest == keep || entry.used.swap(false, Ordering::Relaxed) {
            state.queue.push_back(oldest);
            continue;
        }
        if let Some(evicted) = state.entries.remove(&oldest) {
            state.bytes = state.bytes.saturating_sub(evicted.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_error::VortexResult;

    use super::ValueCache;
    use crate::plan::PlanRef;
    use crate::plan::RowIdxPlan;

    fn dummy_plan(rows: u64) -> PlanRef {
        RowIdxPlan::new(rows).into_plan()
    }

    fn i32_array(len: i32) -> vortex_array::ArrayRef {
        PrimitiveArray::from_iter(0..len).into_array()
    }

    #[test]
    fn evicts_least_recently_used_past_budget() {
        let a0 = i32_array(64);
        let entry_bytes = super::retained_bytes(&a0) + super::EVAL_ENTRY_OVERHEAD_BYTES;
        let cache = ValueCache::with_eval_cache_bytes(entry_bytes * 2);
        let p0 = dummy_plan(64);
        let p1 = dummy_plan(64);
        let p2 = dummy_plan(64);

        cache.insert_eval(&p0, 0..64, a0);
        cache.insert_eval(&p1, 0..64, i32_array(64));
        // Mark p0 as recently used so p1 is evicted first.
        assert!(cache.get_eval(&p0, &(0..64)).is_some());
        cache.insert_eval(&p2, 0..64, i32_array(64));

        assert!(cache.get_eval(&p1, &(0..64)).is_none());
        assert!(cache.get_eval(&p0, &(0..64)).is_some());
        assert!(cache.get_eval(&p2, &(0..64)).is_some());
    }

    #[test]
    fn bufferless_ranges_do_not_accumulate_in_the_cache() {
        let cache = ValueCache::with_eval_cache_bytes(1024);
        let plan = dummy_plan(128);
        for row in 0..128 {
            let rows = row..row + 1;
            let result = cache.insert_eval(&plan, rows.clone(), NullArray::new(1).into_array());
            assert_eq!(result.len(), 1);
            assert!(cache.get_eval(&plan, &rows).is_none());
        }
        let state = cache.0.eval.read();
        assert!(state.entries.is_empty());
        assert!(state.queue.is_empty());
    }

    #[test]
    fn skips_entries_over_budget_zero_budget_mismatched_len_and_overretained_slices()
    -> VortexResult<()> {
        let arr = i32_array(64);
        let entry_bytes = super::retained_bytes(&arr) + super::EVAL_ENTRY_OVERHEAD_BYTES;
        let p0 = dummy_plan(64);
        let p1 = dummy_plan(128);

        let disabled = ValueCache::default();
        disabled.insert_eval(&p0, 0..64, arr.clone());
        assert!(disabled.get_eval(&p0, &(0..64)).is_none());

        let tight = ValueCache::with_eval_cache_bytes(entry_bytes);
        tight.insert_eval(&p0, 0..64, arr);
        // Exact row-count match (128 rows) that exceeds `entry_bytes` is rejected by budget.
        tight.insert_eval(&p1, 0..128, i32_array(128));
        assert!(tight.get_eval(&p0, &(0..64)).is_some());
        assert!(tight.get_eval(&p1, &(0..128)).is_none());

        // Mismatched row count is rejected even when it fits within budget.
        let p2 = dummy_plan(64);
        let roomy = ValueCache::with_eval_cache_bytes(1 << 20);
        roomy.insert_eval(&p2, 0..64, i32_array(10));
        assert!(roomy.get_eval(&p2, &(0..64)).is_none());

        // A small slice retaining a large backing allocation is accounted by backing capacity.
        let big = i32_array(4096);
        let small_slice = big.slice(0..4)?;
        let p3 = dummy_plan(4);
        tight.insert_eval(&p3, 0..4, small_slice);
        assert!(tight.get_eval(&p3, &(0..4)).is_none());
        Ok(())
    }

    #[test]
    fn range_lookup_serves_subrange_from_whole_and_exact_range() -> VortexResult<()> {
        let cache = ValueCache::with_eval_cache_bytes(1024);
        let whole_plan = dummy_plan(10);
        cache.insert_eval(&whole_plan, 0..10, i32_array(10));
        let (arr, slice) = cache.get_eval(&whole_plan, &(3..7)).expect("whole hit");
        assert_eq!(arr.len(), 10);
        assert_eq!(slice, 3..7);

        let chunked_plan = dummy_plan(10);
        cache.insert_eval(&chunked_plan, 4..8, i32_array(4));
        assert!(cache.get_eval(&chunked_plan, &(0..4)).is_none());
        let (arr, slice) = cache
            .get_eval(&chunked_plan, &(4..8))
            .expect("exact range hit");
        assert_eq!(arr.len(), 4);
        assert_eq!(slice, 0..4);
        assert_eq!(
            arr.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        Ok(())
    }
}
