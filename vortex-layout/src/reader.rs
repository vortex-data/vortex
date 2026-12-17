// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::try_join;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::LayoutReaderContext;
use crate::children::LayoutChildren;
use crate::scan::split_by::SplitBy;
use crate::segment_hints::SegmentHintCollector;
use crate::segment_hints::SegmentHintRefusal;
use crate::segments::SegmentSource;

/// Controls reuse of immutable scan setup. Disable to bind and partition each scan anew.
/// Future pin-scoped preparation (including decode plans) belongs behind this policy.
#[derive(Clone, Copy, Debug)]
pub struct ScanPreparationOptions {
    /// Reuse bound expressions, structural partitions and inline resident preparation.
    pub enabled: bool,
}

impl Default for ScanPreparationOptions {
    fn default() -> Self {
        Self { enabled: true }
    }
}

impl vortex_session::SessionVar for ScanPreparationOptions {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Shared handle to a stateful layout reader.
pub type LayoutReaderRef = Arc<dyn LayoutReader>;

/// A row range used when registering natural scan splits.
///
/// Row range is relative to the reader that receives it. Offset is the offset
/// that the local row range needs to be shifted by to get the global row range.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SplitRange {
    row_offset: u64,
    row_range: Range<u64>,
}

impl SplitRange {
    /// Constructs a split range, returning an error if the local row range is invalid.
    pub fn try_new(row_offset: u64, row_range: Range<u64>) -> VortexResult<Self> {
        if row_range.start > row_range.end {
            vortex_bail!("Invalid split range {:?}", row_range);
        }

        Ok(Self {
            row_offset,
            row_range,
        })
    }

    /// Constructs a split range for the root layout.
    pub fn root(row_range: Range<u64>) -> VortexResult<Self> {
        Self::try_new(0, row_range)
    }

    /// The root-layout row offset of this reader's local row zero.
    pub fn row_offset(&self) -> u64 {
        self.row_offset
    }

    /// The local row range within this reader.
    pub fn row_range(&self) -> &Range<u64> {
        &self.row_range
    }

    /// The length of the local row range.
    pub fn len(&self) -> u64 {
        self.row_range.end - self.row_range.start
    }

    /// Returns `true` if the local row range is empty.
    pub fn is_empty(&self) -> bool {
        self.row_range.is_empty()
    }

    /// Returns the equivalent row range in the root layout's coordinate space.
    pub fn root_row_range(&self) -> Range<u64> {
        self.row_offset + self.row_range.start..self.row_offset + self.row_range.end
    }

    /// Returns an error if the local row range is outside the given row count.
    pub fn check_bounds(&self, row_count: u64) -> VortexResult<()> {
        if self.row_range.end > row_count {
            vortex_bail!(
                "Split range {:?} is out of bounds for row count {}",
                self.row_range,
                row_count
            );
        }

        Ok(())
    }
}

/// What a [`RowSplits`] collector is asked to gather.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryMode {
    /// Boundary positions only; readers skip classifying soft boundaries.
    #[default]
    PositionsOnly,
    /// Boundary positions plus soft marks (see [`RowSplits::mark_soft`]).
    WithSoftMarks,
}

/// A collection of root-coordinate row split points.
///
/// Boundaries arrive as non-descending runs, one per layout subtree walked; a descending push
/// starts a new run. A run that exactly repeats the previous surviving run — common when sibling
/// columns share chunk boundaries — is dropped as it completes, and the final sort is skipped
/// when only a single run survives (the boundaries are then already ascending).
///
/// A boundary can also be marked soft: one that only some of a struct's fields have. A split there
/// lets the fields that chunk across it decode the same chunk in two splits, so the scan may merge
/// it away (see [`crate::scan::split_by::SplitBy::LayoutSubSplitting`]).
///
/// A boundary can also be pinned: one a reader chose to spread work across splits, such as the
/// grid of a list layout. A pinned boundary is never soft, so the scan never merges it away.
pub struct RowSplits {
    splits: Vec<u64>,
    /// Start index of the run currently being appended.
    run_start: usize,
    /// Start index of the surviving run immediately before `run_start`.
    prev_run_start: usize,
    /// Boundaries marked soft, unsorted and possibly repeated.
    soft: Vec<u64>,
    /// Boundaries marked pinned, unsorted and possibly repeated.
    pinned: Vec<u64>,
    mode: BoundaryMode,
    budget: Option<Arc<Mutex<SplitBudget>>>,
    reserved: usize,
}

struct SplitBudget {
    limit: usize,
    reserved: usize,
    exceeded: bool,
}

impl Drop for RowSplits {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.lock().reserved -= self.reserved;
        }
    }
}

impl RowSplits {
    /// Add a row boundary to the split set.
    pub fn push(&mut self, row: u64) {
        if let Some(&last) = self.splits.last()
            && row < last
        {
            self.close_run();
        }
        if self.budget.is_none() {
            self.splits.push(row);
        } else {
            self.reserve(1);
            if !self.budget_exceeded() {
                self.splits.push(row);
            }
        }
    }

    /// Close the current run: drop it if it exactly repeats the previous surviving run,
    /// otherwise keep it and start a new run.
    fn close_run(&mut self) {
        if !self.drop_repeated_run() {
            self.prev_run_start = self.run_start;
            self.run_start = self.splits.len();
        }
    }

    /// Drop the current run if it exactly repeats the run before it. Repeated runs contribute
    /// nothing to the sorted-deduped boundary set.
    fn drop_repeated_run(&mut self) -> bool {
        if self.run_start > 0
            && self.splits[self.prev_run_start..self.run_start] == self.splits[self.run_start..]
        {
            self.splits.truncate(self.run_start);
            return true;
        }
        false
    }

    /// Extend with a batch of non-descending row boundaries.
    ///
    /// Only the first element is checked for a descent against the current run, so the caller
    /// must ensure the batch itself is non-descending.
    pub fn extend_ascending(&mut self, rows: impl IntoIterator<Item = u64>) {
        let mut rows = rows.into_iter();
        let Some(first) = rows.next() else {
            return;
        };
        self.push(first);
        if self.budget.is_some() {
            for row in rows {
                self.push(row);
                if self.budget_exceeded() {
                    break;
                }
            }
        } else {
            self.splits.extend(rows);
        }
        debug_assert!(
            self.splits[self.run_start..].is_sorted(),
            "extend_ascending batch must be non-descending"
        );
    }

    /// Reserve space for additional row boundaries.
    pub fn reserve(&mut self, additional: usize) {
        let Some(budget) = &self.budget else {
            self.splits.reserve(additional);
            return;
        };
        let mut budget = budget.lock();
        if budget.exceeded {
            return;
        }
        let Some(required) = self.splits.len().checked_add(additional) else {
            budget.exceeded = true;
            return;
        };
        let growth = required.saturating_sub(self.reserved);
        if growth > budget.limit - budget.reserved
            || required > isize::MAX as usize / size_of::<u64>()
        {
            budget.exceeded = true;
            return;
        }
        if growth != 0 {
            // Account requested vector capacity, excluding allocator rounding/bookkeeping.
            // Grow geometrically, clamped to the shared remaining budget, then request
            // that exact capacity so Vec cannot choose an uncapped growth factor.
            let growth = growth
                .max(self.reserved)
                .min(budget.limit - budget.reserved)
                .min(isize::MAX as usize / size_of::<u64>() - self.reserved);
            self.splits
                .reserve_exact(self.reserved + growth - self.splits.len());
            self.reserved += growth;
            budget.reserved += growth;
        }
    }

    /// The collection mode requested by the consumer.
    pub fn mode(&self) -> BoundaryMode {
        self.mode
    }

    /// An empty collector with the given capacity that inherits `self`'s mode.
    pub(crate) fn new_like(&self, capacity: usize) -> Self {
        let mut child = Self::new_capacity_with_mode(
            if self.budget.is_some() { 0 } else { capacity },
            self.mode,
        );
        child.budget = self.budget.clone();
        child
    }

    /// Create a new RowSplits with preallocated "capacity" and the given mode.
    pub(crate) fn new_capacity_with_mode(capacity: usize, mode: BoundaryMode) -> Self {
        let mut child = Self::new_capacity(capacity);
        child.mode = mode;
        child
    }

    /// Mark boundaries soft: ones that only some fields of a struct have. They must also be
    /// pushed.
    pub fn mark_soft(&mut self, rows: impl IntoIterator<Item = u64>) {
        if self.mode == BoundaryMode::WithSoftMarks {
            self.soft.extend(rows);
        }
    }

    /// Pin boundaries: ones a reader chose to spread work across splits. They must also be
    /// pushed. A pinned boundary is never soft, even where only some fields of a struct have it.
    pub(crate) fn mark_pinned(&mut self, rows: impl IntoIterator<Item = u64>) {
        if self.mode == BoundaryMode::WithSoftMarks {
            self.pinned.extend(rows);
        }
    }

    /// Create a new RowSplits with preallocated "capacity"
    pub(crate) fn new_capacity(capacity: usize) -> Self {
        Self {
            splits: Vec::with_capacity(capacity),
            run_start: 0,
            prev_run_start: 0,
            soft: Vec::new(),
            pinned: Vec::new(),
            mode: BoundaryMode::PositionsOnly,
            budget: None,
            reserved: 0,
        }
    }

    pub(crate) fn bounded(limit: usize) -> Self {
        Self {
            budget: Some(Arc::new(Mutex::new(SplitBudget {
                limit,
                reserved: 0,
                exceeded: false,
            }))),
            soft: Vec::new(),
            pinned: Vec::new(),
            mode: BoundaryMode::PositionsOnly,
            splits: Vec::new(),
            run_start: 0,
            prev_run_start: 0,
            reserved: 0,
        }
    }

    /// Create a temporary collector sharing this walk's boundary reservation budget.
    /// Layout readers allocating intermediate boundary vectors must use this method.
    pub fn child(&self) -> Self {
        let mut child = Self::new_capacity(if self.budget.is_some() { 0 } else { 128 });
        child.budget = self.budget.clone();
        child
    }

    /// Whether this walk has refused an allocation. Sticky across all child collectors.
    pub fn budget_exceeded(&self) -> bool {
        self.budget
            .as_ref()
            .is_some_and(|budget| budget.lock().exceeded)
    }

    /// The sorted, deduplicated boundaries, and the sorted soft ones among them. A pinned
    /// boundary is never soft.
    pub(crate) fn into_sorted_deduped_with_soft(self) -> (Vec<u64>, Vec<u64>) {
        let (boundaries, mut soft, pinned) = self.into_sorted_deduped_with_marks();
        soft.retain(|row| pinned.binary_search(row).is_err());
        (boundaries, soft)
    }

    /// The sorted, deduplicated boundaries, and the sorted soft and pinned ones among them. A
    /// boundary can be in both sets; the pinned mark takes precedence.
    pub(crate) fn into_sorted_deduped_with_marks(mut self) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let mut soft = std::mem::take(&mut self.soft);
        soft.sort_unstable();
        soft.dedup();

        let mut pinned = std::mem::take(&mut self.pinned);
        pinned.sort_unstable();
        pinned.dedup();

        (self.into_sorted_deduped(), soft, pinned)
    }

    pub(crate) fn sorted_deduped(&mut self) -> &[u64] {
        let final_run_dropped = self.drop_repeated_run();
        // Surviving runs always have a descent between them, so the boundaries are ascending
        // iff a single run survived: no run before the final one (`prev_run_start == 0`) and
        // the final one either is the first (`run_start == 0`) or was dropped.
        let sorted = self.prev_run_start == 0 && (self.run_start == 0 || final_run_dropped);
        if !sorted {
            self.splits.sort_unstable();
        }
        self.splits.dedup();
        if let Some(budget) = &self.budget {
            self.splits.shrink_to_fit();
            budget.lock().reserved -= self.reserved - self.splits.len();
            self.reserved = self.splits.len();
        }
        self.run_start = 0;
        self.prev_run_start = 0;
        &self.splits
    }

    pub(crate) fn into_sorted_deduped(mut self) -> Vec<u64> {
        self.sorted_deduped();
        std::mem::take(&mut self.splits)
    }
}

/// Stateful reader for a [`crate::Layout`].
///
/// A reader owns or references any state needed to evaluate many scan operations over the same
/// layout, such as child readers, decoded metadata, or segment caches. Scan planning calls
/// [`register_splits`](Self::register_splits); execution calls pruning, filter, and projection
/// evaluation for each selected row range.
pub trait LayoutReader: 'static + Send + Sync {
    /// Observe why a scan cannot carry specialized request metadata. Diagnostics only.
    fn scan_metadata_declined(&self, _reason: &str) {}

    /// Consumer-specific immutable metadata for a plain projection over complete natural splits.
    /// The default reader has no specialized execution path.
    fn scan_metadata(
        &self,
        _projection: &BoundExpression,
        _range: &Range<u64>,
        _batching: SplitBy,
    ) -> Option<Arc<dyn Any + Send + Sync>> {
        None
    }

    /// Whether synchronous scan preparation may run on the polling thread. Resident sources
    /// opt in; asynchronous split futures retain their usual scheduling and cancellation.
    fn is_resident(&self) -> bool {
        false
    }

    /// Returns the name of the layout reader for debugging.
    fn name(&self) -> &Arc<str>;

    /// Returns this reader as [`Any`] for downcasting by specialized wrappers.
    fn as_any(&self) -> &dyn Any;

    /// Returns the un-projected dtype of the layout reader.
    fn dtype(&self) -> &DType;

    /// Returns the number of rows in the layout.
    fn row_count(&self) -> u64;

    /// Returns whether whole-file statistics reject the expression.
    ///
    /// Scan execution uses this result separately from split statistics.
    fn can_prune_file(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(false)
    }

    /// Returns a statistics mask for a split, without whole-file statistics.
    ///
    /// Readers with whole-file statistics must override this method to evaluate only split statistics.
    fn split_pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.pruning_evaluation(row_range, expr, mask)
    }

    /// Returns whether split rejection for this expression comes from statistics.
    ///
    /// Readers that evaluate a predicate during split pruning must return `false` for that expression.
    fn split_pruning_is_statistics(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(true)
    }

    /// Register natural split boundaries for this reader.
    ///
    /// `field_mask` contains the projected and filtered field paths needed by the scan.
    /// Implementations should add root-coordinate split boundaries to `splits`, constrained to
    /// `split_range`.
    // TODO(ngates): this is a temporary API until we make layout readers stream based.
    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()>;

    /// Register advisory encoded segments using metadata only.
    ///
    /// File callers should use `VortexFile::segment_hints`, which owns root admission. Direct
    /// callers must validate masks and row bounds, consume a collector visit, check the root
    /// layout's `dyn_supports_segment_hints`, and reserve its immediate child slots before
    /// constructing the root reader. Implementations must consume a visit before each child
    /// and use [`LazyReaderChildren::get_for_segment_hints`] to admit its deserialization and
    /// reader construction; calling `get` directly can bypass these bounds.
    ///
    /// Segment granularity may include rows outside the requested interval. No predicate is
    /// evaluated, no segment IO is initiated, and unsupported readers refuse the whole plan.
    fn register_segment_hints(
        &self,
        _field_mask: &[FieldMask],
        _split_range: &SplitRange,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<()> {
        hints.refuse(SegmentHintRefusal::UnsupportedLayout)
    }

    /// Returns a mask where all false values are proven to be false in the given expression.
    ///
    /// The returned mask **does not** need to have been intersected with the input mask.
    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture>;

    /// Evaluate a static conjunction as one filter request, bypassing per-conjunct pruning
    /// and selectivity ordering. Device readers can thereby publish one final mask per split.
    /// Dynamic predicates retain the ordinary per-conjunct update protocol.
    fn evaluate_filter_together(&self) -> bool {
        false
    }

    /// Refines the given mask, returning a mask equal in length to the input mask.
    ///
    /// It is recommended to defer awaiting the input mask for as long as possible (ideally, after
    /// all I/O is complete). This allows other conjuncts the opportunity to refine the mask as much
    /// as possible before it is used.
    ///
    /// ## Post-conditions
    ///
    /// The returned mask **MUST** have been intersected with the input mask.
    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture>;

    /// Evaluates an expression against an array.
    ///
    /// It is recommended to defer awaiting the input mask for as long as possible (ideally, after
    /// all I/O is complete). This allows other conjuncts the opportunity to refine the mask as much
    /// as possible before it is used.
    ///
    /// ## Post-conditions
    ///
    /// The returned array **MUST** have length equal to the true count of the input mask.
    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture>;
}

/// Future resolving to a projected Vortex array.
pub type ArrayFuture = BoxFuture<'static, VortexResult<ArrayRef>>;

/// Helpers for futures that resolve to arrays.
pub trait ArrayFutureExt {
    /// Apply a row mask to the resolved array.
    fn masked(self, mask: MaskFuture) -> Self;
}

impl ArrayFutureExt for ArrayFuture {
    /// Returns a new `ArrayFuture` that masks the output with a mask
    fn masked(self, mask: MaskFuture) -> Self {
        Box::pin(async move {
            let (array, mask) = try_join!(self, mask)?;
            array.mask(mask.into_array())
        })
    }
}

/// Per-child metadata for [`LazyReaderChildren`].
enum ChildMeta {
    /// Every child shares one dtype and one debug name (e.g. chunked layouts), avoiding a
    /// clone per child at construction.
    Uniform { dtype: DType, name: Arc<str> },
    /// Distinct dtype and name per child.
    PerChild {
        dtypes: Vec<DType>,
        names: Vec<Arc<str>>,
    },
}

/// Lazily constructs and caches child readers while preserving reader context.
pub struct LazyReaderChildren {
    children: Arc<dyn LayoutChildren>,
    meta: ChildMeta,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
    ctx: LayoutReaderContext,
    // TODO(ngates): we may want a hash map of some sort here?
    cache: Vec<OnceCell<LayoutReaderRef>>,
}

impl LazyReaderChildren {
    /// Create a lazy child-reader cache.
    ///
    /// `dtypes` and `names` must be aligned with the child indices exposed by `children`.
    pub fn new(
        children: Arc<dyn LayoutChildren>,
        dtypes: Vec<DType>,
        names: Vec<Arc<str>>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        Self::with_meta(
            children,
            ChildMeta::PerChild { dtypes, names },
            segment_source,
            session,
            ctx,
        )
    }

    /// Create a lazy child-reader cache where every child shares `dtype` and `name`.
    pub fn new_uniform(
        children: Arc<dyn LayoutChildren>,
        dtype: DType,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        Self::with_meta(
            children,
            ChildMeta::Uniform { dtype, name },
            segment_source,
            session,
            ctx,
        )
    }

    fn with_meta(
        children: Arc<dyn LayoutChildren>,
        meta: ChildMeta,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        let nchildren = children.nchildren();
        let cache = (0..nchildren).map(|_| OnceCell::new()).collect();
        Self {
            children,
            meta,
            segment_source,
            session,
            ctx,
            cache,
        }
    }

    /// Return a child for hint planning. Before materializing it, admit its encoding and child
    /// slots; then check instance capability before constructing its reader. The caller must
    /// consume its visit allowance first.
    pub fn get_for_segment_hints(
        &self,
        idx: usize,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<&LayoutReaderRef> {
        if idx >= self.cache.len() {
            vortex_bail!("Child hint index out of bounds: {idx}");
        }
        if !self.children.child_supports_segment_hints(idx) {
            hints.refuse(SegmentHintRefusal::UnsupportedLayout)?;
        }
        match self.children.child_nchildren(idx) {
            Some(count) => hints.reserve_child_slots(count)?,
            None => hints.refuse(SegmentHintRefusal::UnsupportedLayout)?,
        }
        let dtype = match &self.meta {
            ChildMeta::Uniform { dtype, .. } => dtype,
            ChildMeta::PerChild { dtypes, .. } => &dtypes[idx],
        };
        // The encoding guard permits bounded deserialization, but instance metadata can still
        // select an eager reader fallback (for example, Zoned with an unknown aggregate).
        let child = self.children.child(idx, dtype)?;
        if !child.dyn_supports_segment_hints() {
            hints.refuse(SegmentHintRefusal::UnsupportedLayout)?;
        }
        self.cache[idx].get_or_try_init(|| {
            let name = match &self.meta {
                ChildMeta::Uniform { name, .. } => name,
                ChildMeta::PerChild { names, .. } => &names[idx],
            };
            child.new_reader(
                Arc::clone(name),
                Arc::clone(&self.segment_source),
                &self.session,
                &self.ctx,
            )
        })
    }

    /// Return the child reader at `idx`, constructing it on first access.
    pub fn get(&self, idx: usize) -> VortexResult<&LayoutReaderRef> {
        if idx >= self.cache.len() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.cache.len());
        }

        self.cache[idx].get_or_try_init(|| {
            let (dtype, name) = match &self.meta {
                ChildMeta::Uniform { dtype, name } => (dtype, name),
                ChildMeta::PerChild { dtypes, names } => (&dtypes[idx], &names[idx]),
            };
            let child = self.children.child(idx, dtype)?;
            child.new_reader(
                Arc::clone(name),
                Arc::clone(&self.segment_source),
                &self.session,
                &self.ctx,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::RowSplits;

    /// The result must always equal the plain sort+dedup of every pushed value, regardless of
    /// how pushes group into runs or which runs get dropped early.
    #[rstest]
    // Identical runs collapse (aligned columns).
    #[case(vec![vec![0, 5, 10], vec![0, 5, 10], vec![0, 5, 10]])]
    // Misaligned runs merge through the sort fallback.
    #[case(vec![vec![0, 5, 10], vec![0, 3, 10]])]
    // A run that is a strict prefix of its predecessor is not dropped.
    #[case(vec![vec![0, 5, 10], vec![0, 5]])]
    // A run extending its predecessor survives.
    #[case(vec![vec![10, 20, 30], vec![10, 20, 30, 40]])]
    // Repeated runs after a distinct run still collapse.
    #[case(vec![vec![0, 5], vec![0, 3, 5], vec![0, 3, 5]])]
    // Identical runs re-diverging.
    #[case(vec![vec![0, 5], vec![0, 5], vec![0, 3]])]
    // Single-element descending runs.
    #[case(vec![vec![5], vec![3], vec![1]])]
    // Adjacent duplicates within a run.
    #[case(vec![vec![0, 5, 5, 10]])]
    // Single run stays untouched.
    #[case(vec![vec![0, 5, 10]])]
    // No pushes at all.
    #[case(vec![])]
    fn into_sorted_deduped_matches_model(#[case] runs: Vec<Vec<u64>>) {
        let mut splits = RowSplits::new_capacity(16);
        let mut model = Vec::new();
        for run in &runs {
            for &row in run {
                splits.push(row);
                model.push(row);
            }
        }
        model.sort_unstable();
        model.dedup();
        assert_eq!(splits.into_sorted_deduped(), model);
    }
    #[test]
    fn bounded_raw_cap_and_huge_reserve() {
        let mut splits = RowSplits::bounded(3);
        splits.extend_ascending([0, 0, 0]);
        assert!(!splits.budget_exceeded());
        splits.push(0);
        assert!(splits.budget_exceeded());
        assert_eq!(splits.splits.len(), 3);
        let mut huge = RowSplits::bounded(2);
        huge.reserve(usize::MAX);
        assert!(huge.budget_exceeded());
        assert_eq!(huge.splits.capacity(), 0);
    }

    #[test]
    fn bounded_children_reserve_release_and_sticky_refusal() {
        let mut root = RowSplits::bounded(4);
        root.push(0);
        {
            let mut child = root.child();
            child.extend_ascending([1, 2]);
            assert_eq!(root.budget.as_ref().unwrap().lock().reserved, 3);
        }
        assert_eq!(root.budget.as_ref().unwrap().lock().reserved, 1);
        root.extend_ascending([1, 2, 3]);
        assert!(!root.budget_exceeded());
        let mut child = root.child();
        child.push(9);
        assert!(root.budget_exceeded());
        drop(child);
        assert!(root.budget_exceeded());
        assert_eq!(root.splits.len(), 4);
    }

    #[test]
    fn bounded_sort_releases_reservations() {
        let mut root = RowSplits::bounded(8);
        root.extend_ascending([0, 0, 2, 2]);
        assert_eq!(root.sorted_deduped(), [0, 2]);
        assert_eq!(root.budget.as_ref().unwrap().lock().reserved, 2);
        let mut child = root.child();
        child.extend_ascending([3, 4, 5, 6, 7, 8]);
        assert!(!root.budget_exceeded());
    }
}
