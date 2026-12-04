// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-compression-site statistics cache and the [`ArrayAndStats`] bundle.

use std::any::Any;
use std::any::TypeId;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Bool;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::VarBinView;
use vortex_error::VortexExpect;

use super::BoolStats;
use super::DecimalStats;
use super::FloatStats;
use super::GenerateStatsOptions;
use super::IntegerStats;
use super::StringStats;
use crate::compressor::TrialOutput;
use crate::compressor::TrialOutputs;
use crate::scheme::SchemeId;
use crate::trace;

/// A single cache entry: a concrete [`TypeId`] paired with a type-erased value.
type StatsEntry = (TypeId, Arc<dyn Any + Send + Sync>);

/// Cache for compression statistics, keyed by concrete type.
///
/// The cache is interior-mutable: entries can be inserted through a shared [`StatsCache`]
/// borrow. Values are stored as [`Arc<dyn Any + Send + Sync>`] so that cached entries can be
/// cloned out of the lock cheaply and handed back to callers as [`Arc<T>`].
#[derive(Clone)]
struct StatsCache {
    // TODO(connor): We could further optimize this with a `SmallVec` here.
    /// The cache entries, keyed by [`TypeId`].
    ///
    /// The total number of statistics types in this stats should be relatively small, so we use a
    /// vector instead of a hash map.
    entries: Arc<Mutex<Vec<StatsEntry>>>,
}

impl StatsCache {
    /// Creates a new empty cache.
    fn new() -> Self {
        Self {
            entries: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns a cached value, computing it outside the lock on a miss.
    ///
    /// Concurrent or re-entrant misses for the same type may each invoke `f`; the first
    /// published value is retained and returned.
    fn get_or_insert_with<T: Send + Sync + 'static>(&self, f: impl FnOnce() -> T) -> Arc<T> {
        match self.get_or_try_insert_with::<T, std::convert::Infallible>(|| Ok(f())) {
            Ok(arc) => arc,
            Err(never) => match never {},
        }
    }

    /// Fallible variant of [`Self::get_or_insert_with`]; errors are propagated without caching.
    fn get_or_try_insert_with<T: Send + Sync + 'static, E>(
        &self,
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        if let Some(existing) = self.get::<T>() {
            return Ok(existing);
        }

        // Compute outside the lock so `f` may re-enter the cache to derive dependent stats.
        let new_arc: Arc<T> = {
            let _span = trace::generate_stats_span(std::any::type_name::<T>()).entered();
            Arc::new(f()?)
        };

        let type_id = TypeId::of::<T>();
        let mut guard = self.entries.lock();
        if let Some(pos) = guard.iter().position(|(id, _)| *id == type_id) {
            return Ok(Arc::clone(&guard[pos].1)
                .downcast::<T>()
                .ok()
                .vortex_expect("we just checked the TypeID"));
        }

        guard.push((type_id, Arc::clone(&new_arc) as Arc<dyn Any + Send + Sync>));
        Ok(new_arc)
    }

    /// Returns a cached value when one exists.
    fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        let type_id = TypeId::of::<T>();
        let guard = self.entries.lock();
        let position = guard.iter().position(|(id, _)| *id == type_id)?;
        Some(
            Arc::clone(&guard[position].1)
                .downcast::<T>()
                .ok()
                .vortex_expect("we just checked the TypeID"),
        )
    }
}

/// An array bundled with its lazily-computed statistics cache.
///
/// The cache is guaranteed to correspond to the array. When a scheme creates a derived array (e.g.
/// FoR bias subtraction), it must create a new [`ArrayAndStats`] so that stale stats from the
/// original array are not reused.
///
/// Built-in stats are accessed via typed methods ([`integer_stats`], [`float_stats`],
/// [`decimal_stats`], [`varbinview_stats`]) which generate stats lazily on first access using the stored
/// [`GenerateStatsOptions`].
///
/// Extension schemes can use [`get_or_insert_with`] for custom stats types.
///
/// Clones share the stats cache, so stats generated through one are visible through the others.
///
/// [`integer_stats`]: ArrayAndStats::integer_stats
/// [`float_stats`]: ArrayAndStats::float_stats
/// [`decimal_stats`]: ArrayAndStats::decimal_stats
/// [`varbinview_stats`]: ArrayAndStats::varbinview_stats
/// [`get_or_insert_with`]: ArrayAndStats::get_or_insert_with
#[derive(Clone)]
pub struct ArrayAndStats {
    /// The array. This is always in canonical form.
    array: ArrayRef,
    /// The stats cache.
    cache: StatsCache,
    /// The stats generation options.
    opts: GenerateStatsOptions,
}

impl ArrayAndStats {
    /// Creates a new bundle with the given stats generation options.
    ///
    /// Stats are generated lazily on first access via the typed accessor methods.
    ///
    /// # Panics
    ///
    /// Panics if the array is not canonical.
    pub fn new(array: ArrayRef, opts: GenerateStatsOptions) -> Self {
        assert!(
            array.is_canonical(),
            "ArrayAndStats should only be created with canonical arrays"
        );

        Self {
            array,
            cache: StatsCache::new(),
            opts,
        }
    }

    /// Returns a reference to the array.
    pub fn array(&self) -> &ArrayRef {
        &self.array
    }

    /// Returns the array as an [`ArrayView<Primitive>`].
    ///
    /// # Panics
    ///
    /// Panics if the array is not a primitive array.
    pub fn array_as_primitive(&self) -> ArrayView<'_, Primitive> {
        self.array
            .as_opt::<Primitive>()
            .vortex_expect("the array is guaranteed to already be canonical by construction")
    }

    /// Returns the array as an [`ArrayView<Decimal>`].
    ///
    /// # Panics
    ///
    /// Panics if the array is not a decimal array.
    pub fn array_as_decimal(&self) -> ArrayView<'_, Decimal> {
        self.array
            .as_opt::<Decimal>()
            .vortex_expect("the array is guaranteed to already be canonical by construction")
    }

    /// Returns the array as an [`ArrayView<VarBinView>`].
    ///
    /// # Panics
    ///
    /// Panics if the array is not a varbinview array.
    pub fn array_as_varbinview(&self) -> ArrayView<'_, VarBinView> {
        self.array
            .as_opt::<VarBinView>()
            .vortex_expect("the array is guaranteed to already be canonical by construction")
    }

    /// Consumes the bundle and returns the array.
    pub fn into_array(self) -> ArrayRef {
        self.array
    }

    /// Returns the options stats are generated with.
    pub(crate) fn stats_options(&self) -> GenerateStatsOptions {
        self.opts
    }

    /// Returns the length of the array.
    pub fn array_len(&self) -> usize {
        self.array.len()
    }

    /// Returns bool stats, generating them lazily on first access.
    pub fn bool_stats(&self, ctx: &mut ExecutionCtx) -> Arc<BoolStats> {
        let array = self.array.clone();
        self.cache.get_or_insert_with::<BoolStats>(|| {
            let bool_array = array
                .as_opt::<Bool>()
                .vortex_expect("the array is guaranteed to already be canonical by construction")
                .into_owned();
            BoolStats::generate(&bool_array, ctx).vortex_expect("BoolStats shouldn't fail")
        })
    }

    /// Returns integer stats, generating them lazily on first access.
    pub fn integer_stats(&self, ctx: &mut ExecutionCtx) -> Arc<IntegerStats> {
        let array = self.array.clone();
        let opts = self.opts;
        self.cache.get_or_insert_with::<IntegerStats>(|| {
            let primitive = array
                .as_opt::<Primitive>()
                .vortex_expect("the array is guaranteed to already be canonical by construction")
                .into_owned();
            IntegerStats::generate_opts(&primitive, opts, ctx)
        })
    }

    /// Returns float stats, generating them lazily on first access.
    pub fn float_stats(&self, ctx: &mut ExecutionCtx) -> Arc<FloatStats> {
        let array = self.array.clone();
        let opts = self.opts;
        self.cache.get_or_insert_with::<FloatStats>(|| {
            let primitive = array
                .as_opt::<Primitive>()
                .vortex_expect("the array is guaranteed to already be canonical by construction")
                .into_owned();
            FloatStats::generate_opts(&primitive, opts, ctx)
        })
    }

    /// Returns decimal stats, generating them lazily on first access.
    pub fn decimal_stats(&self, ctx: &mut ExecutionCtx) -> Arc<DecimalStats> {
        let array = self.array.clone();
        let opts = self.opts;
        self.cache.get_or_insert_with::<DecimalStats>(|| {
            let decimal = array
                .as_opt::<Decimal>()
                .vortex_expect("the array is guaranteed to already be canonical by construction")
                .into_owned();
            DecimalStats::generate_opts(&decimal, opts, ctx)
        })
    }

    /// Returns varbinview stats, generating them lazily on first access.
    pub fn varbinview_stats(&self, ctx: &mut ExecutionCtx) -> Arc<StringStats> {
        let array = self.array.clone();
        let opts = self.opts;
        self.cache.get_or_insert_with::<StringStats>(|| {
            let varbinview = array
                .as_opt::<VarBinView>()
                .vortex_expect("the array is guaranteed to already be canonical by construction")
                .into_owned();
            StringStats::generate_opts(&varbinview, opts, ctx)
        })
    }

    /// Returns a cached custom stats value for extension schemes, computing it with `f` on a miss.
    ///
    /// Computed outside the cache lock so `f` may re-enter the cache; concurrent or re-entrant
    /// misses for the same type may each run `f`, with the first published value retained.
    pub fn get_or_insert_with<T: Send + Sync + 'static>(&self, f: impl FnOnce() -> T) -> Arc<T> {
        self.cache.get_or_insert_with::<T>(f)
    }

    /// Fallible variant of [`Self::get_or_insert_with`]; errors are propagated without caching.
    ///
    /// # Errors
    ///
    /// Returns whatever error `f` produces on a cache miss.
    pub fn get_or_try_insert_with<T: Send + Sync + 'static, E>(
        &self,
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        self.cache.get_or_try_insert_with::<T, E>(f)
    }

    /// Returns a custom cached value when one exists.
    pub(crate) fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.cache.get::<T>()
    }

    /// Inserts a [`TrialOutput`] into the per-site trial cache.
    pub(crate) fn insert_trial_output(&self, trial: TrialOutput) {
        self.cache
            .get_or_insert_with(TrialOutputs::default)
            .insert(trial);
    }

    /// Returns the cached [`TrialOutput`] for `scheme`, if any.
    pub(crate) fn trial_output_for(&self, scheme: SchemeId) -> Option<TrialOutput> {
        self.cache.get::<TrialOutputs>()?.get(scheme)
    }

    /// Returns the smallest cached [`TrialOutput`] from a scheme other than `exclude_scheme` whose
    /// override threshold is strictly below `winner_nbytes`.
    pub(crate) fn best_overriding_trial(
        &self,
        exclude_scheme: SchemeId,
        winner_nbytes: u64,
    ) -> Option<TrialOutput> {
        self.cache
            .get::<TrialOutputs>()?
            .best_override(exclude_scheme, winner_nbytes)
    }

    /// Returns the array's null count if statistics generated so far already hold it, without
    /// generating any.
    pub(crate) fn cached_null_count(&self) -> Option<u32> {
        self.cache
            .get::<IntegerStats>()
            .map(|stats| stats.null_count())
            .or_else(|| {
                self.cache
                    .get::<FloatStats>()
                    .map(|stats| stats.null_count())
            })
            .or_else(|| {
                self.cache
                    .get::<DecimalStats>()
                    .map(|stats| stats.null_count())
            })
            .or_else(|| {
                self.cache
                    .get::<StringStats>()
                    .map(|stats| stats.null_count())
            })
            .or_else(|| {
                self.cache
                    .get::<BoolStats>()
                    .map(|stats| stats.null_count())
            })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::ArrayAndStats;
    use crate::stats::GenerateStatsOptions;
    use crate::stats::IntegerStats;

    #[derive(Debug, PartialEq, Eq)]
    struct DerivedStats {
        value_count: u32,
    }

    #[test]
    fn test_get_or_insert_with_allows_reentrant_stat_derivation() {
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let array = PrimitiveArray::from_iter(buffer![1i32, 2, 3, 4]).into_array();
        let data = ArrayAndStats::new(array, GenerateStatsOptions::default());

        let derived = data.get_or_insert_with::<DerivedStats>(|| {
            let int_stats = data.integer_stats(&mut ctx);
            DerivedStats {
                value_count: int_stats.value_count(),
            }
        });

        assert_eq!(derived.value_count, 4);
        assert!(data.get::<IntegerStats>().is_some());
        assert!(Arc::ptr_eq(
            &derived,
            &data.get_or_insert_with::<DerivedStats>(|| panic!("should return cached entry")),
        ));
    }

    #[test]
    fn test_get_or_insert_with_same_type_reentrancy_keeps_first_published_entry() {
        let array = PrimitiveArray::from_iter(buffer![1i32, 2]).into_array();
        let data = ArrayAndStats::new(array, GenerateStatsOptions::default());

        let result = data.get_or_insert_with::<u32>(|| {
            let inner = data.get_or_insert_with::<u32>(|| 1);
            assert_eq!(*inner, 1);
            2
        });

        assert_eq!(*result, 1);
        assert!(Arc::ptr_eq(
            &result,
            &data.get_or_insert_with::<u32>(|| panic!("should return cached entry")),
        ));
    }
}
