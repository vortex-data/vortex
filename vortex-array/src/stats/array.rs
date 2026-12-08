// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stats as they are stored on arrays.

use std::sync::Arc;
use std::sync::OnceLock;

use parking_lot::RwLock;
use vortex_error::VortexError;
use vortex_error::VortexResult;

use super::MutTypedStatsSetRef;
use super::StatsSet;
use super::StatsSetIntoIter;
use super::TypedStatsSetRef;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::is_constant::is_constant;
use crate::aggregate_fn::fns::is_constant::supports_is_constant;
use crate::aggregate_fn::fns::is_sorted::is_sorted;
use crate::aggregate_fn::fns::is_sorted::is_strict_sorted;
use crate::aggregate_fn::fns::min_max::MinMaxResult;
use crate::aggregate_fn::fns::min_max::min_max;
use crate::aggregate_fn::fns::nan_count::nan_count;
use crate::aggregate_fn::fns::sum::sum;
use crate::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;

/// A shared [`StatsSet`] stored in an array. Can be shared by copies of the array and can also be mutated in place.
/// Stats are created lazily on read or write.
// TODO(adamg): This is a very bad name.
#[derive(Default, Debug)]
pub struct ArrayStats {
    inner: OnceLock<Arc<RwLock<StatsSet>>>,
}

impl Clone for ArrayStats {
    fn clone(&self) -> Self {
        Self {
            inner: OnceLock::from(Arc::clone(self.shared())),
        }
    }
}

/// Reference to an array's [`StatsSet`]. Can be used to get and mutate the underlying stats.
///
/// Constructed by calling [`ArrayStats::to_ref`].
pub struct StatsSetRef<'a> {
    // We need to reference back to the array
    dyn_array_ref: &'a ArrayRef,
    array_stats: &'a ArrayStats,
}

impl ArrayStats {
    pub fn to_ref<'a>(&'a self, array: &'a ArrayRef) -> StatsSetRef<'a> {
        StatsSetRef {
            dyn_array_ref: array,
            array_stats: self,
        }
    }

    fn shared(&self) -> &Arc<RwLock<StatsSet>> {
        self.inner.get_or_init(Default::default)
    }

    fn read<R>(&self, f: impl FnOnce(&StatsSet) -> R) -> R {
        match self.inner.get() {
            Some(shared) => f(&shared.read()),
            None => f(&StatsSet::default()),
        }
    }

    pub fn set(&self, stat: Stat, value: Precision<ScalarValue>) {
        self.shared().write().set(stat, value);
    }

    pub fn clear(&self, stat: Stat) {
        if let Some(shared) = self.inner.get() {
            shared.write().clear(stat);
        }
    }

    pub fn retain(&self, stats: &[Stat]) {
        if let Some(shared) = self.inner.get() {
            shared.write().retain_only(stats);
        }
    }
}

impl From<StatsSet> for ArrayStats {
    fn from(value: StatsSet) -> Self {
        Self {
            inner: OnceLock::from(Arc::new(RwLock::new(value))),
        }
    }
}

impl From<ArrayStats> for StatsSet {
    fn from(value: ArrayStats) -> Self {
        value.read(|stats| stats.clone())
    }
}

impl StatsSetRef<'_> {
    pub(crate) fn replace(&self, stats: StatsSet) {
        if stats.is_empty() && self.array_stats.inner.get().is_none() {
            return;
        }
        *self.array_stats.shared().write() = stats;
    }

    /// Set every stat in `stats`, overwriting existing values for the same stats.
    ///
    /// When the array has no stats yet, the set is moved in whole rather than merged one stat at
    /// a time.
    pub fn set_all(&self, stats: StatsSet) {
        if stats.is_empty() {
            return;
        }
        let mut guard = self.array_stats.shared().write();
        if guard.is_empty() {
            *guard = stats;
        } else {
            for (stat, value) in stats {
                guard.set(stat, value);
            }
        }
    }

    pub fn set_iter(&self, iter: StatsSetIntoIter) {
        let mut iter = iter.peekable();
        if iter.peek().is_none() {
            return;
        }
        let mut guard = self.array_stats.shared().write();
        for (stat, value) in iter {
            guard.set(stat, value);
        }
    }

    /// Copy every statistic of `stats` into this set, overwriting existing entries, without
    /// cloning the source set. A no-op when both refer to the same stats or the source is empty.
    pub(crate) fn transfer_from(&self, stats: &ArrayStats) {
        let Some(source) = stats.inner.get() else {
            return;
        };

        if self
            .array_stats
            .inner
            .get()
            .is_some_and(|shared| Arc::ptr_eq(shared, source))
        {
            return;
        }

        let source = source.read();
        if source.is_empty() {
            return;
        }

        let mut guard = self.array_stats.shared().write();
        for (stat, value) in source.iter() {
            guard.set(*stat, value.clone());
        }
    }

    pub fn inherit_from(&self, stats: StatsSetRef<'_>) {
        let Some(source) = stats.array_stats.inner.get() else {
            return;
        };
        // Only inherit if the underlying stats are different
        if self
            .array_stats
            .inner
            .get()
            .is_none_or(|shared| !Arc::ptr_eq(shared, source))
        {
            stats.with_iter(|iter| self.inherit(iter));
        }
    }

    pub fn inherit<'a>(&self, iter: impl Iterator<Item = &'a (Stat, Precision<ScalarValue>)>) {
        let mut iter = iter.peekable();
        if iter.peek().is_none() {
            return;
        }
        let mut guard = self.array_stats.shared().write();
        for (stat, value) in iter {
            if !value.is_exact() {
                if !guard.get(*stat).is_exact() {
                    guard.set(*stat, value.clone());
                }
            } else {
                guard.set(*stat, value.clone());
            }
        }
    }

    pub fn with_typed_stats_set<U, F: FnOnce(TypedStatsSetRef) -> U>(&self, apply: F) -> U {
        self.array_stats
            .read(|stats| apply(stats.as_typed_ref(self.dyn_array_ref.dtype())))
    }

    pub fn with_mut_typed_stats_set<U, F: FnOnce(MutTypedStatsSetRef) -> U>(&self, apply: F) -> U {
        apply(
            self.array_stats
                .shared()
                .write()
                .as_mut_typed_ref(self.dyn_array_ref.dtype()),
        )
    }

    pub fn to_owned(&self) -> StatsSet {
        self.array_stats.read(|stats| stats.clone())
    }

    /// Returns a clone of the underlying [`ArrayStats`].
    pub fn to_array_stats(&self) -> ArrayStats {
        self.array_stats.clone()
    }

    /// Share underlying stats if they exist or return a lazy instance
    pub(crate) fn share_existing(&self) -> ArrayStats {
        ArrayStats {
            inner: match self.array_stats.inner.get() {
                Some(shared) => OnceLock::from(Arc::clone(shared)),
                None => OnceLock::new(),
            },
        }
    }

    pub fn with_iter<
        F: for<'a> FnOnce(&mut dyn Iterator<Item = &'a (Stat, Precision<ScalarValue>)>) -> R,
        R,
    >(
        &self,
        f: F,
    ) -> R {
        self.array_stats.read(|stats| f(&mut stats.iter()))
    }

    /// Returns the value of `stat` by either fetching it from cache if it exists and is [`Precision::Exact`], or falling back to
    /// computation. The underlying compute kernels will cache the computed stat in the latter case.
    ///
    /// For arrays with device-resident buffers, returns `None` unless the requested statistic
    /// is already cached as exact.
    pub fn compute_stat(&self, stat: Stat, ctx: &mut ExecutionCtx) -> VortexResult<Option<Scalar>> {
        // If it's already computed and exact, we can return it.
        if let Precision::Exact(s) = self.get(stat) {
            return Ok(Some(s));
        }

        if !self.dyn_array_ref.is_host() {
            return Ok(None);
        }

        Ok(match stat {
            Stat::Min => min_max(self.dyn_array_ref, ctx, NumericalAggregateOpts::default())?
                .map(|MinMaxResult { min, max: _ }| min),
            Stat::Max => min_max(self.dyn_array_ref, ctx, NumericalAggregateOpts::default())?
                .map(|MinMaxResult { min: _, max }| max),
            Stat::Sum => {
                Stat::Sum
                    .dtype(self.dyn_array_ref.dtype())
                    .is_some()
                    .then(|| {
                        // Sum is supported for this dtype.
                        sum(self.dyn_array_ref, ctx)
                    })
                    .transpose()?
            }
            Stat::NullCount => Some(self.dyn_array_ref.invalid_count(ctx)?.into()),
            Stat::IsConstant => {
                if self.dyn_array_ref.is_empty()
                    || !supports_is_constant(self.dyn_array_ref.dtype())
                {
                    None
                } else {
                    Some(is_constant(self.dyn_array_ref, ctx)?.into())
                }
            }
            Stat::IsSorted => Some(is_sorted(self.dyn_array_ref, ctx)?.into()),
            Stat::IsStrictSorted => Some(is_strict_sorted(self.dyn_array_ref, ctx)?.into()),
            Stat::UncompressedSizeInBytes => Stat::UncompressedSizeInBytes
                .dtype(self.dyn_array_ref.dtype())
                .is_some()
                .then(|| uncompressed_size_in_bytes(self.dyn_array_ref, ctx))
                .transpose()?
                .map(|s| s.into()),
            Stat::NaNCount => {
                Stat::NaNCount
                    .dtype(self.dyn_array_ref.dtype())
                    .is_some()
                    .then(|| {
                        // NaNCount is supported for this dtype.
                        nan_count(self.dyn_array_ref, ctx)
                    })
                    .transpose()?
                    .map(|s| s.into())
            }
        })
    }

    pub fn compute_all(&self, stats: &[Stat], ctx: &mut ExecutionCtx) -> VortexResult<StatsSet> {
        let mut stats_set = StatsSet::default();
        for &stat in stats {
            if let Some(s) = self.compute_stat(stat, ctx)?
                && let Some(value) = s.into_value()
            {
                stats_set.set(stat, Precision::exact(value));
            }
        }
        Ok(stats_set)
    }
}

impl StatsSetRef<'_> {
    /// Computes `stat` and converts it into `U`, returning `Ok(None)` if the stat is unavailable.
    pub fn compute_as<U: for<'a> TryFrom<&'a Scalar, Error = VortexError>>(
        &self,
        stat: Stat,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<U>> {
        self.compute_stat(stat, ctx)?
            .map(|s| {
                U::try_from(&s).map_err(|err| {
                    err.with_context(format!(
                        "Failed to compute stat {} as {}",
                        stat,
                        std::any::type_name::<U>()
                    ))
                })
            })
            .transpose()
    }

    pub fn set(&self, stat: Stat, value: Precision<ScalarValue>) {
        self.array_stats.set(stat, value);
    }

    pub fn clear(&self, stat: Stat) {
        self.array_stats.clear(stat);
    }

    pub fn compute_min<U: for<'a> TryFrom<&'a Scalar, Error = VortexError>>(
        &self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<U>> {
        self.compute_as(Stat::Min, ctx)
    }

    pub fn compute_max<U: for<'a> TryFrom<&'a Scalar, Error = VortexError>>(
        &self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<U>> {
        self.compute_as(Stat::Max, ctx)
    }

    pub fn compute_is_sorted(&self, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
        self.compute_bool(Stat::IsSorted, ctx)
    }

    pub fn compute_is_strict_sorted(&self, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
        self.compute_bool(Stat::IsStrictSorted, ctx)
    }

    pub fn compute_is_constant(&self, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
        self.compute_bool(Stat::IsConstant, ctx)
    }

    pub fn compute_null_count(&self, ctx: &mut ExecutionCtx) -> VortexResult<Option<usize>> {
        self.compute_usize(Stat::NullCount, ctx)
    }

    pub fn compute_uncompressed_size_in_bytes(
        &self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<usize>> {
        self.compute_usize(Stat::UncompressedSizeInBytes, ctx)
    }

    /// Like [`Self::compute_as`], but reads a cached exact value without building a [`Scalar`].
    fn compute_bool(&self, stat: Stat, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
        // Bind the cached value first, so the read lock is released before any computation.
        let cached = self.array_stats.read(|stats| stats.get_bool(stat))?;
        if let Precision::Exact(value) = cached {
            return Ok(Some(value));
        }

        self.compute_as(stat, ctx)
    }

    /// Like [`Self::compute_as`], but reads a cached exact value without building a [`Scalar`].
    fn compute_usize(&self, stat: Stat, ctx: &mut ExecutionCtx) -> VortexResult<Option<usize>> {
        // Bind the cached value first, so the read lock is released before any computation.
        let cached = self.array_stats.read(|stats| stats.get_usize(stat))?;
        if let Precision::Exact(value) = cached {
            return Ok(Some(value));
        }

        self.compute_as(stat, ctx)
    }
}

impl StatsProvider for StatsSetRef<'_> {
    fn get(&self, stat: Stat) -> Precision<Scalar> {
        self.array_stats
            .read(|stats| stats.as_typed_ref(self.dyn_array_ref.dtype()).get(stat))
    }

    fn len(&self) -> usize {
        self.array_stats.read(|stats| stats.len())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::ArrayStats;
    use super::StatsSet;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::ScalarValue;
    use crate::stats::Precision;
    use crate::stats::Stat;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn empty_stats() {
        let stats = ArrayStats::default();
        assert_eq!(StatsSet::from(stats).len(), 0);
    }

    #[test]
    fn clone_stats() {
        let stats = ArrayStats::default();
        let copy = stats.clone();

        stats.set(Stat::NullCount, Precision::exact(ScalarValue::from(3u64)));
        let through_copy = StatsSet::from(copy);
        assert_eq!(
            through_copy.get(Stat::NullCount),
            Precision::exact(ScalarValue::from(3u64))
        );
    }

    #[test]
    fn clone_writes() {
        let stats = ArrayStats::default();
        let copy = stats.clone();

        copy.set(Stat::NullCount, Precision::exact(ScalarValue::from(7u64)));
        assert_eq!(
            StatsSet::from(stats).get(Stat::NullCount),
            Precision::exact(ScalarValue::from(7u64))
        );
    }

    #[test]
    fn transfer_from_copies_entries_without_touching_the_source() {
        let source = buffer![1i32, 2, 3].into_array();
        let target = buffer![4i32, 5, 6].into_array();
        source.statistics().set(Stat::Max, Precision::exact(3i32));
        target.statistics().set(Stat::Max, Precision::inexact(9i32));
        target.statistics().set(Stat::Min, Precision::exact(4i32));

        target
            .statistics()
            .transfer_from(&source.statistics().to_array_stats());

        assert_eq!(
            target.statistics().to_owned().get(Stat::Max),
            Precision::exact(3i32)
        );
        assert_eq!(
            target.statistics().to_owned().get(Stat::Min),
            Precision::exact(4i32)
        );
        assert_eq!(source.statistics().to_owned().len(), 1);
    }

    #[test]
    fn transfer_from_empty_or_self_is_a_no_op() {
        let empty = buffer![1i32].into_array();
        let target = buffer![2i32].into_array();
        target.statistics().set(Stat::Max, Precision::exact(2i32));

        target
            .statistics()
            .transfer_from(&empty.statistics().to_array_stats());
        target
            .statistics()
            .transfer_from(&target.statistics().to_array_stats());

        assert_eq!(target.statistics().to_owned().len(), 1);
        assert_eq!(
            target.statistics().to_owned().get(Stat::Max),
            Precision::exact(2i32)
        );
    }

    #[test]
    fn transfer_from_uninitialised_source_keeps_target_lazy() {
        let source = buffer![1i32].into_array();
        let target = buffer![2i32].into_array();

        target
            .statistics()
            .transfer_from(&source.statistics().share_existing());

        assert!(source.statistics().array_stats.inner.get().is_none());
        assert!(target.statistics().array_stats.inner.get().is_none());
    }

    #[test]
    fn compute_as_returns_conversion_error() {
        let array = buffer![-1i32, 2, 3].into_array();
        let mut ctx = SESSION.create_execution_ctx();

        assert!(array.statistics().compute_min::<u32>(&mut ctx).is_err());
        assert!(
            array
                .statistics()
                .compute_as::<bool>(Stat::Max, &mut ctx)
                .is_err()
        );
    }

    #[test]
    fn compute_cached_wrong_type_returns_error() {
        let array = buffer![1i32, 2, 3].into_array();
        let mut ctx = SESSION.create_execution_ctx();

        array
            .statistics()
            .set(Stat::IsSorted, Precision::exact(ScalarValue::from(1i32)));
        assert!(array.statistics().compute_is_sorted(&mut ctx).is_err());

        array
            .statistics()
            .set(Stat::NullCount, Precision::exact(ScalarValue::from(true)));
        assert!(array.statistics().compute_null_count(&mut ctx).is_err());
    }

    #[test]
    fn compute_propagates_computation_errors() -> VortexResult<()> {
        let failing = BoolArray::from_iter([Some(true), None])
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;
        let mut ctx = SESSION.create_execution_ctx();

        assert!(failing.statistics().compute_min::<bool>(&mut ctx).is_err());
        assert!(failing.statistics().compute_is_sorted(&mut ctx).is_err());
        assert!(failing.statistics().compute_is_constant(&mut ctx).is_err());

        let failing_validity = buffer![1i32, 2].into_array().mask(failing)?;
        assert!(
            failing_validity
                .statistics()
                .compute_null_count(&mut ctx)
                .is_err()
        );
        Ok(())
    }
}
