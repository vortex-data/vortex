// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::type_name;
use std::fmt::Debug;

use enum_iterator::all;
use num_traits::CheckedAdd;
use smallvec::SmallVec;
use smallvec::smallvec;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;

use crate::dtype::DType;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar_fn::builtin::operators::contains_float;
use crate::stats::IsConstant;
use crate::stats::IsSorted;
use crate::stats::IsStrictSorted;
use crate::stats::Max;
use crate::stats::Min;
use crate::stats::NaNCount;
use crate::stats::NullCount;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatBound;
use crate::stats::StatType;
use crate::stats::StatsProvider;
use crate::stats::StatsProviderExt;
use crate::stats::Sum;
use crate::stats::UncompressedSizeInBytes;

/// Type of the SmallVec stored inside StatsSet
pub type StatsArray = [(Stat, Precision<ScalarValue>); 4];

#[derive(Default, Debug, Clone)]
pub struct StatsSet {
    values: SmallVec<StatsArray>,
}

impl StatsSet {
    /// Create new StatSet without validating uniqueness of all the entries
    ///
    /// # Safety
    ///
    /// This method will not panic or trigger UB, but may lead to duplicate stats being stored.
    pub unsafe fn new_unchecked(values: SmallVec<StatsArray>) -> Self {
        Self { values }
    }

    /// Create StatsSet from single stat and value
    pub fn of(stat: Stat, value: Precision<ScalarValue>) -> Self {
        Self {
            values: smallvec![(stat, value)],
        }
    }

    /// Wrap stats set with a dtype for mutable typed scalar access
    pub fn as_mut_typed_ref<'a, 'b>(&'a mut self, dtype: &'b DType) -> MutTypedStatsSetRef<'a, 'b> {
        MutTypedStatsSetRef {
            values: self,
            dtype,
        }
    }

    /// Wrap stats set with a dtype for typed scalar access
    pub fn as_typed_ref<'a, 'b>(&'a self, dtype: &'b DType) -> TypedStatsSetRef<'a, 'b> {
        TypedStatsSetRef {
            values: self,
            dtype,
        }
    }
}

// Getters and setters for individual stats.
impl StatsSet {
    /// Set the stat `stat` to `value`.
    pub fn set(&mut self, stat: Stat, value: Precision<ScalarValue>) {
        if let Some(existing) = self.values.iter_mut().find(|(s, _)| *s == stat) {
            *existing = (stat, value);
        } else {
            self.values.push((stat, value));
        }
    }

    /// Clear the stat `stat` from the set.
    pub fn clear(&mut self, stat: Stat) {
        self.values.retain(|(s, _)| *s != stat);
    }

    /// Only keep given stats
    pub fn retain_only(&mut self, stats: &[Stat]) {
        self.values.retain(|(s, _)| stats.contains(s));
    }

    /// Iterate over the statistic names and values in-place.
    ///
    /// See [Iterator].
    pub fn iter(&self) -> impl Iterator<Item = &(Stat, Precision<ScalarValue>)> {
        self.values.iter()
    }

    /// Get value for a given stat
    pub fn get(&self, stat: Stat) -> Precision<ScalarValue> {
        self.get_ref(stat).map(ScalarValue::clone)
    }

    /// Get a reference to the value for a given stat.
    fn get_ref(&self, stat: Stat) -> Precision<&ScalarValue> {
        self.values
            .iter()
            .find(|(s, _)| *s == stat)
            .map(|(_, v)| v.as_ref())
            .unwrap_or(Precision::Absent)
    }

    /// Get the value for a count stat, such as [`Stat::NullCount`], without building a [`Scalar`].
    pub(super) fn get_usize(&self, stat: Stat) -> Precision<usize> {
        self.get_ref(stat).map(|v| {
            usize::try_from(v).unwrap_or_else(|err| {
                vortex_panic!(
                    err,
                    "Failed to get stat {} as {}",
                    stat,
                    type_name::<usize>()
                )
            })
        })
    }

    /// Get the value for a boolean stat, such as [`Stat::IsSorted`], without building a
    /// [`Scalar`].
    pub(super) fn get_bool(&self, stat: Stat) -> Precision<bool> {
        self.get_ref(stat).map(|v| match v {
            ScalarValue::Bool(b) => *b,
            _ => vortex_panic!("Failed to get stat {} as bool, found {}", stat, v),
        })
    }

    /// Length of the stats set
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Check whether the statset is empty
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Get scalar value of a given dtype
    pub fn get_as<T: for<'a> TryFrom<&'a Scalar, Error = VortexError>>(
        &self,
        stat: Stat,
        dtype: &DType,
    ) -> Precision<T> {
        self.get(stat).map(|v| {
            T::try_from(
                &Scalar::try_new(dtype.clone(), Some(v))
                    .vortex_expect("failed to construct a scalar statistic"),
            )
            .unwrap_or_else(|err| {
                vortex_panic!(err, "Failed to get stat {} as {}", stat, type_name::<T>())
            })
        })
    }
}

// StatSetIntoIter just exists to protect current implementation from exposure on the public API.

/// Owned iterator over the stats.
///
/// See [IntoIterator].
pub struct StatsSetIntoIter(smallvec::IntoIter<StatsArray>);

impl Iterator for StatsSetIntoIter {
    type Item = (Stat, Precision<ScalarValue>);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

impl IntoIterator for StatsSet {
    type Item = (Stat, Precision<ScalarValue>);
    type IntoIter = StatsSetIntoIter;

    fn into_iter(self) -> Self::IntoIter {
        StatsSetIntoIter(self.values.into_iter())
    }
}

impl FromIterator<(Stat, Precision<ScalarValue>)> for StatsSet {
    fn from_iter<T: IntoIterator<Item = (Stat, Precision<ScalarValue>)>>(iter: T) -> Self {
        let iter = iter.into_iter();

        let mut this = Self {
            values: SmallVec::new(),
        };
        this.extend(iter);
        this
    }
}

impl Extend<(Stat, Precision<ScalarValue>)> for StatsSet {
    #[inline]
    fn extend<T: IntoIterator<Item = (Stat, Precision<ScalarValue>)>>(&mut self, iter: T) {
        iter.into_iter()
            .for_each(|(stat, value)| self.set(stat, value));
    }
}

/// Merge helpers
impl StatsSet {
    /// Merge stats set `other` into `self`, with the semantic assumption that `other`
    /// contains stats from a disjoint array that is *appended* to the array represented by `self`.
    pub fn merge_ordered(mut self, other: &Self, dtype: &DType) -> Self {
        self.as_mut_typed_ref(dtype)
            .merge_ordered(&other.as_typed_ref(dtype));
        self
    }

    /// Merge stats set `other` into `self`, from a disjoint array, with no ordering assumptions.
    /// Stats that are not commutative (e.g., is_sorted) are dropped from the result.
    pub fn merge_unordered(mut self, other: &Self, dtype: &DType) -> Self {
        self.as_mut_typed_ref(dtype)
            .merge_unordered(&other.as_typed_ref(dtype));
        self
    }

    /// Given two sets of stats (of differing precision) for the same array, combine them
    pub fn combine_sets(&mut self, other: &Self, dtype: &DType) -> VortexResult<()> {
        self.as_mut_typed_ref(dtype)
            .combine_sets(&other.as_typed_ref(dtype))
    }
}

/// Builds the typed [`Scalar`] for `stat` over an array of `dtype` from its stored value.
fn stat_scalar(values: &StatsSet, stat: Stat, dtype: &DType) -> Precision<Scalar> {
    if !stat.has_required_claims(dtype) {
        return Precision::Absent;
    }

    values.get_ref(stat).and_then(|value| {
        // A raw cache can contain a statistic that the column does not support, such as
        // `NaNCount` on an extension backed by floats.
        let stat_dtype = stat.dtype(dtype)?;
        Scalar::validate(&stat_dtype, Some(value))
            .vortex_expect("failed to construct a scalar statistic");

        // SAFETY: The value was validated against the dtype above.
        Some(unsafe { Scalar::new_unchecked(stat_dtype, Some(value.clone())) })
    })
}

pub struct TypedStatsSetRef<'a, 'b> {
    pub values: &'a StatsSet,
    pub dtype: &'b DType,
}

impl StatsProvider for TypedStatsSetRef<'_, '_> {
    fn get(&self, stat: Stat) -> Precision<Scalar> {
        stat_scalar(self.values, stat, self.dtype)
    }

    fn len(&self) -> usize {
        self.values.len()
    }
}

pub struct MutTypedStatsSetRef<'a, 'b> {
    pub values: &'a mut StatsSet,
    pub dtype: &'b DType,
}

impl MutTypedStatsSetRef<'_, '_> {
    /// Set the stat `stat` to `value`.
    pub fn set(&mut self, stat: Stat, value: Precision<ScalarValue>) {
        self.values.set(stat, value);
    }

    /// Clear the stat `stat` from the set.
    pub fn clear(&mut self, stat: Stat) {
        self.values.clear(stat);
    }
}

impl StatsProvider for MutTypedStatsSetRef<'_, '_> {
    fn get(&self, stat: Stat) -> Precision<Scalar> {
        stat_scalar(self.values, stat, self.dtype)
    }

    fn len(&self) -> usize {
        self.values.len()
    }
}

// Merge helpers
impl MutTypedStatsSetRef<'_, '_> {
    /// Merge stats set `other` into `self`, with the semantic assumption that `other`
    /// contains stats from a disjoint array that is *appended* to the array represented by `self`.
    pub fn merge_ordered(mut self, other: &TypedStatsSetRef) -> Self {
        for s in all::<Stat>() {
            match s {
                Stat::IsConstant => self.merge_is_constant(other),
                Stat::IsSorted => self.merge_is_sorted(other),
                Stat::IsStrictSorted => self.merge_is_strict_sorted(other),
                Stat::Max => self.merge_max(other),
                Stat::Min => self.merge_min(other),
                Stat::Sum => self.merge_sum(other),
                Stat::NullCount => self.merge_null_count(other),
                Stat::UncompressedSizeInBytes => self.merge_uncompressed_size_in_bytes(other),
                Stat::NaNCount => self.merge_nan_count(other),
            }
        }

        self
    }

    /// Merge stats set `other` into `self`, from a disjoint array, with no ordering assumptions.
    /// Stats that are not commutative (e.g., is_sorted) are dropped from the result.
    pub fn merge_unordered(mut self, other: &TypedStatsSetRef) -> Self {
        for s in all::<Stat>() {
            if !s.is_commutative() {
                self.clear(s);
                continue;
            }

            match s {
                Stat::IsConstant => self.merge_is_constant(other),
                Stat::Max => self.merge_max(other),
                Stat::Min => self.merge_min(other),
                Stat::Sum => self.merge_sum(other),
                Stat::NullCount => self.merge_null_count(other),
                Stat::UncompressedSizeInBytes => self.merge_uncompressed_size_in_bytes(other),
                Stat::IsSorted | Stat::IsStrictSorted => {
                    unreachable!("not commutative")
                }
                Stat::NaNCount => self.merge_nan_count(other),
            }
        }

        self
    }

    /// Given two sets of stats (of differing precision) for the same array, combine them
    pub fn combine_sets(&mut self, other: &TypedStatsSetRef) -> VortexResult<()> {
        let other_stats: Vec<_> = other.values.iter().map(|(stat, _)| *stat).collect();
        for s in other_stats {
            match s {
                Stat::Max => self.combine_bound::<Max>(other)?,
                Stat::Min => self.combine_bound::<Min>(other)?,
                Stat::UncompressedSizeInBytes => {
                    self.combine_bound::<UncompressedSizeInBytes>(other)?
                }
                Stat::IsConstant => self.combine_bool_stat::<IsConstant>(other)?,
                Stat::IsSorted => self.combine_bool_stat::<IsSorted>(other)?,
                Stat::IsStrictSorted => self.combine_bool_stat::<IsStrictSorted>(other)?,
                Stat::NullCount => self.combine_bound::<NullCount>(other)?,
                Stat::Sum => self.combine_bound::<Sum>(other)?,
                Stat::NaNCount => self.combine_bound::<NaNCount>(other)?,
            }
        }
        Ok(())
    }

    fn combine_bound<S: StatType<Scalar>>(&mut self, other: &TypedStatsSetRef) -> VortexResult<()>
    where
        S::Bound: StatBound<Scalar> + Debug + Eq + PartialEq,
    {
        match (self.get_scalar_bound::<S>(), other.get_scalar_bound::<S>()) {
            (Some(m1), Some(m2)) => {
                let meet = m1
                    .intersection(&m2)
                    .vortex_expect("can always compare scalar")
                    .ok_or_else(|| {
                        vortex_err!("{:?} bounds ({m1:?}, {m2:?}) do not overlap", S::STAT)
                    })?;
                if meet != m1 {
                    self.set(
                        S::STAT,
                        meet.into_value().map(|s| {
                            s.into_value()
                                .vortex_expect("stat scalar value cannot be null")
                        }),
                    );
                }
            }
            (None, Some(m)) => self.set(
                S::STAT,
                m.into_value().map(|s| {
                    s.into_value()
                        .vortex_expect("stat scalar value cannot be null")
                }),
            ),
            (Some(_), _) => (),
            (None, None) => self.clear(S::STAT),
        }
        Ok(())
    }

    fn combine_bool_stat<S: StatType<bool>>(&mut self, other: &TypedStatsSetRef) -> VortexResult<()>
    where
        S::Bound: StatBound<bool> + Debug + Eq + PartialEq,
    {
        match (
            self.get_as_bound::<S, bool>(),
            other.get_as_bound::<S, bool>(),
        ) {
            (Some(m1), Some(m2)) => {
                let intersection = m1
                    .intersection(&m2)
                    .vortex_expect("can always compare boolean")
                    .ok_or_else(|| {
                        vortex_err!("{:?} bounds ({m1:?}, {m2:?}) do not overlap", S::STAT)
                    })?;
                if intersection != m1 {
                    self.set(S::STAT, intersection.into_value().map(ScalarValue::from));
                }
            }
            (None, Some(m)) => self.set(S::STAT, m.into_value().map(ScalarValue::from)),
            (Some(_), None) => (),
            (None, None) => self.clear(S::STAT),
        }
        Ok(())
    }

    fn merge_min(&mut self, other: &TypedStatsSetRef) {
        match (
            self.get_scalar_bound::<Min>(),
            other.get_scalar_bound::<Min>(),
        ) {
            (Some(m1), Some(m2)) => {
                let meet = m1.union(&m2).vortex_expect("can compare scalar");
                if meet != m1 {
                    self.set(
                        Stat::Min,
                        meet.into_value().map(|s| {
                            s.into_value()
                                .vortex_expect("stat scalar value cannot be null")
                        }),
                    );
                }
            }
            _ => self.clear(Stat::Min),
        }
    }

    fn merge_max(&mut self, other: &TypedStatsSetRef) {
        match (
            self.get_scalar_bound::<Max>(),
            other.get_scalar_bound::<Max>(),
        ) {
            (Some(m1), Some(m2)) => {
                let meet = m1.union(&m2).vortex_expect("can compare scalar");
                if meet != m1 {
                    self.set(
                        Stat::Max,
                        meet.into_value().map(|s| {
                            s.into_value()
                                .vortex_expect("stat scalar value cannot be null")
                        }),
                    );
                }
            }
            _ => self.clear(Stat::Max),
        }
    }

    fn merge_sum(&mut self, other: &TypedStatsSetRef) {
        match (
            self.get_scalar_bound::<Sum>(),
            other.get_scalar_bound::<Sum>(),
        ) {
            (Some(m1), Some(m2)) => {
                // If the combined sum is exact, then we can sum them.
                let merged = m1.zip(m2).as_exact().and_then(|(s1, s2)| match s1.dtype() {
                    DType::Primitive(..) => s1
                        .as_primitive()
                        .checked_add(&s2.as_primitive())
                        .and_then(|pscalar| pscalar.pvalue().map(ScalarValue::Primitive)),
                    // Add widens the result precision, so the merged sum is only exact as a
                    // stat if it still fits the summands' own decimal type.
                    DType::Decimal(decimal_dtype, _) => s1
                        .as_decimal()
                        .checked_binary_numeric(
                            &s2.as_decimal(),
                            crate::scalar::NumericOperator::Add,
                        )
                        .ok()
                        .flatten()
                        .and_then(|scalar| scalar.as_decimal().decimal_value())
                        .filter(|value| value.fits_in_precision(*decimal_dtype))
                        .map(ScalarValue::Decimal),
                    _ => None,
                });

                match merged {
                    Some(scalar_value) => self.set(Stat::Sum, Precision::Exact(scalar_value)),
                    // An overflow, an inexact bound or a non-numeric dtype leaves the combined
                    // sum unknown. Keeping this set's own sum would report a partial total.
                    None => self.clear(Stat::Sum),
                }
            }
            _ => self.clear(Stat::Sum),
        }
    }

    fn merge_is_constant(&mut self, other: &TypedStatsSetRef) {
        if !Stat::IsConstant.has_required_claims(self.dtype) {
            self.clear(Stat::IsConstant);
            return;
        }

        let left = self.values.get_bool(Stat::IsConstant).as_exact();
        let right = other.values.get_bool(Stat::IsConstant).as_exact();

        if left == Some(false) || right == Some(false) {
            self.set(Stat::IsConstant, Precision::exact(false));
            return;
        }

        // Two constant chunks can hold different values. Using their minima to compare those
        // values requires ordering.
        let both_constant = left == Some(true) && right == Some(true);
        if !both_constant || !Stat::Min.has_required_claims(self.dtype) {
            self.clear(Stat::IsConstant);
            return;
        }

        let left_min = self.values.get_ref(Stat::Min).as_exact();
        let right_min = other.values.get_ref(Stat::Min).as_exact();

        match (left_min, right_min) {
            (Some(left), Some(right)) => {
                self.set(Stat::IsConstant, Precision::exact(left == right));
            }
            // An all-null chunk has no minimum to compare.
            _ => self.clear(Stat::IsConstant),
        }
    }

    fn merge_is_sorted(&mut self, other: &TypedStatsSetRef) {
        self.merge_sortedness_stat(other, Stat::IsSorted, PartialOrd::le)
    }

    fn merge_is_strict_sorted(&mut self, other: &TypedStatsSetRef) {
        self.merge_sortedness_stat(other, Stat::IsStrictSorted, PartialOrd::lt)
    }

    fn merge_sortedness_stat<F: Fn(&Scalar, &Scalar) -> bool>(
        &mut self,
        other: &TypedStatsSetRef,
        stat: Stat,
        cmp: F,
    ) {
        let left = self.values.get_bool(stat);
        let right = other.values.get_bool(stat);

        if left != Precision::Exact(true) || right != Precision::Exact(true) {
            self.clear(stat);
            return;
        }

        // A missing bound can mean that the chunk is all null or that the writer omitted it.
        let left_max = self.get_scalar_bound::<Max>().and_then(|v| v.max_value());
        let right_min = other.get_scalar_bound::<Min>().and_then(|v| v.min_value());

        let (Some(left_max), Some(right_min)) = (left_max, right_min) else {
            self.clear(stat);
            return;
        };

        if !cmp(&left_max, &right_min) {
            self.set(stat, Precision::inexact(false));
            return;
        }

        // Bounds skip nulls and NaNs. Nulls sort first, so a leading null in the right chunk
        // can break the order. A NaN can sort outside the bounds of either chunk.
        let right_has_no_nulls = !other.dtype.is_nullable()
            || matches!(
                other.values.get_usize(Stat::NullCount),
                Precision::Exact(0) | Precision::Inexact(0)
            );

        if !right_has_no_nulls
            || !is_nan_free(self.dtype, self.values)
            || !is_nan_free(other.dtype, other.values)
        {
            self.clear(stat);
        }
    }

    fn merge_null_count(&mut self, other: &TypedStatsSetRef) {
        self.merge_sum_stat(Stat::NullCount, other)
    }

    fn merge_nan_count(&mut self, other: &TypedStatsSetRef) {
        self.merge_sum_stat(Stat::NaNCount, other)
    }

    fn merge_uncompressed_size_in_bytes(&mut self, other: &TypedStatsSetRef) {
        self.merge_sum_stat(Stat::UncompressedSizeInBytes, other)
    }

    fn merge_sum_stat(&mut self, stat: Stat, other: &TypedStatsSetRef) {
        let merged = self
            .values
            .get_usize(stat)
            .zip(other.values.get_usize(stat))
            .map(|(l, r)| ScalarValue::from(l + r));

        if merged.is_absent() {
            self.clear(stat);
        } else {
            self.set(stat, merged);
        }
    }
}

/// Only primitive floats support [`Stat::NaNCount`]. For those columns, even an inexact count
/// of zero rules out NaNs because the count is an upper bound.
fn is_nan_free(dtype: &DType, stats: &StatsSet) -> bool {
    if !dtype.is_float() {
        return !contains_float(dtype);
    }

    matches!(
        stats.get_usize(Stat::NaNCount),
        Precision::Exact(0) | Precision::Inexact(0)
    )
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use smallvec::smallvec;
    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::MAX_PRECISION;
    use crate::dtype::NativeDecimalType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::dtype::i256;
    use crate::scalar::DecimalValue;
    use crate::scalar::ScalarValue;
    use crate::scalar_fn::builtin::operators::contains_float;
    use crate::stats::IsConstant;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::stats::StatsProvider;
    use crate::stats::StatsProviderExt;
    use crate::stats::StatsSet;
    use crate::stats::stats_set::Scalar;

    #[test]
    fn test_iter() {
        // SAFETY: No duplicate stats.
        let set = unsafe {
            StatsSet::new_unchecked(smallvec![
                (Stat::Max, Precision::exact(100)),
                (Stat::Min, Precision::exact(42)),
            ])
        };
        let mut iter = set.iter();
        let first = iter.next().unwrap().clone();
        assert_eq!(first.0, Stat::Max);
        assert_eq!(
            first.1.map(
                |f| i32::try_from(&Scalar::try_new(PType::I32.into(), Some(f)).unwrap()).unwrap()
            ),
            Precision::exact(100)
        );
        let snd = iter.next().unwrap().clone();
        assert_eq!(snd.0, Stat::Min);
        assert_eq!(
            snd.1.map(
                |s| i32::try_from(&Scalar::try_new(PType::I32.into(), Some(s)).unwrap()).unwrap()
            ),
            Precision::exact(42)
        );
        assert!(iter.next().is_none());
    }

    #[test]
    fn into_iter() {
        // SAFETY: No duplicate stats.
        let mut set = unsafe {
            StatsSet::new_unchecked(smallvec![
                (Stat::Max, Precision::exact(100)),
                (Stat::Min, Precision::exact(42)),
            ])
        }
        .into_iter();
        let (stat, first) = set.next().unwrap();
        assert_eq!(stat, Stat::Max);
        assert_eq!(
            first.map(
                |f| i32::try_from(&Scalar::try_new(PType::I32.into(), Some(f)).unwrap()).unwrap()
            ),
            Precision::exact(100)
        );
        let snd = set.next().unwrap();
        assert_eq!(snd.0, Stat::Min);
        assert_eq!(
            snd.1.map(
                |s| i32::try_from(&Scalar::try_new(PType::I32.into(), Some(s)).unwrap()).unwrap()
            ),
            Precision::exact(42)
        );
        assert!(set.next().is_none());
    }

    #[test]
    fn merge_sums_overflow_clears() {
        // A sum that cannot be combined exactly leaves the merged set with no Sum at all;
        // retaining this set's own sum would report a partial total as the combined one.
        let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        let merged = StatsSet::of(Stat::Sum, Precision::exact(i64::MAX))
            .merge_ordered(&StatsSet::of(Stat::Sum, Precision::exact(i64::MAX)), &dtype);

        assert!(merged.get(Stat::Sum).is_absent());
    }

    #[test]
    fn merge_decimal_sums_out_of_precision_clears() {
        // A decimal(70, 0) array's Sum stat is itself decimal(76, 0): `sum_decimal_dtype` adds
        // ten digits of headroom but saturates at MAX_PRECISION, so at this input precision there
        // is none left and two maximal sums cannot be combined exactly.
        let dtype = DType::Decimal(DecimalDType::new(70, 0), Nullability::NonNullable);
        let max = ScalarValue::Decimal(DecimalValue::I256(
            <i256 as NativeDecimalType>::MAX_BY_PRECISION[usize::from(MAX_PRECISION)],
        ));
        let merged = StatsSet::of(Stat::Sum, Precision::exact(max.clone()))
            .merge_ordered(&StatsSet::of(Stat::Sum, Precision::exact(max)), &dtype);

        assert!(merged.get(Stat::Sum).is_absent());
    }

    #[test]
    fn merge_constant() {
        let first = StatsSet::from_iter([
            (Stat::Min, Precision::exact(42)),
            (Stat::IsConstant, Precision::exact(true)),
        ])
        .merge_ordered(
            &StatsSet::from_iter([
                (Stat::Min, Precision::inexact(42)),
                (Stat::IsConstant, Precision::exact(true)),
            ]),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        // With an inexact min, the two constant parts cannot be compared.
        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(
            first_ref.get_as::<bool>(Stat::IsConstant),
            Precision::Absent
        );
        assert_eq!(first_ref.get_as::<i32>(Stat::Min), Precision::exact(42));
    }

    #[rstest]
    #[case::equal_mins(
        Precision::exact(true),
        42,
        Precision::exact(true),
        42,
        Precision::exact(true)
    )]
    #[case::different_mins(
        Precision::exact(true),
        42,
        Precision::exact(true),
        7,
        Precision::exact(false)
    )]
    #[case::first_not_constant(
        Precision::exact(false),
        42,
        Precision::exact(true),
        42,
        Precision::exact(false)
    )]
    #[case::second_not_constant(
        Precision::exact(true),
        42,
        Precision::exact(false),
        42,
        Precision::exact(false)
    )]
    #[case::inexact_constant(
        Precision::inexact(true),
        42,
        Precision::exact(true),
        42,
        Precision::Absent
    )]
    fn merge_constant_parts(
        #[case] first_const: Precision<bool>,
        #[case] first_min: i32,
        #[case] second_const: Precision<bool>,
        #[case] second_min: i32,
        #[case] expected: Precision<bool>,
    ) {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let stats = |is_constant: Precision<bool>, min: i32| {
            StatsSet::from_iter([
                (Stat::Min, Precision::exact(min)),
                (Stat::IsConstant, is_constant.map(ScalarValue::from)),
            ])
        };

        let merged =
            stats(first_const, first_min).merge_ordered(&stats(second_const, second_min), &dtype);

        assert_eq!(
            merged.as_typed_ref(&dtype).get_as::<bool>(Stat::IsConstant),
            expected
        );
    }

    #[test]
    fn merge_into_min() {
        let first = StatsSet::of(Stat::Min, Precision::exact(42)).merge_ordered(
            &StatsSet::default(),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert!(first_ref.get(Stat::Min).is_absent());
    }

    #[test]
    fn merge_from_min() {
        let first = StatsSet::default().merge_ordered(
            &StatsSet::of(Stat::Min, Precision::exact(42)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert!(first_ref.get(Stat::Min).is_absent());
    }

    #[test]
    fn merge_mins() {
        let first = StatsSet::of(Stat::Min, Precision::exact(37)).merge_ordered(
            &StatsSet::of(Stat::Min, Precision::exact(42)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(first_ref.get_as::<i32>(Stat::Min), Precision::exact(37));
    }

    #[test]
    fn merge_into_bound_max() {
        let first = StatsSet::of(Stat::Max, Precision::exact(42)).merge_ordered(
            &StatsSet::default(),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(first.get(Stat::Max).is_absent());
    }

    #[test]
    fn merge_from_max() {
        let first = StatsSet::default().merge_ordered(
            &StatsSet::of(Stat::Max, Precision::exact(42)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(first.get(Stat::Max).is_absent());
    }

    #[test]
    fn merge_maxes() {
        let first = StatsSet::of(Stat::Max, Precision::exact(37)).merge_ordered(
            &StatsSet::of(Stat::Max, Precision::exact(42)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(first_ref.get_as::<i32>(Stat::Max), Precision::exact(42));
    }

    #[test]
    fn merge_maxes_bound() {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let first = StatsSet::of(Stat::Max, Precision::exact(42i32))
            .merge_ordered(&StatsSet::of(Stat::Max, Precision::inexact(43i32)), &dtype);
        let first_ref = first.as_typed_ref(&dtype);
        assert_eq!(first_ref.get_as::<i32>(Stat::Max), Precision::inexact(43));
    }

    #[test]
    fn merge_into_scalar() {
        // Sum stats for primitive types are always the 64-bit version (i64 for signed, u64
        // for unsigned, f64 for floats).
        let first = StatsSet::of(Stat::Sum, Precision::exact(42i64)).merge_ordered(
            &StatsSet::default(),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert!(first_ref.get(Stat::Sum).is_absent());
    }

    #[test]
    fn merge_from_scalar() {
        // Sum stats for primitive types are always the 64-bit version (i64 for signed, u64
        // for unsigned, f64 for floats).
        let first = StatsSet::default().merge_ordered(
            &StatsSet::of(Stat::Sum, Precision::exact(42i64)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert!(first_ref.get(Stat::Sum).is_absent());
    }

    #[test]
    fn merge_scalars() {
        // Sum stats for primitive types are always the 64-bit version (i64 for signed, u64
        // for unsigned, f64 for floats).
        let first = StatsSet::of(Stat::Sum, Precision::exact(37i64)).merge_ordered(
            &StatsSet::of(Stat::Sum, Precision::exact(42i64)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(first_ref.get_as::<i64>(Stat::Sum), Precision::exact(79i64));
    }

    #[test]
    fn merge_into_sortedness() {
        let first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true)).merge_ordered(
            &StatsSet::default(),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(first.get(Stat::IsStrictSorted).is_absent());
    }

    #[test]
    fn merge_from_sortedness() {
        let first = StatsSet::default().merge_ordered(
            &StatsSet::of(Stat::IsStrictSorted, Precision::exact(true)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(first.get(Stat::IsStrictSorted).is_absent());
    }

    #[test]
    fn merge_sortedness() {
        let mut first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first.set(Stat::Max, Precision::exact(1));
        let mut second = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        second.set(Stat::Min, Precision::exact(2));
        first = first.merge_ordered(
            &second,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(
            first_ref.get_as::<bool>(Stat::IsStrictSorted),
            Precision::exact(true)
        );
    }

    #[test]
    fn merge_sortedness_out_of_order() {
        let mut first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first.set(Stat::Min, Precision::exact(1));
        let mut second = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        second.set(Stat::Max, Precision::exact(2));
        second = second.merge_ordered(
            &first,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let second_ref =
            second.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(
            second_ref.get_as::<bool>(Stat::IsStrictSorted),
            Precision::inexact(false)
        );
    }

    #[test]
    fn merge_sortedness_only_one_sorted() {
        let mut first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first.set(Stat::Max, Precision::exact(1));
        let mut second = StatsSet::of(Stat::IsStrictSorted, Precision::exact(false));
        second.set(Stat::Min, Precision::exact(2));
        let merged = first.merge_ordered(
            &second,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        assert!(merged.get(Stat::IsStrictSorted).is_absent());
    }

    #[test]
    fn merge_sortedness_missing_min() {
        let mut first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first.set(Stat::Max, Precision::exact(1));
        let second = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first = first.merge_ordered(
            &second,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(first.get(Stat::IsStrictSorted).is_absent());
    }

    #[test]
    fn merge_sortedness_bound_min() {
        let mut first = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        first.set(Stat::Max, Precision::exact(1));
        let mut second = StatsSet::of(Stat::IsStrictSorted, Precision::exact(true));
        second.set(Stat::Min, Precision::inexact(2));
        first = first.merge_ordered(
            &second,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );

        let first_ref = first.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(
            first_ref.get_as::<bool>(Stat::IsStrictSorted),
            Precision::exact(true)
        );
    }

    #[test]
    fn merge_min_bound_same() {
        // Merging a stat with a bound and another with an exact results in exact stat.
        // since bound for min is a lower bound, it can in fact contain any value >= bound.
        let merged = StatsSet::of(Stat::Min, Precision::inexact(5)).merge_ordered(
            &StatsSet::of(Stat::Min, Precision::exact(5)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let merged_ref =
            merged.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(merged_ref.get_as::<i32>(Stat::Min), Precision::exact(5));
    }

    #[test]
    fn merge_min_bound_bound_lower() {
        let merged = StatsSet::of(Stat::Min, Precision::inexact(4)).merge_ordered(
            &StatsSet::of(Stat::Min, Precision::exact(5)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        let merged_ref =
            merged.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
        assert_eq!(merged_ref.get_as::<i32>(Stat::Min), Precision::inexact(4));
    }

    #[test]
    fn test_combine_is_constant() {
        {
            let mut stats = StatsSet::of(Stat::IsConstant, Precision::exact(true));
            let stats2 = StatsSet::of(Stat::IsConstant, Precision::exact(true));
            let mut stats_ref =
                stats.as_mut_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
            stats_ref
                .combine_bool_stat::<IsConstant>(
                    &stats2.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable)),
                )
                .unwrap();
            assert_eq!(
                stats_ref.get_as::<bool>(Stat::IsConstant),
                Precision::exact(true)
            );
        }

        {
            let mut stats = StatsSet::of(Stat::IsConstant, Precision::exact(true));
            let stats2 = StatsSet::of(Stat::IsConstant, Precision::inexact(false));
            let mut stats_ref =
                stats.as_mut_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
            stats_ref
                .combine_bool_stat::<IsConstant>(
                    &stats2.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable)),
                )
                .unwrap();
            assert_eq!(
                stats_ref.get_as::<bool>(Stat::IsConstant),
                Precision::exact(true)
            );
        }

        {
            let mut stats = StatsSet::of(Stat::IsConstant, Precision::exact(false));
            let stats2 = StatsSet::of(Stat::IsConstant, Precision::inexact(false));
            let mut stats_ref =
                stats.as_mut_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));
            stats_ref
                .combine_bool_stat::<IsConstant>(
                    &stats2.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable)),
                )
                .unwrap();
            assert_eq!(
                stats_ref.get_as::<bool>(Stat::IsConstant),
                Precision::exact(false)
            );
        }
    }

    #[test]
    fn test_combine_sets_boolean_conflict() {
        let mut stats1 = StatsSet::from_iter([
            (Stat::IsConstant, Precision::exact(true)),
            (Stat::IsSorted, Precision::exact(true)),
        ]);

        let stats2 = StatsSet::from_iter([
            (Stat::IsConstant, Precision::exact(false)),
            (Stat::IsSorted, Precision::exact(true)),
        ]);

        let result = stats1.combine_sets(
            &stats2,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_combine_sets_with_missing_stats() {
        let mut stats1 = StatsSet::from_iter([
            (Stat::Min, Precision::exact(42)),
            (Stat::UncompressedSizeInBytes, Precision::exact(1000u64)),
        ]);

        let stats2 = StatsSet::from_iter([
            (Stat::Max, Precision::exact(100)),
            (Stat::IsStrictSorted, Precision::exact(true)),
        ]);

        stats1
            .combine_sets(
                &stats2,
                &DType::Primitive(PType::I32, Nullability::NonNullable),
            )
            .unwrap();

        let stats_ref =
            stats1.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));

        assert_eq!(
            stats_ref.get_as::<u64>(Stat::UncompressedSizeInBytes),
            Precision::exact(1000u64)
        );
        // Min should remain unchanged
        assert_eq!(stats_ref.get_as::<i32>(Stat::Min), Precision::exact(42));
        // Max should be added
        assert_eq!(stats_ref.get_as::<i32>(Stat::Max), Precision::exact(100));
        // IsStrictSorted should be added
        assert_eq!(
            stats_ref.get_as::<bool>(Stat::IsStrictSorted),
            Precision::exact(true)
        );
    }

    #[test]
    fn test_combine_sets_with_inexact() {
        let mut stats1 = StatsSet::from_iter([
            (Stat::Min, Precision::exact(42)),
            (Stat::Max, Precision::inexact(100)),
            (Stat::IsConstant, Precision::exact(false)),
        ]);

        let stats2 = StatsSet::from_iter([
            // Must ensure Min from stats2 is <= Min from stats1
            (Stat::Min, Precision::inexact(40)),
            (Stat::Max, Precision::exact(90)),
            (Stat::IsSorted, Precision::exact(true)),
        ]);

        stats1
            .combine_sets(
                &stats2,
                &DType::Primitive(PType::I32, Nullability::NonNullable),
            )
            .unwrap();

        let stats_ref =
            stats1.as_typed_ref(&DType::Primitive(PType::I32, Nullability::NonNullable));

        assert_eq!(
            stats_ref.get_as::<bool>(Stat::IsConstant),
            Precision::exact(false)
        );
        // Min should remain unchanged since it's more restrictive than the inexact value
        assert_eq!(stats_ref.get_as::<i32>(Stat::Min), Precision::exact(42));
        // Check that max was updated with the exact value
        assert_eq!(stats_ref.get_as::<i32>(Stat::Max), Precision::exact(90));
        // Check that IsSorted was added
        assert_eq!(
            stats_ref.get_as::<bool>(Stat::IsSorted),
            Precision::exact(true)
        );
    }

    fn foreign_ext_dtype(id: &'static str, storage: DType) -> VortexResult<DType> {
        #[expect(clippy::disallowed_methods, reason = "test-only extension id")]
        let ext = ForeignExtDType::from_parts(ExtId::new(id), vec![], storage)?;
        Ok(DType::Extension(ext))
    }

    #[rstest]
    #[case::nullable_missing_null_count(
        DType::Primitive(PType::I32, Nullability::Nullable),
        None,
        Precision::Absent
    )]
    #[case::nullable_inexact_zero_null_count(
        DType::Primitive(PType::I32, Nullability::Nullable),
        Some((Stat::NullCount, Precision::inexact(0u64))),
        Precision::exact(ScalarValue::from(true))
    )]
    #[case::float_missing_nan_count(
        DType::Primitive(PType::F64, Nullability::NonNullable),
        None,
        Precision::Absent
    )]
    #[case::float_extension_missing_nan_count(
        foreign_ext_dtype("test.float_ext", DType::Primitive(PType::F64, Nullability::NonNullable))?,
        None,
        Precision::Absent
    )]
    fn merge_sortedness_boundary_evidence(
        #[case] dtype: DType,
        #[case] right_extra: Option<(Stat, Precision<ScalarValue>)>,
        #[case] expected: Precision<ScalarValue>,
    ) -> VortexResult<()> {
        let (max, min) = if contains_float(&dtype) {
            (ScalarValue::from(1.0f64), ScalarValue::from(2.0f64))
        } else {
            (ScalarValue::from(2i32), ScalarValue::from(3i32))
        };
        let mut left = StatsSet::from_iter([
            (Stat::Max, Precision::Exact(max)),
            (Stat::IsSorted, Precision::exact(true)),
        ]);
        let mut right = StatsSet::from_iter([
            (Stat::Min, Precision::Exact(min)),
            (Stat::IsSorted, Precision::exact(true)),
        ]);
        if let Some((stat, value)) = right_extra {
            right.set(stat, value);
        }

        left.as_mut_typed_ref(&dtype)
            .merge_ordered(&right.as_typed_ref(&dtype));
        assert_eq!(left.get(Stat::IsSorted), expected);
        Ok(())
    }
}
