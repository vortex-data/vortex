// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts Vortex statistics into DataFusion column statistics.
//!
//! DataFusion can use bounds to prune rows or infer a distinct count. Each bound must apply to
//! the logical column and account for every value that DataFusion compares.

use datafusion_common::ColumnStatistics;
use datafusion_common::ScalarValue;
use datafusion_common::stats::Precision;
use vortex::array::scalar_fn::builtin::operators::contains_float;
use vortex::array::stats::StatsSet;
use vortex::dtype::Claim;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::expr::stats::Precision as VortexPrecision;
use vortex::expr::stats::Stat;
use vortex::scalar::Scalar;
use vortex::scalar::ScalarValue as VortexScalarValue;

use crate::PrecisionExt;
use crate::convert::TryToDataFusion;

/// Convert a stats set for an array with the given dtype.
///
/// The uncompressed size is left out of `byte_size`. DataFusion's join selection picks
/// `CollectLeft` below `hash_join_single_partition_threshold` (1 MiB) when a byte size is known
/// and below `hash_join_single_partition_threshold_rows` (128 Ki rows) otherwise, so known sizes
/// turn small build sides into partitioned joins. DataFusion's `project_statistics` also keeps
/// the whole table's size for any projection with a variable-width column.
pub(crate) fn stats_set_to_df(
    stats_set: &StatsSet,
    dtype: &DType,
) -> VortexResult<ColumnStatistics> {
    let null_count = stats_set
        .get_as::<usize>(Stat::NullCount, &PType::U64.into())
        .to_df();
    let min_value = scalar_stat_to_df(stats_set, Stat::Min, dtype).to_df();
    let max_value = scalar_stat_to_df(stats_set, Stat::Max, dtype).to_df();
    let distinct_count =
        constant_distinct_count(stats_set, dtype, &null_count, &min_value, &max_value);

    Ok(ColumnStatistics {
        null_count,
        min_value,
        max_value,
        sum_value: scalar_stat_to_df(stats_set, Stat::Sum, dtype).to_df(),
        distinct_count,
        byte_size: Precision::Absent,
    })
}

/// Vortex skips NaNs when computing min, max, and sum. Only export these statistics when
/// the column is known to contain no NaNs.
fn scalar_stat_to_df(
    stats_set: &StatsSet,
    stat: Stat,
    dtype: &DType,
) -> VortexPrecision<ScalarValue> {
    if !is_nan_free(stats_set, dtype) {
        return VortexPrecision::Absent;
    }

    scalar_stat(stat, stats_set.get(stat), dtype).and_then(|scalar| scalar.try_to_df().ok())
}

/// Rebuilds a stored statistic using the column's logical dtype.
///
/// Returns `Absent` if the column lacks a [required claim](Stat::has_required_claims) or the
/// stored value cannot represent the statistic.
pub(crate) fn scalar_stat(
    stat: Stat,
    value: VortexPrecision<VortexScalarValue>,
    dtype: &DType,
) -> VortexPrecision<Scalar> {
    if !stat.has_required_claims(dtype) {
        return VortexPrecision::Absent;
    }

    value.and_then(|value| {
        let stat_dtype = stat.dtype(dtype)?;

        Scalar::try_new(stat_dtype, Some(value)).ok()
    })
}

/// Returns whether the column is known to contain no NaNs.
///
/// Only primitive floats support [`Stat::NaNCount`]. For nested types and extensions that contain
/// floats, the column statistics cannot rule out NaNs.
pub(crate) fn is_nan_free(stats_set: &StatsSet, dtype: &DType) -> bool {
    if !dtype.is_float() {
        return !contains_float(dtype);
    }

    stats_set.get_as::<u64>(Stat::NaNCount, &PType::U64.into()) == VortexPrecision::Exact(0)
}

/// Infers one distinct value from an exact constancy flag or matching bounds.
///
/// The flag requires [`Claim::Eq`]. Inferring constancy from bounds also requires [`Claim::Ord`]
/// and proof that the column contains no nulls or NaNs.
pub(crate) fn constant_distinct_count(
    stats_set: &StatsSet,
    dtype: &DType,
    null_count: &Precision<usize>,
    min: &Precision<ScalarValue>,
    max: &Precision<ScalarValue>,
) -> Precision<usize> {
    if !Stat::IsConstant.has_required_claims(dtype) {
        return Precision::Absent;
    }

    let is_constant = stats_set
        .get_as::<bool>(Stat::IsConstant, &DType::Bool(Nullability::NonNullable))
        .as_exact();

    match is_constant {
        Some(true) => return Precision::Exact(1),
        Some(false) => return Precision::Absent,
        None => {}
    }

    // TODO(connor): Remove the fallback once file statistics include `IsConstant`.
    if !dtype.holds(Claim::Ord) || *null_count != Precision::Exact(0) {
        return Precision::Absent;
    }

    // Both [7.0, NaN] and [7.0, 7.0] have a minimum and maximum of 7.0.
    if !is_nan_free(stats_set, dtype) {
        return Precision::Absent;
    }

    // Schema casts can collapse distinct bounds. Require equal source bounds as well.
    match (stats_set.get(Stat::Min), stats_set.get(Stat::Max)) {
        (VortexPrecision::Exact(min), VortexPrecision::Exact(max)) if min == max => {}
        _ => return Precision::Absent,
    }

    match (min, max) {
        (Precision::Exact(min), Precision::Exact(max)) if !min.is_null() && min == max => {
            Precision::Exact(1)
        }
        _ => Precision::Absent,
    }
}

#[cfg(test)]
mod tests;
