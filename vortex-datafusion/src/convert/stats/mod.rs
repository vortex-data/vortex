// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_schema::DataType;
use datafusion_common::ColumnStatistics;
use datafusion_common::ScalarValue;
use datafusion_common::stats::Precision;
use vortex::aggregate_fn::AggregateFnVTableExt;
use vortex::aggregate_fn::EmptyOptions;
use vortex::aggregates::is_constant::IsConstant;
use vortex::array::stats::StatsSet;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::expr::stats::Precision as VortexPrecision;
use vortex::expr::stats::Stat;
use vortex::extension::datetime::AnyTemporal;
use vortex::layout::layouts::file_stats::AggregateStats;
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

/// Convert file-level [`AggregateStats`] for an expression of `stats_dtype` into DataFusion
/// [`ColumnStatistics`], casting scalar bounds to `target_dtype`.
pub(crate) fn aggregate_stats_to_df(
    aggregates: &AggregateStats,
    stats_dtype: &DType,
    target_dtype: &DataType,
) -> ColumnStatistics {
    let mut stats_set = aggregates.to_stats_set();
    // `IsConstant` has no aggregate behind its stat slot, so `to_stats_set` omits it.
    if let Some(is_constant) = aggregates
        .get(&IsConstant.bind(EmptyOptions))
        .as_exact()
        .and_then(|is_constant| bool::try_from(&is_constant).ok())
    {
        stats_set.set(Stat::IsConstant, VortexPrecision::exact(is_constant));
    }

    let nan_free = is_nan_free(&stats_set, stats_dtype);
    let bound = |stat| {
        if nan_free {
            cast_scalar_stat_to_df(stat, stats_set.get(stat), stats_dtype, target_dtype)
        } else {
            Precision::Absent
        }
    };
    let min_value = bound(Stat::Min);
    let max_value = bound(Stat::Max);
    let null_count = stats_set
        .get_as::<usize>(Stat::NullCount, &PType::U64.into())
        .to_df();
    let distinct_count =
        constant_distinct_count(&stats_set, stats_dtype, &null_count, &min_value, &max_value);

    ColumnStatistics {
        null_count,
        min_value,
        max_value,
        sum_value: Precision::Absent,
        distinct_count,
        // See `stats_set_to_df` for why the uncompressed size is not reported.
        byte_size: Precision::Absent,
    }
}

pub(crate) fn cast_scalar_stat_to_df(
    stat: Stat,
    value: VortexPrecision<VortexScalarValue>,
    stats_dtype: &DType,
    target_dtype: &DataType,
) -> Precision<ScalarValue> {
    let Some(stat_dtype) = stat.dtype(stats_dtype) else {
        return Precision::Absent;
    };

    value
        .and_then(|stat_value| {
            let scalar = Scalar::try_new(stat_dtype, Some(stat_value))
                .ok()?
                .try_to_df()
                .ok()?;
            scalar.cast_to(target_dtype).ok()
        })
        .to_df()
}

/// Read one NaN-skipping statistic (min, max or sum) and convert it to DataFusion, or `Absent` if it
/// does not apply to `dtype`, cannot be represented, or the column may hold NaN.
fn scalar_stat_to_df(
    stats_set: &StatsSet,
    stat: Stat,
    dtype: &DType,
) -> VortexPrecision<ScalarValue> {
    if !is_nan_free(stats_set, dtype) {
        return VortexPrecision::Absent;
    }

    stats_set.get(stat).and_then(|stat_value| {
        Scalar::try_new(stat.dtype(dtype)?, Some(stat_value))
            .ok()?
            .try_to_df()
            .ok()
    })
}

/// Whether `stats_set` proves the column holds no NaN.
pub(crate) fn is_nan_free(stats_set: &StatsSet, dtype: &DType) -> bool {
    !dtype.is_float()
        || stats_set.get_as::<u64>(Stat::NaNCount, &PType::U64.into()) == VortexPrecision::Exact(0)
}

/// Infer a singleton from exact bounds, excluding nulls and, for floats, NaNs.
pub(crate) fn constant_distinct_count(
    stats_set: &StatsSet,
    dtype: &DType,
    null_count: &Precision<usize>,
    min: &Precision<ScalarValue>,
    max: &Precision<ScalarValue>,
) -> Precision<usize> {
    match stats_set
        .get_as::<bool>(Stat::IsConstant, &DType::Bool(Nullability::NonNullable))
        .as_exact()
    {
        Some(true) => return Precision::Exact(1),
        Some(false) => return Precision::Absent,
        None => {}
    }

    // TODO: Replace this inference with IsConstant once file statistics aggregate and persist it.
    let supports_bounds = match dtype {
        DType::Bool(_)
        | DType::Primitive(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Decimal(..) => true,
        DType::Extension(ext) => ext.metadata_opt::<AnyTemporal>().is_some(),
        _ => false,
    };
    if !supports_bounds || *null_count != Precision::Exact(0) {
        return Precision::Absent;
    }

    // Float extrema skip NaNs, so equal extrema alone cannot prove a constant.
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
