// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Footer-only merging for the Java multi-file statistics API.

use jni::Env;
use jni::objects::JObjectArray;
use vortex::array::scalar::Scalar;
use vortex::dtype::DType;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::expr::stats::LowerBound;
use vortex::expr::stats::Precision;
use vortex::expr::stats::StatBound;
use vortex::expr::stats::UpperBound;
use vortex::file::Footer;

use super::ColumnStatistics;
use super::checked_jlong;
use super::compressed_column_sizes;
use super::statistics_to_java;
use crate::errors::JNIError;

/// Accumulates statistics without retaining files or reading column data.
#[derive(Default)]
pub(crate) struct MergedFileStatistics {
    dtype: Option<DType>,
    row_count: u64,
    column_sizes: Vec<u64>,
    statistics: Vec<ColumnStatistics>,
}

impl MergedFileStatistics {
    pub(crate) fn push(
        &mut self,
        footer: &Footer,
        statistics: Vec<ColumnStatistics>,
    ) -> VortexResult<()> {
        let column_sizes = compressed_column_sizes(footer)?;
        vortex_ensure_eq!(column_sizes.len(), statistics.len());

        if let Some(dtype) = &self.dtype {
            vortex_ensure_eq!(
                dtype,
                footer.dtype(),
                "cannot merge statistics of different schemas"
            );
            for (total, size) in self.column_sizes.iter_mut().zip(column_sizes) {
                *total = checked_sum(*total, size, "compressed column size")?;
            }
            self.statistics = std::mem::take(&mut self.statistics)
                .into_iter()
                .zip(statistics)
                .map(|(left, right)| merge_column(left, right))
                .collect::<VortexResult<_>>()?;
            self.row_count = checked_sum(self.row_count, footer.row_count(), "row count")?;
        } else {
            self.dtype = Some(footer.dtype().clone());
            self.row_count = footer.row_count();
            self.column_sizes = column_sizes;
            self.statistics = statistics;
        }
        Ok(())
    }

    pub(crate) fn into_java<'local>(
        self,
        env: &mut Env<'local>,
    ) -> Result<JObjectArray<'local>, JNIError> {
        statistics_to_java(env, self.row_count, self.column_sizes, self.statistics)
    }
}

fn checked_sum(left: u64, right: u64, name: &str) -> VortexResult<u64> {
    let sum = left
        .checked_add(right)
        .ok_or_else(|| vortex_err!("{name} overflow"))?;
    checked_jlong(sum, name)?;
    Ok(sum)
}

fn merge_count(
    left: Precision<Scalar>,
    right: Precision<Scalar>,
    name: &str,
) -> VortexResult<Precision<Scalar>> {
    left.zip(right)
        .map(|(left, right)| {
            checked_sum(u64::try_from(&left)?, u64::try_from(&right)?, name).map(Scalar::from)
        })
        .transpose()
}

fn merge_bound<B: StatBound<Scalar>>(
    left: Precision<Scalar>,
    right: Precision<Scalar>,
) -> Precision<Scalar> {
    // A known null aggregate (e.g. an all-null column) is an identity for min/max.
    // Missing statistics are different: they leave the combined bound unknown.
    if matches!(&left, Precision::Exact(value) if value.is_null()) {
        return right;
    }
    if matches!(&right, Precision::Exact(value) if value.is_null()) {
        return left;
    }
    B::lift(left)
        .union(&B::lift(right))
        .map_or(Precision::Absent, StatBound::into_value)
}

fn merge_column(left: ColumnStatistics, right: ColumnStatistics) -> VortexResult<ColumnStatistics> {
    Ok(ColumnStatistics {
        null_count: merge_count(left.null_count, right.null_count, "null count")?,
        nan_count: merge_count(left.nan_count, right.nan_count, "NaN count")?,
        min: merge_bound::<LowerBound<Scalar>>(left.min, right.min),
        max: merge_bound::<UpperBound<Scalar>>(left.max, right.max),
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use vortex::aggregate_fn::AggregateFnVTableExt;
    use vortex::aggregates::bounded_max::BoundedMax;
    use vortex::aggregates::bounded_max::BoundedMaxOptions;
    use vortex::aggregates::bounded_max::make_bounded_max_partial_dtype;
    use vortex::aggregates::bounded_min::BoundedMin;
    use vortex::aggregates::bounded_min::BoundedMinOptions;
    use vortex::aggregates::stat_aggregate_fn;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::expr::stats::Stat;
    use vortex::layout::layouts::file_stats::AggregateStat;
    use vortex::layout::layouts::file_stats::AggregateStats;

    use super::*;

    #[test]
    fn counts_preserve_missing_and_inexact_statistics() -> VortexResult<()> {
        assert_eq!(
            merge_count(Precision::exact(2u64), Precision::exact(3u64), "null count")?,
            Precision::exact(5u64)
        );
        assert_eq!(
            merge_count(Precision::exact(2u64), Precision::Absent, "null count")?,
            Precision::Absent
        );
        assert_eq!(
            merge_count(Precision::inexact(2u64), Precision::exact(3u64), "null count")?,
            Precision::inexact(5u64)
        );
        Ok(())
    }

    #[test]
    fn counts_reject_overflow() {
        assert!(checked_sum(i64::MAX as u64, 1, "row count").is_err());
        assert!(checked_sum(u64::MAX, 1, "compressed column size").is_err());
        assert!(
            merge_count(
                Precision::exact(i64::MAX as u64),
                Precision::exact(1u64),
                "null count"
            )
            .is_err()
        );
    }

    #[test]
    fn empty_file_counts_are_order_independent() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        for first in [true, false] {
            let mut left = ColumnStatistics::from_aggregates(None);
            let mut right = ColumnStatistics::from_aggregates(None);
            let recorded = if first { &mut left } else { &mut right };
            recorded.null_count = Precision::exact(0u64);
            recorded.nan_count = Precision::exact(0u64);
            left.restore_empty_statistics(&dtype, 0)?;
            right.restore_empty_statistics(&dtype, 0)?;

            let merged = merge_column(left, right)?;
            assert_eq!(merged.null_count, Precision::exact(0u64));
            assert_eq!(merged.nan_count, Precision::exact(0u64));
        }
        Ok(())
    }

    #[test]
    fn all_null_or_nan_preserves_bounds_with_partial_stats() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        let null = Scalar::null(dtype.clone());
        let mut all_nan = ColumnStatistics::from_aggregates(None);
        all_nan.nan_count = Precision::exact(2u64);
        let mut all_null = ColumnStatistics::from_aggregates(None);
        all_null.null_count = Precision::exact(2u64);
        all_null.min = Precision::Exact(null.clone());

        let mut columns = vec![all_nan, all_null];
        for stat in [Stat::Min, Stat::Max] {
            let aggregate_fn = stat_aggregate_fn(stat)
                .ok_or_else(|| vortex_err!("missing aggregate for {stat}"))?;
            let aggregate = AggregateStat::try_from_partial(aggregate_fn, null.clone(), &dtype)?;
            let aggregates = AggregateStats::new(vec![aggregate]);
            columns.push(ColumnStatistics::from_aggregates(Some(&aggregates)));
        }

        for mut column in columns {
            column.restore_empty_statistics(&dtype, 2)?;
            let mut values = ColumnStatistics::from_aggregates(None);
            values.min = Precision::exact(1.0f64);
            values.max = Precision::exact(10.0f64);
            let merged = merge_column(column, values)?;
            assert_eq!(merged.min, Precision::exact(1.0f64));
            assert_eq!(merged.max, Precision::exact(10.0f64));
        }
        Ok(())
    }

    #[test]
    fn bounded_string_stats_distinguish_empty_from_unknown() -> VortexResult<()> {
        let dtype = DType::Utf8(Nullability::Nullable);
        let max_bytes = NonZeroUsize::MIN;
        let min = BoundedMin.bind(BoundedMinOptions { max_bytes });
        let max = BoundedMax.bind(BoundedMaxOptions { max_bytes });
        let max_dtype = make_bounded_max_partial_dtype(&dtype);
        let null = Scalar::null(dtype.clone());
        let unknown = Scalar::struct_(
            max_dtype.clone(),
            [null.clone(), Scalar::bool(true, Nullability::NonNullable)],
        );
        let value = Precision::Exact(Scalar::utf8("a", Nullability::Nullable));

        for (function, partial, expected) in [
            (min, null, value.clone()),
            (max.clone(), Scalar::null(max_dtype), value.clone()),
            (max, unknown, Precision::Absent),
        ] {
            let aggregate = AggregateStat::try_from_partial(function, partial, &dtype)?;
            let aggregates = AggregateStats::new(vec![aggregate]);
            let mut column = ColumnStatistics::from_aggregates(Some(&aggregates));
            column.restore_empty_statistics(&dtype, 1)?;
            let mut values = ColumnStatistics::from_aggregates(None);
            values.min = value.clone();
            values.max = value.clone();

            let merged = merge_column(column, values)?;
            assert_eq!(merged.min, expected);
            assert_eq!(merged.max, expected);
        }
        Ok(())
    }

    #[test]
    fn missing_bounds_stay_unknown_without_exact_counts() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        let mut column = ColumnStatistics {
            null_count: Precision::exact(1u64),
            nan_count: Precision::inexact(1u64),
            min: Precision::Absent,
            max: Precision::Absent,
        };
        column.restore_empty_statistics(&dtype, 2)?;
        let values = ColumnStatistics {
            null_count: Precision::exact(0u64),
            nan_count: Precision::exact(1u64),
            min: Precision::exact(7.0f64),
            max: Precision::exact(7.0f64),
        };
        let merged = merge_column(column, values)?;
        assert!(merged.min.is_absent());
        assert!(merged.max.is_absent());
        assert!(merged.nan_count.as_exact().is_none());
        Ok(())
    }

    #[test]
    fn bounds_distinguish_null_from_missing() {
        let null = Precision::Exact(Scalar::null(DType::Primitive(
            PType::I32,
            Nullability::Nullable,
        )));
        let value = Precision::exact(7i32);
        assert_eq!(
            merge_bound::<LowerBound<Scalar>>(null.clone(), value.clone()),
            value
        );
        assert_eq!(
            merge_bound::<UpperBound<Scalar>>(value.clone(), null.clone()),
            value
        );
        assert_eq!(
            merge_bound::<LowerBound<Scalar>>(null.clone(), null.clone()),
            null
        );
        assert_eq!(
            merge_bound::<LowerBound<Scalar>>(value.clone(), Precision::Absent),
            Precision::Absent
        );
        assert_eq!(
            merge_bound::<UpperBound<Scalar>>(Precision::Absent, value),
            Precision::Absent
        );
    }

    #[test]
    fn bounds_preserve_precision() {
        assert_eq!(
            merge_bound::<LowerBound<Scalar>>(Precision::inexact(2i32), Precision::exact(3i32)),
            Precision::inexact(2i32)
        );
        assert_eq!(
            merge_bound::<UpperBound<Scalar>>(Precision::inexact(2i32), Precision::exact(3i32)),
            Precision::exact(3i32)
        );
    }

    #[test]
    fn bounds_use_vortex_scalar_ordering() {
        // UTF-8 order differs from Java UTF-16 String.compareTo for these code points.
        let bmp = Precision::Exact(Scalar::utf8("\u{e000}", Nullability::NonNullable));
        let supplementary = Precision::Exact(Scalar::utf8("\u{10000}", Nullability::NonNullable));
        assert_eq!(
            merge_bound::<LowerBound<Scalar>>(bmp.clone(), supplementary.clone()),
            bmp
        );
        assert_eq!(
            merge_bound::<UpperBound<Scalar>>(bmp, supplementary.clone()),
            supplementary
        );
        assert_eq!(
            merge_bound::<UpperBound<Scalar>>(
                Precision::exact(i64::MAX as u64),
                Precision::exact(u64::MAX)
            ),
            Precision::exact(u64::MAX)
        );
    }
}
