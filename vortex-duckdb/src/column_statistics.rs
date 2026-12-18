// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::aggregate_fn::AggregateFnRef;
use vortex::aggregate_fn::AggregateFnVTableExt;
use vortex::aggregate_fn::EmptyOptions;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::aggregates::max::Max;
use vortex::aggregates::min::Min;
use vortex::aggregates::nan_count::NanCount;
use vortex::aggregates::null_count::NullCount;
use vortex::aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex::array::match_each_float_ptype;
use vortex::array::scalar_fn::builtin::operators::contains_float;
use vortex::dtype::DType;
use vortex::error::VortexExpect as _;
use vortex::error::VortexResult;
use vortex::expr::stats::Precision;
use vortex::layout::layouts::file_stats::AggregateStats;
use vortex::scalar::Scalar;
use vortex::scalar::ScalarValue;

use crate::convert::ToDuckDBScalar as _;
use crate::duckdb::LogicalType;
use crate::duckdb::Value;

#[derive(Debug)]
pub struct ColumnStatistics {
    pub min: Option<Value>,
    pub max: Option<Value>,
    pub max_string_length: u64,
    pub has_null: bool,
    pub logical_type: LogicalType,
}

impl ColumnStatistics {
    pub fn try_from(stats: ColumnStatisticsAggregate, dtype: DType) -> VortexResult<Self> {
        let to_value = |value: ScalarValue| {
            Scalar::try_new(dtype.clone(), Some(value))
                .and_then(|scalar| scalar.try_to_duckdb_scalar())
                .ok()
        };

        let max_string_length = stats
            .max_string_length
            .map_or(0, |len| (1u64 << 63) | (len as u64));

        // Useful estimate if we didn't get null count stats
        let has_null = stats.has_null && dtype.is_nullable();

        let (min, max) = stats.into_bounds(&dtype);
        let min = min.and_then(to_value);
        let max = max.and_then(to_value);
        let logical_type = LogicalType::try_from(dtype)?;

        Ok(Self {
            min,
            max,
            max_string_length,
            has_null,
            logical_type,
        })
    }
}

#[derive(Default)]
pub struct ColumnStatisticsAggregate {
    pub min: Option<ScalarValue>,
    pub max: Option<ScalarValue>,
    pub max_string_length: Option<u32>,
    /// May be true if null count stat isn't present
    pub has_null: bool,
    pub nan_count: Option<u64>,
}

impl ColumnStatisticsAggregate {
    /// Returns the bounds DuckDB can use for the logical column.
    ///
    /// DuckDB orders NaN above every number. Vortex skips NaNs, so a stored minimum remains
    /// valid even when the NaN count is unknown. Any positive count makes NaN the maximum.
    fn into_bounds(self, dtype: &DType) -> (Option<ScalarValue>, Option<ScalarValue>) {
        if !contains_float(dtype) {
            return (self.min, self.max);
        }

        // Only primitive floats have a NaN count. For nested types and extensions, either
        // bound could omit a value that contains a NaN.
        if !dtype.is_float() {
            return (None, None);
        }

        let max = match self.nan_count {
            None => None,
            Some(0) => self.max,
            Some(_) => Some(match_each_float_ptype!(dtype.as_ptype(), |F| {
                ScalarValue::from(F::NAN)
            })),
        };

        (self.min, max)
    }

    pub fn new(aggregates: &AggregateStats) -> Self {
        let exact = |aggregate_fn: AggregateFnRef| match aggregates.get(&aggregate_fn) {
            Precision::Exact(value) => value.into_value(),
            _ => None,
        };

        let min = exact(Min.bind(NumericalAggregateOpts::skip_nans()));
        let max = exact(Max.bind(NumericalAggregateOpts::skip_nans()));

        // DuckDB's string length is u32
        let max_string_length =
            exact(UncompressedSizeInBytes.bind(EmptyOptions)).and_then(|value| {
                u32::try_from(value.as_primitive().as_u64().vortex_expect("not a u64")).ok()
            });

        let has_null = exact(NullCount.bind(EmptyOptions))
            .is_none_or(|count| count.as_primitive().as_u64().vortex_expect("not a u64") > 0);

        let nan_count = exact(NanCount.bind(EmptyOptions))
            .map(|count| count.as_primitive().as_u64().vortex_expect("not a u64"));

        Self {
            min,
            max,
            max_string_length,
            has_null,
            nan_count,
        }
    }
}
