// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::sync::Arc;
use std::sync::LazyLock;

use parking_lot::Mutex;
use vortex::aggregate_fn::AggregateFnRef;
use vortex::aggregate_fn::AggregateFnVTableExt;
use vortex::aggregate_fn::EmptyOptions;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::aggregate_fn::fns::max::Max;
use vortex::aggregate_fn::fns::min::Min;
use vortex::aggregate_fn::fns::nan_count::NanCount;
use vortex::aggregate_fn::fns::null_count::NullCount;
use vortex::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex::array::match_each_float_ptype;
use vortex::dtype::DType;
use vortex::dtype::FieldPath;
use vortex::dtype::StructFields;
use vortex::error::VortexExpect as _;
use vortex::error::VortexResult;
use vortex::error::vortex_panic;
use vortex::expr::stats::Precision;
use vortex::file::FileStatistics;
use vortex::file::multi::MultiFileSession;
use vortex::layout::layouts::file_stats::AggregateStats;
use vortex::scalar::Scalar;
use vortex::session::SessionExt as _;

use crate::SESSION;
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
        let min = stats
            .min
            .and_then(|scalar| scalar.try_to_duckdb_scalar().ok());
        // Vortex's max skips NaN, while DuckDB orders NaN above every other value.
        let max = if !dtype.is_float() || stats.nan_count == Some(0) {
            stats
                .max
                .and_then(|scalar| scalar.try_to_duckdb_scalar().ok())
        } else if stats.nan_count.is_some() {
            match_each_float_ptype!(dtype.as_ptype(), |F| {
                Scalar::primitive(F::NAN, dtype.nullability())
            })
            .try_to_duckdb_scalar()
            .ok()
        } else {
            None
        };

        let max_string_length = stats
            .max_string_length
            .map_or(0, |len| (1u64 << 63) | (len as u64));

        // Useful estimate if we didn't get null count stats
        let has_null = stats.has_null && dtype.is_nullable();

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

#[derive(Clone)]
pub struct ColumnStatisticsAggregate {
    pub min: Option<Scalar>,
    pub max: Option<Scalar>,
    pub max_string_length: Option<u32>,
    /// May be true if null count stat isn't present
    pub has_null: bool,
    pub nan_count: Option<u64>,
}

impl ColumnStatisticsAggregate {
    pub fn new(aggregates: &AggregateStats) -> Self {
        let exact = |aggregate_fn: AggregateFnRef| match aggregates.get(&aggregate_fn) {
            Precision::Exact(scalar) if !scalar.is_null() => Some(scalar),
            _ => None,
        };
        let exact_u64 = |aggregate_fn: AggregateFnRef| {
            exact(aggregate_fn).map(|scalar| {
                scalar
                    .as_primitive()
                    .typed_value::<u64>()
                    .vortex_expect("not a u64")
            })
        };

        let min = exact(Min.bind(NumericalAggregateOpts::skip_nans()));
        let max = exact(Max.bind(NumericalAggregateOpts::skip_nans()));

        // DuckDB's string length is u32
        let max_string_length = exact_u64(UncompressedSizeInBytes.bind(EmptyOptions))
            .and_then(|len| u32::try_from(len).ok());

        let has_null = exact_u64(NullCount.bind(EmptyOptions)).is_none_or(|count| count > 0);
        let nan_count = exact_u64(NanCount.bind(EmptyOptions));

        Self {
            min,
            max,
            max_string_length,
            has_null,
            nan_count,
        }
    }

    fn unknown() -> Self {
        Self {
            min: None,
            max: None,
            max_string_length: None,
            has_null: true,
            nan_count: None,
        }
    }

    fn merge(&mut self, other: Self) {
        self.min = merge_bound(self.min.take(), other.min, Ordering::Less);
        self.max = merge_bound(self.max.take(), other.max, Ordering::Greater);
        self.max_string_length = self
            .max_string_length
            .zip(other.max_string_length)
            .map(|(a, b)| a.max(b));
        self.has_null |= other.has_null;
        self.nan_count = self
            .nan_count
            .zip(other.nan_count)
            .map(|(a, b)| a.saturating_add(b));
    }
}

fn merge_bound(a: Option<Scalar>, b: Option<Scalar>, keep: Ordering) -> Option<Scalar> {
    let (a, b) = (a?, b?);
    if a.partial_cmp(&b)? == keep {
        Some(a)
    } else {
        Some(b)
    }
}

/// The statistics of each column of a set of files, merged from their cached footers.
pub struct MergedStatistics {
    fields: StructFields,
    stats: Vec<ColumnStatisticsAggregate>,
}

impl MergedStatistics {
    /// The statistics of the column called `name`.
    ///
    /// The distinct count of each file says little about the count of all files, so it is left
    /// unknown.
    pub fn column(&self, name: &str) -> Option<ColumnStatistics> {
        let index = self.fields.find(name)?;
        let dtype = self.fields.field_by_index(index)?;
        match ColumnStatistics::try_from(self.stats[index].clone(), dtype) {
            Ok(stats) => Some(stats),
            Err(e) => vortex_panic!(e),
        }
    }
}

/// Merged statistics with the file statistics they were merged from.
struct CachedStatistics {
    /// Held so their `Arc` allocations stay live and `Arc::ptr_eq` detects footer replacement.
    files: Vec<FileStatistics>,
    merged: Arc<MergedStatistics>,
}

/// The number of file sets whose merged statistics are kept.
const MAX_CACHED_FILE_SETS: usize = 64;

/// Merged statistics cached by the identity of the file statistics they were merged from.
///
/// DuckDB asks for the statistics of every column of a scan while it orders joins, before it
/// removes unused columns, so merging them for every query would cost a pass over all the columns
/// of all the files.
static MERGED_CACHE: LazyLock<Mutex<Vec<CachedStatistics>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

/// The statistics of the columns of the files at `paths`, if the footers of all of them are
/// cached and have statistics.
pub fn merged_statistics(paths: &[&str]) -> Option<Arc<MergedStatistics>> {
    if paths.is_empty() {
        return None;
    }
    let session = SESSION
        .get_opt::<MultiFileSession>()
        .vortex_expect("MultiFileSession not found");
    let footers = paths
        .iter()
        .map(|path| session.get_footer(path))
        .collect::<Option<Vec<_>>>()?;
    let files = footers
        .iter()
        .map(|footer| footer.statistics().cloned())
        .collect::<Option<Vec<_>>>()?;

    let mut cache = MERGED_CACHE.lock();
    if let Some(cached) = cache.iter().find(|cached| {
        cached.files.len() == files.len()
            && cached
                .files
                .iter()
                .zip(&files)
                .all(|(a, b)| Arc::ptr_eq(a.aggregates(), b.aggregates()))
    }) {
        return Some(Arc::clone(&cached.merged));
    }

    let (first, rest) = footers.split_first()?;
    let fields = first.dtype().as_struct_fields_opt()?.clone();
    if rest.iter().any(|footer| footer.dtype() != first.dtype()) {
        return None;
    }
    let field_paths: Vec<_> = fields
        .names()
        .iter()
        .map(|name| FieldPath::from_name(name.clone()))
        .collect();
    let column_agg = |file: &FileStatistics, path: &FieldPath| {
        file.get_by_path(path)
            .map_or_else(ColumnStatisticsAggregate::unknown, |(agg, _)| {
                ColumnStatisticsAggregate::new(agg)
            })
    };
    let (first_file, rest_files) = files.split_first()?;
    let mut stats: Vec<_> = field_paths
        .iter()
        .map(|path| column_agg(first_file, path))
        .collect();
    for file in rest_files {
        for (merged, path) in stats.iter_mut().zip(&field_paths) {
            merged.merge(column_agg(file, path));
        }
    }
    let merged = Arc::new(MergedStatistics { fields, stats });

    if cache.len() >= MAX_CACHED_FILE_SETS {
        cache.clear();
    }
    cache.push(CachedStatistics {
        files,
        merged: Arc::clone(&merged),
    });
    Some(merged)
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use vortex::aggregate_fn::AggregateFnVTableExt;
    use vortex::aggregate_fn::EmptyOptions;
    use vortex::aggregate_fn::NumericalAggregateOpts;
    use vortex::aggregate_fn::fns::max::Max;
    use vortex::aggregate_fn::fns::min::Min;
    use vortex::aggregate_fn::fns::nan_count::NanCount;
    use vortex::aggregate_fn::fns::null_count::NullCount;
    use vortex::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::expr::stats::Precision;
    use vortex::layout::layouts::file_stats::AggregateStat;
    use vortex::layout::layouts::file_stats::AggregateStats;
    use vortex::scalar::Scalar;

    use super::*;
    use crate::ffi::duckdb_scan_merged_statistics;

    fn i32_stats(min: Option<i32>, max: Option<i32>, null_count: Option<u64>) -> AggregateStats {
        let mut stats = Vec::new();
        let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        if let Some(min) = min {
            stats.push(AggregateStat::from_value(
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::primitive(min, Nullability::Nullable)),
            ));
        } else {
            stats.push(AggregateStat::from_value(
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::null(dtype.clone())),
            ));
        }
        if let Some(max) = max {
            stats.push(AggregateStat::from_value(
                Max.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::primitive(max, Nullability::Nullable)),
            ));
        } else {
            stats.push(AggregateStat::from_value(
                Max.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::null(dtype)),
            ));
        }
        if let Some(null_count) = null_count {
            stats.push(AggregateStat::from_value(
                NullCount.bind(EmptyOptions),
                Precision::exact(Scalar::primitive(null_count, Nullability::NonNullable)),
            ));
        }
        AggregateStats::new(stats)
    }

    #[test]
    fn null_min_max_scalars_are_ignored() {
        let agg = ColumnStatisticsAggregate::new(&i32_stats(None, None, Some(3)));
        assert!(agg.min.is_none());
        assert!(agg.max.is_none());
        assert!(agg.has_null);
    }

    #[test]
    fn merge_bounds_across_files() {
        let mut a = ColumnStatisticsAggregate::new(&i32_stats(Some(10), Some(20), Some(0)));
        let b = ColumnStatisticsAggregate::new(&i32_stats(Some(3), Some(15), Some(0)));
        a.merge(b);

        assert_eq!(a.min, Some(Scalar::primitive(3i32, Nullability::Nullable)));
        assert_eq!(a.max, Some(Scalar::primitive(20i32, Nullability::Nullable)));
        assert!(!a.has_null);
    }

    #[test]
    fn merge_with_all_null_file_drops_bounds() {
        let mut a = ColumnStatisticsAggregate::new(&i32_stats(Some(1), Some(5), Some(0)));
        let all_null = ColumnStatisticsAggregate::new(&i32_stats(None, None, Some(2)));
        a.merge(all_null);

        assert!(a.min.is_none());
        assert!(a.max.is_none());
        assert!(a.has_null);
    }

    #[test]
    fn merge_float_nan_and_string_length() {
        let mut a = ColumnStatisticsAggregate::new(&AggregateStats::new(vec![
            AggregateStat::from_value(
                NanCount.bind(EmptyOptions),
                Precision::exact(Scalar::primitive(0u64, Nullability::NonNullable)),
            ),
            AggregateStat::from_value(
                UncompressedSizeInBytes.bind(EmptyOptions),
                Precision::exact(Scalar::primitive(12u64, Nullability::NonNullable)),
            ),
        ]));
        let b = ColumnStatisticsAggregate::new(&AggregateStats::new(vec![
            AggregateStat::from_value(
                NanCount.bind(EmptyOptions),
                Precision::exact(Scalar::primitive(2u64, Nullability::NonNullable)),
            ),
            AggregateStat::from_value(
                UncompressedSizeInBytes.bind(EmptyOptions),
                Precision::exact(Scalar::primitive(40u64, Nullability::NonNullable)),
            ),
        ]));
        a.merge(b);

        assert_eq!(a.nan_count, Some(2));
        assert_eq!(a.max_string_length, Some(40));
    }

    #[test]
    fn ffi_merged_statistics_handles_empty_and_null_inputs() {
        assert!(unsafe { duckdb_scan_merged_statistics(ptr::null(), ptr::null(), 0) }.is_null());
        assert!(unsafe { duckdb_scan_merged_statistics(ptr::null(), ptr::null(), 1) }.is_null());
    }
}
