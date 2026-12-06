// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! NDV-aware Split-Block Bloom Filter planning and `WriterPropertiesBuilder` integration.
//!
//! Standard `parquet-rs` defaults Bloom filter sizing to `max_row_group_row_count` (`1,048,576`,
//! allocating ~1.2 MiB per column during write). Sizing each column's filter from its profiled
//! row-group distinct count shrinks memory and filter bytes by 10x–100x on moderate-cardinality
//! ID and string columns while skipping types and cardinalities where Bloom filters add little
//! pruning value.

use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::Date32Type;
use arrow_array::types::Date64Type;
use arrow_array::types::Decimal32Type;
use arrow_array::types::Decimal64Type;
use arrow_array::types::Decimal128Type;
use arrow_array::types::Decimal256Type;
use arrow_array::types::DurationMicrosecondType;
use arrow_array::types::DurationMillisecondType;
use arrow_array::types::DurationNanosecondType;
use arrow_array::types::DurationSecondType;
use arrow_array::types::Float16Type;
use arrow_array::types::Float32Type;
use arrow_array::types::Float64Type;
use arrow_array::types::Int8Type;
use arrow_array::types::Int16Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_array::types::Time32MillisecondType;
use arrow_array::types::Time32SecondType;
use arrow_array::types::Time64MicrosecondType;
use arrow_array::types::Time64NanosecondType;
use arrow_array::types::TimestampMicrosecondType;
use arrow_array::types::TimestampMillisecondType;
use arrow_array::types::TimestampNanosecondType;
use arrow_array::types::TimestampSecondType;
use arrow_array::types::UInt8Type;
use arrow_array::types::UInt16Type;
use arrow_array::types::UInt32Type;
use arrow_array::types::UInt64Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::TimeUnit;
use hashbrown::HashMap;
use hashbrown::HashSet;
use parquet::file::properties::WriterPropertiesBuilder;
use parquet::schema::types::ColumnPath;
use rustc_hash::FxBuildHasher;
use rustc_hash::FxHasher;

use crate::error::Result;
use crate::error::SteelmanError;

/// Default target false-positive probability for [`BloomFilterConfig::Auto`].
pub const DEFAULT_AUTO_BLOOM_FPP: f64 = 0.01;

/// Default minimum estimated distinct count before [`BloomFilterConfig::Auto`] emits a filter.
pub const DEFAULT_AUTO_BLOOM_MIN_NDV: u64 = 64;

/// Default maximum `ndv / non_null_rows` ratio for [`BloomFilterConfig::Auto`].
pub const DEFAULT_AUTO_BLOOM_MAX_NDV_RATIO: f64 = 0.75;

/// Row count below which standalone cardinality estimation counts exact distinct values.
const EXACT_NDV_ROW_THRESHOLD: usize = 16_384;

/// Number of evenly-spaced contiguous windows sampled for standalone cardinality estimation.
const SAMPLED_NDV_STRATA: usize = 8;

/// Target total rows sampled for standalone cardinality estimation on large row groups.
const SAMPLED_NDV_ROWS: usize = 4_096;

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// Policy controlling Split-Block Bloom Filter generation per row group.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum BloomFilterConfig {
    /// Do not write Bloom filters (default, optimal for pure compression benchmarks).
    #[default]
    Off,
    /// Write NDV-sized Bloom filters for explicitly named columns (top-level field names or
    /// dot-separated Parquet leaf paths).
    Columns {
        /// Column names or dot-separated leaf paths to index with Bloom filters.
        columns: Vec<String>,
        /// Target false-positive probability in `(0.0, 1.0)`.
        fpp: f64,
    },
    /// Automatically write NDV-sized Bloom filters on eligible columns whose distinct count lies
    /// within `[min_ndv, max_ndv_ratio * non_null_rows]`.
    Auto {
        /// Target false-positive probability in `(0.0, 1.0)`.
        fpp: f64,
        /// Minimum estimated distinct count required to justify a Bloom filter.
        min_ndv: u64,
        /// Maximum allowed ratio `estimated_ndv / non_null_rows` in `(0.0, 1.0]`.
        max_ndv_ratio: f64,
    },
}

impl BloomFilterConfig {
    /// Disable Bloom filter generation.
    pub fn off() -> Self {
        Self::Off
    }

    /// Enable NDV-sized Bloom filters on specific columns with target false-positive probability
    /// `fpp`.
    pub fn columns(columns: impl IntoIterator<Item = impl Into<String>>, fpp: f64) -> Self {
        Self::Columns {
            columns: columns.into_iter().map(Into::into).collect(),
            fpp,
        }
    }

    /// Enable automatic NDV-aware Bloom filters with default thresholds (`fpp = 0.01`,
    /// `min_ndv = 64`, `max_ndv_ratio = 0.75`).
    pub fn auto() -> Self {
        Self::Auto {
            fpp: DEFAULT_AUTO_BLOOM_FPP,
            min_ndv: DEFAULT_AUTO_BLOOM_MIN_NDV,
            max_ndv_ratio: DEFAULT_AUTO_BLOOM_MAX_NDV_RATIO,
        }
    }

    /// Returns `true` when Bloom filter generation is disabled.
    pub fn is_off(&self) -> bool {
        matches!(self, Self::Off)
    }

    /// Validate all configuration parameters, rejecting invalid probabilities or bounds.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Off => Ok(()),
            Self::Columns { columns, fpp } => {
                validate_fpp(*fpp)?;
                if columns.iter().any(String::is_empty) {
                    return Err(SteelmanError::InvalidArgument(
                        "bloom filter column name must not be empty".to_string(),
                    ));
                }
                Ok(())
            }
            Self::Auto {
                fpp,
                min_ndv,
                max_ndv_ratio,
            } => {
                validate_fpp(*fpp)?;
                if *min_ndv == 0 {
                    return Err(SteelmanError::InvalidArgument(
                        "bloom filter min_ndv must be greater than 0".to_string(),
                    ));
                }
                if !max_ndv_ratio.is_finite() || *max_ndv_ratio <= 0.0 || *max_ndv_ratio > 1.0 {
                    return Err(SteelmanError::InvalidArgument(format!(
                        "bloom filter max_ndv_ratio ({max_ndv_ratio}) must be finite and in (0.0, 1.0]"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Cardinality profile for a single Parquet leaf column in a row group.
#[derive(Debug, Clone)]
pub struct ColumnCardinality {
    /// Parquet column path of the leaf column.
    pub column_path: ColumnPath,
    /// Name of the enclosing top-level Arrow field.
    pub top_level_name: String,
    /// Arrow leaf data type.
    pub data_type: DataType,
    /// Number of non-null values in the row group for this leaf column.
    pub non_null_count: u64,
    /// Estimated (or exact) distinct non-null values in the row group.
    pub estimated_ndv: u64,
    /// Whether `estimated_ndv` was counted exactly across every value in the row group.
    pub is_exact: bool,
}

/// Resolved Split-Block Bloom Filter configuration for a single leaf column chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnBloomFilterSpec {
    /// Parquet column path of the leaf column.
    pub column_path: ColumnPath,
    /// Target false-positive probability.
    pub fpp: f64,
    /// NDV passed to `WriterPropertiesBuilder::set_column_bloom_filter_max_ndv`.
    pub ndv: u64,
}

/// Returns `true` if `data_type` is useful for automatic Split-Block Bloom Filter indexing.
///
/// Skips booleans, floating-point types (where exact equality predicates are rare and `-0.0`/`NaN`
/// semantics differ), null-only types, intervals, and non-leaf containers.
pub fn is_bloom_eligible_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Timestamp(..)
        | DataType::Duration(_)
        | DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => true,
        DataType::Dictionary(_, value_type) => is_bloom_eligible_type(value_type),
        _ => false,
    }
}

/// Compute the `max_ndv` value passed to `parquet-rs` for a column's Split-Block Bloom Filter.
///
/// Adds 25% headroom for sampled estimates (clamped to `non_null_count`) so sampling error never
/// degrades FPP, while `parquet-rs` folds down any excess blocks to the target FPP on flush.
pub fn size_bloom_ndv(estimated_ndv: u64, non_null_count: u64, is_exact: bool) -> u64 {
    let upper = non_null_count.max(1);
    if is_exact {
        estimated_ndv.clamp(1, upper)
    } else {
        let with_headroom = estimated_ndv
            .saturating_add(estimated_ndv.div_ceil(4))
            .max(1);
        with_headroom.min(upper)
    }
}

/// Plan per-leaf-column Split-Block Bloom Filters from `config` and row-group cardinalities.
pub fn plan_bloom_filters(
    config: &BloomFilterConfig,
    columns: &[ColumnCardinality],
) -> Result<Vec<ColumnBloomFilterSpec>> {
    config.validate()?;

    match config {
        BloomFilterConfig::Off => Ok(Vec::new()),
        BloomFilterConfig::Columns {
            columns: requested,
            fpp,
        } => {
            if requested.is_empty() {
                return Ok(Vec::new());
            }

            let mut matched_paths =
                FxHashSet::with_capacity_and_hasher(requested.len(), FxBuildHasher);
            let mut specs = Vec::with_capacity(requested.len());

            for name in requested {
                let mut found_any = false;
                for col in columns {
                    if col.column_path.string() == *name || col.top_level_name == *name {
                        found_any = true;
                        let genuinely_all_null = col.is_exact && col.non_null_count == 0;
                        if !genuinely_all_null && matched_paths.insert(col.column_path.clone()) {
                            specs.push(ColumnBloomFilterSpec {
                                column_path: col.column_path.clone(),
                                fpp: *fpp,
                                ndv: size_bloom_ndv(
                                    col.estimated_ndv.max(1),
                                    col.non_null_count.max(1),
                                    col.is_exact,
                                ),
                            });
                        }
                    }
                }
                if !found_any {
                    return Err(SteelmanError::InvalidArgument(format!(
                        "bloom filter column '{name}' not found in schema"
                    )));
                }
            }
            Ok(specs)
        }
        BloomFilterConfig::Auto {
            fpp,
            min_ndv,
            max_ndv_ratio,
        } => {
            let mut specs = Vec::new();
            for col in columns {
                if !is_bloom_eligible_type(&col.data_type) || col.non_null_count == 0 {
                    continue;
                }
                if col.estimated_ndv < *min_ndv {
                    continue;
                }
                #[expect(clippy::cast_precision_loss)]
                let ndv_ratio = (col.estimated_ndv as f64) / (col.non_null_count as f64);
                if ndv_ratio > *max_ndv_ratio {
                    continue;
                }
                specs.push(ColumnBloomFilterSpec {
                    column_path: col.column_path.clone(),
                    fpp: *fpp,
                    ndv: size_bloom_ndv(col.estimated_ndv, col.non_null_count, col.is_exact),
                });
            }
            Ok(specs)
        }
    }
}

/// Apply resolved [`ColumnBloomFilterSpec`]s to a Parquet [`WriterPropertiesBuilder`].
pub fn apply_bloom_filters(
    mut builder: WriterPropertiesBuilder,
    specs: &[ColumnBloomFilterSpec],
) -> WriterPropertiesBuilder {
    for spec in specs {
        builder = builder
            .set_column_bloom_filter_enabled(spec.column_path.clone(), true)
            .set_column_bloom_filter_fpp(spec.column_path.clone(), spec.fpp)
            .set_column_bloom_filter_max_ndv(spec.column_path.clone(), spec.ndv);
    }
    builder
}

/// Estimate leaf-column cardinalities directly from a row group's `RecordBatch`es.
///
/// Counts exact distinct values when the row group has at most 16,384 rows, and uses evenly
/// spaced sampling with Chao1 distinct estimation for larger row groups.
pub fn estimate_column_cardinalities(
    schema: &Schema,
    batches: &[RecordBatch],
) -> Result<Vec<ColumnCardinality>> {
    let mut leaf_descriptors = Vec::new();
    for field in schema.fields() {
        let mut path = vec![field.name().clone()];
        collect_leaf_descriptors(field, field.name(), &mut path, &mut leaf_descriptors);
    }

    let num_leaves = leaf_descriptors.len();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if num_leaves == 0 || total_rows == 0 {
        return Ok(leaf_descriptors
            .into_iter()
            .map(|desc| ColumnCardinality {
                column_path: desc.column_path,
                top_level_name: desc.top_level_name,
                data_type: desc.data_type,
                non_null_count: 0,
                estimated_ndv: 0,
                is_exact: true,
            })
            .collect());
    }

    let mut per_leaf_arrays: Vec<Vec<ArrayRef>> =
        vec![Vec::with_capacity(batches.len()); num_leaves];
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let mut batch_leaves = Vec::with_capacity(num_leaves);
        for column in batch.columns() {
            collect_leaf_arrays(column, &mut batch_leaves)?;
        }
        if batch_leaves.len() != num_leaves {
            return Err(SteelmanError::InvalidArgument(format!(
                "batch produced {} leaf columns, expected {num_leaves}",
                batch_leaves.len()
            )));
        }
        for (leaf_idx, array) in batch_leaves.into_iter().enumerate() {
            per_leaf_arrays[leaf_idx].push(array);
        }
    }

    let mut out = Vec::with_capacity(num_leaves);
    for (desc, arrays) in leaf_descriptors.into_iter().zip(per_leaf_arrays) {
        let (non_null_count, estimated_ndv, is_exact) = estimate_leaf_ndv(&arrays);
        out.push(ColumnCardinality {
            column_path: desc.column_path,
            top_level_name: desc.top_level_name,
            data_type: desc.data_type,
            non_null_count,
            estimated_ndv,
            is_exact,
        });
    }
    Ok(out)
}

/// Convenience helper: estimate cardinalities for `batches` and build the resolved
/// [`ColumnBloomFilterSpec`]s according to `config`.
pub fn plan_bloom_filters_for_batches(
    schema: &Schema,
    batches: &[RecordBatch],
    config: &BloomFilterConfig,
) -> Result<Vec<ColumnBloomFilterSpec>> {
    config.validate()?;
    if config.is_off() {
        return Ok(Vec::new());
    }
    let cardinalities = estimate_column_cardinalities(schema, batches)?;
    plan_bloom_filters(config, &cardinalities)
}

fn validate_fpp(fpp: f64) -> Result<()> {
    if !fpp.is_finite() || fpp <= 0.0 || fpp >= 1.0 {
        return Err(SteelmanError::InvalidArgument(format!(
            "bloom filter fpp ({fpp}) must be finite and strictly within (0.0, 1.0)"
        )));
    }
    Ok(())
}

struct LeafDescriptor {
    column_path: ColumnPath,
    top_level_name: String,
    data_type: DataType,
}

fn collect_leaf_descriptors(
    field: &Field,
    top_level_name: &str,
    path: &mut Vec<String>,
    out: &mut Vec<LeafDescriptor>,
) {
    match field.data_type() {
        DataType::Struct(children) => {
            for child in children {
                path.push(child.name().clone());
                collect_leaf_descriptors(child, top_level_name, path, out);
                path.pop();
            }
        }
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => {
            path.push("list".to_string());
            path.push(child.name().clone());
            collect_leaf_descriptors(child, top_level_name, path, out);
            path.pop();
            path.pop();
        }
        DataType::Map(entries, _) => {
            if let DataType::Struct(children) = entries.data_type() {
                path.push(entries.name().clone());
                for child in children {
                    path.push(child.name().clone());
                    collect_leaf_descriptors(child, top_level_name, path, out);
                    path.pop();
                }
                path.pop();
            }
        }
        DataType::RunEndEncoded(_, value_field) => {
            collect_leaf_descriptors(value_field, top_level_name, path, out);
        }
        other => {
            out.push(LeafDescriptor {
                column_path: ColumnPath::new(path.clone()),
                top_level_name: top_level_name.to_string(),
                data_type: other.clone(),
            });
        }
    }
}

fn collect_leaf_arrays(array: &ArrayRef, out: &mut Vec<ArrayRef>) -> Result<()> {
    match array.data_type() {
        DataType::Struct(_) => {
            for child in array.as_struct().columns() {
                collect_leaf_arrays(child, out)?;
            }
        }
        DataType::List(_) => collect_leaf_arrays(array.as_list::<i32>().values(), out)?,
        DataType::LargeList(_) => collect_leaf_arrays(array.as_list::<i64>().values(), out)?,
        DataType::FixedSizeList(..) => {
            collect_leaf_arrays(array.as_fixed_size_list().values(), out)?;
        }
        DataType::ListView(_) => collect_leaf_arrays(array.as_list_view::<i32>().values(), out)?,
        DataType::LargeListView(_) => {
            collect_leaf_arrays(array.as_list_view::<i64>().values(), out)?;
        }
        DataType::Map(..) => {
            let entries = array.as_map().entries();
            collect_leaf_arrays(entries.column(0), out)?;
            collect_leaf_arrays(entries.column(1), out)?;
        }
        DataType::RunEndEncoded(..) => {
            let data = array.to_data();
            let values_data = data.child_data().get(1).ok_or_else(|| {
                SteelmanError::InvalidArgument(
                    "RunEndEncoded array missing values child array".to_string(),
                )
            })?;
            let values_array = arrow_array::make_array(values_data.clone());
            collect_leaf_arrays(&values_array, out)?;
        }
        _ => out.push(Arc::clone(array)),
    }
    Ok(())
}

fn estimate_leaf_ndv(arrays: &[ArrayRef]) -> (u64, u64, bool) {
    let total_len: usize = arrays.iter().map(|arr| arr.len()).sum();
    let total_nulls: usize = arrays.iter().map(|arr| arr.null_count()).sum();
    let non_null_usize = total_len.saturating_sub(total_nulls);
    let non_null_count = u64::try_from(non_null_usize).unwrap_or(u64::MAX);
    if non_null_usize == 0 {
        return (0, 0, true);
    }

    let is_exact = total_len <= EXACT_NDV_ROW_THRESHOLD;
    let windows = build_sample_windows(total_len, is_exact);

    let mut counts: FxHashMap<u64, u32> = FxHashMap::with_hasher(FxBuildHasher);
    let mut sampled_non_null = 0usize;

    for (win_start, win_end) in windows {
        let mut cursor = 0usize;
        for array in arrays {
            let arr_len = array.len();
            let arr_end = cursor + arr_len;
            let overlap_start = win_start.max(cursor);
            let overlap_end = win_end.min(arr_end);
            if overlap_start < overlap_end {
                let local_start = overlap_start - cursor;
                let local_end = overlap_end - cursor;
                for row in local_start..local_end {
                    if !array.is_null(row) {
                        let hash = hash_array_value(array, row);
                        *counts.entry(hash).or_insert(0) += 1;
                        sampled_non_null += 1;
                    }
                }
            }
            cursor = arr_end;
            if cursor >= win_end {
                break;
            }
        }
    }

    let sample_ndv = counts.len();
    if is_exact || sampled_non_null == 0 {
        return (
            non_null_count,
            u64::try_from(sample_ndv).unwrap_or(non_null_count),
            is_exact,
        );
    }

    // Chao1 lower-bound estimator scaled gently for finite population size.
    let f1 = counts.values().filter(|&&freq| freq == 1).count();
    let f2 = counts.values().filter(|&&freq| freq == 2).count();
    #[expect(clippy::cast_precision_loss)]
    let estimated = if f1 == 0 {
        sample_ndv as f64
    } else {
        let chao_extra = if f2 > 0 {
            (f1 as f64 * f1 as f64) / (2.0 * f2 as f64)
        } else {
            let sampling_rate = (sampled_non_null as f64) / (non_null_usize as f64);
            (f1 as f64) / sampling_rate.max(1e-6)
        };
        (sample_ndv as f64 + chao_extra).min(non_null_usize as f64)
    };

    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let estimated_u64 =
        (estimated.ceil() as u64).clamp(u64::try_from(sample_ndv).unwrap_or(1), non_null_count);
    (non_null_count, estimated_u64, false)
}

fn build_sample_windows(total_len: usize, is_exact: bool) -> Vec<(usize, usize)> {
    if total_len == 0 {
        return Vec::new();
    }
    if is_exact || total_len <= SAMPLED_NDV_ROWS {
        return vec![(0, total_len)];
    }

    // Use evenly-spaced contiguous windows so periodic patterns (e.g. `row % 500`) never alias
    // with a fixed sampling stride while keeping scans cache-friendly.
    let window_len = (SAMPLED_NDV_ROWS / SAMPLED_NDV_STRATA).max(1);
    let max_start = total_len.saturating_sub(window_len);
    let mut windows: Vec<(usize, usize)> = Vec::with_capacity(SAMPLED_NDV_STRATA);
    for stratum in 0..SAMPLED_NDV_STRATA {
        let start = if SAMPLED_NDV_STRATA > 1 {
            stratum * max_start / (SAMPLED_NDV_STRATA - 1)
        } else {
            0
        };
        let end = (start + window_len).min(total_len);
        if let Some((_, prev_end)) = windows.last_mut()
            && start <= *prev_end
        {
            *prev_end = (*prev_end).max(end);
            continue;
        }
        windows.push((start, end));
    }
    windows
}

fn hash_array_value(array: &ArrayRef, row: usize) -> u64 {
    let mut hasher = FxHasher::default();
    match array.data_type() {
        DataType::Boolean => array.as_boolean().value(row).hash(&mut hasher),
        DataType::Int8 => array
            .as_primitive::<Int8Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Int16 => array
            .as_primitive::<Int16Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Int32 => array
            .as_primitive::<Int32Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Int64 => array
            .as_primitive::<Int64Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::UInt8 => array
            .as_primitive::<UInt8Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::UInt16 => array
            .as_primitive::<UInt16Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::UInt32 => array
            .as_primitive::<UInt32Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::UInt64 => array
            .as_primitive::<UInt64Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Float16 => array
            .as_primitive::<Float16Type>()
            .value(row)
            .to_bits()
            .hash(&mut hasher),
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .value(row)
            .to_bits()
            .hash(&mut hasher),
        DataType::Float64 => array
            .as_primitive::<Float64Type>()
            .value(row)
            .to_bits()
            .hash(&mut hasher),
        DataType::Date32 => array
            .as_primitive::<Date32Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Date64 => array
            .as_primitive::<Date64Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Time32(TimeUnit::Second) => array
            .as_primitive::<Time32SecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Time32(TimeUnit::Millisecond) => array
            .as_primitive::<Time32MillisecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Time64(TimeUnit::Microsecond) => array
            .as_primitive::<Time64MicrosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Time64(TimeUnit::Nanosecond) => array
            .as_primitive::<Time64NanosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Timestamp(TimeUnit::Second, _) => array
            .as_primitive::<TimestampSecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Timestamp(TimeUnit::Millisecond, _) => array
            .as_primitive::<TimestampMillisecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Timestamp(TimeUnit::Microsecond, _) => array
            .as_primitive::<TimestampMicrosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => array
            .as_primitive::<TimestampNanosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Duration(TimeUnit::Second) => array
            .as_primitive::<DurationSecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Duration(TimeUnit::Millisecond) => array
            .as_primitive::<DurationMillisecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Duration(TimeUnit::Microsecond) => array
            .as_primitive::<DurationMicrosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Duration(TimeUnit::Nanosecond) => array
            .as_primitive::<DurationNanosecondType>()
            .value(row)
            .hash(&mut hasher),
        DataType::Decimal32(..) => array
            .as_primitive::<Decimal32Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Decimal64(..) => array
            .as_primitive::<Decimal64Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Decimal128(..) => array
            .as_primitive::<Decimal128Type>()
            .value(row)
            .hash(&mut hasher),
        DataType::Decimal256(..) => array
            .as_primitive::<Decimal256Type>()
            .value(row)
            .to_be_bytes()
            .hash(&mut hasher),
        DataType::Utf8 => array
            .as_string::<i32>()
            .value(row)
            .as_bytes()
            .hash(&mut hasher),
        DataType::LargeUtf8 => array
            .as_string::<i64>()
            .value(row)
            .as_bytes()
            .hash(&mut hasher),
        DataType::Utf8View => array
            .as_string_view()
            .value(row)
            .as_bytes()
            .hash(&mut hasher),
        DataType::Binary => array.as_binary::<i32>().value(row).hash(&mut hasher),
        DataType::LargeBinary => array.as_binary::<i64>().value(row).hash(&mut hasher),
        DataType::BinaryView => array.as_binary_view().value(row).hash(&mut hasher),
        DataType::FixedSizeBinary(_) => {
            array.as_fixed_size_binary().value(row).hash(&mut hasher);
        }
        DataType::Dictionary(key_type, _) => {
            if let Some(val_idx) = dict_key_index(array, key_type, row) {
                let values = dict_values(array, key_type);
                if val_idx < values.len() && !values.is_null(val_idx) {
                    return hash_array_value(values, val_idx);
                }
            }
            0u64.hash(&mut hasher);
        }
        _ => row.hash(&mut hasher),
    }
    hasher.finish()
}

fn dict_key_index(array: &ArrayRef, key_type: &DataType, row: usize) -> Option<usize> {
    match key_type {
        DataType::Int8 => usize::try_from(array.as_dictionary::<Int8Type>().keys().value(row)).ok(),
        DataType::Int16 => {
            usize::try_from(array.as_dictionary::<Int16Type>().keys().value(row)).ok()
        }
        DataType::Int32 => {
            usize::try_from(array.as_dictionary::<Int32Type>().keys().value(row)).ok()
        }
        DataType::Int64 => {
            usize::try_from(array.as_dictionary::<Int64Type>().keys().value(row)).ok()
        }
        DataType::UInt8 => Some(usize::from(
            array.as_dictionary::<UInt8Type>().keys().value(row),
        )),
        DataType::UInt16 => Some(usize::from(
            array.as_dictionary::<UInt16Type>().keys().value(row),
        )),
        DataType::UInt32 => {
            usize::try_from(array.as_dictionary::<UInt32Type>().keys().value(row)).ok()
        }
        DataType::UInt64 => {
            usize::try_from(array.as_dictionary::<UInt64Type>().keys().value(row)).ok()
        }
        _ => None,
    }
}

fn dict_values<'a>(array: &'a ArrayRef, key_type: &DataType) -> &'a ArrayRef {
    match key_type {
        DataType::Int8 => array.as_dictionary::<Int8Type>().values(),
        DataType::Int16 => array.as_dictionary::<Int16Type>().values(),
        DataType::Int32 => array.as_dictionary::<Int32Type>().values(),
        DataType::Int64 => array.as_dictionary::<Int64Type>().values(),
        DataType::UInt8 => array.as_dictionary::<UInt8Type>().values(),
        DataType::UInt16 => array.as_dictionary::<UInt16Type>().values(),
        DataType::UInt32 => array.as_dictionary::<UInt32Type>().values(),
        DataType::UInt64 => array.as_dictionary::<UInt64Type>().values(),
        _ => array,
    }
}
