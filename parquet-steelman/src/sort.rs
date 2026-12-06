// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Learned multi-column lexicographic row ordering for improved columnar compression.

use std::hash::Hash;
use std::hash::Hasher;
use std::io::sink;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayAccessor;
use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::UInt32Array;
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
use arrow_row::RowConverter;
use arrow_row::SortField;
use arrow_schema::DataType;
use arrow_schema::SortOptions;
use arrow_schema::TimeUnit;
use hashbrown::HashMap;
use hashbrown::HashSet;
use parquet::arrow::ArrowSchemaConverter;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::basic::Encoding;
use parquet::basic::Type as PhysicalType;
use parquet::basic::ZstdLevel;
use parquet::file::properties::DEFAULT_MAX_ROW_GROUP_ROW_COUNT;
use parquet::file::properties::EnabledStatistics;
use parquet::file::properties::WriterProperties;
use rustc_hash::FxBuildHasher;
use rustc_hash::FxHasher;

use crate::clustering::resolve_sort_column_index;
use crate::error::Result;
use crate::error::SteelmanError;
use crate::profile::estimate_row_group_ndv;
use crate::profile::sample_row_group;
use crate::schema::SchemaPlan;

/// Maximum rows sampled when learning sort keys on narrow/medium schemas (`<= 128` columns).
const SORT_SAMPLE_ROWS: usize = 4_096;

/// Maximum rows sampled when learning sort keys on medium-wide schemas (`129..=512` columns).
const SORT_SAMPLE_ROWS_MEDIUM: usize = 2_048;

/// Maximum rows sampled when learning sort keys on wide schemas (`> 512` columns).
const SORT_SAMPLE_ROWS_WIDE: usize = 1_024;

/// Minimum rows required before attempting row reordering.
const MIN_ROWS_TO_SORT: usize = 32;

/// Maximum number of low/medium-cardinality grouping columns in a learned sort key.
const MAX_GROUPING_KEYS: usize = 6;

/// Minimum relative byte-weighted run reduction required before running the sample-compression
/// gate.
const MIN_WEIGHTED_RUN_SAVINGS_RATIO: f64 = 0.05;

/// Minimum relative Parquet-compressed sample byte savings required to accept a learned sort key,
/// rejecting sorts that scramble pre-existing time-series or primary-key locality.
const MIN_COMPRESSED_SAVINGS_RATIO: f64 = 0.03;

/// Monotonicity threshold for measuring `DELTA_BINARY_PACKED` in the sort validation gate.
const GATE_MONOTONIC_DBP_THRESHOLD: f64 = 0.95;

/// Sample NDV ratio threshold below which the sort validation gate enables dictionary encoding.
const GATE_DICT_NDV_RATIO: f64 = 0.70;

/// Fixed sentinel hash for NULL entries in sample hash vectors.
const NULL_HASH_SENTINEL: u64 = 0x9e37_79b9_7f4a_7c15;

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// A single column in a lexicographic sort specification.
#[derive(Debug, Clone, PartialEq)]
pub struct SortColumnSpec {
    /// Zero-based top-level Arrow column index.
    pub column_index: usize,
    /// Top-level column name in the input schema.
    pub column_name: String,
    /// Whether this column is sorted in descending order.
    pub descending: bool,
    /// Whether NULL values are ordered before non-NULL values.
    pub nulls_first: bool,
    /// Estimated distinct values in the analyzed batches.
    pub estimated_ndv: usize,
    /// Heuristic utility score used to select this column.
    pub score: f64,
}

impl SortColumnSpec {
    /// Create an ascending (`nulls_first = false`) sort specification referencing a column by name.
    pub fn ascending(column_name: impl Into<String>) -> Self {
        Self {
            column_index: 0,
            column_name: column_name.into(),
            descending: false,
            nulls_first: false,
            estimated_ndv: 0,
            score: 0.0,
        }
    }

    /// Create a descending (`nulls_first = false`) sort specification referencing a column by name.
    pub fn descending(column_name: impl Into<String>) -> Self {
        Self {
            column_index: 0,
            column_name: column_name.into(),
            descending: true,
            nulls_first: false,
            estimated_ndv: 0,
            score: 0.0,
        }
    }

    /// Set whether NULL values sort before non-NULL values.
    pub fn with_nulls_first(mut self, nulls_first: bool) -> Self {
        self.nulls_first = nulls_first;
        self
    }

    /// Set the explicit top-level column index fallback.
    pub fn with_column_index(mut self, column_index: usize) -> Self {
        self.column_index = column_index;
        self
    }
}

#[derive(Debug)]
struct CandidateColumn {
    column_index: usize,
    column_name: String,
    data_type: DataType,
    row_hashes: Vec<u64>,
    distinct_with_null: usize,
    runs_before: usize,
    estimated_ndv: usize,
    avg_plain_bytes: f64,
    monotonic_fraction: f64,
    grouping_cost: f64,
    utility_score: f64,
}

/// Analyze `batches` and return a learned multi-column lexicographic sort key that improves
/// columnar compression (RLE, dictionary, delta, and front-coding).
///
/// Returns an empty `Vec` when no low-to-medium cardinality key provides meaningful run
/// reduction or when the data is already clustered.
pub fn learn_sort_columns(batches: &[RecordBatch]) -> Vec<SortColumnSpec> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows < MIN_ROWS_TO_SORT {
        return Vec::new();
    }
    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Vec::new();
    };

    let sample_budget = match schema.fields().len() {
        0..=128 => SORT_SAMPLE_ROWS,
        129..=512 => SORT_SAMPLE_ROWS_MEDIUM,
        _ => SORT_SAMPLE_ROWS_WIDE,
    };
    let sample = sample_row_group(batches, sample_budget);
    if sample.sampled_rows < MIN_ROWS_TO_SORT || sample.batches.is_empty() {
        return Vec::new();
    }
    let sample_batches: Vec<RecordBatch> =
        sample.batches.iter().map(|sb| sb.batch.clone()).collect();
    let Ok(sample_batch) = arrow_select::concat::concat_batches(&schema, &sample_batches) else {
        return Vec::new();
    };
    let sample_len = sample_batch.num_rows();
    if sample_len < MIN_ROWS_TO_SORT {
        return Vec::new();
    }

    let candidates = analyze_candidates(&sample_batch, total_rows);
    if candidates.is_empty() {
        return Vec::new();
    }

    let chosen_indices = select_sort_key_indices(&candidates, sample_len);
    if chosen_indices.is_empty() {
        return Vec::new();
    }

    // Validate on the sample that sorting improves both run structure and actual compressed size.
    if !sample_sort_improves_compression(&sample_batch, &candidates, &chosen_indices) {
        return Vec::new();
    }

    chosen_indices
        .into_iter()
        .map(|cand_idx| {
            let cand = &candidates[cand_idx];
            SortColumnSpec {
                column_index: cand.column_index,
                column_name: cand.column_name.clone(),
                descending: false,
                nulls_first: false,
                estimated_ndv: cand.estimated_ndv,
                score: cand.utility_score,
            }
        })
        .collect()
}

/// Reorder rows within row-group-sized chunks of `batches` using [`learn_sort_columns`].
///
/// Preserves the exact schema and multiset of rows. When no low/medium-cardinality sort key
/// helps a chunk, that chunk is returned in its original row order without copying.
pub fn sort_batches_for_compression(batches: &[RecordBatch]) -> Result<Vec<RecordBatch>> {
    sort_batches_in_windows(batches, DEFAULT_MAX_ROW_GROUP_ROW_COUNT)
}

/// Reorder rows within windows of at most `max_window_rows` rows using [`learn_sort_columns`].
pub(crate) fn sort_batches_in_windows(
    batches: &[RecordBatch],
    max_window_rows: usize,
) -> Result<Vec<RecordBatch>> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows <= 1 {
        return Ok(batches.to_vec());
    }
    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Ok(Vec::new());
    };
    if max_window_rows == 0 {
        return Err(SteelmanError::InvalidArgument(
            "max_window_rows must be greater than 0".to_string(),
        ));
    }

    let windows = split_into_windows(batches, max_window_rows);
    let mut sorted_batches = Vec::with_capacity(windows.len());
    for window in windows {
        let (sorted_window, _specs) = sort_single_window(&schema, &window)?;
        sorted_batches.extend(sorted_window);
    }
    Ok(sorted_batches)
}

/// Sort a single row group's batches and return both the sorted batches and the chosen sort keys.
pub(crate) fn sort_single_window(
    schema: &Arc<arrow_schema::Schema>,
    window: &[RecordBatch],
) -> Result<(Vec<RecordBatch>, Vec<SortColumnSpec>)> {
    let total_rows: usize = window.iter().map(RecordBatch::num_rows).sum();
    if total_rows < MIN_ROWS_TO_SORT {
        return Ok((window.to_vec(), Vec::new()));
    }

    let specs = learn_sort_columns(window);
    if specs.is_empty() {
        return Ok((window.to_vec(), Vec::new()));
    }

    let combined = if window.len() == 1 {
        window[0].clone()
    } else {
        arrow_select::concat::concat_batches(schema, window)?
    };
    let sorted = sort_record_batch_by_specs(&combined, &specs)?;
    Ok((vec![sorted], specs))
}

/// Sort `batches` according to an explicit list of [`SortColumnSpec`]s.
pub fn sort_batches_with_spec(
    batches: &[RecordBatch],
    specs: &[SortColumnSpec],
) -> Result<Vec<RecordBatch>> {
    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Ok(Vec::new());
    };
    if specs.is_empty() {
        return Ok(batches.to_vec());
    }
    for spec in specs {
        let _ = resolve_sort_column_index(&schema, spec)?;
    }

    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows <= 1 {
        return Ok(batches.to_vec());
    }
    let combined = if batches.len() == 1 {
        batches[0].clone()
    } else {
        arrow_select::concat::concat_batches(&schema, batches)?
    };
    Ok(vec![sort_record_batch_by_specs(&combined, specs)?])
}

fn sort_record_batch_by_specs(
    batch: &RecordBatch,
    specs: &[SortColumnSpec],
) -> Result<RecordBatch> {
    if batch.num_rows() <= 1 || specs.is_empty() {
        return Ok(batch.clone());
    }

    let schema = batch.schema();
    let mut sort_fields = Vec::with_capacity(specs.len());
    let mut sort_arrays = Vec::with_capacity(specs.len());
    for spec in specs {
        let col_idx = resolve_sort_column_index(&schema, spec)?;
        let column = batch.column(col_idx);
        sort_fields.push(SortField::new_with_options(
            column.data_type().clone(),
            SortOptions {
                descending: spec.descending,
                nulls_first: spec.nulls_first,
            },
        ));
        sort_arrays.push(Arc::clone(column));
    }

    let converter = RowConverter::new(sort_fields)?;
    let rows = converter.convert_columns(&sort_arrays)?;

    let num_rows = batch.num_rows();
    let max_u32 = usize::try_from(u32::MAX).unwrap_or(usize::MAX);
    if num_rows > max_u32 {
        return Err(SteelmanError::InvalidArgument(format!(
            "cannot sort batch with {num_rows} rows (exceeds u32::MAX)"
        )));
    }

    let mut indices: Vec<u32> = (0..num_rows)
        .map(|idx| u32::try_from(idx).unwrap_or(u32::MAX))
        .collect();
    // Stable sort preserves existing temporal locality inside equal-key buckets and runs
    // in O(n) on already-sorted inputs.
    indices.sort_by(|&lhs, &rhs| {
        let lhs_idx = usize::try_from(lhs).unwrap_or(0);
        let rhs_idx = usize::try_from(rhs).unwrap_or(0);
        rows.row(lhs_idx).cmp(&rows.row(rhs_idx))
    });

    let already_sorted = indices
        .iter()
        .enumerate()
        .all(|(pos, &idx)| usize::try_from(idx).unwrap_or(usize::MAX) == pos);
    if already_sorted {
        return Ok(batch.clone());
    }

    let take_indices = UInt32Array::from(indices);
    Ok(arrow_select::take::take_record_batch(batch, &take_indices)?)
}

fn split_into_windows(batches: &[RecordBatch], max_window_rows: usize) -> Vec<Vec<RecordBatch>> {
    let mut windows = Vec::new();
    let mut current = Vec::new();
    let mut current_rows = 0usize;

    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let mut remaining = batch.clone();
        while remaining.num_rows() > 0 {
            let take = (max_window_rows - current_rows).min(remaining.num_rows());
            current.push(remaining.slice(0, take));
            current_rows += take;
            remaining = remaining.slice(take, remaining.num_rows() - take);
            if current_rows >= max_window_rows {
                windows.push(std::mem::take(&mut current));
                current_rows = 0;
            }
        }
    }

    if !current.is_empty() {
        windows.push(current);
    }
    windows
}

fn analyze_candidates(sample_batch: &RecordBatch, total_rows: usize) -> Vec<CandidateColumn> {
    let sample_len = sample_batch.num_rows();
    let half_len = sample_len / 2;
    let schema = sample_batch.schema();
    let mut candidates = Vec::new();

    for (col_idx, field) in schema.fields().iter().enumerate() {
        if !is_sortable_data_type(field.data_type()) {
            continue;
        }
        // Verify arrow-row actually supports this column's DataType.
        if RowConverter::new(vec![SortField::new(field.data_type().clone())]).is_err() {
            continue;
        }

        let col = sample_batch.column(col_idx);
        let Some((row_hashes, avg_plain_bytes, monotonic_fraction)) = hash_column_rows(col) else {
            continue;
        };

        let mut distinct_set: FxHashSet<u64> = HashSet::with_hasher(FxBuildHasher);
        let mut distinct_half = 0usize;
        let mut runs_before = 0usize;
        let mut prev_hash: Option<u64> = None;
        for (pos, &hash) in row_hashes.iter().enumerate() {
            if pos == half_len {
                distinct_half = distinct_set.len();
            }
            distinct_set.insert(hash);
            if prev_hash != Some(hash) {
                runs_before += 1;
                prev_hash = Some(hash);
            }
        }

        let distinct_with_null = distinct_set.len();
        if distinct_with_null <= 1 {
            // Constant or all-null column adds zero ordering value.
            continue;
        }

        let estimated_ndv = estimate_row_group_ndv(
            distinct_half,
            distinct_with_null,
            sample_len,
            runs_before,
            total_rows,
        );
        let runs_saved = runs_before.saturating_sub(distinct_with_null);
        let run_gain_ratio = runs_saved as f64 / sample_len as f64;
        let byte_weight = avg_plain_bytes.clamp(1.0, 64.0).sqrt();
        // Lower grouping_cost is preferred first in lexicographic key order: small NDV first,
        // breaking ties toward wider columns with higher run reduction.
        let grouping_cost = (distinct_with_null as f64) / (byte_weight * (0.1 + run_gain_ratio));
        let utility_score = run_gain_ratio * avg_plain_bytes.clamp(1.0, 64.0);

        candidates.push(CandidateColumn {
            column_index: col_idx,
            column_name: field.name().clone(),
            data_type: field.data_type().clone(),
            row_hashes,
            distinct_with_null,
            runs_before,
            estimated_ndv,
            avg_plain_bytes,
            monotonic_fraction,
            grouping_cost,
            utility_score,
        });
    }

    candidates
}

fn select_sort_key_indices(candidates: &[CandidateColumn], sample_len: usize) -> Vec<usize> {
    let max_group_ndv = (sample_len / 4).max(2);
    let mut grouping_pool: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, cand)| {
            cand.distinct_with_null >= 2
                && cand.distinct_with_null <= max_group_ndv
                && cand.runs_before > cand.distinct_with_null
        })
        .map(|(idx, _)| idx)
        .collect();

    if grouping_pool.is_empty() {
        return Vec::new();
    }

    grouping_pool.sort_by(|&lhs, &rhs| {
        candidates[lhs]
            .grouping_cost
            .total_cmp(&candidates[rhs].grouping_cost)
    });

    let mut chosen = Vec::with_capacity(MAX_GROUPING_KEYS + 1);
    let mut group_ids = vec![0u32; sample_len];
    let mut num_groups = 1usize;
    let mut pair_map: FxHashMap<(u32, u64), u32> = HashMap::with_hasher(FxBuildHasher);

    for cand_idx in grouping_pool {
        if chosen.len() >= MAX_GROUPING_KEYS || num_groups >= sample_len / 3 {
            break;
        }
        let hashes = &candidates[cand_idx].row_hashes;
        pair_map.clear();
        let mut next_group = 0u32;
        let mut next_ids = Vec::with_capacity(sample_len);
        for (&gid, &val_hash) in group_ids.iter().zip(hashes.iter()) {
            let assigned = *pair_map.entry((gid, val_hash)).or_insert_with(|| {
                let id = next_group;
                next_group += 1;
                id
            });
            next_ids.push(assigned);
        }
        let new_groups = usize::try_from(next_group).unwrap_or(sample_len);
        if new_groups <= num_groups {
            // Functionally determined by already-selected keys; skip redundant correlated column.
            continue;
        }
        if !chosen.is_empty() && new_groups > (sample_len * 3) / 4 {
            // Would shatter groups too aggressively for a grouping key.
            continue;
        }
        chosen.push(cand_idx);
        group_ids = next_ids;
        num_groups = new_groups;
    }

    if chosen.is_empty() {
        return Vec::new();
    }

    // Add one optional final tie-breaker if buckets are still roomy AND we will not destroy an
    // existing wide monotonic column (which stable sort preserves automatically).
    let has_existing_wide_monotonic = candidates.iter().enumerate().any(|(idx, cand)| {
        !chosen.contains(&idx)
            && cand.avg_plain_bytes >= 4.0
            && cand.monotonic_fraction >= 0.95
            && cand.distinct_with_null > max_group_ndv
    });

    if num_groups < sample_len / 4 && !has_existing_wide_monotonic {
        let best_tiebreaker = candidates
            .iter()
            .enumerate()
            .filter(|(idx, cand)| {
                !chosen.contains(idx)
                    && cand.monotonic_fraction < 0.85
                    && is_tiebreaker_type(&cand.data_type)
            })
            .max_by(|(_, lhs), (_, rhs)| {
                let lhs_weight = lhs.avg_plain_bytes * (1.0 - lhs.monotonic_fraction);
                let rhs_weight = rhs.avg_plain_bytes * (1.0 - rhs.monotonic_fraction);
                lhs_weight.total_cmp(&rhs_weight)
            })
            .map(|(idx, _)| idx);

        if let Some(tie_idx) = best_tiebreaker {
            chosen.push(tie_idx);
        }
    }

    chosen
}

fn sample_sort_improves_compression(
    sample_batch: &RecordBatch,
    candidates: &[CandidateColumn],
    chosen: &[usize],
) -> bool {
    let mut sort_fields = Vec::with_capacity(chosen.len());
    let mut sort_arrays = Vec::with_capacity(chosen.len());
    for &cand_idx in chosen {
        let col_idx = candidates[cand_idx].column_index;
        let col = sample_batch.column(col_idx);
        sort_fields.push(SortField::new(col.data_type().clone()));
        sort_arrays.push(Arc::clone(col));
    }

    let Ok(converter) = RowConverter::new(sort_fields) else {
        return false;
    };
    let Ok(rows) = converter.convert_columns(&sort_arrays) else {
        return false;
    };

    let sample_len = sample_batch.num_rows();
    let mut perm: Vec<usize> = (0..sample_len).collect();
    perm.sort_by(|&lhs, &rhs| rows.row(lhs).cmp(&rows.row(rhs)));

    let mut weighted_before = 0.0f64;
    let mut weighted_after = 0.0f64;
    for cand in candidates {
        let weight = cand.avg_plain_bytes.clamp(1.0, 64.0);
        weighted_before += (cand.runs_before as f64) * weight;

        let mut runs_after = 0usize;
        let mut prev: Option<u64> = None;
        for &row_idx in &perm {
            let hash = cand.row_hashes[row_idx];
            if prev != Some(hash) {
                runs_after += 1;
                prev = Some(hash);
            }
        }
        weighted_after += (runs_after as f64) * weight;
    }

    if weighted_before <= 0.0 {
        return false;
    }
    let relative_gain = (weighted_before - weighted_after) / weighted_before;
    if relative_gain < MIN_WEIGHTED_RUN_SAVINGS_RATIO {
        return false;
    }

    // Measure actual compressed Parquet bytes across ALL columns before vs after sorting the
    // sample so pre-sorted time-series / primary-key tables are not scrambled for marginal key
    // run savings.
    let take_indices = UInt32Array::from_iter_values(
        perm.iter()
            .map(|&idx| u32::try_from(idx).unwrap_or(u32::MAX)),
    );
    let Ok(sorted_sample) = arrow_select::take::take_record_batch(sample_batch, &take_indices)
    else {
        return false;
    };

    let (Some(unsorted_bytes), Some(sorted_bytes)) = (
        measure_sample_parquet_bytes(sample_batch, candidates),
        measure_sample_parquet_bytes(&sorted_sample, candidates),
    ) else {
        return true;
    };

    unsorted_bytes > 0
        && (sorted_bytes as f64) <= (unsorted_bytes as f64) * (1.0 - MIN_COMPRESSED_SAVINGS_RATIO)
}

/// Encode `batch` into a null sink with fast `ZSTD(1)` + type-appropriate Parquet encodings and
/// return the sum of compressed column-chunk bytes.
fn measure_sample_parquet_bytes(
    batch: &RecordBatch,
    candidates: &[CandidateColumn],
) -> Option<u64> {
    let schema = batch.schema();
    let parquet_schema = ArrowSchemaConverter::new().convert(&schema).ok()?;
    let schema_plan = SchemaPlan::try_new(&schema, &parquet_schema).ok()?;
    let codec = Compression::ZSTD(ZstdLevel::try_new(1).ok()?);
    let num_rows = batch.num_rows().max(1) as f64;

    let cand_by_col: FxHashMap<usize, &CandidateColumn> = candidates
        .iter()
        .map(|cand| (cand.column_index, cand))
        .collect();

    let mut builder = WriterProperties::builder()
        .set_compression(codec)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN);

    for field_plan in &schema_plan.top_level_fields {
        if field_plan.leaf_end - field_plan.leaf_start != 1 {
            continue;
        }
        let Some(&cand) = cand_by_col.get(&field_plan.field_index) else {
            continue;
        };
        let leaf = &schema_plan.leaves[field_plan.leaf_start];
        let path = leaf.column_path.clone();
        let ndv_ratio = cand.distinct_with_null as f64 / num_rows;

        if matches!(
            leaf.physical_type,
            PhysicalType::INT32 | PhysicalType::INT64
        ) && compute_int_monotonic_fraction(batch.column(field_plan.field_index))
            >= GATE_MONOTONIC_DBP_THRESHOLD
        {
            builder = builder
                .set_column_dictionary_enabled(path.clone(), false)
                .set_column_encoding(path, Encoding::DELTA_BINARY_PACKED);
        } else if leaf.physical_type != PhysicalType::BOOLEAN && ndv_ratio < GATE_DICT_NDV_RATIO {
            builder = builder
                .set_column_dictionary_enabled(path.clone(), true)
                .set_column_encoding(path, Encoding::PLAIN);
        } else if matches!(
            leaf.physical_type,
            PhysicalType::FLOAT | PhysicalType::DOUBLE
        ) {
            builder = builder
                .set_column_dictionary_enabled(path.clone(), false)
                .set_column_encoding(path, Encoding::BYTE_STREAM_SPLIT);
        }
    }

    let props = builder.build();
    let mut writer = ArrowWriter::try_new(sink(), schema, Some(props)).ok()?;
    writer.write(batch).ok()?;
    let file_meta = writer.close().ok()?;
    let total_compressed: u64 = file_meta
        .row_groups()
        .iter()
        .flat_map(|rg| rg.columns().iter())
        .map(|col| u64::try_from(col.compressed_size()).unwrap_or(0))
        .sum();
    Some(total_compressed)
}

fn compute_int_monotonic_fraction(array: &ArrayRef) -> f64 {
    if let Some(dict) = array.as_any_dictionary_opt() {
        return arrow_select::take::take(dict.values(), dict.keys(), None)
            .map(|materialized| compute_int_monotonic_fraction(&materialized))
            .unwrap_or(0.0);
    }

    match array.data_type() {
        DataType::Int8 => ord_bidirectional_monotonic::<Int8Type>(array),
        DataType::Int16 => ord_bidirectional_monotonic::<Int16Type>(array),
        DataType::Int32 => ord_bidirectional_monotonic::<Int32Type>(array),
        DataType::Int64 => ord_bidirectional_monotonic::<Int64Type>(array),
        DataType::UInt8 => ord_bidirectional_monotonic::<UInt8Type>(array),
        DataType::UInt16 => ord_bidirectional_monotonic::<UInt16Type>(array),
        DataType::UInt32 => ord_bidirectional_monotonic::<UInt32Type>(array),
        DataType::UInt64 => ord_bidirectional_monotonic::<UInt64Type>(array),
        DataType::Date32 => ord_bidirectional_monotonic::<Date32Type>(array),
        DataType::Date64 => ord_bidirectional_monotonic::<Date64Type>(array),
        DataType::Time32(TimeUnit::Second) => {
            ord_bidirectional_monotonic::<Time32SecondType>(array)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            ord_bidirectional_monotonic::<Time32MillisecondType>(array)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            ord_bidirectional_monotonic::<Time64MicrosecondType>(array)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            ord_bidirectional_monotonic::<Time64NanosecondType>(array)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            ord_bidirectional_monotonic::<TimestampSecondType>(array)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            ord_bidirectional_monotonic::<TimestampMillisecondType>(array)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            ord_bidirectional_monotonic::<TimestampMicrosecondType>(array)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            ord_bidirectional_monotonic::<TimestampNanosecondType>(array)
        }
        DataType::Duration(TimeUnit::Second) => {
            ord_bidirectional_monotonic::<DurationSecondType>(array)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            ord_bidirectional_monotonic::<DurationMillisecondType>(array)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            ord_bidirectional_monotonic::<DurationMicrosecondType>(array)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            ord_bidirectional_monotonic::<DurationNanosecondType>(array)
        }
        DataType::Decimal32(..) => ord_bidirectional_monotonic::<Decimal32Type>(array),
        DataType::Decimal64(..) => ord_bidirectional_monotonic::<Decimal64Type>(array),
        _ => 0.0,
    }
}

fn ord_bidirectional_monotonic<T>(array: &ArrayRef) -> f64
where
    T: arrow_array::ArrowPrimitiveType,
    T::Native: Ord,
{
    let prim = array.as_primitive::<T>();
    let mut non_dec = 0usize;
    let mut non_inc = 0usize;
    let mut pairs = 0usize;
    let mut prev: Option<T::Native> = None;
    for idx in 0..prim.len() {
        if prim.is_valid(idx) {
            let val = prim.value(idx);
            if let Some(last) = prev {
                pairs += 1;
                if val >= last {
                    non_dec += 1;
                }
                if val <= last {
                    non_inc += 1;
                }
            }
            prev = Some(val);
        }
    }
    ratio_or_one(non_dec.max(non_inc), pairs)
}

fn is_sortable_data_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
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
        DataType::Dictionary(_, value_type) => is_sortable_data_type(value_type),
        _ => false,
    }
}

fn is_tiebreaker_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(..)
        | DataType::Duration(_)
        | DataType::Float64
        | DataType::Decimal64(..)
        | DataType::Decimal128(..) => true,
        DataType::Dictionary(_, value_type) => is_tiebreaker_type(value_type),
        _ => false,
    }
}

fn hash_column_rows(array: &ArrayRef) -> Option<(Vec<u64>, f64, f64)> {
    if let Some(dict) = array.as_any_dictionary_opt() {
        let materialized = arrow_select::take::take(dict.values(), dict.keys(), None).ok()?;
        return hash_column_rows(&materialized);
    }

    match array.data_type() {
        DataType::Boolean => {
            let bools = array.as_boolean();
            let mut hashes = Vec::with_capacity(bools.len());
            let mut mono = 0usize;
            let mut pairs = 0usize;
            let mut prev: Option<bool> = None;
            for idx in 0..bools.len() {
                if bools.is_valid(idx) {
                    let val = bools.value(idx);
                    hashes.push(u64::from(val));
                    if let Some(last) = prev {
                        pairs += 1;
                        if val >= last {
                            mono += 1;
                        }
                    }
                    prev = Some(val);
                } else {
                    hashes.push(NULL_HASH_SENTINEL);
                }
            }
            Some((hashes, 0.25, ratio_or_one(mono, pairs)))
        }
        DataType::Int8 => Some(hash_ord_primitive::<Int8Type>(array, 4.0, |v| {
            hash_u64(v as u64)
        })),
        DataType::Int16 => Some(hash_ord_primitive::<Int16Type>(array, 4.0, |v| {
            hash_u64(v as u64)
        })),
        DataType::Int32 => Some(hash_ord_primitive::<Int32Type>(array, 4.0, |v| {
            hash_u64(v as u64)
        })),
        DataType::Int64 => Some(hash_ord_primitive::<Int64Type>(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::UInt8 => Some(hash_ord_primitive::<UInt8Type>(array, 4.0, |v| {
            hash_u64(u64::from(v))
        })),
        DataType::UInt16 => Some(hash_ord_primitive::<UInt16Type>(array, 4.0, |v| {
            hash_u64(u64::from(v))
        })),
        DataType::UInt32 => Some(hash_ord_primitive::<UInt32Type>(array, 4.0, |v| {
            hash_u64(u64::from(v))
        })),
        DataType::UInt64 => Some(hash_ord_primitive::<UInt64Type>(array, 8.0, hash_u64)),
        DataType::Date32 => Some(hash_ord_primitive::<Date32Type>(array, 4.0, |v| {
            hash_u64(v as u64)
        })),
        DataType::Date64 => Some(hash_ord_primitive::<Date64Type>(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Time32(TimeUnit::Second) => {
            Some(hash_ord_primitive::<Time32SecondType>(array, 4.0, |v| {
                hash_u64(v as u64)
            }))
        }
        DataType::Time32(TimeUnit::Millisecond) => Some(
            hash_ord_primitive::<Time32MillisecondType>(array, 4.0, |v| hash_u64(v as u64)),
        ),
        DataType::Time64(TimeUnit::Microsecond) => Some(
            hash_ord_primitive::<Time64MicrosecondType>(array, 8.0, |v| {
                hash_u64(v.cast_unsigned())
            }),
        ),
        DataType::Time64(TimeUnit::Nanosecond) => Some(hash_ord_primitive::<Time64NanosecondType>(
            array,
            8.0,
            |v| hash_u64(v.cast_unsigned()),
        )),
        DataType::Timestamp(TimeUnit::Second, _) => {
            Some(hash_ord_primitive::<TimestampSecondType>(array, 8.0, |v| {
                hash_u64(v.cast_unsigned())
            }))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => Some(hash_ord_primitive::<
            TimestampMillisecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Some(hash_ord_primitive::<
            TimestampMicrosecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Some(hash_ord_primitive::<
            TimestampNanosecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Duration(TimeUnit::Second) => {
            Some(hash_ord_primitive::<DurationSecondType>(array, 8.0, |v| {
                hash_u64(v.cast_unsigned())
            }))
        }
        DataType::Duration(TimeUnit::Millisecond) => Some(hash_ord_primitive::<
            DurationMillisecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Duration(TimeUnit::Microsecond) => Some(hash_ord_primitive::<
            DurationMicrosecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Duration(TimeUnit::Nanosecond) => Some(hash_ord_primitive::<
            DurationNanosecondType,
        >(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Decimal32(..) => Some(hash_ord_primitive::<Decimal32Type>(array, 4.0, |v| {
            hash_u64(v as u64)
        })),
        DataType::Decimal64(..) => Some(hash_ord_primitive::<Decimal64Type>(array, 8.0, |v| {
            hash_u64(v.cast_unsigned())
        })),
        DataType::Decimal128(..) => Some(hash_ord_primitive::<Decimal128Type>(array, 16.0, |v| {
            hash_bytes(&v.to_le_bytes())
        })),
        DataType::Decimal256(..) => Some(hash_ord_primitive::<Decimal256Type>(array, 32.0, |v| {
            hash_bytes(&v.to_le_bytes())
        })),
        DataType::Float16 => Some(hash_float_rows(
            array.as_primitive::<Float16Type>(),
            2.0,
            |val| hash_u64(u64::from(val.to_bits())),
            |lhs, rhs| lhs.total_cmp(&rhs).is_ge(),
        )),
        DataType::Float32 => Some(hash_float_rows(
            array.as_primitive::<Float32Type>(),
            4.0,
            |val| hash_u64(u64::from(val.to_bits())),
            |lhs, rhs| lhs.total_cmp(&rhs).is_ge(),
        )),
        DataType::Float64 => Some(hash_float_rows(
            array.as_primitive::<Float64Type>(),
            8.0,
            |val| hash_u64(val.to_bits()),
            |lhs, rhs| lhs.total_cmp(&rhs).is_ge(),
        )),
        DataType::Utf8 => Some(hash_byte_accessor(array.as_string::<i32>(), |val| {
            val.as_bytes()
        })),
        DataType::LargeUtf8 => Some(hash_byte_accessor(array.as_string::<i64>(), |val| {
            val.as_bytes()
        })),
        DataType::Utf8View => Some(hash_byte_accessor(array.as_string_view(), |val| {
            val.as_bytes()
        })),
        DataType::Binary => Some(hash_byte_accessor(array.as_binary::<i32>(), |val| val)),
        DataType::LargeBinary => Some(hash_byte_accessor(array.as_binary::<i64>(), |val| val)),
        DataType::BinaryView => Some(hash_byte_accessor(array.as_binary_view(), |val| val)),
        DataType::FixedSizeBinary(width) => {
            let fixed = array.as_fixed_size_binary();
            let mut hashes = Vec::with_capacity(fixed.len());
            let mut mono = 0usize;
            let mut pairs = 0usize;
            let mut prev: Option<&[u8]> = None;
            for idx in 0..fixed.len() {
                if fixed.is_valid(idx) {
                    let bytes = fixed.value(idx);
                    hashes.push(hash_bytes(bytes));
                    if let Some(last) = prev {
                        pairs += 1;
                        if bytes >= last {
                            mono += 1;
                        }
                    }
                    prev = Some(bytes);
                } else {
                    hashes.push(NULL_HASH_SENTINEL);
                }
            }
            let width_f = f64::from((*width).max(1));
            Some((hashes, width_f, ratio_or_one(mono, pairs)))
        }
        _ => None,
    }
}

fn hash_ord_primitive<T>(
    array: &ArrayRef,
    width: f64,
    to_hash: impl Fn(T::Native) -> u64,
) -> (Vec<u64>, f64, f64)
where
    T: arrow_array::ArrowPrimitiveType,
    T::Native: Ord,
{
    let prim = array.as_primitive::<T>();
    let mut hashes = Vec::with_capacity(prim.len());
    let mut mono = 0usize;
    let mut pairs = 0usize;
    let mut prev: Option<T::Native> = None;
    for idx in 0..prim.len() {
        if prim.is_valid(idx) {
            let val = prim.value(idx);
            hashes.push(to_hash(val));
            if let Some(last) = prev {
                pairs += 1;
                if val >= last {
                    mono += 1;
                }
            }
            prev = Some(val);
        } else {
            hashes.push(NULL_HASH_SENTINEL);
        }
    }
    (hashes, width, ratio_or_one(mono, pairs))
}

fn hash_float_rows<T>(
    prim: &arrow_array::PrimitiveArray<T>,
    width: f64,
    to_hash: impl Fn(T::Native) -> u64,
    is_ge: impl Fn(T::Native, T::Native) -> bool,
) -> (Vec<u64>, f64, f64)
where
    T: arrow_array::ArrowPrimitiveType,
{
    let mut hashes = Vec::with_capacity(prim.len());
    let mut mono = 0usize;
    let mut pairs = 0usize;
    let mut prev: Option<T::Native> = None;
    for idx in 0..prim.len() {
        if prim.is_valid(idx) {
            let val = prim.value(idx);
            hashes.push(to_hash(val));
            if let Some(last) = prev {
                pairs += 1;
                if is_ge(val, last) {
                    mono += 1;
                }
            }
            prev = Some(val);
        } else {
            hashes.push(NULL_HASH_SENTINEL);
        }
    }
    (hashes, width, ratio_or_one(mono, pairs))
}

fn hash_byte_accessor<'a, A>(
    array: &'a A,
    as_bytes: impl Fn(<&'a A as ArrayAccessor>::Item) -> &'a [u8],
) -> (Vec<u64>, f64, f64)
where
    &'a A: ArrayAccessor,
    A: Array,
{
    let mut hashes = Vec::with_capacity(array.len());
    let mut total_bytes = 0usize;
    let mut non_null = 0usize;
    let mut mono = 0usize;
    let mut pairs = 0usize;
    let mut prev: Option<&[u8]> = None;

    for idx in 0..array.len() {
        if array.is_valid(idx) {
            let bytes = as_bytes(array.value(idx));
            hashes.push(hash_bytes(bytes));
            total_bytes += bytes.len() + 4;
            non_null += 1;
            if let Some(last) = prev {
                pairs += 1;
                if bytes >= last {
                    mono += 1;
                }
            }
            prev = Some(bytes);
        } else {
            hashes.push(NULL_HASH_SENTINEL);
        }
    }
    let avg = if non_null > 0 {
        total_bytes as f64 / non_null as f64
    } else {
        4.0
    };
    (hashes, avg, ratio_or_one(mono, pairs))
}

fn hash_u64(val: u64) -> u64 {
    let mut hasher = FxHasher::default();
    val.hash(&mut hasher);
    hasher.finish()
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    bytes.hash(&mut hasher);
    hasher.finish()
}

fn ratio_or_one(num: usize, denom: usize) -> f64 {
    if denom == 0 {
        1.0
    } else {
        num as f64 / denom as f64
    }
}
