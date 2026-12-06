// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stratified sampling and O(sample) per-leaf-column statistics estimation.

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
use arrow_schema::TimeUnit;
use hashbrown::HashSet;
use parquet::basic::Type as PhysicalType;
use rustc_hash::FxBuildHasher;
use rustc_hash::FxHasher;

use crate::error::Result;
use crate::schema::LeafColumnMeta;

/// Number of evenly-spaced strata sampled across a row group.
pub(crate) const SAMPLE_STRATA: usize = 8;

/// Miniblock size matching Parquet `DELTA_BINARY_PACKED` (32 values per miniblock).
const DELTA_MINIBLOCK_LEN: usize = 32;

/// Maximum byte samples collected for empirical Shannon entropy estimation.
const ENTROPY_SAMPLE_BYTES: usize = 8_192;

type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// A contiguous batch slice belonging to a stratified sample.
#[derive(Debug, Clone)]
pub(crate) struct SampleBatch {
    /// Zero-copy slice of a source `RecordBatch`.
    pub batch: RecordBatch,
    /// Stratum index (`0..SAMPLE_STRATA`).
    pub stratum: usize,
}

/// Stratified sample extracted from a row group's batches.
#[derive(Debug, Clone)]
pub(crate) struct RowGroupSample {
    /// Sampled batch slices grouped by stratum.
    pub batches: Vec<SampleBatch>,
    /// Total rows in the full row group.
    pub total_rows: usize,
    /// Total rows contained in `batches`.
    pub sampled_rows: usize,
    /// Number of strata actually populated.
    pub num_strata: usize,
}

/// Extract up to `max_sample_rows` evenly-spaced contiguous windows across `batches`.
pub(crate) fn sample_row_group(batches: &[RecordBatch], max_sample_rows: usize) -> RowGroupSample {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows == 0 {
        return RowGroupSample {
            batches: Vec::new(),
            total_rows: 0,
            sampled_rows: 0,
            num_strata: 0,
        };
    }

    if total_rows <= max_sample_rows {
        let mut sampled = Vec::with_capacity(batches.len());
        let mut cursor = 0usize;
        let half_point = total_rows / 2;
        for batch in batches {
            let rows = batch.num_rows();
            if rows == 0 {
                continue;
            }
            if cursor < half_point && cursor + rows > half_point {
                let first_len = half_point - cursor;
                sampled.push(SampleBatch {
                    batch: batch.slice(0, first_len),
                    stratum: 0,
                });
                sampled.push(SampleBatch {
                    batch: batch.slice(first_len, rows - first_len),
                    stratum: 1,
                });
            } else {
                let stratum = usize::from(cursor >= half_point);
                sampled.push(SampleBatch {
                    batch: batch.clone(),
                    stratum,
                });
            }
            cursor += rows;
        }
        return RowGroupSample {
            batches: sampled,
            total_rows,
            sampled_rows: total_rows,
            num_strata: 2,
        };
    }

    let window_len = (max_sample_rows / SAMPLE_STRATA).max(1);
    let max_start = total_rows.saturating_sub(window_len);
    let mut windows = Vec::with_capacity(SAMPLE_STRATA);
    for stratum in 0..SAMPLE_STRATA {
        let start = if SAMPLE_STRATA > 1 {
            stratum * max_start / (SAMPLE_STRATA - 1)
        } else {
            0
        };
        let end = (start + window_len).min(total_rows);
        if let Some((_, prev_end, _)) = windows.last().copied()
            && start < prev_end
        {
            if end > prev_end {
                windows.push((prev_end, end, stratum));
            }
            continue;
        }
        windows.push((start, end, stratum));
    }

    let mut out = Vec::with_capacity(windows.len());
    let mut sampled_rows = 0usize;
    let mut batch_idx = 0usize;
    let mut batch_row_start = 0usize;

    for (win_start, win_end, stratum) in windows {
        while batch_idx < batches.len()
            && batch_row_start + batches[batch_idx].num_rows() <= win_start
        {
            batch_row_start += batches[batch_idx].num_rows();
            batch_idx += 1;
        }
        let mut cur_idx = batch_idx;
        let mut cur_start = batch_row_start;
        while cur_idx < batches.len() && cur_start < win_end {
            let batch = &batches[cur_idx];
            let cur_end = cur_start + batch.num_rows();
            let overlap_start = win_start.max(cur_start);
            let overlap_end = win_end.min(cur_end);
            if overlap_end > overlap_start {
                let len = overlap_end - overlap_start;
                out.push(SampleBatch {
                    batch: batch.slice(overlap_start - cur_start, len),
                    stratum,
                });
                sampled_rows += len;
            }
            cur_start = cur_end;
            cur_idx += 1;
        }
    }

    RowGroupSample {
        batches: out,
        total_rows,
        sampled_rows,
        num_strata: SAMPLE_STRATA,
    }
}

/// Summary statistics for a single leaf column computed from a stratified sample.
#[derive(Debug, Clone)]
pub(crate) struct ColumnProfile {
    /// Non-null values observed in the sample.
    pub non_null_sampled: usize,
    /// Estimated total non-null values in the full row group.
    pub estimated_total_non_null: usize,
    /// Distinct non-null values observed across all strata.
    pub distinct_full: usize,
    /// Number of consecutive-equal runs among non-null values in the sample.
    pub run_count: usize,
    /// Estimated distinct values across the full row group.
    pub estimated_ndv: usize,
    /// Average Parquet PLAIN encoded bytes per distinct value.
    pub avg_distinct_plain_bytes: f64,
    /// Average 32-element miniblock delta bit width (for integer columns).
    pub avg_delta_bits: Option<f64>,
    /// Fraction of consecutive integer pairs that are non-decreasing (`[0.0, 1.0]`).
    pub monotonic_fraction: f64,
    /// Number of byte lanes with low entropy.
    pub low_entropy_byte_lanes: usize,
    /// Total fixed byte width for fixed-width physical types (`0` for variable-width).
    pub fixed_byte_width: usize,
    /// Fraction of variable-width bytes shared with the immediately preceding value.
    pub prefix_savings_ratio: f64,
    /// Average bytes saved per value via front-coding (`DELTA_BYTE_ARRAY`).
    pub avg_prefix_saved_bytes: f64,
    /// Empirical Shannon entropy of payload bytes in `[0.0, 8.0]`.
    pub byte_entropy_bits: f64,
}

impl ColumnProfile {
    /// Construct an empty profile for all-null or empty columns.
    fn empty(fixed_byte_width: usize) -> Self {
        Self {
            non_null_sampled: 0,
            estimated_total_non_null: 0,
            distinct_full: 0,
            run_count: 0,
            estimated_ndv: 0,
            avg_distinct_plain_bytes: fixed_byte_width as f64,
            avg_delta_bits: None,
            monotonic_fraction: 0.0,
            low_entropy_byte_lanes: 0,
            fixed_byte_width,
            prefix_savings_ratio: 0.0,
            avg_prefix_saved_bytes: 0.0,
            byte_entropy_bits: 0.0,
        }
    }

    /// Estimated uncompressed Parquet dictionary page size for the full row group.
    pub(crate) fn estimated_dict_page_bytes(&self) -> usize {
        let raw = (self.estimated_ndv as f64) * self.avg_distinct_plain_bytes;
        usize_from_f64_saturated(raw.ceil())
    }

    /// Estimated distinct-to-non-null ratio across the full row group.
    pub(crate) fn estimated_ndv_ratio(&self) -> f64 {
        if self.estimated_total_non_null == 0 {
            1.0
        } else {
            self.estimated_ndv as f64 / self.estimated_total_non_null as f64
        }
    }

    /// Fraction of sampled non-null values that start a new consecutive-equal run.
    pub(crate) fn run_ratio(&self) -> f64 {
        if self.non_null_sampled == 0 {
            1.0
        } else {
            self.run_count as f64 / self.non_null_sampled as f64
        }
    }
}

/// Cross-stratum distinct-value summary accumulated across a stratified sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StratumNdvSummary {
    /// Distinct values observed in the first half of strata.
    pub distinct_half: usize,
    /// Distinct values observed across all strata.
    pub distinct_full: usize,
    /// Sum of per-stratum distinct counts (`>= distinct_full`; equality implies zero cross-stratum
    /// overlap).
    pub sum_stratum_distinct: usize,
    /// Sum of squared per-stratum distinct counts (used for exact cross-stratum pair count).
    pub sum_stratum_distinct_sq: u64,
}

struct StratumNdvTracker<K> {
    global: FxHashSet<K>,
    current_set: FxHashSet<K>,
    current_stratum: Option<usize>,
    sum_stratum_distinct: usize,
    sum_stratum_distinct_sq: u64,
    distinct_half: usize,
    half_recorded: bool,
    half_stratum: usize,
}

impl<K: Copy + Eq + Hash> StratumNdvTracker<K> {
    fn new(half_stratum: usize) -> Self {
        Self {
            global: HashSet::with_hasher(FxBuildHasher),
            current_set: HashSet::with_hasher(FxBuildHasher),
            current_stratum: None,
            sum_stratum_distinct: 0,
            sum_stratum_distinct_sq: 0,
            distinct_half: 0,
            half_recorded: false,
            half_stratum,
        }
    }

    fn begin_stratum(&mut self, stratum: usize) {
        if self.current_stratum != Some(stratum) {
            self.flush_current_stratum();
            self.current_stratum = Some(stratum);
        }
        if !self.half_recorded && stratum >= self.half_stratum {
            self.distinct_half = self.global.len();
            self.half_recorded = true;
        }
    }

    #[inline]
    fn insert(&mut self, key: K) -> bool {
        self.current_set.insert(key);
        self.global.insert(key)
    }

    fn flush_current_stratum(&mut self) {
        let count = self.current_set.len();
        if count > 0 {
            self.sum_stratum_distinct += count;
            let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
            self.sum_stratum_distinct_sq = self
                .sum_stratum_distinct_sq
                .saturating_add(count_u64.saturating_mul(count_u64));
            self.current_set.clear();
        }
    }

    fn finish(mut self) -> StratumNdvSummary {
        self.flush_current_stratum();
        if !self.half_recorded {
            self.distinct_half = self.global.len();
        }
        StratumNdvSummary {
            distinct_half: self.distinct_half,
            distinct_full: self.global.len(),
            sum_stratum_distinct: self.sum_stratum_distinct,
            sum_stratum_distinct_sq: self.sum_stratum_distinct_sq,
        }
    }
}

/// Profile a single leaf column from its sampled arrays and strata tags.
pub(crate) fn profile_leaf_column(
    meta: &LeafColumnMeta,
    arrays: &[(ArrayRef, usize)],
    row_group_rows: usize,
    sampled_rows: usize,
    num_strata: usize,
) -> Result<ColumnProfile> {
    let scale = if sampled_rows == 0 || sampled_rows >= row_group_rows {
        1.0
    } else {
        row_group_rows as f64 / sampled_rows as f64
    };
    let half_stratum = (num_strata / 2).max(1);

    let materialized = materialize_dictionary_slices(arrays)?;
    let slices = materialized.as_slice();

    let first_type = slices
        .first()
        .map(|(arr, _)| arr.data_type().clone())
        .unwrap_or_else(|| meta.arrow_type.clone());

    let profile = match first_type {
        DataType::Null => ColumnProfile::empty(4),
        DataType::Boolean => profile_booleans(slices, scale),
        DataType::Int8 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<Int8Type>(arr, out, i64::from)
        }),
        DataType::Int16 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<Int16Type>(arr, out, i64::from)
        }),
        DataType::Int32 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<Int32Type>(arr, out, i64::from)
        }),
        DataType::UInt8 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<UInt8Type>(arr, out, i64::from)
        }),
        DataType::UInt16 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<UInt16Type>(arr, out, i64::from)
        }),
        DataType::UInt32 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<UInt32Type>(arr, out, i64::from)
        }),
        DataType::Date32 => profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
            push_primitive_i64::<Date32Type>(arr, out, i64::from)
        }),
        DataType::Time32(TimeUnit::Second) => {
            profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
                push_primitive_i64::<Time32SecondType>(arr, out, i64::from)
            })
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
                push_primitive_i64::<Time32MillisecondType>(arr, out, i64::from)
            })
        }
        DataType::Decimal32(..) => {
            profile_int_slices(slices, scale, half_stratum, 4, |arr, out| {
                push_primitive_i64::<Decimal32Type>(arr, out, i64::from)
            })
        }
        DataType::Int64 => profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
            push_primitive_i64::<Int64Type>(arr, out, |val| val)
        }),
        DataType::UInt64 => profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
            push_primitive_i64::<UInt64Type>(arr, out, u64::cast_signed)
        }),
        DataType::Date64 => profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
            push_primitive_i64::<Date64Type>(arr, out, |val| val)
        }),
        DataType::Time64(TimeUnit::Microsecond) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<Time64MicrosecondType>(arr, out, |val| val)
            })
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<Time64NanosecondType>(arr, out, |val| val)
            })
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<TimestampSecondType>(arr, out, |val| val)
            })
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<TimestampMillisecondType>(arr, out, |val| val)
            })
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<TimestampMicrosecondType>(arr, out, |val| val)
            })
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<TimestampNanosecondType>(arr, out, |val| val)
            })
        }
        DataType::Duration(TimeUnit::Second) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<DurationSecondType>(arr, out, |val| val)
            })
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<DurationMillisecondType>(arr, out, |val| val)
            })
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<DurationMicrosecondType>(arr, out, |val| val)
            })
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<DurationNanosecondType>(arr, out, |val| val)
            })
        }
        DataType::Decimal64(..) => {
            profile_int_slices(slices, scale, half_stratum, 8, |arr, out| {
                push_primitive_i64::<Decimal64Type>(arr, out, |val| val)
            })
        }
        DataType::Float32 => profile_f32_slices(slices, scale, half_stratum),
        DataType::Float64 => profile_f64_slices(slices, scale, half_stratum),
        DataType::Float16 => profile_f16_slices(slices, scale, half_stratum),
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => profile_byte_array_slices(slices, scale, half_stratum),
        DataType::FixedSizeBinary(width) => {
            let width = usize::try_from(width).unwrap_or(0);
            profile_fixed_binary_slices(slices, scale, half_stratum, width)
        }
        DataType::Decimal128(..) => {
            let width = usize::try_from(meta.descriptor.type_length()).unwrap_or(16);
            profile_decimal128_slices(slices, scale, half_stratum, width)
        }
        DataType::Decimal256(..) => {
            let width = usize::try_from(meta.descriptor.type_length()).unwrap_or(32);
            profile_decimal256_slices(slices, scale, half_stratum, width)
        }
        _ => {
            let width = fixed_width_for_physical(meta.physical_type, meta.descriptor.type_length());
            ColumnProfile::empty(width)
        }
    };

    Ok(profile)
}

/// Estimate full-row-group NDV using cross-stratum overlap, coupon-collector inversion, and
/// 2nd-order cross-stratum birthday-collision inversion.
///
/// Using per-stratum distinct sets (`sum_stratum_distinct`) instead of raw intra-stratum runs
/// makes the estimator immune to local clustering (e.g. sorted/grouped `CreationDate`/`PostId`
/// where values repeat within a stratum yet barely overlap across strata) while retaining < 2%
/// accuracy on i.i.d. distributions from `NDV = 50` through `NDV = 400k+`.
pub(crate) fn estimate_row_group_ndv_stratified(
    summary: StratumNdvSummary,
    non_null_sampled: usize,
    estimated_total_non_null: usize,
) -> usize {
    let distinct_full = summary.distinct_full;
    if distinct_full == 0 || estimated_total_non_null == 0 {
        return 0;
    }
    if non_null_sampled >= estimated_total_non_null {
        return distinct_full;
    }

    let scale = estimated_total_non_null as f64 / non_null_sampled.max(1) as f64;
    let linear_est = usize_from_f64_saturated((distinct_full as f64 * scale).ceil())
        .clamp(distinct_full, estimated_total_non_null);

    if summary.distinct_half == 0 {
        return distinct_full.min(estimated_total_non_null);
    }

    let growth_ratio = distinct_full as f64 / summary.distinct_half as f64;
    if growth_ratio <= 1.01 {
        return distinct_full.min(estimated_total_non_null);
    }

    // Cross-stratum collisions measure genuine global reuse between distinct windows across the
    // row group, completely ignoring intra-stratum local repeats.
    let sum_d = summary.sum_stratum_distinct.max(distinct_full);
    let cross_collisions = sum_d.saturating_sub(distinct_full);
    let cross_overlap_ratio = cross_collisions as f64 / distinct_full as f64;

    // When a column is locally clustered/drifting (many intra-stratum repeats so sum_d << sample
    // size, yet 2nd-half discovery is still near-linear and cross-stratum overlap is tiny),
    // extrapolate linearly across the row group.
    if sum_d * 2 < non_null_sampled && growth_ratio >= 1.75 && cross_overlap_ratio < 0.15 {
        return linear_est;
    }

    if growth_ratio <= 1.92 && cross_collisions >= 12 {
        // Under uniform sampling from vocabulary V: D(m)/D(m/2) = 1 + exp(-m / (2V)).
        let decay = (growth_ratio - 1.0).clamp(1e-6, 0.9999);
        let coupon_est = (sum_d as f64 * 0.5) / (-decay.ln());
        return usize_from_f64_saturated(coupon_est.ceil())
            .clamp(distinct_full, linear_est)
            .min(estimated_total_non_null);
    }

    // High-NDV regime: exact cross-stratum birthday-collision inversion
    // `E[cross_c] ≈ cross_pairs / V` where `cross_pairs = (sum_d^2 - sum(d_k^2)) / 2`.
    if cross_collisions >= 12 {
        let sum_d_u64 = u64::try_from(sum_d).unwrap_or(u64::MAX);
        let total_pairs_x2 = sum_d_u64
            .saturating_mul(sum_d_u64)
            .saturating_sub(summary.sum_stratum_distinct_sq);
        let cross_pairs = (total_pairs_x2 as f64) * 0.5;
        let collision_est = (cross_pairs / cross_collisions as f64) - (sum_d as f64 / 3.0);
        return usize_from_f64_saturated(collision_est.ceil())
            .clamp(distinct_full, linear_est)
            .min(estimated_total_non_null);
    }

    // Near-zero cross-stratum overlap (< 12 collisions): strata are effectively disjoint
    // (unique keys or sorted/clustered streams), so NDV scales linearly across the row group.
    linear_est
}

/// Simplified helper used by [`crate::sort`] when only first-half/full/run counts are available.
pub(crate) fn estimate_row_group_ndv(
    distinct_half: usize,
    distinct_full: usize,
    non_null_sampled: usize,
    run_count: usize,
    estimated_total_non_null: usize,
) -> usize {
    if distinct_full == 0 || estimated_total_non_null == 0 {
        return 0;
    }
    if non_null_sampled >= estimated_total_non_null {
        return distinct_full;
    }
    if distinct_half == 0 {
        return distinct_full.min(estimated_total_non_null);
    }

    let scale = estimated_total_non_null as f64 / non_null_sampled.max(1) as f64;
    let effective_runs = run_count.max(distinct_full);
    let effective_runs_f = effective_runs as f64;
    let estimated_total_runs =
        usize_from_f64_saturated((effective_runs_f * scale).ceil()).min(estimated_total_non_null);

    let growth_ratio = distinct_full as f64 / distinct_half as f64;
    if growth_ratio <= 1.01 {
        return distinct_full.min(estimated_total_non_null);
    }
    if growth_ratio <= 1.92 {
        let decay = (growth_ratio - 1.0).clamp(1e-6, 0.9999);
        let coupon_est = (effective_runs_f * 0.5) / (-decay.ln());
        return usize_from_f64_saturated(coupon_est.ceil())
            .clamp(distinct_full, estimated_total_runs.max(distinct_full))
            .min(estimated_total_non_null);
    }

    let collisions = effective_runs.saturating_sub(distinct_full);
    if collisions >= 12 {
        let collision_est = (effective_runs_f * effective_runs_f) / (2.0 * collisions as f64)
            - effective_runs_f / 3.0;
        return usize_from_f64_saturated(collision_est.ceil())
            .clamp(distinct_full, estimated_total_runs.max(distinct_full))
            .min(estimated_total_non_null);
    }

    estimated_total_runs.clamp(distinct_full, estimated_total_non_null)
}

fn materialize_dictionary_slices(arrays: &[(ArrayRef, usize)]) -> Result<Vec<(ArrayRef, usize)>> {
    let mut out = Vec::with_capacity(arrays.len());
    for (array, stratum) in arrays {
        if let Some(dict) = array.as_any_dictionary_opt() {
            let materialized = arrow_select::take::take(dict.values(), dict.keys(), None)?;
            out.push((materialized, *stratum));
        } else {
            out.push((Arc::clone(array), *stratum));
        }
    }
    Ok(out)
}

fn push_primitive_i64<T>(array: &ArrayRef, out: &mut Vec<i64>, convert: impl Fn(T::Native) -> i64)
where
    T: arrow_array::ArrowPrimitiveType,
{
    let prim = array.as_primitive::<T>();
    if prim.null_count() == 0 {
        out.extend(prim.values().iter().copied().map(convert));
    } else {
        for idx in 0..prim.len() {
            if prim.is_valid(idx) {
                out.push(convert(prim.value(idx)));
            }
        }
    }
}

fn profile_booleans(slices: &[(ArrayRef, usize)], scale: f64) -> ColumnProfile {
    let mut non_null = 0usize;
    let mut runs = 0usize;
    let mut seen_true = false;
    let mut seen_false = false;
    let mut prev: Option<bool> = None;

    for (array, _) in slices {
        let bools = array.as_boolean();
        for idx in 0..bools.len() {
            if !bools.is_valid(idx) {
                continue;
            }
            let val = bools.value(idx);
            non_null += 1;
            if val {
                seen_true = true;
            } else {
                seen_false = true;
            }
            if prev != Some(val) {
                runs += 1;
                prev = Some(val);
            }
        }
    }

    if non_null == 0 {
        return ColumnProfile::empty(1);
    }

    let distinct_full = usize::from(seen_true) + usize::from(seen_false);
    let est_total_non_null =
        usize_from_f64_saturated((non_null as f64 * scale).round()).max(non_null);

    ColumnProfile {
        non_null_sampled: non_null,
        estimated_total_non_null: est_total_non_null,
        distinct_full,
        run_count: runs,
        estimated_ndv: distinct_full,
        avg_distinct_plain_bytes: 1.0,
        avg_delta_bits: None,
        monotonic_fraction: 0.0,
        low_entropy_byte_lanes: 0,
        fixed_byte_width: 1,
        prefix_savings_ratio: 0.0,
        avg_prefix_saved_bytes: 0.0,
        byte_entropy_bits: 1.0,
    }
}

fn profile_int_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
    width: usize,
    extract: impl Fn(&ArrayRef, &mut Vec<i64>),
) -> ColumnProfile {
    let mut ndv = StratumNdvTracker::new(half_stratum);
    let mut non_null = 0usize;
    let mut runs = 0usize;
    let mut prev_global: Option<i64> = None;

    let mut delta_bit_sum = 0u64;
    let mut delta_block_count = 0u64;
    let mut monotonic_pairs = 0usize;
    let mut total_pairs = 0usize;

    let mut byte_counts = [[0u32; 256]; 8];
    let mut lane_samples = 0usize;
    let mut scratch = Vec::with_capacity(512);

    for (array, stratum) in slices {
        ndv.begin_stratum(*stratum);
        scratch.clear();
        extract(array, &mut scratch);
        if scratch.is_empty() {
            continue;
        }
        non_null += scratch.len();

        for &val in &scratch {
            ndv.insert(val);
            if prev_global != Some(val) {
                runs += 1;
                prev_global = Some(val);
            }
            if lane_samples < 2_048 {
                let bytes = val.to_le_bytes();
                for lane in 0..width {
                    byte_counts[lane][usize::from(bytes[lane])] += 1;
                }
                lane_samples += 1;
            }
        }

        for pair in scratch.windows(2) {
            total_pairs += 1;
            if pair[1] >= pair[0] {
                monotonic_pairs += 1;
            }
        }
        accumulate_delta_miniblocks(&scratch, &mut delta_bit_sum, &mut delta_block_count);
    }

    if non_null == 0 {
        return ColumnProfile::empty(width);
    }

    let summary = ndv.finish();
    let est_total_non_null =
        usize_from_f64_saturated((non_null as f64 * scale).round()).max(non_null);
    let estimated_ndv = estimate_row_group_ndv_stratified(summary, non_null, est_total_non_null);

    let avg_delta_bits =
        (delta_block_count > 0).then(|| delta_bit_sum as f64 / delta_block_count as f64);
    let monotonic_fraction = if total_pairs > 0 {
        monotonic_pairs as f64 / total_pairs as f64
    } else {
        0.0
    };
    let (low_entropy_lanes, avg_entropy) =
        summarize_byte_lanes(&byte_counts[..width], lane_samples);

    ColumnProfile {
        non_null_sampled: non_null,
        estimated_total_non_null: est_total_non_null,
        distinct_full: summary.distinct_full,
        run_count: runs,
        estimated_ndv,
        avg_distinct_plain_bytes: width as f64,
        avg_delta_bits,
        monotonic_fraction,
        low_entropy_byte_lanes: low_entropy_lanes,
        fixed_byte_width: width,
        prefix_savings_ratio: 0.0,
        avg_prefix_saved_bytes: 0.0,
        byte_entropy_bits: avg_entropy,
    }
}

fn accumulate_delta_miniblocks(values: &[i64], bit_sum: &mut u64, block_count: &mut u64) {
    if values.len() < 2 {
        return;
    }
    let mut start = 1usize;
    while start < values.len() {
        let end = (start + DELTA_MINIBLOCK_LEN).min(values.len());
        let mut min_delta = i64::MAX;
        let mut max_delta = i64::MIN;
        for idx in start..end {
            let delta = values[idx].wrapping_sub(values[idx - 1]);
            min_delta = min_delta.min(delta);
            max_delta = max_delta.max(delta);
        }
        let span = i128::from(max_delta)
            .saturating_sub(i128::from(min_delta))
            .unsigned_abs();
        let bits = u64::from(128 - span.leading_zeros());
        *bit_sum += bits;
        *block_count += 1;
        start = end;
    }
}

fn profile_f32_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
) -> ColumnProfile {
    let mut ndv = StratumNdvTracker::new(half_stratum);
    let mut non_null = 0usize;
    let mut runs = 0usize;
    let mut prev: Option<u32> = None;
    let mut byte_counts = [[0u32; 256]; 4];
    let mut lane_samples = 0usize;

    for (array, stratum) in slices {
        ndv.begin_stratum(*stratum);
        let prim = array.as_primitive::<Float32Type>();
        for idx in 0..prim.len() {
            if !prim.is_valid(idx) {
                continue;
            }
            let bits = prim.value(idx).to_bits();
            non_null += 1;
            ndv.insert(bits);
            if prev != Some(bits) {
                runs += 1;
                prev = Some(bits);
            }
            if lane_samples < 2_048 {
                let bytes = bits.to_le_bytes();
                for lane in 0..4 {
                    byte_counts[lane][usize::from(bytes[lane])] += 1;
                }
                lane_samples += 1;
            }
        }
    }

    if non_null == 0 {
        return ColumnProfile::empty(4);
    }

    let summary = ndv.finish();
    let est_total_non_null =
        usize_from_f64_saturated((non_null as f64 * scale).round()).max(non_null);
    let estimated_ndv = estimate_row_group_ndv_stratified(summary, non_null, est_total_non_null);
    let (low_entropy_lanes, avg_entropy) = summarize_byte_lanes(&byte_counts, lane_samples);

    ColumnProfile {
        non_null_sampled: non_null,
        estimated_total_non_null: est_total_non_null,
        distinct_full: summary.distinct_full,
        run_count: runs,
        estimated_ndv,
        avg_distinct_plain_bytes: 4.0,
        avg_delta_bits: None,
        monotonic_fraction: 0.0,
        low_entropy_byte_lanes: low_entropy_lanes,
        fixed_byte_width: 4,
        prefix_savings_ratio: 0.0,
        avg_prefix_saved_bytes: 0.0,
        byte_entropy_bits: avg_entropy,
    }
}

fn profile_f64_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
) -> ColumnProfile {
    let mut ndv = StratumNdvTracker::new(half_stratum);
    let mut non_null = 0usize;
    let mut runs = 0usize;
    let mut prev: Option<u64> = None;
    let mut byte_counts = [[0u32; 256]; 8];
    let mut lane_samples = 0usize;

    for (array, stratum) in slices {
        ndv.begin_stratum(*stratum);
        let prim = array.as_primitive::<Float64Type>();
        for idx in 0..prim.len() {
            if !prim.is_valid(idx) {
                continue;
            }
            let bits = prim.value(idx).to_bits();
            non_null += 1;
            ndv.insert(bits);
            if prev != Some(bits) {
                runs += 1;
                prev = Some(bits);
            }
            if lane_samples < 2_048 {
                let bytes = bits.to_le_bytes();
                for lane in 0..8 {
                    byte_counts[lane][usize::from(bytes[lane])] += 1;
                }
                lane_samples += 1;
            }
        }
    }

    if non_null == 0 {
        return ColumnProfile::empty(8);
    }

    let summary = ndv.finish();
    let est_total_non_null =
        usize_from_f64_saturated((non_null as f64 * scale).round()).max(non_null);
    let estimated_ndv = estimate_row_group_ndv_stratified(summary, non_null, est_total_non_null);
    let (low_entropy_lanes, avg_entropy) = summarize_byte_lanes(&byte_counts, lane_samples);

    ColumnProfile {
        non_null_sampled: non_null,
        estimated_total_non_null: est_total_non_null,
        distinct_full: summary.distinct_full,
        run_count: runs,
        estimated_ndv,
        avg_distinct_plain_bytes: 8.0,
        avg_delta_bits: None,
        monotonic_fraction: 0.0,
        low_entropy_byte_lanes: low_entropy_lanes,
        fixed_byte_width: 8,
        prefix_savings_ratio: 0.0,
        avg_prefix_saved_bytes: 0.0,
        byte_entropy_bits: avg_entropy,
    }
}

fn profile_f16_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
) -> ColumnProfile {
    let mut ndv = StratumNdvTracker::new(half_stratum);
    let mut non_null = 0usize;
    let mut runs = 0usize;
    let mut prev: Option<u16> = None;
    let mut byte_counts = [[0u32; 256]; 2];
    let mut lane_samples = 0usize;

    for (array, stratum) in slices {
        ndv.begin_stratum(*stratum);
        let prim = array.as_primitive::<Float16Type>();
        for idx in 0..prim.len() {
            if !prim.is_valid(idx) {
                continue;
            }
            let bits = prim.value(idx).to_bits();
            non_null += 1;
            ndv.insert(bits);
            if prev != Some(bits) {
                runs += 1;
                prev = Some(bits);
            }
            if lane_samples < 2_048 {
                let bytes = bits.to_le_bytes();
                byte_counts[0][usize::from(bytes[0])] += 1;
                byte_counts[1][usize::from(bytes[1])] += 1;
                lane_samples += 1;
            }
        }
    }

    if non_null == 0 {
        return ColumnProfile::empty(2);
    }

    let summary = ndv.finish();
    let est_total_non_null =
        usize_from_f64_saturated((non_null as f64 * scale).round()).max(non_null);
    let estimated_ndv = estimate_row_group_ndv_stratified(summary, non_null, est_total_non_null);
    let (low_entropy_lanes, avg_entropy) = summarize_byte_lanes(&byte_counts, lane_samples);

    ColumnProfile {
        non_null_sampled: non_null,
        estimated_total_non_null: est_total_non_null,
        distinct_full: summary.distinct_full,
        run_count: runs,
        estimated_ndv,
        avg_distinct_plain_bytes: 2.0,
        avg_delta_bits: None,
        monotonic_fraction: 0.0,
        low_entropy_byte_lanes: low_entropy_lanes,
        fixed_byte_width: 2,
        prefix_savings_ratio: 0.0,
        avg_prefix_saved_bytes: 0.0,
        byte_entropy_bits: avg_entropy,
    }
}

fn profile_byte_array_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
) -> ColumnProfile {
    let mut state = ByteSliceAccumulator::new(0, half_stratum);

    for (array, stratum) in slices {
        state.begin_stratum(*stratum);
        visit_byte_array_values(array, |bytes| state.observe(bytes));
    }

    state.finish(scale, 4)
}

fn profile_fixed_binary_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
    width: usize,
) -> ColumnProfile {
    let mut state = ByteSliceAccumulator::new(width, half_stratum);

    for (array, stratum) in slices {
        let fixed = array.as_fixed_size_binary();
        state.begin_stratum(*stratum);
        for idx in 0..fixed.len() {
            if fixed.is_valid(idx) {
                state.observe(fixed.value(idx));
            }
        }
    }

    state.finish(scale, 0)
}

fn profile_decimal128_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
    width: usize,
) -> ColumnProfile {
    let width = width.clamp(1, 16);
    let offset = 16 - width;
    let mut state = ByteSliceAccumulator::new(width, half_stratum);

    for (array, stratum) in slices {
        let prim = array.as_primitive::<Decimal128Type>();
        state.begin_stratum(*stratum);
        for idx in 0..prim.len() {
            if prim.is_valid(idx) {
                let bytes = prim.value(idx).to_be_bytes();
                state.observe(&bytes[offset..]);
            }
        }
    }

    state.finish(scale, 0)
}

fn profile_decimal256_slices(
    slices: &[(ArrayRef, usize)],
    scale: f64,
    half_stratum: usize,
    width: usize,
) -> ColumnProfile {
    let width = width.clamp(1, 32);
    let offset = 32 - width;
    let mut state = ByteSliceAccumulator::new(width, half_stratum);

    for (array, stratum) in slices {
        let prim = array.as_primitive::<Decimal256Type>();
        state.begin_stratum(*stratum);
        for idx in 0..prim.len() {
            if prim.is_valid(idx) {
                let bytes = prim.value(idx).to_be_bytes();
                state.observe(&bytes[offset..]);
            }
        }
    }

    state.finish(scale, 0)
}

struct ByteSliceAccumulator {
    fixed_width: usize,
    non_null: usize,
    ndv: StratumNdvTracker<u64>,
    runs: usize,
    prev_hash: Option<u64>,
    prev_value: Option<Vec<u8>>,
    total_raw_bytes: usize,
    distinct_raw_bytes: usize,
    total_prefix_saved: usize,
    prefix_pairs: usize,
    byte_hist: [u32; 256],
    entropy_bytes_seen: usize,
    lane_counts: Vec<[u32; 256]>,
    lane_samples: usize,
}

impl ByteSliceAccumulator {
    fn new(fixed_width: usize, half_stratum: usize) -> Self {
        let lane_counts = if fixed_width > 0 && fixed_width <= 32 {
            vec![[0u32; 256]; fixed_width]
        } else {
            Vec::new()
        };
        Self {
            fixed_width,
            non_null: 0,
            ndv: StratumNdvTracker::new(half_stratum),
            runs: 0,
            prev_hash: None,
            prev_value: None,
            total_raw_bytes: 0,
            distinct_raw_bytes: 0,
            total_prefix_saved: 0,
            prefix_pairs: 0,
            byte_hist: [0u32; 256],
            entropy_bytes_seen: 0,
            lane_counts,
            lane_samples: 0,
        }
    }

    fn begin_stratum(&mut self, stratum: usize) {
        self.ndv.begin_stratum(stratum);
        self.prev_value = None;
    }

    fn observe(&mut self, bytes: &[u8]) {
        self.non_null += 1;
        self.total_raw_bytes += bytes.len();

        let hash = hash_bytes(bytes);
        if self.ndv.insert(hash) {
            self.distinct_raw_bytes += bytes.len();
        }
        if self.prev_hash != Some(hash) {
            self.runs += 1;
            self.prev_hash = Some(hash);
        }

        if let Some(prev) = self.prev_value.as_deref() {
            self.prefix_pairs += 1;
            self.total_prefix_saved += common_prefix_len(prev, bytes);
        }
        let prev_buf = self.prev_value.get_or_insert_with(Vec::new);
        prev_buf.clear();
        prev_buf.extend_from_slice(bytes);

        if self.entropy_bytes_seen < ENTROPY_SAMPLE_BYTES {
            let take = bytes
                .len()
                .min(ENTROPY_SAMPLE_BYTES - self.entropy_bytes_seen);
            for &byte in &bytes[..take] {
                self.byte_hist[usize::from(byte)] += 1;
            }
            self.entropy_bytes_seen += take;
        }

        if !self.lane_counts.is_empty()
            && self.lane_samples < 2_048
            && bytes.len() == self.lane_counts.len()
        {
            for (lane, &byte) in bytes.iter().enumerate() {
                self.lane_counts[lane][usize::from(byte)] += 1;
            }
            self.lane_samples += 1;
        }
    }

    fn finish(self, scale: f64, plain_len_prefix_bytes: usize) -> ColumnProfile {
        if self.non_null == 0 {
            return ColumnProfile::empty(self.fixed_width);
        }

        let summary = self.ndv.finish();
        let distinct_full = summary.distinct_full;
        let est_total_non_null =
            usize_from_f64_saturated((self.non_null as f64 * scale).round()).max(self.non_null);
        let estimated_ndv =
            estimate_row_group_ndv_stratified(summary, self.non_null, est_total_non_null);

        let avg_distinct_raw = self.distinct_raw_bytes as f64 / distinct_full.max(1) as f64;
        let prefix_overhead = plain_len_prefix_bytes as f64;

        let prefix_savings_ratio = if self.total_raw_bytes > 0 {
            self.total_prefix_saved as f64 / self.total_raw_bytes as f64
        } else {
            0.0
        };
        let avg_prefix_saved_bytes = if self.prefix_pairs > 0 {
            self.total_prefix_saved as f64 / self.prefix_pairs as f64
        } else {
            0.0
        };

        let (low_entropy_lanes, lane_entropy) = if !self.lane_counts.is_empty() {
            summarize_byte_lanes(&self.lane_counts, self.lane_samples)
        } else {
            (0, shannon_entropy(&self.byte_hist, self.entropy_bytes_seen))
        };

        ColumnProfile {
            non_null_sampled: self.non_null,
            estimated_total_non_null: est_total_non_null,
            distinct_full,
            run_count: self.runs,
            estimated_ndv,
            avg_distinct_plain_bytes: avg_distinct_raw + prefix_overhead,
            avg_delta_bits: None,
            monotonic_fraction: 0.0,
            low_entropy_byte_lanes: low_entropy_lanes,
            fixed_byte_width: self.fixed_width,
            prefix_savings_ratio,
            avg_prefix_saved_bytes,
            byte_entropy_bits: lane_entropy,
        }
    }
}

fn visit_byte_array_values(array: &ArrayRef, mut visit: impl FnMut(&[u8])) {
    match array.data_type() {
        DataType::Utf8 => {
            let strings = array.as_string::<i32>();
            for idx in 0..strings.len() {
                if strings.is_valid(idx) {
                    visit(strings.value(idx).as_bytes());
                }
            }
        }
        DataType::LargeUtf8 => {
            let strings = array.as_string::<i64>();
            for idx in 0..strings.len() {
                if strings.is_valid(idx) {
                    visit(strings.value(idx).as_bytes());
                }
            }
        }
        DataType::Utf8View => {
            let strings = array.as_string_view();
            for idx in 0..strings.len() {
                if strings.is_valid(idx) {
                    visit(strings.value(idx).as_bytes());
                }
            }
        }
        DataType::Binary => {
            let bins = array.as_binary::<i32>();
            for idx in 0..bins.len() {
                if bins.is_valid(idx) {
                    visit(bins.value(idx));
                }
            }
        }
        DataType::LargeBinary => {
            let bins = array.as_binary::<i64>();
            for idx in 0..bins.len() {
                if bins.is_valid(idx) {
                    visit(bins.value(idx));
                }
            }
        }
        DataType::BinaryView => {
            let bins = array.as_binary_view();
            for idx in 0..bins.len() {
                if bins.is_valid(idx) {
                    visit(bins.value(idx));
                }
            }
        }
        _ => {}
    }
}

fn common_prefix_len(left: &[u8], right: &[u8]) -> usize {
    left.iter()
        .zip(right.iter())
        .take_while(|(lhs, rhs)| lhs == rhs)
        .count()
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    bytes.hash(&mut hasher);
    hasher.finish()
}

fn summarize_byte_lanes(lanes: &[[u32; 256]], total: usize) -> (usize, f64) {
    if lanes.is_empty() || total == 0 {
        return (0, 0.0);
    }
    let mut low_entropy_count = 0usize;
    let mut entropy_sum = 0.0f64;
    for hist in lanes {
        let entropy = shannon_entropy(hist, total);
        entropy_sum += entropy;
        if entropy <= 4.5 {
            low_entropy_count += 1;
        }
    }
    (low_entropy_count, entropy_sum / lanes.len() as f64)
}

fn shannon_entropy(hist: &[u32; 256], total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv_total = 1.0 / (total as f64);
    let mut entropy = 0.0f64;
    for &count in hist {
        if count > 0 {
            let prob = f64::from(count) * inv_total;
            entropy -= prob * prob.log2();
        }
    }
    entropy
}

fn fixed_width_for_physical(physical_type: PhysicalType, type_length: i32) -> usize {
    match physical_type {
        PhysicalType::BOOLEAN => 1,
        PhysicalType::INT32 | PhysicalType::FLOAT => 4,
        PhysicalType::INT64 | PhysicalType::DOUBLE => 8,
        PhysicalType::INT96 => 12,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => usize::try_from(type_length).unwrap_or(0),
        PhysicalType::BYTE_ARRAY => 0,
    }
}

pub(crate) fn bits_required(cardinality: usize) -> usize {
    if cardinality <= 1 {
        1
    } else {
        (usize::BITS - (cardinality - 1).leading_zeros()) as usize
    }
}

pub(crate) fn usize_from_f64_saturated(value: f64) -> usize {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= (usize::MAX as f64) {
        usize::MAX
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is finite and clamped within [0, usize::MAX]"
        )]
        let converted = value as usize;
        converted
    }
}

#[cfg(test)]
mod tests {
    use super::StratumNdvSummary;
    use super::estimate_row_group_ndv_stratified;

    #[test]
    fn test_estimate_row_group_ndv_stratified_distributions() {
        // 1. Fixed small enum (NDV = 50 across 1M rows): saturated in first half.
        let small = StratumNdvSummary {
            distinct_half: 50,
            distinct_full: 50,
            sum_stratum_distinct: 400,
            sum_stratum_distinct_sq: 8 * 50 * 50,
        };
        assert_eq!(
            estimate_row_group_ndv_stratified(small, 4_096, 1_000_000),
            50
        );

        // 2. Medium i.i.d. uniform (true NDV = 10_000 across 1M rows).
        let medium = StratumNdvSummary {
            distinct_half: 1_852,
            distinct_full: 3_361,
            sum_stratum_distinct: 3_992,
            sum_stratum_distinct_sq: 8 * 499 * 499,
        };
        let est_medium = estimate_row_group_ndv_stratified(medium, 4_096, 1_000_000);
        assert!(
            (9_000..=11_000).contains(&est_medium),
            "expected ~10_000, got {est_medium}"
        );

        // 3. Medium-high i.i.d. uniform (true NDV = 150_000, e.g. openpowerlifting:Name).
        let med_high = StratumNdvSummary {
            distinct_half: 2_034,
            distinct_full: 4_040,
            sum_stratum_distinct: 4_088,
            sum_stratum_distinct_sq: 8 * 511 * 511,
        };
        let est_150k = estimate_row_group_ndv_stratified(med_high, 4_096, 1_000_000);
        assert!(
            (135_000..=165_000).contains(&est_150k),
            "expected ~150_000, got {est_150k}"
        );

        // 4. High i.i.d. uniform (true NDV = 400_000, e.g. Bimbo client ID).
        let high = StratumNdvSummary {
            distinct_half: 2_043,
            distinct_full: 4_075,
            sum_stratum_distinct: 4_093,
            sum_stratum_distinct_sq: 8 * 511 * 511,
        };
        let est_400k = estimate_row_group_ndv_stratified(high, 4_096, 1_000_000);
        assert!(
            (360_000..=450_000).contains(&est_400k),
            "expected ~400_000, got {est_400k}"
        );

        // 5. Locally clustered / sorted stream (stackoverflow-postlinks CreationDate/PostId):
        //    8 disjoint strata each with ~100 distinct values repeated ~5x locally, near-zero
        //    cross-stratum overlap -> must scale linearly to ~195k, NOT ~2,300!
        let clustered = StratumNdvSummary {
            distinct_half: 400,
            distinct_full: 798,
            sum_stratum_distinct: 800,
            sum_stratum_distinct_sq: 8 * 100 * 100,
        };
        let est_clustered = estimate_row_group_ndv_stratified(clustered, 4_096, 1_000_000);
        assert!(
            (175_000..=220_000).contains(&est_clustered),
            "expected ~195_000 for disjoint clustered strata, got {est_clustered}"
        );

        // 6. Unique primary key across 1M rows.
        let unique = StratumNdvSummary {
            distinct_half: 2_048,
            distinct_full: 4_096,
            sum_stratum_distinct: 4_096,
            sum_stratum_distinct_sq: 8 * 512 * 512,
        };
        assert_eq!(
            estimate_row_group_ndv_stratified(unique, 4_096, 1_000_000),
            1_000_000
        );
    }
}
