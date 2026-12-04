// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded probe and trial compression for integer, float, and decimal dictionary selection.
//!
//! Ordinary 1% samples under-rate medium-cardinality dictionaries (thousands of distinct values in
//! a 100K–2M row chunk) because the dictionary table is paid in full on a small sample, while an
//! unpenalized analytical formula over-selects dictionaries against fast SIMD encodings (`FoR`,
//! `BitPacking`, `ALP`) and entropy codecs (`Pco`).
//!
//! This module parallels `bytes_candidate`:
//! 1. Runs as a Pass-2 [`DeferredEstimate::Callback`] after sampled schemes have established
//!    `best_so_far`.
//! 2. Screens inputs with fast lower-bound gates (stratified `2,048`- and `8,192`-row probes with
//!    a collision cardinality bound and a code bit-width histogram lower bound, plus an aligned
//!    `8,192`-row pre-trial on multi-chunk inputs that scales sampled `codes` and singleton
//!    `values`) so high-cardinality, `RunEnd`, `Sparse`, and `BitPacking`-dominated columns exit
//!    before full-chunk materialization or cascade compression.
//! 3. Builds a frequency-ordered [`DictArray`] (`<= valid_rows / 2`) in a single hash pass,
//!    cascade-compresses its children, and measures exact compressed bytes plus a quadratic
//!    patch-density penalty on `codes`.
//! 4. Requires clearing [`MIN_RELATIVE_SAVINGS`] over `best_so_far` before replacing flat
//!    encodings with dictionary gather indirection, while caching [`TrialOutput`] so winning
//!    dictionaries are never encoded twice.

use std::cmp::Ordering;
use std::hash::Hash;

use rustc_hash::FxBuildHasher;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::Patched;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::decimal::DecimalArrayExt;
use vortex_array::arrays::dict::DictArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::match_each_decimal_value_type;
use vortex_array::match_each_native_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_utils::aliases::hash_map::HashMap;

use super::dictionary_encoded;
use crate::CascadingCompressor;
use crate::compressor::TrialOutput;
use crate::compressor::exact_uncompressed_size;
use crate::compressor::sample_aligned_chunks;
use crate::compressor::sample_slices;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;

/// Maximum dictionary entries supported (`u32` codes).
const MAX_DICTIONARY_ENTRIES: usize = u32::MAX as usize;

/// Number of stratified probe slices distributed across the input.
const PROBE_RANGE_COUNT: u32 = 128;

/// Rows per slice in the fast head probe (`128 * 16 = 2,048` rows) that screens out unique inputs.
const HEAD_PROBE_RANGE_SIZE: u32 = 16;

/// Rows per slice in the full probe (`128 * 64 = 8,192` rows).
const PROBE_RANGE_SIZE: u32 = 64;

/// Minimum valid rows in the head probe before zero repeats rejects the column as unique.
const MIN_HEAD_PROBE_ROWS: usize = 1024;

/// Per-chunk header and bin-table floor of integer Pco (`Pco::chunk_metas_nbytes` in `vortex-pco`).
const PCO_HEADER_FLOOR_BYTES: u64 = 100;

/// Minimum byte savings required on non-tiny inputs (`uncompressed_nbytes >= 512` B) when competing
/// against a compressed rival to amortize serialized `vortex.dict` FlatBuffer metadata.
const MIN_NET_BYTES_SAVED: u64 = 64;

/// Minimum relative byte savings percentage (7%) required for numeric `Dict` to replace a competing
/// compressed representation (`best_so_far`), amortizing dictionary gather indirection.
const MIN_RELATIVE_SAVINGS_PCT: u64 = 7;

/// Fractional form of [`MIN_RELATIVE_SAVINGS_PCT`].
const MIN_RELATIVE_SAVINGS: f64 = MIN_RELATIVE_SAVINGS_PCT as f64 / 100.0;

/// Quadratic patch-density penalty weight (`ceil(patch_count^2 * 256 / (len * 8))` bytes)
/// applied to patched dictionary `codes`.
const PATCH_DENSITY_COST_BITS: u64 = 256;

/// Per-array parameters shared across admission gates during a dictionary estimate pass.
#[derive(Clone, Copy)]
struct AdmissionContext {
    /// Total logical length of the candidate array (including nulls).
    total_rows: usize,
    /// Number of valid (non-null) rows in the candidate array.
    valid_rows: usize,
    /// Maximum allowed dictionary entries (`valid_rows / 2`).
    max_entries: usize,
    /// Exact canonical uncompressed byte size of the candidate array.
    uncompressed_nbytes: u64,
    /// Whether an integer entropy coder (such as `vortex.int.pco`) is active in the compressor.
    has_int_entropy_scheme: bool,
    /// Estimated byte size of the best non-dictionary rival seen so far.
    rival_nbytes: f64,
    /// Whether at least one rival compressed the input below its canonical size.
    has_compressed_rival: bool,
}

/// Returns a deferred Pass-2 dictionary estimate for integer, float, or decimal arrays.
pub(super) fn numeric_dictionary_estimate(scheme: &'static dyn Scheme) -> CompressionEstimate {
    CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
        move |compressor, data, best_so_far, compress_ctx, exec_ctx| {
            estimate_numeric_dictionary(
                scheme,
                compressor,
                data,
                best_so_far,
                compress_ctx,
                exec_ctx,
            )
        },
    )))
}

/// Encodes `array` as an unconstrained frequency-ordered [`DictArray`] (codes carry validity,
/// `values` hold only valid entries).
pub(super) fn encode_numeric_dict_unconstrained(
    array: &ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<DictArray> {
    Ok(
        build_numeric_dict(array, MAX_DICTIONARY_ENTRIES, None, exec_ctx)?
            .ok_or_else(|| {
                vortex_error::vortex_err!("unconstrained dictionary encode cannot overflow")
            })?
            .dict,
    )
}

/// Evaluates whether `scheme` beats `best_so_far` by the required indirection and patch margin,
/// caching a measured [`TrialOutput`] when trial compression runs.
fn estimate_numeric_dictionary(
    scheme: &'static dyn Scheme,
    compressor: &CascadingCompressor,
    data: &ArrayAndStats,
    best_so_far: Option<EstimateScore>,
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<EstimateVerdict> {
    let best_ratio = match best_so_far {
        Some(EstimateScore::FiniteCompression(ratio)) if ratio > 1.0 => ratio,
        Some(EstimateScore::ZeroBytes) => return Ok(EstimateVerdict::Skip),
        _ => 1.0,
    };
    let has_compressed_rival = best_ratio > 1.0;

    let array = data.array();
    let total_rows = array.len();
    if total_rows == 0 {
        return Ok(EstimateVerdict::Skip);
    }

    let mask = array.validity()?.execute_mask(total_rows, exec_ctx)?;
    let valid_rows = mask.true_count();
    if valid_rows == 0 {
        return Ok(EstimateVerdict::Skip);
    }

    let max_entries = (valid_rows / 2).min(MAX_DICTIONARY_ENTRIES);
    if max_entries == 0 {
        return Ok(EstimateVerdict::Skip);
    }

    let uncompressed_nbytes = exact_uncompressed_size(array, exec_ctx)?;
    if uncompressed_nbytes == 0 {
        return Ok(EstimateVerdict::Skip);
    }
    let rival_nbytes = uncompressed_nbytes as f64 / best_ratio;
    let adm = AdmissionContext {
        total_rows,
        valid_rows,
        max_entries,
        uncompressed_nbytes,
        has_int_entropy_scheme: compressor.has_int_entropy_scheme(),
        rival_nbytes,
        has_compressed_rival,
    };

    let head_probe_rows = (PROBE_RANGE_COUNT as usize) * (HEAD_PROBE_RANGE_SIZE as usize);
    let full_probe_rows = (PROBE_RANGE_COUNT as usize) * (PROBE_RANGE_SIZE as usize);
    let run_full_probe = total_rows > full_probe_rows;
    if total_rows > head_probe_rows
        && let Some(head) = probe_array(data, &mask, HEAD_PROBE_RANGE_SIZE, !run_full_probe)
        && (head.exceeds_cardinality_bound(max_entries)
            || (!run_full_probe && !admit_probe(&head, adm)))
    {
        return Ok(EstimateVerdict::Skip);
    }
    let mut full_probe = None;
    if run_full_probe {
        full_probe = probe_array(data, &mask, PROBE_RANGE_SIZE, true);
        if let Some(sample) = full_probe.as_ref()
            && (sample.exceeds_cardinality_bound(max_entries) || !admit_probe(sample, adm))
        {
            return Ok(EstimateVerdict::Skip);
        }
    }

    if !passes_aligned_codes_pretrial(
        scheme,
        compressor,
        array,
        adm,
        full_probe.as_ref(),
        &compress_ctx,
        exec_ctx,
    )? {
        return Ok(EstimateVerdict::Skip);
    }

    let Some(built) = build_numeric_dict(array, max_entries, Some(adm), exec_ctx)? else {
        return Ok(EstimateVerdict::Skip);
    };
    let dictionary = built.dict;

    let dict_len = dictionary.values().len();
    if compress_ctx.is_sample() && dict_len <= 1 {
        return Ok(EstimateVerdict::Skip);
    }
    let compressed = compressor.compress_encoded(
        scheme.id(),
        dictionary_encoded(scheme, &dictionary),
        &compress_ctx,
        exec_ctx,
    )?;

    let raw_nbytes = compressed.nbytes();
    if raw_nbytes == 0 || raw_nbytes >= uncompressed_nbytes {
        return Ok(EstimateVerdict::Skip);
    }

    let (code_patches, has_matching_peer_run) =
        compressed.as_opt::<Dict>().map_or((0, false), |d| {
            (
                extract_patch_count(d.codes()),
                compressor.has_matching_peer_run_encoding(d.codes(), &compress_ctx),
            )
        });

    let patch_cost = patch_density_cost_bytes(total_rows, code_patches, PATCH_DENSITY_COST_BITS);
    let penalized_u64 = raw_nbytes.saturating_add(patch_cost);
    let penalized = penalized_u64 as f64;

    let override_above = override_threshold_bytes(penalized_u64, uncompressed_nbytes);
    let verify_runner_up = !compress_ctx.is_sample() && !compress_ctx.in_runner_up_check();
    data.insert_trial_output(TrialOutput::with_override_threshold(
        scheme.id(),
        compressed,
        override_above,
        verify_runner_up,
    ));

    // When an eligible peer scheme at this site directly produces the same run encoding as
    // `codes` and at least one rival compressed the input, prefer root run-encoding so the
    // dictionary is decoded per run rather than per row. Caching `TrialOutput` first ensures that
    // if the winning scheme ends up strictly larger than `override_above`, the measured
    // dictionary still rescues the column while an equal-size peer run scheme keeps the win.
    if has_matching_peer_run && has_compressed_rival {
        return Ok(EstimateVerdict::Skip);
    }

    if !clears_margin(penalized, adm) {
        return Ok(EstimateVerdict::Skip);
    }

    let penalized_ratio = ((uncompressed_nbytes as f64 / penalized) * (1.0 - MIN_RELATIVE_SAVINGS))
        .max(1.0f64.next_up());
    let ratio = if penalized_ratio > best_ratio {
        penalized_ratio
    } else {
        best_ratio.next_up()
    };
    Ok(EstimateVerdict::Ratio(ratio))
}

/// Fast pre-trial on `8 * 1,024 = 8,192` FastLanes-aligned rows for multi-chunk inputs
/// (`>= 32,768` rows): projects compressed `codes`, `values`, and patch density to full length
/// before materializing a full-chunk dictionary.
fn passes_aligned_codes_pretrial(
    scheme: &'static dyn Scheme,
    compressor: &CascadingCompressor,
    array: &ArrayRef,
    adm: AdmissionContext,
    full_probe: Option<&NumericProbe>,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    const PRETRIAL_MIN_ROWS: usize = 32_768;
    const PRETRIAL_CHUNK_LEN: usize = 1024;
    const PRETRIAL_CHUNK_COUNT: u32 = 8;

    if adm.total_rows < PRETRIAL_MIN_ROWS || !adm.has_compressed_rival {
        return Ok(true);
    }
    let Some(sample_arr) = sample_aligned_chunks(array, PRETRIAL_CHUNK_LEN, PRETRIAL_CHUNK_COUNT)
    else {
        return Ok(true);
    };
    let sample_rows = sample_arr.len();
    if sample_rows == 0 {
        return Ok(true);
    }
    let Some(built) = build_numeric_dict(&sample_arr, adm.max_entries, None, exec_ctx)? else {
        return Ok(false);
    };
    let dict_len = built.dict.values().len();
    if dict_len <= 1 || built.valid_rows == 0 {
        return Ok(true);
    }

    // Bound projected cardinality by both the 8-chunk aligned sample and the 128-slice stratified
    // `full_probe` so sharded/periodic inputs that miss repeats across 8 blocks are not
    // over-extrapolated, while never exceeding the physical domain of `array.dtype()`.
    let entry_cap = adm.max_entries.min(dtype_max_entries(array.dtype()));
    let aligned_est = estimate_total_entries(
        adm.valid_rows,
        built.valid_rows,
        dict_len,
        built.singletons,
        built.doubletons,
        entry_cap,
    );
    let est_entries = match full_probe {
        Some(probe) if probe.rows > 0 => {
            let probe_est = estimate_total_entries(
                adm.valid_rows,
                probe.rows,
                probe.distinct,
                probe.singletons,
                probe.doubletons,
                entry_cap,
            );
            aligned_est.min(probe_est).max(dict_len as f64)
        }
        _ => aligned_est.max(dict_len as f64),
    };
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let est_entries_usize = est_entries as usize;

    // When `est_entries` crosses the `u8 -> u16` code-width boundary while an integer entropy coder
    // (such as `PcoScheme`, which skips `u8`) is enabled, widen sample `codes` to `u16` so sample
    // compression prices the full chunk's entropy-coded `u16` codes accurately.
    let sample_dict = if adm.has_int_entropy_scheme && dict_len <= 256 && est_entries_usize > 256 {
        widen_dict_codes_u8_to_u16(built.dict, exec_ctx)?
    } else {
        built.dict
    };

    let sample_ctx = compress_ctx.clone().with_sampling();
    let sample_compressed = compressor.compress_encoded(
        scheme.id(),
        dictionary_encoded(scheme, &sample_dict),
        &sample_ctx,
        exec_ctx,
    )?;
    let Some(dict_view) = sample_compressed.as_opt::<Dict>() else {
        return Ok(true);
    };
    let sample_codes = dict_view.codes();
    let scale = adm.total_rows as f64 / sample_rows as f64;
    let est_codes_bytes =
        estimate_scaled_child_bytes(compressor, sample_codes, scale, adm.valid_rows, false);
    let est_values_bytes = estimate_scaled_child_bytes(
        compressor,
        dict_view.values(),
        est_entries / dict_len as f64,
        est_entries_usize,
        true,
    );

    let sample_patches = extract_patch_count(sample_codes);
    // Bit-packed codes pay a step-function bit-width jump across every valid row when full-chunk
    // cardinality crosses a power-of-two boundary; entropy coders (e.g. `Pco`) pay per-symbol
    // Shannon entropy instead and do not jump by +1 bit/row across powers of two.
    let extra_code_bytes = if sample_patches == 0
        && !compressor.is_run_encoded(sample_codes)
        && !compressor.is_int_entropy_encoded(sample_codes)
    {
        let already_paid_bw = if sample_codes.is::<Primitive>() {
            u32::try_from(sample_codes.dtype().as_ptype().bit_width()).unwrap_or(32)
        } else {
            min_code_bit_width(dict_len)
        };
        let needed_bw = min_code_bit_width(est_entries_usize);
        let extra_bw = usize::try_from(needed_bw.saturating_sub(already_paid_bw)).unwrap_or(0);
        adm.valid_rows.saturating_mul(extra_bw).div_ceil(8) as f64
    } else {
        0.0
    };

    // Apply 25% slack to projected patch count so the pre-trial remains optimistic.
    let est_patches = (sample_patches
        .saturating_mul(adm.total_rows)
        .saturating_mul(3))
        / (sample_rows * 4);
    let est_patch_cost =
        patch_density_cost_bytes(adm.total_rows, est_patches, PATCH_DENSITY_COST_BITS) as f64;
    let est_penalized = est_codes_bytes + extra_code_bytes + est_values_bytes + est_patch_cost;
    Ok(clears_margin(est_penalized, adm))
}

/// Widens `u8` dictionary codes to `u16` while preserving values, validity, and invariants.
fn widen_dict_codes_u8_to_u16(
    dict: DictArray,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<DictArray> {
    let codes = dict.codes().clone().execute::<PrimitiveArray>(exec_ctx)?;
    if codes.ptype() != PType::U8 {
        return Ok(dict);
    }
    let widened: Buffer<u16> = codes
        .as_slice::<u8>()
        .iter()
        .map(|&c| u16::from(c))
        .collect();
    let widened_codes = PrimitiveArray::new(widened, codes.validity()?).into_array();
    // SAFETY: widening each `u8` code to `u16` preserves all code values, validity, and
    // `all_values_referenced` invariants of `dict`.
    Ok(unsafe {
        DictArray::new_unchecked(widened_codes, dict.values().clone())
            .set_all_values_referenced(dict.has_all_values_referenced())
    })
}

/// Projects a sample-compressed `codes` or `values` child to full size, scaling fixed-overhead
/// metadata reported by registered schemes' [`Scheme::fixed_nbytes`] hooks by physical chunk count
/// rather than multiplying them by `scale`.
fn estimate_scaled_child_bytes(
    compressor: &CascadingCompressor,
    child: &ArrayRef,
    scale: f64,
    full_valid_rows: usize,
    include_non_fixed_floor: bool,
) -> f64 {
    let total_nbytes = child.nbytes();
    let (raw_fixed, scaled_fixed) = compressor.scaled_tree_fixed_nbytes(child, full_valid_rows);
    if raw_fixed > 0 {
        let payload = total_nbytes.saturating_sub(raw_fixed) as f64;
        scaled_fixed + payload * scale
    } else if !include_non_fixed_floor {
        (total_nbytes as f64) * scale
    } else {
        let fixed = total_nbytes.min(128) as f64;
        let payload = total_nbytes.saturating_sub(128) as f64;
        fixed + payload * scale
    }
}

/// Conservatively lower-bounds total distinct entries in `total_valid_rows` from a sample's
/// distinct, singleton, and doubleton counts, capped at `entry_cap`.
fn estimate_total_entries(
    total_valid_rows: usize,
    sample_valid_rows: usize,
    sample_distinct: usize,
    singletons: usize,
    doubletons: usize,
    entry_cap: usize,
) -> f64 {
    let values_scale = (total_valid_rows as f64 / sample_valid_rows as f64).max(1.0);
    let unseen_factor = values_scale - 1.0;
    let singletons_f = singletons as f64;
    let doubletons_f = doubletons as f64;
    let linear_unseen = singletons_f * unseen_factor;
    let chao1_unseen = if doubletons > 0 {
        (singletons_f * singletons_f) / (2.0 * doubletons_f)
    } else {
        f64::INFINITY
    };
    // Every value with multiplicity `m >= 2` satisfies
    // `P(seen once) <= 2 * (scale - 1) * P(seen twice)`, so
    // `(singletons - 2 * (scale - 1) * doubletons)_+` lower-bounds true `m == 1` singletons,
    // whose expected unseen count is `1.0 * unseen_factor` per observed singleton.
    let true_singleton_unseen =
        (singletons_f - 2.0 * unseen_factor * doubletons_f).max(0.0) * unseen_factor;
    let est_unseen = (0.5 * linear_unseen.min(chao1_unseen)).max(0.75 * true_singleton_unseen);
    (sample_distinct as f64 + est_unseen).min(entry_cap as f64)
}

/// Maximum physically possible distinct values for `dtype`, capped at [`MAX_DICTIONARY_ENTRIES`].
fn dtype_max_entries(dtype: &DType) -> usize {
    let byte_width = match dtype {
        DType::Primitive(ptype, _) => ptype.byte_width(),
        DType::Decimal(dec_dtype, _) => dec_dtype.canonical_values_type().byte_width(),
        _ => return MAX_DICTIONARY_ENTRIES,
    };
    match byte_width {
        1 => 1usize << 8,
        2 => 1usize << 16,
        _ => MAX_DICTIONARY_ENTRIES,
    }
}

/// Checks whether `penalized_nbytes` beats `adm.rival_nbytes` by [`MIN_RELATIVE_SAVINGS`] (and
/// [`MIN_NET_BYTES_SAVED`] on non-tiny inputs when competing against a compressed rival).
fn clears_margin(penalized_nbytes: f64, adm: AdmissionContext) -> bool {
    if penalized_nbytes >= adm.rival_nbytes || adm.rival_nbytes <= 0.0 || adm.total_rows == 0 {
        return false;
    }
    if !adm.has_compressed_rival {
        return true;
    }
    let saved = adm.rival_nbytes - penalized_nbytes;
    if adm.uncompressed_nbytes >= 512 && saved < MIN_NET_BYTES_SAVED as f64 {
        return false;
    }
    saved * 100.0 >= adm.rival_nbytes * MIN_RELATIVE_SAVINGS_PCT as f64
}

/// Computes the maximum actual byte size a different winning scheme may have without being
/// replaced by [`TrialOutput`] (i.e. [`TrialOutput`] overrides strictly above this threshold).
fn override_threshold_bytes(penalized_nbytes: u64, uncompressed_nbytes: u64) -> u64 {
    let keep_num = u128::from(100 - MIN_RELATIVE_SAVINGS_PCT);
    let by_rel = if penalized_nbytes == 0 {
        0
    } else {
        let by_rel_u128 = (u128::from(penalized_nbytes) * 100 - 1) / keep_num;
        u64::try_from(by_rel_u128).unwrap_or(u64::MAX)
    };
    let by_net = if uncompressed_nbytes >= 512 {
        penalized_nbytes.saturating_add(MIN_NET_BYTES_SAVED - 1)
    } else {
        penalized_nbytes
    };
    by_rel.max(by_net)
}

/// Computes the quadratic patch-density penalty (`ceil(patch_count^2 * cost_bits / (len * 8))`).
fn patch_density_cost_bytes(len: usize, patch_count: usize, cost_bits: u64) -> u64 {
    if len == 0 || patch_count == 0 || cost_bits == 0 {
        return 0;
    }
    let patch_count = u64::try_from(patch_count).unwrap_or(u64::MAX);
    let len = u64::try_from(len).unwrap_or(u64::MAX);
    patch_count
        .saturating_mul(patch_count)
        .saturating_mul(cost_bits)
        .div_ceil(len.saturating_mul(8))
}

/// Extracts exception patch count from `codes` (handling `Patched`, `Masked`, `BitPacked`, and
/// `Sparse` encodings).
fn extract_patch_count(array: &ArrayRef) -> usize {
    if let Some(patched) = array.as_opt::<Patched>() {
        return patched.patch_indices().len();
    }
    if let Some(masked) = array.as_opt::<Masked>() {
        return extract_patch_count(masked.child());
    }
    for (idx, slot) in array.slots().iter().enumerate() {
        if let Some(child) = slot.as_ref()
            && array.slot_name(idx) == "patch_indices"
        {
            return child.len();
        }
    }
    0
}

/// Returns the bit width required to address `distinct_count` dictionary codes (`0` when `<= 1`).
fn min_code_bit_width(distinct_count: usize) -> u32 {
    if distinct_count <= 1 {
        0
    } else {
        let max_code = u32::try_from(distinct_count - 1).unwrap_or(u32::MAX);
        u32::BITS - max_code.leading_zeros()
    }
}

/// Builds a `[u64; 33]` code bit-width frequency histogram in `O(K)` quickselect steps.
fn histogram_from_counts(mut freqs: Vec<u32>, valid_rows: usize, max_bw: u32) -> [u64; 33] {
    let mut histogram = [0u64; 33];
    if freqs.is_empty() {
        return histogram;
    }
    if max_bw == 0 {
        histogram[0] = valid_rows as u64;
        return histogram;
    }
    let mut hi = freqs.len();
    for bw in (0..max_bw).rev() {
        let cap = 1usize << bw;
        if cap < hi {
            freqs[..hi].select_nth_unstable_by(cap, |a, b| b.cmp(a));
            histogram[(bw + 1) as usize] = freqs[cap..hi].iter().map(|&c| u64::from(c)).sum();
            hi = cap;
        }
    }
    histogram[0] = u64::from(freqs[0]);
    histogram
}

/// Lower-bound admission gate over a code bit-width histogram (exact or probed).
///
/// Every flat code encoding (`Primitive`, `Sparse`, global `BitPacking`, per-block `BitPacking` v2)
/// needs at least `bw` bits per occurrence in bucket `bw` (and `0` bits for the most-frequent
/// code `0`), so `per_block_v2` lower-bounds all of them simultaneously. Only run-length encoding
/// and integer entropy coding (`Pco`, which requires `u16+` codes) can beat `per_block_v2`.
#[expect(clippy::too_many_arguments)]
fn admit_histogram(
    histogram: &[u64; 33],
    max_bw: u32,
    distinct: usize,
    est_runs: Option<u64>,
    scale_num: u64,
    scale_den: u64,
    slack_num: u64,
    slack_den: u64,
    adm: AdmissionContext,
) -> bool {
    if distinct > adm.max_entries {
        return false;
    }

    let mut v2_bits = 0u64;
    for bw in 1..=(max_bw as usize) {
        v2_bits = v2_bits.saturating_add(histogram[bw].saturating_mul(bw as u64));
    }
    let scaled_v2_bits =
        (v2_bits.saturating_mul(scale_num) / scale_den).saturating_mul(slack_num) / slack_den;
    let mut min_codes_bytes = scaled_v2_bits / 8;

    if let Some(runs) = est_runs {
        let rle_bytes = runs.saturating_mul(u64::from(max_bw) + 8).div_ceil(8);
        min_codes_bytes = min_codes_bytes.min(rle_bytes);
    }

    if adm.has_int_entropy_scheme && max_bw > 8 {
        let mut entropy_bits = 0u64;
        for bw in 2..=(max_bw as usize) {
            entropy_bits =
                entropy_bits.saturating_add(histogram[bw].saturating_mul((bw - 1) as u64));
        }
        let scaled_entropy_bits = (entropy_bits.saturating_mul(scale_num) / scale_den)
            .saturating_mul(slack_num)
            / slack_den;
        let entropy_bytes = (scaled_entropy_bits / 8).saturating_add(PCO_HEADER_FLOOR_BYTES);
        min_codes_bytes = min_codes_bytes.min(entropy_bytes);
    }

    let min_values_bytes = if distinct >= 2 { 8 } else { 0 };
    clears_margin(min_codes_bytes.saturating_add(min_values_bytes) as f64, adm)
}

/// Summary statistics from a stratified probe of a primitive or decimal array.
struct NumericProbe {
    /// Number of adjacent rows sampled per stratified range.
    range_size: u32,
    /// Count of valid probed elements.
    rows: usize,
    /// Count of distinct valid probed values.
    distinct: usize,
    /// Count of distinct probed values observed exactly once.
    singletons: usize,
    /// Count of distinct probed values observed exactly twice.
    doubletons: usize,
    /// Count of adjacent valid pairs examined within probe slices.
    adjacent_pairs: usize,
    /// Count of adjacent valid pairs where the value changed.
    adjacent_changes: usize,
    /// Probed frequency histogram bucketed by frequency-sorted code bit width (`0..=32`).
    histogram: [u64; 33],
    /// Minimum code bit width needed to address `distinct` probed values.
    max_bw: u32,
}

impl NumericProbe {
    /// Conservative collision lower bound on full-chunk distinct count from a stratified probe:
    /// rejects when observed repeats imply even a safety-margined distinct count exceeds
    /// `max_entries`.
    fn exceeds_cardinality_bound(&self, max_entries: usize) -> bool {
        if self.distinct > max_entries {
            return true;
        }
        if self.rows < MIN_HEAD_PROBE_ROWS {
            return false;
        }
        let collisions = self.rows.saturating_sub(self.distinct);
        let safety_factor = if self.rows < 4096 { 8u128 } else { 4u128 };
        let num = (self.rows as u128) * (self.rows as u128);
        let den = safety_factor * (collisions as u128 + 1);
        (num / den) > (max_entries as u128)
    }
}

/// Collects a [`NumericProbe`] of `PROBE_RANGE_COUNT * range_size` elements from `data`.
fn probe_array(
    data: &ArrayAndStats,
    mask: &Mask,
    range_size: u32,
    build_histogram: bool,
) -> Option<NumericProbe> {
    match data.array().dtype() {
        DType::Primitive(ptype, _) => {
            let prim = data.array_as_primitive();
            match_each_native_ptype!(*ptype, |T| {
                probe_typed_slice(
                    prim.as_slice::<T>(),
                    mask,
                    range_size,
                    build_histogram,
                    NativeValue,
                )
            })
        }
        DType::Decimal(dec_dtype, _) => {
            let dec = data.array_as_decimal();
            match_each_decimal_value_type!(dec_dtype.canonical_values_type(), |D| {
                let buf = dec.buffer::<D>();
                probe_typed_slice(buf.as_slice(), mask, range_size, build_histogram, |v| v)
            })
        }
        _ => None,
    }
}

/// Hashes stratified slices of `slice` into a [`NumericProbe`].
fn probe_typed_slice<T, K>(
    slice: &[T],
    mask: &Mask,
    range_size: u32,
    build_histogram: bool,
    key: impl Fn(T) -> K,
) -> Option<NumericProbe>
where
    T: Copy,
    K: Copy + Eq + Hash,
{
    let ranges = sample_slices(slice.len(), range_size, PROBE_RANGE_COUNT);
    let approx_cap = (range_size as usize) * (PROBE_RANGE_COUNT as usize) / 2;
    let mut counts = HashMap::<K, u32, FxBuildHasher>::with_capacity_and_hasher(
        approx_cap.min(slice.len()),
        FxBuildHasher,
    );
    let mut adjacent_pairs = 0usize;
    let mut adjacent_changes = 0usize;

    for (start, end) in ranges {
        let mut previous: Option<K> = None;
        for (offset, &val) in slice[start..end].iter().enumerate() {
            let idx = start + offset;
            if !mask.value(idx) {
                continue;
            }
            let k = key(val);
            if let Some(prev) = &previous {
                adjacent_pairs += 1;
                if *prev != k {
                    adjacent_changes += 1;
                }
            }
            *counts.entry(k).or_insert(0) += 1;
            previous = Some(k);
        }
    }

    let distinct = counts.len();
    let mut rows = 0usize;
    let mut singletons = 0usize;
    let mut doubletons = 0usize;
    let mut freqs = if build_histogram {
        Vec::with_capacity(distinct)
    } else {
        Vec::new()
    };
    for c in counts.into_values() {
        rows += c as usize;
        if c == 1 {
            singletons += 1;
        } else if c == 2 {
            doubletons += 1;
        }
        if build_histogram {
            freqs.push(c);
        }
    }
    if rows == 0 {
        return None;
    }
    let (max_bw, histogram) = if build_histogram {
        let max_bw = min_code_bit_width(distinct);
        (max_bw, histogram_from_counts(freqs, rows, max_bw))
    } else {
        (0, [0u64; 33])
    };

    Some(NumericProbe {
        range_size,
        rows,
        distinct,
        singletons,
        doubletons,
        adjacent_pairs,
        adjacent_changes,
        histogram,
        max_bw,
    })
}

/// Optimistic lower-bound admission gate from a stratified probe (applying 25% slack on sample
/// counts to avoid sampling-noise false negatives).
fn admit_probe(probe: &NumericProbe, adm: AdmissionContext) -> bool {
    let est_runs = (probe.adjacent_pairs > 0
        && probe.adjacent_changes.saturating_mul(4) <= probe.adjacent_pairs)
        .then(|| {
            let total_rows_u64 = adm.total_rows as u64;
            let range_len = u64::from(probe.range_size);
            let pairs = probe.adjacent_pairs as u64;
            let changes = probe.adjacent_changes as u64;
            if changes.saturating_mul(range_len) >= pairs {
                total_rows_u64
                    .saturating_mul(changes)
                    .saturating_mul(3)
                    .div_ceil(pairs.saturating_mul(4))
            } else {
                total_rows_u64
                    .saturating_mul(3)
                    .div_ceil(range_len.saturating_mul(4))
            }
        });

    admit_histogram(
        &probe.histogram,
        probe.max_bw,
        probe.distinct,
        est_runs,
        adm.valid_rows as u64,
        probe.rows as u64,
        3,
        4,
        adm,
    )
}

/// Frequency-ordered [`DictArray`] paired with valid-row and low-frequency entry counts.
struct BuiltNumericDict {
    /// Frequency-ordered dictionary array.
    dict: DictArray,
    /// Number of valid (non-null) rows encoded.
    valid_rows: usize,
    /// Number of dictionary entries observed exactly once.
    singletons: usize,
    /// Number of dictionary entries observed exactly twice.
    doubletons: usize,
}

/// Typed output of [`encode_slice_bounded`].
struct EncodedDictSlice<T> {
    /// Frequency-sorted unique valid dictionary values.
    values: Buffer<T>,
    /// Remapped dictionary codes array carrying the input validity mask.
    codes: ArrayRef,
    /// Number of valid (non-null) rows encoded.
    valid_rows: usize,
    /// Number of dictionary entries observed exactly once.
    singletons: usize,
    /// Number of dictionary entries observed exactly twice.
    doubletons: usize,
}

/// Builds a frequency-ordered [`BuiltNumericDict`] for a primitive or decimal array, returning
/// `None` if distinct values exceed `max_entries` or fail `adm`'s histogram gate.
fn build_numeric_dict(
    array: &ArrayRef,
    max_entries: usize,
    adm: Option<AdmissionContext>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BuiltNumericDict>> {
    let canonical = array.clone().execute::<Canonical>(exec_ctx)?;
    match canonical {
        Canonical::Primitive(prim) => {
            let ptype = prim.ptype();
            match_each_native_ptype!(ptype, |T| {
                build_typed_dict(
                    prim.as_slice::<T>(),
                    prim.validity()?,
                    max_entries,
                    adm,
                    NativeValue,
                    NativePType::total_compare,
                    |values, values_validity| {
                        PrimitiveArray::new(values, values_validity).into_array()
                    },
                    exec_ctx,
                )
            })
        }
        Canonical::Decimal(dec) => {
            let values_type = dec.values_type();
            let decimal_dtype = dec.decimal_dtype();
            match_each_decimal_value_type!(values_type, |D| {
                let buf = dec.buffer::<D>();
                build_typed_dict(
                    buf.as_slice(),
                    dec.validity()?,
                    max_entries,
                    adm,
                    |v| v,
                    |a, b| a.cmp(&b),
                    |values, values_validity| {
                        // SAFETY: `values` holds observed valid values of `decimal_dtype`, and
                        // `values_validity` matches `values.len()`.
                        unsafe {
                            DecimalArray::new_unchecked_handle(
                                BufferHandle::new_host(values.into_byte_buffer()),
                                values_type,
                                decimal_dtype,
                                values_validity,
                            )
                        }
                        .into_array()
                    },
                    exec_ctx,
                )
            })
        }
        other => vortex_error::vortex_bail!(
            "numeric dictionary candidate expects primitive or decimal canonical array, got {}",
            other.dtype()
        ),
    }
}

/// Builds a bounded frequency-ordered [`BuiltNumericDict`] from a typed value slice.
#[expect(clippy::too_many_arguments)]
fn build_typed_dict<T, K>(
    slice: &[T],
    codes_validity: Validity,
    max_entries: usize,
    adm: Option<AdmissionContext>,
    key: impl Fn(T) -> K,
    cmp: impl Fn(T, T) -> Ordering,
    make_values: impl FnOnce(Buffer<T>, Validity) -> ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BuiltNumericDict>>
where
    T: Copy,
    K: Eq + Hash,
{
    let values_validity = match &codes_validity {
        Validity::NonNullable => Validity::NonNullable,
        _ => Validity::AllValid,
    };
    let mask = codes_validity.execute_mask(slice.len(), exec_ctx)?;
    let Some(encoded) =
        encode_slice_bounded(slice, &mask, codes_validity, max_entries, adm, key, cmp)
    else {
        return Ok(None);
    };
    let values_array = make_values(encoded.values, values_validity);
    // SAFETY: `encode_slice_bounded` assigns every valid slot a code in `0..values_array.len()`
    // and every dictionary entry was observed at least once.
    let dict = unsafe {
        DictArray::new_unchecked(encoded.codes, values_array).set_all_values_referenced(true)
    };
    Ok(Some(BuiltNumericDict {
        dict,
        valid_rows: encoded.valid_rows,
        singletons: encoded.singletons,
        doubletons: encoded.doubletons,
    }))
}

/// Remaps raw insertion-order `u32` codes through frequency-sorted `order` into a compact
/// `PrimitiveArray` of code type `C`.
fn remap_codes<C>(raw_codes: &[u32], order: &[u32], codes_validity: Validity) -> ArrayRef
where
    C: NativePType + TryFrom<usize>,
{
    let mut lut = vec![C::zero(); order.len().max(1)];
    for (new_code, &old_code) in order.iter().enumerate() {
        lut[old_code as usize] = C::try_from(new_code)
            .ok()
            .vortex_expect("remapped dictionary code fits in target width");
    }
    let mut out = BufferMut::<C>::with_capacity(raw_codes.len());
    for &raw in raw_codes {
        // SAFETY: `out` has capacity `raw_codes.len()`.
        unsafe { out.push_unchecked(lut[raw as usize]) };
    }
    PrimitiveArray::new(out.freeze(), codes_validity).into_array()
}

/// Single-pass bounded frequency-ordered dictionary builder.
///
/// Aborts as soon as distinct valid values exceed `max_entries`, or when `adm` is provided and the
/// exact code bit-width histogram cannot beat `adm.rival_nbytes`.
fn encode_slice_bounded<T, K>(
    slice: &[T],
    mask: &Mask,
    codes_validity: Validity,
    max_entries: usize,
    adm: Option<AdmissionContext>,
    key: impl Fn(T) -> K,
    cmp: impl Fn(T, T) -> Ordering,
) -> Option<EncodedDictSlice<T>>
where
    T: Copy,
    K: Eq + Hash,
{
    let len = slice.len();
    let init_cap = max_entries.min(len / 2).min(4096);
    let mut map =
        HashMap::<K, u32, FxBuildHasher>::with_capacity_and_hasher(init_cap, FxBuildHasher);
    let mut entries: Vec<(T, u32)> = Vec::with_capacity(init_cap);
    let mut raw_codes: Vec<u32> = Vec::with_capacity(len);
    let mut n_runs = 0usize;
    let mut prev_id = u32::MAX;

    let mut intern = |val: T| -> Option<u32> {
        let k = key(val);
        let id = match map.get(&k) {
            Some(&id) => {
                entries[id as usize].1 += 1;
                id
            }
            None => {
                if entries.len() >= max_entries {
                    return None;
                }
                let id =
                    u32::try_from(entries.len()).vortex_expect("dictionary length fits in u32");
                map.insert(k, id);
                entries.push((val, 1));
                id
            }
        };
        if id != prev_id {
            n_runs += 1;
            prev_id = id;
        }
        Some(id)
    };

    match mask {
        Mask::AllTrue(_) => {
            for &val in slice {
                raw_codes.push(intern(val)?);
            }
        }
        Mask::AllFalse(_) => {
            raw_codes.resize(len, 0);
        }
        Mask::Values(bit_values) => {
            raw_codes.resize(len, 0);
            for idx in bit_values.bit_buffer().set_indices() {
                raw_codes[idx] = intern(slice[idx])?;
            }
        }
    }

    let dict_len = entries.len();
    if let Some(adm_ctx) = adm {
        let max_bw = min_code_bit_width(dict_len);
        let freqs: Vec<u32> = entries.iter().map(|&(_, c)| c).collect();
        let hist = histogram_from_counts(freqs, adm_ctx.valid_rows, max_bw);
        let runs = n_runs.max(1);
        let est_runs = (runs.saturating_mul(4) <= adm_ctx.valid_rows).then_some(runs as u64);
        if !admit_histogram(&hist, max_bw, dict_len, est_runs, 1, 1, 1, 1, adm_ctx) {
            return None;
        }
    }

    let mut valid_rows = 0usize;
    let mut singletons = 0usize;
    let mut doubletons = 0usize;
    for &(_, c) in &entries {
        valid_rows += c as usize;
        if c == 1 {
            singletons += 1;
        } else if c == 2 {
            doubletons += 1;
        }
    }

    let mut order: Vec<u32> = (0..u32::try_from(dict_len).vortex_expect("fits in u32")).collect();
    order.sort_unstable_by(|&lhs, &rhs| {
        let (lhs_val, lhs_cnt) = entries[lhs as usize];
        let (rhs_val, rhs_cnt) = entries[rhs as usize];
        rhs_cnt.cmp(&lhs_cnt).then_with(|| cmp(lhs_val, rhs_val))
    });

    let values: Buffer<T> = order.iter().map(|&old| entries[old as usize].0).collect();

    let codes = if dict_len <= (u8::MAX as usize) + 1 {
        remap_codes::<u8>(&raw_codes, &order, codes_validity)
    } else if dict_len <= (u16::MAX as usize) + 1 {
        remap_codes::<u16>(&raw_codes, &order, codes_validity)
    } else {
        remap_codes::<u32>(&raw_codes, &order, codes_validity)
    };

    Some(EncodedDictSlice {
        values,
        codes,
        valid_rows,
        singletons,
        doubletons,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VTable;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::arrays::runend::compress::runend_encode;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::AdmissionContext;
    use super::HEAD_PROBE_RANGE_SIZE;
    use super::clears_margin;
    use super::encode_numeric_dict_unconstrained;
    use super::override_threshold_bytes;
    use super::probe_typed_slice;
    use crate::CascadingCompressor;
    use crate::builtins::DecimalDictScheme;
    use crate::builtins::FloatDictScheme;
    use crate::builtins::IntDictScheme;
    use crate::scheme::Child;
    use crate::scheme::CompressionEstimate;
    use crate::scheme::CompressorContext;
    use crate::scheme::DeferredEstimate;
    use crate::scheme::Encoded;
    use crate::scheme::EstimateVerdict;
    use crate::scheme::Scheme;
    use crate::stats::ArrayAndStats;
    use crate::stats::FloatStats;
    use crate::stats::GenerateStatsOptions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Parameterized mock rival covering flat, dict-bearing, and runner-up-excluded test schemes
    /// without repeating `Scheme` boilerplate.
    #[derive(Debug)]
    struct MockRival {
        name: &'static str,
        ptype: PType,
        expected_len: usize,
        reported_ratio: f64,
        emitted_bytes: usize,
        as_dict: bool,
        verify_as_runner_up: bool,
        is_int_entropy_coder: bool,
        encode_calls: Option<&'static AtomicUsize>,
    }

    impl MockRival {
        const fn flat_i32(expected_len: usize, reported_ratio: f64, emitted_bytes: usize) -> Self {
            Self {
                name: "test.mock_rival",
                ptype: PType::I32,
                expected_len,
                reported_ratio,
                emitted_bytes,
                as_dict: false,
                verify_as_runner_up: true,
                is_int_entropy_coder: false,
                encode_calls: None,
            }
        }
    }

    impl Scheme for MockRival {
        fn scheme_name(&self) -> &'static str {
            self.name
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            matches!(canonical, Canonical::Primitive(p) if p.ptype() == self.ptype)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            vec![Primitive.id()]
        }

        fn num_children(&self) -> usize {
            if self.as_dict { 2 } else { 0 }
        }

        fn is_int_entropy_coder(&self) -> bool {
            self.is_int_entropy_coder
        }

        fn verify_as_runner_up(&self) -> bool {
            self.verify_as_runner_up
        }

        fn expected_compression_ratio(
            &self,
            data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            if data.array().len() != self.expected_len {
                return CompressionEstimate::Verdict(EstimateVerdict::Skip);
            }
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(self.reported_ratio))
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            _compress_ctx: &CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            if let Some(counter) = self.encode_calls {
                counter.fetch_add(1, Ordering::SeqCst);
            }
            let emitted_bytes = self.emitted_bytes;
            if self.as_dict {
                let values = PrimitiveArray::from_iter([0u8]).into_array();
                let codes = PrimitiveArray::from_iter(vec![0u8; emitted_bytes - 1]).into_array();
                Ok(Encoded::new(
                    Vec::new(),
                    vec![Child::new(self, 0, codes), Child::new(self, 1, values)],
                    move |children, _| {
                        let [codes, values] = children.kept()?;
                        let array = DictArray::try_new(codes, values)?.into_array();
                        assert_eq!(array.nbytes(), emitted_bytes as u64);
                        Ok(array)
                    },
                ))
            } else if emitted_bytes == data.array().len() * self.ptype.byte_width() {
                Ok(Encoded::leaf(data.array().clone()))
            } else {
                let array = PrimitiveArray::from_iter(vec![0u8; emitted_bytes]).into_array();
                assert_eq!(array.nbytes(), emitted_bytes as u64);
                Ok(Encoded::leaf(array))
            }
        }
    }

    static MARGINAL_RIVAL: MockRival = MockRival::flat_i32(2_100, 1.045, 8_400);
    static OVEROPTIMISTIC_RIVAL: MockRival = MockRival::flat_i32(4_000, 6.0, 16_000);
    static BOUNDARY_KEEP_RIVAL: MockRival = MockRival::flat_i32(4_000, 6.0, 4_369);
    static BOUNDARY_OVERRIDE_RIVAL: MockRival = MockRival::flat_i32(4_000, 6.0, 4_370);
    static SMALL_SAVINGS_NON_TINY_RIVAL: MockRival = MockRival::flat_i32(160, 640.0 / 220.0, 220);
    static AMPLE_SAVINGS_NON_TINY_RIVAL: MockRival = MockRival::flat_i32(160, 640.0 / 250.0, 250);
    static SMALL_SAVINGS_TINY_RIVAL: MockRival = MockRival::flat_i32(100, 400.0 / 140.0, 140);

    #[derive(Debug)]
    struct CountingDictWrapper;

    static ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);

    impl Scheme for CountingDictWrapper {
        fn scheme_name(&self) -> &'static str {
            "test.counting_int_dict"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            IntDictScheme.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            IntDictScheme.produced_encodings()
        }

        fn num_children(&self) -> usize {
            IntDictScheme.num_children()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            super::numeric_dictionary_estimate(&CountingDictWrapper)
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            compress_ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            ENCODE_CALLS.fetch_add(1, Ordering::SeqCst);
            IntDictScheme.encode(data, compress_ctx, exec_ctx)
        }
    }

    #[test]
    fn head_probe_rejects_unique_column_without_distinct_stats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        assert!(!FloatDictScheme.stats_options().count_distinct_values);
        assert!(!IntDictScheme.stats_options().count_distinct_values);
        assert!(!DecimalDictScheme.stats_options().count_distinct_values);

        let array: ArrayRef =
            PrimitiveArray::from_iter((0..16_384).map(|i| f64::from(i) * 1.125)).into_array();
        let compressed =
            CascadingCompressor::new(vec![&FloatDictScheme]).compress(&array, &mut ctx)?;
        assert!(!compressed.is::<Dict>());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn trial_output_reused_on_win_and_respects_override_threshold() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        ENCODE_CALLS.store(0, Ordering::SeqCst);

        let array: ArrayRef =
            PrimitiveArray::from_iter((0..8_192i32).map(|i| (i % 4) * 100)).into_array();
        let compressed =
            CascadingCompressor::new(vec![&CountingDictWrapper]).compress(&array, &mut ctx)?;
        assert!(compressed.is::<Dict>());
        assert_eq!(ENCODE_CALLS.load(Ordering::SeqCst), 0);
        assert_arrays_eq!(compressed, array, &mut ctx);

        // `2,100` `i32`s (`8,400` B) with `955` distinct values -> `Dict` is `2,100 * 2 + 955 * 4 =
        // 8,020` B (`4.5% < 7%` savings over `8,400` B): `Dict` declines and `TrialOutput` does not
        // override `MARGINAL_RIVAL`.
        let marginal_input: ArrayRef =
            PrimitiveArray::from_iter((0..2_100i32).map(|i| (i % 955) * 17)).into_array();
        let marginal_out = CascadingCompressor::new(vec![&IntDictScheme, &MARGINAL_RIVAL])
            .compress(&marginal_input, &mut ctx)?;
        assert!(!marginal_out.is::<Dict>());

        // `OVEROPTIMISTIC_RIVAL` claims `6.0x` on `4,000` `i32`s (`16,000` B) but emits `16,000` B;
        // `TrialOutput` (`4,064` B, `override_above = 4,369` B) rescues the column.
        let rescue_input: ArrayRef =
            PrimitiveArray::from_iter((0..4_000i32).map(|i| (i % 16) * 1_000)).into_array();
        let rescued = CascadingCompressor::new(vec![&IntDictScheme, &OVEROPTIMISTIC_RIVAL])
            .compress(&rescue_input, &mut ctx)?;
        assert!(rescued.is::<Dict>());
        assert_arrays_eq!(rescued, rescue_input, &mut ctx);

        // Exact `override_above` boundary on the same `4,064` B trial (`override_above = 4,369` B):
        // emitting `4,369` B keeps the rival (`<= override_above`), while `4,370` B triggers the
        // `TrialOutput` override.
        assert_eq!(override_threshold_bytes(4_064, 16_000), 4_369);
        let at_boundary = CascadingCompressor::new(vec![&IntDictScheme, &BOUNDARY_KEEP_RIVAL])
            .compress(&rescue_input, &mut ctx)?;
        assert!(!at_boundary.is::<Dict>());

        let above_boundary =
            CascadingCompressor::new(vec![&IntDictScheme, &BOUNDARY_OVERRIDE_RIVAL])
                .compress(&rescue_input, &mut ctx)?;
        assert!(above_boundary.is::<Dict>());
        assert_arrays_eq!(above_boundary, rescue_input, &mut ctx);

        // `override_threshold_bytes` and `clears_margin` agree at exact relative (`930` vs `1,000`)
        // and net (`500` vs `564`) boundaries.
        for (penalized, uncompressed, expected_threshold) in
            [(930u64, 10_000u64, 999u64), (500, 10_000, 563)]
        {
            assert_eq!(
                override_threshold_bytes(penalized, uncompressed),
                expected_threshold
            );
            let make_adm = |rival: u64| AdmissionContext {
                total_rows: 1_000,
                valid_rows: 1_000,
                max_entries: 500,
                uncompressed_nbytes: uncompressed,
                has_int_entropy_scheme: false,
                rival_nbytes: rival as f64,
                has_compressed_rival: true,
            };
            assert!(!clears_margin(
                penalized as f64,
                make_adm(expected_threshold)
            ));
            assert!(clears_margin(
                penalized as f64,
                make_adm(expected_threshold + 1)
            ));
        }
        Ok(())
    }

    #[test]
    fn bounded_encoder_matches_stats_encoder_on_nulls_and_special_floats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0xfff8_0000_0000_0002);
        let raw = Buffer::from(vec![
            -0.0, 0.0, nan_a, 999.0, -0.0, nan_b, 0.0, 0.0, -0.0, nan_a,
        ]);
        let validity = Validity::Array(
            BoolArray::from_iter([true, true, true, false, true, true, true, true, false, true])
                .into_array(),
        );
        let prim = PrimitiveArray::new(raw, validity);
        let stats = FloatStats::generate_opts(
            &prim,
            GenerateStatsOptions {
                count_distinct_values: true,
            },
            &mut ctx,
        );
        let expected_dict = super::super::float::dictionary_encode(prim.as_view(), &stats)?;
        let bounded_dict = encode_numeric_dict_unconstrained(&prim.clone().into_array(), &mut ctx)?;

        let expected_bits: Vec<u64> = expected_dict
            .values()
            .as_::<Primitive>()
            .as_slice::<f64>()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let bounded_bits: Vec<u64> = bounded_dict
            .values()
            .as_::<Primitive>()
            .as_slice::<f64>()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bounded_bits, expected_bits);
        assert_arrays_eq!(bounded_dict, prim, &mut ctx);
        Ok(())
    }

    #[test]
    fn net_bytes_floor_gates_non_tiny_rivals_only() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // `160` `i32`s (`640` B >= `512` B) with `4` distinct values -> `Dict` is `160 + 16 = 176` B.
        // Against a `220` B rival estimate (`44` B < `64` B net savings despite `20% > 7%` relative),
        // `IntDictScheme` declines; against a `250` B rival (`74` B >= `64` B), it wins.
        let non_tiny: ArrayRef =
            PrimitiveArray::from_iter((0..160i32).map(|i| (i % 4) * 100)).into_array();
        let rejected =
            CascadingCompressor::new(vec![&IntDictScheme, &SMALL_SAVINGS_NON_TINY_RIVAL])
                .compress(&non_tiny, &mut ctx)?;
        assert!(!rejected.is::<Dict>());

        let accepted =
            CascadingCompressor::new(vec![&IntDictScheme, &AMPLE_SAVINGS_NON_TINY_RIVAL])
                .compress(&non_tiny, &mut ctx)?;
        assert!(accepted.is::<Dict>());
        assert_arrays_eq!(accepted, non_tiny, &mut ctx);

        // `100` `i32`s (`400` B < `512` B) with `4` distinct values -> `Dict` is `100 + 16 = 116` B.
        // Below `512` B uncompressed, `24` B (`17.1% >= 7%`) over a `140` B rival still wins.
        let tiny: ArrayRef =
            PrimitiveArray::from_iter((0..100i32).map(|i| (i % 4) * 100)).into_array();
        let tiny_out = CascadingCompressor::new(vec![&IntDictScheme, &SMALL_SAVINGS_TINY_RIVAL])
            .compress(&tiny, &mut ctx)?;
        assert!(tiny_out.is::<Dict>());
        assert_arrays_eq!(tiny_out, tiny, &mut ctx);
        Ok(())
    }

    #[test]
    fn probe_preserves_range_size_and_null_run_continuity() {
        let values = vec![5i32; 128];
        let mask = Mask::from_iter((0..128).map(|i| i % 2 == 0));
        let probe = probe_typed_slice(&values, &mask, HEAD_PROBE_RANGE_SIZE, true, |v| v)
            .expect("probe must succeed");
        assert_eq!(probe.range_size, HEAD_PROBE_RANGE_SIZE);
        assert_eq!(probe.rows, 64);
        assert_eq!(probe.adjacent_pairs, 63);
        assert_eq!(probe.adjacent_changes, 0);
    }

    #[test]
    fn pretrial_rejects_ternary_i8_before_full_chunk_trial() -> VortexResult<()> {
        /// Mock flat 2-bit packer matching `i8` (root input) and `u8` (`Dict` codes), counting
        /// full-chunk `u8` code encodes to detect whether a doomed full-chunk `Dict` trial ran.
        #[derive(Debug)]
        struct TwoBitPackRival;

        static FULL_CHUNK_CODE_ENCODES: AtomicUsize = AtomicUsize::new(0);
        const LEN: usize = 131_072;

        impl Scheme for TwoBitPackRival {
            fn scheme_name(&self) -> &'static str {
                "test.two_bit_pack_rival"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(
                    canonical,
                    Canonical::Primitive(p)
                        if matches!(p.ptype(), PType::I8 | PType::U8)
                )
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() >= 1024 {
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(4.0))
                } else {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip)
                }
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let len = data.array().len();
                if data.array().dtype().as_ptype() == PType::U8 && len == LEN {
                    FULL_CHUNK_CODE_ENCODES.fetch_add(1, Ordering::SeqCst);
                }
                Ok(Encoded::leaf(
                    PrimitiveArray::from_iter(vec![0u8; len / 4]).into_array(),
                ))
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        FULL_CHUNK_CODE_ENCODES.store(0, Ordering::SeqCst);
        ENCODE_CALLS.store(0, Ordering::SeqCst);

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let ternary: ArrayRef = PrimitiveArray::from_iter((0..LEN).map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 32) % 3) as i8
        }))
        .into_array();

        let compressed = CascadingCompressor::new(vec![&TwoBitPackRival, &CountingDictWrapper])
            .compress(&ternary, &mut ctx)?;
        assert!(!compressed.is::<Dict>());
        assert_eq!(
            FULL_CHUNK_CODE_ENCODES.load(Ordering::SeqCst),
            0,
            "pre-trial must reject ternary i8 before building a full-chunk Dict"
        );
        assert_eq!(ENCODE_CALLS.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn pretrial_per_row_code_width_charge_rejects_growing_cardinality_dict() -> VortexResult<()> {
        /// Mock 13-bit packer for `u16` codes (modeling `BitPacking` on an `8,192`-row sample with
        /// ~7,200 distinct entries) that counts full-chunk `u16` code encodes.
        #[derive(Debug)]
        struct ThirteenBitCodePacker;

        static FULL_CODE_ENCODES: AtomicUsize = AtomicUsize::new(0);
        const LEN: usize = 131_072;

        impl Scheme for ThirteenBitCodePacker {
            fn scheme_name(&self) -> &'static str {
                "test.thirteen_bit_code_packer"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::U16)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() >= 1024 {
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(16.0 / 13.0))
                } else {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip)
                }
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let len = data.array().len();
                if len == LEN {
                    FULL_CODE_ENCODES.fetch_add(1, Ordering::SeqCst);
                }
                Ok(Encoded::leaf(
                    PrimitiveArray::from_iter(vec![0u8; (len * 13) / 8]).into_array(),
                ))
            }
        }

        // Rival claiming `355,000 B` on `131,072` `i32`s (`524,288 B`): with `32,768` distinct
        // values scattered across `131,072` rows, the `8,192`-row pre-trial sees `~7,200` distinct
        // (`13` bits) while `est_entries` grows past `16,384` (`15` bits, `+2` bits/row =
        // `+32,768 B`), pushing `est_penalized` above `355,000 B` and skipping full-chunk encode.
        static GROWING_CARD_RIVAL: MockRival =
            MockRival::flat_i32(LEN, (LEN * 4) as f64 / 355_000.0, 355_000);

        let mut ctx = SESSION.create_execution_ctx();
        FULL_CODE_ENCODES.store(0, Ordering::SeqCst);
        ENCODE_CALLS.store(0, Ordering::SeqCst);

        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let input: ArrayRef = PrimitiveArray::from_iter((0..LEN).map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 32) as i32).rem_euclid(32_768) * 97
        }))
        .into_array();

        let compressed = CascadingCompressor::new(vec![
            &GROWING_CARD_RIVAL,
            &ThirteenBitCodePacker,
            &CountingDictWrapper,
        ])
        .compress(&input, &mut ctx)?;
        assert!(!compressed.is::<Dict>());
        assert_eq!(
            FULL_CODE_ENCODES.load(Ordering::SeqCst),
            0,
            "per-row code-width growth charge must reject growing-cardinality Dict in pre-trial"
        );
        assert_eq!(ENCODE_CALLS.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn numeric_dict_reports_penalized_ratio_to_later_pass2_callbacks() -> VortexResult<()> {
        /// Pass-2 callback registered *after* `IntDictScheme` (with no Pass-1 rival) that emits
        /// `4,200` B on a `16,000` B input where `IntDict` produces `4,064` B (`override_above =
        /// 4,369` B). Its ratio `16,000 / 4,200 = 3.81x` beats `IntDict`'s penalized ratio
        /// `(16,000 / 4,064) * 0.93 = 3.66x` while losing to an unpenalized `3.94x`.
        #[derive(Debug)]
        struct LateCallbackRival;

        impl Scheme for LateCallbackRival {
            fn scheme_name(&self) -> &'static str {
                "test.late_callback_rival"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_int()
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() != 4_000 {
                    return CompressionEstimate::Verdict(EstimateVerdict::Skip);
                }
                CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
                    |_compressor, _data, best_so_far, _ctx, _exec_ctx| {
                        let ratio = 16_000.0 / 4_200.0;
                        let best = best_so_far.and_then(|s| s.finite_ratio()).unwrap_or(1.0);
                        assert!(
                            ratio > best,
                            "expected IntDict's penalized ratio ({best}) < late rival ({ratio})"
                        );
                        Ok(EstimateVerdict::Ratio(ratio))
                    },
                )))
            }

            fn encode(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                Ok(Encoded::leaf(
                    PrimitiveArray::from_iter(vec![0u8; 4_200]).into_array(),
                ))
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        let input: ArrayRef =
            PrimitiveArray::from_iter((0..4_000i32).map(|i| (i % 16) * 1_000)).into_array();
        let compressed = CascadingCompressor::new(vec![&IntDictScheme, &LateCallbackRival])
            .compress(&input, &mut ctx)?;
        assert!(!compressed.is::<Dict>());
        assert_eq!(compressed.nbytes(), 4_200);
        Ok(())
    }

    #[test]
    fn verify_runner_up_skips_entropy_and_always_use_defaults() -> VortexResult<()> {
        static ENTROPY_FULL_ENCODES: AtomicUsize = AtomicUsize::new(0);
        static ALP_FULL_ENCODES: AtomicUsize = AtomicUsize::new(0);
        static LANDSLIDE_ENCODES: AtomicUsize = AtomicUsize::new(0);
        static DEFAULT_FULL_ENCODES: AtomicUsize = AtomicUsize::new(0);

        static MOCK_ENTROPY: MockRival = MockRival {
            name: "test.mock_entropy",
            verify_as_runner_up: false,
            is_int_entropy_coder: true,
            encode_calls: Some(&ENTROPY_FULL_ENCODES),
            ..MockRival::flat_i32(4_000, 2.0, 64)
        };
        static MOCK_ALP: MockRival = MockRival {
            name: "test.mock_alp",
            ptype: PType::F64,
            verify_as_runner_up: false,
            encode_calls: Some(&ALP_FULL_ENCODES),
            ..MockRival::flat_i32(4_000, 5.0, 64)
        };
        static LANDSLIDE_LOSER: MockRival = MockRival {
            name: "test.landslide_loser_rival",
            ptype: PType::F64,
            encode_calls: Some(&LANDSLIDE_ENCODES),
            ..MockRival::flat_i32(4_000, 1.5, 64)
        };

        /// Mock `AlwaysUse` default scheme (like `DecimalScheme`) that loses to `IntDictScheme`
        /// on its sample and must NEVER be re-encoded on the full array by `verify_runner_up`.
        #[derive(Debug)]
        struct MockAlwaysUseDefault;

        impl Scheme for MockAlwaysUseDefault {
            fn scheme_name(&self) -> &'static str {
                "test.mock_always_use_default"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::I32)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() == 4_000 {
                    CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
                } else {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip)
                }
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                if !compress_ctx.is_sample() {
                    DEFAULT_FULL_ENCODES.fetch_add(1, Ordering::SeqCst);
                }
                let len = if compress_ctx.is_sample() {
                    usize::try_from(data.array().nbytes() / 2).unwrap_or(64)
                } else {
                    64
                };
                Ok(Encoded::leaf(
                    PrimitiveArray::from_iter(vec![0u8; len]).into_array(),
                ))
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        ENTROPY_FULL_ENCODES.store(0, Ordering::SeqCst);
        DEFAULT_FULL_ENCODES.store(0, Ordering::SeqCst);
        ALP_FULL_ENCODES.store(0, Ordering::SeqCst);
        LANDSLIDE_ENCODES.store(0, Ordering::SeqCst);

        let input: ArrayRef =
            PrimitiveArray::from_iter((0..4_000i32).map(|i| (i % 16) * 1_000)).into_array();

        let out_entropy = CascadingCompressor::new(vec![&MOCK_ENTROPY, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(out_entropy.is::<Dict>());
        assert_eq!(ENTROPY_FULL_ENCODES.load(Ordering::SeqCst), 0);
        assert_arrays_eq!(out_entropy, input, &mut ctx);

        let out_default = CascadingCompressor::new(vec![&MockAlwaysUseDefault, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(out_default.is::<Dict>());
        assert_eq!(DEFAULT_FULL_ENCODES.load(Ordering::SeqCst), 0);
        assert_arrays_eq!(out_default, input, &mut ctx);

        let floats: ArrayRef =
            PrimitiveArray::from_iter((0..4_000usize).map(|i| ((i % 16) as f64) * 1.25))
                .into_array();

        let out_alp = CascadingCompressor::new(vec![&MOCK_ALP, &FloatDictScheme])
            .compress(&floats, &mut ctx)?;
        assert!(out_alp.is::<Dict>());
        assert_eq!(ALP_FULL_ENCODES.load(Ordering::SeqCst), 0);
        assert_arrays_eq!(out_alp, floats, &mut ctx);

        let out_landslide = CascadingCompressor::new(vec![&LANDSLIDE_LOSER, &FloatDictScheme])
            .compress(&floats, &mut ctx)?;
        assert!(out_landslide.is::<Dict>());
        assert_eq!(LANDSLIDE_ENCODES.load(Ordering::SeqCst), 0);
        assert_arrays_eq!(out_landslide, floats, &mut ctx);
        Ok(())
    }

    #[test]
    fn verify_runner_up_enforces_dict_vs_flat_thresholds_and_no_nesting() -> VortexResult<()> {
        static DICT_RIVAL_4200: MockRival = MockRival {
            as_dict: true,
            ..MockRival::flat_i32(4_000, 2.0, 4_200)
        };
        static DICT_RIVAL_4064: MockRival = MockRival {
            as_dict: true,
            ..MockRival::flat_i32(4_000, 2.0, 4_064)
        };
        static DICT_RIVAL_4063: MockRival = MockRival {
            as_dict: true,
            ..MockRival::flat_i32(4_000, 2.0, 4_063)
        };
        static FLAT_RIVAL_4369: MockRival = MockRival::flat_i32(4_000, 2.0, 4_369);
        static FLAT_RIVAL_4370: MockRival = MockRival::flat_i32(4_000, 2.0, 4_370);

        let mut ctx = SESSION.create_execution_ctx();
        let input: ArrayRef =
            PrimitiveArray::from_iter((0..4_000i32).map(|i| (i % 16) * 1_000)).into_array();

        // Root `IntDict` produces `4,064 B` (`override_above = 4,369 B`).
        // A `Dict`-bearing rival receives no flat-encoding handicap: it loses at `4,200 B` and
        // `4,064 B` (must be strictly `< 4,064 B`) and wins at `4,063 B`.
        let dict_4200 = CascadingCompressor::new(vec![&DICT_RIVAL_4200, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(dict_4200.is::<Dict>() && dict_4200.nbytes() == 4_064);

        let dict_4064 = CascadingCompressor::new(vec![&DICT_RIVAL_4064, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(dict_4064.is::<Dict>() && dict_4064.nbytes() == 4_064);

        let dict_4063 = CascadingCompressor::new(vec![&DICT_RIVAL_4063, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert_eq!(dict_4063.nbytes(), 4_063);

        // A `Dict`-free rival receives the 7% flat-encoding handicap: it wins at `<= 4,369 B`
        // and loses at `4,370 B`.
        let flat_4369 = CascadingCompressor::new(vec![&FLAT_RIVAL_4369, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(!flat_4369.is::<Dict>() && flat_4369.nbytes() == 4_369);

        let flat_4370 = CascadingCompressor::new(vec![&FLAT_RIVAL_4370, &IntDictScheme])
            .compress(&input, &mut ctx)?;
        assert!(flat_4370.is::<Dict>() && flat_4370.nbytes() == 4_064);

        // Competing runner-ups: when a first rival edges out a second rival in estimated ratio
        // (`2.6x` vs `2.5x`) and loses on full encode (`5,000 B`), the secondary runner-up is
        // still verified and wins (`3,500 B < 4,064 B`).
        static FIRST_RUNNER_UP_LOSER: MockRival = MockRival {
            name: "test.first_runner_up_loser",
            ..MockRival::flat_i32(4_000, 2.6, 5_000)
        };
        static SECOND_RUNNER_UP_WINNER: MockRival = MockRival {
            name: "test.second_runner_up_winner",
            ..MockRival::flat_i32(4_000, 2.5, 3_500)
        };
        let dual_run = CascadingCompressor::new(vec![
            &FIRST_RUNNER_UP_LOSER,
            &SECOND_RUNNER_UP_WINNER,
            &IntDictScheme,
        ])
        .compress(&input, &mut ctx)?;
        assert_eq!(dual_run.nbytes(), 3_500);

        // Nested runner-up suppression: when `FloatDictScheme` wins on `4,000` `f64`s and
        // `verify_runner_up` encodes `CascadingFloatRival`, its `i32` child picks `IntDictScheme`
        // over `NESTED_I32_RUNNER_UP`, and `in_runner_up_check` must prevent `NESTED_I32_RUNNER_UP`
        // from being encoded on the full child.
        #[derive(Debug)]
        struct CascadingFloatRival;

        static FLOAT_RIVAL_ENCODES: AtomicUsize = AtomicUsize::new(0);
        static NESTED_I32_RIVAL_ENCODES: AtomicUsize = AtomicUsize::new(0);
        static NESTED_I32_RUNNER_UP: MockRival = MockRival {
            name: "test.nested_i32_runner_up",
            encode_calls: Some(&NESTED_I32_RIVAL_ENCODES),
            ..MockRival::flat_i32(4_000, 2.0, 64)
        };

        impl Scheme for CascadingFloatRival {
            fn scheme_name(&self) -> &'static str {
                "test.cascading_float_rival"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::F64)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn num_children(&self) -> usize {
                1
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() == 4_000 {
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(2.0))
                } else {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip)
                }
            }

            fn encode(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                FLOAT_RIVAL_ENCODES.fetch_add(1, Ordering::SeqCst);
                let child =
                    PrimitiveArray::from_iter((0..4_000i32).map(|i| (i % 16) * 1_000)).into_array();
                Ok(Encoded::new(
                    vec![Child::new(self, 0, child)],
                    Vec::new(),
                    |children, _| {
                        let [compressed_child] = children.compressed()?;
                        assert!(compressed_child.is::<Dict>());
                        Ok(PrimitiveArray::from_iter(vec![0u8; 10_000]).into_array())
                    },
                ))
            }
        }

        FLOAT_RIVAL_ENCODES.store(0, Ordering::SeqCst);
        NESTED_I32_RIVAL_ENCODES.store(0, Ordering::SeqCst);

        let floats: ArrayRef =
            PrimitiveArray::from_iter((0..4_000usize).map(|i| ((i % 16) as f64) * 1.25))
                .into_array();
        let out_nested = CascadingCompressor::new(vec![
            &FloatDictScheme,
            &CascadingFloatRival,
            &IntDictScheme,
            &NESTED_I32_RUNNER_UP,
        ])
        .compress(&floats, &mut ctx)?;
        assert!(out_nested.is::<Dict>());
        assert_eq!(FLOAT_RIVAL_ENCODES.load(Ordering::SeqCst), 1);
        assert_eq!(
            NESTED_I32_RIVAL_ENCODES.load(Ordering::SeqCst),
            0,
            "nested verify_runner_up must be suppressed under in_runner_up_check"
        );
        assert_arrays_eq!(out_nested, floats, &mut ctx);
        Ok(())
    }

    #[test]
    fn run_encoding_deferral_requires_matching_produced_encoding() -> VortexResult<()> {
        /// Run-encoding scheme on `u8` codes that produces `vortex.runend`.
        #[derive(Debug)]
        struct MockCodesRunEnd;

        impl Scheme for MockCodesRunEnd {
            fn scheme_name(&self) -> &'static str {
                "test.mock_codes_runend"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::U8)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![RunEnd.id()]
            }

            fn is_run_encoding(&self) -> bool {
                true
            }

            fn num_children(&self) -> usize {
                2
            }

            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let (ends, values) = runend_encode(data.array_as_primitive(), exec_ctx);
                Ok(Encoded::new(
                    Vec::new(),
                    vec![
                        Child::new(self, 0, ends.into_array()),
                        Child::new(self, 1, values.into_array()),
                    ],
                    |children, exec_ctx| {
                        let [ends, values] = children.kept()?;
                        Ok(RunEnd::try_new(ends, values, exec_ctx)?.into_array())
                    },
                ))
            }
        }

        /// Peer run-encoding scheme on `f64` declaring a different `ArrayId` (`Primitive !=
        /// vortex.runend`). `FloatDict(codes: RunEnd)` must NOT defer to it.
        #[derive(Debug)]
        struct MismatchedRunPeer;

        static MISMATCHED_RUN_ENCODES: AtomicUsize = AtomicUsize::new(0);

        impl Scheme for MismatchedRunPeer {
            fn scheme_name(&self) -> &'static str {
                "test.mismatched_run_peer"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::F64)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![Primitive.id()]
            }

            fn is_run_encoding(&self) -> bool {
                true
            }

            fn verify_as_runner_up(&self) -> bool {
                false
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if data.array().len() == 4_000 {
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(2.0))
                } else {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip)
                }
            }

            fn encode(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                MISMATCHED_RUN_ENCODES.fetch_add(1, Ordering::SeqCst);
                Ok(Encoded::leaf(
                    PrimitiveArray::from_iter(vec![0u8; 256]).into_array(),
                ))
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        MISMATCHED_RUN_ENCODES.store(0, Ordering::SeqCst);
        let floats: ArrayRef =
            PrimitiveArray::from_iter((0..4_000usize).map(|i| ((i / 250) as f64) * 1.25))
                .into_array();
        let compressed =
            CascadingCompressor::new(vec![&FloatDictScheme, &MockCodesRunEnd, &MismatchedRunPeer])
                .compress(&floats, &mut ctx)?;
        assert!(compressed.is::<Dict>());
        assert!(compressed.as_::<Dict>().codes().is::<RunEnd>());
        assert_eq!(
            MISMATCHED_RUN_ENCODES.load(Ordering::SeqCst),
            0,
            "FloatDict(RunEnd) must not defer to a run peer with a mismatched produced_encodings ID"
        );
        assert_arrays_eq!(compressed, floats, &mut ctx);
        Ok(())
    }
}
