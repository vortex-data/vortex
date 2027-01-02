// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cheap dictionary-layout eligibility probe.
//!
//! Decides whether a column's leading sample should use a shared dictionary layout without running
//! full cascading compression. High-cardinality columns are rejected in a 256-row stratified head
//! check; surviving columns run a single bounded frequency-counting dictionary pass whose values
//! (and codes when the sample is the whole first chunk) are reused directly by [`super::writer`].

use std::hash::Hash;

use rustc_hash::FxBuildHasher;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::decimal::DecimalArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::builders::dict::DictConstraints;
use vortex_array::builders::dict::codes_ptype_for_max_len;
use vortex_array::builders::dict::dict_encode_by_frequency_with_constraints;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_decimal_value_type;
use vortex_array::match_each_float_ptype;
use vortex_array::match_each_integer_ptype;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_utils::aliases::hash_set::HashSet;

/// Number of stratified slices inspected by the head check.
const HEAD_SLICES: usize = 32;

/// Number of adjacent rows inspected in each head slice.
const HEAD_SLICE_LEN: usize = 8;

/// Total rows inspected by the head check.
const HEAD_ROWS: usize = HEAD_SLICES * HEAD_SLICE_LEN;

/// Minimum valid rows needed in the head check before zero duplicates triggers fast rejection.
const HEAD_REJECT_MIN_VALID: usize = 200;

/// Maximum byte payload hashed by the variable-width head check before falling through.
const HEAD_MAX_BYTES: usize = 1 << 20;

/// FastLanes bit-packs integers in blocks of 1024 values.
const FASTLANES_BLOCK_LEN: u64 = 1024;

/// Estimated bytes per value for offsets in a non-dictionary string or binary encoding.
const BYTES_OFFSET_OVERHEAD: u64 = 2;

/// Outcome of probing a column's leading sample for dictionary layout eligibility.
pub(super) struct DictProbe {
    /// Uncompressed bytes of the sample.
    pub(super) uncompressed_bytes: u64,
    /// Estimated compressed bytes of the sample for early backpressure accounting.
    pub(super) estimated_bytes: u64,
    /// Present when the column should use a dictionary layout.
    pub(super) accepted: Option<AcceptedDictProbe>,
}

/// Frequency-ordered dictionary and codes estimate produced by an accepted probe.
pub(super) struct AcceptedDictProbe {
    /// Frequency-ordered dictionary built from the sample.
    pub(super) dict: DictArray,
    /// Estimated compressed bytes of the sample's codes.
    pub(super) codes_estimated_bytes: u64,
}

impl DictProbe {
    fn reject(uncompressed_bytes: u64, estimated_bytes: u64) -> Self {
        Self {
            uncompressed_bytes,
            estimated_bytes: estimated_bytes.min(uncompressed_bytes),
            accepted: None,
        }
    }
}

/// Probes `sample` to cheaply decide whether the column should use a dictionary layout.
pub(super) fn probe_dictionary(
    sample: &ArrayRef,
    constraints: &DictConstraints,
    ctx: &mut ExecutionCtx,
) -> VortexResult<DictProbe> {
    if sample.is_empty() {
        return Ok(DictProbe::reject(0, 0));
    }

    let canonical = sample.clone().execute::<Canonical>(ctx)?;
    let canonical_array = canonical.clone().into_array();
    let uncompressed_bytes = u64::try_from(uncompressed_size_in_bytes(&canonical_array, ctx)?)
        .map_err(|e| vortex_err!("probe size does not fit in u64: {e}"))?;

    if canonical_array.len() < 2 || constraints.max_len == 0 || constraints.max_bytes == 0 {
        return Ok(DictProbe::reject(uncompressed_bytes, uncompressed_bytes));
    }

    let validity = canonical_array.validity()?;
    let mask = validity.execute_mask(canonical_array.len(), ctx)?;
    let valid_count = mask.true_count();
    if valid_count == 0 {
        return Ok(DictProbe::reject(uncompressed_bytes, 0));
    }

    let has_nulls = valid_count < canonical_array.len();
    // Plain values need a validity bitmap. Dictionary codes already represent nulls.
    let validity_bytes = if has_nulls {
        (canonical_array.len() as u64).div_ceil(8)
    } else {
        0
    };

    // Stage 1: fast-reject high-cardinality columns using 256 stratified rows.
    if canonical_array.len() > HEAD_ROWS
        && let Some(estimated_bytes) = head_reject_estimate(&canonical, uncompressed_bytes, &mask)
    {
        return Ok(DictProbe::reject(
            uncompressed_bytes,
            estimated_bytes.saturating_add(validity_bytes),
        ));
    }

    // Stage 2: bounded frequency-counting pass, aborted as soon as distinct values exceed half
    // the valid rows or the configured dictionary constraints.
    let max_non_null_distinct = valid_count / 2;
    if max_non_null_distinct < 2 {
        // Too few rows to justify a dictionary. They may all be distinct, so
        // keep the full payload charged until we know constancy.
        return Ok(DictProbe::reject(uncompressed_bytes, uncompressed_bytes));
    }

    let probe_constraints = DictConstraints {
        max_bytes: constraints.max_bytes,
        max_len: constraints
            .max_len
            .min(max_non_null_distinct.saturating_add(usize::from(has_nulls))),
    };

    let Some(dict) =
        dict_encode_by_frequency_with_constraints(&canonical_array, &probe_constraints, ctx)?
    else {
        let fallback_est = estimate_overflow_plain(&canonical, &mask, uncompressed_bytes);
        return Ok(DictProbe::reject(
            uncompressed_bytes,
            fallback_est.saturating_add(validity_bytes),
        ));
    };

    let entries = dict.values().len();
    let non_null_distinct = entries.saturating_sub(usize::from(has_nulls));
    if non_null_distinct <= 1 {
        // Retain one valid value plus the validity bitmap for sparse samples.
        let payload = match &canonical {
            Canonical::Primitive(array) => array.ptype().byte_width() as u64,
            Canonical::Decimal(array) => array.values_type().byte_width() as u64,
            Canonical::VarBinView(array) => {
                let first = mask
                    .first()
                    .vortex_expect("the sample contains a valid row");
                u64::from(array.views()[first].len())
            }
            _ => uncompressed_bytes,
        };
        let est = payload.saturating_add(validity_bytes);
        return Ok(DictProbe::reject(uncompressed_bytes, est));
    }

    let rows = canonical_array.len() as u64;
    let valid = valid_count as u64;
    let entries_u64 = entries as u64;
    let code_bits = bit_width_u64(entries_u64.saturating_sub(1)).max(1);
    let code_byte_width = codes_ptype_for_max_len(entries_u64).byte_width() as u64;
    let codes_estimated_bytes = packed_bytes(rows, code_bits, code_byte_width);

    let (dict_estimated, plain_estimated) = estimate_dict_vs_plain(
        &canonical,
        &mask,
        &dict,
        valid,
        entries_u64,
        codes_estimated_bytes,
        ctx,
    )?;

    let plain_estimated = plain_estimated.saturating_add(validity_bytes);
    if dict_estimated < plain_estimated {
        Ok(DictProbe {
            uncompressed_bytes,
            estimated_bytes: dict_estimated.min(uncompressed_bytes),
            accepted: Some(AcceptedDictProbe {
                dict,
                codes_estimated_bytes,
            }),
        })
    } else {
        Ok(DictProbe::reject(uncompressed_bytes, plain_estimated))
    }
}

/// Take one non-overlapping slice per stratum. Vary its position deterministically
/// to avoid a constant stride that aliases periodic data.
fn head_slice_starts(len: usize) -> impl Iterator<Item = usize> {
    let stride = len / HEAD_SLICES;
    let remainder = len % HEAD_SLICES;
    // Fixed-seed xorshift64 keeps sampling reproducible without locking
    // alternate strata to distinct phases of a periodic column.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..HEAD_SLICES).map(move |slice| {
        let start = slice * stride + slice.min(remainder);
        let slack = stride + usize::from(slice < remainder) - HEAD_SLICE_LEN;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let offset = usize::try_from(state % (slack as u64 + 1))
            .vortex_expect("the offset is bounded by the stratum length");
        start + offset
    })
}

/// Inspects `HEAD_ROWS` stratified rows and returns `Some(estimated_bytes)` when every sampled
/// valid value is distinct (so the column is high-cardinality and can skip dictionary building).
fn head_reject_estimate(
    canonical: &Canonical,
    uncompressed_bytes: u64,
    mask: &Mask,
) -> Option<u64> {
    match canonical {
        Canonical::Primitive(prim) if prim.ptype().is_int() => {
            match_each_integer_ptype!(prim.ptype(), |T| {
                head_reject_int(prim.as_slice::<T>(), mask)
            })
        }
        Canonical::Primitive(prim) if prim.ptype().is_float() => {
            match_each_float_ptype!(prim.ptype(), |T| {
                head_reject_distinct(prim.as_slice::<T>(), mask).then_some(uncompressed_bytes)
            })
        }
        Canonical::Decimal(dec) => {
            match_each_decimal_value_type!(dec.values_type(), |T| {
                head_reject_decimal(dec.buffer::<T>().as_slice(), mask, uncompressed_bytes)
            })
        }
        Canonical::VarBinView(vbv) => head_reject_bytes(vbv, mask, uncompressed_bytes),
        _ => None,
    }
}

/// Fast-rejects unique integer arrays while checking whether the sampled slices form an
/// arithmetic sequence or narrow value range for backpressure estimation.
fn head_reject_int<T: IntegerPType + vortex_array::dtype::BigCast>(
    values: &[T],
    mask: &Mask,
) -> Option<u64>
where
    NativeValue<T>: Eq + Hash,
{
    let mut seen = HashSet::<NativeValue<T>, FxBuildHasher>::with_capacity_and_hasher(
        HEAD_ROWS,
        FxBuildHasher,
    );
    let mut valid_seen = 0usize;
    let mut min_val: Option<i128> = None;
    let mut max_val: Option<i128> = None;

    for start in head_slice_starts(values.len()) {
        for (offset, &val) in values[start..start + HEAD_SLICE_LEN].iter().enumerate() {
            let idx = start + offset;
            if !mask.value(idx) {
                continue;
            }
            valid_seen += 1;
            if !seen.insert(NativeValue(val)) {
                return None;
            }

            let wide = to_i128(val).vortex_expect("integer fits in i128");
            min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
            max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
        }
    }

    if valid_seen < HEAD_REJECT_MIN_VALID {
        return None;
    }

    // Sampled slices establish distinctness only within the sample. Confirm
    // every gap before assigning the zero-payload sequence estimate.
    if mask.all_true() {
        let wide = |value| to_i128(value).vortex_expect("integer fits in i128");
        let step = wide(values[1]) - wide(values[0]);
        if values
            .windows(2)
            .all(|pair| wide(pair[1]) - wide(pair[0]) == step)
        {
            return Some(0);
        }
    }

    let (Some(min_v), Some(max_v)) = (min_val, max_val) else {
        return Some(0);
    };
    let range_bits = bit_width_u128(max_v.abs_diff(min_v)).max(1);
    Some(packed_bytes(
        mask.true_count() as u64,
        range_bits,
        size_of::<T>() as u64,
    ))
}

/// Returns `true` when every valid sampled element is distinct (and at least
/// `HEAD_REJECT_MIN_VALID` valid rows were sampled).
fn head_reject_distinct<T: NativePType>(values: &[T], mask: &Mask) -> bool
where
    NativeValue<T>: Eq + Hash,
{
    let mut seen = HashSet::<NativeValue<T>, FxBuildHasher>::with_capacity_and_hasher(
        HEAD_ROWS,
        FxBuildHasher,
    );
    let mut valid_seen = 0usize;

    for start in head_slice_starts(values.len()) {
        for (offset, &val) in values[start..start + HEAD_SLICE_LEN].iter().enumerate() {
            if !mask.value(start + offset) {
                continue;
            }
            valid_seen += 1;
            if !seen.insert(NativeValue(val)) {
                return false;
            }
        }
    }

    valid_seen >= HEAD_REJECT_MIN_VALID
}

/// Fast-rejects unique decimal arrays in `HEAD_ROWS` stratified rows.
fn head_reject_decimal<T: NativeDecimalType + Hash>(
    values: &[T],
    mask: &Mask,
    uncompressed_bytes: u64,
) -> Option<u64> {
    let mut seen = HashSet::<T, FxBuildHasher>::with_capacity_and_hasher(HEAD_ROWS, FxBuildHasher);
    let mut valid_seen = 0usize;
    let mut min_val: Option<i128> = None;
    let mut max_val: Option<i128> = None;
    let mut fits_i128 = true;

    for start in head_slice_starts(values.len()) {
        for (offset, &val) in values[start..start + HEAD_SLICE_LEN].iter().enumerate() {
            if !mask.value(start + offset) {
                continue;
            }
            valid_seen += 1;
            if !seen.insert(val) {
                return None;
            }
            if fits_i128 {
                if let Some(wide) = to_i128(val) {
                    min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
                    max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
                } else {
                    fits_i128 = false;
                }
            }
        }
    }

    if valid_seen < HEAD_REJECT_MIN_VALID {
        return None;
    }

    if fits_i128 && let (Some(min_v), Some(max_v)) = (min_val, max_val) {
        let range_bits = bit_width_u128(max_v.abs_diff(min_v)).max(1);
        return Some(packed_bytes(
            mask.true_count() as u64,
            range_bits,
            size_of::<T>() as u64,
        ));
    }

    Some(uncompressed_bytes)
}

/// Fast-rejects unique string or binary arrays in `HEAD_ROWS` stratified rows.
fn head_reject_bytes(array: &VarBinViewArray, mask: &Mask, uncompressed_bytes: u64) -> Option<u64> {
    let views = array.views();
    let mut seen =
        HashSet::<&[u8], FxBuildHasher>::with_capacity_and_hasher(HEAD_ROWS, FxBuildHasher);
    let mut valid_seen = 0usize;
    let mut hashed_bytes = 0usize;

    for start in head_slice_starts(array.len()) {
        for (offset, view) in views[start..start + HEAD_SLICE_LEN].iter().enumerate() {
            if !mask.value(start + offset) {
                continue;
            }
            hashed_bytes += view.len() as usize;
            if hashed_bytes > HEAD_MAX_BYTES {
                return None;
            }
            valid_seen += 1;
            if !seen.insert(view_bytes(array, view)) {
                return None;
            }
        }
    }

    if valid_seen < HEAD_REJECT_MIN_VALID {
        return None;
    }

    // Scale the sampled payload to estimate non-dictionary size for backpressure.
    let valid_total = mask.true_count() as u64;
    let est_payload = (hashed_bytes as u64)
        .saturating_mul(valid_total)
        .div_ceil(valid_seen as u64);
    Some(estimate_bytes_plain(array.dtype(), valid_total, est_payload).min(uncompressed_bytes))
}

/// Estimates `(dict_bytes, plain_bytes)` using the frequency-ordered dictionary already built
/// from `canonical`.
fn estimate_dict_vs_plain(
    canonical: &Canonical,
    mask: &Mask,
    dict: &DictArray,
    valid: u64,
    entries: u64,
    codes_bytes: u64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(u64, u64)> {
    match canonical {
        Canonical::Primitive(prim) if prim.ptype().is_int() => {
            let byte_width = prim.ptype().byte_width() as u64;
            let values = dict.values().as_::<Primitive>();
            let values_mask = values.validity()?.execute_mask(values.len(), ctx)?;
            let range_bits = match_each_integer_ptype!(prim.ptype(), |T| {
                int_range_bits(values.as_slice::<T>(), &values_mask)
            });
            let plain = packed_bytes(valid, range_bits, byte_width);
            let dict_est = entries
                .saturating_mul(byte_width)
                .saturating_add(codes_bytes);
            Ok((dict_est, plain))
        }
        Canonical::Primitive(prim) if prim.ptype().is_float() => {
            let byte_width = prim.ptype().byte_width() as u64;
            let raw = valid.saturating_mul(byte_width);
            // Assume ALP/ALPRD achieves roughly 2x compression on non-dict floats.
            let plain = raw / 2;
            let dict_est = entries
                .saturating_mul(byte_width)
                .saturating_add(codes_bytes);
            Ok((dict_est, plain))
        }
        Canonical::Decimal(dec) => {
            let byte_width = dec.values_type().byte_width() as u64;
            let values = dict.values().as_::<Decimal>();
            let values_mask = values.validity()?.execute_mask(values.len(), ctx)?;
            let range_bits = match_each_decimal_value_type!(dec.values_type(), |T| {
                decimal_range_bits(values.buffer::<T>().as_slice(), &values_mask)
            });
            let plain = packed_bytes(valid, range_bits, byte_width);
            let dict_est = entries
                .saturating_mul(byte_width)
                .saturating_add(codes_bytes);
            Ok((dict_est, plain))
        }
        Canonical::VarBinView(vbv) => {
            let values = dict.values().as_::<VarBinView>();
            let values_mask = values.validity()?.execute_mask(values.len(), ctx)?;
            let payload_bytes = valid_view_payload_bytes(&vbv.as_view(), mask);
            let values_payload_bytes = valid_view_payload_bytes(&values, &values_mask);
            let plain = estimate_bytes_plain(vbv.dtype(), valid, payload_bytes);
            let values_est = estimate_bytes_plain(vbv.dtype(), entries, values_payload_bytes);
            Ok((values_est.saturating_add(codes_bytes), plain))
        }
        _ => Ok((u64::MAX, 0)),
    }
}

/// Estimates the compressed size of a column whose dictionary probe overflowed `max_len` or
/// `max_bytes`, for early backpressure accounting.
fn estimate_overflow_plain(canonical: &Canonical, mask: &Mask, uncompressed_bytes: u64) -> u64 {
    match canonical {
        Canonical::Primitive(prim) if prim.ptype().is_int() => {
            let range_bits = match_each_integer_ptype!(prim.ptype(), |T| {
                int_range_bits(prim.as_slice::<T>(), mask)
            });
            packed_bytes(
                mask.true_count() as u64,
                range_bits,
                prim.ptype().byte_width() as u64,
            )
        }
        Canonical::Decimal(dec) => {
            let range_bits = match_each_decimal_value_type!(dec.values_type(), |T| {
                decimal_range_bits(dec.buffer::<T>().as_slice(), mask)
            });
            packed_bytes(
                mask.true_count() as u64,
                range_bits,
                dec.values_type().byte_width() as u64,
            )
        }
        Canonical::VarBinView(vbv) => {
            let payload = valid_view_payload_bytes(&vbv.as_view(), mask);
            estimate_bytes_plain(vbv.dtype(), mask.true_count() as u64, payload)
                .min(uncompressed_bytes)
        }
        _ => uncompressed_bytes,
    }
}

fn int_range_bits<T: IntegerPType + vortex_array::dtype::BigCast>(
    values: &[T],
    mask: &Mask,
) -> u64 {
    let mut min_val: Option<i128> = None;
    let mut max_val: Option<i128> = None;
    match mask {
        Mask::AllTrue(_) => {
            for &val in values {
                let wide = to_i128(val).vortex_expect("integer fits in i128");
                min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
                max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
            }
        }
        Mask::AllFalse(_) => return 1,
        Mask::Values(valid) => {
            for idx in valid.bit_buffer().set_indices() {
                let wide = to_i128(values[idx]).vortex_expect("integer fits in i128");
                min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
                max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
            }
        }
    }
    match (min_val, max_val) {
        (Some(min_v), Some(max_v)) => bit_width_u128(max_v.abs_diff(min_v)).max(1),
        _ => 1,
    }
}

fn decimal_range_bits<T: NativeDecimalType>(values: &[T], mask: &Mask) -> u64 {
    let mut min_val: Option<i128> = None;
    let mut max_val: Option<i128> = None;
    let full_bits = (size_of::<T>() * 8) as u64;
    match mask {
        Mask::AllTrue(_) => {
            for &val in values {
                let Some(wide) = to_i128(val) else {
                    return full_bits;
                };
                min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
                max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
            }
        }
        Mask::AllFalse(_) => return 1,
        Mask::Values(valid) => {
            for idx in valid.bit_buffer().set_indices() {
                let Some(wide) = to_i128(values[idx]) else {
                    return full_bits;
                };
                min_val = Some(min_val.map_or(wide, |m| m.min(wide)));
                max_val = Some(max_val.map_or(wide, |m| m.max(wide)));
            }
        }
    }
    match (min_val, max_val) {
        (Some(min_v), Some(max_v)) => bit_width_u128(max_v.abs_diff(min_v)).max(1),
        _ => 1,
    }
}

fn to_i128<T: vortex_array::dtype::BigCast>(val: T) -> Option<i128> {
    <i128 as vortex_array::dtype::BigCast>::from(val)
}

fn valid_view_payload_bytes(array: &ArrayView<'_, VarBinView>, mask: &Mask) -> u64 {
    let views = array.views();
    match mask {
        Mask::AllTrue(_) => views.iter().map(|view| u64::from(view.len())).sum(),
        Mask::AllFalse(_) => 0,
        Mask::Values(valid) => valid
            .bit_buffer()
            .set_indices()
            .map(|idx| u64::from(views[idx].len()))
            .sum(),
    }
}

fn view_bytes<'a>(array: &'a VarBinViewArray, view: &'a BinaryView) -> &'a [u8] {
    if view.is_inlined() {
        view.as_inlined().value()
    } else {
        let reference = view.as_view();
        &array.buffer(reference.buffer_index as usize)[reference.as_range()]
    }
}

/// Estimates the compressed bytes of `count` string or binary values holding `payload_bytes` of
/// payload without a dictionary. UTF-8 assumes ~2x payload compression (FSST/OnPair); binary
/// assumes uncompressed payload.
fn estimate_bytes_plain(dtype: &DType, count: u64, payload_bytes: u64) -> u64 {
    let payload = if dtype.is_utf8() {
        payload_bytes / 2
    } else {
        payload_bytes
    };
    count
        .saturating_mul(BYTES_OFFSET_OVERHEAD)
        .saturating_add(payload)
}

/// Estimated bytes to store `count` integers at `bits` bits each, accounting for FastLanes'
/// 1024-element block padding on short arrays.
fn packed_bytes(count: u64, bits: u64, raw_byte_width: u64) -> u64 {
    let raw = count.saturating_mul(raw_byte_width);
    let packed = count
        .div_ceil(FASTLANES_BLOCK_LEN)
        .saturating_mul(FASTLANES_BLOCK_LEN / 8)
        .saturating_mul(bits);
    raw.min(packed)
}

fn bit_width_u64(max_value: u64) -> u64 {
    u64::from(u64::BITS - max_value.leading_zeros())
}

fn bit_width_u128(max_value: u128) -> u64 {
    u64::from(u128::BITS - max_value.leading_zeros())
}

#[cfg(test)]
mod tests {
    // The probe has separate numeric, decimal, text and binary cost models. The
    // fixtures cover each model's accept and reject paths as well as constraints
    // and retained bytes, which require more than twenty cases in total.
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::builders::dict::DictConstraints;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::session::ArraySession;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::DictProbe;
    use super::packed_bytes;
    use super::probe_dictionary;

    #[test]
    fn charge_partial_blocks() {
        assert_eq!(packed_bytes(1024, 1, 1), 128);
        assert_eq!(packed_bytes(1025, 1, 1), 256);
        assert_eq!(packed_bytes(1025, 8, 1), 1025);
    }

    #[test]
    fn sparse_samples_retain_value_and_validity() -> VortexResult<()> {
        let value = "x".repeat(8192);
        let sample = VarBinViewArray::from_iter_nullable_str(
            (0..4096).map(|i| (i < 4).then_some(value.as_str())),
        )
        .into_array();
        assert_eq!(probe(sample)?.estimated_bytes, 8192 + 512);
        let constant =
            PrimitiveArray::from_option_iter((0..4096).map(|i| (i >= 4092).then_some(7i32)))
                .into_array();
        assert_eq!(probe(constant)?.estimated_bytes, 4 + 512);

        let sample = PrimitiveArray::from_option_iter((0..4096).map(|i| (i < 4).then_some(i % 2)))
            .into_array();
        let result = probe(sample)?;
        assert!(result.accepted.is_none());
        assert_eq!(result.estimated_bytes, 4 * 4 + 512);
        Ok(())
    }

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<ArraySession>());

    const CONSTRAINTS: DictConstraints = DictConstraints {
        max_bytes: 2 * 1024 * 1024,
        max_len: u16::MAX as usize,
    };

    fn probe(sample: ArrayRef) -> VortexResult<DictProbe> {
        probe_dictionary(&sample, &CONSTRAINTS, &mut SESSION.create_execution_ctx())
    }

    #[rstest]
    #[case::int_sequence(PrimitiveArray::from_iter(0i64..4096).into_array(), false)]
    #[case::int_narrow_range(
        PrimitiveArray::from_iter((0i32..4096).map(|i| i % 100)).into_array(),
        false
    )]
    #[case::int_sparse_range(
        PrimitiveArray::from_iter((0..4096).map(|i| [1_000_000i32, 2_000_000, 3_000_000][i % 3]))
            .into_array(),
        true
    )]
    #[case::u8_short_unprofitable(
        PrimitiveArray::from_iter((0..100).map(|i| if i % 2 == 0 { 0u8 } else { 255 })).into_array(),
        false
    )]
    #[case::u8_long_profitable(
        PrimitiveArray::from_iter((0..4096).map(|i| if i % 2 == 0 { 0u8 } else { 255 })).into_array(),
        true
    )]
    #[case::float_distinct(
        PrimitiveArray::from_iter((0..4096).map(|i| f64::from(i).sqrt())).into_array(),
        false
    )]
    #[case::float_low_card(
        PrimitiveArray::from_iter((0..4096).map(|i| [0.5f64, 1.25, 42.75][i % 3])).into_array(),
        true
    )]
    #[case::all_null(
        PrimitiveArray::from_option_iter([None::<i32>; 64]).into_array(),
        false
    )]
    #[case::constant_string(
        VarBinViewArray::from_iter_str(["abc"; 64]).into_array(),
        false
    )]
    #[case::nullable_constant_string(
        VarBinViewArray::from_iter_nullable_str((0..64).map(|i| (i % 2 == 0).then_some("abc")))
            .into_array(),
        false
    )]
    #[case::unique_strings(
        VarBinViewArray::from_iter_str((0..4096).map(|i| format!("unique-value-{i}"))).into_array(),
        false
    )]
    #[case::categories(
        VarBinViewArray::from_iter_str((0..4096).map(|i| ["books", "garden", "toys"][i % 3]))
            .into_array(),
        true
    )]
    #[case::nullable_categories(
        VarBinViewArray::from_iter_nullable_str(
            (0..4096).map(|i| (i % 5 != 0).then_some(["books", "garden", "toys"][i % 3])),
        )
        .into_array(),
        true
    )]
    #[case::short_strings_medium_card(
        VarBinViewArray::from_iter_str((0..8192).map(|i| format!("{:012}", i % 3000))).into_array(),
        true
    )]
    #[case::binary_categories(
        VarBinViewArray::from_iter_bin((0..4096).map(|i| [b"alpha", b"bravo", b"charl"][i % 3]))
            .into_array(),
        true
    )]
    fn probes_cases(#[case] sample: ArrayRef, #[case] expected_dict: bool) -> VortexResult<()> {
        let result = probe(sample)?;
        assert!(result.estimated_bytes <= result.uncompressed_bytes);
        assert_eq!(result.accepted.is_some(), expected_dict);
        Ok(())
    }

    #[test]
    fn probes_low_and_high_cardinality_decimals() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(38, 2);

        let distinct = [1i128 << 100, -(1i128 << 90), 7];
        let low_card = DecimalArray::new(
            (0..1024).map(|i| distinct[i % 3]).collect::<Buffer<i128>>(),
            dtype,
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();
        assert!(probe(low_card)?.accepted.is_some());

        let high_card = DecimalArray::new(
            (0..1024).map(|i| i as i128 * 17).collect::<Buffer<i128>>(),
            dtype,
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();
        assert!(probe(high_card)?.accepted.is_none());
        Ok(())
    }

    #[test]
    fn periodic_integers_reach_frequency_probe() -> VortexResult<()> {
        for period in [256, 512] {
            let sample = PrimitiveArray::from_iter((0..4096i32).map(|i| (i % period) * 1_000_000));
            let result = probe(sample.into_array())?;
            assert!(result.accepted.is_some(), "period {period}");
        }
        Ok(())
    }

    #[test]
    fn sequence_estimate_checks_unsampled_rows() -> VortexResult<()> {
        let mut values = (0i64..4096).collect::<Vec<_>>();
        let first = super::head_slice_starts(values.len()).next().unwrap();
        let unsampled = if first == 0 { super::HEAD_SLICE_LEN } else { 0 };
        values[unsampled] = i64::MAX;
        let result = probe(PrimitiveArray::from_iter(values).into_array())?;
        assert!(result.accepted.is_none());
        assert!(result.estimated_bytes > 0);
        Ok(())
    }

    #[test]
    fn sequence_head_reject_estimates_zero_bytes() -> VortexResult<()> {
        let result = probe(PrimitiveArray::from_iter(0i64..4096).into_array())?;
        assert!(result.accepted.is_none());
        assert_eq!(result.estimated_bytes, 0);
        Ok(())
    }

    #[test]
    fn small_distinct_binary_samples_keep_the_full_charge() -> VortexResult<()> {
        for count in [2, 3] {
            let payloads = [[1u8; 4096], [2; 4096], [3; 4096]];
            let sample = VarBinViewArray::from_iter_bin(payloads[..count].iter()).into_array();
            let result = probe(sample)?;
            assert!(result.accepted.is_none());
            assert!(result.uncompressed_bytes >= count as u64 * 4096);
            assert_eq!(result.estimated_bytes, result.uncompressed_bytes);
        }
        Ok(())
    }

    #[test]
    fn positive_dictionary_limits_are_enforced_independently() -> VortexResult<()> {
        let sample = VarBinViewArray::from_iter_bin(
            (0..4096).map(|i| [b"alpha", b"bravo", b"charl"][i % 3]),
        )
        .into_array();
        let accepted = probe(sample.clone())?;
        assert!(accepted.accepted.is_some());
        let mut ctx = SESSION.create_execution_ctx();
        for constraints in [
            DictConstraints {
                max_len: 2,
                ..CONSTRAINTS
            },
            DictConstraints {
                max_bytes: 1,
                ..CONSTRAINTS
            },
        ] {
            let result = probe_dictionary(&sample, &constraints, &mut ctx)?;
            assert!(result.accepted.is_none());
            assert_eq!(result.uncompressed_bytes, accepted.uncompressed_bytes);
            assert_eq!(
                result.estimated_bytes,
                (5 + super::BYTES_OFFSET_OVERHEAD) * 4096
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::zero_max_len(DictConstraints { max_bytes: 1024, max_len: 0 })]
    #[case::zero_max_bytes(DictConstraints { max_bytes: 0, max_len: 1024 })]
    fn zero_constraints_preserve_byte_accounting(
        #[case] constraints: DictConstraints,
    ) -> VortexResult<()> {
        let sample =
            VarBinViewArray::from_iter_str((0..64).map(|i| ["alpha", "beta"][i % 2])).into_array();
        let result = probe_dictionary(&sample, &constraints, &mut SESSION.create_execution_ctx())?;
        assert!(result.accepted.is_none());
        assert!(result.uncompressed_bytes > 0);
        assert_eq!(result.estimated_bytes, result.uncompressed_bytes);
        Ok(())
    }
}
