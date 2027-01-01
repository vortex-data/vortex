// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;

use binned::EncodedBinned;
use binned::TableKind;
use binned::f32_to_ordered_quant;
use binned::f64_to_ordered_quant;
use binned::f64_to_ordered_tz0;
use binned::learn_bins_dp;
use binned::pack_4way_streaming;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArray;
use crate::BinnedData;
use crate::DEFAULT_BINNED_BLOCK_SIZE;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

fn coprime_step(n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let mut step = 37 % n;
    if step == 0 {
        step = 1;
    }
    while gcd(step, n) != 1 {
        step += 1;
        if step == n {
            step = 1;
        }
    }
    step
}

/// Samples short consecutive runs spread across `values` to avoid periodic aliasing.
///
/// Within each stratum of 16-row slots, the chosen slot rotates by a step coprime to the
/// slot count so no stratum size collapses the rotation to a fixed offset.
pub(crate) fn sample_values<T: Copy>(
    values: &[T],
    mask: &Mask,
    target_samples: usize,
) -> impl Iterator<Item = T> + Clone {
    const RUN: usize = 16;
    let stride = values.len().div_ceil(target_samples).max(1) * RUN;
    let all_valid = mask.all_true();
    values
        .chunks(stride)
        .enumerate()
        .flat_map(move |(i, chunk)| {
            let runs = chunk.len().div_ceil(RUN);
            let step = coprime_step(runs);
            let start = (i * step % runs) * RUN;
            chunk[start..]
                .iter()
                .take(RUN)
                .enumerate()
                .filter_map(move |(j, &x)| {
                    (all_valid || mask.value(i * stride + start + j)).then_some(x)
                })
        })
}

/// Prefer the ordered tree for range predicates when it costs at most 0.02 extra bits per value.
fn choose_auto_byte_options(syms: &[u8], block_size: usize) -> ByteOptions {
    let n = syms.len();
    if n == 0 {
        return ByteOptions::op_pha().with_block_size(block_size);
    }
    let mut counts = [0u64; 256];
    let mut sn = 0usize;
    let all_valid = Mask::new_true(n);
    for sym in sample_values(syms, &all_valid, 16_384) {
        counts[usize::from(sym)] += 1;
        sn += 1;
    }
    let pha_opts = ByteOptions::pha().with_block_size(block_size);
    let op_opts = ByteOptions::op_pha().with_block_size(block_size);
    let pha_bits = vortex_pivco::estimate_byte_compressed_bits(&counts, sn, block_size, pha_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let op_bits = vortex_pivco::estimate_byte_compressed_bits(&counts, sn, block_size, op_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    // One extra bit per 50 sampled values, rounded to the nearest bit.
    let penalty_bits = (sn + 25) / 50;
    if op_bits <= pha_bits.saturating_add(penalty_bits) {
        op_opts
    } else {
        pha_opts
    }
}

#[inline]
fn f16_to_ordered_quant(x: f16, tz: u8, width_mask: u16, top_bit: u16) -> u64 {
    binned::f16_bits_to_ordered_quant(x.to_bits(), tz, width_mask, top_bit)
}

// Use the same ordered representation for sampling and packing. The minimum
// valid value gives nulls a defined ID without adding a bin to the table.
fn encode_masked<T: Copy, Q: Into<u64>>(
    vals: &[T],
    mask: &Mask,
    block_size: usize,
    tz: u8,
    ordered: impl Fn(T) -> Q,
) -> EncodedBinned {
    let ordered = |x| ordered(x).into();
    let n = vals.len();
    if n == 0 || mask.all_false() {
        return EncodedBinned {
            bin_ids: vec![0; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            max_ebits: 0,
            table: TableKind::Explicit,
        };
    }
    let all_valid = mask.all_true();
    let mut min = u64::MAX;
    let mut max = 0;
    for (i, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(i) {
            let q = ordered(x);
            min = min.min(q);
            max = max.max(q);
        }
    }
    let mut sample: Vec<u64> = sample_values(vals, mask, 16_384).map(&ordered).collect();
    if sample.is_empty() {
        sample.push(min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, min, max);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            for (j, (d, &x)) in dst.iter_mut().zip(slice).enumerate() {
                *d = if all_valid || mask.value(start + j) {
                    ordered(x)
                } else {
                    min
                };
            }
        });
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        max_ebits: ebits.iter().copied().max().unwrap_or_default(),
        ebits,
        table: TableKind::Explicit,
    }
}

pub(super) fn common_trailing_zeros(bits: impl Iterator<Item = u64>, limit: u8) -> u8 {
    let mut tz = u32::from(limit);
    for value in bits {
        tz = tz.min(value.trailing_zeros());
        if tz == 0 {
            break;
        }
    }
    u8::try_from(tz).vortex_expect("trailing zeros are bounded by the mantissa width")
}

fn trailing_zeros<T: Copy>(vals: &[T], mask: &Mask, limit: u8, bits: impl Fn(T) -> u64) -> u8 {
    let all_valid = mask.all_true();
    let valid = vals
        .iter()
        .enumerate()
        .filter(|(i, _)| all_valid || mask.value(*i))
        .map(|(_, &x)| bits(x));
    common_trailing_zeros(valid, limit)
}

fn encode_f64_learned(vals: &[f64], mask: &Mask, block_size: usize) -> EncodedBinned {
    let tz = if mask.all_true() {
        binned::detect_f64_tz(vals)
    } else {
        trailing_zeros(vals, mask, binned::MAX_TZ_F64, f64::to_bits)
    };
    if tz == 0 {
        return encode_masked(vals, mask, block_size, tz, f64_to_ordered_tz0);
    }
    encode_masked(vals, mask, block_size, tz, |x| {
        f64_to_ordered_quant(x, tz, u64::MAX >> tz, 1 << (63 - tz))
    })
}

fn encode_f32_learned(vals: &[f32], mask: &Mask, block_size: usize) -> EncodedBinned {
    let tz = if mask.all_true() {
        binned::detect_f32_tz(vals)
    } else {
        trailing_zeros(vals, mask, binned::MAX_TZ_F32, |x| u64::from(x.to_bits()))
    };
    encode_masked(vals, mask, block_size, tz, |x| {
        f32_to_ordered_quant(x, tz, u32::MAX >> tz, 1 << (31 - tz))
    })
}

fn encode_f16_learned(vals: &[f16], mask: &Mask, block_size: usize) -> EncodedBinned {
    let tz = trailing_zeros(vals, mask, binned::MAX_TZ_F16, |x| u64::from(x.to_bits()));
    encode_masked(vals, mask, block_size, tz, |x| {
        f16_to_ordered_quant(x, tz, u16::MAX >> tz, 1 << (15 - tz))
    })
}

fn empty_aligned_u32() -> BufferHandle {
    BufferHandle::new_host(ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze())
}

// `binned` stores lane byte offsets as u32 before appending 16 bytes of trailing slack.
fn check_residual_payload_len(raw_bits_len: usize) -> VortexResult<()> {
    vortex_ensure!(
        u32::try_from(raw_bits_len.saturating_sub(16)).is_ok(),
        "Binned residual payload ({raw_bits_len} bytes) exceeds 4 GiB u32 offset limit"
    );
    Ok(())
}

// Check the child codec's limit before the residual packer allocates lane buffers.
fn encoding_block_size(opts: Option<ByteOptions>) -> VortexResult<usize> {
    let size = opts
        .map(|o| o.block_size)
        .filter(|&n| n != 0)
        .unwrap_or(DEFAULT_BINNED_BLOCK_SIZE);
    vortex_ensure!(
        size <= vortex_pivco::MAX_BYTE_BLOCK_SIZE,
        "Unsupported Pivco block size {size}"
    );
    Ok(size)
}

fn nonnegative(x: impl TryInto<u64> + Copy + Display) -> VortexResult<u64> {
    x.try_into().map_err(|_| {
        vortex_err!("Binned::encode_pow2 requires non-negative signed integers, got {x}")
    })
}

fn widen_pow2<T: IntegerPType + TryInto<u64> + Into<i128>>(
    input: &[T],
    mask: &Mask,
) -> VortexResult<Vec<u64>> {
    if mask.all_true() {
        // Keep the fallible conversion out of the widening loop so it can vectorize.
        if T::PTYPE.is_signed_int() {
            nonnegative(input.iter().copied().min().unwrap_or_default())?;
        }
        // IntegerPType is at most 64 bits, and the minimum check ruled out negatives.
        #[expect(clippy::cast_possible_truncation)]
        let values = input.iter().copied().map(|x| x.into() as u64).collect();
        return Ok(values);
    }

    let mut values = Vec::with_capacity(input.len());
    for (&x, valid) in input.iter().zip(mask.iter()) {
        values.push(if valid { nonnegative(x)? } else { 0 });
    }
    Ok(values)
}

impl Binned {
    /// Encodes a non-negative integer [`PrimitiveArray`] (`u8..u64` or non-negative `i8..i64`)
    /// using the implicit `Pow2` bin table (no table bytes in metadata) +
    /// 4-way interleaved `raw_bits` + [`Pivco`] `bin_ids`.
    pub fn encode_pow2(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_pow2_inner(array, None, ctx)
    }

    /// Encodes a non-negative integer [`PrimitiveArray`] with explicit [`ByteOptions`] using the
    /// implicit `Pow2` bin table.
    pub fn encode_pow2_with_options(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_pow2_inner(array, Some(opts), ctx)
    }

    fn encode_pow2_inner(
        array: ArrayView<'_, Primitive>,
        explicit_opts: Option<ByteOptions>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        let ptype = array.ptype();
        vortex_ensure!(
            ptype.is_int(),
            "Binned::encode_pow2 requires an integer ptype, got {ptype}"
        );
        let block_size = encoding_block_size(explicit_opts)?;
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let all_valid = mask.all_true();

        // Signed nonnegative values already have the bit pattern the u64 packer needs.
        // Check the entire input because the scheme selector only saw a sample.
        let unsigned;
        let widened;
        let values = if all_valid && ptype == PType::U64 {
            array.as_slice::<u64>()
        } else if all_valid && ptype == PType::I64 {
            let signed = array.to_buffer::<i64>();
            nonnegative(signed.iter().copied().min().unwrap_or_default())?;
            unsigned = Buffer::<u64>::from_byte_buffer(signed.into_byte_buffer());
            unsigned.as_slice()
        } else {
            widened = vortex_array::match_each_integer_ptype!(ptype, |I| {
                widen_pow2(array.as_slice::<I>(), &mask)?
            });
            &widened
        };
        let parts = binned::encode_u64_pow2(values, block_size);
        Self::from_encoded(array, validity, block_size, explicit_opts, parts, ctx)
    }

    fn from_encoded(
        array: ArrayView<'_, Primitive>,
        validity: Validity,
        block_size: usize,
        explicit_opts: Option<ByteOptions>,
        parts: EncodedBinned,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        check_residual_payload_len(parts.raw_bits.len())?;
        let opts = match explicit_opts {
            Some(opts) => opts.with_block_size(block_size),
            None => choose_auto_byte_options(&parts.bin_ids, block_size),
        };
        // The ID stream must stay non-nullable. Replacing an ID can change the residual width.
        let ids = PrimitiveArray::new(Buffer::from(parts.bin_ids), Validity::NonNullable);
        let child = Pivco::encode_with_options(ids.as_view(), opts, ctx)?.into_array();
        let offsets = if parts.raw_lane_offsets.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                &parts.raw_lane_offsets,
                Alignment::of::<u32>(),
            ))
        };
        let bits = if parts.raw_bits.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::from(parts.raw_bits))
        };
        let data = if parts.table == TableKind::Pow2 {
            BinnedData::try_new_pow2(0, block_size, parts.max_ebits, offsets, bits)?
        } else {
            BinnedData::try_new(
                0,
                block_size,
                parts.tz,
                parts.lowers.into(),
                parts.ebits.into(),
                offsets,
                bits,
            )?
        };
        let out = Self::try_new(array.dtype().clone(), array.len(), data, child, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }

    /// Encodes a primitive [`PrimitiveArray`] (integer or float) using DP-learned explicit bins +
    /// 4-way interleaved `raw_bits` + [`Pivco`] wavelet-tree `bin_ids` (auto-selecting
    /// `OP-PHA` when within `0.02 bpv` of `PHA`, otherwise `PHA`).
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_inner(array, None, ctx)
    }

    /// Encodes a primitive [`PrimitiveArray`] (integer or float) with explicit [`ByteOptions`]
    /// for the `bin_ids` child using DP-learned explicit bins.
    pub fn encode_with_options(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_inner(array, Some(opts), ctx)
    }

    fn encode_inner(
        array: ArrayView<'_, Primitive>,
        explicit_opts: Option<ByteOptions>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        let block_size = encoding_block_size(explicit_opts)?;
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let parts = match array.ptype() {
            PType::F64 => encode_f64_learned(array.as_slice::<f64>(), &mask, block_size),
            PType::F32 => encode_f32_learned(array.as_slice::<f32>(), &mask, block_size),
            PType::F16 => encode_f16_learned(array.as_slice::<f16>(), &mask, block_size),
            ptype => vortex_array::match_each_integer_ptype!(ptype, |I| {
                encode_masked(array.as_slice::<I>(), &mask, block_size, 0, |x| {
                    x.abs_diff(I::MIN)
                })
            }),
        };
        Self::from_encoded(array, validity, block_size, explicit_opts, parts, ctx)
    }
}

#[cfg(test)]
mod tests;
