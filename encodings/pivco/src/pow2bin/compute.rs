// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Block-skipping `SliceReduce`, `TakeExecute`, `FilterKernel`, fused `ZigZag` parent execution,
//! and direct spine-walking `CompareKernel` predicate pushdown for [`Pow2Bin`].

#![expect(clippy::cast_possible_truncation)]

use std::mem::MaybeUninit;
use std::ops::Range;

use num_traits::AsPrimitive;
use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPFloat;
use vortex_alp::ALPSlots;
use vortex_alp::match_each_alp_float_ptype;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_fastlanes::FoR;
use vortex_fastlanes::FoRArrayExt;
use vortex_fastlanes::FoRReferences;
use vortex_fastlanes::FoRSlots;
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;
use vortex_mask::Mask;
use vortex_mask::MaskValues;
use vortex_zigzag::ZigZag;
use vortex_zigzag::ZigZagSlots;

use super::array::ConstantCompareResult;
use super::array::Pow2Bin;
use super::array::Pow2BinData;
use super::array::num_blocks_for;

/// Above `1/8` (`12.5%`) take/filter selectivity, full-array decompression + primitive gather
/// beats per-block scratch decode.
const FULL_ARRAY_DECODE_RATIO: usize = 8;

/// At or below `4` hits in a block, top-down `O(depth)` `decode_value_at` beats rebuilding the
/// full block wavelet tree.
const SCALAR_BLOCK_HIT_THRESHOLD: usize = 4;

/// Fused parent-execute kernel that decodes `ZigZag(Pow2Bin)` in a single pass with zero
/// intermediate unsigned buffer allocation.
#[derive(Clone, Copy, Debug)]
pub struct Pow2BinZigZagKernel;

impl ExecuteParentKernel<Pow2Bin> for Pow2BinZigZagKernel {
    type Parent = ZigZag;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Pow2Bin>,
        parent: ArrayView<'_, ZigZag>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != ZigZagSlots::ENCODED || !array.data().is_on_host() {
            return Ok(None);
        }

        let validity = match Pow2Bin::validity(array)? {
            Validity::Array(v) if !v.is_canonical() => {
                Validity::Array(v.execute::<BoolArray>(ctx)?.into_array())
            }
            other => other,
        };

        let data = array.data();
        let len = array.len();
        let decoded = match parent.dtype().as_ptype() {
            PType::I8 => data.decompress_mapped::<i8, _>(len, validity, ctx, |u| {
                let v = u as u8;
                ((v >> 1) as i8) ^ -((v & 1) as i8)
            })?,
            PType::I16 => data.decompress_mapped::<i16, _>(len, validity, ctx, |u| {
                let v = u as u16;
                ((v >> 1) as i16) ^ -((v & 1) as i16)
            })?,
            PType::I32 => data.decompress_mapped::<i32, _>(len, validity, ctx, |u| {
                let v = u as u32;
                ((v >> 1) as i32) ^ -((v & 1) as i32)
            })?,
            PType::I64 => data.decompress_mapped::<i64, _>(len, validity, ctx, |u| {
                ((u >> 1) as i64) ^ -((u & 1) as i64)
            })?,
            other => {
                vortex_bail!("ZigZag parent of Pow2Bin must have signed integer ptype, got {other}")
            }
        };
        Ok(Some(decoded.into_array()))
    }
}

/// Fused parent-execute kernel that decodes `FoR(Pow2Bin)` (with a global reference) in a single
/// pass with zero intermediate buffer allocation.
#[derive(Clone, Copy, Debug)]
pub struct Pow2BinFoRKernel;

impl ExecuteParentKernel<Pow2Bin> for Pow2BinFoRKernel {
    type Parent = FoR;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Pow2Bin>,
        parent: ArrayView<'_, FoR>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != FoRSlots::ENCODED || !array.data().is_on_host() {
            return Ok(None);
        }

        let FoRReferences::Global(reference) = parent.references() else {
            return Ok(None);
        };

        let validity = match Pow2Bin::validity(array)? {
            Validity::Array(v) if !v.is_canonical() => {
                Validity::Array(v.execute::<BoolArray>(ctx)?.into_array())
            }
            other => other,
        };

        let data = array.data();
        let len = array.len();
        let decoded = match_each_integer_ptype!(parent.dtype().as_ptype(), |T| {
            let ref_ = reference
                .as_primitive()
                .as_::<T>()
                .vortex_expect("FoR global reference cannot be null");
            data.decompress_mapped::<T, _>(len, validity, ctx, move |u| {
                (u as T).wrapping_add(ref_)
            })?
        });
        Ok(Some(decoded.into_array()))
    }
}

/// Fused parent-execute kernel that decodes `ALP(Pow2Bin)` directly into `f32`/`f64` in a single
/// pass without allocating an intermediate integer buffer.
#[derive(Clone, Copy, Debug)]
pub struct Pow2BinAlpKernel;

impl ExecuteParentKernel<Pow2Bin> for Pow2BinAlpKernel {
    type Parent = ALP;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Pow2Bin>,
        parent: ArrayView<'_, ALP>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != ALPSlots::ENCODED || !array.data().is_on_host() {
            return Ok(None);
        }

        let validity = match Pow2Bin::validity(array)? {
            Validity::Array(v) if !v.is_canonical() => {
                Validity::Array(v.execute::<BoolArray>(ctx)?.into_array())
            }
            other => other,
        };

        let exponents = parent.exponents();
        let data = array.data();
        let len = array.len();
        let decoded = match_each_alp_float_ptype!(parent.dtype().as_ptype(), |T| {
            data.decompress_mapped::<T, _>(len, validity, ctx, move |u| {
                T::decode_single(u as <T as ALPFloat>::ALPInt, exponents)
            })?
        });

        let result = match parent.patches() {
            Some(patches) => decoded.patch(&patches, ctx)?,
            None => decoded,
        };
        Ok(Some(result.into_array()))
    }
}

impl SliceReduce for Pow2Bin {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = Self::validity(array)?.slice(range.clone())?;
        let data = array.data().slice(array.len(), range.clone())?;
        Ok(Some(
            Self::try_new(array.dtype().clone(), range.len(), data, validity)?.into_array(),
        ))
    }
}

impl TakeExecute for Pow2Bin {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        take_data(
            array.data(),
            array.dtype(),
            array.len(),
            Self::validity(array)?,
            indices,
            ctx,
        )
    }
}

fn take_data(
    data: &Pow2BinData,
    dtype: &DType,
    array_len: usize,
    validity: Validity,
    indices: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if !data.is_on_host() {
        return Ok(None);
    }
    if indices.is_empty() {
        let out_dtype = dtype.union_nullability(indices.dtype().nullability());
        return Ok(Some(Canonical::empty(&out_dtype).into_array()));
    }
    if matches!(indices.validity()?, Validity::AllInvalid) {
        return Ok(Some(
            ConstantArray::new(Scalar::null(dtype.as_nullable()), indices.len()).into_array(),
        ));
    }
    if indices.len().saturating_mul(FULL_ARRAY_DECODE_RATIO) > array_len {
        return Ok(None);
    }
    if u32::try_from(indices.len()).is_err() {
        return Ok(None);
    }

    let indices_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
    let index_validity = indices_prim
        .validity()?
        .execute_mask(indices_prim.len(), ctx)?;
    if matches!(index_validity, Mask::AllFalse(_)) {
        return Ok(Some(
            ConstantArray::new(Scalar::null(dtype.as_nullable()), indices_prim.len()).into_array(),
        ));
    }

    let taken_validity = validity.take(&indices_prim.clone().into_array())?;
    let ptype = dtype.as_ptype();

    let result = match_each_integer_ptype!(ptype, |T| {
        match_each_integer_ptype!(indices_prim.ptype(), |I| {
            take_typed::<T, I>(
                data,
                array_len,
                indices_prim.as_slice::<I>(),
                &index_validity,
                taken_validity,
                ctx,
            )?
        })
    });
    Ok(Some(result.into_array()))
}

fn take_typed<T, I>(
    data: &Pow2BinData,
    array_len: usize,
    indices: &[I],
    index_validity: &Mask,
    taken_validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray>
where
    T: NativePType,
    u64: AsPrimitive<T>,
    I: IntegerPType,
{
    let block_shift = data.block_shift();
    let block_values = 1usize << block_shift;
    let offset = usize::from(data.offset());
    let num_blocks = (offset + array_len).div_ceil(block_values);
    let plan = scan_take_blocks(
        indices,
        index_validity,
        array_len,
        offset,
        block_shift,
        num_blocks,
    )?;

    let out_len = indices.len();
    let mut out = BufferMut::<T>::with_capacity_in(out_len, ctx.allocator().clone());
    let out_uninit = &mut out.spare_capacity_mut()[..out_len];

    take_grouped_blocks::<T, I>(data, array_len, indices, index_validity, &plan, out_uninit)?;

    // SAFETY: Every slot in `0..out_len` was initialized via `MaybeUninit::write` above.
    unsafe { out.set_len(out_len) };
    Ok(PrimitiveArray::new(out.freeze(), taken_validity))
}

struct TakeBlockPlan {
    hits_per_block: Vec<u32>,
    max_pos_per_block: Vec<u16>,
}

fn scan_take_blocks<I: IntegerPType>(
    indices: &[I],
    index_validity: &Mask,
    array_len: usize,
    offset: usize,
    block_shift: u8,
    num_blocks: usize,
) -> VortexResult<TakeBlockPlan> {
    let block_mask = (1usize << block_shift) - 1;
    let mut hits_per_block = vec![0u32; num_blocks];
    let mut max_pos_per_block = vec![0u16; num_blocks];

    match index_validity {
        Mask::AllTrue(_) => {
            for &raw_idx in indices {
                let idx = checked_index(raw_idx, array_len)?;
                let pos = offset + idx;
                let b = pos >> block_shift;
                let in_b = (pos & block_mask) as u16;
                hits_per_block[b] += 1;
                max_pos_per_block[b] = max_pos_per_block[b].max(in_b);
            }
        }
        Mask::Values(mv) => {
            for (start, end) in mv.bit_buffer().set_slices() {
                for &raw_idx in &indices[start..end] {
                    let idx = checked_index(raw_idx, array_len)?;
                    let pos = offset + idx;
                    let b = pos >> block_shift;
                    let in_b = (pos & block_mask) as u16;
                    hits_per_block[b] += 1;
                    max_pos_per_block[b] = max_pos_per_block[b].max(in_b);
                }
            }
        }
        Mask::AllFalse(_) => unreachable!("handled by caller"),
    }

    Ok(TakeBlockPlan {
        hits_per_block,
        max_pos_per_block,
    })
}

fn take_grouped_blocks<T, I>(
    data: &Pow2BinData,
    array_len: usize,
    indices: &[I],
    index_validity: &Mask,
    plan: &TakeBlockPlan,
    out_uninit: &mut [MaybeUninit<T>],
) -> VortexResult<()>
where
    T: NativePType,
    u64: AsPrimitive<T>,
    I: IntegerPType,
{
    let block_shift = data.block_shift();
    let block_values = 1usize << block_shift;
    let block_mask = block_values - 1;
    let num_blocks = plan.hits_per_block.len();
    let mut block_starts = vec![0u32; num_blocks + 1];
    let mut total_valid = 0u32;
    for (b, &hits) in plan.hits_per_block.iter().enumerate() {
        block_starts[b] = total_valid;
        total_valid += hits;
    }
    block_starts[num_blocks] = total_valid;

    let mut write_cursors = block_starts[..num_blocks].to_vec();
    let mut grouped_out_idx = vec![0u32; total_valid as usize];
    let mut grouped_in_block = vec![0u16; total_valid as usize];
    let offset = usize::from(data.offset());

    match index_validity {
        Mask::AllTrue(_) => {
            for (out_i, &raw_idx) in indices.iter().enumerate() {
                let pos = offset + raw_idx.as_();
                let b = pos >> block_shift;
                let slot = write_cursors[b] as usize;
                write_cursors[b] += 1;
                grouped_out_idx[slot] = out_i as u32;
                grouped_in_block[slot] = (pos & block_mask) as u16;
            }
        }
        Mask::Values(mv) => {
            let mut cursor = 0usize;
            for (start, end) in mv.bit_buffer().set_slices() {
                for dst in &mut out_uninit[cursor..start] {
                    dst.write(T::default());
                }
                for (out_i, &raw_idx) in (start..end).zip(&indices[start..end]) {
                    let pos = offset + raw_idx.as_();
                    let b = pos >> block_shift;
                    let slot = write_cursors[b] as usize;
                    write_cursors[b] += 1;
                    grouped_out_idx[slot] = out_i as u32;
                    grouped_in_block[slot] = (pos & block_mask) as u16;
                }
                cursor = end;
            }
            for dst in &mut out_uninit[cursor..] {
                dst.write(T::default());
            }
        }
        Mask::AllFalse(_) => unreachable!("handled by caller"),
    }

    let mut decoder = data.block_decoder(array_len)?;
    let mut scratch: Option<Vec<MaybeUninit<T>>> = None;

    for b in 0..num_blocks {
        let start = block_starts[b] as usize;
        let end = block_starts[b + 1] as usize;
        let count = end - start;
        if count == 0 {
            continue;
        }
        if count <= SCALAR_BLOCK_HIT_THRESHOLD {
            for slot in start..end {
                let out_i = grouped_out_idx[slot] as usize;
                let in_block = usize::from(grouped_in_block[slot]);
                let val: T = decoder.decode_value_at(b, in_block)?.as_();
                out_uninit[out_i].write(val);
            }
        } else {
            let buf = scratch.get_or_insert_with(|| vec![MaybeUninit::uninit(); block_values]);
            let decode_end = usize::from(plan.max_pos_per_block[b]) + 1;
            decoder
                .decode_range_into::<T, _>(b, 0, decode_end, &mut buf[..decode_end], |u| u.as_())?;
            for slot in start..end {
                let out_i = grouped_out_idx[slot] as usize;
                let in_block = usize::from(grouped_in_block[slot]);
                // SAFETY: `in_block <= max_pos_per_block[b]`, initialized above.
                out_uninit[out_i].write(unsafe { buf[in_block].assume_init() });
            }
        }
    }
    Ok(())
}

#[inline]
fn checked_index<I: IntegerPType>(raw_idx: I, array_len: usize) -> VortexResult<usize> {
    if let Some(idx) = raw_idx.to_usize()
        && idx < array_len
    {
        Ok(idx)
    } else {
        vortex_bail!("Take index {raw_idx} out of bounds for Pow2BinArray of length {array_len}")
    }
}

impl FilterKernel for Pow2Bin {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if matches!(mask, Mask::AllTrue(_)) {
            return Ok(Some(array.array().clone()));
        }
        filter_data(
            array.data(),
            array.dtype(),
            array.len(),
            Self::validity(array)?,
            mask,
            ctx,
        )
    }
}

fn filter_data(
    data: &Pow2BinData,
    dtype: &DType,
    array_len: usize,
    validity: Validity,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if !data.is_on_host() {
        return Ok(None);
    }
    let mask_values = match mask {
        Mask::AllTrue(_) => unreachable!("handled by caller"),
        Mask::AllFalse(_) => return Ok(Some(Canonical::empty(dtype).into_array())),
        Mask::Values(values) => values,
    };

    // High-selectivity filters (> 1/8) are faster via canonical decode + primitive filter.
    if mask_values
        .true_count()
        .saturating_mul(FULL_ARRAY_DECODE_RATIO)
        > array_len
    {
        return Ok(None);
    }

    let filtered_validity = validity.filter(mask)?;
    let ptype = dtype.as_ptype();
    let filtered = match_each_integer_ptype!(ptype, |T| {
        filter_typed::<T>(data, array_len, mask_values, filtered_validity, ctx)?
    });
    Ok(Some(filtered.into_array()))
}

fn filter_typed<T>(
    data: &Pow2BinData,
    array_len: usize,
    mask_values: &MaskValues,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray>
where
    T: NativePType,
    u64: AsPrimitive<T>,
{
    let true_count = mask_values.true_count();
    let mut out = BufferMut::<T>::with_capacity_in(true_count, ctx.allocator().clone());
    let out_uninit = &mut out.spare_capacity_mut()[..true_count];

    let block_shift = data.block_shift();
    let block_values = 1usize << block_shift;
    let offset = usize::from(data.offset());
    let num_blocks = num_blocks_for(block_shift, data.offset(), array_len);

    let mut decoder = data.block_decoder(array_len)?;
    let mut scratch: Option<Vec<MaybeUninit<T>>> = None;
    let mut written = 0usize;

    if let Some(indices) = mask_values.cached_indices() {
        let mut rest = indices;
        while let Some(&first_idx) = rest.first() {
            let block_idx = (first_idx + offset) >> block_shift;
            let block_abs_start = block_idx * block_values;
            let block_logical_end = block_abs_start + block_values - offset;
            let count = rest.partition_point(|&i| i < block_logical_end);
            let block_indices = &rest[..count];

            if count <= SCALAR_BLOCK_HIT_THRESHOLD {
                for (dst, &orig_idx) in out_uninit[written..written + count]
                    .iter_mut()
                    .zip(block_indices)
                {
                    let in_block = orig_idx + offset - block_abs_start;
                    let val: T = decoder.decode_value_at(block_idx, in_block)?.as_();
                    dst.write(val);
                }
            } else {
                let buf = scratch.get_or_insert_with(|| vec![MaybeUninit::uninit(); block_values]);
                let first_in_block = block_indices[0] + offset - block_abs_start;
                let last_in_block = block_indices[count - 1] + offset - block_abs_start;
                let decode_end = last_in_block + 1;

                decoder.decode_range_into::<T, _>(
                    block_idx,
                    first_in_block,
                    decode_end,
                    &mut buf[first_in_block..decode_end],
                    |u| u.as_(),
                )?;

                for (dst, &orig_idx) in out_uninit[written..written + count]
                    .iter_mut()
                    .zip(block_indices)
                {
                    let in_block = orig_idx + offset - block_abs_start;
                    // SAFETY: `first_in_block <= in_block < decode_end`, initialized above.
                    dst.write(unsafe { buf[in_block].assume_init() });
                }
            }
            written += count;
            rest = &rest[count..];
        }
    } else {
        let bits = mask_values.bit_buffer();
        let len = bits.len();
        let mut positions: Vec<u16> = Vec::new();

        for block_idx in 0..num_blocks {
            let block_abs_start = block_idx * block_values;
            let start = block_abs_start.saturating_sub(offset);
            let end = (block_abs_start + block_values - offset).min(len);
            let count = bits.count_range(start, end);
            if count == 0 {
                continue;
            }

            let in_block_base = start + offset - block_abs_start;
            positions.clear();
            bits.slice(start..end).for_each_set_index(|rel| {
                positions.push((in_block_base + rel) as u16);
            });
            debug_assert_eq!(positions.len(), count);

            if count <= SCALAR_BLOCK_HIT_THRESHOLD {
                for (dst, &in_block) in out_uninit[written..written + count]
                    .iter_mut()
                    .zip(&positions)
                {
                    let val: T = decoder
                        .decode_value_at(block_idx, usize::from(in_block))?
                        .as_();
                    dst.write(val);
                }
            } else {
                let buf = scratch.get_or_insert_with(|| vec![MaybeUninit::uninit(); block_values]);
                let first_in_block = usize::from(positions[0]);
                let decode_end = usize::from(positions[count - 1]) + 1;
                decoder.decode_range_into::<T, _>(
                    block_idx,
                    first_in_block,
                    decode_end,
                    &mut buf[first_in_block..decode_end],
                    |u| u.as_(),
                )?;

                for (dst, &in_block) in out_uninit[written..written + count]
                    .iter_mut()
                    .zip(&positions)
                {
                    // SAFETY: `first_in_block <= in_block < decode_end`, initialized above.
                    dst.write(unsafe { buf[usize::from(in_block)].assume_init() });
                }
            }
            written += count;
        }
    }

    debug_assert_eq!(written, true_count);
    // SAFETY: Exactly `true_count` elements were written via `MaybeUninit::write` above.
    unsafe { out.set_len(true_count) };
    Ok(PrimitiveArray::new(out.freeze(), validity))
}

// ============================================================================
// Direct Spine-Walking `CompareKernel` Pushdown (`==`, `!=`, `<`, `<=`, `>`, `>=`)
// ============================================================================

impl CompareKernel for Pow2Bin {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        compare_data(
            lhs.data(),
            lhs.dtype(),
            lhs.len(),
            Self::validity(lhs)?,
            rhs,
            operator,
        )
    }
}

fn compare_data(
    data: &Pow2BinData,
    lhs_dtype: &DType,
    len: usize,
    lhs_validity: Validity,
    rhs: &ArrayRef,
    operator: CompareOperator,
) -> VortexResult<Option<ArrayRef>> {
    if !data.is_on_host() {
        return Ok(None);
    }
    let Some(const_scalar) = rhs.as_constant() else {
        return Ok(None);
    };
    let Some(pscalar) = const_scalar.as_primitive_opt() else {
        return Ok(None);
    };
    if pscalar.ptype() != lhs_dtype.as_ptype() {
        return Ok(None);
    }

    let pvalue = pscalar
        .pvalue()
        .vortex_expect("compare adaptor handles null constants");
    let nullability = lhs_dtype.nullability() | rhs.dtype().nullability();

    // Extract `rhs` as a non-negative `u64` or handle negative signed constants in `O(1)`.
    // Validated `Pow2BinArray` trees guarantee every element is non-negative and fits in `lhs_dtype`.
    let rhs_u64: u64 = if pvalue.ptype().is_signed_int() {
        let signed = pvalue
            .cast::<i64>()
            .vortex_expect("signed integer fits i64");
        if signed < 0 {
            let const_ans = match operator {
                CompareOperator::Eq | CompareOperator::Lt | CompareOperator::Lte => false,
                CompareOperator::NotEq | CompareOperator::Gt | CompareOperator::Gte => true,
            };
            return constant_bool_preserving_validity(len, lhs_validity, const_ans, nullability)
                .map(Some);
        }
        signed as u64
    } else {
        pvalue
            .cast::<u64>()
            .vortex_expect("unsigned integer fits u64")
    };

    match data.compare_constant_u64(len, rhs_u64, operator)? {
        Some(ConstantCompareResult::Constant(val)) => {
            constant_bool_preserving_validity(len, lhs_validity, val, nullability).map(Some)
        }
        Some(ConstantCompareResult::Bits(bits)) => {
            let validity = lhs_validity.union_nullability(nullability);
            Ok(Some(BoolArray::new(bits, validity).into_array()))
        }
        None => Ok(None),
    }
}

fn constant_bool_preserving_validity(
    len: usize,
    lhs_validity: Validity,
    value: bool,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    Ok(match lhs_validity.union_nullability(nullability) {
        Validity::NonNullable | Validity::AllValid => {
            ConstantArray::new(Scalar::bool(value, nullability), len).into_array()
        }
        Validity::AllInvalid => {
            ConstantArray::new(Scalar::null(DType::Bool(nullability)), len).into_array()
        }
        validity @ Validity::Array(_) => {
            BoolArray::new(BitBuffer::full(value, len), validity).into_array()
        }
    })
}

/// Maximum non-negative value representable by an integer [`PType`].
fn max_nonneg_for_ptype(ptype: PType) -> u64 {
    match ptype {
        PType::U8 => u64::from(u8::MAX),
        PType::U16 => u64::from(u16::MAX),
        PType::U32 => u64::from(u32::MAX),
        PType::U64 => u64::MAX,
        PType::I8 => i8::MAX as u64,
        PType::I16 => i16::MAX as u64,
        PType::I32 => i32::MAX as u64,
        PType::I64 => i64::MAX as u64,
        _ => 0,
    }
}

/// Converts a constant integer scalar bound to `i128`.
fn bound_to_i128(bound: &ArrayRef, expected_ptype: PType) -> Option<i128> {
    let scalar = bound.as_constant()?;
    let pscalar = scalar.as_primitive_opt()?;
    if pscalar.ptype() != expected_ptype {
        return None;
    }
    let pvalue = pscalar.pvalue()?;
    if expected_ptype.is_signed_int() {
        Some(i128::from(pvalue.cast::<i64>().ok()?))
    } else {
        Some(i128::from(pvalue.cast::<u64>().ok()?))
    }
}

impl BetweenKernel for Pow2Bin {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        if !data.is_on_host() {
            return Ok(None);
        }
        let ptype = array.dtype().as_ptype();
        let (Some(lo_i128), Some(hi_i128)) =
            (bound_to_i128(lower, ptype), bound_to_i128(upper, ptype))
        else {
            return Ok(None);
        };

        let nullability =
            array.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability();
        let validity = Self::validity(array)?;
        let len = array.len();

        let lo_inc = match options.lower_strict {
            StrictComparison::NonStrict => lo_i128,
            StrictComparison::Strict => lo_i128 + 1,
        };
        let hi_inc = match options.upper_strict {
            StrictComparison::NonStrict => hi_i128,
            StrictComparison::Strict => hi_i128 - 1,
        };

        let max_val = i128::from(max_nonneg_for_ptype(ptype));
        // Validated `Pow2Bin` elements are always in `0..=max_val`.
        if hi_inc < 0 || lo_inc > max_val || lo_inc > hi_inc {
            return constant_bool_preserving_validity(len, validity, false, nullability).map(Some);
        }
        let lo_u64 = lo_inc.max(0) as u64;
        let hi_u64 = hi_inc.min(max_val) as u64;
        if lo_u64 == 0 && hi_u64 >= max_nonneg_for_ptype(ptype) {
            return constant_bool_preserving_validity(len, validity, true, nullability).map(Some);
        }

        let eval = |op, val| data.compare_constant_u64(len, val, op);
        let result = if lo_u64 == hi_u64 {
            eval(CompareOperator::Eq, lo_u64)?
        } else if lo_u64 == 0 {
            eval(CompareOperator::Lte, hi_u64)?
        } else if hi_u64 >= max_nonneg_for_ptype(ptype) {
            eval(CompareOperator::Gte, lo_u64)?
        } else {
            match (
                eval(CompareOperator::Gte, lo_u64)?,
                eval(CompareOperator::Lte, hi_u64)?,
            ) {
                (Some(ConstantCompareResult::Constant(false)), _)
                | (_, Some(ConstantCompareResult::Constant(false))) => {
                    Some(ConstantCompareResult::Constant(false))
                }
                (Some(ConstantCompareResult::Constant(true)), other)
                | (other, Some(ConstantCompareResult::Constant(true))) => other,
                (Some(ConstantCompareResult::Bits(ge)), Some(ConstantCompareResult::Bits(le))) => {
                    Some(ConstantCompareResult::Bits(&ge & &le))
                }
                _ => None,
            }
        };

        match result {
            Some(ConstantCompareResult::Constant(val)) => {
                constant_bool_preserving_validity(len, validity, val, nullability).map(Some)
            }
            Some(ConstantCompareResult::Bits(bits)) => Ok(Some(
                BoolArray::new(bits, validity.union_nullability(nullability)).into_array(),
            )),
            None => Ok(None),
        }
    }
}

impl CastReduce for Pow2Bin {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }
        let Some(new_validity) =
            Self::validity(array)?.trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        Ok(Some(
            Self::try_new(
                dtype.clone(),
                array.len(),
                array.data().clone(),
                new_validity,
            )?
            .into_array(),
        ))
    }
}

impl CastKernel for Pow2Bin {
    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() {
            return Ok(None);
        }
        if array.dtype().eq_ignore_nullability(dtype) {
            let new_validity =
                Self::validity(array)?.cast_nullability(dtype.nullability(), array.len(), ctx)?;
            return Ok(Some(
                Self::try_new(
                    dtype.clone(),
                    array.len(),
                    array.data().clone(),
                    new_validity,
                )?
                .into_array(),
            ));
        }
        let DType::Primitive(tgt, tgt_nullability) = *dtype else {
            return Ok(None);
        };
        let src = array.dtype().as_ptype();
        // Every `Pow2Bin` value is non-negative and in `0..=max_nonneg_for_ptype(src)`.
        if !tgt.is_int() || max_nonneg_for_ptype(src) > max_nonneg_for_ptype(tgt) {
            return Ok(None);
        }
        let validity =
            Self::validity(array)?.cast_nullability(tgt_nullability, array.len(), ctx)?;
        let data = array.data();
        let len = array.len();
        let decoded = match_each_integer_ptype!(tgt, |T| {
            data.decompress_mapped::<T, _>(len, validity, ctx, |u| u as T)?
        });
        Ok(Some(decoded.into_array()))
    }
}
