// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy `SliceReduce` and block-skipping `FilterKernel`/`TakeExecute` for [`Binned`].

use std::cell::Cell;
use std::ops::Range;

use pivco::BytePredicate;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use super::Binned;
use super::BinnedArraySlotsExt;
use super::BinnedData;
use super::codec;
use super::decode::Decoder;
use super::ordered_to_typed_primitive;
use crate::Pivco;

/// Above `1/8` selectivity, full-array decode + gather beats per-block scratch decode.
const FULL_ARRAY_DECODE_RATIO: usize = 8;

impl SliceReduce for Binned {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let mut data = array.data().clone();
        let ids = if let Some(child) = array.bin_ids().as_opt::<Pivco>() {
            let Some(ids) = Pivco::slice(child, range.clone())? else {
                return Ok(None);
            };
            ids
        } else if range.is_empty() || data.max_ebits() == 0 {
            array.bin_ids().slice(range.clone())?
        } else {
            return Ok(None);
        };
        let len = range.len();
        if len == 0 {
            data.offset = 0;
            data.raw_lane_offsets = data.raw_lane_offsets.slice(0..0);
            data.raw_bits = data.raw_bits.slice(0..0);
        } else {
            let start = data.offset + range.start;
            if data.max_ebits() > 0 {
                // Residuals are relative to the original, physically complete blocks.
                let first = start / data.block_size;
                let end = (data.offset + range.end).div_ceil(data.block_size);
                data.raw_lane_offsets = data.raw_lane_offsets.slice(first * 16..end * 16 + 4);
            }
            data.offset = start % data.block_size;
        }
        let validity = Binned::validity(array)?.slice(range)?;
        Ok(Some(
            Binned::try_new(array.dtype().clone(), len, data, ids, validity)?.into_array(),
        ))
    }
}

/// Gather sorted (logical row, destination) pairs. The predicate and the consumer
/// share a cursor so gaps cost no allocations and each touched block decodes once.
fn gather(
    array: ArrayView<'_, Binned>,
    mut rows: impl Iterator<Item = (usize, usize)>,
    len: usize,
    validity: Validity,
) -> VortexResult<Option<ArrayRef>> {
    let Some(ids) = array.bin_ids().as_opt::<Pivco>() else {
        return Ok(None);
    };
    let data = array.data();
    let decoder = Decoder::new(data)?;
    let mut out = vec![0; len];
    let mut scratch = Vec::new();
    let next = Cell::new(rows.next());
    ids.data().try_for_each_selected_block(
        array.len(),
        |_, start, n| {
            next.get()
                .is_some_and(|(row, _)| row + data.offset() < start + n)
        },
        |b, start, syms| {
            scratch.resize(syms.len(), 0);
            decoder.block(b, syms)?.unpack(&mut scratch);
            while let Some((row, dst)) = next.get() {
                let pos = row + data.offset() - start;
                if pos >= syms.len() {
                    break;
                }
                out[dst] = scratch[pos];
                next.set(rows.next());
            }
            Ok(())
        },
    )?;
    Ok(Some(ordered_to_typed_primitive(
        out,
        array.dtype().as_ptype(),
        data.tz(),
        data.is_pow2_table(),
        validity,
    )?))
}

impl FilterKernel for Binned {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() || mask.true_count() > array.len() / FULL_ARRAY_DECODE_RATIO {
            return Ok(None);
        }
        let indices = mask.values().map_or(&[][..], |values| values.indices());
        gather(
            array,
            indices.iter().copied().zip(0..),
            indices.len(),
            Binned::validity(array)?.filter(mask)?,
        )
    }
}

impl TakeExecute for Binned {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() || indices.len() > array.len() / FULL_ARRAY_DECODE_RATIO {
            return Ok(None);
        }
        let prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let mask = prim.validity()?.execute_mask(indices.len(), ctx)?;
        let mut pairs = Vec::with_capacity(mask.true_count());
        match_each_integer_ptype!(prim.ptype(), |I| {
            for (dst, &idx) in prim.as_slice::<I>().iter().enumerate() {
                if mask.value(dst) {
                    let row = checked_index(idx, array.len())?;
                    pairs.push((row, dst));
                }
            }
        });
        if !pairs.is_sorted_by_key(|&(row, _)| row) {
            pairs.sort_unstable_by_key(|&(row, _)| row);
        }
        gather(
            array,
            pairs.into_iter(),
            indices.len(),
            Binned::validity(array)?.take(indices)?,
        )
    }
}

fn checked_index(
    idx: impl TryInto<usize> + std::fmt::Display + Copy,
    len: usize,
) -> VortexResult<usize> {
    idx.try_into()
        .ok()
        .filter(|&row| row < len)
        .ok_or_else(|| vortex_err!("Take index {idx} out of bounds for length {len}"))
}

impl CompareKernel for Binned {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        use CompareOperator::Eq;
        use CompareOperator::Gt;
        use CompareOperator::Gte;
        use CompareOperator::Lte;
        use CompareOperator::NotEq;

        let data = lhs.data();
        let Some(ids) = lhs.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        if !data.is_on_host()
            || constant.is_null()
            || rhs.dtype().as_ptype() != lhs.dtype().as_ptype()
        {
            return Ok(None);
        }
        let Some(target) = ordered_constant(data, constant) else {
            return Ok(None);
        };
        let len = lhs.len();
        let validity = Binned::validity(lhs)?.union_nullability(rhs.dtype().nullability());
        let finish = |bits: BitBuffer| {
            let bits = if matches!(operator, NotEq | Gt | Gte) {
                !&bits
            } else {
                bits
            };
            Ok(Some(BoolArray::new(bits, validity).into_array()))
        };
        // Compute Eq, Lt or Lte, then complement for NotEq, Gte or Gt.
        let lowers = &data.lowers()[..data.bin_count()];
        let Ok(target) = u64::try_from(target) else {
            return finish(BitBuffer::new_unset(len));
        };
        let Some(bin) = lowers.partition_point(|&lo| lo <= target).checked_sub(1) else {
            return finish(BitBuffer::new_unset(len));
        };
        let id = u8::try_from(bin).map_err(|_| vortex_err!("Invalid bin {bin}"))?;
        let equal = matches!(operator, Eq | NotEq);
        let inclusive = matches!(operator, Lte | Gt);
        let delta = target - lowers[bin];
        let width = data.ebits()[bin];
        let max = u64::MAX.checked_shr(64 - u32::from(width)).unwrap_or(0);

        // A threshold at a bin boundary needs just one tree walk.
        let pred = if equal && delta > max {
            return finish(BitBuffer::new_unset(len));
        } else if equal && width == 0 {
            Some(BytePredicate::Eq(id))
        } else if !equal && delta == 0 && !inclusive {
            Some(BytePredicate::Lt(id))
        } else if !equal && (delta > max || (inclusive && delta == max)) {
            Some(BytePredicate::Lte(id))
        } else {
            None
        };
        if let Some(pred) = pred {
            let Some(bits) = ids.data().evaluate_predicate(len, pred)? else {
                return Ok(None);
            };
            return finish(bits);
        }

        let (mut out, hits) = if equal {
            let Some(eq) = ids.data().evaluate_predicate(len, BytePredicate::Eq(id))? else {
                return Ok(None);
            };
            (BitBufferMut::new_unset(len), eq)
        } else {
            let Some((lt, eq)) = ids.data().eval_lt_eq(len, id)? else {
                return Ok(None);
            };
            (
                lt.try_into_mut()
                    .unwrap_or_else(|bits| BitBufferMut::copy_from(&bits)),
                eq,
            )
        };
        let decoder = Decoder::new(data)?;
        let mut scratch = Vec::new();
        let offset = data.offset();
        let logical = |start: usize, n: usize| {
            start.saturating_sub(offset)..(start + n).saturating_sub(offset).min(len)
        };
        ids.data().try_for_each_selected_block(
            len,
            |_, start, n| hits.slice(logical(start, n)).true_count() > 0,
            |b, start, syms| {
                scratch.resize(syms.len(), 0);
                decoder.block(b, syms)?.unpack(&mut scratch);
                let range = logical(start, syms.len());
                for i in hits.slice(range.clone()).set_indices() {
                    let row = range.start + i;
                    let value = scratch[row + offset - start];
                    if (value == target && (equal || inclusive)) || (!equal && value < target) {
                        out.set(row);
                    }
                }
                Ok(())
            },
        )?;
        finish(out.freeze())
    }
}

/// Use i128 to include both negative Pow2 thresholds and the entire u64 range.
fn ordered_constant(data: &BinnedData, constant: &Scalar) -> Option<i128> {
    let scalar = constant.as_primitive_opt()?;
    let ptype = scalar.ptype();
    let tz = data.tz();
    let q = match ptype {
        PType::F32 | PType::F64 => {
            let last = data.bin_count() - 1;
            let span = u64::MAX
                .checked_shr(64 - u32::from(data.ebits()[last]))
                .unwrap_or(0);
            let max = data.lowers()[last].saturating_add(span);
            macro_rules! quantize {
                ($float:ty, $uint:ty, $convert:path) => {{
                    let v = scalar.typed_value::<$float>()?;
                    let mask = <$uint>::MAX >> tz;
                    let top = 1 << (<$uint>::BITS-1-u32::from(tz));
                    let quant = |x| $convert(x,tz,mask,top);
                    // Leave signed zero, NaNs, and non-representable thresholds to the canonical kernel.
                    if !v.is_finite() || v == 0.0 || v.to_bits().trailing_zeros() < u32::from(tz)
                        || data.lowers()[0] < quant(<$float>::NEG_INFINITY) || max > quant(<$float>::INFINITY) {
                        return None;
                    }
                    quant(v)
                }}
            }
            if ptype == PType::F32 {
                quantize!(f32, u32, codec::f32_to_ordered_quant)
            } else {
                quantize!(f64, u64, codec::f64_to_ordered_quant)
            }
        }
        PType::F16 => return None,
        p if p.is_signed_int() => {
            let v = scalar.as_::<i64>()?;
            if data.is_pow2_table() {
                return Some(i128::from(v));
            }
            v.cast_unsigned().wrapping_add(1 << (p.bit_width() - 1))
        }
        _ => scalar.as_::<u64>()?,
    };
    Some(i128::from(q))
}
