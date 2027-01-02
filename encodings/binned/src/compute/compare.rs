// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::Cell;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_pivco::BytePredicate;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::block::Decoder;

impl CompareKernel for Binned {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        use CompareOperator::Eq;
        use CompareOperator::Gt;
        use CompareOperator::Gte;
        use CompareOperator::Lte;
        use CompareOperator::NotEq;

        let data = lhs.data();
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        if !data.is_on_host()
            || constant.is_null()
            || !rhs.dtype().eq_ignore_nullability(lhs.dtype())
        {
            return Ok(None);
        }
        let child = lhs.bin_ids().optimize_ctx(ctx)?;
        let Some(ids) = data.aligned_pivco(&child) else {
            return Ok(None);
        };
        let Some(target) = ordered_constant(data, constant) else {
            return Ok(None);
        };
        let len = lhs.len();
        // The tree produces one bit per physical ID. Restrict all predicates
        // to the same logical rows before refining or inverting them.
        let rows = data.offset()..data.offset() + len;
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
        let ptype = lhs.dtype().as_ptype();
        let lowers = &data.lowers()[..data.bin_count()];
        let equal = matches!(operator, Eq | NotEq);
        let inclusive = matches!(operator, Lte | Gt);
        let Ok(target) = u64::try_from(target) else {
            if !can_compare_canonically(data, ptype, None, 0, false) {
                return Ok(None);
            }
            return finish(BitBuffer::new_unset(len));
        };
        let bin = lowers.partition_point(|&lo| lo <= target).checked_sub(1);
        if !can_compare_canonically(data, ptype, bin, target, inclusive) {
            return Ok(None);
        }
        let Some(bin) = bin else {
            return finish(BitBuffer::new_unset(len));
        };
        let id = u8::try_from(bin).map_err(|_| vortex_err!("Invalid bin {bin}"))?;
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
            let Some(bits) = ids.data().evaluate_predicate(ids.len(), pred)? else {
                return Ok(None);
            };
            return finish(bits.slice(rows).detach_if_oversized());
        }

        let (mut out, hits) = if equal {
            let Some(eq) = ids
                .data()
                .evaluate_predicate(ids.len(), BytePredicate::Eq(id))?
            else {
                return Ok(None);
            };
            (BitBufferMut::new_unset(len), eq.slice(rows))
        } else {
            let Some((lt, eq)) = ids.data().eval_lt_eq(ids.len(), id)? else {
                return Ok(None);
            };
            (
                lt.slice(rows.clone())
                    .try_into_mut()
                    .unwrap_or_else(|bits| BitBufferMut::copy_from(&bits)),
                eq.slice(rows),
            )
        };
        let decoder = Decoder::new(data)?;
        let mut scratch = Vec::new();
        let offset = data.offset();
        // A handful of matches can read individual lanes. Bound those prefix
        // scans so dense bins still pay for only one bulk unpack.
        let sparse = Cell::new(false);
        ids.data().try_for_each_selected_block(
            ids.len(),
            |_, start, n| {
                let count = hits
                    .slice(logical_range(start..start + n, offset, len))
                    .true_count();
                sparse.set(count <= 4);
                count != 0
            },
            |b, start, syms| {
                let block = decoder.block(b, syms)?;
                let range = logical_range(start..start + syms.len(), offset, len);
                let selected = hits.slice(range.clone());
                let start_pos = range.start + offset - start;
                let mut refine = |i, value| {
                    if (value == target && (equal || inclusive)) || (!equal && value < target) {
                        out.set(range.start + i);
                    }
                };
                if sparse.get() {
                    for i in selected.set_indices() {
                        refine(i, block.value(start_pos + i)?);
                    }
                } else {
                    scratch.resize(syms.len(), 0);
                    block.unpack(&mut scratch);
                    for i in selected.set_indices() {
                        refine(i, scratch[start_pos + i]);
                    }
                }
                Ok(())
            },
        )?;
        finish(out.freeze())
    }
}

/// Map a physical ID block into the sliced predicate bitmap.
fn logical_range(block: Range<usize>, offset: usize, len: usize) -> Range<usize> {
    let logical = |row: usize| row.saturating_sub(offset).min(len);
    logical(block.start)..logical(block.end)
}

/// Returns `true` when no bin wraps the output type and no bin before `bin` can decode to a value
/// that crosses `target` (`>= target` for `Eq`/`Lt`, `> target` for `Lte`).
///
/// The compressed compare kernel partitions bins at `lowers[bin] <= target`, which is sound
/// only when earlier bins stay strictly on the low side of `target` and no bin wraps.
fn can_compare_canonically(
    data: &BinnedData,
    ptype: PType,
    bin: Option<usize>,
    target: u64,
    inclusive_range: bool,
) -> bool {
    if data.is_pow2_table() {
        // Pow2 uses the highest set bit as the bin base. Signed values must stay nonnegative.
        let value_bits = ptype.bit_width() - usize::from(ptype.is_signed_int());
        return usize::from(data.max_ebits()) < value_bits;
    }
    // Learned signed bins flip the sign bit and use the entire unsigned range.
    let max_ordered = u64::MAX >> (64 - ptype.bit_width());
    let lowers = &data.lowers()[..data.bin_count()];
    let ebits = &data.ebits()[..data.bin_count()];
    let limit = bin.unwrap_or(0);
    for (i, (&lo, &eb)) in lowers.iter().zip(ebits).enumerate() {
        let max_delta = u64::MAX.checked_shr(64 - u32::from(eb)).unwrap_or(0);
        let Some(hi) = lo.checked_add(max_delta) else {
            return false;
        };
        if hi > max_ordered {
            return false;
        }
        if i < limit && (hi > target || (!inclusive_range && hi == target)) {
            return false;
        }
    }
    true
}

/// Use i128 to include both negative Pow2 thresholds and the entire u64 range.
fn ordered_constant(data: &BinnedData, constant: &Scalar) -> Option<i128> {
    let scalar = constant.as_primitive_opt()?;
    let ptype = scalar.ptype();
    let tz = data.tz();
    let q = match ptype {
        PType::F32 | PType::F64 => {
            let max = data.lowers()[..data.bin_count()]
                .iter()
                .zip(&data.ebits()[..data.bin_count()])
                .map(|(&lo, &eb)| {
                    let span = u64::MAX.checked_shr(64 - u32::from(eb)).unwrap_or(0);
                    lo.saturating_add(span)
                })
                .max()
                .unwrap_or(0);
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
                quantize!(f32, u32, binned::f32_to_ordered_quant)
            } else {
                quantize!(f64, u64, binned::f64_to_ordered_quant)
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

#[cfg(test)]
mod tests;
