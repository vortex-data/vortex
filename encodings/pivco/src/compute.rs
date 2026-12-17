// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Metadata-only `SliceReduce`, block-grouped `FilterKernel` and `TakeExecute`, and spine-walking
//! `CompareKernel` predicate pushdown for [`Pivco`].

use std::ops::Range;

use pivco::ByteDecoder;
use pivco::BytePredicate;
use pivco::BytesView;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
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
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;
use vortex_mask::Mask;

use crate::array::Pivco;
use crate::array::PivcoData;
use crate::array::PivcoScratch;
use crate::array::map_pivco_err;

/// Above `1/8` (`12.5%`) take or filter selectivity, decoding the whole array and gathering from
/// it beats decoding block by block.
const FULL_DECODE_RATIO: usize = 8;

/// At or below this many hits in a block, `O(depth)` point access beats decoding the block.
const POINT_ACCESS_MAX_HITS: usize = 4;

impl SliceReduce for Pivco {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = Self::validity(array)?.slice(range.clone())?;
        let data = array.data().slice(array.len(), range.clone())?;
        Ok(Some(
            Self::try_new(array.dtype().clone(), range.len(), data, validity)?.into_array(),
        ))
    }
}

/// Reads bytes of a [`PivcoData`] grouped by block: point access for a block with few hits,
/// one block decode for a block with many.
struct BlockGather<'a, 'd> {
    view: BytesView<'a>,
    decoder: &'d mut ByteDecoder,
    /// Element offset of the array within the first block.
    offset: usize,
}

impl<'a, 'd> BlockGather<'a, 'd> {
    fn new(data: &PivcoData, view: BytesView<'a>, decoder: &'d mut ByteDecoder) -> Self {
        Self {
            decoder,
            view,
            offset: data.offset(),
        }
    }

    /// Writes the byte at each array index of `indices`, all within one block, to `out`.
    fn gather_block(
        &mut self,
        indices: impl ExactSizeIterator<Item = usize> + Clone,
        out: &mut Vec<u8>,
    ) -> VortexResult<()> {
        let block_size = self.view.block_size();
        let mut positions = indices.map(|i| i + self.offset);
        if positions.len() <= POINT_ACCESS_MAX_HITS {
            for pos in positions {
                out.push(self.view.get(pos).map_err(map_pivco_err)?);
            }
            return Ok(());
        }
        let Some(first) = positions.clone().next() else {
            return Ok(());
        };
        let block = first / block_size;
        let block_bytes = if self.view.block_is_raw(block) {
            self.view.block(block).body
        } else {
            self.decoder
                .decode_block_slice(
                    self.view.block_tree(block),
                    self.view.block(block),
                    self.view.block_len(block),
                )
                .map_err(map_pivco_err)?
        };
        let base = block * block_size;
        out.extend(positions.by_ref().map(|pos| block_bytes[pos - base]));
        Ok(())
    }
}

impl FilterKernel for Pivco {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let Mask::Values(values) = mask else {
            return Ok(None);
        };
        if !data.is_on_host() || values.true_count().saturating_mul(FULL_DECODE_RATIO) > array.len()
        {
            return Ok(None);
        }

        let validity = Self::validity(array)?.filter(mask)?;
        let indices = values.indices();
        let block_size = data.block_size();
        let offset = data.offset();
        let mut out = Vec::with_capacity(indices.len());
        ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
            data.with_view(|view| {
                let mut gather = BlockGather::new(data, view, &mut scratch.decoder);
                let mut rest = indices;
                while let Some(&first) = rest.first() {
                    let block_end = ((first + offset) / block_size + 1) * block_size - offset;
                    let count = rest.partition_point(|&i| i < block_end);
                    gather.gather_block(rest[..count].iter().copied(), &mut out)?;
                    rest = &rest[count..];
                }
                Ok(())
            })
        })?;
        if matches!(array.dtype(), DType::Bool(_)) {
            let bits = BitBuffer::from_iter(out.into_iter().map(|b| b != 0));
            return Ok(Some(BoolArray::new(bits, validity).into_array()));
        }
        Ok(Some(
            PrimitiveArray::new(Buffer::from(out), validity).into_array(),
        ))
    }
}

impl TakeExecute for Pivco {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        if !data.is_on_host() || indices.len().saturating_mul(FULL_DECODE_RATIO) > array.len() {
            return Ok(None);
        }
        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let index_mask = indices.validity()?.execute_mask(indices.len(), ctx)?;
        if index_mask.all_false() {
            return Ok(Some(
                ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                    .into_array(),
            ));
        }
        let validity = Self::validity(array)?.take(&indices.clone().into_array())?;
        let values = match_each_integer_ptype!(indices.ptype(), |I| {
            take_values::<I>(data, array.len(), indices.as_slice::<I>(), &index_mask, ctx)?
        });
        if matches!(array.dtype(), DType::Bool(_)) {
            let bits = BitBuffer::from_iter(values.into_iter().map(|b| b != 0));
            return Ok(Some(BoolArray::new(bits, validity).into_array()));
        }
        Ok(Some(
            PrimitiveArray::new(Buffer::from(values), validity).into_array(),
        ))
    }
}

/// Gathers `indices` (null where `index_mask` is unset, written as `0`) grouped by block, so each
/// block is decoded at most once however the indices are ordered.
fn take_values<I: IntegerPType>(
    data: &PivcoData,
    len: usize,
    indices: &[I],
    index_mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<u8>> {
    let block_size = data.block_size();
    let offset = data.offset();
    let num_blocks = data.num_blocks();

    // Counting sort of the valid indices by block: `starts[b]..starts[b + 1]` of `order` holds the
    // output positions of block `b`'s hits.
    let mut positions = Vec::with_capacity(indices.len());
    let mut starts = vec![0usize; num_blocks + 1];
    for (out_idx, raw) in indices.iter().enumerate() {
        if !index_mask.value(out_idx) {
            positions.push(None);
            continue;
        }
        let Some(idx) = raw.to_usize().filter(|&idx| idx < len) else {
            vortex_bail!("Take index {raw} out of bounds for PivcoArray of length {len}");
        };
        let pos = idx + offset;
        starts[pos / block_size + 1] += 1;
        positions.push(Some(pos));
    }
    for b in 0..num_blocks {
        starts[b + 1] += starts[b];
    }
    let mut cursor = starts.clone();
    let mut order = vec![0usize; starts[num_blocks]];
    for (out_idx, pos) in positions.iter().enumerate() {
        if let Some(pos) = pos {
            let b = pos / block_size;
            order[cursor[b]] = out_idx;
            cursor[b] += 1;
        }
    }

    let mut out = vec![0u8; indices.len()];
    let mut block_out = Vec::new();
    ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
        data.with_view(|view| {
            let mut gather = BlockGather::new(data, view, &mut scratch.decoder);
            for b in 0..num_blocks {
                let hits = &order[starts[b]..starts[b + 1]];
                if hits.is_empty() {
                    continue;
                }
                block_out.clear();
                gather.gather_block(
                    hits.iter()
                        .map(|&o| positions[o].unwrap_or_default() - offset),
                    &mut block_out,
                )?;
                for (&o, &v) in hits.iter().zip(&block_out) {
                    out[o] = v;
                }
            }
            Ok(())
        })
    })?;
    Ok(out)
}

impl CompareKernel for Pivco {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = lhs.data();
        if !data.is_on_host() {
            return Ok(None);
        }
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        let (value, is_bool) = if matches!(lhs.dtype(), DType::Bool(_)) {
            let Some(b) = constant.as_bool_opt().and_then(|s| s.value()) else {
                return Ok(None);
            };
            (u8::from(b), true)
        } else {
            let Some(prim) = constant.as_primitive_opt() else {
                return Ok(None);
            };
            if prim.ptype() != PType::U8 {
                return Ok(None);
            }
            // The adaptor answers a null constant before dispatching.
            let Some(v) = prim.typed_value::<u8>() else {
                return Ok(None);
            };
            (v, false)
        };
        let pred = match operator {
            CompareOperator::Eq => BytePredicate::Eq(value),
            CompareOperator::NotEq => BytePredicate::NotEq(value),
            CompareOperator::Lt => BytePredicate::Lt(value),
            CompareOperator::Lte => BytePredicate::Lte(value),
            CompareOperator::Gt => BytePredicate::Gt(value),
            CompareOperator::Gte => BytePredicate::Gte(value),
        };
        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        let validity = Self::validity(lhs)?;

        // A comparison every value answers the same way needs no decoding.
        let max_val = if is_bool { 1 } else { u8::MAX };
        let constant_answer = match pred {
            BytePredicate::Lt(0) => Some(false),
            BytePredicate::Gt(v) if v >= max_val => Some(false),
            BytePredicate::Gte(0) => Some(true),
            BytePredicate::Lte(v) if v >= max_val => Some(true),
            _ => None,
        };
        if let Some(answer) = constant_answer {
            return constant_bool_preserving_validity(lhs.len(), validity, answer, nullability)
                .map(Some);
        }
        // For boolean `{0, 1}`, ordering against 0/1 reduces to Eq/NotEq (works even on non-OP trees).
        let pred = if is_bool {
            match (operator, value) {
                (CompareOperator::Gt, 0) | (CompareOperator::Gte, 1) => BytePredicate::Eq(1),
                (CompareOperator::Lt, 1) | (CompareOperator::Lte, 0) => BytePredicate::Eq(0),
                _ => pred,
            }
        } else {
            pred
        };

        let Some(bits) = data.evaluate_predicate(lhs.len(), pred)? else {
            return Ok(None);
        };
        Ok(Some(
            BoolArray::new(bits, validity.union_nullability(nullability)).into_array(),
        ))
    }
}

fn constant_bool_preserving_validity(
    len: usize,
    validity: Validity,
    value: bool,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    Ok(match validity.union_nullability(nullability) {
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

impl BetweenKernel for Pivco {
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
        let (Some(lo_scalar), Some(hi_scalar)) = (lower.as_constant(), upper.as_constant()) else {
            return Ok(None);
        };
        let (Some(lo_prim), Some(hi_prim)) =
            (lo_scalar.as_primitive_opt(), hi_scalar.as_primitive_opt())
        else {
            return Ok(None);
        };
        if lo_prim.ptype() != PType::U8 || hi_prim.ptype() != PType::U8 {
            return Ok(None);
        }
        let (Some(lo_raw), Some(hi_raw)) =
            (lo_prim.typed_value::<u8>(), hi_prim.typed_value::<u8>())
        else {
            return Ok(None);
        };

        let nullability =
            array.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability();
        let validity = Self::validity(array)?;

        let lo = match options.lower_strict {
            StrictComparison::NonStrict => Some(lo_raw),
            StrictComparison::Strict => lo_raw.checked_add(1),
        };
        let hi = match options.upper_strict {
            StrictComparison::NonStrict => Some(hi_raw),
            StrictComparison::Strict => hi_raw.checked_sub(1),
        };

        let (Some(lo), Some(hi)) = (lo, hi) else {
            return constant_bool_preserving_validity(array.len(), validity, false, nullability)
                .map(Some);
        };
        if lo > hi {
            return constant_bool_preserving_validity(array.len(), validity, false, nullability)
                .map(Some);
        }
        if lo == 0 && hi == u8::MAX {
            return constant_bool_preserving_validity(array.len(), validity, true, nullability)
                .map(Some);
        }

        let bits = if lo == hi {
            data.evaluate_predicate(array.len(), BytePredicate::Eq(lo))?
        } else if lo == 0 {
            data.evaluate_predicate(array.len(), BytePredicate::Lte(hi))?
        } else if hi == u8::MAX {
            data.evaluate_predicate(array.len(), BytePredicate::Gte(lo))?
        } else {
            let Some(ge) = data.evaluate_predicate(array.len(), BytePredicate::Gte(lo))? else {
                return Ok(None);
            };
            let Some(le) = data.evaluate_predicate(array.len(), BytePredicate::Lte(hi))? else {
                return Ok(None);
            };
            Some(&ge & &le)
        };
        let Some(bits) = bits else {
            return Ok(None);
        };
        Ok(Some(
            BoolArray::new(bits, validity.union_nullability(nullability)).into_array(),
        ))
    }
}

impl CastReduce for Pivco {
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

impl CastKernel for Pivco {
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
        if matches!(array.dtype(), DType::Bool(_)) {
            return Ok(None);
        }
        let DType::Primitive(tgt, tgt_nullability) = *dtype else {
            return Ok(None);
        };
        // Every `u8` fits losslessly in all wider integer and float types.
        if !matches!(
            tgt,
            PType::U16
                | PType::U32
                | PType::U64
                | PType::I16
                | PType::I32
                | PType::I64
                | PType::F32
                | PType::F64
        ) {
            return Ok(None);
        }
        let validity =
            Self::validity(array)?.cast_nullability(tgt_nullability, array.len(), ctx)?;
        let data = array.data();
        let len = array.len();
        let decoded = match tgt {
            PType::U16 => data.decompress_mapped::<u16>(len, validity, ctx, u16::from)?,
            PType::U32 => data.decompress_mapped::<u32>(len, validity, ctx, u32::from)?,
            PType::U64 => data.decompress_mapped::<u64>(len, validity, ctx, u64::from)?,
            PType::I16 => data.decompress_mapped::<i16>(len, validity, ctx, i16::from)?,
            PType::I32 => data.decompress_mapped::<i32>(len, validity, ctx, i32::from)?,
            PType::I64 => data.decompress_mapped::<i64>(len, validity, ctx, i64::from)?,
            PType::F32 => data.decompress_mapped::<f32>(len, validity, ctx, f32::from)?,
            PType::F64 => data.decompress_mapped::<f64>(len, validity, ctx, f64::from)?,
            _ => unreachable!(),
        };
        Ok(Some(decoded.into_array()))
    }
}
