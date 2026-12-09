// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compute kernels for [`PivcoString`]: slicing narrows the `offsets` child alone, and sparse
//! filters and takes, string equality and byte length read only the bytes they need.

use std::ops::Range;
use std::sync::Arc;

use num_traits::AsPrimitive;
use pivco::ByteDecoder;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_functions::byte_length::ByteLengthKernel;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use super::PivcoString;
use super::PivcoStringArrayExt;
use super::PivcoStringArraySlotsExt;
use super::row_ranges;
use super::validate_utf8_rows;
use super::widen_offsets;
use crate::PivcoBytes;
use crate::array::map_pivco_err;

/// A filter keeping more than one row in this many decodes the whole array instead.
const FILTER_FULL_DECODE_RATIO: usize = 2;

/// A take of more than one row in this many decodes the whole array instead.
const TAKE_FULL_DECODE_RATIO: usize = 4;

impl SliceReduce for PivcoString {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let offsets = array.offsets().slice(range.start..range.end + 1)?;
        let validity = array.pivco_string_validity().slice(range)?;
        Ok(Some(
            PivcoString::try_new(
                array.dtype().clone(),
                array.bytes().clone(),
                offsets,
                validity,
            )?
            .into_array(),
        ))
    }
}

/// A cast that only changes nullability keeps the children.
impl CastReduce for PivcoString {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }
        let Some(validity) = array
            .pivco_string_validity()
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        Ok(Some(
            PivcoString::try_new(
                dtype.clone(),
                array.bytes().clone(),
                array.offsets().clone(),
                validity,
            )?
            .into_array(),
        ))
    }
}

/// Byte lengths are the differences of the `offsets` child, so nothing is decoded.
impl ByteLengthKernel for PivcoString {
    fn byte_length(
        array: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let offsets = widen_offsets(array.offsets(), array.bytes().len(), ctx)?;
        let lengths: Buffer<u64> = row_ranges(&offsets).map(|r| r.len() as u64).collect();
        Ok(Some(
            PrimitiveArray::new(lengths, array.pivco_string_validity()).into_array(),
        ))
    }
}

impl FilterKernel for PivcoString {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let AllOr::Some(indices) = mask.indices() else {
            return Ok(None);
        };
        if indices.len().saturating_mul(FILTER_FULL_DECODE_RATIO) > array.len() {
            return Ok(None);
        }
        let validity = array.pivco_string_validity().filter(mask)?;
        gather(
            array,
            indices.iter().map(|&i| Some(i)),
            array.dtype().clone(),
            validity,
            ctx,
        )
        .map(Some)
    }
}

impl TakeExecute for PivcoString {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if indices.len().saturating_mul(TAKE_FULL_DECODE_RATIO) > array.len() {
            return Ok(None);
        }
        let idx = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let valid = idx.validity()?.execute_mask(idx.len(), ctx)?;
        let len = array.len();
        let rows: Vec<Option<usize>> = match_each_integer_ptype!(idx.ptype(), |P| {
            idx.as_slice::<P>()
                .iter()
                .enumerate()
                .map(|(i, &index)| {
                    if !valid.value(i) {
                        return Ok(None);
                    }
                    let index: i128 = index.as_();
                    match usize::try_from(index) {
                        Ok(row) if row < len => Ok(Some(row)),
                        _ => vortex_bail!("Take index {index} out of bounds for length {len}"),
                    }
                })
                .collect::<VortexResult<_>>()?
        });
        let dtype = array
            .dtype()
            .clone()
            .union_nullability(indices.dtype().nullability());
        let validity = array.pivco_string_validity().take(indices)?;
        gather(array, rows.into_iter(), dtype, validity, ctx).map(Some)
    }
}

/// `==` and `!=` against a constant decode only the rows of the constant's length.
impl CompareKernel for PivcoString {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let negated = match operator {
            CompareOperator::Eq => false,
            CompareOperator::NotEq => true,
            _ => return Ok(None),
        };
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        if !lhs.dtype().eq_ignore_nullability(constant.dtype()) {
            return Ok(None);
        }
        let needle = match constant.dtype() {
            DType::Utf8(_) => constant.as_utf8().value().map(|v| v.as_bytes().to_vec()),
            DType::Binary(_) => constant.as_binary().value().map(|v| v.as_slice().to_vec()),
            _ => None,
        };
        let Some(needle) = needle else {
            return Ok(None);
        };
        let offsets = widen_offsets(lhs.offsets(), lhs.bytes().len(), ctx)?;
        let equal = with_reader(lhs.bytes(), ctx, |read| {
            let mut row = Vec::with_capacity(needle.len());
            row_ranges(&offsets)
                .map(|range| {
                    let matches = range.len() == needle.len() && {
                        row.clear();
                        read(range, &mut row)?;
                        row == needle
                    };
                    Ok(matches != negated)
                })
                .collect::<VortexResult<Vec<bool>>>()
        })?;
        let validity = lhs
            .pivco_string_validity()
            .union_nullability(constant.dtype().nullability());
        Ok(Some(
            BoolArray::new(BitBuffer::from_iter(equal), validity).into_array(),
        ))
    }
}

/// Decodes the given rows, or a null row for `None`, into a `VarBinViewArray`. Every row must be
/// below `array.len()`.
fn gather(
    array: ArrayView<'_, PivcoString>,
    rows: impl ExactSizeIterator<Item = Option<usize>>,
    dtype: DType,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = widen_offsets(array.offsets(), array.bytes().len(), ctx)?;
    let rows: Vec<Option<usize>> = rows.collect();
    let n = rows.len();
    // Read the rows in byte order, so the reader decodes each block at most once however the
    // requested rows jump between blocks, then lay them out in the requested order.
    let mut by_start: Vec<usize> = (0..n).filter(|&i| rows[i].is_some()).collect();
    by_start.sort_by_key(|&i| rows[i].map(|row| (offsets[row], row)));
    let (scratch, spans) = with_reader(array.bytes(), ctx, |read| {
        let mut scratch = Vec::new();
        let mut spans = vec![0..0; n];
        // Sorting puts repeats of a row next to each other: read each distinct row once and
        // reuse its span, since a re-read would restart at the row's first block.
        let mut last: Option<(usize, Range<usize>)> = None;
        for &i in &by_start {
            if let Some(row) = rows[i] {
                let span = match &last {
                    Some((prev, span)) if *prev == row => span.clone(),
                    _ => {
                        let start = scratch.len();
                        read(offsets[row]..offsets[row + 1], &mut scratch)?;
                        start..scratch.len()
                    }
                };
                spans[i] = span.clone();
                last = Some((row, span));
            }
        }
        Ok((scratch, spans))
    })?;
    let mask = validity.execute_mask(n, ctx)?;
    if dtype.is_utf8() {
        validate_utf8_rows(&scratch, n, |i| spans[i].clone(), &mask)?;
    }
    if scratch.len() <= u32::MAX as usize {
        let mut views = BufferMut::<BinaryView>::with_capacity_in(n, ctx.allocator().clone());
        let mut has_outlined = false;
        for (i, span) in spans.into_iter().enumerate() {
            if mask.value(i) {
                let slice = &scratch[span.clone()];
                has_outlined |= slice.len() > BinaryView::MAX_INLINED_SIZE;
                views.push(BinaryView::make_view(
                    slice,
                    0,
                    u32::try_from(span.start).unwrap_or(0),
                ));
            } else {
                views.push(BinaryView::empty_view());
            }
        }
        let buffers: Arc<[ByteBuffer]> = if has_outlined {
            Arc::from([ByteBuffer::from(scratch)])
        } else {
            Arc::from([])
        };
        let out_validity = Validity::from_mask(mask, dtype.nullability());
        // SAFETY: Every valid view either inlines `<= 12` bytes or points to a valid slice in
        // `buffers[0]`, null views are `BinaryView::empty_view()`, `out_validity` matches `mask`,
        // and every valid `Utf8` row was checked by `validate_utf8_rows` above.
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(views.freeze(), buffers, dtype, out_validity)
        }
        .into_array());
    }
    let mut bytes = Vec::with_capacity(scratch.len());
    let mut ends = Vec::with_capacity(n + 1);
    ends.push(0u64);
    for span in spans {
        bytes.extend_from_slice(&scratch[span]);
        ends.push(bytes.len() as u64);
    }
    let mut builder = VarBinViewBuilder::with_capacity_in(dtype, n, ctx.allocator().clone());
    builder.append_buffer_with_offsets(ByteBuffer::from(bytes), &ends, &mask);
    Ok(builder.finish_into_varbinview().into_array())
}

/// Appends a byte range of the bytes child to a buffer.
type ReadFn<'r> = dyn FnMut(Range<usize>, &mut Vec<u8>) -> VortexResult<()> + 'r;

/// Runs `f` with a reader of byte ranges of `bytes`.
///
/// Over a [`PivcoBytes`] child the reader decodes each block it touches, keeping the last one, so
/// reads in increasing order decode every block at most once. Any other child is decoded whole.
fn with_reader<R>(
    bytes: &ArrayRef,
    ctx: &mut ExecutionCtx,
    f: impl FnOnce(&mut ReadFn<'_>) -> VortexResult<R>,
) -> VortexResult<R> {
    let Some(pivco) = bytes.as_opt::<PivcoBytes>() else {
        let all = bytes.clone().execute::<PrimitiveArray>(ctx)?;
        let all = all.as_slice::<u8>();
        return f(&mut |range: Range<usize>, out: &mut Vec<u8>| {
            let slice = all
                .get(range.clone())
                .ok_or_else(|| vortex_err!("PivcoString byte range {range:?} out of bounds"))?;
            out.extend_from_slice(slice);
            Ok(())
        });
    };
    let data = pivco.data();
    let len = pivco.len();
    data.with_view(|view| {
        let mut decoder = ByteDecoder::for_tree(data.tree(), data.block_size());
        let block_size = view.block_size();
        let offset = data.offset();
        let mut cached: Option<usize> = None;
        let mut block = Vec::new();
        f(&mut |range: Range<usize>, out: &mut Vec<u8>| {
            if range.start > range.end || range.end > len {
                vortex_bail!("PivcoString byte range {range:?} out of bounds for {len} bytes");
            }
            let (mut pos, end) = (range.start + offset, range.end + offset);
            while pos < end {
                let b = pos / block_size;
                if cached != Some(b) {
                    cached = None;
                    let decoded = if view.block_is_raw(b) {
                        view.block_payload(b)
                    } else {
                        decoder
                            .decode_block_slice(
                                view.block_tree(b),
                                view.block_payload(b),
                                view.block_len(b),
                            )
                            .map_err(map_pivco_err)?
                    };
                    block.clear();
                    block.extend_from_slice(decoded);
                    cached = Some(b);
                }
                let base = b * block_size;
                let stop = end.min(base + block.len());
                out.extend_from_slice(&block[pos - base..stop - base]);
                pos = stop;
            }
            Ok(())
        })
    })
}
