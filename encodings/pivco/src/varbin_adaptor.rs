// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-backed [`VarBinAdaptor`] encoding and sparse `Filter`, `Take`, and `Compare` parent
//! kernels when `VarBinAdaptor::bytes` is a [`Pivco`] array.

use std::ops::Range;
use std::sync::Arc;

use num_traits::AsPrimitive;
use pivco::ByteDecoder;
use pivco::ByteOptions;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinAdaptor;
use vortex_array::arrays::VarBinAdaptorArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::dict::DictSlots;
use vortex_array::arrays::filter::FilterSlots;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::varbin_adaptor::VarBinAdaptorArrayExt;
use vortex_array::arrays::varbin_adaptor::VarBinAdaptorArraySlotsExt;
use vortex_array::arrays::varbin_adaptor::row_ranges;
use vortex_array::arrays::varbin_adaptor::validate_utf8_rows;
use vortex_array::arrays::varbin_adaptor::widen_offsets;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::match_each_integer_ptype;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_session::VortexSession;

use crate::Pivco;
use crate::array::map_pivco_err;

/// A filter keeping more than one row in this many decodes the whole array instead.
const FILTER_FULL_DECODE_RATIO: usize = 8;

/// A take reading more than one row in this many decodes the whole array instead.
const TAKE_FULL_DECODE_RATIO: usize = 8;

/// Encodes a `Utf8` or `Binary` [`VarBinViewArray`] into a [`VarBinAdaptorArray`] whose `bytes`
/// child is coded with [`Pivco`].
pub fn encode_varbin_adaptor(
    array: &VarBinViewArray,
    opts: ByteOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<VarBinAdaptorArray> {
    let (bytes, offsets, validity) = VarBinAdaptor::flatten_varbin_view(array, ctx)?;
    let bytes = Pivco::encode_with_options(bytes.as_view(), opts, ctx)?;
    VarBinAdaptor::try_new(
        array.dtype().clone(),
        bytes.into_array(),
        offsets.into_array(),
        validity,
    )
}

pub(crate) fn register_kernels(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Filter.id(), VarBinAdaptor, PivcoVarBinFilterKernel);
    kernels.register_execute_parent_kernel(Dict.id(), VarBinAdaptor, PivcoVarBinTakeKernel);
    kernels.register_execute_parent_kernel(Compare.id(), VarBinAdaptor, PivcoVarBinCompareKernel);
}

#[derive(Clone, Copy, Debug)]
struct PivcoVarBinFilterKernel;

impl ExecuteParentKernel<VarBinAdaptor> for PivcoVarBinFilterKernel {
    type Parent = Filter;

    fn execute_parent(
        &self,
        array: ArrayView<'_, VarBinAdaptor>,
        parent: ArrayView<'_, Filter>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != FilterSlots::CHILD || array.bytes().as_opt::<Pivco>().is_none() {
            return Ok(None);
        }
        let mask = parent.filter_mask();
        let AllOr::Some(indices) = mask.indices() else {
            return Ok(None);
        };
        if indices.len().saturating_mul(FILTER_FULL_DECODE_RATIO) > array.len() {
            return Ok(None);
        }
        let validity = array.varbin_adaptor_validity().filter(mask)?;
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

#[derive(Clone, Copy, Debug)]
struct PivcoVarBinTakeKernel;

impl ExecuteParentKernel<VarBinAdaptor> for PivcoVarBinTakeKernel {
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, VarBinAdaptor>,
        parent: ArrayView<'_, Dict>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != DictSlots::VALUES || array.bytes().as_opt::<Pivco>().is_none() {
            return Ok(None);
        }
        let indices = parent.codes();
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
        let validity = array.varbin_adaptor_validity().take(indices)?;
        gather(array, rows.into_iter(), dtype, validity, ctx).map(Some)
    }
}

#[derive(Clone, Copy, Debug)]
struct PivcoVarBinCompareKernel;

impl ExecuteParentKernel<VarBinAdaptor> for PivcoVarBinCompareKernel {
    type Parent = ExactScalarFn<Compare>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, VarBinAdaptor>,
        parent: ScalarFnArrayView<'_, Compare>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || array.bytes().as_opt::<Pivco>().is_none() {
            return Ok(None);
        }
        let negated = match parent.options.operator() {
            CompareOperator::Eq => false,
            CompareOperator::NotEq => true,
            _ => return Ok(None),
        };
        let Some(rhs) = parent.nth_child(1) else {
            return Ok(None);
        };
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        if constant.is_null() {
            return Ok(None);
        }
        let target: &[u8] = match array.dtype() {
            DType::Utf8(_) => constant
                .as_utf8_opt()
                .and_then(|s| s.value())
                .ok_or_else(|| vortex_err!("Expected Utf8 constant, got {}", constant.dtype()))?
                .as_bytes(),
            DType::Binary(_) => constant
                .as_binary_opt()
                .and_then(|s| s.value())
                .ok_or_else(|| vortex_err!("Expected Binary constant, got {}", constant.dtype()))?
                .as_slice(),
            _ => return Ok(None),
        };
        let offsets = widen_offsets(array.offsets(), array.bytes().len(), ctx)?;
        let mask = array
            .varbin_adaptor_validity()
            .execute_mask(array.len(), ctx)?;
        let mut bits = vec![negated; array.len()];
        with_reader(array.bytes(), ctx, |read| {
            let mut scratch = Vec::new();
            for (i, range) in row_ranges(&offsets).enumerate() {
                if !mask.value(i) || range.len() != target.len() {
                    continue;
                }
                scratch.clear();
                read(range, &mut scratch)?;
                bits[i] = (scratch.as_slice() == target) ^ negated;
            }
            Ok(())
        })?;
        let validity = array
            .varbin_adaptor_validity()
            .union_nullability(rhs.dtype().nullability());
        Ok(Some(
            BoolArray::new(BitBuffer::from_iter(bits), validity).into_array(),
        ))
    }
}

/// Decodes the rows selected by `rows` into a `VarBinViewArray`, reading each touched block once.
fn gather(
    array: ArrayView<'_, VarBinAdaptor>,
    rows: impl Iterator<Item = Option<usize>>,
    dtype: DType,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = widen_offsets(array.offsets(), array.bytes().len(), ctx)?;
    let rows: Vec<Option<usize>> = rows.collect();
    let n = rows.len();
    let mut by_start: Vec<usize> = (0..n).filter(|&i| rows[i].is_some()).collect();
    by_start.sort_by_key(|&i| rows[i].map(|row| (offsets[row], row)));
    let (scratch, spans) = with_reader(array.bytes(), ctx, |read| {
        let mut scratch = Vec::new();
        let mut spans = vec![0..0; n];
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

type ReadFn<'r> = dyn FnMut(Range<usize>, &mut Vec<u8>) -> VortexResult<()> + 'r;

fn with_reader<R>(
    bytes: &ArrayRef,
    ctx: &mut ExecutionCtx,
    f: impl FnOnce(&mut ReadFn<'_>) -> VortexResult<R>,
) -> VortexResult<R> {
    let Some(pivco) = bytes.as_opt::<Pivco>() else {
        let prim = bytes.clone().execute::<PrimitiveArray>(ctx)?;
        let raw = prim.as_slice::<u8>();
        return f(&mut |range: Range<usize>, out: &mut Vec<u8>| {
            let slice = raw.get(range.clone()).ok_or_else(|| {
                vortex_err!(
                    "VarBinAdaptor byte range {range:?} out of bounds for {} bytes",
                    raw.len()
                )
            })?;
            out.extend_from_slice(slice);
            Ok(())
        });
    };
    let data = pivco.data();
    let len = bytes.len();
    data.with_view(|view| {
        let mut decoder = ByteDecoder::new();
        let block_size = data.block_size();
        let offset = data.offset();
        let mut cached: Option<usize> = None;
        let mut block = Vec::new();
        f(&mut |range: Range<usize>, out: &mut Vec<u8>| {
            if range.start > range.end || range.end > len {
                vortex_bail!("VarBinAdaptor byte range {range:?} out of bounds for {len} bytes");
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
