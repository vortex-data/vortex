// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::GenericByteViewArray;
use arrow_array::types::ByteViewType;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ArrowExportOptions;
use crate::CompactBuffers;
use crate::dtype::from_arrow_data_type;
use crate::executor::fused_dict::flatten_non_empty_leaves;
use crate::executor::fused_dict::gather_map_unchecked;
use crate::executor::fused_dict::gather_unchecked;
use crate::executor::fused_dict::is_host_all_valid_int_codes;
use crate::executor::fused_dict::is_trivially_all_valid;
use crate::executor::fused_dict::validate_dict_codes;
use crate::null_buffer::to_null_buffer;

/// Convert a canonical VarBinViewArray directly to Arrow.
pub fn canonical_varbinview_to_arrow<T: ByteViewType>(
    array: &VarBinViewArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let views = Buffer::<u128>::from_byte_buffer(array.views_handle().as_host().clone())
        .into_arrow_scalar_buffer();
    let buffers: Vec<_> = array
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().clone().into_arrow_buffer())
        .collect();
    let nulls = to_null_buffer(
        array
            .as_ref()
            .validity()?
            .execute_mask(array.as_ref().len(), ctx)?,
    );

    // SAFETY: our own VarBinView array is considered safe.
    Ok(Arc::new(unsafe {
        GenericByteViewArray::<T>::new_unchecked(views, buffers.into(), nulls)
    }))
}

pub fn execute_varbinview_to_arrow<T: ByteViewType>(
    array: &VarBinViewArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let compacted = array.compact_buffers(ctx)?;
    canonical_varbinview_to_arrow::<T>(&compacted, ctx)
}

pub(super) fn to_arrow_byte_view<T: ByteViewType>(
    array: ArrayRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    // First we cast the array into the desired ByteView type.
    // We do this in case the vortex array is Utf8, and we want Binary or vice versa. By casting
    // first, we may push this down through the Vortex array tree. Preserve source nullability
    // because Arrow exports validity separately.
    let dtype = from_arrow_data_type(&T::DATA_TYPE, array.dtype().nullability())?;

    if !options.get_or_default::<CompactBuffers>().0
        && *array.dtype() == dtype
        && (array.is::<Dict>() || array.is::<Chunked>())
        && let Some(exported) = try_fused_byte_view_to_arrow::<T>(&array, ctx)?
    {
        return Ok(exported);
    }

    let array = array.cast(dtype)?;

    let array = array.execute::<ArrayRef>(ctx)?;
    let varbinview = array.execute::<VarBinViewArray>(ctx)?;
    if options.get_or_default::<CompactBuffers>().0 {
        execute_varbinview_to_arrow::<T>(&varbinview, ctx)
    } else {
        canonical_varbinview_to_arrow::<T>(&varbinview, ctx)
    }
}

enum ByteViewLeaf {
    Plain(VarBinViewArray),
    Dict {
        codes: PrimitiveArray,
        values: VarBinViewArray,
    },
}

fn is_host_all_valid_varbinview(
    vbv: vortex_array::ArrayView<'_, VarBinView>,
) -> VortexResult<bool> {
    Ok(vbv.views_handle().is_on_host()
        && vbv.data_buffers().iter().all(|b| b.is_on_host())
        && is_trivially_all_valid(vbv.array())?)
}

#[inline]
fn remap_view(view: BinaryView, buf_offset: u32) -> BinaryView {
    if view.is_inlined() {
        view
    } else {
        let r = view.as_view();
        BinaryView::new_ref(r.size, r.prefix, r.buffer_index + buf_offset, r.offset)
    }
}

fn append_remapped_views(views: &[BinaryView], buf_offset: u32, out: &mut BufferMut<BinaryView>) {
    out.reserve(views.len());
    let spare = out.spare_capacity_mut();
    for (dst, &view) in spare.iter_mut().zip(views) {
        dst.write(remap_view(view, buf_offset));
    }
    // SAFETY: the loop initialized `views.len()` elements in `spare`.
    unsafe { out.set_len(out.len() + views.len()) };
}

fn try_fused_byte_view_to_arrow<T: ByteViewType>(
    array: &ArrayRef,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    let leaves = flatten_non_empty_leaves(array);
    let mut parsed = Vec::with_capacity(leaves.len());

    for leaf in leaves {
        if let Some(vbv) = leaf.as_opt::<VarBinView>() {
            if !is_host_all_valid_varbinview(vbv)? {
                return Ok(None);
            }
            parsed.push(ByteViewLeaf::Plain(vbv.into_owned()));
        } else if let Some(dict) = leaf.as_opt::<Dict>() {
            let Some(codes) = dict.codes().as_opt::<Primitive>() else {
                return Ok(None);
            };
            let Some(values) = dict.values().as_opt::<VarBinView>() else {
                return Ok(None);
            };
            if !is_host_all_valid_int_codes(codes)? || !is_host_all_valid_varbinview(values)? {
                return Ok(None);
            }
            parsed.push(ByteViewLeaf::Dict {
                codes: codes.into_owned(),
                values: values.into_owned(),
            });
        } else {
            return Ok(None);
        }
    }

    let mut out_views = ctx.allocator().with_capacity::<BinaryView>(array.len());
    let mut arrow_buffers: Vec<arrow_buffer::Buffer> = Vec::new();
    let mut buffer_spans: Vec<(*const u8, usize)> = Vec::new();

    for leaf in parsed {
        let part_bufs = match &leaf {
            ByteViewLeaf::Plain(vbv) => vbv.data_buffers(),
            ByteViewLeaf::Dict { values, .. } => values.data_buffers(),
        };

        let part_bufs_empty = part_bufs.is_empty();
        let buf_offset: u32 = if part_bufs_empty {
            0
        } else {
            let existing = buffer_spans.windows(part_bufs.len()).position(|window| {
                window.iter().zip(part_bufs.iter()).all(|(&(ptr, len), b)| {
                    let host = b.as_host();
                    ptr == host.as_ptr() && len == host.len()
                })
            });
            if let Some(pos) = existing {
                u32::try_from(pos)?
            } else {
                let offset = u32::try_from(arrow_buffers.len())?;
                // Ensure the highest buffer index in this chunk fits in `u32`.
                arrow_buffers
                    .len()
                    .checked_add(part_bufs.len())
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| vortex_err!("Too many byte view data buffers"))?;
                for buf in part_bufs.iter() {
                    let host = buf.as_host();
                    buffer_spans.push((host.as_ptr(), host.len()));
                    arrow_buffers.push(host.clone().into_arrow_buffer());
                }
                offset
            }
        };

        match leaf {
            ByteViewLeaf::Plain(vbv) => {
                let views = vbv.views();
                if buf_offset == 0 || part_bufs_empty {
                    out_views.extend_from_slice(views);
                } else {
                    append_remapped_views(views, buf_offset, &mut out_views);
                }
            }
            ByteViewLeaf::Dict { codes, values } => {
                let dict_views = values.views();
                validate_dict_codes(&codes, dict_views.len())?;

                if buf_offset == 0 || part_bufs_empty {
                    match_each_integer_ptype!(codes.ptype(), |C| {
                        // SAFETY: `validate_dict_codes` verified every code is in `0..dict_views.len()`.
                        unsafe {
                            gather_unchecked(codes.as_slice::<C>(), dict_views, &mut out_views);
                        }
                    });
                } else if dict_views.len() < codes.len() {
                    let mut remapped = ctx
                        .allocator()
                        .with_capacity::<BinaryView>(dict_views.len());
                    append_remapped_views(dict_views, buf_offset, &mut remapped);
                    let remapped = remapped.freeze();

                    match_each_integer_ptype!(codes.ptype(), |C| {
                        // SAFETY: `validate_dict_codes` verified every code is in `0..remapped.len()`.
                        unsafe {
                            gather_unchecked(
                                codes.as_slice::<C>(),
                                remapped.as_slice(),
                                &mut out_views,
                            );
                        }
                    });
                } else {
                    match_each_integer_ptype!(codes.ptype(), |C| {
                        // SAFETY: `validate_dict_codes` verified every code is in `0..dict_views.len()`.
                        unsafe {
                            gather_map_unchecked(
                                codes.as_slice::<C>(),
                                dict_views,
                                &mut out_views,
                                |v| remap_view(v, buf_offset),
                            );
                        }
                    });
                }
            }
        }
    }

    let views = Buffer::<u128>::from_byte_buffer(out_views.freeze().into_byte_buffer())
        .into_arrow_scalar_buffer();

    // SAFETY: Every input leaf is a valid, all-valid `VarBinViewArray` matching `T::DATA_TYPE`
    // (UTF-8 for `StringViewType`, arbitrary bytes for `BinaryViewType`). Every non-inlined view's
    // `buffer_index` was shifted by the exact offset of its leaf's contiguous `data_buffers` slice
    // in `arrow_buffers`, and every dictionary code was validated to be in bounds.
    Ok(Some(Arc::new(unsafe {
        GenericByteViewArray::<T>::new_unchecked(views, arrow_buffers.into(), None)
    })))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use arrow_array::types::StringViewType;
    use vortex_array::VortexSessionExecute;
    use vortex_session::VortexSession;

    use super::*;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn empty_views_are_aligned() -> VortexResult<()> {
        let array = VarBinViewArray::from_iter_str(std::iter::empty::<&str>());
        let mut ctx = SESSION.create_execution_ctx();

        let arrow = canonical_varbinview_to_arrow::<StringViewType>(&array, &mut ctx)?;

        assert!(arrow.is_empty());
        Ok(())
    }
}
