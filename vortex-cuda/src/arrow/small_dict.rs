// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded host dictionary preparation and Arrow string expansion without size readbacks.

use std::sync::Arc;

use futures::future::BoxFuture;
use num_traits::ToPrimitive;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBin;
use vortex::array::arrays::VarBinView;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::buffer::DeviceBuffer;
use vortex::array::match_each_integer_ptype;
use vortex::buffer::Buffer;
use vortex::dtype::NativePType;
use vortex::encodings::fsst::FSST;
use vortex::encodings::fsst::FSSTArraySlotsExt;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::PushKernelArg;

use super::ArrowArray;
use super::SyncEvent;
use super::canonical::count_arrow_validity_nulls;
use super::canonical::export_dict_binary_mask;
use super::canonical::export_varbin_buffers;
use super::i32_offset_overflow;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
use crate::prefix_scan::exclusive_sum_i32;

const MAX_ENTRIES: usize = 4096;
const MAX_BYTES: usize = 64 * 1024;
const MAX_CACHED: usize = 8;

pub(crate) struct HostDictionary {
    pub(crate) values: VarBinViewArray,
    pub(crate) width: Option<usize>,
    pub(crate) max_width: usize,
    // Each entry has one validity byte followed by exactly width payload bytes.
    packed: Vec<u8>,
    variable: Vec<u8>,
    nullable: bool,
}

fn download(array: ArrayRef) -> BoxFuture<'static, VortexResult<ArrayRef>> {
    Box::pin(async move {
        if array.is_host() {
            return Ok(array);
        }
        let mut slots = Vec::with_capacity(array.slots().len());
        for child in array.slots() {
            slots.push(match child {
                Some(child) => Some(download(child.clone()).await?),
                None => None,
            });
        }
        let mut buffers = Vec::with_capacity(array.nbuffers());
        for buffer in array.buffer_handles() {
            buffers.push(BufferHandle::new_host(buffer.try_to_host()?.await?));
        }
        // SAFETY: Identical buffers/children with host placement; metadata is unchanged.
        unsafe { array.with_slots(slots.into())?.with_buffers(buffers) }
    })
}

pub(crate) async fn host_dictionary(
    source: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Option<Arc<HostDictionary>>> {
    if source.len() > MAX_ENTRIES {
        return Ok(None);
    }
    if let Some(dictionary) = ctx
        .fused_binary_dictionaries
        .iter()
        .find(|dictionary| ArrayRef::ptr_eq(&dictionary.values.clone().into_array(), &source))
    {
        return Ok(Some(Arc::clone(dictionary)));
    }
    if let Some((_, dictionary)) =
        ctx.small_binary_dictionaries
            .iter()
            .find(|(array, dictionary)| {
                ArrayRef::ptr_eq(array, &source)
                    || ArrayRef::ptr_eq(&dictionary.values.clone().into_array(), &source)
            })
    {
        return Ok(Some(Arc::clone(dictionary)));
    }
    let encoded_bytes = source
        .depth_first_traversal()
        .try_fold(0usize, |sum, array| {
            array
                .buffer_handles()
                .iter()
                .try_fold(sum, |sum, buffer| sum.checked_add(buffer.len()))
        });
    if encoded_bytes.is_none_or(|bytes| bytes > MAX_BYTES) {
        return Ok(None);
    }
    // Bound CPU work and allocation before decoding. Other encodings keep the GPU path.
    if !source.is::<FSST>() && !source.is::<VarBinView>() && !source.is::<VarBin>() {
        return Ok(None);
    }
    let host = download(source.clone()).await?;
    if let Some(fsst) = host.as_opt::<FSST>() {
        let lengths = fsst
            .uncompressed_lengths()
            .clone()
            .execute::<PrimitiveArray>(ctx.execution_ctx())?;
        let total = match_each_integer_ptype!(lengths.ptype(), |P| {
            lengths
                .as_slice::<P>()
                .iter()
                .try_fold(0usize, |sum, &length| sum.checked_add(length.to_usize()?))
        });
        if total.is_none_or(|total| total > MAX_BYTES) {
            return Ok(None);
        }
    }
    let values = host.execute::<VarBinViewArray>(ctx.execution_ctx())?;
    let valid = values
        .validity()?
        .execute_mask(values.len(), ctx.execution_ctx())?;
    let buffers = values
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().as_ref())
        .collect::<Vec<_>>();
    let mut width = None;
    let mut fixed = true;
    let mut nullable = false;
    let mut max_width = 0;
    let mut logical_bytes = 0usize;
    for (index, view) in values.views().iter().enumerate() {
        if !valid.value(index) {
            nullable = true;
            continue;
        }
        let len = view.len() as usize;
        logical_bytes = logical_bytes.saturating_add(len);
        if logical_bytes > MAX_BYTES {
            return Ok(None);
        }
        max_width = max_width.max(len);
        if !view.is_inlined() {
            let reference = view.as_view();
            let buffer = buffers.get(reference.buffer_index as usize);
            vortex_ensure!(
                buffer.is_some_and(|buffer| (reference.offset as usize)
                    .checked_add(len)
                    .is_some_and(|end| end <= buffer.len())),
                "small dictionary view references bytes outside its buffer"
            );
        }
        if let Some(previous) = width {
            fixed &= previous == len;
        } else {
            width = Some(len);
        }
    }
    let width = fixed
        .then_some(width.unwrap_or(0))
        .filter(|width| values.len().saturating_mul(width + 1) <= MAX_BYTES + MAX_ENTRIES);
    let mut packed = Vec::new();
    if let Some(width) = width {
        packed.resize(values.len() * (width + 1), 0);
        for (index, view) in values.views().iter().enumerate() {
            if valid.value(index) {
                let start = index * (width + 1);
                packed[start] = 1;
                packed[start + 1..start + 1 + width].copy_from_slice(view.bytes(&buffers));
            }
        }
    }
    // Compact variable-width table: dictionary offsets, one validity byte per entry, chars.
    // Its size is bounded by the dictionary, independent of the output row count.
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut chars = Vec::new();
    offsets.push(0i32);
    for (index, view) in values.views().iter().enumerate() {
        if valid.value(index) {
            chars.extend_from_slice(view.bytes(&buffers));
        }
        offsets.push(i32::try_from(chars.len())?);
    }
    let mut variable = Vec::with_capacity(offsets.len() * 4 + values.len() + chars.len());
    for offset in offsets {
        variable.extend_from_slice(&offset.to_le_bytes());
    }
    variable.extend((0..values.len()).map(|index| u8::from(valid.value(index))));
    variable.extend(chars);
    let dictionary = Arc::new(HostDictionary {
        values,
        width,
        max_width,
        packed,
        variable,
        nullable,
    });
    if ctx.small_binary_dictionaries.len() < MAX_CACHED {
        ctx.small_binary_dictionaries
            .push((source, Arc::clone(&dictionary)));
    }
    Ok(Some(dictionary))
}

pub(crate) async fn export_small(
    codes: PrimitiveArray,
    dictionary: &HostDictionary,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let width = dictionary.max_width;
    let len = codes.len();
    let total = len
        .checked_mul(width)
        .filter(|total| *total <= i32::MAX as usize)
        .ok_or_else(|| i32_offset_overflow("fixed-width dictionary exceeds Arrow i32 offsets"))?;
    let codes_validity = export_dict_binary_mask(codes.validity()?, len, ctx).await?;
    let bitmap_bytes = len.div_ceil(8);
    let mut validity = if len != 0 && (codes_validity.is_some() || dictionary.nullable) {
        Some(ctx.device_alloc::<u8>(bitmap_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING))?)
    } else {
        None
    };
    if let Some(bitmap) = &mut validity {
        ctx.stream()
            .memset_zeros(bitmap)
            .map_err(|e| vortex_err!("small dictionary validity: {e}"))?;
    }
    let code_type = codes.ptype();
    let PrimitiveDataParts { buffer, .. } = codes.into_data_parts();
    let codes = ctx.ensure_on_device(buffer)?;
    let table = if dictionary.width.is_some() {
        &dictionary.packed
    } else {
        &dictionary.variable
    };
    let entries = ctx.ensure_on_device(BufferHandle::new_host(
        Buffer::from(table.clone()).into_byte_buffer(),
    ))?;
    let mut offsets = ctx.device_alloc::<i32>(len + 1)?;
    let mut output = ctx.device_alloc::<u8>(total.max(1))?;
    let mut status = ctx.take_checked_output_flag()?;
    let codes_validity_view = codes_validity
        .as_ref()
        .map(|buffer| buffer.cuda_view::<u8>())
        .transpose()?;
    let no_validity = 0u64;
    let width_u64 = width as u64;
    let len_u64 = len as u64;
    let values_len = dictionary.values.len() as u64;
    let entries_view = entries.cuda_view::<u8>()?;
    match_each_integer_ptype!(code_type, |C| {
        let codes_view = codes.cuda_view::<C>()?;
        let name = if dictionary.width.is_some() {
            "dict_fixed"
        } else {
            "dict_small_init"
        };
        let kernel =
            ctx.load_function_with_suffixes("arrow_binary", &[name, &C::PTYPE.to_string()])?;
        ctx.launch_string_kernel(&kernel, len + 1, |args| {
            args.arg(&codes_view).arg(&entries_view);
            if let Some(view) = &codes_validity_view {
                args.arg(view);
            } else {
                args.arg(&no_validity);
            }
            if let Some(bitmap) = validity.as_mut() {
                args.arg(bitmap);
            } else {
                args.arg(&no_validity);
            }
            args.arg(&mut offsets);
            if dictionary.width.is_some() {
                args.arg(&mut output);
            } else {
                args.arg(&no_validity);
            }
            args.arg(&mut status)
                .arg(&values_len)
                .arg(&width_u64)
                .arg(&len_u64);
        })?;
    });
    if dictionary.width.is_none() {
        offsets = exclusive_sum_i32(&offsets, ctx)?;
    }
    if dictionary.width.is_none() && len != 0 && total != 0 {
        match_each_integer_ptype!(code_type, |C| {
            let codes_view = codes.cuda_view::<C>()?;
            let kernel = ctx.load_function_with_suffixes(
                "arrow_binary",
                &["dict_small_gather", &C::PTYPE.to_string()],
            )?;
            // Every length is in [0, max_width] and rows * max_width <= i32::MAX.
            // Invalid/null codes contribute zero; no host validation gates this safe gather.
            ctx.launch_string_kernel(&kernel, len, |args| {
                args.arg(&codes_view)
                    .arg(&entries_view)
                    .arg(&offsets)
                    .arg(&mut output)
                    .arg(&values_len)
                    .arg(&len_u64);
            })?;
        });
    }
    ctx.put_checked_output_flag(status, "small string dictionary invalid index".to_owned());
    let (validity, null_count) = match validity {
        Some(bitmap) => {
            let bitmap = BufferHandle::new_device(
                CudaDeviceBuffer::new_with_zeroed_tail(bitmap, bitmap_bytes)?
                    .slice(0..bitmap_bytes),
            );
            let null_count = count_arrow_validity_nulls(&bitmap, len, 0, ctx)?;
            (Some(bitmap), null_count)
        }
        None => (None, 0),
    };
    export_varbin_buffers(
        len,
        validity,
        null_count,
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(offsets)?)),
        BufferHandle::new_device(CudaDeviceBuffer::new(output)?.slice(0..total)),
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use vortex::array::IntoArray;
    use vortex::array::arrays::VarBinViewArray;

    use super::*;
    use crate::CudaSession;

    #[crate::test]
    async fn test_small_dictionary_cache_is_bounded_and_identity_scoped() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let source = VarBinViewArray::from_iter_str(["A", "B"]).into_array();
        let first = host_dictionary(source.clone(), &mut ctx)
            .await?
            .expect("small");
        let again = host_dictionary(source, &mut ctx).await?.expect("cached");
        assert!(Arc::ptr_eq(&first, &again));
        let canonical = host_dictionary(first.values.clone().into_array(), &mut ctx)
            .await?
            .expect("prepared dictionary alias");
        assert!(Arc::ptr_eq(&first, &canonical));
        for _ in 0..MAX_CACHED + 2 {
            let other = host_dictionary(
                VarBinViewArray::from_iter_str(["X", "Y"]).into_array(),
                &mut ctx,
            )
            .await?
            .expect("small");
            assert!(!Arc::ptr_eq(&first, &other));
        }
        assert_eq!(ctx.small_binary_dictionaries.len(), MAX_CACHED);
        let large =
            VarBinViewArray::from_iter_str(std::iter::repeat_n("A", MAX_ENTRIES + 1)).into_array();
        assert!(host_dictionary(large, &mut ctx).await?.is_none());
        let large = VarBinViewArray::from_iter_str(["x".repeat(MAX_BYTES + 1)]).into_array();
        assert!(host_dictionary(large, &mut ctx).await?.is_none());
        Ok(())
    }
}
