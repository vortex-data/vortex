// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::encodings::sparse::Sparse;
use vortex::encodings::sparse::SparseArray;
use vortex::encodings::sparse::SparseExt;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::ValidAsZeroBits;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaReadGuards;
use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::executor::execute_validity_cuda;

/// CUDA decoder for primitive sparse arrays: fills every row, then scatters the patches.
#[derive(Debug)]
pub(crate) struct SparseExecutor;

#[async_trait]
impl CudaExecute for SparseExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array = array
            .try_downcast::<Sparse>()
            .map_err(|_| vortex_err!("Expected SparseArray"))?;
        let DType::Primitive(ptype, _) = array.dtype() else {
            vortex_bail!(
                "CUDA decodes primitive sparse arrays, got {}",
                array.dtype()
            );
        };
        let ptype = *ptype;
        // The kernels move bits, so floats decode as unsigned integers of the same width.
        let bits_ptype = match ptype.byte_width() {
            1 => PType::U8,
            2 => PType::U16,
            4 => PType::U32,
            8 => PType::U64,
            width => vortex_bail!("CUDA sparse decoding has no {width}-byte kernel"),
        };
        match_each_unsigned_integer_ptype!(bits_ptype, |U| {
            decode_sparse::<U>(array, ptype, ctx).await
        })
    }
}

/// Decodes `array` into values of `ptype`, whose bits have the unsigned type `U`.
async fn decode_sparse<U>(
    array: SparseArray,
    ptype: PType,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical>
where
    U: NativePType + DeviceRepr + ValidAsZeroBits + Send + Sync + 'static,
{
    let len = array.len();
    let nullable = array.dtype().is_nullable();
    let patches = array.patches();
    let fill = array
        .data()
        .fill_scalar()
        .as_primitive()
        .pvalue()
        .map(|value| value.reinterpret_cast(U::PTYPE).cast::<U>())
        .transpose()?;

    let mut output = ctx.device_alloc::<U>(len)?;
    match fill {
        Some(fill) if fill != U::zero() => {
            let fill_function =
                ctx.load_function_with_suffixes("sparse", &["fill", &U::PTYPE.to_string()])?;
            let len_u64 = len as u64;
            ctx.launch_kernel(&fill_function, len, |args| {
                args.arg(&mut output).arg(&fill).arg(&len_u64);
            })?;
        }
        _ => ctx
            .stream()
            .memset_zeros(&mut output)
            .map_err(|e| vortex_err!("Failed to zero the sparse output: {e}"))?,
    }

    let num_patches = patches.num_patches();
    let indices = patches
        .indices()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let index_ptype = indices.ptype();
    let PrimitiveDataParts {
        buffer: values_buffer,
        validity: values_validity,
        ..
    } = patches
        .values()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive()
        .into_data_parts();
    let values_validity = execute_validity_cuda(values_validity, num_patches, ctx).await?;

    // A bitmap is needed when some rows are null and others aren't. It starts at the fill's
    // validity, and the scatter flips the bits of patches whose validity differs.
    let fill_valid = fill.is_some();
    let needs_bitmap = nullable
        && num_patches > 0
        && !matches!(
            (fill_valid, &values_validity),
            (true, Validity::NonNullable | Validity::AllValid) | (false, Validity::AllInvalid)
        );
    let bitmap_bytes = len.div_ceil(8);
    let mut bitmap = match (needs_bitmap, fill_valid) {
        (false, _) => None,
        (true, false) => {
            let mut bitmap = ctx
                .device_alloc::<u8>(bitmap_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING))?;
            ctx.stream()
                .memset_zeros(&mut bitmap)
                .map_err(|e| vortex_err!("Failed to zero the sparse validity: {e}"))?;
            Some(bitmap)
        }
        (true, true) => {
            let mut bitmap = ctx.stream().device_alloc_bitmap(bitmap_bytes)?;
            let init_function = ctx.load_function_with_suffixes("sparse", &["fill", "u8"])?;
            let bitmap_bytes_u64 = bitmap_bytes as u64;
            ctx.launch_kernel(&init_function, bitmap_bytes, |args| {
                args.arg(&mut bitmap).arg(&u8::MAX).arg(&bitmap_bytes_u64);
            })?;
            Some(bitmap)
        }
    };

    // `execute_validity_cuda` already left the patch validity bits on the device.
    let values_validity_bits = match values_validity {
        Validity::Array(validity) => {
            let BoolDataParts { bits, meta } = validity
                .try_downcast::<Bool>()
                .map_err(|array| {
                    vortex_err!("expected boolean validity, got {}", array.encoding_id())
                })?
                .into_data()
                .into_parts(num_patches);
            Some((bits, meta.offset() as u64))
        }
        _ => None,
    };

    if num_patches > 0 {
        let device_indices = ctx.ensure_on_device(indices.into_data_parts().buffer)?;
        let device_values = ctx.ensure_on_device(values_buffer)?;
        let stream = ctx.stream().clone();
        let mut guards = CudaReadGuards::new();
        let values_validity_ptr = match &values_validity_bits {
            Some((bits, _)) => guards.track_read(bits, &stream)?,
            None => 0,
        };
        let scatter = Scatter {
            num_patches,
            offset: patches.offset() as u64,
            len: len as u64,
            values_validity_ptr,
            values_validity_offset: values_validity_bits
                .as_ref()
                .map_or(0, |(_, offset)| *offset),
            fill_valid: u8::from(fill_valid),
        };
        let launch_result = match_each_unsigned_integer_ptype!(index_ptype, |I| {
            scatter.launch::<U, I>(
                &device_values,
                &device_indices,
                &mut output,
                bitmap.as_mut(),
                ctx,
            )
        });
        guards.finish_after(launch_result, "sparse patch validity")?;
    }

    let validity = if let Some(bitmap) = bitmap {
        let bits = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new_with_zeroed_tail(
            bitmap,
            bitmap_bytes,
        )?))
        .slice(0..bitmap_bytes);
        Validity::Array(BoolArray::new_handle(bits, 0, len, Validity::NonNullable).into_array())
    } else if !nullable {
        Validity::NonNullable
    } else if fill_valid {
        Validity::AllValid
    } else {
        Validity::AllInvalid
    };

    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output)?)),
        ptype,
        validity,
    )))
}

const NULL_POINTER: u64 = 0;

/// The scalar arguments of the scatter kernel.
struct Scatter {
    num_patches: usize,
    offset: u64,
    len: u64,
    values_validity_ptr: u64,
    values_validity_offset: u64,
    fill_valid: u8,
}

impl Scatter {
    /// Launches the scatter of `values` into `output` for patch indices of type `I`.
    fn launch<U, I>(
        &self,
        values: &BufferHandle,
        indices: &BufferHandle,
        output: &mut CudaSlice<U>,
        bitmap: Option<&mut CudaSlice<u8>>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()>
    where
        U: NativePType + DeviceRepr,
        I: NativePType + DeviceRepr,
    {
        let function = ctx.load_function_with_suffixes(
            "sparse",
            &["scatter", &U::PTYPE.to_string(), &I::PTYPE.to_string()],
        )?;
        let values = values.cuda_view::<U>()?;
        let indices = indices.cuda_view::<I>()?;
        let num_patches = self.num_patches as u64;
        ctx.launch_kernel(&function, self.num_patches, |args| {
            args.arg(output)
                .arg(&values)
                .arg(&indices)
                .arg(&num_patches)
                .arg(&self.offset)
                .arg(&self.len);
            match bitmap {
                Some(bitmap) => args.arg(bitmap),
                None => args.arg(&NULL_POINTER),
            };
            args.arg(&self.values_validity_ptr)
                .arg(&self.values_validity_offset)
                .arg(&self.fill_valid);
        })
    }
}

#[cfg(test)]
mod tests;
