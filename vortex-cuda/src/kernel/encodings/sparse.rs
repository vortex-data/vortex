// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::ArrayView;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::patches::Patches;
use vortex::array::stats::Precision;
use vortex::array::stats::Stat;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::encodings::sparse::Sparse;
use vortex::encodings::sparse::SparseExt;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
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
use crate::executor::known_valid_count;
use crate::kernel::checked_grid_dim_x;

/// CUDA decoder for primitive sparse arrays and their sparse validity masks.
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
        let sparse = array
            .as_opt::<Sparse>()
            .ok_or_else(|| vortex_err!("Expected SparseArray"))?;
        Self::execute_range(sparse, 0..array.len(), ctx).await
    }
}

impl SparseExecutor {
    /// Materialize only the requested rows. Filtering patches in the scatter kernel
    /// avoids searching device-resident indices on the host.
    pub(crate) async fn execute_range(
        array: ArrayView<'_, Sparse>,
        range: Range<usize>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        if array.dtype() == &Validity::DTYPE {
            return decode_sparse_mask(array, range, ctx)
                .await
                .map(Canonical::Bool);
        }
        let DType::Primitive(ptype, _) = array.dtype() else {
            vortex_bail!("Unsupported CUDA sparse dtype: {}", array.dtype());
        };
        let ptype = *ptype;
        // Floats decode as unsigned integers of the same width.
        let bits_ptype = match ptype.byte_width() {
            1 => PType::U8,
            2 => PType::U16,
            4 => PType::U32,
            8 => PType::U64,
            width => vortex_bail!("CUDA sparse decoding has no {width}-byte kernel"),
        };
        match_each_unsigned_integer_ptype!(bits_ptype, |U| {
            decode_sparse::<U>(array, range, ptype, ctx).await
        })
    }
}

/// Decodes `array` into values of `ptype`, whose bits have the unsigned type `U`.
async fn decode_sparse<U>(
    array: ArrayView<'_, Sparse>,
    range: Range<usize>,
    ptype: PType,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical>
where
    U: NativePType + DeviceRepr + ValidAsZeroBits + Send + Sync + 'static,
{
    let len = range.len();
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

    // A validity bitmap is only needed when some rows are null and others aren't.
    let fill_valid = fill.is_some();
    let needs_bitmap = nullable
        && num_patches > 0
        && !matches!(
            (fill_valid, &values_validity),
            (true, Validity::NonNullable | Validity::AllValid) | (false, Validity::AllInvalid)
        );
    // A slice may omit some patches. Only a full decode can reuse their valid count.
    let valid_count = if needs_bitmap && len == array.len() && num_patches <= len {
        let valid_fill_rows = if fill_valid { len - num_patches } else { 0 };
        known_valid_count(&values_validity, num_patches).map(|count| valid_fill_rows + count)
    } else {
        None
    };
    let mut bitmap = needs_bitmap
        .then(|| filled_bitmap(len, fill_valid, ctx))
        .transpose()?;
    scatter(
        &patches,
        range,
        Some((values_buffer, &mut output)),
        bitmap.as_mut(),
        values_validity,
        fill_valid,
        ctx,
    )
    .await?;

    let validity = if let Some(bitmap) = bitmap {
        let bits = into_bool(bitmap, len)?.into_array();
        if let Some(valid) = valid_count {
            bits.statistics()
                .set(Stat::Sum, Precision::exact(valid as u64));
        }
        Validity::Array(bits)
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

/// Parents can retain `Sparse::validity()` independently of the decoded primitive buffer.
async fn decode_sparse_mask(
    array: ArrayView<'_, Sparse>,
    range: Range<usize>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BoolArray> {
    let len = range.len();
    let fill = array
        .data()
        .fill_scalar()
        .as_bool()
        .value()
        .ok_or_else(|| vortex_err!("Sparse validity fill must be non-null"))?;
    let patches = array.patches();
    let mut bitmap = filled_bitmap(len, fill, ctx)?;
    let bits = match patches.values().as_constant() {
        Some(value) if value.as_bool().value() == Some(fill) => {
            return into_bool(bitmap, len);
        }
        // Uniform patches opposite to the fill need no input bitmap.
        Some(_) if fill => Validity::AllInvalid,
        Some(_) => Validity::AllValid,
        None => Validity::Array(patches.values().clone()),
    };
    scatter::<u8>(&patches, range, None, Some(&mut bitmap), bits, fill, ctx).await?;
    into_bool(bitmap, len)
}

fn filled_bitmap(
    len: usize,
    fill: bool,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<u8>> {
    let bytes = len.div_ceil(8);
    if fill {
        let mut bitmap = ctx.stream().device_alloc_bitmap(bytes)?;
        let function = ctx.load_function_with_suffixes("sparse", &["fill", "u8"])?;
        let bytes_u64 = bytes as u64;
        ctx.launch_kernel(&function, bytes, |args| {
            args.arg(&mut bitmap).arg(&u8::MAX).arg(&bytes_u64);
        })?;
        Ok(bitmap)
    } else {
        let mut bitmap =
            ctx.device_alloc::<u8>(bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING))?;
        ctx.stream()
            .memset_zeros(&mut bitmap)
            .map_err(|e| vortex_err!("Failed to zero the sparse bitmap: {e}"))?;
        Ok(bitmap)
    }
}

fn into_bool(bitmap: CudaSlice<u8>, len: usize) -> VortexResult<BoolArray> {
    let bytes = len.div_ceil(8);
    let device = CudaDeviceBuffer::new_with_zeroed_tail(bitmap, bytes)?;
    let bits = BufferHandle::new_device(Arc::new(device)).slice(0..bytes);
    Ok(BoolArray::new_handle(bits, 0, len, Validity::NonNullable))
}

async fn scatter<U: NativePType + DeviceRepr>(
    patches: &Patches,
    range: Range<usize>,
    primitive: Option<(BufferHandle, &mut CudaSlice<U>)>,
    bitmap: Option<&mut CudaSlice<u8>>,
    values_validity: Validity,
    fill_valid: bool,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<()> {
    let num_patches = patches.num_patches();
    if num_patches == 0 {
        return Ok(());
    }
    let offset = patches
        .offset()
        .checked_add(range.start)
        .ok_or_else(|| vortex_err!("Sparse slice offset overflow"))?;
    let indices = patches
        .indices()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let index_ptype = indices.ptype();
    let values_validity_bits =
        match execute_validity_cuda(values_validity, num_patches, ctx).await? {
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

    let device_indices = ctx.ensure_on_device(indices.into_data_parts().buffer)?;
    let primitive = match primitive {
        Some((values, output)) => Some((ctx.ensure_on_device(values)?, output)),
        None => None,
    };
    let stream = ctx.stream().clone();
    let mut guards = CudaReadGuards::new();
    let (values_validity_ptr, values_validity_offset) = match &values_validity_bits {
        Some((bits, offset)) => (guards.track_read(bits, &stream)?, *offset),
        None => (NULL_POINTER, 0),
    };
    let scatter = Scatter {
        num_patches,
        offset: offset as u64,
        len: range.len() as u64,
        values_validity_ptr,
        values_validity_offset,
        fill_valid: u8::from(fill_valid),
    };
    let launch_result = match_each_unsigned_integer_ptype!(index_ptype, |I| {
        scatter.launch::<U, I>(primitive, &device_indices, bitmap, ctx)
    });
    guards.finish_after(launch_result, "sparse patch validity")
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
    fn launch<U, I>(
        &self,
        primitive: Option<(BufferHandle, &mut CudaSlice<U>)>,
        indices: &BufferHandle,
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
        let (values, output) = primitive.unzip();
        let values = values.as_ref().map(|v| v.cuda_view::<U>()).transpose()?;
        let indices = indices.cuda_view::<I>()?;
        let num_patches = self.num_patches as u64;
        // One patch per thread keeps index and value reads contiguous across a warp.
        const THREADS: u32 = 256;
        let blocks = checked_grid_dim_x(self.num_patches.div_ceil(THREADS as usize))?;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        ctx.launch_kernel_config(&function, config, self.num_patches, |args| {
            match (output, &values) {
                (Some(output), Some(values)) => args.arg(output).arg(values),
                _ => args.arg(&NULL_POINTER).arg(&NULL_POINTER),
            };
            args.arg(&indices)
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
