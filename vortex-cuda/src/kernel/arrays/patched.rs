// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::Patched;
use vortex::array::arrays::PatchedArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::patched::FloatPatchStrategy;
use vortex::array::arrays::patched::IntegerPatchStrategy;
use vortex::array::arrays::patched::PatchStrategy;
use vortex::array::arrays::patched::PatchedArrayExt;
use vortex::array::arrays::patched::PatchedArraySlotsExt;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::patches::PATCH_CHUNK_SIZE;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::device_buffer::with_cuda_view_mut;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::kernel::checked_grid_dim_x;
use crate::kernel::patches::ptype_to_chunk_offset_type;

/// Threads per block of the scatter kernel. A block covers one 1024-row patch chunk, which
/// usually holds few patches, so one warp is enough.
const SCATTER_THREADS: u32 = 32;

/// CUDA executor for [`Patched`] arrays with primitive values.
///
/// Decodes the base array on the GPU, then scatters the replacement values over it in place. The
/// patch positions stay chunk-relative on the device, so none is materialized on the host. The
/// replacement validity is kept as the array's lazy validity.
#[derive(Debug)]
pub(crate) struct PatchedExecutor;

#[async_trait]
impl CudaExecute for PatchedExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array = array
            .try_downcast::<Patched>()
            .map_err(|_| vortex_err!("Expected PatchedArray"))?;
        let (PatchStrategy::Integer(IntegerPatchStrategy::Replace)
        | PatchStrategy::Float(FloatPatchStrategy::Replace)) = array.strategy()
        else {
            vortex_bail!("CUDA Patched decoding supports only primitive replacement");
        };

        // Replacement copies values bit for bit, so the kernels are keyed by byte width.
        match PType::try_from(array.dtype())?.byte_width() {
            1 => decode_patched::<u8>(array, ctx).await,
            2 => decode_patched::<u16>(array, ctx).await,
            4 => decode_patched::<u32>(array, ctx).await,
            8 => decode_patched::<u64>(array, ctx).await,
            width => vortex_bail!("Unsupported Patched value width {width}"),
        }
    }
}

/// Decodes `array`, reading its values as the unsigned type `U` of the same width.
async fn decode_patched<U>(
    array: PatchedArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical>
where
    U: NativePType + DeviceRepr + Send + Sync + 'static,
{
    let len = array.len();
    let ptype = PType::try_from(array.dtype())?;
    let validity = array.validity()?;

    let PrimitiveDataParts { buffer, .. } = array
        .inner()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive()
        .into_data_parts();
    let indices = primitive_on_device(array.patch_indices(), ctx).await?;
    vortex_ensure_eq!(indices.ptype(), PType::U16);
    let values = primitive_on_device(array.patch_values(), ctx).await?;
    let chunk_offsets = primitive_on_device(array.patch_chunk_offsets(), ctx).await?;

    let args = ScatterArgs {
        chunk_offset_type: ptype_to_chunk_offset_type(chunk_offsets.ptype())?,
        n_chunks: u32::try_from(chunk_offsets.len())?,
        num_patches: u32::try_from(indices.len())?,
        chunk_shift: u32::try_from(array.offset() % PATCH_CHUNK_SIZE)?,
        array_len: u64::try_from(len)?,
    };
    let config = LaunchConfig {
        grid_dim: (checked_grid_dim_x(chunk_offsets.len())?, 1, 1),
        block_dim: (SCATTER_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let indices = indices.buffer_handle().cuda_view::<u16>()?;
    let values = values.buffer_handle().cuda_view::<U>()?;
    let chunk_offsets = chunk_offsets.buffer_handle().cuda_view::<u8>()?;
    let cuda_function = ctx.load_function("patched", &[U::PTYPE])?;

    let device_buffer = ctx.ensure_on_device(buffer)?;
    let (device_buffer, launch) = with_cuda_view_mut::<U, _>(device_buffer, |out| {
        ctx.launch_kernel_config(&cuda_function, config, len, |launch| {
            launch
                .arg(out)
                .arg(&indices)
                .arg(&values)
                .arg(&chunk_offsets)
                .arg(&args.chunk_offset_type)
                .arg(&args.n_chunks)
                .arg(&args.num_patches)
                .arg(&args.chunk_shift)
                .arg(&args.array_len);
        })
    })?;
    if let Some(launch) = launch {
        launch?;
        return Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
            device_buffer,
            ptype,
            validity,
        )));
    }

    // The decoded base is shared, so patch a copy rather than writing through the alias.
    let base = device_buffer.cuda_view::<U>()?;
    let mut output = ctx.device_alloc::<U>(len)?;
    ctx.stream()
        .memcpy_dtod(&base, &mut output)
        .map_err(|err| vortex_err!("Failed to copy shared Patched base: {err}"))?;
    ctx.launch_kernel_config(&cuda_function, config, len, |launch| {
        launch
            .arg(&mut output)
            .arg(&indices)
            .arg(&values)
            .arg(&chunk_offsets)
            .arg(&args.chunk_offset_type)
            .arg(&args.n_chunks)
            .arg(&args.num_patches)
            .arg(&args.chunk_shift)
            .arg(&args.array_len);
    })?;

    let output = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output)?));
    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        output, ptype, validity,
    )))
}

/// Scalar arguments of the `patched` scatter kernel.
struct ScatterArgs {
    chunk_offset_type: u32,
    n_chunks: u32,
    num_patches: u32,
    chunk_shift: u32,
    array_len: u64,
}

/// Decodes a patch child and moves its values to the device.
async fn primitive_on_device(
    array: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let PrimitiveDataParts {
        ptype,
        buffer,
        validity,
        ..
    } = array
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive()
        .into_data_parts();
    Ok(PrimitiveArray::from_buffer_handle(
        ctx.ensure_on_device(buffer)?,
        ptype,
        validity,
    ))
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::slice::SliceKernel;
    use vortex::array::assert_arrays_eq;
    use vortex::array::patches::Patches;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::buffer::buffer;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::BitPackedArrayExt;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Moves the interior patches of a bit-packed array into a `Patched` wrapper.
    fn patched_bitpacked(values: ArrayRef, bit_width: u8) -> VortexResult<PatchedArray> {
        let mut ctx = SESSION.create_execution_ctx();
        let bp = BitPacked::encode(&values, bit_width, &mut ctx)?;
        let patches = bp
            .patches()
            .ok_or_else(|| vortex_err!("expected interior patches"))?;
        let inner = BitPacked::try_new(
            bp.packed().clone(),
            bp.ptype(bp.dtype()),
            bp.dtype().nullability().into(),
            None,
            bit_width,
            bp.len(),
            bp.offset(),
        )?;
        Patched::from_array_and_patches(inner.into_array(), &patches, &mut ctx)
    }

    fn slice(array: &PatchedArray, range: Range<usize>) -> VortexResult<ArrayRef> {
        let sliced = <Patched as SliceKernel>::slice(
            array.as_view(),
            range,
            &mut SESSION.create_execution_ctx(),
        )?
        .ok_or_else(|| vortex_err!("Patched slices itself"))?;
        assert!(sliced.is::<Patched>(), "the slice should keep patches");
        Ok(sliced)
    }

    /// Decodes `array` through CUDA dispatch and compares it with the CPU decode.
    async fn assert_gpu_decode(array: ArrayRef) -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let decoded = array.clone().execute_cuda(&mut cuda_ctx).await?;
        // A CPU fallback would return host buffers, so a device result proves the kernel ran.
        assert!(
            !decoded
                .clone()
                .into_primitive()
                .buffer_handle()
                .is_on_host(),
            "Patched should decode on the GPU"
        );
        let gpu_result = decoded
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(gpu_result, array, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    #[case::u8((0..3000u32).map(|i| if i % 100 == 7 { 200 } else { (i % 64) as u8 }))]
    #[case::u16((0..3000u32).map(|i| if i % 100 == 7 { 2000 } else { (i % 64) as u16 }))]
    #[case::u32((0..3000u32).map(|i| if i % 100 == 7 { 1 << 20 } else { i % 64 }))]
    #[case::u64((0..3000u32).map(|i| if i % 100 == 7 { 1 << 40 } else { u64::from(i % 64) }))]
    #[crate::test]
    async fn test_cuda_patched_bitpacked<T: NativePType>(
        #[case] values: impl Iterator<Item = T>,
    ) -> VortexResult<()> {
        let values = values.collect::<Buffer<T>>().into_array();
        assert_gpu_decode(patched_bitpacked(values, 6)?.into_array()).await
    }

    #[rstest]
    #[case::f32(PrimitiveArray::from_iter([1.5f32, -2.0, 3.25]).into_array())]
    #[case::i64(PrimitiveArray::from_iter([-1i64, i64::MAX, 7]).into_array())]
    #[crate::test]
    async fn test_cuda_patched_constant(#[case] patch_values: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 2500;
        let fill = patch_values.execute_scalar(2, &mut ctx)?;
        let inner = ConstantArray::new(fill, len).into_array();
        let patches = Patches::new(
            len,
            0,
            buffer![3u32, 1024, 2499].into_array(),
            patch_values,
            None,
            &mut ctx,
        )?;
        let array = Patched::from_array_and_patches(inner, &patches, &mut ctx)?;
        assert_gpu_decode(array.into_array()).await
    }

    #[rstest]
    #[case::within_first_chunk(5..900)]
    #[case::across_chunks(1000..2900)]
    #[case::skips_first_chunk(1100..3000)]
    #[crate::test]
    async fn test_cuda_patched_sliced(#[case] range: Range<usize>) -> VortexResult<()> {
        let values = (0..3000u32)
            .map(|i| if i % 97 == 3 { 1000 + i } else { i % 128 })
            .collect::<Buffer<u32>>()
            .into_array();
        let array = patched_bitpacked(values, 7)?;
        assert_gpu_decode(slice(&array, range)?).await
    }

    #[crate::test]
    async fn test_cuda_patched_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 2100;
        let inner =
            PrimitiveArray::from_option_iter((0..2100i32).map(|i| (i % 5 != 0).then_some(i)))
                .into_array();
        // Replacement sets validity too: null base rows become valid and valid ones null.
        let patches = Patches::new(
            len,
            0,
            buffer![0u16, 1, 1025, 2099].into_array(),
            PrimitiveArray::from_option_iter([Some(-1i32), None, Some(-3), None]).into_array(),
            None,
            &mut ctx,
        )?;
        let array = Patched::from_array_and_patches(inner, &patches, &mut ctx)?;
        assert_gpu_decode(slice(&array, 1..len)?).await
    }

    #[crate::test]
    async fn test_cuda_patched_shared_base_is_not_mutated() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let base = PrimitiveArray::new(Buffer::from_iter(0..2048u64), NonNullable);
        let device_base = cuda_ctx.ensure_on_device(base.buffer_handle().clone())?;
        let base_array =
            PrimitiveArray::from_buffer_handle(device_base, PType::U64, NonNullable).into_array();
        let patches = Patches::new(
            2048,
            0,
            buffer![10u16, 2000].into_array(),
            buffer![u64::MAX, 0].into_array(),
            None,
            &mut ctx,
        )?;
        let array = Patched::from_array_and_patches(base_array.clone(), &patches, &mut ctx)?;
        let gpu_result = PatchedExecutor
            .execute(array.into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        let mut expected = (0..2048u64).collect::<Vec<_>>();
        expected[10] = u64::MAX;
        expected[2000] = 0;
        assert_arrays_eq!(gpu_result, PrimitiveArray::from_iter(expected), &mut ctx);

        let base_after = base_array
            .execute_cuda(&mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(base_after, base, &mut ctx);
        Ok(())
    }
}
