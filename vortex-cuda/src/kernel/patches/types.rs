// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! GPU patch loading for fused CUDA exception patching.

use std::mem::size_of;
use std::ops::Range;

use num_traits::ToPrimitive;
use vortex::array::IntoArray;
use vortex::array::arrays::WidenArray;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::buffer::Buffer;
use vortex::buffer::BufferMut;
use vortex::buffer::ByteBufferMut;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches::Patches;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::kernel::patches::gpu::GPUPatches;
use crate::kernel::patches::ptype_to_chunk_offset_type;

/// A set of device-resident patches.
pub struct DevicePatches {
    pub(crate) chunk_offsets: BufferHandle,
    pub(crate) chunk_offset_ptype: PType,
    pub(crate) indices: BufferHandle,
    pub(crate) values: BufferHandle,
    pub(crate) offset: usize,
    pub(crate) offset_within_chunk: usize,
    pub(crate) num_patches: usize,
    /// Index into `chunk_offsets` of this view's first chunk. `chunk_offsets` itself stays
    /// unsliced so `chunk_offsets[0] + offset_within_chunk` remains the base of `indices`/`values`.
    pub(crate) first_chunk: usize,
    pub(crate) n_chunks: usize,
}

/// Build [`DevicePatches`] from patches by ensuring their buffers are on GPU.
///
/// This prepares `chunk_offsets`, `indices`, and `values` as device buffers and collects the
/// metadata needed to build a [`GPUPatches`] descriptor. It does not upload the descriptor itself.
///
/// # Errors
///
/// If the patches do not have `chunk_offsets`. They have been written by
/// default in new Vortex files since 0.54.0.
pub(crate) async fn load_device_patches(
    patches: &Patches,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<DevicePatches> {
    let offset = patches.offset();
    let offset_within_chunk = patches.offset_within_chunk().unwrap_or_default();
    // Get or compute chunk_offsets
    let Some(co) = patches.chunk_offsets() else {
        vortex_bail!("cannot load CUDA patches without chunk_offsets")
    };

    let (chunk_offsets, chunk_offset_ptype, n_chunks) = {
        let co_canonical = co.clone().execute_cuda(ctx).await?.into_primitive();
        let ptype = co_canonical.ptype();
        let len = co_canonical.len();
        (co_canonical.buffer_handle().clone(), ptype, len)
    };

    // The CUDA patch cursor uses u32 indices. Widen narrow device indices without a
    // round trip through the host, fusing the widening with decoding where possible.
    let indices = patches.indices();
    let indices =
        if !indices.is_host() && matches!(indices.dtype().as_ptype(), PType::U8 | PType::U16) {
            WidenArray::try_new(
                indices.clone(),
                DType::Primitive(PType::U32, Nullability::NonNullable),
            )?
            .into_array()
        } else {
            indices.clone()
        };
    let indices = indices.execute_cuda(ctx).await?.into_primitive();
    let indices_ptype = indices.ptype();
    #[expect(clippy::expect_used)]
    let indices = if indices_ptype == PType::U32 {
        indices.buffer_handle().clone()
    } else {
        // Convert indices to u32
        let indices_buf = indices.buffer_handle().to_host().await;
        let indices_u32 = match_each_unsigned_integer_ptype!(indices_ptype, |I| {
            let src: Buffer<I> = Buffer::from_byte_buffer(indices_buf);
            let mut dst: BufferMut<u32> = BufferMut::with_capacity(src.len());
            for &idx in src.as_slice() {
                // Indices are limited to u32 range for GPU
                dst.push(idx.to_u32().expect("index should fit in u32"));
            }
            dst.freeze()
        });
        BufferHandle::new_host(indices_u32.into_byte_buffer())
    };

    // Load values
    let values = patches
        .values()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();

    // Ensure all on device
    let chunk_offsets = ctx.ensure_on_device(chunk_offsets)?;
    let indices = ctx.ensure_on_device(indices)?;
    let values = ctx.ensure_on_device(values.buffer_handle().clone())?;

    let num_patches = patches.num_patches();

    Ok(DevicePatches {
        chunk_offsets,
        chunk_offset_ptype,
        indices,
        values,
        offset,
        offset_within_chunk,
        num_patches,
        first_chunk: 0,
        n_chunks,
    })
}

/// Build a [`GPUPatches`] struct from [`DevicePatches`], serialize it to bytes, and upload to the
/// device. Returns the device pointer and a buffer handle that must be kept alive for the kernel
/// launch.
#[expect(clippy::cast_possible_truncation)]
fn build_gpu_patches(
    dp: &DevicePatches,
    ctx: &CudaExecutionCtx,
) -> VortexResult<(BufferHandle, u64)> {
    // Zero-initialize to avoid uninitialized padding bytes (e.g. between
    // chunk_offset_type and indices) which would be UB when serialized.
    // All backing buffers and `gpu_buf` are returned to the caller and tracked with
    // `CudaReadGuards` at kernel launch time in `MaterializedPlan::execute`.
    let mut gpu_patches: GPUPatches = unsafe { std::mem::zeroed() };
    gpu_patches.chunk_offsets = dp.chunk_offsets.cuda_device_address()? as _;
    gpu_patches.chunk_offset_type = ptype_to_chunk_offset_type(dp.chunk_offset_ptype)?;
    gpu_patches.indices = dp.indices.cuda_device_address()? as _;
    gpu_patches.values = dp.values.cuda_device_address()? as _;
    gpu_patches.offset = dp.offset as u32;
    gpu_patches.offset_within_chunk = dp.offset_within_chunk as u32;
    gpu_patches.num_patches = dp.num_patches as u32;
    gpu_patches.first_chunk = dp.first_chunk as u32;
    // n_chunks is the number of active chunks starting at first_chunk, matching
    // the CPU's patch_chunk which uses chunk_offsets_slice.len().
    gpu_patches.n_chunks = dp.n_chunks as u32;

    let bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&gpu_patches).cast::<u8>(),
            size_of::<GPUPatches>(),
        )
    };
    let mut buf =
        ByteBufferMut::with_capacity_aligned(size_of::<GPUPatches>(), Alignment::of::<u64>());
    buf.extend_from_slice(bytes);
    let gpu_buf = ctx.ensure_on_device(BufferHandle::new_host(buf.freeze()))?;
    let ptr = gpu_buf.cuda_device_address()?;
    Ok((gpu_buf, ptr))
}

/// Transfers patches to the GPU and builds a [`GPUPatches`] descriptor.
///
/// With `patch_range`, narrows the active `[first_chunk, first_chunk + n_chunks)` window while
/// keeping `chunk_offsets`, `indices`, and `values` unsliced so the kernel derives the base
/// directly from `chunk_offsets[0] + offset_within_chunk`.
///
/// Returns the device pointer and all buffer handles that must be kept alive for the kernel launch.
pub(crate) async fn load_patches_to_gpu(
    patches: &Patches,
    patch_range: Option<Range<usize>>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(u64, Vec<BufferHandle>)> {
    let mut device_patches = load_device_patches(patches, ctx).await?;

    if let Some(patch_range) = patch_range {
        slice_device_patches(patch_range, &mut device_patches);
    }

    let (gpu_buf, ptr) = build_gpu_patches(&device_patches, ctx)?;
    let DevicePatches {
        chunk_offsets,
        indices,
        values,
        ..
    } = device_patches;
    Ok((ptr, vec![chunk_offsets, indices, values, gpu_buf]))
}

pub(crate) fn slice_device_patches(patch_range: Range<usize>, device_patches: &mut DevicePatches) {
    let chunk_relative_offset = device_patches.offset % PATCH_CHUNK_SIZE;
    let start = chunk_relative_offset.saturating_add(patch_range.start) / PATCH_CHUNK_SIZE;
    let end = if patch_range.is_empty() {
        0
    } else {
        chunk_relative_offset
            .saturating_add(patch_range.end)
            .div_ceil(PATCH_CHUNK_SIZE)
            .saturating_add(1)
            .min(device_patches.n_chunks)
    };

    // Keep `chunk_offsets`, `indices`, `values`, and `offset_within_chunk` untouched so the kernel
    // can always derive `indices_base = chunk_offsets[0] + offset_within_chunk` without a D2H read.
    // This is a conservative chunk-aligned patch view for lookup-style consumers: patches outside
    // `patch_range` may be scanned, but their indices cannot match positions inside the range.
    device_patches.first_chunk = device_patches.first_chunk.saturating_add(start.min(end));
    device_patches.n_chunks = end.saturating_sub(start);
    device_patches.offset = device_patches.offset.saturating_add(patch_range.start);
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use vortex::array::ArrayRef;
    use vortex::array::assert_arrays_eq;
    use vortex::array::buffer::BufferHandle;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::dtype::PType;
    use vortex::session::VortexSession;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::patches::Patches;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::load_device_patches;
    use super::slice_device_patches;
    use crate::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn build_multi_chunk_patches(ctx: &mut ExecutionCtx) -> VortexResult<Patches> {
        let indices = PrimitiveArray::from_iter([
            50u32, 200, 900, // chunk 0: 3 patches
            1050, 1500, 1900, // chunk 1: 3 patches
            2100, 2600, // chunk 2: 2 patches
            3100, // chunk 3: 1 patch
            4100, 4900, // chunk 4: 2 patches
        ]);
        let values = PrimitiveArray::from_iter([10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]);
        let chunk_offsets = PrimitiveArray::from_iter([0u32, 3, 6, 8, 9]);
        Patches::new(
            5120,
            0,
            indices.into_array(),
            values.into_array(),
            Some(chunk_offsets.into_array()),
            ctx,
        )
    }

    #[crate::test]
    async fn test_widen_device_patch_indices() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let indices = PrimitiveArray::from_buffer_handle(
            ctx.copy_to_device(&[1u16, 500, 1024, 2000])?,
            PType::U16,
            NonNullable,
        );
        let patches = Patches::new(
            2048,
            0,
            indices.into_array(),
            PrimitiveArray::from_iter([1u32, 2, 3, 4]).into_array(),
            Some(PrimitiveArray::from_iter([0u32, 2]).into_array()),
            ctx.execution_ctx(),
        )?;
        let loaded = load_device_patches(&patches, &mut ctx).await?;
        assert!(loaded.indices.is_on_device());
        let indices = Buffer::<u32>::from_byte_buffer(loaded.indices.try_into_host()?.await?);
        assert_eq!(indices.as_slice(), &[1, 500, 1024, 2000]);
        Ok(())
    }

    #[test]
    fn test_patches_with_chunk_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Test creating patches with pre-computed chunk_offsets
        let indices = PrimitiveArray::from_iter([0u32, 500, 1024, 2000]);
        let values = PrimitiveArray::from_iter([10u32, 20, 30, 40]);
        let chunk_offsets = PrimitiveArray::from_iter([0u32, 2, 4]);

        let patches = Patches::new(
            3072,
            0,
            indices.into_array(),
            values.into_array(),
            Some(chunk_offsets.into_array()),
            &mut ctx,
        )?;
        assert!(patches.chunk_offsets().is_some());
        assert_eq!(patches.chunk_offset_at(0, &mut ctx)?, 0);
        assert_eq!(patches.chunk_offset_at(1, &mut ctx)?, 2);
        assert_eq!(patches.chunk_offset_at(2, &mut ctx)?, 4);

        Ok(())
    }

    #[rstest::rstest]
    #[case::same_chunk_0_nonzero_within(100..3000, 150..800, false, 250, 0, 1, vec![0, 3])]
    #[case::same_chunk_1_nonzero_base_and_within(1200..4500, 400..1500, false, 1600, 0, 4, vec![3, 6, 8])]
    #[case::cross_chunk_host(1200..4500, 1000..2200, false, 2200, 1, 4, vec![6, 8, 9])]
    #[case::cross_chunk_device_chunk_offsets(1200..4500, 1000..2200, true, 2200, 1, 4, vec![6, 8, 9])]
    #[case::empty_slice(1200..4500, 400..400, false, 1600, 0, 4, vec![])]
    #[crate::test]
    async fn test_slice_device_patches_cpu_sliced(
        #[case] range1: Range<usize>,
        #[case] range2: Range<usize>,
        #[case] device_resident_chunk_offsets: bool,
        #[case] expected_offset: usize,
        #[case] expected_first_chunk: usize,
        #[case] expected_indices_base: usize,
        #[case] expected_chunk_offsets: Vec<u32>,
    ) -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let orig = build_multi_chunk_patches(cuda_ctx.execution_ctx())?;
        let cpu_sliced = orig
            .slice(range1, cuda_ctx.execution_ctx())?
            .ok_or_else(|| vortex_err!("first slice should retain patches"))?;
        let expected_offset_within_chunk = cpu_sliced.offset_within_chunk().unwrap_or_default();

        let patches_to_load = if device_resident_chunk_offsets {
            let co = cpu_sliced
                .chunk_offsets()
                .as_ref()
                .ok_or_else(|| vortex_err!("expected chunk_offsets"))?
                .clone()
                .execute::<PrimitiveArray>(cuda_ctx.execution_ctx())?;
            let device_co = PrimitiveArray::from_buffer_handle(
                cuda_ctx.ensure_on_device(co.buffer_handle().clone())?,
                co.ptype(),
                NonNullable,
            )
            .into_array();
            // SAFETY: `device_co` has identical length, dtype, and values to `cpu_sliced`'s
            // chunk_offsets (only relocated to device memory), and all other fields are unchanged.
            unsafe {
                Patches::new_unchecked(
                    cpu_sliced.array_len(),
                    cpu_sliced.offset(),
                    cpu_sliced.indices().clone(),
                    cpu_sliced.values().clone(),
                    Some(device_co),
                    cpu_sliced.offset_within_chunk(),
                )
            }
        } else {
            cpu_sliced
        };

        let mut device_patches = load_device_patches(&patches_to_load, &mut cuda_ctx).await?;
        assert_eq!(device_patches.first_chunk, 0);
        slice_device_patches(range2, &mut device_patches);

        let chunk_offsets =
            Buffer::<u32>::from_byte_buffer(device_patches.chunk_offsets.to_host().await);
        let window = &chunk_offsets.as_slice()
            [device_patches.first_chunk..device_patches.first_chunk + device_patches.n_chunks];
        assert_eq!(window, expected_chunk_offsets.as_slice());
        assert_eq!(device_patches.first_chunk, expected_first_chunk);
        assert_eq!(device_patches.n_chunks, expected_chunk_offsets.len());
        assert_eq!(device_patches.offset, expected_offset);
        assert_eq!(
            device_patches.offset_within_chunk,
            expected_offset_within_chunk
        );
        assert_eq!(
            chunk_offsets[0] as usize + device_patches.offset_within_chunk,
            expected_indices_base
        );

        Ok(())
    }

    #[rstest::rstest]
    #[case::full_range(0..5120, 0, 0, vec![0, 1, 2, 3, 4, 5])]
    #[case::single_first_chunk(0..1024, 0, 0, vec![0, 1])]
    #[case::partial_first_chunk(100..3000, 100, 0, vec![0, 1, 2, 3])]
    #[case::chunk_aligned_start(1024..3000, 1024, 1, vec![1, 2, 3])]
    #[case::single_middle_chunk(2048..3072, 2048, 2, vec![2, 3])]
    #[case::middle_of_chunks(1500..2800, 1500, 1, vec![1, 2, 3])]
    #[case::skip_first_chunks(3072..4500, 3072, 3, vec![3, 4, 5])]
    #[case::tail_chunk(4500..5000, 4500, 4, vec![4, 5])]
    #[crate::test]
    async fn test_slice_device_patches(
        #[case] range: Range<usize>,
        #[case] expected_offset: usize,
        #[case] expected_first_chunk: usize,
        #[case] expected_chunk_offsets: Vec<u32>,
    ) -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let indices = PrimitiveArray::from_iter([100u32, 1100, 2100, 3100, 4100]);
        let values = PrimitiveArray::from_iter([10u32, 11, 12, 13, 14]);
        let chunk_offsets = PrimitiveArray::from_iter([0u32, 1, 2, 3, 4, 5]);
        let patches = Patches::new(
            5120,
            0,
            indices.into_array(),
            values.into_array(),
            Some(chunk_offsets.into_array()),
            cuda_ctx.execution_ctx(),
        )?;

        let mut device_patches = load_device_patches(&patches, &mut cuda_ctx).await?;
        slice_device_patches(range, &mut device_patches);

        let chunk_offsets =
            Buffer::<u32>::from_byte_buffer(device_patches.chunk_offsets.to_host().await);
        let window = &chunk_offsets.as_slice()
            [device_patches.first_chunk..device_patches.first_chunk + device_patches.n_chunks];
        assert_eq!(window, expected_chunk_offsets.as_slice());
        assert_eq!(device_patches.first_chunk, expected_first_chunk);
        assert_eq!(device_patches.n_chunks, expected_chunk_offsets.len());
        assert_eq!(device_patches.offset, expected_offset);
        assert_eq!(device_patches.offset_within_chunk, 0);

        Ok(())
    }

    #[rstest::rstest]
    #[case::u8(PrimitiveArray::from_iter([0u8, 1, 2, 3, 4, 5]).into_array())]
    #[case::u16(PrimitiveArray::from_iter([0u16, 1, 2, 3, 4, 5]).into_array())]
    #[case::u64(PrimitiveArray::from_iter([0u64, 1, 2, 3, 4, 5]).into_array())]
    #[crate::test]
    async fn test_slice_device_patches_chunk_offset_widths(
        #[case] chunk_offsets: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let indices = PrimitiveArray::from_iter([100u32, 1100, 2100, 3100, 4100]);
        let values = PrimitiveArray::from_iter([10u32, 11, 12, 13, 14]);
        let patches = Patches::new(
            5120,
            0,
            indices.into_array(),
            values.into_array(),
            Some(chunk_offsets.clone()),
            cuda_ctx.execution_ctx(),
        )?;

        let mut device_patches = load_device_patches(&patches, &mut cuda_ctx).await?;
        slice_device_patches(1024..3000, &mut device_patches);

        let actual = PrimitiveArray::from_buffer_handle(
            BufferHandle::new_host(device_patches.chunk_offsets.to_host().await),
            device_patches.chunk_offset_ptype,
            NonNullable,
        )
        .into_array();
        assert_arrays_eq!(actual, chunk_offsets, &mut ctx);
        assert_eq!(device_patches.first_chunk, 1);
        assert_eq!(device_patches.n_chunks, 3);
        assert_eq!(device_patches.offset, 1024);
        assert_eq!(device_patches.offset_within_chunk, 0);

        Ok(())
    }
}
