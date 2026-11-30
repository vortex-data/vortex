// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! GPU patch loading for fused CUDA exception patching.

use std::mem::size_of;
use std::ops::Range;

use num_traits::ToPrimitive;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::buffer::Buffer;
use vortex::buffer::BufferMut;
use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches::Patches;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::kernel::patches::gpu::GPUPatches;
use crate::kernel::patches::gpu::PATCH_DERIVE_INDICES_BASE;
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
    pub(crate) n_chunks: usize,
    /// Base patch index for chunk offsets when indices/values remain unsliced.
    /// `None` means derive it in the kernel via `PATCH_DERIVE_INDICES_BASE`.
    pub(crate) indices_base: Option<usize>,
}

fn decode_first_chunk_offset(buf: &ByteBuffer, ptype: PType) -> VortexResult<usize> {
    if buf.is_empty() {
        return Ok(0);
    }
    let width = ptype.byte_width();
    vortex_ensure!(
        buf.len() >= width,
        "chunk_offsets buffer shorter than one {ptype} element"
    );
    match ptype {
        PType::U8 => Ok(usize::from(buf[0])),
        PType::U16 => Ok(usize::from(u16::from_le_bytes([buf[0], buf[1]]))),
        PType::U32 => usize::try_from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
            .map_err(|_| vortex_err!("chunk offset does not fit in usize")),
        PType::U64 => {
            let bytes: [u8; 8] = buf[..8]
                .try_into()
                .map_err(|_| vortex_err!("chunk_offsets buffer shorter than u64"))?;
            usize::try_from(u64::from_le_bytes(bytes))
                .map_err(|_| vortex_err!("chunk offset does not fit in usize"))
        }
        _ => vortex_bail!("Invalid PType for chunk_offsets: {ptype:?}"),
    }
}

async fn read_first_chunk_offset(
    chunk_offsets: &BufferHandle,
    ptype: PType,
    n_chunks: usize,
) -> VortexResult<usize> {
    if n_chunks == 0 {
        return Ok(0);
    }
    if let Some(host_buf) = chunk_offsets.as_host_opt() {
        return decode_first_chunk_offset(host_buf, ptype);
    }
    let width = ptype.byte_width();
    vortex_ensure!(
        chunk_offsets.len() >= width,
        "chunk_offsets buffer shorter than one {ptype} element"
    );
    let first_elem = chunk_offsets.slice(0..width).try_to_host()?.await?;
    decode_first_chunk_offset(&first_elem, ptype)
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

    // Load indices - must be converted to u32 for GPU use
    let indices = patches
        .indices()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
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

    // Capture `indices_base` for free while `chunk_offsets` is still on the host; device-resident
    // `chunk_offsets` stay `None` so unsliced loads derive the base on the GPU and only
    // `slice_device_patches` performs a 1-element D2H read.
    let indices_base = if let Some(host_buf) = chunk_offsets.as_host_opt() {
        let first_chunk_offset = if n_chunks == 0 {
            0
        } else {
            decode_first_chunk_offset(host_buf, chunk_offset_ptype)?
        };
        Some(
            first_chunk_offset
                .checked_add(offset_within_chunk)
                .ok_or_else(|| vortex_err!("patch indices_base overflow"))?,
        )
    } else {
        None
    };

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
        n_chunks,
        indices_base,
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
    // n_chunks must match the chunk_offsets array length, not array_len / 1024.
    // When patches are sliced, chunk_offsets is sliced to only include chunks
    // overlapping the slice range — matching the CPU's patch_chunk which uses
    // chunk_offsets_slice.len().
    gpu_patches.n_chunks = dp.n_chunks as u32;
    gpu_patches.indices_base = dp
        .indices_base
        .map_or(PATCH_DERIVE_INDICES_BASE, |base| base as u32);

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
/// With `patch_range`, slices only `chunk_offsets` while preserving `indices_base` so the kernel
/// can keep using the original `indices` and `values` buffers without slicing them.
///
/// Returns the device pointer and all buffer handles that must be kept alive for the kernel launch.
pub(crate) async fn load_patches_to_gpu(
    patches: &Patches,
    patch_range: Option<Range<usize>>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(u64, Vec<BufferHandle>)> {
    let mut device_patches = load_device_patches(patches, ctx).await?;

    if let Some(patch_range) = patch_range {
        slice_device_patches(patch_range, &mut device_patches).await?;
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

pub(crate) async fn slice_device_patches(
    patch_range: Range<usize>,
    device_patches: &mut DevicePatches,
) -> VortexResult<()> {
    let base_offset = device_patches.offset;
    let offset = base_offset.saturating_add(patch_range.start);

    if patch_range.is_empty() {
        device_patches.chunk_offsets = device_patches.chunk_offsets.slice(0..0);
        device_patches.n_chunks = 0;
        device_patches.num_patches = 0;
        device_patches.offset = offset;
        device_patches.offset_within_chunk = 0;
        device_patches.indices_base = Some(0);
        return Ok(());
    }

    let chunk_relative_offset = base_offset % PATCH_CHUNK_SIZE;
    let start = chunk_relative_offset.saturating_add(patch_range.start) / PATCH_CHUNK_SIZE;
    let chunk_end = chunk_relative_offset
        .saturating_add(patch_range.end)
        .div_ceil(PATCH_CHUNK_SIZE);
    let end = chunk_end.saturating_add(1).min(device_patches.n_chunks);
    if start < end {
        if device_patches.indices_base.is_none() {
            let first_chunk_offset = read_first_chunk_offset(
                &device_patches.chunk_offsets,
                device_patches.chunk_offset_ptype,
                device_patches.n_chunks,
            )
            .await?;
            let indices_base = first_chunk_offset
                .checked_add(device_patches.offset_within_chunk)
                .ok_or_else(|| vortex_err!("patch indices_base overflow"))?;
            device_patches.indices_base = Some(indices_base);
        }

        let width = device_patches.chunk_offset_ptype.byte_width();
        device_patches.chunk_offsets = device_patches
            .chunk_offsets
            .slice(start * width..end * width);
        device_patches.n_chunks = end - start;
    } else {
        device_patches.chunk_offsets = device_patches.chunk_offsets.slice(0..0);
        device_patches.n_chunks = 0;
        device_patches.num_patches = 0;
        device_patches.indices_base = Some(0);
    }

    // Keep indices/values unsliced and preserve `indices_base` derived from the pre-slice
    // first chunk offset. This is a conservative chunk-aligned patch view for lookup-style
    // consumers: patches outside `patch_range` may be scanned, but their indices cannot match
    // positions inside the range.
    device_patches.offset = offset;
    device_patches.offset_within_chunk = 0;
    Ok(())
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
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::PType;
    use vortex::session::VortexSession;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::patches::Patches;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::decode_first_chunk_offset;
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

    #[test]
    fn test_decode_first_chunk_offset_widths() -> VortexResult<()> {
        assert_eq!(
            decode_first_chunk_offset(&ByteBuffer::empty(), PType::U32)?,
            0
        );
        assert_eq!(
            decode_first_chunk_offset(&ByteBuffer::copy_from([7u8, 12]), PType::U8)?,
            7
        );
        assert_eq!(
            decode_first_chunk_offset(&ByteBuffer::copy_from(300u16.to_le_bytes()), PType::U16)?,
            300
        );
        assert_eq!(
            decode_first_chunk_offset(&ByteBuffer::copy_from(70_000u32.to_le_bytes()), PType::U32)?,
            70_000
        );
        assert_eq!(
            decode_first_chunk_offset(&ByteBuffer::copy_from(90_000u64.to_le_bytes()), PType::U64)?,
            90_000
        );
        assert!(decode_first_chunk_offset(&ByteBuffer::copy_from([1u8, 2]), PType::U32).is_err());

        Ok(())
    }

    #[rstest::rstest]
    #[case::same_chunk_0_nonzero_within(100..3000, 150..800, false, 250, 1, vec![0, 3])]
    #[case::same_chunk_1_nonzero_base_and_within(1200..4500, 400..1500, false, 1600, 4, vec![3, 6, 8])]
    #[case::cross_chunk_host(1200..4500, 1000..2200, false, 2200, 4, vec![6, 8, 9])]
    #[case::cross_chunk_device_chunk_offsets(1200..4500, 1000..2200, true, 2200, 4, vec![6, 8, 9])]
    #[case::empty_slice(1200..4500, 400..400, false, 1600, 0, vec![])]
    #[crate::test]
    async fn test_slice_device_patches_cpu_sliced(
        #[case] range1: Range<usize>,
        #[case] range2: Range<usize>,
        #[case] device_resident_chunk_offsets: bool,
        #[case] expected_offset: usize,
        #[case] expected_indices_base: usize,
        #[case] expected_chunk_offsets: Vec<u32>,
    ) -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let orig = build_multi_chunk_patches(cuda_ctx.execution_ctx())?;
        let cpu_sliced = orig
            .slice(range1, cuda_ctx.execution_ctx())?
            .ok_or_else(|| vortex_err!("first slice should retain patches"))?;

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
        assert_eq!(
            device_patches.indices_base.is_none(),
            device_resident_chunk_offsets
        );
        slice_device_patches(range2.clone(), &mut device_patches).await?;

        let chunk_offsets =
            Buffer::<u32>::from_byte_buffer(device_patches.chunk_offsets.to_host().await);
        assert_eq!(chunk_offsets.as_slice(), expected_chunk_offsets.as_slice());
        assert_eq!(device_patches.n_chunks, expected_chunk_offsets.len());
        assert_eq!(device_patches.offset, expected_offset);
        assert_eq!(device_patches.offset_within_chunk, 0);
        assert_eq!(device_patches.indices_base, Some(expected_indices_base));
        if range2.is_empty() {
            assert_eq!(device_patches.num_patches, 0);
        }

        Ok(())
    }

    #[crate::test]
    async fn test_load_device_patches_nonzero_base_below_chunk_size() -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let indices = PrimitiveArray::from_iter([200u32, 900, 1050, 1500, 1900]).into_array();
        let values = PrimitiveArray::from_iter([20u32, 30, 40, 50, 60]).into_array();
        let host_co = PrimitiveArray::from_iter([5u32, 8, 11]);
        let device_co = PrimitiveArray::from_buffer_handle(
            cuda_ctx.ensure_on_device(host_co.buffer_handle().clone())?,
            PType::U32,
            NonNullable,
        )
        .into_array();

        // Device-resident chunk_offsets with offset < PATCH_CHUNK_SIZE and nonzero base.
        // SAFETY: `indices` is strictly sorted within `[100, 3000)` and matches `values` in
        // length; `device_co` is a non-nullable monotonic u32 chunk_offsets array spanning the 3
        // chunks of `[100, 3000)` with `offset_within_chunk = 1`.
        let patches =
            unsafe { Patches::new_unchecked(2900, 100, indices, values, Some(device_co), Some(1)) };

        let mut device_patches = load_device_patches(&patches, &mut cuda_ctx).await?;
        assert_eq!(device_patches.indices_base, None);

        slice_device_patches(1000..2000, &mut device_patches).await?;
        let chunk_offsets =
            Buffer::<u32>::from_byte_buffer(device_patches.chunk_offsets.to_host().await);
        assert_eq!(chunk_offsets.as_slice(), &[8u32, 11]);
        assert_eq!(device_patches.offset, 1100);
        assert_eq!(device_patches.offset_within_chunk, 0);
        assert_eq!(device_patches.indices_base, Some(6));

        Ok(())
    }

    #[rstest::rstest]
    #[case::full_range(0..5120, 0, vec![0, 1, 2, 3, 4, 5])]
    #[case::single_first_chunk(0..1024, 0, vec![0, 1])]
    #[case::partial_first_chunk(100..3000, 100, vec![0, 1, 2, 3])]
    #[case::chunk_aligned_start(1024..3000, 1024, vec![1, 2, 3])]
    #[case::single_middle_chunk(2048..3072, 2048, vec![2, 3])]
    #[case::middle_of_chunks(1500..2800, 1500, vec![1, 2, 3])]
    #[case::skip_first_chunks(3072..4500, 3072, vec![3, 4, 5])]
    #[case::tail_chunk(4500..5000, 4500, vec![4, 5])]
    #[crate::test]
    async fn test_slice_device_patches(
        #[case] range: Range<usize>,
        #[case] expected_offset: usize,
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
        slice_device_patches(range, &mut device_patches).await?;

        let chunk_offsets =
            Buffer::<u32>::from_byte_buffer(device_patches.chunk_offsets.to_host().await);
        assert_eq!(chunk_offsets.as_slice(), expected_chunk_offsets.as_slice());
        assert_eq!(device_patches.n_chunks, expected_chunk_offsets.len());
        assert_eq!(device_patches.offset, expected_offset);
        assert_eq!(device_patches.offset_within_chunk, 0);
        assert_eq!(device_patches.indices_base, Some(0));

        Ok(())
    }

    #[rstest::rstest]
    #[case::u8(
        PrimitiveArray::from_iter([0u8, 1, 2, 3, 4, 5]).into_array(),
        PrimitiveArray::from_iter([1u8, 2, 3]).into_array()
    )]
    #[case::u16(
        PrimitiveArray::from_iter([0u16, 1, 2, 3, 4, 5]).into_array(),
        PrimitiveArray::from_iter([1u16, 2, 3]).into_array()
    )]
    #[case::u64(
        PrimitiveArray::from_iter([0u64, 1, 2, 3, 4, 5]).into_array(),
        PrimitiveArray::from_iter([1u64, 2, 3]).into_array()
    )]
    #[crate::test]
    async fn test_slice_device_patches_chunk_offset_widths(
        #[case] chunk_offsets: ArrayRef,
        #[case] expected: ArrayRef,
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
            Some(chunk_offsets),
            cuda_ctx.execution_ctx(),
        )?;

        let mut device_patches = load_device_patches(&patches, &mut cuda_ctx).await?;
        slice_device_patches(1024..3000, &mut device_patches).await?;

        let actual = PrimitiveArray::from_buffer_handle(
            BufferHandle::new_host(device_patches.chunk_offsets.to_host().await),
            device_patches.chunk_offset_ptype,
            NonNullable,
        )
        .into_array();
        assert_arrays_eq!(actual, expected, &mut ctx);
        assert_eq!(device_patches.n_chunks, 3);
        assert_eq!(device_patches.offset, 1024);
        assert_eq!(device_patches.offset_within_chunk, 0);
        assert_eq!(device_patches.indices_base, Some(0));

        Ok(())
    }
}
