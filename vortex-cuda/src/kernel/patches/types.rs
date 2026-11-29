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
    /// Value of `chunk_offsets[0]` when loaded, preserved across `slice_device_patches`
    /// so dropping leading chunks keeps the original `indices`/`values` base intact.
    chunk_offsets_base: usize,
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
    offset: usize,
) -> VortexResult<usize> {
    if n_chunks == 0 {
        return Ok(0);
    }
    if let Some(host_buf) = chunk_offsets.as_host_opt() {
        return decode_first_chunk_offset(host_buf, ptype);
    }
    // Relies on the `Patches::new` / `Patches::slice` invariant that chunk 0 of
    // the root `Patches` starts at patch index 0, so `offset < PATCH_CHUNK_SIZE`
    // implies `chunk_offsets[0] == 0` and avoids a device-to-host read on the
    // common path.
    if offset < PATCH_CHUNK_SIZE {
        return Ok(0);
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
/// Pass `need_chunk_offsets_base = true` only when the returned [`DevicePatches`] will be sliced
/// via [`slice_device_patches`], avoiding an extra device-to-host read for non-slicing callers
/// when `chunk_offsets` is already device-resident at `offset >= PATCH_CHUNK_SIZE`.
///
/// # Errors
///
/// If the patches do not have `chunk_offsets`. They have been written by
/// default in new Vortex files since 0.54.0.
pub(crate) async fn load_device_patches(
    patches: &Patches,
    need_chunk_offsets_base: bool,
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

    let chunk_offsets_base = if need_chunk_offsets_base {
        read_first_chunk_offset(&chunk_offsets, chunk_offset_ptype, n_chunks, offset).await?
    } else {
        0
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
        indices_base: None,
        chunk_offsets_base,
    })
}

#[expect(clippy::cast_possible_truncation)]
fn gpu_patches_descriptor(dp: &DevicePatches) -> VortexResult<GPUPatches> {
    // Zero-initialize to avoid uninitialized padding bytes (e.g. between
    // chunk_offset_type and indices) which would be UB when serialized.
    let mut gpu_patches: GPUPatches = unsafe { std::mem::zeroed() };
    gpu_patches.chunk_offset_type = ptype_to_chunk_offset_type(dp.chunk_offset_ptype)?;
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
    Ok(gpu_patches)
}

/// Build a [`GPUPatches`] struct from [`DevicePatches`], serialize it to bytes, and upload to the
/// device. Returns the device pointer and a buffer handle that must be kept alive for the kernel
/// launch.
fn build_gpu_patches(
    dp: &DevicePatches,
    ctx: &CudaExecutionCtx,
) -> VortexResult<(BufferHandle, u64)> {
    let mut gpu_patches = gpu_patches_descriptor(dp)?;
    let stream = ctx.stream();
    gpu_patches.chunk_offsets = dp.chunk_offsets.cuda_device_ptr(stream)? as _;
    gpu_patches.indices = dp.indices.cuda_device_ptr(stream)? as _;
    gpu_patches.values = dp.values.cuda_device_ptr(stream)? as _;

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
    let ptr = gpu_buf.cuda_device_ptr(stream)?;
    Ok((gpu_buf, ptr))
}

/// Transfers patches to the GPU and builds a [`GPUPatches`] descriptor.
///
/// With `patch_range`, slices only `chunk_offsets` and sets `indices_base` so the kernel can keep
/// using the original `indices` and `values` buffers without slicing them. Avoids device-to-host
/// reads except for the single leading chunk offset when `chunk_offsets` is already device-resident
/// at `offset >= PATCH_CHUNK_SIZE`.
///
/// Returns the device pointer and all buffer handles that must be kept alive for the kernel launch.
pub(crate) async fn load_patches_to_gpu(
    patches: &Patches,
    patch_range: Option<Range<usize>>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(u64, Vec<BufferHandle>)> {
    let mut device_patches = load_device_patches(patches, patch_range.is_some(), ctx).await?;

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
    let base_offset = device_patches.offset;
    let offset = base_offset.saturating_add(patch_range.start);
    let indices_base = device_patches
        .indices_base
        .unwrap_or(device_patches.chunk_offsets_base + device_patches.offset_within_chunk);

    if patch_range.is_empty() {
        device_patches.chunk_offsets = device_patches.chunk_offsets.slice(0..0);
        device_patches.n_chunks = 0;
        device_patches.num_patches = 0;
        device_patches.offset = offset;
        device_patches.offset_within_chunk = 0;
        device_patches.indices_base = Some(indices_base);
        return;
    }

    let chunk_relative_offset = base_offset % PATCH_CHUNK_SIZE;
    let start = chunk_relative_offset.saturating_add(patch_range.start) / PATCH_CHUNK_SIZE;
    let chunk_end = chunk_relative_offset
        .saturating_add(patch_range.end)
        .div_ceil(PATCH_CHUNK_SIZE);
    let end = chunk_end.saturating_add(1).min(device_patches.n_chunks);
    if start < end {
        let width = device_patches.chunk_offset_ptype.byte_width();
        device_patches.chunk_offsets = device_patches
            .chunk_offsets
            .slice(start * width..end * width);
        device_patches.n_chunks = end - start;
    } else {
        device_patches.chunk_offsets = device_patches.chunk_offsets.slice(0..0);
        device_patches.n_chunks = 0;
        device_patches.num_patches = 0;
    }

    // Keep indices/values unsliced. This is a conservative chunk-aligned
    // patch view for lookup-style consumers: patches outside `patch_range` may be
    // scanned, but their indices cannot match positions inside the range.
    device_patches.offset = offset;
    device_patches.offset_within_chunk = 0;
    device_patches.indices_base = Some(indices_base);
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
    use vortex_array::patches::PATCH_CHUNK_SIZE;
    use vortex_array::patches::Patches;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::DevicePatches;
    use super::build_gpu_patches;
    use super::decode_first_chunk_offset;
    use super::gpu_patches_descriptor;
    use super::load_device_patches;
    use super::slice_device_patches;
    use crate::CudaSession;
    use crate::kernel::patches::gpu::ChunkOffsetType;
    use crate::kernel::patches::gpu::ChunkOffsetType_CO_U8;
    use crate::kernel::patches::gpu::ChunkOffsetType_CO_U16;
    use crate::kernel::patches::gpu::ChunkOffsetType_CO_U32;
    use crate::kernel::patches::gpu::ChunkOffsetType_CO_U64;
    use crate::kernel::patches::gpu::PATCH_DERIVE_INDICES_BASE;
    use crate::kernel::patches::ptype_to_chunk_offset_type;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn build_multi_chunk_patches(
        chunk_offsets: ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Patches> {
        let indices = PrimitiveArray::from_iter([
            50u32, 200, 900, // chunk 0: 3 patches
            1050, 1500, 1900, // chunk 1: 3 patches
            2100, 2600, // chunk 2: 2 patches
            3100, // chunk 3: 1 patch
            4100, 4900, // chunk 4: 2 patches
        ]);
        let values = PrimitiveArray::from_iter([10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]);
        Patches::new(
            5120,
            0,
            indices.into_array(),
            values.into_array(),
            Some(chunk_offsets),
            ctx,
        )
    }

    fn host_device_patches(
        patches: &Patches,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<DevicePatches> {
        let co = patches
            .chunk_offsets()
            .as_ref()
            .ok_or_else(|| vortex_err!("expected chunk_offsets"))?
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let chunk_offset_ptype = co.ptype();
        let n_chunks = co.len();
        let chunk_offsets = co.buffer_handle().clone();
        let chunk_offsets_base = if n_chunks == 0 {
            0
        } else {
            decode_first_chunk_offset(&chunk_offsets.to_host_sync(), chunk_offset_ptype)?
        };
        let indices = patches
            .indices()
            .clone()
            .execute::<PrimitiveArray>(ctx)?
            .buffer_handle()
            .clone();
        let values = patches
            .values()
            .clone()
            .execute::<PrimitiveArray>(ctx)?
            .buffer_handle()
            .clone();
        Ok(DevicePatches {
            chunk_offsets,
            chunk_offset_ptype,
            indices,
            values,
            offset: patches.offset(),
            offset_within_chunk: patches.offset_within_chunk().unwrap_or_default(),
            num_patches: patches.num_patches(),
            n_chunks,
            indices_base: None,
            chunk_offsets_base,
        })
    }

    fn read_chunk_offsets_as_u32(
        chunk_offsets: &BufferHandle,
        chunk_offset_type: ChunkOffsetType,
    ) -> VortexResult<Vec<u32>> {
        let bytes = chunk_offsets.to_host_sync();
        match chunk_offset_type {
            t if t == ChunkOffsetType_CO_U8 => {
                Ok(bytes.iter().map(|&val| u32::from(val)).collect())
            }
            t if t == ChunkOffsetType_CO_U16 => Ok(Buffer::<u16>::from_byte_buffer(bytes)
                .as_slice()
                .iter()
                .map(|&val| u32::from(val))
                .collect()),
            t if t == ChunkOffsetType_CO_U32 => {
                Ok(Buffer::<u32>::from_byte_buffer(bytes).as_slice().to_vec())
            }
            t if t == ChunkOffsetType_CO_U64 => Buffer::<u64>::from_byte_buffer(bytes)
                .as_slice()
                .iter()
                .map(|&val| {
                    u32::try_from(val).map_err(|_| vortex_err!("chunk offset overflows u32"))
                })
                .collect(),
            other => Err(vortex_err!("unexpected chunk_offset_type {other}")),
        }
    }

    /// Mirrors `PatchesCursor` (`patches.cuh`) and `scatter_patches_range` (`dynamic_dispatch.cu`),
    /// returning `(logical_pos, value)` pairs applied within `0..range_len` and asserting every
    /// chunk cursor stays within `[0, PATCH_CHUNK_SIZE)`.
    fn simulate_gpu_patches_in_range(
        dp: &DevicePatches,
        range_len: usize,
    ) -> VortexResult<Vec<(usize, u32)>> {
        if range_len == 0 {
            return Ok(Vec::new());
        }
        let gpu = gpu_patches_descriptor(dp)?;
        let chunk_offsets = read_chunk_offsets_as_u32(&dp.chunk_offsets, gpu.chunk_offset_type)?;
        let indices = Buffer::<u32>::from_byte_buffer(dp.indices.to_host_sync());
        let values = Buffer::<u32>::from_byte_buffer(dp.values.to_host_sync());

        let fl_chunk = PATCH_CHUNK_SIZE;
        let original_start = gpu.offset as usize;
        let original_end = original_start + range_len;
        let patch_chunk_start = original_start / fl_chunk;
        let first_chunk = original_start / fl_chunk;
        let last_chunk = (original_end - 1) / fl_chunk;

        let mut applied = Vec::new();
        for original_chunk in first_chunk..=last_chunk {
            let chunk = original_chunk - patch_chunk_start;
            if chunk >= gpu.n_chunks as usize {
                continue;
            }
            let indices_base = if gpu.indices_base == PATCH_DERIVE_INDICES_BASE {
                chunk_offsets[0] + gpu.offset_within_chunk
            } else {
                gpu.indices_base
            };

            let start_idx = chunk_offsets[chunk].saturating_sub(indices_base) as usize;
            let raw_end_idx = if chunk + 1 < gpu.n_chunks as usize {
                chunk_offsets[chunk + 1].saturating_sub(indices_base) as usize
            } else {
                gpu.num_patches as usize
            };
            let end_idx = raw_end_idx.min(gpu.num_patches as usize).max(start_idx);

            let chunk_base = chunk * fl_chunk + original_start - (original_start % fl_chunk);
            for patch_idx in start_idx..end_idx {
                let raw_index = indices.as_slice()[patch_idx] as usize;
                assert!(
                    raw_index >= chunk_base && raw_index - chunk_base < fl_chunk,
                    "chunk {chunk} yielded out-of-chunk patch index {raw_index} for chunk_base {chunk_base}"
                );
                let within_chunk = raw_index - chunk_base;
                let original_pos = original_chunk * fl_chunk + within_chunk;
                if original_pos >= original_start && original_pos < original_end {
                    applied.push((original_pos - original_start, values.as_slice()[patch_idx]));
                }
            }
        }
        Ok(applied)
    }

    fn cpu_patches_in_range(
        patches: Option<&Patches>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<(usize, u32)>> {
        let Some(patches) = patches else {
            return Ok(Vec::new());
        };
        let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let values = patches.values().clone().execute::<PrimitiveArray>(ctx)?;
        Ok(indices
            .as_slice::<u32>()
            .iter()
            .zip(values.as_slice::<u32>())
            .map(|(&idx, &val)| (idx as usize - patches.offset(), val))
            .collect())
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
    #[case::same_chunk_0_nonzero_within(100..3000, 150..800)]
    #[case::same_chunk_1_nonzero_base_and_within(1200..4500, 400..1500)]
    #[case::cross_chunk_slice_of_slice(1200..4500, 1000..2200)]
    #[case::cross_chunk_aligned_boundary(1200..4500, 848..1872)]
    #[case::cross_chunk_to_last_chunk(1200..4500, 2900..3300)]
    #[case::same_chunk_zero_remaining_patches(950..3000, 0..70)]
    #[case::cross_chunk_no_patches_in_range(1200..4500, 1600..1800)]
    #[case::empty_slice_of_slice(1200..4500, 400..400)]
    #[case::out_of_range_slice_of_slice(1200..3000, 2500..3000)]
    fn test_slice_device_patches_cpu_sliced_matches_cpu_slice(
        #[case] range1: Range<usize>,
        #[case] range2: Range<usize>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let orig = build_multi_chunk_patches(
            PrimitiveArray::from_iter([0u32, 3, 6, 8, 9]).into_array(),
            &mut ctx,
        )?;
        let cpu_sliced = orig
            .slice(range1, &mut ctx)?
            .ok_or_else(|| vortex_err!("first slice should retain patches"))?;

        let expected_base = cpu_sliced.chunk_offset_at(0, &mut ctx)?
            + cpu_sliced.offset_within_chunk().unwrap_or_default();

        let mut gpu_dp = host_device_patches(&cpu_sliced, &mut ctx)?;
        slice_device_patches(range2.clone(), &mut gpu_dp);

        let gpu_desc = gpu_patches_descriptor(&gpu_dp)?;
        assert_eq!(gpu_desc.offset as usize, cpu_sliced.offset() + range2.start);
        assert_eq!(gpu_desc.offset_within_chunk, 0);
        assert_eq!(gpu_desc.indices_base as usize, expected_base);
        assert_eq!(gpu_dp.indices_base, Some(expected_base));
        assert_eq!(
            gpu_desc.chunk_offset_type,
            ptype_to_chunk_offset_type(PType::U32)?
        );

        if range2.is_empty() || range2.start >= cpu_sliced.array_len() {
            assert_eq!(gpu_desc.n_chunks, 0);
            assert_eq!(gpu_desc.num_patches, 0);
        }

        let gpu_applied = simulate_gpu_patches_in_range(&gpu_dp, range2.len())?;

        if range2.end <= cpu_sliced.array_len() {
            let cpu_double_sliced = cpu_sliced.slice(range2.clone(), &mut ctx)?;
            let expected = cpu_patches_in_range(cpu_double_sliced.as_ref(), &mut ctx)?;
            assert_eq!(gpu_applied, expected);

            if let Some(cpu_double_sliced) = cpu_double_sliced {
                let cpu_dp = host_device_patches(&cpu_double_sliced, &mut ctx)?;
                let cpu_desc = gpu_patches_descriptor(&cpu_dp)?;
                assert_eq!(cpu_desc.indices_base, PATCH_DERIVE_INDICES_BASE);
                assert_eq!(cpu_desc.offset, gpu_desc.offset);
                let cpu_simulated = simulate_gpu_patches_in_range(&cpu_dp, range2.len())?;
                assert_eq!(gpu_applied, cpu_simulated);
            }
        } else {
            assert!(gpu_applied.is_empty());
        }

        Ok(())
    }

    #[rstest::rstest]
    #[case::u8(PrimitiveArray::from_iter([0u8, 3, 6, 8, 9]).into_array(), PType::U8)]
    #[case::u16(PrimitiveArray::from_iter([0u16, 3, 6, 8, 9]).into_array(), PType::U16)]
    #[case::u32(PrimitiveArray::from_iter([0u32, 3, 6, 8, 9]).into_array(), PType::U32)]
    #[case::u64(PrimitiveArray::from_iter([0u64, 3, 6, 8, 9]).into_array(), PType::U64)]
    fn test_slice_device_patches_cpu_sliced_chunk_offset_widths(
        #[case] chunk_offsets: ArrayRef,
        #[case] expected_ptype: PType,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let orig = build_multi_chunk_patches(chunk_offsets, &mut ctx)?;
        let cpu_sliced = orig
            .slice(1200..4500, &mut ctx)?
            .ok_or_else(|| vortex_err!("first slice should retain patches"))?;
        let range2 = 1000..2200;

        let mut gpu_dp = host_device_patches(&cpu_sliced, &mut ctx)?;
        slice_device_patches(range2.clone(), &mut gpu_dp);

        let gpu_desc = gpu_patches_descriptor(&gpu_dp)?;
        assert_eq!(
            gpu_desc.chunk_offset_type,
            ptype_to_chunk_offset_type(expected_ptype)?
        );
        assert_eq!(gpu_desc.offset, 2200);
        assert_eq!(gpu_desc.offset_within_chunk, 0);
        assert_eq!(gpu_desc.indices_base, 4);

        let cpu_double_sliced = cpu_sliced.slice(range2.clone(), &mut ctx)?;
        let expected = cpu_patches_in_range(cpu_double_sliced.as_ref(), &mut ctx)?;
        let actual = simulate_gpu_patches_in_range(&gpu_dp, range2.len())?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest::rstest]
    #[case::unsliced_cross_then_cross(None, 1200..4500, 1000..2200)]
    #[case::unsliced_same_then_cross(None, 100..4500, 1500..3200)]
    #[case::cpu_sliced_same_then_cross(Some(1200..4500), 400..2500, 600..1800)]
    #[case::cpu_sliced_cross_then_same(Some(100..4500), 1100..4000, 400..1500)]
    #[case::cpu_sliced_cross_then_empty(Some(1200..4500), 1000..2200, 300..300)]
    fn test_slice_device_patches_back_to_back(
        #[case] cpu_range: Option<Range<usize>>,
        #[case] gpu_range1: Range<usize>,
        #[case] gpu_range2: Range<usize>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let orig = build_multi_chunk_patches(
            PrimitiveArray::from_iter([0u32, 3, 6, 8, 9]).into_array(),
            &mut ctx,
        )?;
        let base_patches = match cpu_range {
            Some(range) => orig
                .slice(range, &mut ctx)?
                .ok_or_else(|| vortex_err!("initial CPU slice should retain patches"))?,
            None => orig,
        };

        let expected_base = base_patches.chunk_offset_at(0, &mut ctx)?
            + base_patches.offset_within_chunk().unwrap_or_default();

        let mut gpu_dp = host_device_patches(&base_patches, &mut ctx)?;
        slice_device_patches(gpu_range1.clone(), &mut gpu_dp);
        slice_device_patches(gpu_range2.clone(), &mut gpu_dp);

        let expected_offset = base_patches.offset() + gpu_range1.start + gpu_range2.start;
        let gpu_desc = gpu_patches_descriptor(&gpu_dp)?;
        assert_eq!(gpu_desc.offset as usize, expected_offset);
        assert_eq!(gpu_desc.offset_within_chunk, 0);
        assert_eq!(gpu_desc.indices_base as usize, expected_base);

        let actual = simulate_gpu_patches_in_range(&gpu_dp, gpu_range2.len())?;
        let cpu_after_first = base_patches.slice(gpu_range1, &mut ctx)?;
        let cpu_after_second = match &cpu_after_first {
            Some(patches) => patches.slice(gpu_range2.clone(), &mut ctx)?,
            None => None,
        };
        let expected = cpu_patches_in_range(cpu_after_second.as_ref(), &mut ctx)?;
        assert_eq!(actual, expected);

        if gpu_range2.is_empty() {
            assert_eq!(gpu_desc.n_chunks, 0);
            assert_eq!(gpu_desc.num_patches, 0);
        }

        Ok(())
    }

    #[rstest::rstest]
    #[case::same_chunk(1200..4500, 400..1500, false)]
    #[case::cross_chunk_host(1200..4500, 1000..2200, false)]
    #[case::cross_chunk_device_chunk_offsets(1200..4500, 1000..2200, true)]
    #[case::empty_slice(1200..4500, 400..400, false)]
    #[crate::test]
    async fn test_load_and_slice_cpu_sliced_device_patches(
        #[case] range1: Range<usize>,
        #[case] range2: Range<usize>,
        #[case] device_resident_chunk_offsets: bool,
    ) -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let orig = build_multi_chunk_patches(
            PrimitiveArray::from_iter([0u32, 3, 6, 8, 9]).into_array(),
            cuda_ctx.execution_ctx(),
        )?;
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
            cpu_sliced.clone()
        };

        let mut gpu_dp = load_device_patches(&patches_to_load, true, &mut cuda_ctx).await?;
        slice_device_patches(range2.clone(), &mut gpu_dp);
        let (_gpu_buf, ptr) = build_gpu_patches(&gpu_dp, &cuda_ctx)?;
        assert_ne!(ptr, 0);

        let actual = simulate_gpu_patches_in_range(&gpu_dp, range2.len())?;
        let cpu_double_sliced = cpu_sliced.slice(range2.clone(), cuda_ctx.execution_ctx())?;
        let expected = cpu_patches_in_range(cpu_double_sliced.as_ref(), cuda_ctx.execution_ctx())?;
        assert_eq!(actual, expected);

        if let Some(cpu_double_sliced) = cpu_double_sliced {
            let cpu_dp = load_device_patches(&cpu_double_sliced, false, &mut cuda_ctx).await?;
            let cpu_simulated = simulate_gpu_patches_in_range(&cpu_dp, range2.len())?;
            assert_eq!(actual, cpu_simulated);
        }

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

        let mut device_patches = load_device_patches(&patches, true, &mut cuda_ctx).await?;
        slice_device_patches(range, &mut device_patches);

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

        let mut device_patches = load_device_patches(&patches, true, &mut cuda_ctx).await?;
        slice_device_patches(1024..3000, &mut device_patches);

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
