// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA executor for ZSTD decompression using nvcomp.

use std::sync::Arc;

use async_trait::async_trait;
use tracing::debug;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::varbinview::BinaryView;
use vortex::array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex::array::buffer::BufferHandle;
use vortex::array::buffer::DeviceBuffer;
use vortex::array::vtable::child_to_validity;
use vortex::buffer::Alignment;
use vortex::buffer::BufferMut;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::encodings::zstd::Zstd;
use vortex::encodings::zstd::ZstdArray;
use vortex::encodings::zstd::ZstdArraySlotsExt;
use vortex::encodings::zstd::ZstdDataParts;
use vortex::encodings::zstd::ZstdMetadata;
use vortex::encodings::zstd::slice_views;
use vortex::encodings::zstd::try_reconstruct_views;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DevicePtrMut;
use vortex_nvcomp::sys::nvcompStatus_t;
use vortex_nvcomp::zstd as nvcomp_zstd;

use super::zstd_buffers::validate_decompress_results;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaReadGuards;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;

/// ZSTD kernel execution parameters prepared from a compressed array.
pub struct ZstdKernelPrep {
    /// Expected uncompressed size per frame on host.
    pub(crate) output_sizes: Vec<usize>,
    /// Number of frames to decompress.
    pub num_frames: usize,
    /// Size of temporary buffer for nvcomp.
    pub nvcomp_temp_buffer_size: usize,
    /// Device buffer for actual decompressed sizes (output).
    pub device_actual_sizes: CudaSlice<usize>,
    /// Device buffer for per-chunk status codes.
    pub device_statuses: CudaSlice<nvcompStatus_t>,
    /// Temporary workspace buffer for nvcomp.
    pub nvcomp_temp_buffer: CudaSlice<u8>,
    /// Contiguous output buffer for all decompressed data.
    pub device_output: CudaSlice<u8>,
    /// Handles to device memory for compressed frames (kept alive to prevent deallocation).
    pub device_frame_handles: Vec<BufferHandle>,
    /// Handle to device memory for frame pointers array.
    pub frame_ptrs_handle: BufferHandle,
    /// Handle to device memory for frame sizes array.
    pub frame_sizes_handle: BufferHandle,
    /// Handle to device memory for output sizes array.
    pub output_sizes_handle: BufferHandle,
    /// Handle to device memory for output pointers array.
    pub output_ptrs_handle: BufferHandle,
}

/// Prepares ZSTD kernel metadata and device buffers for decompression.
///
/// Returns the handles and metadata needed for kernel execution.
///
/// # Arguments
///
/// * `frames` - The compressed ZSTD frames (must not be empty)
/// * `metadata` - The compression metadata containing frame sizes
/// * `ctx` - The CUDA execution context
pub async fn zstd_kernel_prepare(
    frames: Vec<ByteBuffer>,
    metadata: &ZstdMetadata,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ZstdKernelPrep> {
    // Gather frames' metadata.
    let frame_sizes: Vec<usize> = frames.iter().map(|f| f.len()).collect();
    let output_sizes = metadata
        .frames()
        .iter()
        .map(|frame| frame.get_uncompressed_size())
        .collect::<VortexResult<Vec<_>>>()?;
    let output_size_total: usize = output_sizes.iter().sum();
    let output_size_max = output_sizes.iter().copied().max().unwrap_or(0);

    let num_frames = frames.len();

    // Temporary internal buffer size for nvCOMP ZSTD decompression.
    let nvcomp_temp_buffer_size =
        nvcomp_zstd::get_decompress_temp_size(num_frames, output_size_max, output_size_total)
            .map_err(|e| vortex_err!("nvcomp get_decompress_temp_size failed: {}", e))?;

    // Copy frames to the device.
    let device_frame_handles = frames
        .iter()
        .map(|frame| ctx.copy_to_device(frame.as_ref()))
        .collect::<VortexResult<Vec<_>>>()?;

    // Allocate contiguous output buffer for all decompressed data.
    let device_output = ctx.device_alloc::<u8>(output_size_total)?;

    // Device addresses for all compressed frames. Reads are ordered and tracked at launch time.
    let frame_ptrs = device_frame_handles
        .iter()
        .map(CudaBufferExt::cuda_device_address)
        .collect::<VortexResult<Vec<_>>>()?;

    // Build output_ptrs from output base pointer + offsets.
    let output_ptrs = {
        // The write is tracked by `record_device_output` around `decompress_async`.
        let base_ptr = device_output.device_address();
        output_sizes
            .iter()
            .scan(0u64, |offset, &size| {
                let ptr = base_ptr + *offset;
                *offset += size as u64;
                Some(ptr)
            })
            .collect::<Vec<_>>()
    };

    // Copy metadata to the device.
    let frame_ptrs_handle = ctx.copy_to_device(&frame_ptrs)?;
    let frame_sizes_handle = ctx.copy_to_device(&frame_sizes)?;
    let output_sizes_handle = ctx.copy_to_device(&output_sizes)?;
    let output_ptrs_handle = ctx.copy_to_device(&output_ptrs)?;

    // Allocate working buffers
    let device_actual_sizes: CudaSlice<usize> = ctx.device_alloc(num_frames)?;
    let device_statuses: CudaSlice<nvcompStatus_t> = ctx.device_alloc(num_frames)?;
    let nvcomp_temp_buffer: CudaSlice<u8> = ctx.device_alloc(nvcomp_temp_buffer_size)?;

    // Return handles to keep device memory alive
    Ok(ZstdKernelPrep {
        output_sizes,
        num_frames,
        nvcomp_temp_buffer_size,
        device_actual_sizes,
        device_statuses,
        nvcomp_temp_buffer,
        device_output,
        device_frame_handles,
        frame_ptrs_handle,
        frame_sizes_handle,
        output_sizes_handle,
        output_ptrs_handle,
    })
}

/// CUDA executor for ZSTD decompression using nvCOMP.
#[derive(Debug)]
pub(crate) struct ZstdExecutor;

impl ZstdExecutor {
    fn try_specialize(array: ArrayRef) -> Option<ZstdArray> {
        array.try_downcast::<Zstd>().ok()
    }
}

#[async_trait]
impl CudaExecute for ZstdExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let zstd = Self::try_specialize(array).ok_or_else(|| vortex_err!("Expected ZstdArray"))?;

        match zstd.dtype() {
            DType::Binary(_) | DType::Utf8(_) => decode_zstd(zstd, ctx).await,
            _other => {
                debug!(
                    dtype = %_other,
                    "Only Binary/Utf8 ZSTD arrays supported on GPU, falling back to CPU"
                );
                Zstd::decompress(&zstd, ctx.execution_ctx())?
                    .execute::<Canonical>(ctx.execution_ctx())
            }
        }
    }
}

async fn decode_zstd(array: ZstdArray, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
    let dtype = array.dtype().clone();
    let validity = child_to_validity(array.validity_child(), dtype.nullability());
    let ZstdDataParts {
        frames,
        metadata,
        validity,
        n_rows,
        dictionary,
        slice_start,
        slice_stop,
    } = array.into_data().into_parts(validity);

    // nvCOMP doesn't support ZSTD dictionaries.
    if dictionary.is_some() {
        return Err(vortex_err!("ZSTD dictionary not supported on GPU"));
    }

    let slice_len = slice_stop - slice_start;
    let sliced_validity = validity.slice(slice_start..slice_stop)?;
    let valid_count = sliced_validity
        .execute_mask(slice_len, ctx.execution_ctx())?
        .true_count();
    if valid_count == 0 {
        return Ok(Canonical::VarBinView(VarBinViewArray::try_new(
            BufferMut::<BinaryView>::zeroed(slice_len).freeze(),
            Arc::from([]),
            dtype,
            sliced_validity,
            ctx.execution_ctx(),
        )?));
    }

    if frames.is_empty() {
        vortex_bail!(
            "Zstd array has no compressed frames but {valid_count} of {slice_len} rows are non-null"
        );
    }

    if valid_count != slice_len {
        vortex_bail!("CUDA ZSTD decompression does not yet support arrays with nulls");
    }

    // Zstd omits nulls from the frames, including those before an all-valid slice.
    let value_start = if slice_start == 0 || validity.definitely_no_nulls() {
        slice_start
    } else {
        validity
            .slice(0..slice_start)?
            .execute_mask(slice_start, ctx.execution_ctx())?
            .true_count()
    };

    let mut exec = zstd_kernel_prepare(frames, &metadata, ctx).await?;

    let stream = ctx.stream();
    let mut guards = CudaReadGuards::with_capacity(exec.device_frame_handles.len() + 8);
    for handle in &exec.device_frame_handles {
        guards.track_read(handle, stream)?;
    }

    let frame_ptrs_ptr = guards.track_read(&exec.frame_ptrs_handle, stream)?;
    let frame_sizes_ptr = guards.track_read(&exec.frame_sizes_handle, stream)?;
    let output_sizes_ptr = guards.track_read(&exec.output_sizes_handle, stream)?;
    let output_ptrs_ptr = guards.track_read(&exec.output_ptrs_handle, stream)?;

    // Track writes to the output allocation at the actual enqueue point.
    // This guard intentionally outlives the pointer-metadata construction above.
    let (_device_output_ptr, record_device_output) = exec
        .device_output
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("nvcomp output pointer: {e}"))?;
    guards.push(record_device_output);
    let (device_actual_sizes_ptr, record_actual_sizes) = exec
        .device_actual_sizes
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("nvcomp actual sizes pointer: {e}"))?;
    guards.push(record_actual_sizes);
    let (nvcomp_temp_buffer_ptr, record_temp) = exec
        .nvcomp_temp_buffer
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("nvcomp temporary buffer pointer: {e}"))?;
    guards.push(record_temp);
    let (device_statuses_ptr, record_statuses) = exec
        .device_statuses
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("nvcomp statuses pointer: {e}"))?;
    guards.push(record_statuses);

    let launch_result = ctx.launch_external(n_rows, || {
        // SAFETY: zstd_kernel_prepare makes sure to return valid kernel params.
        unsafe {
            nvcomp_zstd::decompress_async(
                frame_ptrs_ptr as _,
                frame_sizes_ptr as _,
                output_sizes_ptr as _,
                device_actual_sizes_ptr as _,
                exec.num_frames,
                nvcomp_temp_buffer_ptr as _,
                exec.nvcomp_temp_buffer_size,
                output_ptrs_ptr as _,
                device_statuses_ptr as _,
                stream.cu_stream().cast(),
            )
            .map_err(|e| vortex_err!("nvcomp decompress_async failed: {}", e))
        }
    });
    guards.finish_after(launch_result, "nvcomp decompression buffers")?;

    validate_decompress_results(
        &exec.output_sizes,
        exec.device_actual_sizes,
        exec.device_statuses,
    )
    .await?;

    // View reconstruction reads the length-prefixed values on the host.
    let host_buffer = CudaDeviceBuffer::new(exec.device_output)?
        .copy_to_host(Alignment::new(1))?
        .await?;

    let (buffers, all_views) = try_reconstruct_views(&host_buffer, 0, MAX_BUFFER_LEN)?;
    let sliced_views = slice_views(&all_views, value_start..value_start + slice_len)?;

    // SAFETY: The reconstructed views reference these buffers and preserve the input's
    // Binary/Utf8 data. The all-valid slice has exactly one view per row.
    Ok(Canonical::VarBinView(unsafe {
        VarBinViewArray::new_unchecked(sliced_views, Arc::from(buffers), dtype, sliced_validity)
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::optimizer::ArrayOptimizer;
    use vortex::dtype::Nullability;
    use vortex::encodings::zstd::Zstd;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;
    use vortex_cuda_driver::sys::CUevent_flags;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::CudaKernelEvents;
    use crate::LaunchStrategy;
    use crate::executor::CudaArrayExt;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[crate::test]
    async fn test_cuda_zstd_decompression_utf8() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let strings = VarBinViewArray::from_iter_str([
            "hello",
            "world",
            "this is a longer string for testing",
            "foo",
            "bar",
            "baz",
        ]);

        let zstd_array = Zstd::from_var_bin_view(&strings, 3, 0, cuda_ctx.execution_ctx())?;

        let gpu_result = ZstdExecutor
            .execute(zstd_array.into_array(), &mut cuda_ctx)
            .await?;

        assert_arrays_eq!(gpu_result.into_array(), strings, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_zstd_decompression_multiple_frames() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let strings = VarBinViewArray::from_iter_str([
            "the quick brown fox jumps over the lazy dog",
            "hello world",
            "lorem ipsum dolor sit amet",
            "foo bar baz",
            "testing multiple frames",
            "another string here",
            "more data for testing",
            "short",
            "a bit longer string value",
            "final test string",
            "extra string one",
            "extra string two",
            "extra string three",
            "last one",
        ]);

        // Compress with ZSTD using values_per_frame=3 to create multiple frames.
        // 14 strings and 3 values per frame = ceil(14/3) = 5 frames.
        let zstd_array = Zstd::from_var_bin_view(&strings, 3, 3, cuda_ctx.execution_ctx())?;

        let gpu_result = ZstdExecutor
            .execute(zstd_array.into_array(), &mut cuda_ctx)
            .await?;

        assert_arrays_eq!(gpu_result.into_array(), strings, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_zstd_decompression_sliced() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let strings = VarBinViewArray::from_iter_str([
            "the quick brown fox jumps over the lazy dog",
            "hello world",
            "lorem ipsum dolor sit amet",
            "foo bar baz",
            "testing sliced arrays",
            "another string here",
            "more data for testing",
            "short",
            "a bit longer string value",
            "final test string",
        ]);

        let zstd_array = Zstd::from_var_bin_view(&strings, 3, 0, cuda_ctx.execution_ctx())?;

        // Slice the array to get a subset (indices 2..7)
        let sliced_zstd = zstd_array
            .slice(2..7)?
            .optimize_ctx(cuda_ctx.execution_ctx())?;

        let gpu_result = ZstdExecutor
            .execute(sliced_zstd.clone(), &mut cuda_ctx)
            .await?;

        assert_arrays_eq!(
            gpu_result.into_array(),
            strings.into_array().slice(2..7)?,
            &mut ctx
        );
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_zstd_valid_slice_after_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let input = VarBinViewArray::from_iter_nullable_str([
            None,
            Some("before"),
            None,
            Some("first"),
            Some("second value across frames"),
            Some("after"),
        ]);
        let zstd = Zstd::from_var_bin_view_without_dict(&input, 3, 2, cuda_ctx.execution_ctx())?;
        let sliced = zstd.slice(3..5)?.optimize_ctx(cuda_ctx.execution_ctx())?;

        let result = ZstdExecutor.execute(sliced, &mut cuda_ctx).await?;
        assert_arrays_eq!(
            result.into_array(),
            input.into_array().slice(3..5)?,
            &mut ctx
        );
        Ok(())
    }

    #[derive(Debug)]
    struct NoLaunch;

    impl LaunchStrategy for NoLaunch {
        fn event_flags(&self) -> Option<CUevent_flags> {
            // `launch_external` requests flags before calling nvCOMP, even without timing.
            panic!("mixed-null Zstd should fall back before launching nvCOMP")
        }

        fn on_complete(&self, _: &CudaKernelEvents, _: usize) -> VortexResult<()> {
            unreachable!("no kernel should have launched")
        }
    }

    #[crate::test]
    async fn test_cuda_zstd_nullable_falls_back_to_cpu() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?
            .with_launch_strategy(Arc::new(NoLaunch));

        let strings = VarBinViewArray::from_iter_nullable_str([
            Some("hello"),
            None,
            Some("world"),
            None,
            Some("testing nullable zstd"),
            Some("another string"),
        ]);

        let zstd_array =
            Zstd::from_var_bin_view_without_dict(&strings, 3, 0, cuda_ctx.execution_ctx())?
                .into_array();
        let mixed = zstd_array
            .slice(1..5)?
            .optimize_ctx(cuda_ctx.execution_ctx())?;
        let err = ZstdExecutor
            .execute(mixed, &mut cuda_ctx)
            .await
            .expect_err("the GPU executor should reject a mixed-null slice");
        assert!(err.to_string().contains("arrays with nulls"), "{err}");

        let result = zstd_array
            .execute_cuda(&mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(result, strings, &mut ctx);
        Ok(())
    }

    fn all_null_varbinview(dtype: &DType, len: usize) -> VarBinViewArray {
        match dtype {
            DType::Utf8(Nullability::Nullable) => {
                VarBinViewArray::from_iter_nullable_str(std::iter::repeat_n(None::<&str>, len))
            }
            DType::Binary(Nullability::Nullable) => {
                VarBinViewArray::from_iter_nullable_bin(std::iter::repeat_n(None::<&[u8]>, len))
            }
            _ => unreachable!("test helper expects nullable Binary or Utf8"),
        }
    }

    #[rstest]
    #[case::utf8_full(DType::Utf8(Nullability::Nullable), 5, 0..5)]
    #[case::utf8_offset_slice(DType::Utf8(Nullability::Nullable), 5, 1..4)]
    #[case::utf8_empty(DType::Utf8(Nullability::Nullable), 0, 0..0)]
    #[case::binary_full(DType::Binary(Nullability::Nullable), 5, 0..5)]
    #[case::binary_offset_slice(DType::Binary(Nullability::Nullable), 5, 1..4)]
    #[case::binary_empty(DType::Binary(Nullability::Nullable), 0, 0..0)]
    #[crate::test]
    async fn test_cuda_zstd_decompression_all_null(
        #[case] dtype: DType,
        #[case] len: usize,
        #[case] slice_range: std::ops::Range<usize>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let input = all_null_varbinview(&dtype, len);
        let zstd_array = Zstd::from_var_bin_view(&input, 3, 2, cuda_ctx.execution_ctx())?;
        let zstd_sliced = if slice_range == (0..len) {
            zstd_array
        } else {
            zstd_array
                .into_array()
                .slice(slice_range)?
                .optimize_ctx(cuda_ctx.execution_ctx())?
                .try_downcast::<Zstd>()
                .map_err(|_| vortex_err!("expected ZstdArray"))?
        };
        let cpu_result = Zstd::decompress(&zstd_sliced, &mut ctx)?;

        let gpu_result = ZstdExecutor
            .execute(zstd_sliced.into_array(), &mut cuda_ctx)
            .await?
            .into_array();

        assert_arrays_eq!(gpu_result, cpu_result, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_zstd_decompression_all_null_slice_with_frames() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let input = VarBinViewArray::from_iter_nullable_str([
            Some("hello"),
            Some("world"),
            None,
            None,
            None,
        ]);
        let zstd_array = Zstd::from_var_bin_view(&input, 3, 2, cuda_ctx.execution_ctx())?;
        let zstd_sliced = zstd_array
            .into_array()
            .slice(2..5)?
            .optimize_ctx(cuda_ctx.execution_ctx())?
            .try_downcast::<Zstd>()
            .map_err(|_| vortex_err!("expected ZstdArray"))?;
        let cpu_result = Zstd::decompress(&zstd_sliced, &mut ctx)?;

        let gpu_result = ZstdExecutor
            .execute(zstd_sliced.into_array(), &mut cuda_ctx)
            .await?
            .into_array();

        assert_arrays_eq!(gpu_result, cpu_result, &mut ctx);
        Ok(())
    }
}
