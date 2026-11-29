// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA wrappers around CUB scan primitives.

use std::ffi::c_void;

use vortex::array::buffer::BufferHandle;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cub::onpair;
use vortex_cub::scan;
use vortex_cub::scan::cudaStream_t;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::SyncOnDrop;

use crate::CudaExecutionCtx;
use crate::CudaReadGuards;

/// Regenerate the OnPair decode kernel's per-batch output offsets in one
/// fused sweep (see `cub/kernels/onpair.cu`): the per-batch decoded-size
/// reduction and the exclusive scan over the sizes run in a single kernel via
/// decoupled look-back. `code_width` selects the code stream's element size in
/// bytes (1 or 2). Returns `num_batches + 1` offsets; the last is the total
/// decoded byte count. A code outside the dictionary raises `status` to 1;
/// the caller must check the flag before trusting the offsets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn onpair_batch_offsets(
    codes: &BufferHandle,
    code_width: u32,
    lens: &BufferHandle,
    dict_size: u32,
    num_tokens: usize,
    num_batches: usize,
    status: &mut CudaSlice<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<u64>> {
    let num_batches_i64 = i64::try_from(num_batches)?;
    let temp_bytes = onpair::batch_offsets_temp_size(num_batches_i64)
        .map_err(|err| vortex_err!("CUB onpair_batch_offsets_temp_size failed: {err}"))?;

    let mut temp = ctx.device_alloc::<u8>(temp_bytes.max(1))?;
    let mut chunk_offsets = ctx.device_alloc::<u64>(num_batches + 1)?;
    let total_tokens = u64::try_from(num_tokens)?;
    let stream = ctx.stream();
    let stream_ptr = stream.cu_stream() as cudaStream_t;
    let mut guards = CudaReadGuards::with_capacity(5);
    let codes_ptr = guards.track_read(codes, stream)?;
    let lens_ptr = guards.track_read(lens, stream)?;
    let (status_ptr, record_status) = status
        .device_ptr_mut(stream)
        .map_err(|err| vortex_err!("CUB onpair status pointer: {err}"))?;
    guards.push(record_status);
    let (offsets_ptr, record_offsets) = chunk_offsets
        .device_ptr_mut(stream)
        .map_err(|err| vortex_err!("CUB onpair offsets pointer: {err}"))?;
    guards.push(record_offsets);
    let (temp_ptr, record_temp) = temp
        .device_ptr_mut(stream)
        .map_err(|err| vortex_err!("CUB onpair temporary buffer pointer: {err}"))?;
    guards.push(record_temp);

    let launch_result = ctx.launch_external(num_tokens, || unsafe {
        onpair::batch_offsets(
            temp_ptr as *mut c_void,
            temp_bytes,
            codes_ptr as *const c_void,
            code_width,
            lens_ptr as *const u8,
            dict_size,
            total_tokens,
            offsets_ptr as *mut u64,
            status_ptr as *mut u32,
            num_batches_i64,
            stream_ptr,
        )
        .map_err(|err| vortex_err!("CUB onpair_batch_offsets failed: {err}"))
    });
    guards.finish_after(launch_result, "CUB onpair buffers")?;

    Ok(chunk_offsets)
}

pub(crate) fn exclusive_sum_i32(
    input: &CudaSlice<i32>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    let len_i64 = i64::try_from(len)?;
    let temp_bytes = scan::exclusive_sum_i32_temp_size(len_i64)
        .map_err(|err| vortex_err!("CUB scan_exclusive_sum_i32_temp_size failed: {err}"))?;

    let mut temp = ctx.device_alloc::<u8>(temp_bytes.max(1))?;
    let mut output = ctx.device_alloc::<i32>(len)?;
    let stream = ctx.stream();
    let stream_ptr = stream.cu_stream() as cudaStream_t;
    let (input_ptr, record_input) = input
        .device_ptr(stream)
        .map_err(|err| vortex_err!("CUB exclusive sum input pointer: {err}"))?;
    let (output_ptr, record_output) = output
        .device_ptr_mut(stream)
        .map_err(|err| vortex_err!("CUB exclusive sum output pointer: {err}"))?;
    let (temp_ptr, record_temp) = temp
        .device_ptr_mut(stream)
        .map_err(|err| vortex_err!("CUB exclusive sum temporary buffer pointer: {err}"))?;

    let launch_result = ctx.launch_external(len, || unsafe {
        scan::exclusive_sum_i32(
            temp_ptr as *mut c_void,
            temp_bytes,
            input_ptr as *const i32,
            output_ptr as *mut i32,
            len_i64,
            stream_ptr,
        )
        .map_err(|err| vortex_err!("CUB scan_exclusive_sum_i32 failed: {err}"))
    });
    let finish_result = SyncOnDrop::finish_all([record_input, record_output, record_temp])
        .map_err(|err| vortex_err!("CUB exclusive sum buffer tracking: {err}"));
    launch_result.inspect_err(|_| {
        if let Err(error) = &finish_result {
            tracing::error!(%error, "Failed to track CUB exclusive sum buffers after launch failure");
        }
    })?;
    finish_result?;

    Ok(output)
}

#[cfg(test)]
mod tests {
    use vortex::error::VortexExpect;

    use super::*;
    use crate::session::CudaSession;

    /// Upload synthetic codes and lengths, regenerate the chunk offsets, and
    /// read them back together with the status flag. The code width follows
    /// the element type.
    async fn batch_offsets_roundtrip<C>(
        codes: Vec<C>,
        lens: Vec<u8>,
    ) -> VortexResult<(Vec<u64>, u32)>
    where
        C: vortex_cuda_driver::DeviceRepr
            + vortex_cuda_driver::ValidAsZeroBits
            + std::fmt::Debug
            + Send
            + Sync
            + 'static,
    {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let num_tokens = codes.len();
        let num_batches = num_tokens.div_ceil(128);
        let dict_size = u32::try_from(lens.len())?;
        let code_width = u32::try_from(size_of::<C>())?;

        let codes_dev = ctx.copy_to_device(&codes)?;
        let lens_dev = ctx.copy_to_device(&lens)?;
        let mut status = ctx.device_alloc::<u32>(1)?;
        ctx.stream()
            .memset_zeros(&mut status)
            .map_err(|e| vortex_err!("Failed to zero status flag: {e}"))?;

        let offsets = onpair_batch_offsets(
            &codes_dev,
            code_width,
            &lens_dev,
            dict_size,
            num_tokens,
            num_batches,
            &mut status,
            &mut ctx,
        )?;

        let offsets = ctx
            .stream()
            .clone_dtoh(&offsets)
            .map_err(|e| vortex_err!("Failed to copy offsets to host: {e}"))?;
        let status = ctx
            .stream()
            .clone_dtoh(&status)
            .map_err(|e| vortex_err!("Failed to copy status to host: {e}"))?;
        Ok((offsets, status[0]))
    }

    /// The exclusive prefix at 128-token boundaries, plus the trailing total.
    fn host_reference(codes: &[u16], lens: &[u8]) -> Vec<u64> {
        let mut expected = Vec::with_capacity(codes.len().div_ceil(128) + 1);
        expected.push(0u64);
        let mut acc = 0u64;
        for (i, &code) in codes.iter().enumerate() {
            acc += u64::from(lens[code as usize]);
            if (i + 1) % 128 == 0 {
                expected.push(acc);
            }
        }
        if !codes.len().is_multiple_of(128) {
            expected.push(acc);
        }
        expected
    }

    /// A single partial batch: one tile, no look-back.
    #[crate::test]
    async fn test_onpair_batch_offsets_single_batch() -> VortexResult<()> {
        let lens: Vec<u8> = (1..=16).collect();
        let codes: Vec<u16> = (0..100u16).map(|i| i % 16).collect();
        let expected = host_reference(&codes, &lens);

        let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
        assert_eq!(status, 0);
        assert_eq!(offsets, expected);
        Ok(())
    }

    /// Many look-back tiles with a ragged tail batch; the offsets must match
    /// a host prefix sum sampled at 128-token boundaries. Regression test for
    /// the look-back prefix being defined only in lane 0.
    #[crate::test]
    async fn test_onpair_batch_offsets_multi_tile() -> VortexResult<()> {
        let lens: Vec<u8> = (1..=16u8).cycle().take(300).collect();
        let codes: Vec<u16> = (0..2000u32 * 128 - 57)
            .map(|i| u16::try_from(i * 31 % 300).vortex_expect("bounded by dictionary size"))
            .collect();
        let expected = host_reference(&codes, &lens);

        let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
        assert_eq!(status, 0);
        assert_eq!(offsets, expected);
        Ok(())
    }

    /// u8 codes dispatch the narrow sweep instantiation.
    #[crate::test]
    async fn test_onpair_batch_offsets_u8_codes() -> VortexResult<()> {
        let lens: Vec<u8> = (1..=16).collect();
        let codes: Vec<u8> = (0..300u32)
            .map(|i| u8::try_from(i * 7 % 16).vortex_expect("bounded by dictionary size"))
            .collect();
        let widened: Vec<u16> = codes.iter().map(|&c| u16::from(c)).collect();
        let expected = host_reference(&widened, &lens);

        let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
        assert_eq!(status, 0);
        assert_eq!(offsets, expected);
        Ok(())
    }

    /// A code outside the dictionary raises the status flag and contributes
    /// zero bytes.
    #[crate::test]
    async fn test_onpair_batch_offsets_flags_out_of_range_code() -> VortexResult<()> {
        let lens = vec![2u8; 4];
        let mut codes = vec![1u16; 200];
        codes[130] = 9;

        let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
        assert_eq!(status, 1);
        assert_eq!(offsets, vec![0, 256, 256 + 71 * 2]);
        Ok(())
    }

    /// Codes and dictionary lengths allocated on one stream remain valid while
    /// `onpair_batch_offsets` reads them on a different stream, even when dropped immediately
    /// after launch.
    #[crate::test]
    async fn test_onpair_batch_offsets_cross_stream() -> VortexResult<()> {
        let context = vortex_cuda_driver::CudaContext::new(0)
            .map_err(|err| vortex_err!("failed to create CUDA context: {err}"))?;
        let cuda_session = CudaSession::with_context(context).with_stream_pool_capacity(2);
        let session = vortex::session::VortexSession::empty().with_some(cuda_session);
        let alloc_ctx = CudaSession::create_execution_ctx(&session)?;
        let mut launch_ctx = CudaSession::create_execution_ctx(&session)?;
        assert_ne!(
            alloc_ctx.stream().cu_stream(),
            launch_ctx.stream().cu_stream()
        );

        let lens: Vec<u8> = (1..=16u8).cycle().take(64).collect();
        let codes: Vec<u16> = (0..4096u32)
            .map(|i| u16::try_from(i * 13 % 64).vortex_expect("bounded by dictionary size"))
            .collect();
        let expected = host_reference(&codes, &lens);

        let codes_dev = alloc_ctx.copy_to_device(&codes)?;
        let lens_dev = alloc_ctx.copy_to_device(&lens)?;
        let mut status = launch_ctx.device_alloc::<u32>(1)?;
        launch_ctx
            .stream()
            .memset_zeros(&mut status)
            .map_err(|e| vortex_err!("Failed to zero status flag: {e}"))?;

        let offsets = onpair_batch_offsets(
            &codes_dev,
            u32::try_from(size_of::<u16>())?,
            &lens_dev,
            u32::try_from(lens.len())?,
            codes.len(),
            codes.len().div_ceil(128),
            &mut status,
            &mut launch_ctx,
        )?;
        // Drop source handles immediately so `alloc_ctx.stream()` enqueues their frees while
        // `launch_ctx.stream()` may still be executing `onpair_batch_offsets`.
        drop(codes_dev);
        drop(lens_dev);
        alloc_ctx
            .stream()
            .synchronize()
            .map_err(|e| vortex_err!("Failed to synchronize allocation stream: {e}"))?;

        let offsets = launch_ctx
            .stream()
            .clone_dtoh(&offsets)
            .map_err(|e| vortex_err!("Failed to copy offsets to host: {e}"))?;
        let status = launch_ctx
            .stream()
            .clone_dtoh(&status)
            .map_err(|e| vortex_err!("Failed to copy status to host: {e}"))?;
        assert_eq!(status[0], 0);
        assert_eq!(offsets, expected);
        Ok(())
    }
}
