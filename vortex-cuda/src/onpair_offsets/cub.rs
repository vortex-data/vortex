// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::c_void;

use vortex::array::buffer::BufferHandle;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cub::onpair;
use vortex_cub::onpair::cudaStream_t;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DevicePtrMut;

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
