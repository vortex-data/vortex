// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA wrappers around CUB scan primitives.

use std::ffi::c_void;

#[cfg(not(feature = "_test-native-scan"))]
pub use cub_exclusive_sum_i32 as exclusive_sum_i32;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cub::scan;
use vortex_cub::scan::cudaStream_t;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::SyncOnDrop;

use crate::CudaExecutionCtx;

/// Scan the entire device slice, excluding the current element from each sum.
#[cfg(feature = "_test-native-scan")]
pub fn exclusive_sum_i32(
    input: &CudaSlice<i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    crate::scan::exclusive_sum_i32(input.as_view(), ctx)
}

/// Compute the exclusive prefix sums of the entire device slice using CUB.
pub fn cub_exclusive_sum_i32(
    input: &CudaSlice<i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    let len = input.len();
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
