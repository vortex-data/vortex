// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-batch decoded byte offsets for OnPair code streams.

use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex_cuda_driver::CudaSlice;

use crate::CudaExecutionCtx;

#[cfg_attr(feature = "_test-native-onpair", path = "native.rs")]
#[cfg_attr(not(feature = "_test-native-onpair"), path = "cub.rs")]
mod backend;

#[cfg(test)]
mod tests;

/// Tokens per decode batch: one warp emits four tokens per lane.
/// Must match the batch size in the CUDA offset and decode kernels.
pub(crate) const TOKENS_PER_BATCH: usize = 128;

/// Compute each batch's starting byte offset and the trailing total for a nonempty code stream.
/// Out-of-range codes contribute zero bytes and raise `status` without clearing earlier errors.
pub(crate) fn onpair_batch_offsets(
    codes: &BufferHandle,
    code_width: u32,
    lens: &BufferHandle,
    dict_size: u32,
    num_tokens: usize,
    status: &mut CudaSlice<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<u64>> {
    vortex_ensure!(
        matches!(code_width, 1 | 2),
        "OnPair requires u8 or u16 codes"
    );
    vortex_ensure!(
        num_tokens != 0,
        "OnPair batch offsets require a nonempty stream"
    );
    let width = code_width as usize;
    vortex_ensure!(
        num_tokens <= codes.len() / width,
        "OnPair code buffer is too short"
    );
    vortex_ensure!(
        codes.is_ptr_aligned(Alignment::new(width)),
        "misaligned OnPair code buffer"
    );
    vortex_ensure!(
        lens.len() >= dict_size as usize,
        "OnPair dictionary length buffer is too short"
    );
    vortex_ensure!(!status.is_empty(), "missing OnPair status word");

    let num_batches = num_tokens.div_ceil(TOKENS_PER_BATCH);
    backend::onpair_batch_offsets(
        codes,
        code_width,
        lens,
        dict_size,
        num_tokens,
        num_batches,
        status,
        ctx,
    )
}
