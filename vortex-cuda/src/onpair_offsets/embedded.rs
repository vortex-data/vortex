// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Regenerate batch offsets from tile-local code-length sums and their u64 prefixes.

use vortex::array::buffer::BufferHandle;
use vortex::error::VortexResult;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::kernel::checked_grid_dim_x;

const BATCHES_PER_TILE: usize = 16;
const TILE_THREADS: u32 = 512;
const SCAN_THREADS: u32 = 256;

fn config(blocks: usize, threads: u32) -> VortexResult<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (checked_grid_dim_x(blocks)?, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Compute each 128-token batch's starting byte offset and the trailing total. An out-of-range
/// code contributes zero bytes and raises `status` to at least one, without clearing earlier errors.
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
    let tiles = num_batches.div_ceil(BATCHES_PER_TILE);
    let cfg = config(tiles, TILE_THREADS)?;
    let tokens = u64::try_from(num_tokens)?;
    let codes = codes.cuda_view::<u8>()?;
    let lens = lens.cuda_view::<u8>()?;
    let suffix = if code_width == 1 { "u8" } else { "u16" };
    let kernel = ctx.load_function_with_suffixes("onpair_offsets", &[suffix])?;
    let mut offsets = ctx.device_alloc::<u64>(num_batches + 1)?;
    let mut totals = (tiles > 1)
        .then(|| ctx.device_alloc::<u64>(tiles))
        .transpose()?;
    ctx.launch_kernel_config(&kernel, cfg, num_tokens, |args| {
        args.arg(&codes)
            .arg(&lens)
            .arg(&dict_size)
            .arg(&tokens)
            .arg(&mut offsets)
            .arg(status);
        if let Some(totals) = &mut totals {
            args.arg(totals);
        } else {
            args.arg(&0u64);
        }
    })?;
    if let Some(mut totals) = totals {
        scan_tile_totals(&mut totals, ctx)?;
        let fixup = ctx.load_function_with_suffixes("onpair_offsets", &["fixup"])?;
        let batches = u64::try_from(num_batches)?;
        let cfg = config(num_batches.div_ceil(SCAN_THREADS as usize), SCAN_THREADS)?;
        ctx.launch_kernel_config(&fixup, cfg, num_batches, |args| {
            args.arg(&mut offsets).arg(&totals).arg(&batches);
        })?;
    }
    Ok(offsets)
}

/// Each level scans disjoint groups in place. Resolve their bases before adding them back;
/// stream order supplies all cross-block dependencies (no assumptions about CTA scheduling).
fn scan_tile_totals(values: &mut CudaSlice<u64>, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
    let len = values.len();
    let n = u32::try_from(len)?;
    let groups = len.div_ceil(SCAN_THREADS as usize);
    let cfg = config(groups, SCAN_THREADS)?;
    let scan = ctx.load_function_with_suffixes("onpair_offsets", &["scan"])?;
    let mut parents = (groups > 1)
        .then(|| ctx.device_alloc::<u64>(groups))
        .transpose()?;
    ctx.launch_kernel_config(&scan, cfg, len, |args| {
        args.arg(&mut *values);
        if let Some(parent) = &mut parents {
            args.arg(parent);
        } else {
            args.arg(&0u64);
        }
        args.arg(&n);
    })?;
    if let Some(mut parents) = parents {
        scan_tile_totals(&mut parents, ctx)?;
        let add = ctx.load_function_with_suffixes("onpair_offsets", &["add"])?;
        ctx.launch_kernel_config(&add, cfg, len, |args| {
            args.arg(values).arg(&parents).arg(&n);
        })?;
    }
    Ok(())
}
