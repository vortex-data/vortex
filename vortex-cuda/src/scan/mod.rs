// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exclusive i32 scans for CUDA row offsets.

use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::sys::CUdevice_attribute;

use crate::CudaExecutionCtx;
use crate::kernel::checked_grid_dim_x;

// Match the hierarchy and sweep tile layouts in kernels/src/scan.cu.
const THREADS: u32 = 256;
const WARP: u32 = 32;
const WORDS_PER_THREAD: usize = 4;
const TILE: usize = THREADS as usize * WORDS_PER_THREAD;
const MEDIUM_THREADS: u32 = WARP * WARP;
const MEDIUM_TILE: usize = MEDIUM_THREADS as usize * WORDS_PER_THREAD;
// Bound redundant prefix reads to at most 31 earlier tiles per block.
const MEDIUM_LIMIT: usize = 32 * MEDIUM_TILE;
const SWEEP_THREADS: u32 = 2 * WARP;
const SWEEP_STRIPES: usize = 24;
const SWEEP_TILE: usize = SWEEP_THREADS as usize * SWEEP_STRIPES * WORDS_PER_THREAD;

/// Returns whether the active device has compute capability 9.0.
fn is_sm90(ctx: &CudaExecutionCtx) -> VortexResult<bool> {
    let attribute = |attr| {
        ctx.stream()
            .context()
            .attribute(attr)
            .map_err(|e| vortex_err!("Querying scan device capability: {e}"))
    };
    Ok(
        attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? == 9
            && attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? == 0,
    )
}

/// Returns one exclusive prefix sum per input element.
///
/// Sums wrap modulo 2³². To obtain the total as the last output, append a zero to the input.
pub fn exclusive_sum_i32(
    input: &CudaSlice<i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    scan_view(input.as_view(), ctx)
}

/// Selects an exclusive scan for the input length and the active device.
fn scan_view(input: CudaView<'_, i32>, ctx: &mut CudaExecutionCtx) -> VortexResult<CudaSlice<i32>> {
    if input.len() > TILE && is_sm90(ctx)? {
        if input.len() <= MEDIUM_LIMIT {
            let len = input.len();
            let config = LaunchConfig {
                grid_dim: (checked_grid_dim_x(len.div_ceil(MEDIUM_TILE))?, 1, 1),
                block_dim: (MEDIUM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let kernel = ctx.load_function_with_suffixes("scan", &["medium"])?;
            let mut output = ctx.device_alloc::<i32>(len)?;
            let len_u64 = u64::try_from(len)?;
            ctx.launch_kernel_config(&kernel, config, len, |args| {
                args.arg(&input).arg(&mut output).arg(&len_u64);
            })?;
            return Ok(output);
        }
        return sweep(input, ctx, "sweep");
    }
    hierarchy(input, ctx)
}

/// Scans tiles using per-call scratch space to share prefixes between blocks.
fn sweep(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
    kernel_suffix: &str,
) -> VortexResult<CudaSlice<i32>> {
    let len = input.len();
    let tiles = len.div_ceil(SWEEP_TILE);
    let blocks = checked_grid_dim_x(tiles)?;
    let config = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (SWEEP_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let init_config = LaunchConfig {
        grid_dim: (checked_grid_dim_x(tiles.div_ceil(THREADS as usize))?, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let init = ctx.load_function_with_suffixes("scan", &["init"])?;
    let kernel = ctx.load_function_with_suffixes("scan", &[kernel_suffix])?;
    let mut output = ctx.device_alloc::<i32>(len)?;
    let mut descriptors = ctx.device_alloc::<u64>(tiles)?;

    // Clear in a kernel so the historical kernel-sum clock includes it.
    ctx.launch_kernel_config(&init, init_config, tiles, |args| {
        args.arg(&mut descriptors).arg(&blocks);
    })?;
    let len_u64 = u64::try_from(len)?;
    ctx.launch_kernel_config(&kernel, config, len, |args| {
        args.arg(&input)
            .arg(&mut output)
            .arg(&len_u64)
            .arg(&mut descriptors);
    })?;
    Ok(output)
}

/// Scans each tile using the sum of all preceding tiles as its starting offset.
///
/// For a multi-tile input, recursively scanning the tile totals supplies those offsets.
fn hierarchy(input: CudaView<'_, i32>, ctx: &mut CudaExecutionCtx) -> VortexResult<CudaSlice<i32>> {
    let len = input.len();
    let tiles = len.div_ceil(TILE);
    let blocks = checked_grid_dim_x(tiles)?;
    let mut output = ctx.device_alloc::<i32>(len)?;
    if input.is_empty() {
        return Ok(output);
    }

    let threads = if len <= WARP as usize * WORDS_PER_THREAD {
        WARP
    } else {
        THREADS
    };
    let config = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let len_u64 = u64::try_from(len)?;
    if tiles == 1 {
        let single = ctx.load_function_with_suffixes("scan", &["single"])?;
        ctx.launch_kernel_config(&single, config, len, |args| {
            args.arg(&input).arg(&mut output).arg(&len_u64);
        })?;
    } else {
        // Reduce first: the second pass rereads input, but writes final output only once.
        let prefixes = {
            let mut totals = ctx.device_alloc::<i32>(tiles)?;
            let reduce = ctx.load_function_with_suffixes("scan", &["reduce"])?;
            ctx.launch_kernel_config(&reduce, config, len, |args| {
                args.arg(&input).arg(&mut totals).arg(&len_u64);
            })?;
            hierarchy(totals.as_view(), ctx)?
        };
        let seeded = ctx.load_function_with_suffixes("scan", &["seeded"])?;
        ctx.launch_kernel_config(&seeded, config, len, |args| {
            args.arg(&input)
                .arg(&mut output)
                .arg(&len_u64)
                .arg(&prefixes);
        })?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
