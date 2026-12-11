// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Computes exclusive prefix sums on the GPU to turn value lengths into starting offsets.
//!
//! Each output is the sum of the preceding inputs: lengths `[3, 0, 2]` with an appended zero
//! produce offsets `[0, 3, 3, 5]`. The scan uses wrapping `i32` arithmetic; checking that the
//! offsets fit the Arrow format is the caller's responsibility. The device kernels live in
//! `kernels/src/prefix_scan.cu`.

use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaFunction;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::sys::CUdevice_attribute;

use crate::CudaExecutionCtx;
use crate::kernel::checked_grid_dim_x;

// Keep the tile layouts in sync with the device kernels.
const THREADS: u32 = 256;
const WARP: u32 = 32;
const WORDS_PER_THREAD: usize = 4;
const TILE: usize = THREADS as usize * WORDS_PER_THREAD;
const REREAD_THREADS: u32 = WARP * WARP;
const REREAD_TILE: usize = REREAD_THREADS as usize * WORDS_PER_THREAD;
// On SM90, inputs larger than TILE but no larger than REREAD_LIMIT use one kernel launch.
// Each block sums the lengths before its tile; the cap limits that reread to 31 tiles.
const REREAD_LIMIT: usize = 32 * REREAD_TILE;
const LOOKBACK_THREADS: u32 = 2 * WARP;
const LOOKBACK_STRIPES: usize = 24;
const LOOKBACK_TILE: usize = LOOKBACK_THREADS as usize * LOOKBACK_STRIPES * WORDS_PER_THREAD;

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
    exclusive_sum_i32_view(input.as_view(), ctx)
}

/// Selects an exclusive scan for the input length and the active device.
fn exclusive_sum_i32_view(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    if input.len() > TILE && is_sm90(ctx)? {
        if input.len() <= REREAD_LIMIT {
            return scan_by_rereading_prefix(input, ctx);
        }
        return scan_with_lookback(input, ctx);
    }
    scan_with_tile_totals(input, ctx)
}

/// Scans each tile in one launch by rereading the input preceding it.
fn scan_by_rereading_prefix(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    let len = input.len();
    let config = LaunchConfig {
        grid_dim: (checked_grid_dim_x(len.div_ceil(REREAD_TILE))?, 1, 1),
        block_dim: (REREAD_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let kernel = ctx.load_function_with_suffixes("prefix_scan", &["reread_prefix"])?;
    let mut output = ctx.device_alloc::<i32>(len)?;
    let len_u64 = u64::try_from(len)?;
    ctx.launch_kernel_config(&kernel, config, len, |args| {
        args.arg(&input).arg(&mut output).arg(&len_u64);
    })?;
    Ok(output)
}

/// Scans tiles using per-call scratch space to share prefixes between blocks.
fn scan_with_lookback(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    let kernel = ctx.load_function_with_suffixes("prefix_scan", &["lookback"])?;
    launch_lookback(input, ctx, &kernel)
}

/// Clears the tile descriptors and launches the supplied lookback kernel on the same stream.
fn launch_lookback(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
    kernel: &CudaFunction,
) -> VortexResult<CudaSlice<i32>> {
    let len = input.len();
    let tiles = len.div_ceil(LOOKBACK_TILE);
    let blocks = checked_grid_dim_x(tiles)?;
    let config = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (LOOKBACK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let clear_config = LaunchConfig {
        grid_dim: (checked_grid_dim_x(tiles.div_ceil(THREADS as usize))?, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let clear = ctx.load_function_with_suffixes("prefix_scan", &["clear_descriptors"])?;
    let mut output = ctx.device_alloc::<i32>(len)?;
    let mut descriptors = ctx.device_alloc::<u64>(tiles)?;

    // Clear in a kernel so the historical kernel-sum clock includes it.
    ctx.launch_kernel_config(&clear, clear_config, tiles, |args| {
        args.arg(&mut descriptors).arg(&blocks);
    })?;
    let len_u64 = u64::try_from(len)?;
    ctx.launch_kernel_config(kernel, config, len, |args| {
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
fn scan_with_tile_totals(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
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
        let single = ctx.load_function_with_suffixes("prefix_scan", &["single_tile"])?;
        ctx.launch_kernel_config(&single, config, len, |args| {
            args.arg(&input).arg(&mut output).arg(&len_u64);
        })?;
    } else {
        // Reduce first: the second pass rereads input, but writes final output only once.
        let prefixes = {
            let mut totals = ctx.device_alloc::<i32>(tiles)?;
            let reduce = ctx.load_function_with_suffixes("prefix_scan", &["tile_totals"])?;
            ctx.launch_kernel_config(&reduce, config, len, |args| {
                args.arg(&input).arg(&mut totals).arg(&len_u64);
            })?;
            scan_with_tile_totals(totals.as_view(), ctx)?
        };
        let seeded = ctx.load_function_with_suffixes("prefix_scan", &["seeded_tiles"])?;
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
