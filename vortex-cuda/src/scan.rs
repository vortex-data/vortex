// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Out-of-place exclusive i32 scan candidate for the offsets harness.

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

/// Returns the exclusive prefix sums of `input` modulo 2^32, without a trailing total.
pub(crate) fn exclusive_sum_i32(
    input: CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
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

    // A native launch makes the clear visible to the historical kernel-sum clock as well.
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
mod tests {
    use super::*;
    use crate::CudaSession;

    fn signed_values(len: usize) -> Vec<i32> {
        // Start below i32::MIN, then cross 2^32 repeatedly with a period that doesn't divide TILE.
        [i32::MIN, -1, i32::MAX, i32::MAX, 7, -3, 42]
            .into_iter()
            .cycle()
            .take(len)
            .collect()
    }

    fn upload(input: &[i32], ctx: &CudaExecutionCtx) -> VortexResult<CudaSlice<i32>> {
        ctx.stream()
            .clone_htod(input)
            .map_err(|e| vortex_err!("Uploading scan input: {e}"))
    }

    fn check_output(
        input: &[i32],
        output: &CudaSlice<i32>,
        ctx: &CudaExecutionCtx,
    ) -> VortexResult<()> {
        assert_eq!(output.len(), input.len());
        let actual = ctx
            .stream()
            .clone_dtoh(output)
            .map_err(|e| vortex_err!("Reading scan output: {e}"))?;
        let mut wide = 0i64;
        for (i, (&value, prefix)) in input.iter().zip(actual).enumerate() {
            let low_bits = wide.rem_euclid(1i64 << 32);
            assert_eq!(
                i64::from(prefix.cast_unsigned()),
                low_bits,
                "exclusive prefix at {i}"
            );
            wide += i64::from(value);
        }
        Ok(())
    }

    #[crate::test]
    fn test_scan_boundaries() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let empty = ctx.device_alloc::<i32>(0)?;
        assert!(exclusive_sum_i32(empty.as_view(), &mut ctx)?.is_empty());

        let warp_items = WARP as usize * WORDS_PER_THREAD;
        for len in [
            1,
            31,
            32,
            33,
            warp_items - 1,
            warp_items,
            warp_items + 1,
            TILE - 1,
            TILE,
            TILE + 1,
            MEDIUM_TILE - 1,
            MEDIUM_TILE,
            MEDIUM_TILE + 1,
            65_537,
            MEDIUM_LIMIT,
            MEDIUM_LIMIT + 1,
        ] {
            let values = signed_values(len);
            let input = upload(&values, &ctx)?;
            let output = exclusive_sum_i32(input.as_view(), &mut ctx)?;
            check_output(&values, &output, &ctx)?;
            if len == MEDIUM_LIMIT {
                let shifted = exclusive_sum_i32(input.slice(1..), &mut ctx)?;
                check_output(&values[1..], &shifted, &ctx)?;
            }
        }
        Ok(())
    }

    #[crate::test]
    fn test_scan_multilevel() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        // More than TILE totals, so the carry into the final tile crosses a second reduction.
        let values = signed_values(TILE * TILE + 3);
        let input = upload(&values, &ctx)?;
        let output = hierarchy(input.as_view(), &mut ctx)?;
        check_output(&values, &output, &ctx)
    }

    #[crate::test]
    fn test_sweep_forced_help() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        if !is_sm90(&ctx)? {
            return Ok(());
        }
        // Exercise the warp ownership boundary in the final tile as well as an exact full tile.
        for len in [SWEEP_TILE + SWEEP_TILE / 2 + 1, 2 * SWEEP_TILE] {
            let values = signed_values(len);
            let input = upload(&values, &ctx)?;
            let output = sweep(input.as_view(), &mut ctx, "sweep")?;
            check_output(&values, &output, &ctx)?;
        }
        // Tile zero never publishes, and the first inclusive anchor is tile 63. Tile one
        // must help; tile 33 must cross a full predecessor window before it can help tile zero.
        let values = signed_values(67 * SWEEP_TILE + 4);
        let input = upload(&values, &ctx)?;
        for offset in [0, 1] {
            let output = sweep(input.slice(offset..), &mut ctx, "sweep_help")?;
            check_output(&values[offset..], &output, &ctx)?;
        }
        Ok(())
    }

    #[crate::test]
    fn test_scan_independent_streams() -> VortexResult<()> {
        let mut first = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let mut second = first.fork()?;
        assert_ne!(first.stream().cu_stream(), second.stream().cu_stream());
        let values = signed_values(257 * SWEEP_TILE + 7);
        let input = upload(&values, &first)?;
        let aligned = exclusive_sum_i32(input.as_view(), &mut first)?;
        // Both streams read the same allocation; the second reads an unaligned (for uint4) view.
        let shifted = exclusive_sum_i32(input.slice(1..), &mut second)?;
        drop(input);
        // Read each output on the other stream, relying on tracked writes, not explicit waits.
        check_output(&values, &aligned, &second)?;
        check_output(&values[1..], &shifted, &first)
    }
}
