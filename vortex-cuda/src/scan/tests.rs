// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::*;
use crate::CudaSession;

/// Builds signed inputs whose prefix sums wrap at different positions in successive tiles.
fn signed_values(len: usize) -> Vec<i32> {
    [i32::MIN, -1, i32::MAX, i32::MAX, 7, -3, 42]
        .into_iter()
        .cycle()
        .take(len)
        .collect()
}

/// Copies a scan fixture to device memory on the test stream.
fn upload(input: &[i32], ctx: &CudaExecutionCtx) -> VortexResult<CudaSlice<i32>> {
    ctx.stream()
        .clone_htod(input)
        .map_err(|e| vortex_err!("Uploading scan input: {e}"))
}

/// Compares each device prefix with the low 32 bits of the CPU reference sum.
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

/// Checks empty inputs, scan size boundaries, and a slice not aligned for vector loads.
#[crate::test]
fn test_scan_boundaries() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let empty = ctx.device_alloc::<i32>(0)?;
    assert!(exclusive_sum_i32(&empty, &mut ctx)?.is_empty());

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
        let output = exclusive_sum_i32(&input, &mut ctx)?;
        check_output(&values, &output, &ctx)?;
        if len == MEDIUM_LIMIT {
            let shifted = scan_view(input.slice(1..), &mut ctx)?;
            check_output(&values[1..], &shifted, &ctx)?;
        }
    }
    Ok(())
}

/// Checks that a prefix carries across more than one level of tile totals.
#[crate::test]
fn test_scan_multilevel() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    // More than TILE totals, so the carry into the final tile crosses a second reduction.
    let values = signed_values(TILE * TILE + 3);
    let input = upload(&values, &ctx)?;
    let output = hierarchy(input.as_view(), &mut ctx)?;
    check_output(&values, &output, &ctx)
}

/// Checks sweep prefixes when a predecessor has not published its tile sum.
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

/// Checks that each scan result can be read on the other stream without an explicit wait.
#[crate::test]
fn test_scan_independent_streams() -> VortexResult<()> {
    let mut first = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let mut second = first.fork()?;
    assert_ne!(first.stream().cu_stream(), second.stream().cu_stream());
    let values = signed_values(257 * SWEEP_TILE + 7);
    let input = upload(&values, &first)?;
    let aligned = exclusive_sum_i32(&input, &mut first)?;
    // Both streams read the same allocation; the second reads an unaligned (for uint4) view.
    let shifted = scan_view(input.slice(1..), &mut second)?;
    drop(input);
    // Read each output on the other stream, relying on tracked writes, not explicit waits.
    check_output(&values, &aligned, &second)?;
    check_output(&values[1..], &shifted, &first)
}
