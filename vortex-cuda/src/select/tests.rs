// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stable selection, output bounds, and stream lifetimes through the shared select API.

use std::ffi::c_void;
use std::fmt::Debug;
use std::sync::Arc;

use vortex::dtype::i256;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex_cub::CubError;
use vortex_cub::filter::CubFilterable;
use vortex_cub::filter::cudaStream_t;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::sys::CUevent_flags;

use super::SelectPlan;
use super::SelectScratch;
use crate::CudaExecutionCtx;
use crate::CudaKernelEvents;
use crate::CudaSession;
use crate::LaunchStrategy;

const WARP_ROWS: usize = 32 * 32;
const TILE_ROWS: usize = 256 * 32;
const SENTINEL: u32 = u32::MAX;

fn upload<T: DeviceRepr + Send + Sync + 'static>(
    ctx: &CudaExecutionCtx,
    values: &[T],
) -> VortexResult<CudaSlice<T>> {
    let mut device = ctx.device_alloc(values.len())?;
    ctx.stream()
        .memcpy_htod_borrowed(values, &mut device)
        .map_err(VortexError::external)?;
    Ok(device)
}

fn check_select<T: CubFilterable + DeviceRepr + Send + Sync + Eq + Debug>(
    values: &[T],
    (byte_prefix, bit_offset): (usize, usize),
    sentinel: T,
    capacity: usize,
    scratch_rows: usize,
    keep: impl Fn(usize) -> bool,
) -> VortexResult<()> {
    let len = values.len();
    // Only the prefix can pad the allocation. Bits outside the window are deliberately set.
    let mut packed = vec![0xffu8; byte_prefix + (bit_offset + len).div_ceil(8)];
    let mut expected = Vec::new();
    for (row, &value) in values.iter().enumerate() {
        if keep(row) {
            expected.push(value);
        } else {
            let bit = bit_offset + row;
            packed[byte_prefix + bit / 8] &= !(1 << (bit % 8));
        }
    }
    assert!(expected.len() <= capacity);
    expected.resize(capacity, sentinel);

    let owner = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let mut launch = owner.fork()?;
    assert_ne!(owner.stream().cu_stream(), launch.stream().cu_stream());
    let reader = owner
        .stream()
        .context()
        .new_stream()
        .map_err(VortexError::external)?;
    let input = upload(&owner, values)?;
    let mask = upload(&owner, &packed)?;
    let mut output = upload(&owner, &vec![sentinel; capacity])?;
    let plan = SelectPlan::new::<T>(len)?;
    let mut scratch = SelectPlan::new::<T>(scratch_rows)?.allocate(&owner)?;
    // SAFETY: The mask covers exactly the requested bit range (up to byte rounding), and
    // its popcount fits in output. The buffers are distinct, in the same context, and all
    // cross-stream accesses, including frees, go through the driver.
    unsafe {
        plan.enqueue(
            &mut launch,
            input.as_view(),
            mask.slice(byte_prefix..),
            bit_offset,
            &mut output,
            &mut scratch,
        )?;
    }
    drop(scratch);
    drop(input);
    drop(mask);

    if capacity == 0 {
        // There is no address to copy from. Surface any asynchronous fault from a stray write.
        return launch.stream().synchronize().map_err(VortexError::external);
    }
    // Read on a third stream: neither the launch nor the frees on the owner stream are a fence here.
    let actual = reader.clone_dtoh(&output).map_err(VortexError::external)?;
    for (slot, (got, want)) in actual.into_iter().zip(expected).enumerate() {
        assert_eq!(got, want, "output slot {slot}, bit offset {bit_offset}");
    }
    Ok(())
}

fn check_unaligned(
    len: usize,
    bit_offset: usize,
    capacity: usize,
    keep: impl Fn(usize) -> bool,
) -> VortexResult<()> {
    let values: Vec<_> = (0..u32::try_from(len)?).collect();
    check_select(&values, (1, bit_offset), SENTINEL, capacity, len, keep)
}

fn mixed_warps(row: usize) -> bool {
    row / WARP_ROWS % 3 == 1 || row.is_multiple_of(5)
}

fn check_width<T: CubFilterable + DeviceRepr + Send + Sync + Eq + Debug>(
    value: impl Fn(u16) -> T,
    sentinel: T,
) -> VortexResult<()> {
    let len = 2 * TILE_ROWS + 5;
    let values: Vec<_> = (0..u16::try_from(len)?).map(value).collect();
    // Reuse oversized scratch within one mode for each width. A longer plan across
    // the bounded/hierarchical cutoff need not have enough capacity.
    check_select(&values, (0, 31), sentinel, len, 4 * TILE_ROWS, |row| {
        mixed_warps(row) || row == len - 1
    })
}

#[crate::test]
fn test_select_aligned_shift_31_all_widths() -> VortexResult<()> {
    check_width(|r| u8::try_from(r % 251).expect("fits a byte"), u8::MAX)?;
    check_width(|r| r, u16::MAX)?;
    check_width(u32::from, u32::MAX)?;
    check_width(|r| u64::from(r) << 32 | u64::from(!r), u64::MAX)?;
    check_width(|r| i128::from(r) << 80 | i128::from(!r), i128::MIN)?;
    check_width(
        |r| i256::from_parts(u128::from(r) << 80 | u128::from(!r), -1 - i128::from(r)),
        i256::MIN,
    )
}

#[crate::test]
fn test_select_unaligned_mask_mixed_warps() -> VortexResult<()> {
    // Each native warp handles 32 words of 32 rows. Put the full warp after a partial
    // one so its contiguous copy must start at a compacted, nonzero output position.
    let len = 2 * WARP_ROWS + 13;
    for offset in [0, 5, 37] {
        check_unaligned(len, offset, len, |row| mixed_warps(row) || row == len - 1)?;
    }
    Ok(())
}

#[crate::test]
fn test_select_shifted_u32_at_tile_boundaries() -> VortexResult<()> {
    // The last case fills the bounded grid with a three-row final tile. Set bits outside
    // the shifted mask window must not spill into the sentinel tail.
    for len in [TILE_ROWS, TILE_ROWS + 1, 1024 * WARP_ROWS + 3] {
        check_unaligned(len, 39, len, |row| row % 3 != 1)?;
    }
    Ok(())
}

#[crate::test]
fn test_select_ragged_multilevel_grid() -> VortexResult<()> {
    // 258 tiles: the ragged last tile needs both the carry from the first group of
    // 256 tiles and the local prefix from the preceding tile in the second group.
    let len = 257 * TILE_ROWS + 19;
    check_unaligned(len, 7, len, |row| row.is_multiple_of(13) || row == len - 1)
}

#[crate::test]
fn test_select_no_rows() -> VortexResult<()> {
    check_unaligned(97, 37, 97, |_| false)?; // Every sentinel must survive.
    check_unaligned(96, 0, 0, |_| false)?; // Nonempty input, genuinely zero output capacity.
    check_unaligned(TILE_ROWS + 1, 0, 0, |_| false)?;
    check_unaligned(0, 0, 0, |_| false)
}

// A valid Rust view of this record can start at an odd byte; a two-byte scatter cannot.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct BytePair([u8; 2]);

// SAFETY: Exactly two bytes, with no padding or invalid bit patterns.
unsafe impl DeviceRepr for BytePair {}

impl CubFilterable for BytePair {
    fn get_temp_size(len: i64) -> Result<usize, CubError> {
        // Make an undersized CUB scratch fixture independent of its device-specific rounding.
        Ok(usize::try_from(len).expect("test plan length fits usize"))
    }

    unsafe fn filter_bytemask(
        _: *mut c_void,
        _: usize,
        _: *const Self,
        _: *const u8,
        _: *mut Self,
        _: *mut i64,
        _: i64,
        _: cudaStream_t,
    ) -> Result<(), CubError> {
        unreachable!("guard tests must not dispatch")
    }

    unsafe fn filter_bitmask(
        _: *mut c_void,
        _: usize,
        _: *const Self,
        _: *const u8,
        _: u64,
        _: *mut Self,
        _: *mut i64,
        _: i64,
        _: cudaStream_t,
    ) -> Result<(), CubError> {
        unreachable!("guard tests must not dispatch")
    }
}

#[derive(Debug)]
struct NoLaunch;

impl LaunchStrategy for NoLaunch {
    fn event_flags(&self) -> Option<CUevent_flags> {
        panic!("invalid select arguments reached kernel launch")
    }

    fn on_complete(&self, _: &CudaKernelEvents, _: usize) -> VortexResult<()> {
        unreachable!("no kernel can have launched")
    }
}

#[crate::test]
fn test_select_rejects_invalid_arguments_before_launch() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?
        .with_launch_strategy(Arc::new(NoLaunch));
    let len = TILE_ROWS + 1;
    let bytes = upload(&ctx, &vec![0u8; 2 * len + 1])?;
    let pairs = |offset| {
        // SAFETY: Both views span initialized bytes, and BytePair has alignment one.
        unsafe { bytes.slice(offset..).transmute::<BytePair>(len) }
            .expect("input covers both views")
    };
    let input = pairs(0);
    let mask = upload(&ctx, &vec![0u8; len.div_ceil(8)])?;
    let mut output = upload(&ctx, &vec![BytePair([0xff; 2]); len])?;
    let plan = SelectPlan::new::<BytePair>(len)?;
    let mut scratch = plan.allocate(&ctx)?;
    let mut tiny = SelectPlan::new::<BytePair>(1)?.allocate(&ctx)?;
    let wrong_width = SelectPlan::new::<u32>(len)?;
    let mut width_scratch = wrong_width.allocate(&ctx)?;

    let mut enqueue = |plan: &SelectPlan,
                       input: CudaView<'_, BytePair>,
                       mask: CudaView<'_, u8>,
                       scratch: &mut SelectScratch| {
        // SAFETY: Distinct allocations in one context; output fits every row. Even the
        // shortened views have full backing storage. NoLaunch forbids device access if a
        // host guard regresses, including a load through the odd payload address.
        unsafe { plan.enqueue(&mut ctx, input, mask, 0, &mut output, scratch) }
    };
    let full = mask.as_view();
    let short = mask.slice(..mask.len() - 1);
    for (result, guard) in [
        (
            enqueue(&plan, input, short, &mut scratch),
            "mask is too short",
        ),
        (
            enqueue(&plan, input.slice(..len - 1), full, &mut scratch),
            "self.len",
        ),
        (enqueue(&plan, input, full, &mut tiny), "scratch"),
        (enqueue(&plan, pairs(1), full, &mut scratch), "alignment"),
    ] {
        let error = result.expect_err("invalid arguments must be rejected");
        assert!(
            error.to_string().contains(guard),
            "expected {guard}: {error}"
        );
    }
    // Both scratch and payload match the length; only the planned width is wrong.
    assert!(enqueue(&wrong_width, input, full, &mut width_scratch).is_err());
    Ok(())
}
