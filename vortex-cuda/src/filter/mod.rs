// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Copies fixed-width records selected by a packed mask, preserving input order.
//!
//! A single tile scatters directly. With multiple tiles, each tile's output starts after all
//! records selected by earlier tiles. The kernels in `kernels/src/packed_filter.cu` find that
//! offset by summing earlier tile counts for bounded four-byte inputs, or by scanning groups
//! of tile counts for the general case.
//!
//! Example: starting at bit 1 of `0b0001_0100`, the records `[10, 20, 30, 40]` see bits
//! `[0, 1, 0, 1]` (least-significant bit first). The filter writes `[20, 40]` and leaves any
//! remaining output slots untouched.

use std::ops::Range;
use std::sync::Arc;

use vortex::array::buffer::BufferHandle;
use vortex::buffer::BitBuffer;
use vortex::dtype::half::f16;
use vortex::dtype::i256;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaStream;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::DeviceSlice;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::CudaReadGuards;
use crate::dynamic_dispatch::FILTER_MAX_BOUNDED_TILES;
use crate::kernel::checked_grid_dim_x;

// Each counting thread handles one 32-bit mask word in packed_filter.cu.
const THREADS_PER_BLOCK: u32 = 256;
const WARPS_PER_BLOCK: u32 = THREADS_PER_BLOCK / 32;
const ROWS_PER_TILE: usize = THREADS_PER_BLOCK as usize * 32;
const ROWS_PER_WARP_TILE: usize = 32 * 32;
// The last standalone scatter block reads at most four preceding counts per thread.
const MAX_BOUNDED_ROWS: usize = FILTER_MAX_BOUNDED_TILES as usize * ROWS_PER_WARP_TILE;

#[repr(C)]
struct PackedMask {
    data: u64,
    bytes: u64,
    shift: u32,
    _padding: u32,
}

// SAFETY: Matches the device Mask parameter, including the tail padding. Its device address
// is protected by a read guard until both count and scatter have been enqueued.
unsafe impl DeviceRepr for PackedMask {}

impl PackedMask {
    /// Returns the mask's byte range, including leading bytes needed for aligned word loads.
    fn window(mask_bytes: usize, bit_offset: usize, len: usize) -> VortexResult<Range<usize>> {
        let end_bit = bit_offset
            .checked_add(len)
            .ok_or_else(|| vortex_err!("Packed filter mask bit range overflows"))?;
        let end_byte = end_bit.div_ceil(8);
        vortex_ensure!(end_byte <= mask_bytes, "Packed filter mask is too short");
        Ok(bit_offset / 32 * 4..end_byte)
    }

    /// Describes the device window from [`Self::window`] using the original mask's bit offset.
    fn new(data: u64, bytes: usize, bit_offset: usize) -> Self {
        Self {
            data,
            bytes: bytes as u64,
            shift: u32::try_from(bit_offset % 32)
                .vortex_expect("bit offset within a word fits in u32"),
            _padding: 0,
        }
    }
}

/// Packed input to the filtered decode kernel, immediately after its plan header.
#[repr(C)]
pub(crate) struct FilterOffsets {
    mask: PackedMask,
    levels: u64,
}

const _: () = {
    assert!(size_of::<PackedMask>() == 24);
    assert!(size_of::<FilterOffsets>() == 32);
};

impl FilterOffsets {
    /// Prepare counts or prefixes for warp-sized decode tiles. The decode launch tracks
    /// reads of the mask and scratch with the other plan buffers.
    pub(crate) fn upload(
        mask: &BitBuffer,
        device_buffers: &mut Vec<BufferHandle>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        let len = mask.len();
        let window = PackedMask::window(mask.inner().len(), mask.offset(), len)?;
        let flags = ctx.copy_to_device(&mask.inner().as_slice()[window])?;
        let mode = if len > ROWS_PER_WARP_TILE && len <= MAX_BOUNDED_ROWS {
            TileMode::WarpCounts
        } else {
            TileMode::WarpScan
        };
        let tiles = FilterTiles::new(len, mode)?;
        let mut scratch = tiles.allocate(ctx)?;
        let stream = ctx.stream().clone();
        let mut guards = CudaReadGuards::with_capacity(2);
        let data = guards.track_read(&flags, &stream)?;
        let offsets = Self {
            mask: PackedMask::new(data, flags.len(), mask.offset()),
            levels: tiles.track_scratch(&mut scratch, &stream, &mut guards)?,
        };
        // SAFETY: The mask window and scratch cover these tiles. The guards order both
        // buffers on this stream until all count and scan launches have been enqueued.
        let result = unsafe { tiles.launch_prefixes(ctx, &offsets) };
        guards.finish_after(result, "packed filter prefixes")?;
        device_buffers.push(flags);
        if let Some(levels) = scratch.levels {
            let levels = CudaDeviceBuffer::new(levels)?;
            device_buffers.push(BufferHandle::new_device(Arc::new(levels)));
        }
        Ok(offsets)
    }
}

/// A fixed-width device payload supported by packed-mask filtering.
pub trait FilterElement: DeviceRepr + Copy + 'static {}

impl FilterElement for u8 {}
impl FilterElement for i8 {}
impl FilterElement for u16 {}
impl FilterElement for i16 {}
impl FilterElement for u32 {}
impl FilterElement for i32 {}
impl FilterElement for u64 {}
impl FilterElement for i64 {}
impl FilterElement for f16 {}
impl FilterElement for f32 {}
impl FilterElement for f64 {}
impl FilterElement for i128 {}
impl FilterElement for i256 {}

/// The shape of a stable packed-mask filter for a fixed input length and record width.
pub struct FilterPlan {
    record_width: usize,
    tiles: FilterTiles,
    scatter_kernel: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TileMode {
    /// One block counts 8,192 rows; standalone scatter reads scanned prefixes.
    BlockScan,
    /// One warp counts 1,024 rows; the consumer sums earlier counts.
    WarpCounts,
    /// One warp counts 1,024 rows; filtered decode reads scanned prefixes.
    WarpScan,
}

struct FilterTiles {
    len: usize,
    mode: TileMode,
    num_tiles: u32,
    scratch_entries: usize,
}

/// Reusable device storage for tile counts or prefix levels.
pub struct FilterScratch {
    levels: Option<CudaSlice<u64>>,
}

impl FilterPlan {
    /// Plans a filter for `len` records of type `T` without reading the mask.
    ///
    /// A single tile needs no scratch. Larger four-byte inputs can use one count per tile while
    /// rereading earlier counts is cheap; other multi-tile plans reserve space for each scan level.
    pub fn new<T: FilterElement>(len: usize) -> VortexResult<Self> {
        let record_width = size_of::<T>();
        let mode = if record_width == 4 && len > ROWS_PER_TILE && len <= MAX_BOUNDED_ROWS {
            TileMode::WarpCounts
        } else {
            TileMode::BlockScan
        };
        let scatter_kernel = match record_width {
            1 => "scatter_1",
            2 => "scatter_2",
            4 if mode == TileMode::WarpCounts => "bounded_scatter_4",
            4 if len > ROWS_PER_TILE => "hierarchical_scatter_4",
            4 => "scatter_4",
            8 => "scatter_8",
            16 => "scatter_16",
            32 => "scatter_32",
            _ => vortex_bail!("Unsupported packed filter record width: {record_width}"),
        };
        Ok(Self {
            record_width,
            tiles: FilterTiles::new(len, mode)?,
            scatter_kernel,
        })
    }

    /// Allocates reusable scratch on `ctx`; empty and single-tile plans need none.
    ///
    /// Scratch can serve another plan in the same context if it has enough `u64` entries.
    /// A longer input need not require more entries: switching away from rereading counts
    /// also switches to larger tiles.
    pub fn allocate(&self, ctx: &CudaExecutionCtx) -> VortexResult<FilterScratch> {
        self.tiles.allocate(ctx)
    }

    /// Copies selected records in order to the start of `output`, leaving its tail untouched.
    ///
    /// Bit `bit_offset + i` selects input row `i`. The input must match the planned length
    /// and record width. The passes run on `ctx`'s stream; tracked accesses on other streams
    /// wait for them without a host-side synchronization.
    ///
    /// # Safety
    ///
    /// `output` must hold at least as many records as there are set bits in the mask window.
    /// The mask bytes (including leading bytes of a shifted word) and selected inputs must be
    /// initialized. All buffers must belong to `ctx`'s CUDA context. During execution, the
    /// mask and input must remain unchanged and
    /// not alias either writable buffer. Accesses not managed by the driver must be ordered
    /// with respect to the enqueued work.
    pub unsafe fn enqueue<T: FilterElement>(
        &self,
        ctx: &mut CudaExecutionCtx,
        input: CudaView<'_, T>,
        mask: CudaView<'_, u8>,
        bit_offset: usize,
        output: &mut CudaSlice<T>,
        scratch: &mut FilterScratch,
    ) -> VortexResult<()> {
        vortex_ensure_eq!(self.record_width, size_of::<T>());
        vortex_ensure_eq!(input.len(), self.tiles.len);
        let window = PackedMask::window(mask.len(), bit_offset, self.tiles.len)?;
        if self.tiles.len == 0 {
            return Ok(());
        }

        let stream = ctx.stream().clone();
        let context = stream.context().cu_ctx();
        vortex_ensure!(
            input.stream().context().cu_ctx() == context
                && mask.stream().context().cu_ctx() == context
                && output.context().cu_ctx() == context,
            "Packed filter buffers belong to a different CUDA context"
        );
        // Unlike tracked slice arguments, pointers embedded in a struct or passed as scalars
        // need explicit guards. Track scratch once across all its writes and the final read.
        let mut guards = CudaReadGuards::with_capacity(3);
        let levels = self.tiles.track_scratch(scratch, &stream, &mut guards)?;
        let (input_ptr, guard) = input.device_ptr(&stream).map_err(VortexError::external)?;
        guards.push(guard);
        let alignment = size_of::<T>().min(16) as u64;
        vortex_ensure!(
            input_ptr.is_multiple_of(alignment)
                && output.device_address().is_multiple_of(alignment),
            "Packed filter payloads require {alignment}-byte alignment"
        );
        let window = mask.slice(window);
        let (data, guard) = window
            .into_device_ptr(&stream)
            .map_err(VortexError::external)?;
        guards.push(guard);
        let offsets = FilterOffsets {
            mask: PackedMask::new(data, window.len(), bit_offset),
            levels,
        };
        // SAFETY: The checked views cover the plan, and the caller guarantees output capacity.
        // Finish the pointer guards even if a later launch fails after an earlier one succeeds.
        let launch_result = unsafe { self.launch_tiles(ctx, &offsets, input_ptr, output) };
        guards.finish_after(launch_result, "packed filter buffers")
    }

    /// Enqueues the count, scan, and scatter passes needed by this plan on one stream.
    ///
    /// A single tile starts at slot zero and needs only scatter. With multiple tiles, scatter
    /// either sums the earlier counts directly or uses the scanned counts. In the latter case,
    /// adding the prefix from each scan level gives the tile's first output slot.
    ///
    /// # Safety
    ///
    /// The pointers must refer to the validated input, mask window, and scratch for this plan
    /// under the buffer and ordering requirements of [`Self::enqueue`]. Their stream guards
    /// must cover every launch, including launches queued before an error.
    unsafe fn launch_tiles<T: FilterElement>(
        &self,
        ctx: &mut CudaExecutionCtx,
        offsets: &FilterOffsets,
        input_ptr: u64,
        output: &mut CudaSlice<T>,
    ) -> VortexResult<()> {
        // SAFETY: The caller guarantees the mask and scratch are valid for these tiles.
        unsafe { self.tiles.launch_prefixes(ctx, offsets)? };
        let len = self.tiles.len as u64;
        let scatter = ctx.load_function_with_suffixes("packed_filter", &[self.scatter_kernel])?;
        ctx.launch_kernel_config(
            &scatter,
            tile_launch_config(self.tiles.num_tiles),
            self.tiles.len,
            |args| {
                args.arg(&offsets.mask)
                    .arg(&len)
                    .arg(&input_ptr)
                    .arg(output)
                    .arg(&offsets.levels);
            },
        )
    }
}

impl FilterTiles {
    /// Sizes the tile grid and scratch for either raw counts or a hierarchy of prefixes.
    fn new(len: usize, mode: TileMode) -> VortexResult<Self> {
        let rows_per_tile = match mode {
            TileMode::BlockScan => ROWS_PER_TILE,
            TileMode::WarpCounts | TileMode::WarpScan => ROWS_PER_WARP_TILE,
        };
        let num_tiles = checked_grid_dim_x(len.div_ceil(rows_per_tile))?;
        let scratch_entries = if mode == TileMode::WarpCounts {
            num_tiles as usize
        } else {
            scan_levels(num_tiles).map(|(len, _)| len as usize).sum()
        };
        Ok(Self {
            len,
            mode,
            num_tiles,
            scratch_entries,
        })
    }

    /// Allocates device scratch only when the filter spans multiple tiles.
    fn allocate(&self, ctx: &CudaExecutionCtx) -> VortexResult<FilterScratch> {
        let levels = (self.scratch_entries != 0)
            .then(|| ctx.device_alloc::<u64>(self.scratch_entries))
            .transpose()?;
        Ok(FilterScratch { levels })
    }

    /// Validates scratch and guards its writes on `stream`. Returns zero if no scratch is needed.
    fn track_scratch<'a>(
        &self,
        scratch: &'a mut FilterScratch,
        stream: &'a CudaStream,
        guards: &mut CudaReadGuards<'a>,
    ) -> VortexResult<u64> {
        if self.scratch_entries == 0 {
            return Ok(0);
        }
        let levels = scratch
            .levels
            .as_mut()
            .filter(|levels| levels.len() >= self.scratch_entries)
            .ok_or_else(|| {
                vortex_err!("Packed filter scratch needs {} u64s", self.scratch_entries)
            })?;
        vortex_ensure!(
            levels.context().cu_ctx() == stream.context().cu_ctx(),
            "Packed filter scratch context mismatch"
        );
        let (ptr, guard) = levels
            .device_ptr_mut(stream)
            .map_err(VortexError::external)?;
        guards.push(guard);
        Ok(ptr)
    }

    /// Enqueues mask-only passes shared by standalone scatter and filtered decode.
    ///
    /// # Safety
    ///
    /// `offsets` must reference this plan's initialized mask window and disjoint, writable
    /// scratch, with stream guards covering every launch.
    unsafe fn launch_prefixes(
        &self,
        ctx: &mut CudaExecutionCtx,
        offsets: &FilterOffsets,
    ) -> VortexResult<()> {
        if self.num_tiles <= 1 {
            return Ok(());
        }
        let len = self.len as u64;
        let (count_kernel, num_blocks) = match self.mode {
            TileMode::BlockScan => ("count", self.num_tiles),
            TileMode::WarpCounts | TileMode::WarpScan => {
                ("bounded_count", self.num_tiles.div_ceil(WARPS_PER_BLOCK))
            }
        };
        let count = ctx.load_function_with_suffixes("packed_filter", &[count_kernel])?;
        ctx.launch_kernel_config(&count, tile_launch_config(num_blocks), self.len, |args| {
            args.arg(&offsets.mask).arg(&len).arg(&offsets.levels);
        })?;
        if self.mode == TileMode::WarpCounts {
            return Ok(());
        }

        let scan = ctx.load_function_with_suffixes("packed_filter", &["scan"])?;
        let mut start = 0u64;
        for (len, groups) in scan_levels(self.num_tiles) {
            ctx.launch_kernel_config(&scan, tile_launch_config(groups), len as usize, |args| {
                args.arg(&offsets.levels).arg(&start).arg(&len);
            })?;
            start += u64::from(len);
        }
        Ok(())
    }
}

/// Each scan level needs one scratch entry per input and one block per group.
/// The final single group has no parent level to allocate or launch.
fn scan_levels(mut len: u32) -> impl Iterator<Item = (u32, u32)> {
    std::iter::from_fn(move || {
        if len <= 1 {
            return None;
        }
        let inputs = len;
        len = inputs.div_ceil(THREADS_PER_BLOCK);
        Some((inputs, len))
    })
}

/// Configures a one-dimensional grid of 256-thread blocks for the packed filter kernels.
///
/// `num_blocks` is at most the tile count checked during planning. The kernels declare their
/// shared storage statically, so none of these launches request dynamic shared memory.
fn tile_launch_config(num_blocks: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    //! Stable filtering, output bounds, and stream lifetimes through the shared filter API.

    use std::fmt::Debug;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex::dtype::i256;
    use vortex::error::VortexError;
    use vortex::error::VortexResult;
    use vortex_cuda_driver::CudaSlice;
    use vortex_cuda_driver::CudaView;
    use vortex_cuda_driver::DeviceRepr;
    use vortex_cuda_driver::sys::CUevent_flags;

    use super::FilterElement;
    use super::FilterPlan;
    use super::FilterScratch;
    use crate::CudaExecutionCtx;
    use crate::CudaKernelEvents;
    use crate::CudaSession;
    use crate::LaunchStrategy;

    const WARP_ROWS: usize = 32 * 32;
    const TILE_ROWS: usize = 256 * 32;
    // One full warp beyond the bounded four-byte route.
    const FULL_END_LEN: usize = 1026 * WARP_ROWS;
    const SENTINEL: u32 = u32::MAX;

    /// Uploads a typed fixture on its owner's stream.
    ///
    /// Copy into a typed allocation so wide records such as `i256` need no `ValidAsZeroBits` bound.
    /// The tracked copy also orders a subsequent read on the launch stream.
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

    /// Checks a device filter against the rows selected in order by a host predicate.
    ///
    /// Bits outside the mask window stay set and unused output slots must retain `sentinel`.
    /// Upload, launch, and readback use different streams; dropping the inputs and scratch before
    /// readback exercises their tracked lifetimes without an intervening host wait.
    fn check_filter<T: FilterElement + Send + Sync + Eq + Debug>(
        values: &[T],
        input_prefix: usize,
        (byte_prefix, bit_offset): (usize, usize),
        sentinel: T,
        capacity: usize,
        scratch_rows: usize,
        keep: impl Fn(usize) -> bool,
    ) -> VortexResult<()> {
        let rows = &values[input_prefix..];
        let len = rows.len();

        let mut packed = vec![0xffu8; byte_prefix + (bit_offset + len).div_ceil(8)];
        let mut expected = Vec::new();
        for (row, &value) in rows.iter().enumerate() {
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
        let plan = FilterPlan::new::<T>(len)?;
        let mut scratch = FilterPlan::new::<T>(scratch_rows)?.allocate(&owner)?;
        // SAFETY: The mask covers exactly the requested bit range (up to byte rounding), and
        // its popcount fits in output. The buffers are distinct, in the same context, and all
        // cross-stream accesses, including frees, go through the driver.
        unsafe {
            plan.enqueue(
                &mut launch,
                input.slice(input_prefix..),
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
        assert_eq!(actual.len(), expected.len());
        for (slot, (got, want)) in actual.into_iter().zip(expected).enumerate() {
            assert_eq!(got, want, "output slot {slot}, bit offset {bit_offset}");
        }
        Ok(())
    }

    /// Checks a mask view that starts one byte into its allocation.
    ///
    /// Each input value is its row index, so a misplaced selection or carry is visible in the
    /// output. The view ends at the last required byte, even when the last word is incomplete.
    fn check_unaligned(
        len: usize,
        bit_offset: usize,
        capacity: usize,
        keep: impl Fn(usize) -> bool,
    ) -> VortexResult<()> {
        let values: Vec<_> = (0..u32::try_from(len)?).collect();
        check_filter(&values, 0, (1, bit_offset), SENTINEL, capacity, len, keep)
    }

    /// Selects full warps interleaved with sparse ones.
    ///
    /// The first full warp follows a partially selected warp, so its contiguous copy must land
    /// at a compacted, nonzero position rather than at its original row index.
    fn mixed_warps(row: usize) -> bool {
        row / WARP_ROWS % 3 == 1 || row.is_multiple_of(5)
    }

    /// Checks that every supported scatter width preserves complete records.
    ///
    /// The mask starts at bit 31 of an aligned word, so each logical word spans two physical ones.
    /// The last selected row is the first row beyond a single tile. Wide payloads vary in their
    /// high and low bits, and scratch from a larger plan is reused.
    #[rstest]
    #[case::u8(|r| u8::try_from(r % 251).expect("fits a byte"), u8::MAX)]
    #[case::u16(|r| r, u16::MAX)]
    #[case::u32(u32::from, u32::MAX)]
    #[case::u64(|r: u16| u64::from(r) << 32 | u64::from(!r), u64::MAX)]
    #[case::i128(|r: u16| i128::from(r) << 80 | i128::from(!r), i128::MIN)]
    #[case::i256(
        |r: u16| i256::from_parts(u128::from(r) << 80 | u128::from(!r), -1 - i128::from(r)),
        i256::MIN,
    )]
    #[crate::test]
    fn test_filter_aligned_shift_31_all_widths<T: FilterElement + Send + Sync + Eq + Debug>(
        #[case] value: fn(u16) -> T,
        #[case] sentinel: T,
    ) -> VortexResult<()> {
        let len = TILE_ROWS + 1;
        let values: Vec<_> = (0..u16::try_from(len)?).map(value).collect();
        check_filter(&values, 0, (0, 31), sentinel, len, 4 * TILE_ROWS, |row| {
            mixed_warps(row) || row == len - 1
        })
    }

    /// Checks stable compaction across the four-byte filter's tile boundaries.
    ///
    /// The largest bounded grid ends with just three rows here. In the 258-tile grid the
    /// last row needs both a carry from the first 256
    /// tiles and a local prefix in the second group. Keeping it makes either missing carry visible.
    #[rstest]
    #[case::exact_single_tile(TILE_ROWS, 0)]
    #[case::last_bounded_tile_grid(1024 * WARP_ROWS + 3, 39)]
    #[case::ragged_multilevel_grid(257 * TILE_ROWS + 19, 7)]
    #[crate::test]
    fn test_filter_u32_at_tile_boundaries(
        #[case] len: usize,
        #[case] offset: usize,
    ) -> VortexResult<()> {
        check_unaligned(len, offset, len, |row| mixed_warps(row) || row == len - 1)
    }

    /// Checks a fully selected final warp at the end of exact-size allocations.
    ///
    /// Beyond the bounded cutoff the aligned case permits vector copies. Shifting only the source
    /// or only the compacted destination must prevent an unaligned vector access at the boundary.
    #[rstest]
    #[case::aligned(0, 0)]
    #[case::shifted_source(1, 0)]
    #[case::shifted_destination(0, 1)]
    #[crate::test]
    fn test_filter_full_warp_at_allocation_end(
        #[case] input_prefix: usize,
        #[case] drop_first: usize,
    ) -> VortexResult<()> {
        let values: Vec<_> = (0..u32::try_from(FULL_END_LEN + input_prefix)?).collect();
        check_filter(
            &values,
            input_prefix,
            (1, 39),
            SENTINEL,
            FULL_END_LEN - drop_first,
            FULL_END_LEN,
            |row| row >= drop_first,
        )
    }

    /// Checks that mixed batches read only selected payloads.
    ///
    /// Every four-bit selection pattern occurs in the first batch and the last nibble is clipped.
    /// Only selected rows are initialized: the host comparison checks their order, while CUDA
    /// initcheck can detect a read from a hole even if it leaves no trace in the output.
    #[crate::test]
    fn test_filter_initcheck_selected_payload_only() -> VortexResult<()> {
        let len = FULL_END_LEN + 3;
        let offset = 39;
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let stream = ctx.stream().clone();

        let mut input = ctx.device_alloc::<u32>(len)?;
        assert_eq!(input.device_address() % 16, 0);
        let mut packed = vec![0u8; (offset + len).div_ceil(8)];
        let mut expected = Vec::new();

        let batch = (0..128).filter(|row| (row / 4) & (1 << (row % 4)) != 0);
        for row in batch.chain([len - 3, len - 1]) {
            let bit = offset + row;
            packed[bit / 8] |= 1 << (bit % 8);
            let value = u32::try_from(row)?;
            stream
                .memcpy_htod(&[value], &mut input.slice_mut(row..row + 1))
                .map_err(VortexError::external)?;
            expected.push(value);
        }
        // Use ordinary HtoD copies so initcheck can track which bytes the fixture initializes.
        let mask = stream.clone_htod(&packed).map_err(VortexError::external)?;
        expected.resize(expected.len() + 4, SENTINEL);
        let mut output = stream
            .clone_htod(&vec![SENTINEL; expected.len()])
            .map_err(VortexError::external)?;
        let plan = FilterPlan::new::<u32>(len)?;
        let mut scratch = plan.allocate(&ctx)?;
        // SAFETY: Distinct allocations on this stream; the shifted mask selects only initialized
        // input, and its popcount fits in output.
        unsafe {
            plan.enqueue(
                &mut ctx,
                input.as_view(),
                mask.as_view(),
                offset,
                &mut output,
                &mut scratch,
            )?;
        }
        assert_eq!(
            stream.clone_dtoh(&output).map_err(VortexError::external)?,
            expected
        );
        Ok(())
    }

    /// Checks empty input and nonempty masks that select nothing.
    ///
    /// The nonempty window is surrounded by set padding bits. None is a row, so even a
    /// zero-capacity output must be safe. Empty input needs no launch.
    #[rstest]
    #[case::shifted_all_false(TILE_ROWS + 1, 37)]
    #[case::empty_input(0, 0)]
    #[crate::test]
    fn test_filter_no_rows(#[case] len: usize, #[case] offset: usize) -> VortexResult<()> {
        check_unaligned(len, offset, 0, |_| false)
    }

    /// A two-byte record with byte alignment.
    ///
    /// An odd address is valid for this Rust type but not for a two-byte scatter. This lets the
    /// alignment test reach the device-address check without creating a misaligned Rust view.
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    struct BytePair([u8; 2]);

    // SAFETY: Exactly two bytes, with no padding or invalid bit patterns.
    unsafe impl DeviceRepr for BytePair {}

    impl FilterElement for BytePair {}

    /// Rejects kernel launches during argument validation tests.
    ///
    /// Requesting event flags happens before submission, so a missing guard fails the test without
    /// allowing a kernel to access an invalid view.
    #[derive(Debug)]
    struct NoLaunch;

    impl LaunchStrategy for NoLaunch {
        /// Rejects the launch before any arguments reach the device.
        ///
        /// The executor requests event flags before submission, even when timing is disabled.
        fn event_flags(&self) -> Option<CUevent_flags> {
            panic!("invalid filter arguments reached kernel launch")
        }

        /// Rejects an unexpected completion callback.
        ///
        /// Validation failures must not produce either a kernel launch or a timing event.
        fn on_complete(&self, _: &CudaKernelEvents, _: usize) -> VortexResult<()> {
            unreachable!("no kernel can have launched")
        }
    }

    /// Checks that invalid filter arguments are rejected before device work is submitted.
    ///
    /// Each call changes one property of a valid fixture. In particular, the wrong-width plan
    /// gets its own correctly sized scratch, so a scratch-capacity error cannot mask the mismatch.
    #[crate::test]
    fn test_filter_rejects_invalid_arguments_before_launch() -> VortexResult<()> {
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
        let plan = FilterPlan::new::<BytePair>(len)?;
        let mut scratch = plan.allocate(&ctx)?;
        let mut tiny = FilterPlan::new::<BytePair>(1)?.allocate(&ctx)?;
        let wrong_width = FilterPlan::new::<u32>(len)?;
        let mut width_scratch = wrong_width.allocate(&ctx)?;

        let mut enqueue = |plan: &FilterPlan,
                           input: CudaView<'_, BytePair>,
                           mask: CudaView<'_, u8>,
                           scratch: &mut FilterScratch| {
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
                "input.len()",
            ),
            (enqueue(&plan, input, full, &mut tiny), "scratch"),
            (enqueue(&plan, pairs(1), full, &mut scratch), "alignment"),
            (
                enqueue(&wrong_width, input, full, &mut width_scratch),
                "self.record_width",
            ),
        ] {
            let error = result.expect_err("invalid arguments must be rejected");
            assert!(
                error.to_string().contains(guard),
                "expected {guard}: {error}"
            );
        }

        Ok(())
    }
}
