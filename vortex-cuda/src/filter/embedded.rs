// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stable device-side filtering with a packed, least-significant-bit-first mask.

use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::DeviceSlice;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaExecutionCtx;
use crate::CudaReadGuards;
use crate::kernel::checked_grid_dim_x;

// Match the word per thread and scan group size in packed_filter.cu.
const THREADS: u32 = 256;
const TILE: usize = THREADS as usize * 32;
const WARPS: u32 = THREADS / 32;
const BOUNDED_TILE: usize = 32 * 32;
// Scatter reads all prior counts. Cap the last block at four u64 reads per thread.
const MAX_BOUNDED_TILES: usize = 1025;
const MODULE: &str = "packed_filter";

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

fn scatter_suffix(width: usize) -> VortexResult<&'static str> {
    Ok(match width {
        1 => "scatter_1",
        2 => "scatter_2",
        4 => "scatter_4",
        8 => "scatter_8",
        16 => "scatter_16",
        32 => "scatter_32",
        _ => vortex_bail!("Unsupported packed filter record width: {width}"),
    })
}

fn config(blocks: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// A fixed-width device payload supported by packed-mask filtering.
pub trait FilterElement: DeviceRepr + Copy + 'static {}

/// The shape of a stable packed-mask filter for a fixed input length and record width.
pub struct FilterPlan {
    len: usize,
    tiles: u32,
    scratch_len: usize,
    width_suffix: &'static str,
    bounded: bool,
}

/// Reusable device storage for tile counts or prefix levels.
pub struct FilterScratch {
    levels: Option<CudaSlice<u64>>,
}

impl FilterPlan {
    /// Plans a filter without allocating device memory or reading the mask.
    pub fn new<T: FilterElement>(len: usize) -> VortexResult<Self> {
        let width_suffix = scatter_suffix(size_of::<T>())?;
        let bounded = size_of::<T>() == 4 && len > TILE && len <= MAX_BOUNDED_TILES * BOUNDED_TILE;
        let tiles = checked_grid_dim_x(len.div_ceil(if bounded { BOUNDED_TILE } else { TILE }))?;
        let scratch_len = if bounded {
            tiles as usize
        } else {
            let mut entries = 0;
            let mut level_len = tiles;
            while level_len > 1 {
                entries += level_len as usize;
                level_len = level_len.div_ceil(THREADS);
            }
            entries
        };
        Ok(Self {
            len,
            tiles,
            scratch_len,
            width_suffix,
            bounded,
        })
    }

    /// Allocates the planned scratch on `ctx`, independently of the payload and mask.
    pub fn allocate(&self, ctx: &CudaExecutionCtx) -> VortexResult<FilterScratch> {
        let levels = (self.scratch_len != 0)
            .then(|| ctx.device_alloc::<u64>(self.scratch_len))
            .transpose()?;
        Ok(FilterScratch { levels })
    }

    /// Copies selected input records in order to the start of `output`, leaving its tail untouched.
    /// `input` must match the planned length and width. Scratch from another plan may be reused
    /// if its capacity suffices; a longer input does not always require more scratch.
    ///
    /// # Safety
    ///
    /// `output` must hold at least the device popcount of the `input.len()` mask bits starting
    /// at `bit_offset`. All buffers must be resident in `ctx`'s CUDA context. The mask and input
    /// must remain unchanged during execution and not alias either writable buffer. Accesses
    /// not managed by the driver must be ordered with respect to the enqueued work.
    pub unsafe fn enqueue<T: FilterElement>(
        &self,
        ctx: &mut CudaExecutionCtx,
        input: CudaView<'_, T>,
        mask: CudaView<'_, u8>,
        bit_offset: usize,
        output: &mut CudaSlice<T>,
        scratch: &mut FilterScratch,
    ) -> VortexResult<()> {
        vortex_ensure_eq!(self.width_suffix, scatter_suffix(size_of::<T>())?);
        vortex_ensure_eq!(input.len(), self.len);
        let end = bit_offset
            .checked_add(self.len)
            .ok_or_else(|| vortex_err!("Packed filter mask bit range overflows"))?;
        let end_byte = end.div_ceil(8);
        vortex_ensure!(end_byte <= mask.len(), "Packed filter mask is too short");
        if self.len == 0 {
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
        let levels = if self.scratch_len == 0 {
            0
        } else {
            let levels = scratch
                .levels
                .as_mut()
                .filter(|levels| levels.len() >= self.scratch_len)
                .ok_or_else(|| {
                    vortex_err!("Packed filter scratch needs {} u64s", self.scratch_len)
                })?;
            vortex_ensure!(
                levels.context().cu_ctx() == context,
                "Packed filter scratch context mismatch"
            );
            let (ptr, guard) = levels
                .device_ptr_mut(&stream)
                .map_err(VortexError::external)?;
            guards.push(guard);
            ptr
        };
        let (input_ptr, guard) = input.device_ptr(&stream).map_err(VortexError::external)?;
        guards.push(guard);
        let alignment = size_of::<T>().min(16) as u64;
        vortex_ensure!(
            input_ptr.is_multiple_of(alignment)
                && output.device_address().is_multiple_of(alignment),
            "Packed filter payloads require {alignment}-byte alignment"
        );
        // Skip whole words, not bytes, to preserve aligned 32-bit loads for shifted masks.
        let window = mask.slice(bit_offset / 32 * 4..end_byte);
        let (data, guard) = window
            .into_device_ptr(&stream)
            .map_err(VortexError::external)?;
        guards.push(guard);
        let mask_arg = PackedMask {
            data,
            bytes: window.len() as u64,
            shift: u32::try_from(bit_offset % 32)?,
            _padding: 0,
        };
        let len = self.len as u64;
        let launch_result = (|| {
            if self.tiles > 1 {
                let (suffix, blocks) = if self.bounded {
                    ("bounded_count", self.tiles.div_ceil(WARPS))
                } else {
                    ("count", self.tiles)
                };
                let count = ctx.load_function_with_suffixes(MODULE, &[suffix])?;
                ctx.launch_kernel_config(&count, config(blocks), self.len, |args| {
                    args.arg(&mask_arg).arg(&len).arg(&levels);
                })?;
            }
            if !self.bounded && self.tiles > 1 {
                let scan = ctx.load_function_with_suffixes(MODULE, &["scan"])?;
                let mut start = 0u64;
                let mut level_len = self.tiles;
                while level_len > 1 {
                    let blocks = level_len.div_ceil(THREADS);
                    ctx.launch_kernel_config(&scan, config(blocks), level_len as usize, |args| {
                        args.arg(&levels).arg(&start).arg(&level_len);
                    })?;
                    start += u64::from(level_len);
                    level_len = blocks;
                }
            }
            let suffix = if self.bounded {
                "bounded_scatter_4"
            } else if size_of::<T>() == 4 && self.tiles > 1 {
                "hierarchical_scatter_4"
            } else {
                self.width_suffix
            };
            let scatter = ctx.load_function_with_suffixes(MODULE, &[suffix])?;
            // SAFETY: The kernel matches the checked width and alignment. Counts and prefixes
            // cover only the validated mask window; the caller guarantees output capacity.
            ctx.launch_kernel_config(&scatter, config(self.tiles), self.len, |args| {
                args.arg(&mask_arg)
                    .arg(&len)
                    .arg(&input_ptr)
                    .arg(output)
                    .arg(&levels);
            })
        })();
        guards.finish_after(launch_result, "packed filter buffers")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bounded_filter_plan_limits() -> VortexResult<()> {
        let cap = 1025 * 1024;
        for (len, bounded, tiles, entries) in [
            (8192, false, 1, 0),
            (8193, true, 9, 9),
            (cap, true, 1025, 1025),
            (cap + 1, false, 129, 129),
        ] {
            let plan = FilterPlan::new::<u32>(len)?;
            assert_eq!(
                (plan.bounded, plan.tiles, plan.scratch_len),
                (bounded, tiles, entries)
            );
        }
        let wide = FilterPlan::new::<u64>(cap)?;
        assert_eq!(
            (wide.bounded, wide.tiles, wide.scratch_len),
            (false, 129, 129)
        );
        Ok(())
    }
}
