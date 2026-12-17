// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Locates each 128-token OnPair batch in the decoded byte stream without decoding the tokens.
//!
//! Batch `i` occupies the byte range `offsets[i]..offsets[i + 1]`. The kernels in
//! `kernels/src/onpair_offsets.cu` count bytes for up to 16 batches per tile. When there
//! is more than one tile, a `u64` scan combines their totals so offsets can exceed 4 GiB.
//!
//! Example: three batches that decode to 300, 240, and 20 bytes produce `[0, 300, 540, 560]`.
//! The second batch occupies `300..540`; the final offset is the total decoded byte count.

use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaViewMut;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::kernel::checked_grid_dim_x;

/// Tokens per warp in both the CUDA offset and decode kernels.
pub(crate) const TOKENS_PER_BATCH: usize = 128;

const BATCHES_PER_TILE: usize = 16;
const TILE_THREADS: u32 = 512;
const SCAN_THREADS: u32 = 256;
const NULL_TOTALS_PTR: u64 = 0;

/// Compute the starting byte offset of each batch in a nonempty code stream.
///
/// Reads the first `num_tokens` codes at their native width (one or two bytes). Each valid
/// code contributes `lens[code]` bytes, including in a short final batch. The result has one
/// entry per batch plus a trailing total.
/// Initialize `status[0]` to zero for a fresh scan, or pass a prior status to preserve it.
/// An out-of-range code contributes zero bytes and raises the status to at least one.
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
    let num_tiles = num_batches.div_ceil(BATCHES_PER_TILE);
    let tile_launch = checked_launch_config(num_tiles, TILE_THREADS)?;
    let num_tokens_u64 = u64::try_from(num_tokens)?;
    let codes = codes.cuda_view::<u8>()?;
    let lens = lens.cuda_view::<u8>()?;
    let code_type = if code_width == 1 { "u8" } else { "u16" };
    let tile_offsets = ctx.load_function_with_suffixes("onpair_offsets", &[code_type])?;
    let mut offsets = ctx.device_alloc::<u64>(num_batches + 1)?;
    let mut tile_totals = (num_tiles > 1)
        .then(|| ctx.device_alloc::<u64>(num_tiles))
        .transpose()?;
    ctx.launch_kernel_config(&tile_offsets, tile_launch, num_tokens, |args| {
        args.arg(&codes)
            .arg(&lens)
            .arg(&dict_size)
            .arg(&num_tokens_u64)
            .arg(&mut offsets)
            .arg(status);
        if let Some(totals) = &mut tile_totals {
            args.arg(totals);
        } else {
            args.arg(&NULL_TOTALS_PTR);
        }
    })?;

    if let Some(mut tile_prefixes) = tile_totals {
        scan_tile_totals(tile_prefixes.as_view_mut(), ctx)?;
        let add_tile_prefixes =
            ctx.load_function_with_suffixes("onpair_offsets", &["add_tile_prefixes"])?;
        let num_batches_u64 = u64::try_from(num_batches)?;
        let batch_launch =
            checked_launch_config(num_batches.div_ceil(SCAN_THREADS as usize), SCAN_THREADS)?;
        ctx.launch_kernel_config(&add_tile_prefixes, batch_launch, num_batches, |args| {
            args.arg(&mut offsets)
                .arg(&tile_prefixes)
                .arg(&num_batches_u64);
        })?;
    }
    Ok(offsets)
}

/// Replaces each element in `values` with the wrapping exclusive sum of the preceding elements.
pub(crate) fn exclusive_sum_i64_in_place(
    values: &mut CudaSlice<i64>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<()> {
    let len = values.len();
    if len == 0 {
        return Ok(());
    }
    // SAFETY: Two's-complement 64-bit addition is bit-identical for `i64` and `u64`, and
    // `CudaSlice<i64>` has identical alignment and byte length to `u64`.
    let view = unsafe { values.transmute_mut::<u64>(len) }
        .ok_or_else(|| vortex_err!("i64 scan extent mismatch"))?;
    scan_tile_totals(view, ctx)
}

/// Replace decoded byte totals with their exclusive prefixes in place.
///
/// Each block handles up to 256 totals. If they fit in one block, its prefixes are final.
/// Otherwise, recursively scanning the group totals gives each group the byte count to add
/// to its local prefixes. Launch order on the same stream orders these passes.
fn scan_tile_totals(
    mut totals: CudaViewMut<'_, u64>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<()> {
    let num_totals = totals.len();
    let num_totals_u32 = u32::try_from(num_totals)?;
    let num_groups = num_totals.div_ceil(SCAN_THREADS as usize);
    let group_launch = checked_launch_config(num_groups, SCAN_THREADS)?;
    let scan_groups = ctx.load_function_with_suffixes("onpair_offsets", &["scan_tile_totals"])?;
    let mut group_totals = (num_groups > 1)
        .then(|| ctx.device_alloc::<u64>(num_groups))
        .transpose()?;
    ctx.launch_kernel_config(&scan_groups, group_launch, num_totals, |args| {
        args.arg(&mut totals);
        if let Some(parent_totals) = &mut group_totals {
            args.arg(parent_totals);
        } else {
            args.arg(&NULL_TOTALS_PTR);
        }
        args.arg(&num_totals_u32);
    })?;

    if let Some(mut group_prefixes) = group_totals {
        scan_tile_totals(group_prefixes.as_view_mut(), ctx)?;
        let add_group_prefixes =
            ctx.load_function_with_suffixes("onpair_offsets", &["add_group_prefixes"])?;
        ctx.launch_kernel_config(&add_group_prefixes, group_launch, num_totals, |args| {
            args.arg(&mut totals)
                .arg(&group_prefixes)
                .arg(&num_totals_u32);
        })?;
    }
    Ok(())
}

/// Configure a one-dimensional launch for an OnPair offset kernel.
///
/// Reject block counts above CUDA's grid limit rather than launching a partial scan.
fn checked_launch_config(num_blocks: usize, threads_per_block: u32) -> VortexResult<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (checked_grid_dim_x(num_blocks)?, 1, 1),
        block_dim: (threads_per_block, 1, 1),
        shared_mem_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::ops::Range;

    use rstest::rstest;
    use vortex::array::buffer::BufferHandle;
    use vortex::buffer::buffer;
    use vortex::error::VortexResult;
    use vortex::error::vortex_err;
    use vortex_cuda_driver::DeviceRepr;
    use vortex_cuda_driver::ValidAsZeroBits;

    use super::onpair_batch_offsets;
    use crate::session::CudaSession;

    /// Compute batch offsets and final status using separate upload, launch, and readback streams.
    ///
    /// Dropping the inputs before readback exercises their device lifetime without synchronizing
    /// the launch stream first.
    fn offsets_across_streams<C>(
        codes: &[C],
        lens: &[u8],
        initial_status: u32,
    ) -> VortexResult<(Vec<u64>, u32)>
    where
        C: DeviceRepr + ValidAsZeroBits + Debug + Send + Sync + 'static,
    {
        let owner = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let mut launch = owner.fork()?;
        let reader = owner.fork()?;
        assert_ne!(owner.stream().cu_stream(), launch.stream().cu_stream());
        assert_ne!(owner.stream().cu_stream(), reader.stream().cu_stream());
        assert_ne!(launch.stream().cu_stream(), reader.stream().cu_stream());

        let codes_dev = owner.copy_to_device(codes)?;
        let lens_dev = owner.copy_to_device(lens)?;
        let mut status = owner
            .stream()
            .clone_htod(&[initial_status])
            .map_err(|e| vortex_err!("Failed to initialize status: {e}"))?;
        let offsets = onpair_batch_offsets(
            &codes_dev,
            u32::try_from(size_of::<C>())?,
            &lens_dev,
            u32::try_from(lens.len())?,
            codes.len(),
            &mut status,
            &mut launch,
        )?;
        drop(codes_dev);
        drop(lens_dev);

        let offsets = reader
            .stream()
            .clone_dtoh(&offsets)
            .map_err(|e| vortex_err!("Failed to copy offsets to host: {e}"))?;
        let status = reader
            .stream()
            .clone_dtoh(&status)
            .map_err(|e| vortex_err!("Failed to copy status to host: {e}"))?;
        Ok((offsets, status[0]))
    }

    /// The single-tile path reads wide codes and preserves a prior error.
    ///
    /// The first batch alternates one- and three-byte tokens whose codes have the same low
    /// byte. The tail adds one valid byte; the invalid code contributes nothing.
    #[crate::test]
    fn single_tile_wide_codes() -> VortexResult<()> {
        let mut lens = [1u8; 257];
        lens[256] = 3;
        let mut codes = [0u16, 256].repeat(64);
        codes.extend([0, 257]);
        assert_eq!(
            offsets_across_streams(&codes, &lens, 2)?,
            (vec![0, 256, 257], 2)
        );
        Ok(())
    }

    /// A final batch containing only an invalid code repeats the preceding offset and sets status.
    ///
    /// Placing it after 256 tiles with unequal sums makes its starting offset depend on a
    /// second level of prefix sums, even though its own decoded length is zero.
    #[crate::test]
    fn invalid_tail_after_256_tiles() -> VortexResult<()> {
        let lens = [3u8, 11];
        let mut codes: Vec<u8> = (0usize..256 * 16 * 128)
            .map(|i| u8::from((i / 128).is_multiple_of(3)))
            .collect();
        codes.push(2);
        let mut expected = vec![0];
        let mut total = 0;
        for batch in codes.chunks(128) {
            for &code in batch {
                total += u64::from(lens.get(usize::from(code)).copied().unwrap_or(0));
            }
            expected.push(total);
        }
        assert_eq!(offsets_across_streams(&codes, &lens, 0)?, (expected, 1));
        Ok(())
    }

    /// Every batch offset and the trailing total retain their high bits beyond `u32::MAX`.
    ///
    /// A single 255-byte dictionary entry gives each batch a known length without allocating
    /// the more than 4 GiB of decoded data it represents.
    #[crate::test]
    fn batch_offsets_above_u32_max() -> VortexResult<()> {
        const NUM_TOKENS: usize = 17 * 1024 * 1024;
        let (offsets, status) = offsets_across_streams(&vec![0u8; NUM_TOKENS], &[u8::MAX], 0)?;
        assert_eq!(status, 0);
        assert_eq!(offsets.len(), NUM_TOKENS / 128 + 1);
        for (batch, &offset) in offsets.iter().enumerate() {
            assert_eq!(
                offset,
                u64::try_from(batch)? * 128 * u64::from(u8::MAX),
                "batch {batch}"
            );
        }
        Ok(())
    }

    /// Each invalid buffer must report its own validation error before kernel dispatch.
    ///
    /// Byte slices vary code length independently of alignment. Host-resident dictionary lengths
    /// prevent an accidental launch if a guard is skipped, but pass all preceding size checks.
    #[rstest]
    #[case::zero_width(0, 1, 0..4, 1, 1, "OnPair requires u8 or u16 codes")]
    #[case::empty_stream(2, 0, 0..0, 1, 1, "OnPair batch offsets require a nonempty stream")]
    #[case::short_codes(2, 1, 0..1, 1, 1, "OnPair code buffer is too short")]
    #[case::misaligned_codes(2, 1, 1..3, 1, 1, "misaligned OnPair code buffer")]
    #[case::short_dictionary(2, 1, 0..4, 2, 1, "OnPair dictionary length buffer is too short")]
    #[case::missing_status(2, 1, 0..4, 1, 0, "missing OnPair status word")]
    #[crate::test]
    fn rejects_invalid_buffers_before_dispatch(
        #[case] width: u32,
        #[case] num_tokens: usize,
        #[case] code_bytes: Range<usize>,
        #[case] dict_size: u32,
        #[case] status_words: usize,
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let codes = ctx.copy_to_device(&[0u8; 4])?.slice(code_bytes);
        let lens = BufferHandle::new_host(buffer![1u8]);
        let mut status = ctx.device_alloc::<u32>(status_words)?;
        let error = onpair_batch_offsets(
            &codes,
            width,
            &lens,
            dict_size,
            num_tokens,
            &mut status,
            &mut ctx,
        )
        .expect_err("invalid buffers must be rejected");
        assert_eq!(error.to_string().lines().next(), Some(expected_error));
        Ok(())
    }
}
