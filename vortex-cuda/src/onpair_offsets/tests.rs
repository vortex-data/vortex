// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::array::buffer::BufferHandle;
use vortex::buffer::buffer;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;

use super::onpair_batch_offsets;
use crate::session::CudaSession;

/// Upload synthetic codes and lengths, regenerate the chunk offsets, and
/// read them back together with the status flag. The code width follows
/// the element type.
async fn batch_offsets_roundtrip<C>(codes: Vec<C>, lens: Vec<u8>) -> VortexResult<(Vec<u64>, u32)>
where
    C: vortex_cuda_driver::DeviceRepr
        + vortex_cuda_driver::ValidAsZeroBits
        + std::fmt::Debug
        + Send
        + Sync
        + 'static,
{
    let owner = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let mut ctx = owner.fork()?;
    let reader = owner.fork()?;
    assert_ne!(owner.stream().cu_stream(), ctx.stream().cu_stream());
    assert_ne!(ctx.stream().cu_stream(), reader.stream().cu_stream());
    let num_tokens = codes.len();

    let dict_size = u32::try_from(lens.len())?;
    let code_width = u32::try_from(size_of::<C>())?;

    let codes_dev = owner.copy_to_device(&codes)?;
    let lens_dev = owner.copy_to_device(&lens)?;
    let mut status = owner.device_alloc::<u32>(1)?;
    owner
        .stream()
        .memset_zeros(&mut status)
        .map_err(|e| vortex_err!("Failed to zero status flag: {e}"))?;

    let offsets = onpair_batch_offsets(
        &codes_dev,
        code_width,
        &lens_dev,
        dict_size,
        num_tokens,
        &mut status,
        &mut ctx,
    )?;

    // Drop inputs on their owner stream without draining the launch stream. Read the
    // results on a third stream so default-stream ordering cannot hide a missing dependency.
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

/// The exclusive prefix at 128-token boundaries, plus the trailing total.
fn host_reference<C: Copy + Into<usize>>(codes: &[C], lens: &[u8]) -> Vec<u64> {
    let mut expected = Vec::with_capacity(codes.len().div_ceil(128) + 1);
    expected.push(0u64);
    let mut acc = 0u64;
    for (i, &code) in codes.iter().enumerate() {
        acc += u64::from(lens.get(code.into()).copied().unwrap_or(0));
        if (i + 1) % 128 == 0 {
            expected.push(acc);
        }
    }
    if !codes.len().is_multiple_of(128) {
        expected.push(acc);
    }
    expected
}

/// A single partial batch: one tile, no look-back.
#[crate::test]
async fn test_onpair_batch_offsets_single_batch() -> VortexResult<()> {
    let lens: Vec<u8> = (1..=16).collect();
    let codes: Vec<u16> = (0..100u16).map(|i| i % 16).collect();
    let expected = host_reference(&codes, &lens);

    let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
    assert_eq!(status, 0);
    assert_eq!(offsets, expected);
    Ok(())
}

/// Many look-back tiles with a ragged tail batch; the offsets must match
/// a host prefix sum sampled at 128-token boundaries. Regression test for
/// the look-back prefix being defined only in lane 0.
#[crate::test]
async fn test_onpair_batch_offsets_multi_tile() -> VortexResult<()> {
    let lens: Vec<u8> = (1..=16u8).cycle().take(300).collect();
    let codes: Vec<u16> = (0..2000u32 * 128 - 57)
        .map(|i| u16::try_from(i * 31 % 300).vortex_expect("bounded by dictionary size"))
        .collect();
    let expected = host_reference(&codes, &lens);

    let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
    assert_eq!(status, 0);
    assert_eq!(offsets, expected);
    Ok(())
}

/// u8 codes dispatch the narrow sweep instantiation.
#[crate::test]
async fn test_onpair_batch_offsets_u8_codes() -> VortexResult<()> {
    let lens: Vec<u8> = (1..=16).collect();
    let codes: Vec<u8> = (0..300u32)
        .map(|i| u8::try_from(i * 7 % 16).vortex_expect("bounded by dictionary size"))
        .collect();
    let expected = host_reference(&codes, &lens);

    let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
    assert_eq!(status, 0);
    assert_eq!(offsets, expected);
    Ok(())
}

/// A code outside the dictionary raises the status flag and contributes
/// zero bytes.
#[crate::test]
async fn test_onpair_batch_offsets_flags_out_of_range_code() -> VortexResult<()> {
    let lens = vec![2u8; 4];
    let mut codes = vec![1u16; 200];
    codes[130] = 9;

    let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
    assert_eq!(status, 1);
    assert_eq!(offsets, vec![0, 256, 256 + 71 * 2]);
    Ok(())
}

#[crate::test]
async fn test_onpair_batch_offsets_recursive_scan_invalid_tail() -> VortexResult<()> {
    // 256 full tiles with unequal sums, then one invalid token alone in tile 257.
    let lens = vec![3u8, 11];
    let mut codes: Vec<u8> = (0usize..256 * 16 * 128)
        .map(|i| u8::from((i / 128).is_multiple_of(3)))
        .collect();
    codes.push(2); // First index outside the dictionary.
    let expected = host_reference(&codes, &lens);

    let (offsets, status) = batch_offsets_roundtrip(codes, lens).await?;
    assert_eq!(status, 1);
    assert_eq!(offsets, expected);
    Ok(())
}

#[crate::test]
async fn test_onpair_batch_offsets_prefixes_above_u32_max() -> VortexResult<()> {
    // Only store codes and batch offsets, not the >4 GiB of decoded bytes.
    const NUM_TOKENS: usize = 17 * 1024 * 1024;
    let (offsets, status) = batch_offsets_roundtrip(vec![0u8; NUM_TOKENS], vec![u8::MAX]).await?;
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

#[crate::test]
fn test_onpair_batch_offsets_rejects_zero_batches() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    // Use a real allocation so this tests the batch-count contract, not a null pointer.
    let codes = ctx.copy_to_device(&[0u8])?.slice(0..0);
    let lens = ctx.copy_to_device(&[1u8])?;
    let mut status = ctx
        .stream()
        .clone_htod(&[0u32])
        .map_err(|e| vortex_err!("Failed to initialize status: {e}"))?;
    let error = onpair_batch_offsets(&codes, 1, &lens, 1, 0, &mut status, &mut ctx)
        .expect_err("empty streams must be rejected");
    assert!(error.to_string().contains("nonempty stream"), "{error}");
    Ok(())
}

#[crate::test]
fn test_onpair_batch_offsets_rejects_invalid_buffers_before_dispatch() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    // Byte storage permits an odd-address slice, invalid specifically for u16 codes.
    let codes = ctx.copy_to_device(&[0u8; 4])?;
    // Neither backend can launch with host lengths, even if a guard regresses.
    let lens = BufferHandle::new_host(buffer![1u8]);
    let mut status = ctx.device_alloc::<u32>(1)?;
    let mut missing_status = ctx.device_alloc::<u32>(0)?;
    let mut offsets = |codes: &BufferHandle, width, dict_size, status: &mut CudaSlice<u32>| {
        onpair_batch_offsets(codes, width, &lens, dict_size, 1, status, &mut ctx)
    };
    for (result, guard) in [
        (offsets(&codes, 0, 1, &mut status), "requires u8 or u16"),
        (offsets(&codes, 4, 1, &mut status), "requires u8 or u16"),
        (
            offsets(&codes.slice(0..1), 2, 1, &mut status),
            "code buffer is too short",
        ),
        (offsets(&codes.slice(1..3), 2, 1, &mut status), "misaligned"),
        (
            offsets(&codes, 2, 2, &mut status),
            "dictionary length buffer is too short",
        ),
        (
            offsets(&codes, 2, 1, &mut missing_status),
            "missing OnPair status word",
        ),
    ] {
        let error = result.expect_err("invalid buffers must be rejected");
        assert!(
            error.to_string().contains(guard),
            "expected {guard}: {error}"
        );
    }
    Ok(())
}
