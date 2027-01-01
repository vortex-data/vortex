// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use binned::pack_4way_from_ordered;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::test_session;

#[test]
fn slice_at_second_block_of_aligned_lane_offsets() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let input = PrimitiveArray::from_iter(16..40u32);
    let encoded = Binned::encode_pow2_with_options(
        input.as_view(),
        ByteOptions::pha().with_block_size(8),
        &mut ctx,
    )?;
    let mut data = encoded.data().clone();
    data.raw_lane_offsets = data.raw_lane_offsets.ensure_aligned(Alignment::new(64))?;
    let aligned = Binned::try_new(
        input.dtype().clone(),
        input.len(),
        data,
        encoded.bin_ids().clone(),
        Validity::NonNullable,
    )?;
    let sliced = Binned::slice(aligned.as_view(), 9..21)?.vortex_expect("Binned slices directly");
    vortex_array::assert_arrays_eq!(sliced, input.slice(9..21)?, &mut ctx);
    Ok(())
}

#[test]
fn check_residual_lane_lengths_and_padding() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    // One complete quad plus two tail rows. Lane zero needs three nibbles.
    let build = |lane_one: u32, bytes: usize| {
        let offsets: Vec<_> = [0, lane_one, 3, 4, 5]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut bits = vec![0x51, 0x06, 2, 3, 4];
        bits.resize(bytes, 0);
        let data = BinnedData::try_new_pow2(
            0,
            8,
            4,
            BufferHandle::new_host(ByteBuffer::from(offsets)),
            BufferHandle::new_host(ByteBuffer::from(bits)),
        )?;
        let ids = PrimitiveArray::from_iter([5u8; 6]);
        Binned::try_new(
            ids.dtype().clone(),
            6,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )
    };
    vortex_array::assert_arrays_eq!(
        build(2, 21)?.into_array(),
        PrimitiveArray::from_iter([17u8, 18, 19, 20, 21, 22]).into_array(),
        &mut ctx
    );
    let truncated = build(1, 21)?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
    assert!(truncated.to_string().contains("Truncated residual lane 0"));
    let unpadded = build(2, 20)?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
    assert!(unpadded.to_string().contains("Missing residual padding"));
    Ok(())
}

#[test]
fn undefined_ids_fail_scalar_and_batch_reads() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    for pow2 in [false, true] {
        let data = if pow2 {
            BinnedData::try_new_pow2(
                0,
                8192,
                0,
                BufferHandle::new_host(ByteBuffer::empty()),
                BufferHandle::new_host(ByteBuffer::empty()),
            )?
        } else {
            BinnedData::try_new(
                0,
                8192,
                0,
                vec![42].into(),
                vec![0].into(),
                BufferHandle::new_host(ByteBuffer::empty()),
                BufferHandle::new_host(ByteBuffer::empty()),
            )?
        };
        let ids = PrimitiveArray::from_iter([0u8, if pow2 { 2 } else { 1 }]);
        let packed = Pivco::encode_with_options(
            ids.as_view(),
            ByteOptions::ph().with_block_size(8192),
            &mut ctx,
        )?;
        for child in [ids.clone().into_array(), packed.into_array()] {
            let array = Binned::try_new(
                ids.dtype().clone(),
                2,
                data.clone(),
                child,
                Validity::NonNullable,
            )?
            .into_array();
            assert!(array.execute_scalar(0, &mut ctx).is_ok());
            assert!(array.execute_scalar(1, &mut ctx).is_err());
            assert!(array.execute::<PrimitiveArray>(&mut ctx).is_err());
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_table_and_buffers() {
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    assert!(BinnedData::try_new_pow2(0, 0, 0, empty(), empty()).is_err());
    assert!(BinnedData::try_new_pow2(8, 8, 0, empty(), empty()).is_err());
    assert!(BinnedData::try_new_pow2(0, 8, 64, empty(), empty()).is_err());
    if let Some(oversized) = (u32::MAX as usize).checked_add(1) {
        assert!(BinnedData::try_new_pow2(0, oversized, 0, empty(), empty()).is_err());
    }
    for (lowers, widths) in [
        (vec![], vec![]),
        (vec![0], vec![]),
        (vec![2, 1], vec![0, 0]),
        (vec![0], vec![65]),
    ] {
        assert!(
            BinnedData::try_new(0, 8, 0, lowers.into(), widths.into(), empty(), empty()).is_err()
        );
    }
    let data = BinnedData::try_new_pow2(0, 8, 2, empty(), empty()).unwrap();
    assert!(data.validate_buffers(1).is_err());
}

#[test]
fn read_explicit_and_implicit_bins() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    for (data, expected) in [
        (
            BinnedData::try_new_pow2(0, 8, 0, empty(), empty())?,
            [1u8, 0, 1],
        ),
        (
            BinnedData::try_new(
                0,
                8,
                0,
                vec![12, 33].into(),
                vec![0, 0].into(),
                empty(),
                empty(),
            )?,
            [33u8, 12, 33],
        ),
    ] {
        let ids = PrimitiveArray::from_iter([1u8, 0, 1]);
        let array = Binned::try_new(
            ids.dtype().clone(),
            3,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )?;
        vortex_array::assert_arrays_eq!(
            array.into_array(),
            PrimitiveArray::from_iter(expected).into_array(),
            &mut ctx
        );
    }
    Ok(())
}

#[test]
fn validate_residual_layout() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let build = |offsets: [u32; 5], bytes: usize| {
        let offsets: Vec<_> = offsets.into_iter().flat_map(u32::to_le_bytes).collect();
        let data = BinnedData::try_new_pow2(
            0,
            8,
            2,
            BufferHandle::new_host(ByteBuffer::from(offsets)),
            BufferHandle::new_host(ByteBuffer::from(vec![0u8; bytes])),
        )?;
        let ids = PrimitiveArray::from_iter([0u8; 8]);
        Binned::try_new(
            ids.dtype().clone(),
            8,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )
    };
    let decode = |offsets, bytes, ctx: &mut _| {
        build(offsets, bytes)?
            .into_array()
            .execute::<PrimitiveArray>(ctx)
    };

    // One block, four lanes and 16 bytes of trailing padding.
    decode([0, 1, 2, 3, 4], 20, &mut ctx)?;
    // Residual bytes too short for the padding are rejected when the array is built.
    assert!(build([0, 0, 0, 0, 0], 15).is_err());
    // Offsets are checked as their block is decoded.
    assert!(decode([0, 2, 1, 3, 4], 20, &mut ctx).is_err());
    assert!(decode([0, 1, 2, 3, 5], 20, &mut ctx).is_err());
    Ok(())
}

#[test]
fn signed_bins_cross_zero_with_nulls() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    // Block size 2 splits the three rows over two blocks.
    let data = BinnedData::try_new(
        0,
        2,
        0,
        vec![127, 128].into(),
        vec![0, 0].into(),
        empty(),
        empty(),
    )?;
    let ids = PrimitiveArray::from_iter([0u8, 0, 1]);
    let array = Binned::try_new(
        DType::Primitive(PType::I8, Nullability::Nullable),
        3,
        data,
        ids.into_array(),
        Validity::from_iter([true, false, true]),
    )?
    .into_array();
    let expected = PrimitiveArray::from_option_iter([Some(-1i8), None, Some(0)]).into_array();
    vortex_array::assert_arrays_eq!(array.clone(), expected.clone(), &mut ctx);
    for index in 0..3 {
        assert_eq!(
            array.execute_scalar(index, &mut ctx)?,
            expected.execute_scalar(index, &mut ctx)?
        );
    }
    Ok(())
}

#[test]
fn direct_typed_decode_and_slice_roundtrip() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let n = 300usize;
    let opts = ByteOptions::pha().with_block_size(128);

    // Check explicit learned bins across every direct typed decoder (full + sliced).
    let inputs: Vec<PrimitiveArray> = vec![
        PrimitiveArray::from_iter((0..n).map(|i| (i * 17 % 251) as u8)),
        PrimitiveArray::from_iter((0..n).map(|i| ((i * 19 % 251) as i16 - 125) as i8)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u16).wrapping_mul(257))),
        PrimitiveArray::from_iter((0..n).map(|i| match i % 5 {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => -1,
            3 => 0,
            _ => (i as i32 * 131 - 10_000) as i16,
        })),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u32).wrapping_mul(99_991))),
        PrimitiveArray::from_iter((0..n).map(|i| match i % 5 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => -1,
            3 => 0,
            _ => (i as i32 * 50_000) - 5_000_000,
        })),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u64).wrapping_mul(1_000_003))),
        PrimitiveArray::from_iter((0..n).map(|i| match i % 5 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => -1,
            3 => 0,
            _ => (i as i64 * 1_000_000) - 100_000_000,
        })),
        // f16 with tz == 0 (odd mantissa bit forces tz = 0) and tz > 0.
        PrimitiveArray::from_iter((0..n).map(|i| match i % 6 {
            0 => f16::from_f32(0.0),
            1 => f16::from_f32(-0.0),
            2 => f16::from_f32(f32::INFINITY),
            3 => f16::from_f32(f32::NEG_INFINITY),
            4 => f16::from_bits(0x3c01u16.wrapping_add((i as u16) & 0x3f)),
            _ => f16::from_f32(-3.125 - (i as f32 * 0.0625)),
        })),
        PrimitiveArray::from_iter((0..n).map(|i| f16::from_f32((i % 32) as f32 * 4.0 - 64.0))),
        // f32 with tz == 0 and tz > 0
        PrimitiveArray::from_iter((0..n).map(|i| match i % 6 {
            0 => 0.0f32,
            1 => -0.0f32,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => -(i as f32) * 0.123_456_7,
            _ => (i as f32) * 1.234_567,
        })),
        PrimitiveArray::from_iter((0..n).map(|i| ((i as i32 % 40) - 20) as f32 * 0.25)),
        // f64 with tz == 0 and tz > 0
        PrimitiveArray::from_iter((0..n).map(|i| match i % 6 {
            0 => 0.0f64,
            1 => -0.0f64,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            4 => -(i as f64) * 0.123_456_789_012_3,
            _ => (i as f64) * 1.234_567_890_123,
        })),
        PrimitiveArray::from_iter((0..n).map(|i| ((i as i32 % 40) - 20) as f64 * 0.5)),
    ];

    for (idx, input) in inputs.into_iter().enumerate() {
        let encoded = Binned::encode_with_options(input.as_view(), opts, &mut ctx)?;
        if matches!(idx, 8 | 10 | 12) {
            assert_eq!(encoded.data().tz(), 0, "fixture {idx} must test tz == 0");
        } else if matches!(idx, 9 | 11 | 13) {
            assert!(encoded.data().tz() > 0, "fixture {idx} must test tz > 0");
        }
        vortex_array::assert_arrays_eq!(encoded.clone().into_array(), input.clone(), &mut ctx);
        let sliced = Binned::slice(encoded.as_view(), 17..275)?.vortex_expect("slice");
        vortex_array::assert_arrays_eq!(sliced, input.slice(17..275)?, &mut ctx);
    }

    // Check Pow2 across unsigned and non-negative signed integer types (full + sliced).
    let pow2_inputs: Vec<PrimitiveArray> = vec![
        PrimitiveArray::from_iter((0..n).map(|i| (i % 200) as u8)),
        PrimitiveArray::from_iter((0..n).map(|i| (i % 100) as i8)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u16) * 53)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as i16) * 53)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u32) * 10_007)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as i32) * 10_007)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as u64) * 100_003)),
        PrimitiveArray::from_iter((0..n).map(|i| (i as i64) * 100_003)),
    ];

    for input in pow2_inputs {
        let encoded = Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?;
        vortex_array::assert_arrays_eq!(encoded.clone().into_array(), input.clone(), &mut ctx);
        let sliced = Binned::slice(encoded.as_view(), 17..275)?.vortex_expect("slice");
        vortex_array::assert_arrays_eq!(sliced, input.slice(17..275)?, &mut ctx);
    }
    Ok(())
}

#[test]
fn simd_validation_checks_lane_lengths_and_bin_bounds() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    // 195 rows = 3 full 64-byte SIMD chunks + 3-row tail on lane 0.
    let n = 195usize;

    // Exercise every SIMD table-size tier (<=16, <=32, <=64, <=128, <=256).
    for bins in [8usize, 24, 48, 96, 200, 256] {
        let ebits: Vec<u8> = (0..bins).map(|b| ((b * 3) % 11) as u8).collect();
        let mut lowers = Vec::with_capacity(bins);
        let mut cur = 0u64;
        for &eb in &ebits {
            lowers.push(cur);
            cur += 1u64 << eb;
        }
        let values: Vec<u64> = (0..n)
            .map(|i| {
                let b = (i * 13) % bins;
                lowers[b] + ((i as u64) & ((1u64 << ebits[b]) - 1))
            })
            .collect();
        let (ids, offsets, raw_bits) = pack_4way_from_ordered(&values, &lowers, &ebits, n);
        let data = BinnedData::try_new(
            0,
            n,
            0,
            lowers.into(),
            ebits.into(),
            BufferHandle::new_host(ByteBuffer::from(offsets.clone())),
            BufferHandle::new_host(ByteBuffer::from(raw_bits.clone())),
        )?;
        let expected = PrimitiveArray::from_iter(values);
        let valid = Binned::try_new(
            expected.dtype().clone(),
            n,
            data.clone(),
            PrimitiveArray::from_iter(ids.clone()).into_array(),
            Validity::NonNullable,
        )?;
        vortex_array::assert_arrays_eq!(valid.into_array(), expected, &mut ctx);

        // Truncate lane 0 by shifting lanes 1..=4 down by one byte.
        let mut bad_offsets = offsets;
        for slot in 1..5 {
            let chunk = *bad_offsets[slot * 4..]
                .first_chunk::<4>()
                .vortex_expect("lane offset");
            let v = u32::from_le_bytes(chunk);
            bad_offsets[slot * 4..slot * 4 + 4].copy_from_slice(&(v - 1).to_le_bytes());
        }
        let trunc_data = BinnedData::try_new(
            0,
            n,
            0,
            data.lowers().into(),
            data.ebits().into(),
            BufferHandle::new_host(ByteBuffer::from(bad_offsets)),
            BufferHandle::new_host(ByteBuffer::from(raw_bits)),
        )?;
        let trunc_err = Binned::try_new(
            DType::Primitive(PType::U64, Nullability::NonNullable),
            n,
            trunc_data,
            PrimitiveArray::from_iter(ids.clone()).into_array(),
            Validity::NonNullable,
        )?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
        assert!(trunc_err.to_string().contains("Truncated residual lane 0"));

        // Inject an out-of-range bin ID inside a SIMD chunk and in the tail, testing both raw
        // PrimitiveArray and Pivco-encoded children (which may emit raw uncompressed blocks).
        if bins < 256 {
            for bad_pos in [71usize, n - 1] {
                let mut bad_ids = ids.clone();
                bad_ids[bad_pos] = bins as u8;
                let prim_ids = PrimitiveArray::from_iter(bad_ids);
                let pivco_ids = Pivco::encode_with_options(
                    prim_ids.as_view(),
                    ByteOptions::ph().with_block_size(n),
                    &mut ctx,
                )?;
                for child in [prim_ids.into_array(), pivco_ids.into_array()] {
                    let err = Binned::try_new(
                        DType::Primitive(PType::U64, Nullability::NonNullable),
                        n,
                        data.clone(),
                        child,
                        Validity::NonNullable,
                    )?
                    .into_array()
                    .execute::<PrimitiveArray>(&mut ctx)
                    .unwrap_err();
                    assert!(
                        err.to_string().contains("Undefined bin ID"),
                        "bins={bins} pos={bad_pos}: {err}"
                    );
                }
            }
        }
    }

    // Exercise the zero-residual (`max_ebits == 0`) SIMD `max_id` check for chunks + tail.
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    let dict_data = BinnedData::try_new(
        0,
        n,
        0,
        vec![10, 20, 30, 40].into(),
        vec![0, 0, 0, 0].into(),
        empty(),
        empty(),
    )?;
    let valid_ids: Vec<u8> = (0..n).map(|i| (i % 4) as u8).collect();
    let expected = PrimitiveArray::from_iter((0..n).map(|i| ((i % 4) as u64 + 1) * 10));
    let dict_ok = Binned::try_new(
        expected.dtype().clone(),
        n,
        dict_data.clone(),
        PrimitiveArray::from_iter(valid_ids.clone()).into_array(),
        Validity::NonNullable,
    )?;
    vortex_array::assert_arrays_eq!(dict_ok.into_array(), expected, &mut ctx);
    for bad_pos in [71usize, n - 1] {
        let mut bad_ids = valid_ids.clone();
        bad_ids[bad_pos] = 4;
        let err = Binned::try_new(
            DType::Primitive(PType::U64, Nullability::NonNullable),
            n,
            dict_data.clone(),
            PrimitiveArray::from_iter(bad_ids).into_array(),
            Validity::NonNullable,
        )?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
        assert!(err.to_string().contains("Undefined bin ID"));
    }
    Ok(())
}
