// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use prost::Message;
use vortex_array::ArrayContext;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::ArrayChildren;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::PHYSICAL_IDS;
use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedMetadata;
use crate::test_session;

#[test]
fn integer_tables_round_trip_and_ignore_trailing_children() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let n = 12_000usize;

    // 1. Implicit Pow2 on skewed-zero u32 and non-negative nullable i32.
    let u32_vals: Vec<u32> = (0..n)
        .map(|i| match i % 10 {
            0..=5 => 0,
            6..=7 => (i % 8) as u32,
            8 => (i % 1024) as u32,
            _ => (i * 13) as u32,
        })
        .collect();
    let prim_u32 = PrimitiveArray::new(Buffer::from(u32_vals), Validity::NonNullable);
    // Preserve coverage of the previous writer default across a block boundary.
    let enc_pow2 = Binned::encode_pow2_with_options(
        prim_u32.as_view(),
        ByteOptions::op_pha().with_block_size(8_192),
        &mut ctx,
    )?;
    assert!(enc_pow2.data().is_pow2_table());
    assert_arrays_eq!(
        enc_pow2.clone().into_array(),
        prim_u32.clone().into_array(),
        &mut ctx
    );

    // Wire roundtrip verifies pow2_table == true with 0 explicit table bytes and trailing-children tolerance.
    let ser = Binned
        .serialize(enc_pow2.as_array(), &session)?
        .expect("Binned serializes pow2");
    let meta = BinnedMetadata::decode(ser.metadata.as_slice())?;
    assert!(meta.pow2_table);
    assert_eq!(meta.block_size, 8_192);
    assert!(meta.lowers.is_empty() && meta.ebits.is_empty());
    let mut children = ser.children.to_vec();
    children.push(PrimitiveArray::from_iter([0u8; 4]).into_array());
    let buffers: Vec<BufferHandle> = ser
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    let rebuilt = Binned.deserialize(
        ArrayDeserialization::new(
            ser.serialized_id,
            prim_u32.dtype(),
            n,
            &ser.metadata,
            &buffers,
            &children,
        ),
        &session,
    )?;
    assert_arrays_eq!(rebuilt, prim_u32.clone().into_array(), &mut ctx);

    // Logical slicing also works before serialization.
    let sliced = enc_pow2.as_array().slice(1_000..9_500)?;
    assert_arrays_eq!(sliced, prim_u32.as_array().slice(1_000..9_500)?, &mut ctx);

    // Non-negative nullable i32 with Pow2 + negative constant compare shortcut.
    let i32_nonneg: Vec<Option<i32>> = (0..n)
        .map(|i| (i % 13 != 0).then_some((i % 2048) as i32))
        .collect();
    let prim_i32_nn = PrimitiveArray::from_option_iter(i32_nonneg);
    let enc_i32_pow2 = Binned::encode_pow2_with_options(
        prim_i32_nn.as_view(),
        ByteOptions::op_pha().with_block_size(crate::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        wire_round_trip(enc_i32_pow2.as_array(), &session)?,
        prim_i32_nn.clone().into_array(),
        &mut ctx
    );
    for thresh in [-5i32, 0, 500, 3000] {
        let rhs = ConstantArray::new(Scalar::from(thresh), n).into_array();
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Gt,
        ] {
            let actual =
                enc_i32_pow2
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected =
                prim_i32_nn
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    // Negative signed integers must be rejected by encode_pow2 and handled by Explicit DP.
    let i16_signed: Vec<i16> = (0..n)
        .map(|i| match i % 3 {
            0 => -10_000 + (i % 64) as i16,
            1 => 0,
            _ => 10_000 + (i % 64) as i16,
        })
        .collect();
    let prim_i16 = PrimitiveArray::new(Buffer::from(i16_signed), Validity::NonNullable);
    assert!(Binned::encode_pow2(prim_i16.as_view(), &mut ctx).is_err());
    let enc_i16 = Binned::encode(prim_i16.as_view(), &mut ctx)?;
    assert!(!enc_i16.data().is_pow2_table());
    assert_arrays_eq!(
        wire_round_trip(enc_i16.as_array(), &session)?,
        prim_i16.clone().into_array(),
        &mut ctx
    );

    // Pow2 max_ebits == 0 ({0, 1}) fast path with empty raw_bits.
    let binary_u16: Vec<u16> = (0..2_048).map(|i| (i % 2) as u16).collect();
    let prim_bin = PrimitiveArray::new(Buffer::from(binary_u16), Validity::NonNullable);
    let enc_bin = Binned::encode_pow2(prim_bin.as_view(), &mut ctx)?;
    assert_eq!(enc_bin.data().max_ebits(), 0);
    assert!(enc_bin.raw_bits().is_empty());
    assert_arrays_eq!(
        wire_round_trip(enc_bin.as_array(), &session)?,
        prim_bin.into_array(),
        &mut ctx
    );
    Ok(())
}

fn wire_round_trip(array: &ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let ctx = ArrayContext::empty();
    let mut bytes = ByteBufferMut::empty();
    for buffer in array.serialize(&ctx, session, &SerializeOptions::default())? {
        bytes.extend_from_slice(buffer.as_ref());
    }
    SerializedArray::try_from(bytes.freeze())?.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(ctx.to_ids()),
        session,
    )
}

#[test]
fn sliced_residuals_round_trip_only_the_required_blocks() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    // Eight rows with four residual bits each occupy four bytes per block.
    let input = PrimitiveArray::from_iter((0..24u32).map(|i| 16 + i % 16));
    let encoded = Binned::encode_pow2_with_options(
        input.as_view(),
        ByteOptions::pha().with_block_size(8),
        &mut ctx,
    )?;
    let bits = encoded
        .raw_bits()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;
    let bits = bits.as_slice::<u8>();
    // The middle block starts four bytes into an eight-byte-aligned allocation.
    let aligned = ByteBuffer::copy_from_aligned(bits, Alignment::of::<u64>());
    let aligned = PrimitiveArray::new(
        Buffer::<u8>::from_byte_buffer(aligned),
        Validity::NonNullable,
    );
    let array = Binned::try_new(
        input.dtype().clone(),
        input.len(),
        encoded.data().clone(),
        encoded.bin_ids().clone(),
        aligned.into_array(),
        Validity::NonNullable,
    )?;
    for end in [15usize, 24] {
        let blocks = end.div_ceil(8) - 1;
        let view = Binned::slice(array.as_view(), 9..end)?
            .vortex_expect("Binned slices without decoding")
            .optimize_ctx(&session)?;
        let wire = Binned
            .serialize(&view, &session)?
            .vortex_expect("Binned wire");
        let meta = BinnedMetadata::decode(wire.metadata.as_slice())?;
        assert_eq!(meta.features, PHYSICAL_IDS);
        assert_eq!(meta.trailing_ids as usize, end.next_multiple_of(8) - end);
        let restored = wire_round_trip(&view, &session)?;
        let decoded = restored.as_::<Binned>();
        let offsets = decoded.data().raw_lane_offsets().as_host().as_slice();
        let expected: Vec<_> = (0..=u32::try_from(blocks * 4)?)
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(offsets, expected);
        let payload = decoded
            .raw_bits()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let (residuals, padding) = payload.as_slice::<u8>().split_at(blocks * 4);
        assert_eq!(residuals, &bits[4..4 + blocks * 4]);
        assert_eq!(padding, &[0; 16]);
        assert_arrays_eq!(restored, input.as_array().slice(9..end)?, &mut ctx);
    }
    Ok(())
}

#[test]
fn float_wire_preserves_ieee_bits() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    // Exercise both a shared trailing-zero shift and a subnormal forcing a zero shift.
    for tail in [0x7ff8_0000_0000_1200, 1] {
        let values = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(tail),
        ];
        let input = PrimitiveArray::from_iter(values);
        let encoded = Binned::encode(input.as_view(), &mut ctx)?;
        let restored = wire_round_trip(encoded.as_array(), &session)?;
        let decoded = restored.execute::<PrimitiveArray>(&mut ctx)?;
        for (actual, expected) in decoded.as_slice::<f64>().iter().zip(values) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[test]
fn binned_metadata_golden() {
    // A zero trailing count is omitted on the wire, so also pin the nonzero tag.
    let padded = BinnedMetadata {
        trailing_ids: 1,
        ..Default::default()
    };
    assert_eq!(padded.encode_to_vec(), [0x48, 1]);
    check_metadata(
        "binned.metadata",
        &BinnedMetadata {
            offset: 1,
            block_size: 8,
            tz: 2,
            lowers: vec![3],
            ebits: vec![1],
            has_validity: true,
            features: 1,
            trailing_ids: 0,
            pow2_table: true,
            raw_bits_len: 20,
        }
        .encode_to_vec(),
    );
}

#[test]
fn sliced_wire_round_trip() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = PrimitiveArray::from_iter((0..12003u64).map(|i| i * 197));
    let opts = ByteOptions::pha().with_block_size(2048);
    for array in [
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        for range in [13..7003, 2049..9000, 4111..input.len()] {
            let slice = Binned::slice(array.as_view(), range.clone())?
                .unwrap()
                .optimize_ctx(&session)?;
            let rebuilt = wire_round_trip(&slice, &session)?;
            let trimmed = rebuilt.as_::<Binned>();
            assert!(trimmed.raw_bits().len() < array.raw_bits().len());
            assert_arrays_eq!(rebuilt, input.as_array().slice(range)?, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn compressed_raw_bits_decode_and_round_trip() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = PrimitiveArray::from_iter((0..12003u64).map(|i| i * 197));
    let opts = ByteOptions::pha().with_block_size(2048);
    for array in [
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        let bits = array
            .raw_bits()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert!(!bits.is_empty());
        let packed = Pivco::encode_with_options(bits.as_view(), opts, &mut ctx)?.into_array();
        assert!(packed.is::<Pivco>());
        let array = Binned::try_new(
            input.dtype().clone(),
            input.len(),
            array.data().clone(),
            array.bin_ids().clone(),
            packed,
            Validity::NonNullable,
        )?;
        assert_arrays_eq!(
            array.clone().into_array(),
            input.clone().into_array(),
            &mut ctx
        );
        // Single reads decode only their block of the compressed remainders.
        let whole = array.clone().into_array();
        for i in [0, 1, 2047, 2048, 6000, 12002] {
            assert_eq!(
                whole.execute_scalar(i, &mut ctx)?,
                input.as_array().execute_scalar(i, &mut ctx)?
            );
        }
        assert_arrays_eq!(
            wire_round_trip(array.as_array(), &session)?,
            input.clone().into_array(),
            &mut ctx
        );
        // The middle slice trims both ends and restores zero padding; the last keeps the tail.
        for range in [13..7003, 2049..9000, 4111..input.len()] {
            let slice = Binned::slice(array.as_view(), range.clone())?
                .vortex_expect("Binned slices directly")
                .optimize_ctx(&session)?;
            let last = slice.len() - 1;
            assert_eq!(
                slice.execute_scalar(last, &mut ctx)?,
                input
                    .as_array()
                    .execute_scalar(range.start + last, &mut ctx)?
            );
            assert_arrays_eq!(
                wire_round_trip(&slice, &session)?,
                input.as_array().slice(range)?,
                &mut ctx
            );
        }
    }
    Ok(())
}

#[test]
fn nested_slices_keep_complete_id_blocks() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let opts = ByteOptions::pha().with_block_size(2048);
    for binary in [false, true] {
        let input = PrimitiveArray::from_option_iter(
            (0..8195u64).map(|i| (i % 13 != 0).then_some(if binary { i % 2 } else { i * 197 })),
        );
        let encoded = Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?;
        let ids = encoded
            .bin_ids()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let other =
            Pivco::encode_with_options(ids.as_view(), opts.with_block_size(1024), &mut ctx)?;
        for child in [
            ids.into_array(),
            other.into_array(),
            encoded.bin_ids().clone(),
        ] {
            let array = Binned::try_new(
                input.dtype().clone(),
                input.len(),
                encoded.data().clone(),
                child,
                encoded.raw_bits().clone(),
                input.validity()?,
            )?;
            let outer = Binned::slice(array.as_view(), 100..8195)?.unwrap();
            for range in [2051..4095, 4096..4097, 6127..8194, 8193..8195] {
                let inner =
                    Binned::slice(outer.as_::<Binned>(), range.start - 100..range.end - 100)?
                        .unwrap();
                let expected = input.as_array().slice(range)?;
                for i in [0, inner.len() - 1] {
                    assert_eq!(
                        inner.execute_scalar(i, &mut ctx)?,
                        expected.execute_scalar(i, &mut ctx)?
                    );
                }
                assert_arrays_eq!(inner.clone(), expected.clone(), &mut ctx);
                let optimized = inner.optimize_ctx(&session)?;
                let decoded = wire_round_trip(&optimized, &session)?;
                assert_arrays_eq!(decoded, expected, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn deserialize_validates_block_geometry_before_reading_children() {
    struct PanicChildren;

    impl ArrayChildren for PanicChildren {
        fn get(&self, _index: usize, _dtype: &DType, _len: usize) -> VortexResult<ArrayRef> {
            panic!("deserialize must reject invalid block geometry before requesting children");
        }

        fn len(&self) -> usize {
            1
        }
    }

    let session = test_session();
    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let empty = BufferHandle::new_host(ByteBuffer::empty());
    let buffers = [empty];
    let cases = [
        // Unknown features and unmarked extra IDs cannot be safely ignored.
        BinnedMetadata {
            block_size: 16,
            pow2_table: true,
            features: 2,
            ..Default::default()
        },
        BinnedMetadata {
            block_size: 16,
            pow2_table: true,
            trailing_ids: 1,
            ..Default::default()
        },
        // Block size above MAX_BYTE_BLOCK_SIZE.
        BinnedMetadata {
            offset: 0,
            block_size: (vortex_pivco::MAX_BYTE_BLOCK_SIZE + 1) as u32,
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            has_validity: false,
            pow2_table: false,
            trailing_ids: 0,
            features: 0,
            raw_bits_len: 0,
        },
        // trailing_ids spills past the logical block boundary.
        BinnedMetadata {
            offset: 0,
            block_size: 16,
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            has_validity: false,
            pow2_table: false,
            trailing_ids: 16,
            features: PHYSICAL_IDS,
            raw_bits_len: 0,
        },
        // offset >= block_size.
        BinnedMetadata {
            offset: 16,
            block_size: 16,
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            has_validity: false,
            pow2_table: false,
            trailing_ids: 0,
            features: PHYSICAL_IDS,
            raw_bits_len: 0,
        },
    ];
    for meta in cases {
        let bytes = meta.encode_to_vec();
        let res = Binned.deserialize(
            ArrayDeserialization::new(Binned.id(), &dtype, 1, &bytes, &buffers, &PanicChildren),
            &session,
        );
        assert!(
            res.is_err(),
            "expected invalid metadata to be rejected: {meta:?}"
        );
    }
}
