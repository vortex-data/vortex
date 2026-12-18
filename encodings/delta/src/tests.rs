// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests for `vortex.delta`: roundtrips, child fusion (`BitPacked`, `ZigZag(BitPacked)`),
//! slicing, scalar probing, streaming `BlockSource`, and wire-contract validation.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::ops::Range;
use std::sync::LazyLock;

use prost::Message;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::SliceArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArrayExt;
use vortex_fastlanes::BitPackedData;
use vortex_fastlanes::FoR;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_zigzag::ZigZag;
use vortex_zigzag::ZigZagArraySlotsExt;
use vortex_zigzag::zigzag_encode;

use crate::Delta;
use crate::DeltaArray;
use crate::DeltaArrayExt;
use crate::DeltaArraySlotsExt;
use crate::DeltaMetadata;
use crate::STRIP_SIZE;
use crate::array::decompress::PackedDeltas;
use crate::array::decompress::delta_source;
use crate::array::lane_count;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_zigzag::initialize(&session);
    vortex_aggregates::initialize(&session);
    session
});

fn serde_roundtrip(array: &ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let write_ctx = ArrayContext::empty();
    let mut bytes = ByteBufferMut::empty();
    for buffer in array.serialize(&write_ctx, session, &SerializeOptions::default())? {
        bytes.extend_from_slice(&buffer);
    }
    SerializedArray::try_from(bytes.freeze())?.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(write_ctx.to_ids()),
        session,
    )
}

fn make_sequence(ptype: PType, len: usize, nullable: bool) -> PrimitiveArray {
    match_each_integer_ptype!(ptype, |T| {
        if nullable {
            PrimitiveArray::from_option_iter((0..len).map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some((i as i64 * 3 - 50) as T)
                }
            }))
        } else {
            PrimitiveArray::from_iter((0..len).map(|i| (i as i64 * 3 - 50) as T))
        }
    })
}

fn make_nonneg_deltas(ptype: PType, len: usize, order: u32) -> PrimitiveArray {
    match_each_integer_ptype!(ptype, |T| {
        PrimitiveArray::from_iter((0..len).map(|i| {
            if order == 1 {
                (i / 4) as T
            } else {
                // Linear progression has non-negative 1st and 2nd deltas (0 everywhere).
                // On unsigned types, wrapping keeps deltas constant too.
                i as T
            }
        }))
    })
}

fn make_quadratic_signed(ptype: PType, len: usize) -> PrimitiveArray {
    match_each_integer_ptype!(ptype, |T| {
        PrimitiveArray::from_iter((0..len).map(|i| {
            let x = i as i64;
            // Small second-order deltas alternating positive/negative around a linear drift.
            let wobble = if i % 2 == 0 { 1 } else { -1 };
            (x * 5 + wobble) as T
        }))
    })
}

#[rstest]
fn single_strip_first_order_matches_fastlanes(
    #[values(
        PType::U8, PType::U16, PType::U32, PType::U64, PType::I8, PType::I16, PType::I32,
        PType::I64
    )]
    ptype: PType,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Include leading nulls, different slopes across lanes, wrapping and a padded tail.
    let source = match_each_integer_ptype!(ptype, |T| {
        PrimitiveArray::from_option_iter(
            (0..2123u32).map(|i| (i % 17 != 0).then_some((i * i + i / 11) as T)),
        )
    });
    let (bases, deltas) = vortex_fastlanes::delta_compress(&source, &mut ctx)?;
    let delta = Delta::try_from_primitive_array(&source, 1, 1, &mut ctx)?;
    assert_arrays_eq!(delta.bases(), bases, &mut ctx);
    assert_arrays_eq!(delta.deltas(), deltas, &mut ctx);

    let array = serde_roundtrip(&delta.into_array(), &SESSION)?;
    assert_arrays_eq!(array, source, &mut ctx);
    let mut probe = array.repeated_probe();
    for row in [1, 32, 63, 64, 1023, 1024, 1039, 2049, 2122] {
        let expected = source.as_array().execute_scalar(row, &mut ctx)?;
        assert_eq!(array.execute_scalar(row, &mut ctx)?, expected);
        assert_eq!(probe.execute_scalar(row, &mut ctx)?, expected);
    }
    Ok(())
}

#[rstest]
fn roundtrip_all_ptypes_orders_and_blocks(
    #[values(
        PType::U8, PType::U16, PType::U32, PType::U64, PType::I8, PType::I16, PType::I32,
        PType::I64
    )]
    ptype: PType,
    #[values(1, 2)] order: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for strips_per_block in [1, 4] {
        for (len, nullable) in [
            (0, false),
            (1, false),
            (100, true),
            (1023, false),
            (1025, true),
            (4097, false),
        ] {
            let source = make_sequence(ptype, len, nullable);
            let delta =
                Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
            assert_eq!(delta.len(), source.len());
            assert_eq!(delta.order(), order);
            assert_eq!(delta.strips_per_block(), strips_per_block);
            assert!(!delta.bases().dtype().is_nullable());
            assert!(!delta.deltas().dtype().is_nullable());

            let array = delta.into_array();
            assert_arrays_eq!(array, source, &mut ctx);

            // Serde roundtrip
            let roundtripped = serde_roundtrip(&array, &SESSION)?;
            assert!(roundtripped.is::<Delta>());
            assert_arrays_eq!(roundtripped, source, &mut ctx);
        }
    }
    Ok(())
}

#[rstest]
#[case::u8_extremes(PrimitiveArray::from_iter([0u8, u8::MAX, 0, u8::MAX, 1, 254, 128, 127]))]
#[case::i8_full_range(PrimitiveArray::from_iter(i8::MIN..=i8::MAX))]
#[case::u64_wrap(PrimitiveArray::from_iter([
    0u64,
    u64::MAX,
    1,
    u64::MAX - 1,
    u64::MAX / 2,
    u64::MAX / 2 + 2,
]))]
#[case::i64_extremes(PrimitiveArray::from_iter([
    i64::MIN,
    i64::MAX,
    i64::MIN + 1,
    i64::MAX - 1,
    0,
    -1,
    1,
]))]
fn wrapping_overflow_edge_cases(
    #[case] source: PrimitiveArray,
    #[values(1, 2)] order: u32,
    #[values(1, 4)] strips_per_block: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
    let array = delta.into_array();
    assert_arrays_eq!(array, source, &mut ctx);
    for idx in 0..source.len() {
        assert_eq!(
            array.execute_scalar(idx, &mut ctx)?,
            source.as_array().execute_scalar(idx, &mut ctx)?
        );
    }
    Ok(())
}

#[rstest]
fn zigzag_primitive_residuals(
    #[values(PType::I32, PType::I64)] ptype: PType,
    #[values(1, 2)] order: u32,
    #[values(1, 3, 4)] strips_per_block: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(42);
    // Exercise wrapping arithmetic, carries between strips, and a partial final block.
    let source = match ptype {
        PType::I32 => PrimitiveArray::from_iter((0..8197).map(|_| rng.random::<i32>())),
        _ => PrimitiveArray::from_iter((0..8197).map(|_| rng.random::<i64>())),
    };
    let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
    let residuals = delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?;
    let zz = zigzag_encode(residuals.as_view())?;
    let array = Delta::try_new(
        delta.bases().clone(),
        zz.into_array(),
        delta.validity()?,
        0,
        source.len(),
        order,
        u32::try_from(delta.lanes())?,
        u32::try_from(delta.strip_len())?,
    )?
    .into_array();
    let blocks = delta_source(array.as_::<Delta>(), &mut ctx)?
        .expect("ZigZag over primitive residuals supports block execution");
    let program = vortex_array::block::BlockProgram::new(blocks, ptype, source.len());
    let result = program.run(Nullability::NonNullable, &mut ctx)?;
    assert_arrays_eq!(result, source, &mut ctx);
    assert_arrays_eq!(array, source, &mut ctx);
    let sliced = array.slice(1007..8123)?.optimize_ctx(&ctx)?;
    assert_arrays_eq!(sliced, source.as_array().slice(1007..8123)?, &mut ctx);
    Ok(())
}

#[test]
fn random_values_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(42);
    let values: Vec<i64> = (0..5000).map(|_| rng.random()).collect();
    let source = PrimitiveArray::from_iter(values);
    for order in [1, 2] {
        for strips in [1, 4] {
            let delta = Delta::try_from_primitive_array(&source, order, strips, &mut ctx)?;
            assert_arrays_eq!(delta, source, &mut ctx);
        }
    }
    Ok(())
}

#[rstest]
#[case::all_null(0)]
#[case::alternating(1)]
#[case::leading_nulls(2)]
fn null_patterns(
    #[case] pattern: usize,
    #[values(1, 2)] order: u32,
    #[values(1, 4)] strips_per_block: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for len in [0, 1, 63, 1024, 1025, 4097] {
        let validity = Validity::from_iter((0..len).map(|i| match pattern {
            0 => false,
            1 => i % 2 == 1,
            _ => i % (strips_per_block * STRIP_SIZE) >= 63,
        }));
        let source = PrimitiveArray::new(
            (0..len as i32)
                .map(|v| v * 5 - 1000)
                .collect::<Buffer<i32>>(),
            validity,
        );
        let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
        assert_arrays_eq!(delta, source, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case::within_first(10..900)]
#[case::across_blocks(1000..4200)]
#[case::second_block(4096..4500)]
#[case::empty_start(0..0)]
#[case::empty_mid(1234..1234)]
#[case::tail(4900..5000)]
fn slicing_and_serde_with_offset(
    #[case] range: Range<usize>,
    #[values(1, 2)] order: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for strips_per_block in [1, 4] {
        let source = make_sequence(PType::I32, 5000, true);
        let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?
            .into_array();

        let sliced = delta.slice(range.clone())?.optimize_ctx(&ctx)?;
        if !range.is_empty() {
            assert!(sliced.is::<Delta>());
        }
        let expected = source.as_array().slice(range.clone())?;
        assert_arrays_eq!(sliced, expected, &mut ctx);

        let roundtripped = serde_roundtrip(&sliced, &SESSION)?;
        if !range.is_empty() {
            assert!(roundtripped.is::<Delta>());
        }
        assert_arrays_eq!(roundtripped, expected, &mut ctx);

        // Nested slice
        if sliced.len() > 20 {
            let nested = sliced.slice(5..sliced.len() - 5)?.optimize_ctx(&ctx)?;
            let nested_expected = expected.slice(5..expected.len() - 5)?;
            assert_arrays_eq!(nested, nested_expected, &mut ctx);
        }
    }
    Ok(())
}

fn wrap_bitpacked(
    delta: &DeltaArray,
    bit_widths: &[u8],
    ctx: &mut ExecutionCtx,
) -> VortexResult<DeltaArray> {
    let deltas = delta.deltas().clone();
    let packed = match bit_widths {
        [bw] => BitPacked::encode(&deltas, *bw, ctx)?,
        _ => BitPackedData::encode_blocked(&deltas, bit_widths, ctx)?,
    };
    Delta::try_new(
        delta.bases().clone(),
        packed.into_array(),
        delta.validity()?,
        delta.offset(),
        delta.len(),
        delta.order(),
        u32::try_from(delta.lanes())?,
        u32::try_from(delta.strip_len())?,
    )
}

#[rstest]
fn fused_bitpacked_child(
    #[values(PType::U8, PType::U16, PType::U32, PType::U64, PType::I32, PType::I64)] ptype: PType,
    #[values(1, 2)] order: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for strips_per_block in [1, 4] {
        // Use an aligned length for order-2 signed BitPacked (without ZigZag) because repeating the
        // last value in a jagged tail produces a -1 second difference at the boundary.
        let len = if order == 2 && ptype.is_signed_int() {
            4096
        } else {
            4500
        };
        let source = make_nonneg_deltas(ptype, len, order);
        let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
        let bp_delta = wrap_bitpacked(&delta, &[2], &mut ctx)?;
        assert!(PackedDeltas::try_new(bp_delta.deltas()).is_some());
        assert!(
            !PackedDeltas::try_new(bp_delta.deltas())
                .unwrap()
                .is_zigzag()
        );

        let array = bp_delta.into_array();
        assert_arrays_eq!(array, source, &mut ctx);
        for idx in [0, 1, 63, 1023, 1024, 2500, len - 1] {
            assert_eq!(
                array.execute_scalar(idx, &mut ctx)?,
                source.as_array().execute_scalar(idx, &mut ctx)?
            );
        }
    }
    Ok(())
}

#[rstest]
fn fused_zigzag_bitpacked_child(
    #[values(PType::I8, PType::I16, PType::I32, PType::I64)] ptype: PType,
    #[values(1, 2)] order: u32,
    #[values(1, 4)] strips_per_block: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = make_quadratic_signed(ptype, 4500);
    let delta = Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?;
    let deltas_prim = delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?;
    let zz = zigzag_encode(deltas_prim.as_view())?;
    let zz_prim = zz.encoded().clone().execute::<PrimitiveArray>(&mut ctx)?;
    // Pack zigzag-encoded unsigned deltas with a small bit width (allowing patches if needed).
    let bp = bitpack_encode(&zz_prim, 4, None, &mut ctx)?;
    let zz_bp = ZigZag::try_new(bp.into_array())?.into_array();

    let fused_delta = Delta::try_new(
        delta.bases().clone(),
        zz_bp,
        delta.validity()?,
        0,
        source.len(),
        order,
        u32::try_from(delta.lanes())?,
        u32::try_from(delta.strip_len())?,
    )?;
    let matched =
        PackedDeltas::try_new(fused_delta.deltas()).expect("should fuse ZigZag(BitPacked)");
    assert!(matched.is_zigzag());

    let array = fused_delta.into_array();
    assert_arrays_eq!(array, source, &mut ctx);
    for idx in [0, 1, 2, 100, 1023, 1024, 3000, 4499] {
        assert_eq!(
            array.execute_scalar(idx, &mut ctx)?,
            source.as_array().execute_scalar(idx, &mut ctx)?
        );
    }

    // Also test slicing over ZigZag(BitPacked).
    let sliced = array.slice(17..4200)?.optimize_ctx(&ctx)?;
    assert_arrays_eq!(sliced, source.as_array().slice(17..4200)?, &mut ctx);
    Ok(())
}

#[test]
fn patched_bitpacked_child_full_and_scalar() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = PrimitiveArray::from_iter(
        (0..4500u32).map(|i| if i == 100 || i == 2500 { i * 17 } else { i / 4 }),
    );
    for order in [1, 2] {
        for strips in [1, 4] {
            let delta = Delta::try_from_primitive_array(&source, order, strips, &mut ctx)?;
            let bp_delta = wrap_bitpacked(&delta, &[2], &mut ctx)?;
            assert!(bp_delta.deltas().as_::<BitPacked>().patches().is_some());
            assert!(PackedDeltas::try_new(bp_delta.deltas()).is_some());

            let array = bp_delta.into_array();
            assert_arrays_eq!(array, source, &mut ctx);
            for idx in [0, 99, 100, 101, 2499, 2500, 2501, 4499] {
                assert_eq!(
                    array.execute_scalar(idx, &mut ctx)?,
                    source.as_array().execute_scalar(idx, &mut ctx)?
                );
            }
        }
    }
    Ok(())
}

#[rstest]
#[case::global(&[2], false, 1)]
#[case::blocked(&[1, 3, 2, 4], true, 1)]
#[case::second_order(&[1, 3, 2, 4], true, 2)]
fn lazy_sliced_bitpacked_child_fuses(
    #[case] widths: &[u8],
    #[case] patched: bool,
    #[case] order: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Keep patches on either side of the slice as well as in both retained strips.
    let source = PrimitiveArray::from_iter((0..4096u32).map(|i| {
        if patched && matches!(i, 100 | 1137 | 2500 | 3201) {
            i * 17
        } else {
            i / 4
        }
    }));
    let delta = Delta::try_from_primitive_array(&source, order, 1, &mut ctx)?;
    let bp_delta = wrap_bitpacked(&delta, widths, &mut ctx)?;
    assert_eq!(
        bp_delta.deltas().as_::<BitPacked>().patches().is_some(),
        patched
    );
    assert_arrays_eq!(bp_delta, source, &mut ctx);
    let bases_per_block = lane_count(PType::U32) * order as usize;
    let lazy_deltas = SliceArray::new(bp_delta.deltas().clone(), 1024..3072).into_array();
    let sliced = Delta::try_new(
        bp_delta
            .bases()
            .slice(bases_per_block..3 * bases_per_block)?,
        lazy_deltas,
        Validity::NonNullable,
        5,
        2000,
        order,
        u32::try_from(lane_count(PType::U32))?,
        32,
    )?;
    assert!(PackedDeltas::try_new(sliced.deltas()).is_some());
    let sliced = sliced.into_array();
    assert_arrays_eq!(sliced, source.as_array().slice(1029..3029)?, &mut ctx);
    for row in [1029, 1136, 1137, 1138, 2047, 2048, 2499, 2500, 2501, 3028] {
        assert_eq!(
            sliced.execute_scalar(row - 1029, &mut ctx)?,
            source.as_array().execute_scalar(row, &mut ctx)?
        );
    }
    Ok(())
}

#[test]
fn block_size_limits() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let max = crate::MAX_STRIPS_PER_BLOCK;
    let source = PrimitiveArray::from_iter([42u64]);
    let largest = Delta::try_from_primitive_array(&source, 2, max, &mut ctx)?;
    assert_arrays_eq!(largest, source, &mut ctx);
    for strips in [0, max + 1, usize::MAX] {
        assert!(Delta::try_from_primitive_array(&source, 1, strips, &mut ctx).is_err());
    }
    assert!(crate::DeltaData::try_new(0, 1, 16, u32::try_from((max + 1) * 64)?).is_err());
    Ok(())
}

#[test]
fn reject_surplus_physical_blocks() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = make_sequence(PType::U64, 2 * STRIP_SIZE, false);
    let array = Delta::try_from_primitive_array(&values, 1, 1, &mut ctx)?;
    let result = Delta::try_new(
        array.bases().clone(),
        array.deltas().clone(),
        Validity::NonNullable,
        0,
        1,
        1,
        u32::try_from(array.lanes())?,
        u32::try_from(array.strip_len())?,
    );
    let err = result.expect_err("one logical row cannot cover two physical blocks");
    assert!(err.to_string().contains("surplus physical blocks"));
    Ok(())
}

#[test]
fn block_source_streaming_with_for_parent() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = make_sequence(PType::I32, 4500, true);
    for strips in [1, 4] {
        let delta = Delta::try_from_primitive_array(&source, 2, strips, &mut ctx)?;
        let parent = FoR::try_new(delta.into_array(), Scalar::from(17i32))?.into_array();
        let sliced = parent.slice(19..4200)?;
        let expected = PrimitiveArray::from_option_iter((19..4200usize).map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some(i as i32 * 3 - 50 + 17)
            }
        }));
        assert_arrays_eq!(sliced, expected, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case::u32_order1_1strip(PType::U32, 1, 1, false)]
#[case::i32_order2_1strip(PType::I32, 2, 1, true)]
#[case::u64_order1_4strip(PType::U64, 1, 4, false)]
#[case::i64_order2_4strip(PType::I64, 2, 4, true)]
fn array_consistency_conformance(
    #[case] ptype: PType,
    #[case] order: u32,
    #[case] strips_per_block: usize,
    #[case] nullable: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = make_sequence(ptype, 2500, nullable);
    let delta =
        Delta::try_from_primitive_array(&source, order, strips_per_block, &mut ctx)?.into_array();
    test_array_consistency(&delta, &mut ctx);
    Ok(())
}

/// Wire-contract test: a trailing extra child must be ignored on deserialization.
#[test]
fn trailing_extra_child_is_ignored() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = make_sequence(PType::U32, 1500, false);
    let delta = Delta::try_from_primitive_array(&source, 2, 1, &mut ctx)?;
    let extra = PrimitiveArray::from_iter([99u8, 100, 101]).into_array();

    let metadata = DeltaMetadata {
        deltas_len: delta.deltas().len() as u64,
        offset: 0,
        has_validity: false,
        order: 2,
        lanes: 32,
        strip_len: 32,
    }
    .encode_to_vec();

    let children = vec![delta.bases().clone(), delta.deltas().clone(), extra];
    let deserialized = Delta.deserialize(
        ArrayDeserialization::new(
            ArrayPlugin::id(&Delta),
            source.dtype(),
            source.len(),
            &metadata,
            &[],
            &children,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(deserialized, source, &mut ctx);
    Ok(())
}

/// Wire-contract validation tests: every invalid metadata or input condition returns an error
/// before reading children.
#[rstest]
#[case::non_empty_buffers(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    1,
    2,
    "0 buffers"
)]
#[case::too_few_children(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    1,
    "at least 2 children"
)]
#[case::too_few_children_with_validity(
    DType::Primitive(PType::U32, Nullability::Nullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: true, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "at least 3 children"
)]
#[case::non_integer_dtype(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "must be an integer"
)]
#[case::validity_on_non_nullable(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: true, order: 1, lanes: 32, strip_len: 32 },
    0,
    3,
    "requires a nullable dtype"
)]
#[case::invalid_order_zero(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 0, lanes: 32, strip_len: 32 },
    0,
    2,
    "order must be 1 or 2"
)]
#[case::invalid_order_three(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 3, lanes: 32, strip_len: 32 },
    0,
    2,
    "order must be 1 or 2"
)]
#[case::wrong_lanes_for_ptype(
    DType::Primitive(PType::U64, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "must equal T::LANES"
)]
#[case::zero_strip_len(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 0 },
    0,
    2,
    "strip_len"
)]
#[case::strip_len_less_than_order(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 1024, offset: 0, has_validity: false, order: 2, lanes: 32, strip_len: 1 },
    0,
    2,
    "strip_len"
)]
#[case::block_size_not_multiple_of_1024(
    DType::Primitive(PType::U64, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 512, offset: 0, has_validity: false, order: 1, lanes: 16, strip_len: 32 },
    0,
    2,
    "multiple of 1024"
)]
#[case::oversized_empty_block(
    DType::Primitive(PType::U64, Nullability::NonNullable),
    0,
    DeltaMetadata { deltas_len: 0, offset: 0, has_validity: false, order: 1, lanes: 16, strip_len: 65 * 64 },
    0,
    2,
    "exceeds"
)]
#[case::offset_out_of_bounds(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 2048, offset: 1024, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "offset (1024) must be less than block_size (1024)"
)]
#[case::mismatched_deltas_len(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    100,
    DeltaMetadata { deltas_len: 2048, offset: 0, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "deltas length"
)]
#[case::offset_plus_len_overflow(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    usize::MAX,
    DeltaMetadata { deltas_len: 1024, offset: 1, has_validity: false, order: 1, lanes: 32, strip_len: 32 },
    0,
    2,
    "overflowed"
)]
fn deserialize_rejects_invalid_metadata(
    #[case] dtype: DType,
    #[case] len: usize,
    #[case] metadata: DeltaMetadata,
    #[case] num_buffers: usize,
    #[case] num_children: usize,
    #[case] expected_err: &str,
) {
    let encoded = metadata.encode_to_vec();
    let buffers: Vec<BufferHandle> = (0..num_buffers)
        .map(|_| BufferHandle::new_host(ByteBuffer::from(vec![0u8; 4])))
        .collect();
    let dummy = PrimitiveArray::from_iter([0u32]).into_array();
    let children: Vec<ArrayRef> = (0..num_children).map(|_| dummy.clone()).collect();

    let err = Delta
        .deserialize(
            ArrayDeserialization::new(
                ArrayPlugin::id(&Delta),
                &dtype,
                len,
                &encoded,
                &buffers,
                &children,
            ),
            &SESSION,
        )
        .expect_err("invalid metadata should be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains(expected_err),
        "expected error containing {expected_err:?}, got: {msg}"
    );
}
