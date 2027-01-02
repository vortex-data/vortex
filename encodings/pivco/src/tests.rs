// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::EncodedBytes;
use pivco::FormatFeatures;
use pivco::PivcoTree;
use prost::Message as _;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::cast::test_cast_conformance;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::ArrayChildren;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::Pivco;
use crate::PivcoArray;
use crate::PivcoData;
use crate::PivcoMetadata;
use crate::array::map_pivco_err;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

const OPERATORS: [CompareOperator; 6] = [
    CompareOperator::Eq,
    CompareOperator::NotEq,
    CompareOperator::Lt,
    CompareOperator::Lte,
    CompareOperator::Gt,
    CompareOperator::Gte,
];

/// Mostly `b'a'`, then `b'b'`, digits, and a long tail of every other byte.
fn skewed_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len)
        .map(|_| match rng.random_range(0..100u32) {
            0..70 => b'a',
            70..88 => b'b',
            88..97 => rng.random_range(b'0'..=b'9'),
            _ => rng.random::<u8>(),
        })
        .collect()
}

fn primitive(values: &[u8], nulls_every: Option<usize>) -> PrimitiveArray {
    match nulls_every {
        None => PrimitiveArray::new(Buffer::copy_from(values), Validity::NonNullable),
        Some(n) => PrimitiveArray::from_option_iter(
            values
                .iter()
                .enumerate()
                .map(|(i, &v)| (i % n != 0).then_some(v)),
        ),
    }
}

fn encode(prim: &PrimitiveArray, opts: ByteOptions) -> PivcoArray {
    Pivco::encode_with_options(prim.as_view(), opts, &mut SESSION.create_execution_ctx())
        .vortex_expect("encode")
}

fn options() -> [ByteOptions; 4] {
    [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ]
}

fn serde_roundtrip(array: &ArrayRef) -> VortexResult<ArrayRef> {
    // Slicing leaves the validity child a lazy slice; optimize it away as a writer does.
    let array = array.optimize_ctx(&*SESSION)?;
    let ctx = ArrayContext::empty();
    let serialized = array.serialize(&ctx, &SESSION, &SerializeOptions::default())?;
    let mut concat = ByteBufferMut::empty();
    for buf in serialized {
        concat.extend_from_slice(buf.as_ref());
    }
    let parts = SerializedArray::try_from(concat.freeze())?;
    parts.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(ctx.to_ids()),
        &SESSION,
    )
}

#[rstest]
#[case::empty(Vec::new(), None)]
#[case::single(vec![42], None)]
#[case::single_null(vec![42], Some(1))]
#[case::constant(vec![7; 5000], None)]
#[case::all_256(( 0..=255u8).cycle().take(3 * 256 + 17).collect(), None)]
#[case::skewed(skewed_bytes(40_000, 1), None)]
#[case::skewed_nullable(skewed_bytes(40_000, 2), Some(7))]
#[case::all_null(vec![3; 300], Some(1))]
fn roundtrip_every_mode(#[case] values: Vec<u8>, #[case] nulls_every: Option<usize>) {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = primitive(&values, nulls_every);
    for opts in options() {
        for block_size in [0, 13, 1024] {
            let encoded = encode(&prim, opts.with_block_size(block_size));
            assert_arrays_eq!(encoded.clone().into_array(), prim.clone(), &mut ctx);
            let decoded = serde_roundtrip(&encoded.into_array()).vortex_expect("serde");
            assert_arrays_eq!(decoded, prim.clone(), &mut ctx);
        }
    }
}

#[rstest]
#[case::non_nullable(None)]
#[case::nullable(Some(5))]
fn consistency(#[case] nulls_every: Option<usize>) {
    let mut ctx = SESSION.create_execution_ctx();
    for opts in [ByteOptions::pha(), ByteOptions::op_pha()] {
        let prim = primitive(&skewed_bytes(3_000, 3), nulls_every);
        let encoded = encode(&prim, opts.with_block_size(256)).into_array();
        test_array_consistency(&encoded, &mut ctx);
    }
}

fn slice_reduce(array: &ArrayRef, range: std::ops::Range<usize>) -> VortexResult<ArrayRef> {
    Ok(<Pivco as SliceReduce>::slice(array.as_::<Pivco>(), range)?
        .vortex_expect("Pivco slices without decoding"))
}

#[test]
fn slices_scalars_and_nested_slices_match_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = skewed_bytes(10_000, 4);
    for nulls_every in [None, Some(3)] {
        let prim = primitive(&values, nulls_every).into_array();
        let encoded = encode(
            &primitive(&values, nulls_every),
            ByteOptions::op_pha().with_block_size(1000),
        )
        .into_array();
        for range in [
            0..10_000,
            0..1,
            999..1001,
            1000..2000,
            1234..8765,
            9_999..10_000,
        ] {
            let sliced = slice_reduce(&encoded, range.clone())?;
            let expected = prim.slice(range)?;
            assert_arrays_eq!(sliced.clone(), expected.clone(), &mut ctx);
            for i in (0..sliced.len()).step_by(97) {
                assert_eq!(
                    sliced.execute_scalar(i, &mut ctx)?,
                    expected.execute_scalar(i, &mut ctx)?
                );
            }
            // A sliced array serializes only the blocks it spans.
            assert_arrays_eq!(serde_roundtrip(&sliced)?, expected.clone(), &mut ctx);
            if sliced.len() > 20 {
                let inner = slice_reduce(&sliced, 5..sliced.len() - 7)?;
                let expected_inner = expected.slice(5..expected.len() - 7)?;
                assert_arrays_eq!(inner, expected_inner, &mut ctx);
                assert_arrays_eq!(serde_roundtrip(&inner)?, expected_inner, &mut ctx);
            }
        }
        assert_eq!(slice_reduce(&encoded, 10..10)?.len(), 0);
        assert_eq!(serde_roundtrip(&slice_reduce(&encoded, 10..10)?)?.len(), 0);
    }
    Ok(())
}

#[test]
fn vertical_blocks_share_buffers_and_roundtrip_slices() -> VortexResult<()> {
    // A vertical two-bit subtree (0x12) and a right leaf exercise both headers and bodies.
    let tree = PivcoTree::from_bytes(&[1, 0x12, 0, 1, 2, 3, 0, 4]).map_err(map_pivco_err)?;
    let values = [0, 1, 2, 3, 4].repeat(800);
    let encoded =
        EncodedBytes::encode_with_tree(&values, tree, ByteOptions::ph().with_block_size(1000))
            .map_err(map_pivco_err)?;
    let pointers = [
        encoded.block_offsets_le().as_ptr(),
        encoded.headers().as_ptr(),
        encoded.bodies().as_ptr(),
    ];
    let data = PivcoData::try_from_encoded(encoded)?;
    let buffers = [data.block_offsets(), data.headers(), data.bodies()];
    for (buffer, ptr) in buffers.into_iter().zip(pointers) {
        assert_eq!(buffer.try_to_host_sync()?.as_slice().as_ptr(), ptr);
    }
    let expected = primitive(&values, None);
    let array = Pivco::try_new(
        expected.dtype().clone(),
        values.len(),
        data,
        Validity::NonNullable,
    )?;
    let sliced = slice_reduce(&array.into_array(), 1007..3399)?;
    let rebuilt = serde_roundtrip(&sliced)?;
    assert_arrays_eq!(
        rebuilt,
        expected.into_array().slice(1007..3399)?,
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn sliced_array_serializes_only_its_blocks() -> VortexResult<()> {
    let values = skewed_bytes(20_000, 5);
    let encoded = encode(
        &primitive(&values, None),
        ByteOptions::pha().with_block_size(1000),
    );
    let sliced = <Pivco as SliceReduce>::slice(encoded.as_view(), 5_500..7_200)?
        .vortex_expect("slice pushes down");
    let full = serde_roundtrip(&encoded.into_array())?;
    let part = serde_roundtrip(&sliced)?;
    let part = part.as_::<Pivco>().data();
    let full = full.as_::<Pivco>().data();
    assert!(part.bodies().len() * 5 < full.bodies().len());
    assert!(part.headers().len() * 5 < full.headers().len());
    assert_eq!(part.block_offsets().len(), 4 * 8);
    Ok(())
}

#[test]
fn slice_after_raw_block_clears_entry_zero_raw_bit() -> VortexResult<()> {
    // Block 0 is incompressible random bytes (stored raw, setting RAW_BLOCK_BIT on offset[1]);
    // block 1 is skewed (compressed). Slicing into block 1 must clear entry 0's RAW_BLOCK_BIT
    // when host_trim rebases block_offsets for serialization.
    let mut rng = StdRng::seed_from_u64(17);
    let mut values = Vec::with_capacity(2_000);
    values.extend((0..1_000).map(|_| rng.random::<u8>()));
    values.extend(std::iter::repeat_n(b'a', 1_000));
    let prim = PrimitiveArray::from_iter(values);
    let encoded = encode(&prim, ByteOptions::pha().with_block_size(1_000));
    let raw_offsets = encoded.data().block_offsets().to_host_sync();
    let entry1 = u32::from_le_bytes(raw_offsets.as_slice().as_chunks::<4>().0[3]);
    assert_ne!(
        entry1 & (1u32 << 31),
        0,
        "expected block 0 to be stored raw"
    );

    let sliced = encoded.into_array().slice(1_000..2_000)?;
    let roundtripped = serde_roundtrip(&sliced)?;
    let rebased_offsets = roundtripped
        .as_::<Pivco>()
        .data()
        .block_offsets()
        .to_host_sync();
    assert_eq!(&rebased_offsets.as_slice()[..8], &[0; 8]);
    assert_arrays_eq!(
        roundtripped,
        prim.into_array().slice(1_000..2_000)?,
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn pushdowns_execute_without_fallback() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = 20_000;
    let values = skewed_bytes(len, 6);
    for nulls_every in [None, Some(11)] {
        let prim = primitive(&values, nulls_every);
        let canonical = prim.clone().into_array();
        let encoded = encode(&prim, ByteOptions::op_pha().with_block_size(2048));
        for offset_slice in [0..len, 1_500..17_333] {
            let lhs = <Pivco as SliceReduce>::slice(encoded.as_view(), offset_slice.clone())?
                .vortex_expect("slice");
            let lhs = lhs.as_::<Pivco>();
            let expected_base = canonical.slice(offset_slice)?;
            let n = lhs.len();

            for value in [0u8, b'0', b'5', b'a', b'b', 200, u8::MAX] {
                let rhs = ConstantArray::new(Scalar::from(value), n).into_array();
                for op in OPERATORS {
                    let actual = <Pivco as CompareKernel>::compare(lhs, &rhs, op, &mut ctx)?
                        .vortex_expect("compare pushes down on an order-preserving tree");
                    let expected =
                        expected_base
                            .clone()
                            .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
                    assert_arrays_eq!(actual, expected, &mut ctx);
                }
            }

            let mask = Mask::from_iter((0..n).map(|i| i % 37 == 0 || (2_000..2_090).contains(&i)));
            let filtered = <Pivco as FilterKernel>::filter(lhs, &mask, &mut ctx)?
                .vortex_expect("sparse filter pushes down");
            assert_arrays_eq!(filtered, expected_base.filter(mask)?, &mut ctx);

            let indices = PrimitiveArray::from_iter([
                u32::try_from(n - 1)?,
                0,
                1_024,
                1_025,
                1_026,
                1_027,
                1_028,
                1_029,
                7,
                3_100,
                3,
            ]);
            let taken = <Pivco as TakeExecute>::take(lhs, &indices.clone().into_array(), &mut ctx)?
                .vortex_expect("sparse take pushes down");
            assert_arrays_eq!(taken, expected_base.take(indices.into_array())?, &mut ctx);

            let nullable_indices =
                PrimitiveArray::from_option_iter([Some(5u16), None, Some(4_000), Some(5)]);
            let taken = <Pivco as TakeExecute>::take(
                lhs,
                &nullable_indices.clone().into_array(),
                &mut ctx,
            )?
            .vortex_expect("take with null indices pushes down");
            assert_arrays_eq!(
                taken,
                expected_base.take(nullable_indices.into_array())?,
                &mut ctx
            );
        }
    }
    Ok(())
}

#[test]
fn predicate_length_excludes_the_sliced_prefix() -> VortexResult<()> {
    let input = primitive(&skewed_bytes(16, 5), None);
    let encoded = encode(&input, ByteOptions::pha().with_block_size(16));
    let sliced = slice_reduce(encoded.as_array(), 5..16)?;
    let data = sliced.as_::<Pivco>().data();
    let result = data.evaluate_predicate(12, BytePredicate::Eq(0));
    let err = result.unwrap_err();
    assert!(err.to_string().contains("predicate length"));
    Ok(())
}

#[test]
fn range_compare_falls_back_on_huffman_trees() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = skewed_bytes(5_000, 7);
    let prim = primitive(&values, Some(13));
    let encoded = encode(&prim, ByteOptions::pha());
    assert!(!encoded.data().is_order_preserving());
    let rhs = ConstantArray::new(Scalar::from(b'5'), values.len()).into_array();
    for op in OPERATORS {
        let pushed = <Pivco as CompareKernel>::compare(encoded.as_view(), &rhs, op, &mut ctx)?;
        assert_eq!(
            pushed.is_some(),
            matches!(op, CompareOperator::Eq | CompareOperator::NotEq),
            "{op:?}"
        );
        // Every operator still answers correctly through the default path.
        let actual =
            encoded
                .clone()
                .into_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let expected =
            prim.clone()
                .into_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }
    Ok(())
}

#[test]
fn dense_filter_and_take_fall_back() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = skewed_bytes(4_096, 8);
    let encoded = encode(&primitive(&values, None), ByteOptions::pha());
    let mask = Mask::from_iter((0..values.len()).map(|i| i % 2 == 0));
    assert!(<Pivco as FilterKernel>::filter(encoded.as_view(), &mask, &mut ctx)?.is_none());
    let indices = PrimitiveArray::from_iter(0..1_000u32).into_array();
    assert!(<Pivco as TakeExecute>::take(encoded.as_view(), &indices, &mut ctx)?.is_none());
    Ok(())
}

#[test]
fn between_pushdown_and_edge_cases() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = 6_000;
    let values = skewed_bytes(len, 11);

    for nulls_every in [None, Some(13)] {
        let prim = primitive(&values, nulls_every);
        let canonical = prim.clone().into_array();
        let encoded = encode(&prim, ByteOptions::op_pha().with_block_size(1_000));

        for slice in [0..len, 750..4_800] {
            let sliced = <Pivco as SliceReduce>::slice(encoded.as_view(), slice.clone())?
                .vortex_expect("slice");
            let lhs = sliced.as_::<Pivco>();
            let expected_base = canonical.slice(slice)?;
            let n = lhs.len();

            // Non-u8 primitive bounds must fall back cleanly instead of panicking.
            let u16_lo = ConstantArray::new(Scalar::from(10u16), n).into_array();
            let u16_hi = ConstantArray::new(Scalar::from(100u16), n).into_array();
            let non_strict = BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            };
            assert!(
                <Pivco as BetweenKernel>::between(lhs, &u16_lo, &u16_hi, &non_strict, &mut ctx)?
                    .is_none()
            );

            let cases = [
                (
                    b'0',
                    b'a',
                    StrictComparison::NonStrict,
                    StrictComparison::NonStrict,
                ),
                (
                    b'0',
                    b'a',
                    StrictComparison::Strict,
                    StrictComparison::NonStrict,
                ),
                (
                    b'0',
                    b'a',
                    StrictComparison::NonStrict,
                    StrictComparison::Strict,
                ),
                (
                    b'0',
                    b'a',
                    StrictComparison::Strict,
                    StrictComparison::Strict,
                ),
                (
                    b'a',
                    b'a',
                    StrictComparison::NonStrict,
                    StrictComparison::NonStrict,
                ),
                (
                    b'b',
                    b'a',
                    StrictComparison::NonStrict,
                    StrictComparison::NonStrict,
                ),
                (
                    0u8,
                    u8::MAX,
                    StrictComparison::NonStrict,
                    StrictComparison::NonStrict,
                ),
                (
                    u8::MAX,
                    u8::MAX,
                    StrictComparison::Strict,
                    StrictComparison::NonStrict,
                ),
                (
                    0u8,
                    0u8,
                    StrictComparison::NonStrict,
                    StrictComparison::Strict,
                ),
            ];
            for (lo, hi, lower_strict, upper_strict) in cases {
                let lo_arr = ConstantArray::new(Scalar::from(lo), n).into_array();
                let hi_arr = ConstantArray::new(Scalar::from(hi), n).into_array();
                let options = BetweenOptions {
                    lower_strict,
                    upper_strict,
                };
                let pushed =
                    <Pivco as BetweenKernel>::between(lhs, &lo_arr, &hi_arr, &options, &mut ctx)?
                        .vortex_expect("between pushes down on OP-PHA");
                let expected = Between::try_new(
                    expected_base.clone(),
                    lo_arr.clone(),
                    hi_arr.clone(),
                    options.clone(),
                )?;
                assert_arrays_eq!(pushed, &expected, &mut ctx);

                let via_expr = Between::try_new(sliced.clone(), lo_arr, hi_arr, options)?;
                assert_arrays_eq!(via_expr, expected, &mut ctx);
            }
        }
    }

    // Non-order-preserving PHA falls back on general range bounds but still handles equality.
    let prim = primitive(&values, None);
    let pha = encode(&prim, ByteOptions::pha().with_block_size(1_000));
    let n = pha.len();
    let opts = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };
    let lo = ConstantArray::new(Scalar::from(b'0'), n).into_array();
    let hi = ConstantArray::new(Scalar::from(b'a'), n).into_array();
    assert!(<Pivco as BetweenKernel>::between(pha.as_view(), &lo, &hi, &opts, &mut ctx)?.is_none());
    let eq_hi = ConstantArray::new(Scalar::from(b'0'), n).into_array();
    let pushed_eq = <Pivco as BetweenKernel>::between(pha.as_view(), &lo, &eq_hi, &opts, &mut ctx)?
        .vortex_expect("point between pushes down on PHA");
    let expected_eq = Between::try_new(prim.into_array(), lo, eq_hi, opts)?;
    assert_arrays_eq!(pushed_eq, expected_eq, &mut ctx);
    Ok(())
}

#[test]
fn cast_pushdown_and_conformance() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Mix a raw incompressible block with compressed skewed blocks.
    let mut rng = StdRng::seed_from_u64(19);
    let mut values = Vec::with_capacity(4_000);
    values.extend((0..1_000).map(|_| rng.random::<u8>()));
    values.extend(skewed_bytes(3_000, 21));

    let target_ptypes = [
        PType::U16,
        PType::U32,
        PType::U64,
        PType::I16,
        PType::I32,
        PType::I64,
        PType::F32,
        PType::F64,
    ];

    for nulls_every in [None, Some(17)] {
        let prim = primitive(&values, nulls_every);
        let canonical = prim.clone().into_array();
        let encoded = encode(&prim, ByteOptions::pha().with_block_size(1_000));
        test_cast_conformance(&encoded.clone().into_array(), &mut ctx);

        for slice in [0..values.len(), 350..3_200] {
            let sliced = <Pivco as SliceReduce>::slice(encoded.as_view(), slice.clone())?
                .vortex_expect("slice");
            let view = sliced.as_::<Pivco>();
            let expected_base = canonical.slice(slice)?;

            for ptype in target_ptypes {
                let target = DType::Primitive(ptype, expected_base.dtype().nullability());
                let pushed = <Pivco as CastKernel>::cast(view, &target, &mut ctx)?
                    .vortex_expect("widening cast pushes down");
                let expected = expected_base.clone().cast(target)?;
                assert_arrays_eq!(pushed, expected, &mut ctx);
            }
        }
    }

    // Nullable -> non-nullable cast when all values are valid succeeds via CastReduce and CastKernel.
    let nullable_all_valid =
        PrimitiveArray::new(Buffer::copy_from(values.as_slice()), Validity::AllValid);
    let encoded_all_valid = encode(
        &nullable_all_valid,
        ByteOptions::pha().with_block_size(1_000),
    );
    let non_null_u8 = DType::Primitive(PType::U8, Nullability::NonNullable);
    let reduced = <Pivco as CastReduce>::cast(encoded_all_valid.as_view(), &non_null_u8)?
        .vortex_expect("AllValid nullable -> non-nullable u8 reduces");
    assert_arrays_eq!(
        reduced,
        nullable_all_valid
            .clone()
            .into_array()
            .cast(non_null_u8.clone())?,
        &mut ctx
    );
    let non_null_u32 = DType::Primitive(PType::U32, Nullability::NonNullable);
    let widened =
        <Pivco as CastKernel>::cast(encoded_all_valid.as_view(), &non_null_u32, &mut ctx)?
            .vortex_expect("AllValid nullable -> non-nullable u32 widens");
    assert_arrays_eq!(
        widened,
        nullable_all_valid.into_array().cast(non_null_u32.clone())?,
        &mut ctx
    );

    // Nullable -> non-nullable cast with actual nulls returns an error.
    let with_nulls = encode(
        &primitive(&values, Some(10)),
        ByteOptions::pha().with_block_size(1_000),
    );
    assert!(<Pivco as CastReduce>::cast(with_nulls.as_view(), &non_null_u8)?.is_none());
    assert!(<Pivco as CastKernel>::cast(with_nulls.as_view(), &non_null_u8, &mut ctx).is_err());
    assert!(<Pivco as CastKernel>::cast(with_nulls.as_view(), &non_null_u32, &mut ctx).is_err());
    Ok(())
}

#[test]
fn nulls_are_coded_as_the_most_common_valid_byte() -> VortexResult<()> {
    // Nulls hide a value (`200`) that would otherwise widen the tree.
    let values: Vec<Option<u8>> = (0..4_000)
        .map(|i| match i % 4 {
            0 => None,
            1 | 2 => Some(9),
            _ => Some(10),
        })
        .collect();
    let prim = PrimitiveArray::from_option_iter(values);
    let encoded = encode(&prim, ByteOptions::pha());
    assert_eq!(encoded.data().tree().rank_to_sym(), &[9, 10]);
    assert_arrays_eq!(encoded, prim, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// Deserializes nothing: the arrays these tests rebuild have no validity child.
struct NoChildren;

impl ArrayChildren for NoChildren {
    fn get(&self, index: usize, _dtype: &DType, _len: usize) -> VortexResult<ArrayRef> {
        vortex_bail!("no child {index}")
    }

    fn len(&self) -> usize {
        0
    }
}

/// Rebuilds a serialized array from `metadata` and buffers and deserializes it.
fn deserialize_with(
    array: &PivcoArray,
    metadata: &PivcoMetadata,
    offsets: &[u8],
    headers: &[u8],
    bodies: &[u8],
) -> VortexResult<ArrayRef> {
    let bytes = metadata.encode_to_vec();
    let buffers = [
        BufferHandle::new_host(ByteBuffer::copy_from(offsets)),
        BufferHandle::new_host(ByteBuffer::copy_from(headers)),
        BufferHandle::new_host(ByteBuffer::copy_from(bodies)),
    ];
    Pivco.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            array.dtype(),
            array.len(),
            &bytes,
            &buffers,
            &NoChildren,
        ),
        &SESSION,
    )
}

#[test]
fn deserialize_rejects_malformed_metadata_and_buffers() -> VortexResult<()> {
    let values = skewed_bytes(5_000, 9);
    let array = encode(
        &primitive(&values, None),
        ByteOptions::pha().with_block_size(1000),
    );
    let good = array.data().to_metadata(false)?;
    let offsets = array.data().block_offsets().to_host_sync().to_vec();
    let headers = array.data().headers().to_host_sync().to_vec();
    let bodies = array.data().bodies().to_host_sync().to_vec();
    deserialize_with(&array, &good, &offsets, &headers, &bodies)?;

    let bad_metadata = [
        PivcoMetadata {
            features: FormatFeatures::SEGMENT_TREES.bits(),
            ..good.clone()
        },
        PivcoMetadata {
            features: 1 << 40,
            ..good.clone()
        },
        PivcoMetadata {
            block_size: 0,
            ..good.clone()
        },
        PivcoMetadata {
            block_size: 65_536,
            ..good.clone()
        },
        PivcoMetadata {
            block_size: 999,
            ..good.clone()
        },
        PivcoMetadata {
            offset: 1000,
            ..good.clone()
        },
        PivcoMetadata {
            offset: 1,
            ..good.clone()
        },
        PivcoMetadata {
            last_block_len: 0,
            ..good.clone()
        },
        PivcoMetadata {
            last_block_len: 1001,
            ..good.clone()
        },
        PivcoMetadata {
            tree_bytes: vec![0xFF, 0xFF],
            ..good.clone()
        },
        PivcoMetadata {
            has_validity: true,
            ..good.clone()
        },
    ];
    for metadata in &bad_metadata {
        assert!(
            deserialize_with(&array, metadata, &offsets, &headers, &bodies).is_err(),
            "{metadata:?}"
        );
    }

    // Truncated, unaligned, decreasing or out-of-range block offsets.
    let mut unaligned = offsets.clone();
    unaligned[12] += 1;
    let mut decreasing = offsets.clone();
    decreasing[20..24].copy_from_slice(&0u32.to_le_bytes());
    let mut past_end = offsets.clone();
    let n = past_end.len();
    past_end[n - 4..].copy_from_slice(&u32::try_from(bodies.len() + 4)?.to_le_bytes());
    for bad in [
        &offsets[..offsets.len() - 4],
        &offsets[..offsets.len() - 1],
        &unaligned,
        &decreasing,
        &past_end,
    ] {
        assert!(deserialize_with(&array, &good, bad, &headers, &bodies).is_err());
    }
    assert!(
        deserialize_with(
            &array,
            &good,
            &offsets,
            &headers,
            &bodies[..bodies.len() - 4]
        )
        .is_err()
    );
    assert!(
        deserialize_with(
            &array,
            &good,
            &offsets,
            &headers[..headers.len() - 1],
            &bodies
        )
        .is_err()
    );

    // Header markers are checked when the corresponding block is decoded.
    let mut corrupt = headers;
    corrupt[0] = 0xff;
    let decoded = deserialize_with(&array, &good, &offsets, &corrupt, &bodies)?;
    assert!(
        decoded
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .is_err()
    );
    Ok(())
}

#[test]
fn rejects_non_u8_input() {
    let prim = PrimitiveArray::from_iter([1u16, 2, 3]);
    assert!(Pivco::encode(prim.as_view(), &mut SESSION.create_execution_ctx()).is_err());
}

#[test]
fn scalar_at_reports_nullability() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = PrimitiveArray::from_option_iter([Some(1u8), None, Some(3)]);
    let encoded = encode(&prim, ByteOptions::pha()).into_array();
    assert_eq!(
        encoded.execute_scalar(0, &mut ctx)?,
        Scalar::primitive(1u8, Nullability::Nullable)
    );
    assert!(encoded.execute_scalar(1, &mut ctx)?.is_null());
    Ok(())
}

#[test]
fn deserialize_ignores_trailing_children() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = skewed_bytes(2_048, 12);
    let extra = PrimitiveArray::from_iter([0u8; 4]).into_array();

    // Non-nullable with an unknown trailing child.
    let prim = primitive(&values, None);
    let encoded = encode(&prim, ByteOptions::pha());
    let meta = encoded.data().to_metadata(false)?.encode_to_vec();
    let buffers = [
        encoded.data().block_offsets().clone(),
        encoded.data().headers().clone(),
        encoded.data().bodies().clone(),
    ];
    let rebuilt = Pivco.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            encoded.dtype(),
            encoded.len(),
            &meta,
            &buffers,
            &vec![extra.clone()],
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(rebuilt, prim, &mut ctx);

    // Nullable with validity child at 0 plus an unknown trailing child at 1.
    let prim_null = primitive(&values, Some(7));
    let encoded_null = encode(&prim_null, ByteOptions::pha());
    let meta_null = encoded_null.data().to_metadata(true)?.encode_to_vec();
    let buffers_null = [
        encoded_null.data().block_offsets().clone(),
        encoded_null.data().headers().clone(),
        encoded_null.data().bodies().clone(),
    ];
    let validity_child = encoded_null
        .as_array()
        .slots()
        .first()
        .and_then(|s| s.clone())
        .expect("nullable PivcoArray has validity child");
    let rebuilt_null = Pivco.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            encoded_null.dtype(),
            encoded_null.len(),
            &meta_null,
            &buffers_null,
            &vec![validity_child, extra],
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(rebuilt_null, prim_null, &mut ctx);
    Ok(())
}

#[test]
fn raw_blocks_mixed_with_skewed_blocks() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(99);
    // Block 0: skewed; Block 1: uniform random (stored raw via RAW_BLOCK_BIT); Block 2: skewed.
    let block = 2_048;
    let mut values = skewed_bytes(block, 1);
    values.extend((0..block).map(|_| rng.random::<u8>()));
    values.extend(skewed_bytes(block, 2));
    let prim = primitive(&values, None);
    let encoded = encode(&prim, ByteOptions::pha().with_block_size(block));
    let expected = prim.into_array();

    // Point access across skewed and raw blocks.
    for idx in [0, 100, block, block + 500, 2 * block + 17] {
        assert_eq!(
            encoded.as_array().execute_scalar(idx, &mut ctx)?,
            expected.execute_scalar(idx, &mut ctx)?
        );
    }

    // Sparse filter spanning both raw and skewed blocks.
    let mask = Mask::from_iter((0..values.len()).map(|i| i % 128 == 5));
    assert_arrays_eq!(
        encoded.as_array().filter(mask.clone())?,
        expected.filter(mask)?,
        &mut ctx
    );

    // Sparse take with <=4 hits in block 0 and >4 hits in raw block 1.
    let block_u32 = u32::try_from(block)?;
    let mut take_indices = vec![3u32, 99, block_u32 + 10];
    take_indices.extend((0..16u32).map(|k| block_u32 + 50 + k * 17));
    let indices = PrimitiveArray::from_iter(take_indices).into_array();
    assert_arrays_eq!(
        encoded.as_array().take(indices.clone())?,
        expected.take(indices)?,
        &mut ctx
    );

    // Slice crossing the raw block boundaries.
    assert_arrays_eq!(
        encoded.as_array().slice(block / 2..block * 2 + 123)?,
        expected.slice(block / 2..block * 2 + 123)?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_bool_roundtrip_ops_and_serde() -> VortexResult<()> {
    use vortex_array::arrays::BoolArray;
    use vortex_buffer::BitBuffer;
    let mut ctx = SESSION.create_execution_ctx();
    let len = 40_000;
    for nullable in [false, true] {
        let bits = BitBuffer::from_iter((0..len).map(|i| i % 22 == 0));
        let validity = if nullable {
            Validity::from_iter((0..len).map(|i| i % 17 != 0))
        } else {
            Validity::NonNullable
        };
        let bool_arr = BoolArray::new(bits, validity);
        let encoded = Pivco::encode_bool(bool_arr.as_view(), &mut ctx)?;
        let expected = bool_arr.into_array();

        assert_eq!(encoded.dtype(), expected.dtype());
        if !nullable {
            assert!(encoded.nbytes() * 2 < expected.nbytes());
        } else {
            assert!(encoded.nbytes() < expected.nbytes());
        }
        assert_arrays_eq!(encoded.as_array(), expected, &mut ctx);

        // Slice across multiple 16 KiB blocks.
        let slice_range = 100..25_000;
        let sliced = encoded.as_array().slice(slice_range.clone())?;
        assert_arrays_eq!(sliced, expected.slice(slice_range)?, &mut ctx);

        // Scalar access.
        for idx in [0, 17, 22, 16_384, 39_999] {
            assert_eq!(
                encoded.as_array().execute_scalar(idx, &mut ctx)?,
                expected.execute_scalar(idx, &mut ctx)?
            );
        }

        // Sparse filter & take.
        let mask = Mask::from_iter((0..len).map(|i| i % 97 == 3));
        assert_arrays_eq!(
            encoded.as_array().filter(mask.clone())?,
            expected.filter(mask)?,
            &mut ctx
        );
        let indices =
            PrimitiveArray::from_iter([0u32, 17, 22, 16_384, 33_000, 39_999]).into_array();
        assert_arrays_eq!(
            encoded.as_array().take(indices.clone())?,
            expected.take(indices)?,
            &mut ctx
        );

        // Compare pushdown against bool constants.
        for rhs_val in [false, true] {
            let rhs = ConstantArray::new(Scalar::bool(rhs_val, Nullability::NonNullable), len)
                .into_array();
            for op in [
                CompareOperator::Eq,
                CompareOperator::NotEq,
                CompareOperator::Lt,
                CompareOperator::Lte,
                CompareOperator::Gt,
                CompareOperator::Gte,
            ] {
                assert_arrays_eq!(
                    encoded
                        .as_array()
                        .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?,
                    expected.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?,
                    &mut ctx
                );
            }
        }
    }

    // Empty and constant edge cases.
    for bits in [
        BitBuffer::new(ByteBuffer::empty(), 0),
        BitBuffer::full(false, 2048),
        BitBuffer::full(true, 2048),
    ] {
        let arr = BoolArray::new(bits, Validity::NonNullable);
        let enc = Pivco::encode_bool(arr.as_view(), &mut ctx)?;
        assert_arrays_eq!(enc.as_array(), arr.into_array(), &mut ctx);
    }
    Ok(())
}

#[test]
fn selected_blocks_stop_at_callback_error() {
    let input = primitive(&skewed_bytes(4096, 42), None);
    let encoded = encode(&input, ByteOptions::pha().with_block_size(1024));
    let mut visited = Vec::new();
    let result = encoded.data().try_for_each_selected_block(
        input.len(),
        |block, _, _| block != 0,
        |block, start, bytes| {
            visited.push((block, start, bytes.len()));
            if block == 2 {
                vortex_bail!("stop after block 2");
            }
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(visited, [(1, 1024, 1024), (2, 2048, 1024)]);
}

#[test]
fn test_evaluate_predicate_sliced_releases_block_bitmap() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = skewed_bytes(16_384, 7);
    let prim = primitive(&values, None);
    let encoded = encode(&prim, ByteOptions::op_pha().with_block_size(16_384));
    let rows = 5_003..5_019;
    let sliced = <Pivco as SliceReduce>::slice(encoded.as_view(), rows.clone())?
        .vortex_expect("Pivco slice");
    let view = sliced.as_::<Pivco>();
    let target = values[5_003];

    let bits = view
        .data()
        .evaluate_predicate(view.len(), BytePredicate::Eq(target))?
        .vortex_expect("Eq predicate evaluates on Pivco");
    let expected: Vec<bool> = values[rows].iter().map(|&b| b == target).collect();
    assert_eq!(bits.iter().collect::<Vec<_>>(), expected);
    assert!(
        bits.inner().backing_capacity()
            <= (bits.offset() + bits.len()).div_ceil(8) + Alignment::DEFAULT_ALIGNMENT.as_usize()
    );

    let rhs = ConstantArray::new(Scalar::from(target), view.len()).into_array();
    let compared = <Pivco as CompareKernel>::compare(view, &rhs, CompareOperator::Eq, &mut ctx)?
        .vortex_expect("Compare pushes down")
        .execute::<BoolArray>(&mut ctx)?;
    let compared_bits = compared.to_bit_buffer();
    assert!(
        compared_bits.inner().backing_capacity()
            <= (compared_bits.offset() + compared_bits.len()).div_ceil(8)
                + Alignment::DEFAULT_ALIGNMENT.as_usize()
    );
    Ok(())
}
