// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use prost::Message as _;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::compute::conformance::filter::test_filter_conformance;
use vortex_array::compute::conformance::take::test_take_conformance;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::byte_length::ByteLengthKernel;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::PivcoString;
use super::PivcoStringArraySlotsExt;
use super::PivcoStringMetadata;
use super::pivco_string_id;
use crate::ByteOptions;
use crate::PivcoBytes;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_functions::initialize(&session);
    crate::initialize(&session);
    session
});

/// Small blocks, so that short test arrays span several of them.
const SMALL_BLOCKS: ByteOptions = ByteOptions::pha().with_block_size(64);

fn strings(len: usize, dtype: DType) -> ArrayRef {
    let words = [
        "alpha", "", "beta", "gamma", "delta", "pivco", "wavelet", "huffman",
    ];
    let nullable = dtype.is_nullable();
    let rows = (0..len).map(|i| {
        (!nullable || i % 7 != 2).then(|| format!("{}-{}", words[i % words.len()], i % 13))
    });
    match dtype {
        DType::Binary(_) => VarBinArray::from_iter(rows.map(|r| r.map(String::into_bytes)), dtype),
        _ => VarBinArray::from_iter(rows, dtype),
    }
    .into_array()
}

fn encode(input: &ArrayRef, opts: ByteOptions) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let varbin = input.clone().execute::<VarBinViewArray>(&mut ctx)?;
    Ok(PivcoString::encode(&varbin, opts, &mut ctx)?.into_array())
}

fn serde_roundtrip(array: &ArrayRef) -> VortexResult<ArrayRef> {
    let array = array.optimize_ctx(&*SESSION)?;
    let ctx = ArrayContext::empty();
    let mut concat = ByteBufferMut::empty();
    for buf in array.serialize(&ctx, &SESSION, &SerializeOptions::default())? {
        concat.extend_from_slice(buf.as_ref());
    }
    SerializedArray::try_from(concat.freeze())?.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(ctx.to_ids()),
        &SESSION,
    )
}

#[cfg_attr(miri, ignore)]
#[test]
fn metadata_golden() {
    check_metadata(
        "pivco_string.metadata",
        &PivcoStringMetadata {
            bytes_len: 1_000_000,
            offsets_ptype: PType::U32 as i32,
            has_validity: true,
        }
        .encode_to_vec(),
    );
}

#[rstest]
#[case::utf8(strings(300, DType::Utf8(Nullability::NonNullable)), SMALL_BLOCKS)]
#[case::utf8_nullable(strings(300, DType::Utf8(Nullability::Nullable)), SMALL_BLOCKS)]
#[case::binary_nullable(strings(300, DType::Binary(Nullability::Nullable)), SMALL_BLOCKS)]
#[case::default_blocks(strings(5000, DType::Utf8(Nullability::Nullable)), ByteOptions::pha())]
#[case::empty(strings(0, DType::Utf8(Nullability::NonNullable)), SMALL_BLOCKS)]
#[case::all_empty_strings(
    VarBinArray::from_iter(["", "", ""].map(Some), DType::Utf8(Nullability::NonNullable)).into_array(),
    SMALL_BLOCKS
)]
fn conformance(#[case] input: ArrayRef, #[case] opts: ByteOptions) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let encoded = encode(&input, opts)?;
    assert!(encoded.is::<PivcoString>());
    assert_arrays_eq!(encoded, input, &mut ctx);
    assert_arrays_eq!(serde_roundtrip(&encoded)?, input, &mut ctx);
    test_array_consistency(&encoded, &mut ctx);
    test_filter_conformance(&encoded, &mut ctx);
    test_take_conformance(&encoded, &mut ctx);

    if input.len() > 4 {
        let range = 3..input.len() - 1;
        let sliced = encoded.slice(range.clone())?.optimize_ctx(&*SESSION)?;
        assert!(sliced.is::<PivcoString>());
        assert_arrays_eq!(sliced, input.slice(range.clone())?, &mut ctx);
        assert_arrays_eq!(serde_roundtrip(&sliced)?, input.slice(range)?, &mut ctx);
        test_array_consistency(&sliced, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case::eq(CompareOperator::Eq, "gamma-3")]
#[case::not_eq(CompareOperator::NotEq, "pivco-5")]
#[case::empty(CompareOperator::Eq, "")]
#[case::absent(CompareOperator::Eq, "absent")]
fn compare_constant(#[case] operator: CompareOperator, #[case] needle: &str) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(300, DType::Utf8(Nullability::Nullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;
    for (encoded, input) in [
        (encoded.clone(), input.clone()),
        (encoded.slice(5..250)?, input.slice(5..250)?),
    ] {
        let rhs = ConstantArray::new(needle, input.len()).into_array();
        let actual = encoded.compare(rhs.clone(), operator, CompareMode::TOTAL_ORDER)?;
        let expected = input.compare(rhs, operator, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }
    Ok(())
}

fn serialized_len(array: &ArrayRef) -> VortexResult<usize> {
    let array = array.optimize_ctx(&*SESSION)?;
    let buffers = array.serialize(
        &ArrayContext::empty(),
        &SESSION,
        &SerializeOptions::default(),
    )?;
    Ok(buffers.iter().map(|buf| buf.len()).sum())
}

/// A short slice serializes only the bytes its rows span.
#[test]
fn sliced_serialization_writes_only_its_bytes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(10_000, DType::Utf8(Nullability::Nullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;
    let sliced = encoded.slice(5_000..5_002)?;
    assert!(serialized_len(&sliced)? * 20 < serialized_len(&encoded)?);
    assert_arrays_eq!(
        serde_roundtrip(&sliced)?,
        input.slice(5_000..5_002)?,
        &mut ctx
    );
    Ok(())
}

/// Sparse filters and takes decode only the rows they keep, including null and repeated indices.
#[test]
fn sparse_filter_and_take() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(1000, DType::Utf8(Nullability::Nullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;

    let mask = Mask::from_indices(1000, [1, 2, 70, 500, 999]);
    assert_arrays_eq!(encoded.filter(mask.clone())?, input.filter(mask)?, &mut ctx);

    let indices =
        PrimitiveArray::from_option_iter([Some(999u32), None, Some(3), Some(3), Some(64), Some(0)])
            .into_array();
    let actual = DictArray::try_new(indices.clone(), encoded)?.into_array();
    let expected = DictArray::try_new(indices, input)?.into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

/// Takes that repeat rows spanning several blocks return every copy, in the requested order.
#[test]
fn take_repeats_multi_block_rows() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = VarBinArray::from_iter(
        (0..50).map(|i| Some(format!("{i:03}-").repeat(40 + i % 5))),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let encoded = encode(&input, SMALL_BLOCKS)?;

    let indices = PrimitiveArray::from_iter([7u32, 30, 7, 2, 30, 7, 49]).into_array();
    let actual = DictArray::try_new(indices.clone(), encoded)?.into_array();
    let expected = DictArray::try_new(indices, input)?.into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[test]
fn byte_length_reads_offsets() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(300, DType::Utf8(Nullability::Nullable));
    let encoded = encode(&input, SMALL_BLOCKS)?
        .slice(10..290)?
        .optimize_ctx(&*SESSION)?;
    let input = input.slice(10..290)?.execute::<VarBinViewArray>(&mut ctx)?;
    let actual =
        <PivcoString as ByteLengthKernel>::byte_length(encoded.as_::<PivcoString>(), &mut ctx)?
            .ok_or_else(|| vortex_err!("byte length runs on the offsets"))?;
    let expected = PrimitiveArray::new(
        input
            .views()
            .iter()
            .map(|v| v.len() as u64)
            .collect::<Buffer<u64>>(),
        input.validity()?,
    );
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[test]
fn cast_changes_nullability_in_place() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(300, DType::Utf8(Nullability::NonNullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;
    let nullable = DType::Utf8(Nullability::Nullable);
    let cast = encoded.cast(nullable.clone())?.optimize_ctx(&*SESSION)?;
    assert!(cast.is::<PivcoString>());
    assert_arrays_eq!(cast, input.cast(nullable)?, &mut ctx);
    Ok(())
}

#[test]
fn bytes_are_pivco_coded() -> VortexResult<()> {
    let input = strings(300, DType::Utf8(Nullability::NonNullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;
    let string = encoded.as_::<PivcoString>();
    assert!(string.bytes().is::<PivcoBytes>());
    Ok(())
}

/// Corrupt metadata and offsets fail with an error, never a panic.
#[test]
fn rejects_malformed_input() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = strings(50, DType::Utf8(Nullability::NonNullable));
    let encoded = encode(&input, SMALL_BLOCKS)?;
    let string = encoded.as_::<PivcoString>();
    let children = vec![string.bytes().clone(), string.offsets().clone()];
    let metadata = PivcoStringMetadata {
        bytes_len: string.bytes().len() as u64,
        offsets_ptype: PType::U32 as i32,
        has_validity: false,
    };
    let deserialize = |metadata: &PivcoStringMetadata, children: &[ArrayRef]| {
        PivcoString.deserialize(
            ArrayDeserialization::new(
                pivco_string_id(),
                input.dtype(),
                input.len(),
                &metadata.encode_to_vec(),
                &[],
                &children,
            ),
            &SESSION,
        )
    };
    assert!(deserialize(&metadata, &children).is_ok());
    for (bad, expected) in [
        (
            PivcoStringMetadata {
                offsets_ptype: PType::F32 as i32,
                ..metadata.clone()
            },
            "integers",
        ),
        (
            PivcoStringMetadata {
                has_validity: true,
                ..metadata
            },
            "cannot have a validity child",
        ),
    ] {
        let err = deserialize(&bad, &children)
            .err()
            .ok_or_else(|| vortex_err!("malformed metadata must fail"))?;
        assert!(
            err.to_string().contains(expected),
            "unexpected error: {err}"
        );
    }

    // Decreasing offsets decode to an error.
    let offsets = PrimitiveArray::from_iter([0u32, 5, 3]).into_array();
    let bad = PivcoString::try_new(
        input.dtype().clone(),
        string.bytes().clone(),
        offsets,
        Validity::NonNullable,
    )?
    .into_array();
    assert!(bad.execute::<VarBinViewArray>(&mut ctx).is_err());

    // Serializing malformed offsets fails rather than rebasing them.
    for offsets in [[5u32, 3, 10], [0, 5, u32::MAX]] {
        let bad = PivcoString::try_new(
            input.dtype().clone(),
            string.bytes().clone(),
            PrimitiveArray::from_iter(offsets).into_array(),
            Validity::NonNullable,
        )?
        .into_array();
        assert!(
            serialized_len(&bad).is_err(),
            "{offsets:?} must not serialize"
        );
    }
    Ok(())
}

/// A `Utf8` array whose bytes are not UTF-8, as a corrupt file could hold, fails to decode
/// whether it is decoded whole, filtered or taken, rather than producing an invalid array.
#[rstest]
#[case::invalid_byte(vec![0xff, b'a'], vec![0u32, 1, 2])]
#[case::split_character(vec![0xc3, 0xa9], vec![0u32, 1, 2])]
fn rejects_invalid_utf8(#[case] bytes: Vec<u8>, #[case] offsets: Vec<u32>) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let bytes = PivcoBytes::encode_with_options(
        PrimitiveArray::new(Buffer::from(bytes), Validity::NonNullable).as_view(),
        SMALL_BLOCKS,
        &mut ctx,
    )?;
    let array = PivcoString::try_new(
        DType::Utf8(Nullability::NonNullable),
        bytes.into_array(),
        PrimitiveArray::new(Buffer::from(offsets), Validity::NonNullable).into_array(),
        Validity::NonNullable,
    )?
    .into_array();
    assert!(array.clone().execute::<VarBinViewArray>(&mut ctx).is_err());
    let filtered = array.filter(Mask::from_indices(2, vec![0]))?;
    assert!(filtered.execute::<VarBinViewArray>(&mut ctx).is_err());
    let taken = array.take(PrimitiveArray::from_iter([0u32]).into_array())?;
    assert!(taken.execute::<VarBinViewArray>(&mut ctx).is_err());
    Ok(())
}
