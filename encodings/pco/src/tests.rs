// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#![expect(clippy::cast_possible_truncation)]

use std::sync::LazyLock;

use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::assert_nth_scalar;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::PcoArrayExt;
use crate::PcoData;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

use vortex_arrow::ExecuteArrowExt;

use crate::Pco;
#[test]
fn test_compress_decompress() {
    let mut ctx = SESSION.create_execution_ctx();
    let data: Vec<i32> = (0..200).collect();
    let array = PrimitiveArray::from_iter(data.clone());
    let compressed = Pco::from_primitive(array.as_view(), 3, 0, &mut ctx).unwrap();
    // this data should be compressible
    let compressed_bytes: usize = compressed.pages.iter().map(|page| page.len()).sum();
    assert!(compressed_bytes < array.into_array().nbytes() as usize);

    // check full decompression works
    let unsliced_validity = compressed.unsliced_validity();
    let decompressed = compressed.decompress(&unsliced_validity, &mut ctx).unwrap();
    assert_arrays_eq!(decompressed, PrimitiveArray::from_iter(data), &mut ctx);

    // check slicing works
    let slice = compressed.slice(100..105).unwrap();
    for i in 0_i32..5 {
        assert_nth_scalar!(slice, i as usize, 100 + i, &mut ctx);
    }
    assert_arrays_eq!(
        slice,
        PrimitiveArray::from_iter([100, 101, 102, 103, 104]),
        &mut ctx
    );

    let slice = compressed.slice(200..200).unwrap();
    assert_arrays_eq!(
        slice,
        PrimitiveArray::from_iter(Vec::<i32>::new()),
        &mut ctx
    );
}

#[test]
fn test_compress_decompress_small() {
    let mut ctx = SESSION.create_execution_ctx();
    let array = PrimitiveArray::from_option_iter([None, Some(1)]);
    let compressed = Pco::from_primitive(array.as_view(), 3, 0, &mut ctx).unwrap();

    let expected = array.into_array();
    assert_arrays_eq!(compressed, expected, &mut ctx);

    let unsliced_validity = compressed.unsliced_validity();
    let decompressed = compressed.decompress(&unsliced_validity, &mut ctx).unwrap();
    assert_arrays_eq!(decompressed, expected, &mut ctx);
}

#[test]
fn test_empty() {
    let mut ctx = SESSION.create_execution_ctx();
    let data: Vec<i32> = vec![];
    let array = PrimitiveArray::from_iter(data.clone());
    let compressed = Pco::from_primitive(array.as_view(), 3, 100, &mut ctx).unwrap();
    let unsliced_validity = compressed.unsliced_validity();
    let primitive = compressed.decompress(&unsliced_validity, &mut ctx).unwrap();
    assert_arrays_eq!(primitive, PrimitiveArray::from_iter(data), &mut ctx);
}

#[test]
fn test_validity_and_multiple_chunks_and_pages() {
    let mut ctx = SESSION.create_execution_ctx();
    let data: Vec<i32> = (0..200).collect();
    let mut validity: Vec<bool> = vec![true; 200];
    validity[7..15].fill(false);
    validity[101] = false;
    let array = PrimitiveArray::new(
        Buffer::from(data),
        Validity::Array(BoolArray::from_iter(validity).into_array()),
    );
    let compression_level = 3;
    let values_per_chunk = 33;
    let values_per_page = 10;
    let validity = array.validity().unwrap();
    let compressed = Pco::try_new(
        array.dtype().clone(),
        PcoData::from_primitive_with_values_per_chunk(
            array.as_view(),
            compression_level,
            values_per_chunk,
            values_per_page,
            &mut ctx,
        )
        .unwrap(),
        validity,
    )
    .vortex_expect("PcoData is always valid");

    assert_eq!(compressed.metadata.chunks.len(), 6); // 191 values / 33 rounds up to 6
    assert_eq!(compressed.metadata.chunks[0].pages.len(), 4); // 33 / 10 rounds up to 4
    assert_nth_scalar!(compressed, 0, 0, &mut ctx);
    assert_nth_scalar!(compressed, 3, 3, &mut ctx);
    assert_nth_scalar!(compressed, 7, None::<i32>, &mut ctx);
    assert_nth_scalar!(compressed, 14, None::<i32>, &mut ctx);
    assert_nth_scalar!(compressed, 15, 15, &mut ctx);
    assert_nth_scalar!(compressed, 101, None::<i32>, &mut ctx);
    assert_nth_scalar!(compressed, 199, 199, &mut ctx);

    assert_arrays_eq!(compressed, array, &mut ctx);

    // check slicing works
    let slice = compressed.slice(100..103).unwrap();
    assert_nth_scalar!(slice, 0, 100, &mut ctx);
    assert_nth_scalar!(slice, 2, 102, &mut ctx);

    assert_arrays_eq!(
        slice,
        PrimitiveArray::from_option_iter([Some(100i32), None, Some(102)]),
        &mut ctx
    );
}

#[test]
fn test_validity_vtable() {
    let mut ctx = SESSION.create_execution_ctx();
    let data: Vec<i32> = (0..5).collect();
    let mask_bools = vec![false, true, true, false, true];
    let array = PrimitiveArray::new(
        Buffer::from(data),
        Validity::Array(BoolArray::from_iter(mask_bools.clone()).into_array()),
    );
    let compressed = Pco::from_primitive(array.as_view(), 3, 0, &mut ctx).unwrap();
    let arr = compressed.as_array();
    assert_eq!(
        arr.validity()
            .unwrap()
            .execute_mask(arr.len(), &mut ctx)
            .unwrap(),
        Mask::from_iter(mask_bools)
    );
    let sliced = compressed.slice(1..4).unwrap();
    assert_eq!(
        sliced
            .validity()
            .unwrap()
            .execute_mask(sliced.len(), &mut ctx)
            .unwrap(),
        Mask::from_iter(vec![true, true, false])
    );
}

#[test]
fn test_serde() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let data: PrimitiveArray = (0i32..1_000_000).collect();
    let pco = Pco::from_primitive(data.as_view(), 3, 100, &mut ctx)?.into_array();

    let context = ArrayContext::empty();

    let bytes = pco
        .serialize(
            &context,
            &SESSION,
            &SerializeOptions {
                offset: 0,
                include_padding: true,
            },
        )?
        .into_iter()
        .flat_map(|x| x.into_iter())
        .collect::<BufferMut<u8>>()
        .freeze();

    let parts = SerializedArray::try_from(bytes)?;
    let decoded = parts.decode(
        &DType::Primitive(PType::I32, Nullability::NonNullable),
        1_000_000,
        &ReadContext::new(context.to_ids()),
        &SESSION,
    )?;
    let data_type = SESSION.arrow().to_arrow_field("", data.dtype())?;
    let pco_arrow = pco.execute_arrow(Some(&data_type), &mut ctx)?;
    let decoded_arrow = decoded.execute_arrow(Some(&data_type), &mut ctx)?;
    let expected_arrow = data
        .into_array()
        .execute_arrow(Some(&data_type), &mut ctx)?;
    assert_eq!(pco_arrow.as_ref(), expected_arrow.as_ref());
    assert_eq!(decoded_arrow.as_ref(), expected_arrow.as_ref());
    Ok(())
}

/// A corrupt file can give a Pco array a dtype that Pco cannot encode. Decoding it must fail with
/// an error rather than panic.
#[test]
fn test_deserialize_rejects_unsupported_dtype() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter([1u16, 2, 3, 4]);
    let pco = Pco::from_primitive(values.as_view(), 3, 0, &mut ctx)?.into_array();
    let context = ArrayContext::empty();
    let bytes = pco
        .serialize(&context, &SESSION, &SerializeOptions::default())?
        .into_iter()
        .flat_map(|x| x.into_iter())
        .collect::<BufferMut<u8>>()
        .freeze();
    let parts = SerializedArray::try_from(bytes)?;
    let read_ctx = ReadContext::new(context.to_ids());

    for dtype in [
        DType::Primitive(PType::U8, Nullability::NonNullable),
        DType::Primitive(PType::I8, Nullability::NonNullable),
        DType::Utf8(Nullability::NonNullable),
    ] {
        assert!(
            parts.decode(&dtype, 4, &read_ctx, &SESSION).is_err(),
            "decoding Pco as {dtype} must fail"
        );
    }
    Ok(())
}

#[test]
fn test_deserialize_rejects_validity_child_on_non_nullable_dtype() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None]);
    let pco = Pco::from_primitive(values.as_view(), 3, 0, &mut ctx)?.into_array();
    let context = ArrayContext::empty();
    let bytes = pco
        .serialize(&context, &SESSION, &SerializeOptions::default())?
        .into_iter()
        .flat_map(|x| x.into_iter())
        .collect::<BufferMut<u8>>()
        .freeze();
    let parts = SerializedArray::try_from(bytes)?;

    let err = parts
        .decode(
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            4,
            &ReadContext::new(context.to_ids()),
            &SESSION,
        )
        .err()
        .ok_or_else(|| {
            vortex_error::vortex_err!("decoded a validity child of a non-nullable Pco")
        })?;
    assert!(
        err.to_string()
            .contains("A validity child requires a nullable dtype"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn sliced_pco_cannot_be_serialized() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter(0..100_i32);
    let array = Pco::from_primitive(values.as_view(), 3, 0, &mut ctx)?.into_array();
    let context = ArrayContext::empty();
    let options = SerializeOptions::default();

    array.serialize(&context, &SESSION, &options)?;
    let slice = array.slice(10..20)?;
    assert!(slice.serialize(&context, &SESSION, &options).is_err());
    Ok(())
}

#[test]
fn test_f16_roundtrip_and_slice() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter([
        f16::from_f32(0.0),
        f16::from_f32(-0.0),
        f16::from_f32(1.5),
        f16::from_f32(-42.25),
        f16::from_bits(1), // smallest positive subnormal
        f16::MAX,
        f16::MIN,
        f16::INFINITY,
        f16::NEG_INFINITY,
    ]);
    let compressed = Pco::from_primitive(values.as_view(), 3, 4, &mut ctx)?;
    assert_eq!(
        compressed.dtype(),
        &DType::Primitive(PType::F16, Nullability::NonNullable)
    );
    assert_arrays_eq!(&compressed, &values, &mut ctx);

    let sliced = compressed.slice(2..7)?;
    assert_arrays_eq!(sliced, values.clone().into_array().slice(2..7)?, &mut ctx);

    let mut probe = compressed.into_array().repeated_probe();
    for i in (0..values.len()).rev() {
        assert_eq!(
            probe.execute_scalar(i, &mut ctx)?,
            values.execute_scalar(i, &mut ctx)?,
            "f16 row {i}"
        );
    }
    Ok(())
}

#[test]
fn test_f16_nullable_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_option_iter([
        Some(f16::from_f32(-12.5)),
        None,
        Some(f16::from_f32(0.25)),
        Some(f16::from_f32(100.0)),
        None,
        Some(f16::from_f32(3.5)),
    ]);
    let compressed = Pco::from_primitive(values.as_view(), 3, 2, &mut ctx)?;
    assert_arrays_eq!(&compressed, &values, &mut ctx);
    assert_arrays_eq!(
        compressed.slice(1..5)?,
        values.into_array().slice(1..5)?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_chunk_metas_nbytes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let empty = Pco::from_primitive(
        PrimitiveArray::from_iter(Vec::<i32>::new()).as_view(),
        3,
        0,
        &mut ctx,
    )?;
    assert_eq!(empty.chunk_metas_nbytes(), 0);

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let mut encode = |vals: &[i32]| -> VortexResult<_> {
        let data = PcoData::from_primitive_with_values_per_chunk(
            PrimitiveArray::from_iter(vals.iter().copied()).as_view(),
            3,
            200,
            100,
            &mut ctx,
        )?;
        Pco::try_new(dtype.clone(), data, Validity::NonNullable)
    };

    let chunk_a = vec![0_i32; 200];
    let chunk_b: Vec<i32> = (0..200_i32).map(|i| (i % 16) * 10_000 + (i / 16)).collect();
    let pco_a = encode(&chunk_a)?;
    let pco_b = encode(&chunk_b)?;
    assert_ne!(pco_a.chunk_metas_nbytes(), pco_b.chunk_metas_nbytes());

    let combined: Vec<i32> = chunk_a.into_iter().chain(chunk_b).collect();
    let multi = encode(&combined)?;
    assert_eq!(multi.chunk_metas.len(), 2);
    assert_eq!(
        multi.chunk_metas_nbytes(),
        (multi.chunk_metas[0].len() + multi.chunk_metas[1].len()) as u64
    );
    assert_eq!(
        multi.chunk_metas_nbytes(),
        pco_a.chunk_metas_nbytes() + pco_b.chunk_metas_nbytes()
    );
    assert!(multi.chunk_metas_nbytes() > 0);
    assert!(multi.chunk_metas_nbytes() < multi.as_array().nbytes());
    Ok(())
}
