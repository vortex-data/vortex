// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#![expect(clippy::cast_possible_truncation)]

use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::generate::primitive_arrays;
use vortex_array::assert_arrays_eq;
use vortex_array::assert_nth_scalar;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::Pco;
use crate::PcoArrayExt;
use crate::PcoData;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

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

const PCO_PTYPES: [PType; 9] = [
    PType::U16,
    PType::U32,
    PType::U64,
    PType::I16,
    PType::I32,
    PType::I64,
    PType::F16,
    PType::F32,
    PType::F64,
];

#[vortex_hegel::test(test_cases = 30, print_blob = true)]
fn test_pco_hegel_encoding_harness(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = tc.draw(primitive_arrays(&PCO_PTYPES, 200));
    let level = tc.draw(gs::integers::<usize>().max_value(3));
    let values_per_chunk = tc.draw(gs::sampled_from(&[0usize, 16, 33]));
    let values_per_page = tc.draw(gs::sampled_from(&[0usize, 8, 17]));
    let encoded = if values_per_chunk == 0 {
        Pco::from_primitive(prim.as_view(), level, values_per_page, &mut ctx)
            .vortex_expect("Pco::from_primitive")
            .into_array()
    } else {
        let validity = prim.validity().vortex_expect("prim validity");
        Pco::try_new(
            prim.dtype().clone(),
            PcoData::from_primitive_with_values_per_chunk(
                prim.as_view(),
                level,
                values_per_chunk,
                values_per_page,
                &mut ctx,
            )
            .vortex_expect("PcoData::from_primitive_with_values_per_chunk"),
            validity,
        )
        .vortex_expect("Pco::try_new")
        .into_array()
    };
    let canonical = prim.into_array();

    check_encoding_roundtrip_and_ops(
        &tc,
        &encoded,
        &canonical,
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
    .vortex_expect("Pco harness check");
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
