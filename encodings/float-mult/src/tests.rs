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
use vortex_array::ProbeState;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::assert_nth_scalar;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_session::registry::ReadContext;

use crate::FloatMult;
use crate::FloatMultArraySlotsExt;
use crate::FloatMultMetadata;
use crate::estimate_float_mult_base;
use crate::estimate_float_mult_constant_base;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn serialize_and_decode(array: &ArrayRef) -> VortexResult<ArrayRef> {
    let dtype = array.dtype().clone();
    let len = array.len();
    let array_context = ArrayContext::empty();
    let serialized = array.serialize(&array_context, &SESSION, &SerializeOptions::default())?;
    let mut bytes = ByteBufferMut::empty();
    for buffer in serialized {
        bytes.extend_from_slice(buffer.as_ref());
    }
    SerializedArray::try_from(bytes.freeze())?.decode(
        &dtype,
        len,
        &ReadContext::new(array_context.to_ids()),
        &SESSION,
    )
}

#[test]
fn f64_bit_patterns_roundtrip() -> VortexResult<()> {
    let values = [
        f64::NEG_INFINITY,
        -1.5,
        -f64::MIN_POSITIVE / 2.0,
        -0.0,
        0.0,
        f64::MIN_POSITIVE / 2.0,
        1.5,
        1.234_567_89,
        f64::INFINITY,
        f64::from_bits(0x7ff8_0000_0000_1234),
        f64::from_bits(0xfff8_0000_0000_5678),
    ];
    let original = PrimitiveArray::from_iter(values);
    let encoded = FloatMult::from_primitive(original.as_view(), 0.01)?;
    let secondary = encoded
        .secondary()
        .vortex_expect("general FloatMult must contain adjustments")
        .clone()
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
    assert!(
        secondary
            .as_slice::<u64>()
            .iter()
            .any(|adjustment| *adjustment != 1_u64 << 63)
    );
    let decoded = encoded
        .into_array()
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
    assert_eq!(
        decoded
            .as_slice::<f64>()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn f32_bit_patterns_roundtrip() -> VortexResult<()> {
    let values = [
        f32::NEG_INFINITY,
        -1.5_f32,
        -f32::MIN_POSITIVE / 2.0,
        -0.0,
        0.0,
        f32::MIN_POSITIVE / 2.0,
        1.5,
        1.234_567_9,
        f32::INFINITY,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_5678),
    ];
    let original = PrimitiveArray::from_iter(values);
    let encoded = FloatMult::from_primitive(original.as_view(), 0.01)?;
    assert!(encoded.secondary().is_some());
    let decoded = encoded
        .into_array()
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
    assert_eq!(
        decoded
            .as_slice::<f32>()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[rstest]
#[case::div_53(53_u16)]
#[case::div_60(60_u16)]
#[case::div_3(3_u16)]
#[case::div_255(255_u16)]
fn exact_multiples_f32_and_f64_without_secondary(#[case] divisor: u16) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let f32_step = 1.0_f32 / f32::from(divisor);
    let f64_step = 1.0_f64 / f64::from(divisor);

    let f32_values: Vec<f32> = (-200..200).map(|k| k as f32 * f32_step).collect();
    let f32_original = PrimitiveArray::from_iter(f32_values);
    let f32_base = estimate_float_mult_constant_base(f32_original.as_view())
        .vortex_expect("should estimate exact f32 base");
    let f32_encoded =
        FloatMult::from_primitive_constant_secondary(f32_original.as_view(), f32_base)?
            .vortex_expect("exact f32 multiples should omit secondary");
    assert!(f32_encoded.secondary().is_none());
    assert_arrays_eq!(f32_encoded, f32_original, &mut ctx);
    let f32_roundtrip = serialize_and_decode(&f32_encoded.into_array())?;
    assert!(f32_roundtrip.as_::<FloatMult>().secondary().is_none());
    assert_arrays_eq!(f32_roundtrip, f32_original, &mut ctx);

    let f64_values: Vec<f64> = (-200..200).map(|k| f64::from(k) * f64_step).collect();
    let f64_original = PrimitiveArray::from_iter(f64_values);
    let f64_base = estimate_float_mult_constant_base(f64_original.as_view())
        .vortex_expect("should estimate exact f64 base");
    let f64_encoded =
        FloatMult::from_primitive_constant_secondary(f64_original.as_view(), f64_base)?
            .vortex_expect("exact f64 multiples should omit secondary");
    assert!(f64_encoded.secondary().is_none());
    assert_arrays_eq!(f64_encoded, f64_original, &mut ctx);
    let f64_roundtrip = serialize_and_decode(&f64_encoded.into_array())?;
    assert!(f64_roundtrip.as_::<FloatMult>().secondary().is_none());
    assert_arrays_eq!(f64_roundtrip, f64_original, &mut ctx);

    Ok(())
}

#[test]
fn nullable_slice_and_probe_scalar() -> VortexResult<()> {
    let original = PrimitiveArray::new(
        Buffer::from(vec![1.25_f32, 0.0, -0.0, 42.5, -10.0]),
        Validity::from_iter([true, false, true, true, false]),
    );
    let mut ctx = SESSION.create_execution_ctx();

    // With secondary child.
    let encoded = FloatMult::from_primitive(original.as_view(), 0.25)?;
    assert!(encoded.secondary().is_some());
    assert_arrays_eq!(encoded, original, &mut ctx);
    assert_nth_scalar!(encoded, 0, 1.25_f32, &mut ctx);
    assert_nth_scalar!(encoded, 3, 42.5_f32, &mut ctx);
    assert!(encoded.execute_scalar(1, &mut ctx)?.is_null());

    // Direct ProbeState reuse across multiple indices.
    let mut probe = ProbeState::once(encoded.as_view());
    assert_eq!(
        FloatMult::probe_scalar(&mut probe, 0, &mut ctx)?,
        encoded.execute_scalar(0, &mut ctx)?
    );
    assert!(FloatMult::probe_scalar(&mut probe, 1, &mut ctx)?.is_null());
    assert_eq!(
        FloatMult::probe_scalar(&mut probe, 3, &mut ctx)?,
        encoded.execute_scalar(3, &mut ctx)?
    );

    let sliced = encoded.into_array().slice(1..4)?.optimize_ctx(&SESSION)?;
    assert!(sliced.is::<FloatMult>());
    assert_arrays_eq!(sliced, original.clone().into_array().slice(1..4)?, &mut ctx);

    // Without secondary child.
    let constant = FloatMult::from_primitive_constant_secondary(original.as_view(), 0.25)?
        .vortex_expect("exact multiples omit secondary");
    assert!(constant.secondary().is_none());
    assert_nth_scalar!(constant, 0, 1.25_f32, &mut ctx);
    assert_nth_scalar!(constant, 3, 42.5_f32, &mut ctx);
    assert!(constant.execute_scalar(4, &mut ctx)?.is_null());

    let sliced_const = constant.into_array().slice(1..4)?.optimize_ctx(&SESSION)?;
    assert!(sliced_const.is::<FloatMult>());
    assert!(sliced_const.as_::<FloatMult>().secondary().is_none());
    assert_arrays_eq!(sliced_const, original.into_array().slice(1..4)?, &mut ctx);
    Ok(())
}

#[test]
fn serialization_roundtrip_f64_with_secondary() -> VortexResult<()> {
    let original = PrimitiveArray::from_option_iter([
        Some(-10.25_f64),
        None,
        Some(-0.0),
        Some(42.25),
        Some(100.5),
    ]);
    let encoded = FloatMult::from_primitive(original.as_view(), 0.25)?.into_array();
    let decoded = serialize_and_decode(&encoded)?;
    assert!(decoded.is::<FloatMult>());
    assert!(decoded.as_::<FloatMult>().secondary().is_some());
    assert_arrays_eq!(decoded, original, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn estimates_decimal_and_binary_bases() {
    let decimals = PrimitiveArray::from_iter((0..1_000).map(|value| value as f64 * 0.01));
    assert_eq!(estimate_float_mult_base(decimals.as_view()), Some(0.01));

    let binary = PrimitiveArray::from_iter((0..1_000).map(|value| value as f64 * 0.125));
    assert_eq!(estimate_float_mult_base(binary.as_view()), Some(0.125));
}

#[cfg_attr(miri, ignore)]
#[test]
fn metadata_golden() {
    check_metadata(
        "float_mult.metadata",
        &FloatMultMetadata {
            base_bits: 0.25_f64.to_bits(),
            has_secondary: true,
        }
        .encode_to_vec(),
    );
}

#[rstest]
#[case::without_secondary(false)]
#[case::with_secondary(true)]
fn deserialize_ignores_trailing_extra_children(#[case] has_secondary: bool) -> VortexResult<()> {
    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let base = 0.25_f64;
    let original = PrimitiveArray::from_iter([0.0_f64, 0.25, 0.5]);
    let encoded = if has_secondary {
        FloatMult::from_primitive(original.as_view(), base)?
    } else {
        FloatMult::from_primitive_constant_secondary(original.as_view(), base)?
            .vortex_expect("exact multiples omit secondary")
    };
    let metadata = FloatMultMetadata {
        base_bits: base.to_bits(),
        has_secondary,
    }
    .encode_to_vec();

    // In-memory children assert the requested dtype, so reading this trailing `i32` child would
    // panic if the deserializer did not ignore it.
    let mut children = vec![encoded.primary().clone()];
    if let Some(secondary) = encoded.secondary() {
        children.push(secondary.clone());
    }
    children.push(buffer![7i32, 8, 9].into_array());

    let parts =
        ArrayDeserialization::new(VTable::id(&FloatMult), &dtype, 3, &metadata, &[], &children);
    let decoded = FloatMult.deserialize(parts, &SESSION)?;
    assert_eq!(
        decoded.as_::<FloatMult>().secondary().is_some(),
        has_secondary
    );
    assert_arrays_eq!(decoded, original, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn deserialize_rejects_wrong_serialized_id() {
    static OTHER_ID: CachedId = CachedId::new("vortex.other");
    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let metadata = FloatMultMetadata {
        base_bits: 1.0_f64.to_bits(),
        has_secondary: false,
    }
    .encode_to_vec();
    let children = vec![buffer![0u64, 1, 2].into_array()];
    let parts = ArrayDeserialization::new(*OTHER_ID, &dtype, 3, &metadata, &[], &children);
    let err = FloatMult
        .deserialize(parts, &SESSION)
        .expect_err("wrong serialized ID must fail");
    assert!(err.to_string().contains("serialized ID"), "{err}");
}

#[test]
fn deserialize_rejects_non_empty_buffers() {
    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let metadata = FloatMultMetadata {
        base_bits: 1.0_f64.to_bits(),
        has_secondary: false,
    }
    .encode_to_vec();
    let buffers = [BufferHandle::new_host(ByteBuffer::copy_from([1u8]))];
    let children = vec![buffer![0u64, 1, 2].into_array()];
    let parts = ArrayDeserialization::new(
        VTable::id(&FloatMult),
        &dtype,
        3,
        &metadata,
        &buffers,
        &children,
    );
    let err = FloatMult
        .deserialize(parts, &SESSION)
        .expect_err("non-empty buffers must fail");
    assert!(err.to_string().contains("no buffers"), "{err}");
}

#[rstest]
#[case::non_primitive_dtype(
    DType::Utf8(Nullability::NonNullable),
    FloatMultMetadata { base_bits: 1.0_f64.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u64, 1, 2].into_array()],
    "Cannot convert DType",
)]
#[case::unsupported_ptype_i32(
    DType::Primitive(PType::I32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: 1.0_f64.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "FloatMult requires f32 or f64",
)]
#[case::unsupported_ptype_f16(
    DType::Primitive(PType::F16, Nullability::NonNullable),
    FloatMultMetadata { base_bits: 1.0_f64.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "FloatMult requires f32 or f64",
)]
#[case::f32_base_bits_exceeds_u32(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: u64::from(u32::MAX) + 1, has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "base_bits must fit in u32",
)]
#[case::f32_zero_base(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: u64::from(0.0_f32.to_bits()), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f32_neg_zero_base(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: u64::from((-0.0_f32).to_bits()), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f32_inf_base(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: u64::from(f32::INFINITY.to_bits()), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f32_nan_base(
    DType::Primitive(PType::F32, Nullability::NonNullable),
    FloatMultMetadata { base_bits: u64::from(f32::NAN.to_bits()), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u32, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f64_zero_base(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    FloatMultMetadata { base_bits: 0.0_f64.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u64, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f64_neg_inf_base(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    FloatMultMetadata { base_bits: f64::NEG_INFINITY.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u64, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::f64_nan_base(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    FloatMultMetadata { base_bits: f64::NAN.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![buffer![0u64, 1, 2].into_array()],
    "finite and nonzero",
)]
#[case::missing_primary_child(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    FloatMultMetadata { base_bits: 1.0_f64.to_bits(), has_secondary: false }.encode_to_vec(),
    vec![],
    "at least 1 children, got 0",
)]
#[case::missing_secondary_child(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    FloatMultMetadata { base_bits: 1.0_f64.to_bits(), has_secondary: true }.encode_to_vec(),
    vec![buffer![0u64, 1, 2].into_array()],
    "at least 2 children, got 1",
)]
#[case::corrupt_protobuf_metadata(
    DType::Primitive(PType::F64, Nullability::NonNullable),
    vec![0xff, 0xff, 0xff],
    vec![buffer![0u64, 1, 2].into_array()],
    "failed to decode Protobuf message",
)]
fn deserialize_rejects_invalid_payload(
    #[case] dtype: DType,
    #[case] metadata: Vec<u8>,
    #[case] children: Vec<ArrayRef>,
    #[case] expected_error: &str,
) {
    let parts =
        ArrayDeserialization::new(VTable::id(&FloatMult), &dtype, 3, &metadata, &[], &children);
    let result = FloatMult.deserialize(parts, &SESSION);
    assert!(
        result
            .as_ref()
            .is_err_and(|err| err.to_string().contains(expected_error)),
        "expected error containing {expected_error:?}, got {result:?}"
    );
}
