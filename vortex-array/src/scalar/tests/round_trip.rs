// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Focused tests for `From`/`TryFrom` conversions, `null_native`, and large-payload proto roundtrip.
//!
//! General `Scalar`/`ScalarValue` and protobuf roundtrips are covered by `scalar::tests::hegel`.

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::proto::scalar as pb;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;
    use crate::scalar::tests::SESSION;

    #[test]
    fn test_null_native_type_preservation() {
        let cases = [
            (
                Scalar::null_native::<i8>(),
                DType::Primitive(PType::I8, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<i16>(),
                DType::Primitive(PType::I16, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<i32>(),
                DType::Primitive(PType::I32, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<i64>(),
                DType::Primitive(PType::I64, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<u8>(),
                DType::Primitive(PType::U8, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<u16>(),
                DType::Primitive(PType::U16, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<u32>(),
                DType::Primitive(PType::U32, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<u64>(),
                DType::Primitive(PType::U64, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<f32>(),
                DType::Primitive(PType::F32, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<f64>(),
                DType::Primitive(PType::F64, Nullability::Nullable),
            ),
            (
                Scalar::null_native::<bool>(),
                DType::Bool(Nullability::Nullable),
            ),
            (
                Scalar::null_native::<String>(),
                DType::Utf8(Nullability::Nullable),
            ),
        ];

        for (scalar, expected_dtype) in cases {
            assert!(scalar.is_null());
            assert_eq!(scalar.dtype(), &expected_dtype);
        }
    }

    #[test]
    fn test_from_try_from_roundtrip() -> VortexResult<()> {
        assert_eq!(i32::try_from(&Scalar::from(42i32))?, 42);
        assert_eq!(u64::try_from(&Scalar::from(1_000_000u64))?, 1_000_000);
        assert_eq!(usize::try_from(&Scalar::from(12_345usize))?, 12_345);
        assert!(bool::try_from(&Scalar::from(true))?);
        assert_eq!(
            String::try_from(&Scalar::from("test string"))?,
            "test string"
        );
        assert_eq!(
            Option::<i32>::try_from(&Scalar::from(Some(42i32)))?,
            Some(42)
        );
        assert_eq!(Option::<i32>::try_from(&Scalar::from(None::<i32>))?, None);
        Ok(())
    }

    #[test]
    fn test_large_binary_protobuf_roundtrip() -> VortexResult<()> {
        let large_binary = vec![42u8; 10_000];
        let binary_scalar = Scalar::binary(large_binary.clone(), Nullability::NonNullable);
        let pb_binary = pb::Scalar::from(&binary_scalar);
        let round_tripped = Scalar::from_proto(&pb_binary, &SESSION)?;
        assert_eq!(round_tripped, binary_scalar);
        let extracted = ByteBuffer::try_from(&round_tripped)?;
        assert_eq!(extracted.as_slice(), &large_binary);
        Ok(())
    }

    #[test]
    fn test_conversion_errors() {
        let string_scalar = Scalar::utf8("not a number".to_string(), Nullability::NonNullable);
        assert!(i32::try_from(&string_scalar).is_err());
        assert!(Scalar::from(42i32).as_list_opt().is_none());
        assert!(Scalar::from(true).as_decimal_opt().is_none());
    }

    #[rstest]
    #[case::value(Scalar::fixed_size_binary(vec![9u8, 8, 7, 6], Nullability::Nullable))]
    #[case::null(Scalar::null(DType::FixedSizeBinary(4, Nullability::Nullable)))]
    fn fixed_size_binary_proto_round_trip(#[case] scalar: Scalar) -> VortexResult<()> {
        let pb = pb::Scalar::from(&scalar);
        let read_back = Scalar::from_proto(&pb, &SESSION)?;
        assert_eq!(read_back, scalar);
        assert_eq!(read_back.dtype(), scalar.dtype());
        Ok(())
    }

    /// Fixed-size binary values are only written as bytes, so a `StringValue` is rejected.
    #[test]
    fn fixed_size_binary_proto_rejects_string_value() {
        let value = pb::ScalarValue {
            kind: Some(pb::scalar_value::Kind::StringValue("abcd".to_string())),
        };
        let result = ScalarValue::from_proto(
            &value,
            &DType::FixedSizeBinary(4, Nullability::NonNullable),
            &SESSION,
        );
        assert!(result.is_err());
    }
}
