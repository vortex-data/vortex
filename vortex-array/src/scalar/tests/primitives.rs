// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests for scalar utility methods (`default_value`, `zero_value`, `is_zero`, `approx_nbytes`,
//! `From` conversions, and union identity/ordering semantics).

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hash;
    use std::hash::Hasher;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::NativeDecimalType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype;
    use crate::scalar::DecimalScalar;
    use crate::scalar::DecimalValue;
    use crate::scalar::PValue;
    use crate::scalar::PrimitiveScalar;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;

    fn union_variants(
        int_nullability: Nullability,
        utf8_nullability: Nullability,
    ) -> VortexResult<UnionVariants> {
        UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, int_nullability),
                DType::Utf8(utf8_nullability),
            ],
            vec![5, 9],
        )
    }

    fn scalar_hash(scalar: &Scalar) -> u64 {
        let mut hasher = DefaultHasher::new();
        scalar.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn default_value_for_complex_dtype() {
        let struct_dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                (
                    "b",
                    DType::list(
                        DType::Primitive(PType::I8, Nullability::Nullable),
                        Nullability::NonNullable,
                    ),
                ),
                ("c", DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );

        let scalar = Scalar::default_value(&struct_dtype);
        assert_eq!(scalar.dtype(), &struct_dtype);
        let s = scalar.as_struct();
        assert_eq!(
            s.field("a").unwrap().as_primitive().pvalue(),
            Some(PValue::I32(0))
        );
        assert!(s.field("b").unwrap().as_list().is_empty());
        assert!(s.field("c").unwrap().is_null());
    }

    #[test]
    fn union_default_zero_and_is_zero() -> VortexResult<()> {
        let nullable = DType::Union(
            union_variants(Nullability::Nullable, Nullability::NonNullable)?,
            Nullability::Nullable,
        );
        let default_nullable = Scalar::default_value(&nullable);
        assert!(default_nullable.is_null());
        assert_eq!(default_nullable.is_zero(), None);

        let non_nullable = DType::Union(
            union_variants(Nullability::Nullable, Nullability::NonNullable)?,
            Nullability::NonNullable,
        );
        let default_nonnull = Scalar::default_value(&non_nullable);
        assert!(!default_nonnull.is_null());
        assert_eq!(default_nonnull.as_union().type_id(), Some(5));
        assert!(
            default_nonnull
                .as_union()
                .child()
                .is_some_and(|c| c.is_null())
        );
        assert_eq!(default_nonnull.is_zero(), None);

        let zero = Scalar::zero_value(&nullable);
        assert!(!zero.is_null());
        assert_eq!(zero.as_union().type_id(), Some(5));
        assert_eq!(
            zero.as_union().child(),
            Some(Scalar::primitive(0_i32, Nullability::Nullable))
        );
        assert_eq!(zero.is_zero(), Some(true));

        let variants = union_variants(Nullability::NonNullable, Nullability::NonNullable)?;
        let first_nonzero = Scalar::union(
            variants.clone(),
            5,
            Scalar::from(1_i32),
            Nullability::NonNullable,
        )?;
        let second_zero = Scalar::union(variants, 9, Scalar::from(""), Nullability::NonNullable)?;
        assert_eq!(first_nonzero.is_zero(), Some(false));
        assert_eq!(second_zero.is_zero(), Some(false));

        let null_first = UnionVariants::try_new(
            ["null", "int"].into(),
            vec![
                DType::Null,
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
            vec![5, 9],
        )?;
        let null_first_dtype = DType::Union(null_first.clone(), Nullability::NonNullable);
        assert_eq!(ScalarValue::try_zero_value(&null_first_dtype), None);
        let null_first_scalar = Scalar::union(
            null_first,
            5,
            Scalar::null(DType::Null),
            Nullability::NonNullable,
        )?;
        assert_eq!(null_first_scalar.is_zero(), None);
        Ok(())
    }

    #[test]
    fn test_scalar_nbytes() -> VortexResult<()> {
        assert_eq!(Scalar::null(DType::Null).approx_nbytes(), 0);
        assert_eq!(
            Scalar::bool(true, Nullability::NonNullable).approx_nbytes(),
            1
        );
        assert_eq!(
            Scalar::primitive(42u8, Nullability::NonNullable).approx_nbytes(),
            1
        );
        assert_eq!(
            Scalar::primitive(1000u16, Nullability::NonNullable).approx_nbytes(),
            2
        );
        assert_eq!(
            Scalar::primitive(100_000u32, Nullability::NonNullable).approx_nbytes(),
            4
        );
        assert_eq!(
            Scalar::primitive(10_000_000_000u64, Nullability::NonNullable).approx_nbytes(),
            8
        );
        assert_eq!(
            Scalar::primitive(3.5f32, Nullability::NonNullable).approx_nbytes(),
            4
        );
        assert_eq!(
            Scalar::primitive(3.5f64, Nullability::NonNullable).approx_nbytes(),
            8
        );
        assert_eq!(
            Scalar::utf8("hello", Nullability::NonNullable).approx_nbytes(),
            5
        );
        assert_eq!(
            Scalar::utf8("", Nullability::NonNullable).approx_nbytes(),
            0
        );
        assert_eq!(
            Scalar::binary(
                ByteBuffer::from(vec![1u8, 2, 3, 4]),
                Nullability::NonNullable
            )
            .approx_nbytes(),
            4
        );

        let struct_scalar = Scalar::struct_(
            DType::struct_(
                [
                    ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                    ("b", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ],
                Nullability::NonNullable,
            ),
            vec![
                Scalar::primitive(42i32, Nullability::NonNullable),
                Scalar::primitive(100i64, Nullability::NonNullable),
            ],
        );
        assert_eq!(struct_scalar.approx_nbytes(), 12);

        let list_scalar = Scalar::list(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            vec![
                Scalar::primitive(1i32, Nullability::NonNullable),
                Scalar::primitive(2i32, Nullability::NonNullable),
                Scalar::primitive(3i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );
        assert_eq!(list_scalar.approx_nbytes(), 12);

        let ext_dtype = extension_dtype(
            vec![],
            DType::Primitive(PType::I32, Nullability::NonNullable),
        )?;
        let ext_scalar = Scalar::extension_ref(
            ext_dtype,
            Scalar::primitive(42i32, Nullability::NonNullable),
        );
        assert_eq!(ext_scalar.approx_nbytes(), 4);

        let variants = union_variants(Nullability::Nullable, Nullability::NonNullable)?;
        let union_scalar = Scalar::union(
            variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::Nullable),
            Nullability::Nullable,
        )?;
        assert_eq!(
            union_scalar.approx_nbytes(),
            size_of::<u8>() + size_of::<i32>()
        );
        let inner_null = Scalar::union(
            variants.clone(),
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::Nullable,
        )?;
        assert_eq!(
            inner_null.approx_nbytes(),
            size_of::<u8>() + size_of::<i32>()
        );
        assert_eq!(
            Scalar::null(DType::Union(variants, Nullability::Nullable)).approx_nbytes(),
            0
        );
        Ok(())
    }

    #[test]
    fn test_decimal_nbytes() {
        for (precision, expected) in [
            (10, 16),
            (i128::MAX_PRECISION, 16),
            (i128::MAX_PRECISION + 1, 32),
            (50, 32),
        ] {
            let s = Scalar::decimal(
                DecimalValue::I128(12345),
                DecimalDType::new(precision, 2),
                Nullability::NonNullable,
            );
            assert_eq!(s.approx_nbytes(), expected);
            let null_s = Scalar::null(DType::Decimal(
                DecimalDType::new(precision, 2),
                Nullability::Nullable,
            ));
            assert_eq!(null_s.approx_nbytes(), expected);
        }
    }

    #[test]
    fn test_scalar_conversions_and_parts() -> VortexResult<()> {
        let (dtype, value) = Scalar::primitive(42i32, Nullability::NonNullable).into_parts();
        assert_eq!(
            dtype,
            DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(value, Some(ScalarValue::Primitive(PValue::I32(42))));
        assert_eq!(
            Scalar::primitive(42i32, Nullability::NonNullable).into_value(),
            Some(ScalarValue::Primitive(PValue::I32(42)))
        );

        let pscalar =
            PrimitiveScalar::try_new(&dtype, Some(&ScalarValue::Primitive(PValue::I32(42))))?;
        assert_eq!(
            Scalar::from(pscalar).as_primitive().typed_value::<i32>(),
            Some(42)
        );

        let dec_dtype = DType::Decimal(DecimalDType::new(10, 2), Nullability::NonNullable);
        let dscalar = DecimalScalar::try_new(
            &dec_dtype,
            Some(&ScalarValue::Decimal(DecimalValue::I32(12345))),
        )?;
        assert_eq!(
            Scalar::from(dscalar).as_decimal().decimal_value(),
            Some(DecimalValue::I32(12345))
        );

        assert_eq!(
            Vec::<u16>::try_from(&Scalar::from(vec![1u16, 2, 3]))?,
            vec![1, 2, 3]
        );
        assert_eq!(
            Vec::<i32>::try_from(&Scalar::from(vec![10i32, 20, 30]))?,
            vec![10, 20, 30]
        );
        assert_eq!(
            Vec::<f64>::try_from(&Scalar::from(vec![1.1f64, 2.2, 3.3]))?,
            vec![1.1, 2.2, 3.3]
        );
        assert_eq!(
            Vec::<String>::try_from(&Scalar::from(vec![
                "hello".to_string(),
                "world".to_string()
            ]))?,
            vec!["hello", "world"]
        );

        assert_eq!(Scalar::from(42i32).partial_cmp(&Scalar::from(true)), None);
        Ok(())
    }

    #[test]
    fn test_union_identity_nullability_and_ordering() -> VortexResult<()> {
        let lhs_variants = union_variants(Nullability::Nullable, Nullability::NonNullable)?;
        let rhs_variants = union_variants(Nullability::NonNullable, Nullability::Nullable)?;
        let lhs = Scalar::union(
            lhs_variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::Nullable),
            Nullability::Nullable,
        )?;
        let rhs = Scalar::union(
            rhs_variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::NonNullable),
            Nullability::NonNullable,
        )?;
        assert_eq!(lhs, rhs);
        assert_eq!(scalar_hash(&lhs), scalar_hash(&rhs));
        assert_eq!(
            Scalar::null(DType::Union(lhs_variants, Nullability::Nullable)),
            Scalar::null(DType::Union(rhs_variants, Nullability::Nullable))
        );

        // Distinct type IDs with identical child values are not equal or orderable.
        let dup_variants = UnionVariants::try_new(
            ["left", "right"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
            vec![3, 8],
        )?;
        let left = Scalar::union(
            dup_variants.clone(),
            3,
            Scalar::from(10_i32),
            Nullability::NonNullable,
        )?;
        let left_hi = Scalar::union(
            dup_variants.clone(),
            3,
            Scalar::from(20_i32),
            Nullability::NonNullable,
        )?;
        let right = Scalar::union(
            dup_variants,
            8,
            Scalar::from(10_i32),
            Nullability::NonNullable,
        )?;
        assert_ne!(left, right);
        assert_eq!(left.partial_cmp(&right), None);
        assert_eq!(left.partial_cmp(&left_hi), Some(Ordering::Less));

        // Selected null children preserve their type ID and differ from outer null.
        let nullable_variants = union_variants(Nullability::Nullable, Nullability::Nullable)?;
        let int_null = Scalar::union(
            nullable_variants.clone(),
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::NonNullable,
        )?;
        let str_null = Scalar::union(
            nullable_variants.clone(),
            9,
            Scalar::null(DType::Utf8(Nullability::Nullable)),
            Nullability::NonNullable,
        )?;
        let outer_null = Scalar::null(DType::Union(nullable_variants, Nullability::Nullable));
        assert_ne!(int_null, str_null);
        assert_eq!(int_null.partial_cmp(&str_null), None);
        assert_ne!(int_null, outer_null);
        Ok(())
    }

    #[test]
    fn fixed_size_binary_constructor_infers_width() {
        let scalar = Scalar::fixed_size_binary(vec![1u8, 2, 3], Nullability::Nullable);
        assert_eq!(
            scalar.dtype(),
            &DType::FixedSizeBinary(3, Nullability::Nullable)
        );
        assert_eq!(
            scalar.as_binary().value().map(ByteBuffer::as_slice),
            Some([1u8, 2, 3].as_slice())
        );
    }

    #[rstest]
    #[case::too_short(vec![1u8, 2])]
    #[case::too_long(vec![1u8, 2, 3, 4])]
    fn fixed_size_binary_rejects_wrong_length(#[case] bytes: Vec<u8>) {
        let result = Scalar::try_new(
            DType::FixedSizeBinary(3, Nullability::NonNullable),
            Some(ScalarValue::Binary(bytes.into())),
        );
        assert!(result.is_err());
    }

    #[test]
    fn fixed_size_binary_rejects_non_binary_value() {
        let result = Scalar::try_new(
            DType::FixedSizeBinary(1, Nullability::NonNullable),
            Some(ScalarValue::Bool(true)),
        );
        assert!(result.is_err());
    }

    #[test]
    fn fixed_size_binary_zero_and_default_are_zeroed_bytes() {
        let zero = Scalar::zero_value(&DType::FixedSizeBinary(4, Nullability::NonNullable));
        assert_eq!(
            zero,
            Scalar::fixed_size_binary(vec![0u8; 4], Nullability::NonNullable)
        );
        assert_eq!(zero.is_zero(), Some(true));

        let default = Scalar::default_value(&DType::FixedSizeBinary(4, Nullability::NonNullable));
        assert_eq!(default, zero);

        assert!(
            Scalar::default_value(
                &DType::FixedSizeBinary(4, Nullability::NonNullable).as_nullable()
            )
            .is_null()
        );
    }

    #[test]
    fn fixed_size_binary_is_zero_requires_every_byte_zero() {
        let scalar = Scalar::fixed_size_binary(vec![0u8, 0, 1], Nullability::NonNullable);
        assert_eq!(scalar.is_zero(), Some(false));
        assert_eq!(
            Scalar::fixed_size_binary(Vec::<u8>::new(), Nullability::NonNullable).is_zero(),
            Some(true)
        );
    }

    #[test]
    fn fixed_size_binary_approx_nbytes_is_width() {
        assert_eq!(
            Scalar::fixed_size_binary(vec![7u8; 16], Nullability::NonNullable).approx_nbytes(),
            16
        );
        assert_eq!(
            Scalar::null(DType::FixedSizeBinary(16, Nullability::Nullable)).approx_nbytes(),
            16
        );
    }

    #[test]
    fn fixed_size_binary_display() {
        let scalar = Scalar::fixed_size_binary(vec![0x0au8, 0xff], Nullability::NonNullable);
        assert_eq!(
            scalar.to_string(),
            Scalar::binary(vec![0x0au8, 0xff], Nullability::NonNullable).to_string()
        );
        assert_eq!(
            Scalar::null(DType::FixedSizeBinary(2, Nullability::Nullable)).to_string(),
            "null"
        );
    }

    #[test]
    fn fixed_size_binary_ordering_is_bytewise() {
        let a = Scalar::fixed_size_binary(vec![1u8, 2], Nullability::NonNullable);
        let b = Scalar::fixed_size_binary(vec![1u8, 3], Nullability::NonNullable);
        assert_eq!(a.partial_cmp(&b), Some(Ordering::Less));
        assert_eq!(
            a.partial_cmp(&Scalar::fixed_size_binary(
                vec![1u8, 2, 3],
                Nullability::NonNullable
            )),
            None
        );
        assert_eq!(
            a.partial_cmp(&Scalar::binary(vec![1u8, 2], Nullability::NonNullable)),
            None
        );
    }
}
