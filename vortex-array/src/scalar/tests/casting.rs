// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests for type casting and coercion between different scalar types.

#[cfg(test)]
mod tests {
    use std::f32;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::FieldDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtDType;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ExtVTable;
    use crate::dtype::half::f16;
    use crate::scalar::PValue;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;

    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct Apples;

    impl ExtVTable for Apples {
        // The metadata is the storage dtype, so the tests can wrap any storage dtype. It is the
        // nullable form of that dtype, because the extension dtype applies the top-level
        // nullability.
        type Metadata = DType;
        type StoredMetadata = ();
        type NativeValue<'a> = &'a str;

        #[expect(clippy::disallowed_methods, reason = "test-only id")]
        fn id(&self) -> ExtId {
            ExtId::new("apples")
        }

        fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
            Ok(vec![])
        }

        fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
            Ok(())
        }

        fn metadata_from_storage(
            &self,
            _stored_metadata: Self::StoredMetadata,
            storage_dtype: &DType,
        ) -> VortexResult<Self::Metadata> {
            Ok(storage_dtype.as_nullable())
        }

        fn storage_dtype(metadata: &Self::Metadata) -> DType {
            metadata.clone()
        }

        fn unpack_native<'a>(
            _ext_dtype: &'a ExtDType<Self>,
            _storage_value: &'a ScalarValue,
        ) -> VortexResult<Self::NativeValue<'a>> {
            Ok("")
        }
    }

    impl Apples {
        /// An `Apples` dtype with the supplied storage, reconstructed through the read path.
        fn new(storage_dtype: DType) -> ExtDType<Apples> {
            ExtDType::try_from_storage((), storage_dtype)
                .vortex_expect("Apples accepts every storage dtype")
        }
    }

    #[test]
    fn cast_to_from_extension_types() -> VortexResult<()> {
        let apples = Apples::new(DType::Primitive(PType::U16, Nullability::NonNullable));
        let storage_dtype = apples.storage_dtype().clone();
        let storage_scalar = Scalar::from(1000u16);
        let ext_scalar = Scalar::extension_ref(apples.erased(), storage_scalar.clone());
        let ext_dtype = ext_scalar.dtype();
        let nullable_ext_dtype = ext_dtype.as_nullable();

        for target in [ext_dtype, &nullable_ext_dtype] {
            let actual = ext_scalar.cast(target)?;
            assert_eq!(actual.dtype(), target);
            assert_eq!(actual.value(), ext_scalar.value());
            assert!(storage_scalar.cast(target).is_err());
        }

        assert!(ext_scalar.cast(&storage_dtype).is_err());
        assert!(ext_scalar.cast(&storage_dtype.as_nullable()).is_err());
        let apples_u8 = Apples::new(DType::Primitive(PType::U8, Nullability::NonNullable));
        assert!(
            storage_scalar
                .cast(&DType::Extension(apples_u8.erased()))
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn test_struct_field_values() {
        let f16_value = f16::from_f32(0.42);
        let f32_value = f32::consts::PI;

        let struct_dtype = DType::Struct(
            StructFields::from_iter([
                (
                    "a",
                    FieldDType::from(DType::Primitive(PType::U32, Nullability::NonNullable)),
                ),
                (
                    "b",
                    FieldDType::from(DType::Primitive(PType::F16, Nullability::NonNullable)),
                ),
                (
                    "c",
                    FieldDType::from(DType::Primitive(PType::F32, Nullability::NonNullable)),
                ),
            ]),
            Nullability::NonNullable,
        );

        let field_values = vec![
            Some(ScalarValue::Primitive(PValue::U32(42))),
            Some(ScalarValue::Primitive(PValue::F16(f16_value))),
            Some(ScalarValue::Primitive(PValue::F32(f32_value))),
        ];

        let scalar = Scalar::new(struct_dtype, Some(ScalarValue::Tuple(field_values)));

        let struct_scalar = scalar.as_struct();
        let fields: Vec<_> = (0..3)
            .map(|i| struct_scalar.field_by_idx(i).unwrap())
            .collect();

        // Check first field (no coercion needed)
        assert_eq!(fields[0].as_primitive().pvalue().unwrap(), PValue::U32(42));

        assert_eq!(
            fields[1].as_primitive().pvalue().unwrap(),
            PValue::F16(f16_value)
        );

        // Check third field (no coercion needed)
        assert_eq!(
            fields[2].as_primitive().pvalue().unwrap(),
            PValue::F32(f32_value)
        );
    }

    #[rstest]
    #[case::u8(PType::U8)]
    #[case::i32(PType::I32)]
    #[case::u64(PType::U64)]
    #[case::f16(PType::F16)]
    #[case::f64(PType::F64)]
    fn cast_bool_to_primitive(#[case] ptype: PType) -> VortexResult<()> {
        let target = DType::Primitive(ptype, Nullability::Nullable);
        for (value, expected) in [(true, 1u8), (false, 0)] {
            assert_eq!(
                Scalar::bool(value, Nullability::NonNullable).cast(&target)?,
                Scalar::primitive(expected, Nullability::NonNullable).cast(&target)?
            );
        }
        assert_eq!(
            Scalar::null(DType::Bool(Nullability::Nullable)).cast(&target)?,
            Scalar::null(target)
        );
        Ok(())
    }

    #[test]
    fn test_fake_coercion_for_matching_type() {
        // Test that when types already match, no coercion happens.
        let i32_value = 42i32;
        let scalar = Scalar::new(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            Some(ScalarValue::Primitive(PValue::I32(i32_value))),
        );

        assert_eq!(
            scalar.as_primitive().pvalue().unwrap(),
            PValue::I32(i32_value)
        );
    }

    #[test]
    fn test_list_element_values() {
        let f16_value1 = f16::from_f32(1.0);
        let f16_value2 = f16::from_f32(2.0);

        let list_dtype = DType::List(
            Arc::new(DType::Primitive(PType::F16, Nullability::NonNullable)),
            Nullability::NonNullable,
        );

        let elements = vec![
            Some(ScalarValue::Primitive(PValue::F16(f16_value1))),
            Some(ScalarValue::Primitive(PValue::F16(f16_value2))),
        ];

        let scalar = Scalar::new(list_dtype, Some(ScalarValue::Tuple(elements)));

        let list_scalar = scalar.as_list();
        let elements = list_scalar.elements().unwrap();

        for (i, expected) in [f16_value1, f16_value2].iter().enumerate() {
            assert_eq!(
                elements[i].as_primitive().pvalue().unwrap(),
                PValue::F16(*expected)
            );
        }
    }

    #[rstest]
    #[case::zero(0x0000)]
    #[case::negative_zero(0x8000)]
    #[case::one(0x3c00)]
    #[case::nan(0x7e00)]
    fn test_f16_construction_normalizes_legacy_bits(#[case] bits: u16) -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F16, Nullability::NonNullable);
        let value = ScalarValue::Primitive(PValue::U64(u64::from(bits)));
        let expected = ScalarValue::Primitive(PValue::F16(f16::from_bits(bits)));
        let scalar = Scalar::try_new(dtype.clone(), Some(value.clone()))?;

        assert_eq!(scalar.value(), Some(&expected));
        assert!(Scalar::validate(&dtype, Some(&value)).is_err());

        Ok(())
    }

    #[test]
    fn test_f16_construction_rejects_bit_overflow() {
        let error = Scalar::try_new(
            DType::Primitive(PType::F16, Nullability::NonNullable),
            Some(ScalarValue::Primitive(PValue::U64(u64::MAX))),
        )
        .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("f16 bit representation must fit in 16 bits")
        );
    }

    #[test]
    fn test_nested_f16_requires_canonical_values() {
        let dtype = DType::list(
            DType::Primitive(PType::F16, Nullability::NonNullable),
            Nullability::NonNullable,
        );
        let value = ScalarValue::Tuple(vec![Some(ScalarValue::Primitive(PValue::U64(0x3c00)))]);

        assert!(Scalar::try_new(dtype, Some(value)).is_err());
    }

    #[test]
    fn test_extension_dtype_requires_canonical_storage() -> VortexResult<()> {
        let ext_dtype = Apples::new(DType::Primitive(PType::F16, Nullability::NonNullable));

        let f16_value = f16::from_f32(0.42);
        let dtype = DType::Extension(ext_dtype.erased());
        assert!(
            Scalar::try_new(
                dtype.clone(),
                Some(ScalarValue::Primitive(PValue::U64(u64::from(
                    f16_value.to_bits()
                )))),
            )
            .is_err()
        );

        let scalar = Scalar::try_new(dtype, Some(ScalarValue::Primitive(PValue::F16(f16_value))))?;

        assert_eq!(
            scalar
                .as_extension()
                .to_storage_scalar()
                .as_primitive()
                .pvalue()
                .unwrap(),
            PValue::F16(f16_value)
        );

        Ok(())
    }

    #[test]
    fn test_extension_dtype_nested_struct_values() -> VortexResult<()> {
        let struct_dtype = DType::Struct(
            StructFields::from_iter([
                (
                    "id",
                    FieldDType::from(DType::Primitive(PType::U32, Nullability::NonNullable)),
                ),
                (
                    "value",
                    FieldDType::from(DType::Primitive(PType::F16, Nullability::NonNullable)),
                ),
            ]),
            Nullability::NonNullable,
        );
        let ext_dtype = Apples::new(struct_dtype);

        let f16_value = f16::from_f32(1.5);
        let field_values = vec![
            Some(ScalarValue::Primitive(PValue::U32(123))),
            Some(ScalarValue::Primitive(PValue::F16(f16_value))),
        ];

        let scalar = Scalar::try_new(
            DType::Extension(ext_dtype.erased()),
            Some(ScalarValue::Tuple(field_values)),
        )?;

        let fields = scalar
            .as_extension()
            .to_storage_scalar()
            .as_struct()
            .fields_iter()
            .vortex_expect("non null")
            .collect::<Vec<_>>();
        assert_eq!(fields[0].as_primitive().pvalue().unwrap(), PValue::U32(123));
        assert_eq!(
            fields[1].as_primitive().pvalue().unwrap(),
            PValue::F16(f16_value)
        );

        Ok(())
    }

    #[test]
    fn union_casts_apply_inner_nullability() -> VortexResult<()> {
        let source_variants = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
            vec![5, 9],
        )?;

        let target_variants = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::Nullable),
            ],
            vec![5, 9],
        )?;
        let target_dtype = DType::Union(target_variants, Nullability::NonNullable);

        let unchanged_child = Scalar::union(
            source_variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::NonNullable),
            Nullability::NonNullable,
        )?;
        let changed_child = Scalar::union(
            source_variants,
            9,
            Scalar::utf8("hello", Nullability::NonNullable),
            Nullability::NonNullable,
        )?;

        let unchanged_child = unchanged_child.cast(&target_dtype)?;
        let changed_child = changed_child.cast(&target_dtype)?;

        assert_eq!(unchanged_child.dtype(), &target_dtype);
        assert_eq!(
            unchanged_child
                .as_union()
                .child()
                .map(|scalar| scalar.dtype().clone()),
            Some(DType::Primitive(PType::I32, Nullability::NonNullable))
        );
        assert_eq!(changed_child.dtype(), &target_dtype);
        assert_eq!(
            changed_child
                .as_union()
                .child()
                .map(|scalar| scalar.dtype().clone()),
            Some(DType::Utf8(Nullability::Nullable))
        );

        assert_eq!(
            unchanged_child.as_union().child(),
            Some(Scalar::primitive(42i32, Nullability::NonNullable))
        );
        assert_eq!(
            changed_child.as_union().child(),
            Some(Scalar::utf8("hello", Nullability::Nullable))
        );
        Ok(())
    }

    #[test]
    fn union_cast_rejects_null_for_non_nullable_child() -> VortexResult<()> {
        let source_variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let target_variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            vec![5],
        )?;
        let scalar = Scalar::union(
            source_variants,
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::NonNullable,
        )?;

        assert!(
            scalar
                .cast(&DType::Union(target_variants, Nullability::NonNullable))
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn union_cast_widens_outer_nullability_with_selected_inner_null() -> VortexResult<()> {
        let variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let scalar = Scalar::union(
            variants.clone(),
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::NonNullable,
        )?;
        let target_dtype = DType::Union(variants, Nullability::Nullable);

        let cast = scalar.cast(&target_dtype)?;
        let selected_child = cast
            .as_union()
            .child()
            .vortex_expect("present union must have a selected child");

        assert_eq!(cast.dtype(), &target_dtype);
        assert!(selected_child.is_null());
        assert_eq!(
            selected_child.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );

        Ok(())
    }

    #[test]
    fn union_nullability_cast_recurses_inside_list() -> VortexResult<()> {
        let source_variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            vec![5],
        )?;
        let source_union_dtype = DType::Union(source_variants.clone(), Nullability::NonNullable);
        let scalar = Scalar::list(
            source_union_dtype,
            vec![Scalar::union(
                source_variants,
                5,
                Scalar::primitive(42_i32, Nullability::NonNullable),
                Nullability::NonNullable,
            )?],
            Nullability::NonNullable,
        );

        let target_variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let target_union_dtype = DType::Union(target_variants, Nullability::NonNullable);
        let target_dtype = DType::List(Arc::new(target_union_dtype.clone()), Nullability::Nullable);

        let cast = scalar.cast(&target_dtype)?;
        let union = cast
            .as_list()
            .element(0)
            .vortex_expect("list must contain its union child");

        assert_eq!(cast.dtype(), &target_dtype);
        assert_eq!(union.dtype(), &target_union_dtype);
        assert_eq!(
            union.as_union().child(),
            Some(Scalar::primitive(42_i32, Nullability::Nullable))
        );

        Ok(())
    }

    #[test]
    fn union_cast_rejects_schema_changes() -> VortexResult<()> {
        let source_variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let scalar = Scalar::union(
            source_variants,
            5,
            Scalar::primitive(42_i32, Nullability::Nullable),
            Nullability::NonNullable,
        )?;

        let changed_name = UnionVariants::try_new(
            ["integer"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            vec![5],
        )?;
        let changed_type_id = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            vec![6],
        )?;
        let changed_dtype = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I64, Nullability::Nullable)],
            vec![5],
        )?;

        for variants in [changed_name, changed_type_id, changed_dtype] {
            assert!(
                scalar
                    .cast(&DType::Union(variants, Nullability::NonNullable))
                    .is_err()
            );
        }

        Ok(())
    }

    #[test]
    fn cast_changes_only_outer_union_nullability() -> VortexResult<()> {
        let variants = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
            vec![5, 9],
        )?;
        let scalar = Scalar::union(
            variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::NonNullable),
            Nullability::NonNullable,
        )?;

        let expected = DType::Union(variants, Nullability::Nullable);
        let nullable = scalar.cast(&expected)?;

        assert_eq!(nullable.dtype(), &expected);
        assert!(nullable.dtype().is_nullable());
        assert_eq!(nullable.as_union().type_id(), Some(5));
        assert_eq!(
            nullable
                .as_union()
                .child()
                .map(|scalar| scalar.dtype().clone()),
            Some(DType::Primitive(PType::I32, Nullability::NonNullable))
        );

        assert_eq!(
            nullable.as_union().child(),
            Some(Scalar::primitive(42i32, Nullability::NonNullable))
        );
        Ok(())
    }

    #[test]
    fn fixed_size_binary_cast_to_binary() -> VortexResult<()> {
        let scalar = Scalar::fixed_size_binary(vec![1u8, 2, 3], Nullability::NonNullable);
        let cast = scalar.cast(&DType::Binary(Nullability::Nullable))?;
        assert_eq!(cast, Scalar::binary(vec![1u8, 2, 3], Nullability::Nullable));
        Ok(())
    }

    #[test]
    fn fixed_size_binary_cast_from_binary_with_matching_length() -> VortexResult<()> {
        let scalar = Scalar::binary(vec![1u8, 2, 3], Nullability::NonNullable);
        let cast = scalar.cast(&DType::FixedSizeBinary(3, Nullability::NonNullable))?;
        assert_eq!(
            cast,
            Scalar::fixed_size_binary(vec![1u8, 2, 3], Nullability::NonNullable)
        );
        Ok(())
    }

    #[rstest]
    #[case::binary_wrong_length(Scalar::binary(vec![1u8, 2], Nullability::NonNullable), DType::FixedSizeBinary(3, Nullability::NonNullable))]
    #[case::other_width(Scalar::fixed_size_binary(vec![1u8, 2], Nullability::NonNullable), DType::FixedSizeBinary(3, Nullability::NonNullable))]
    #[case::utf8(
        Scalar::fixed_size_binary(vec![b'a'], Nullability::NonNullable),
        DType::Utf8(Nullability::NonNullable)
    )]
    fn fixed_size_binary_cast_rejects(#[case] scalar: Scalar, #[case] target: DType) {
        assert!(scalar.cast(&target).is_err());
    }

    #[test]
    fn fixed_size_binary_cast_null() -> VortexResult<()> {
        let scalar = Scalar::null(DType::FixedSizeBinary(2, Nullability::Nullable));
        assert!(
            scalar
                .cast(&DType::Binary(Nullability::Nullable))?
                .is_null()
        );
        let cast = scalar.cast(&DType::FixedSizeBinary(2, Nullability::NonNullable))?;
        assert!(cast.is_null());
        assert!(cast.assert_not_null().is_err());
        Ok(())
    }
}
