// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Focused corner-case tests for scalar casting (`f16` legacy bits, `bool -> primitive`,
//! extension storage guards, and `Union` nullability/schema rules).

#[cfg(test)]
mod tests {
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
    fn test_f16_legacy_bit_restrictions() -> VortexResult<()> {
        let err = Scalar::try_new(
            DType::Primitive(PType::F16, Nullability::NonNullable),
            Some(ScalarValue::Primitive(PValue::U64(u64::MAX))),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("f16 bit representation must fit in 16 bits"),
            "{err}"
        );

        let list_dtype = DType::list(
            DType::Primitive(PType::F16, Nullability::NonNullable),
            Nullability::NonNullable,
        );
        assert!(
            Scalar::try_new(
                list_dtype,
                Some(ScalarValue::Tuple(vec![Some(ScalarValue::Primitive(
                    PValue::U64(0x3c00)
                ))])),
            )
            .is_err()
        );

        let f16_value = f16::from_f32(0.42);
        let ext_dtype = DType::Extension(
            Apples::new(DType::Primitive(PType::F16, Nullability::NonNullable)).erased(),
        );
        assert!(
            Scalar::try_new(
                ext_dtype.clone(),
                Some(ScalarValue::Primitive(PValue::U64(u64::from(
                    f16_value.to_bits()
                )))),
            )
            .is_err()
        );
        let scalar = Scalar::try_new(
            ext_dtype,
            Some(ScalarValue::Primitive(PValue::F16(f16_value))),
        )?;
        assert_eq!(
            scalar
                .as_extension()
                .to_storage_scalar()
                .as_primitive()
                .pvalue(),
            Some(PValue::F16(f16_value))
        );

        let struct_ext = Apples::new(DType::Struct(
            StructFields::from_iter([
                (
                    "id",
                    FieldDType::from(DType::Primitive(PType::U32, Nullability::NonNullable)),
                ),
                (
                    "val",
                    FieldDType::from(DType::Primitive(PType::F16, Nullability::NonNullable)),
                ),
            ]),
            Nullability::NonNullable,
        ));
        let struct_scalar = Scalar::try_new(
            DType::Extension(struct_ext.erased()),
            Some(ScalarValue::Tuple(vec![
                Some(ScalarValue::Primitive(PValue::U32(123))),
                Some(ScalarValue::Primitive(PValue::F16(f16::from_f32(1.5)))),
            ])),
        )?;
        let fields: Vec<_> = struct_scalar
            .as_extension()
            .to_storage_scalar()
            .as_struct()
            .fields_iter()
            .vortex_expect("non null")
            .collect();
        assert_eq!(
            fields[1].as_primitive().pvalue(),
            Some(PValue::F16(f16::from_f32(1.5)))
        );
        Ok(())
    }

    #[test]
    fn union_nullability_casts() -> VortexResult<()> {
        let src = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
            vec![5, 9],
        )?;
        let dst = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::Nullable),
            ],
            vec![5, 9],
        )?;
        let dst_dtype = DType::Union(dst, Nullability::NonNullable);

        let unchanged = Scalar::union(
            src.clone(),
            5,
            Scalar::from(42_i32),
            Nullability::NonNullable,
        )?
        .cast(&dst_dtype)?;
        let changed = Scalar::union(
            src.clone(),
            9,
            Scalar::from("hello"),
            Nullability::NonNullable,
        )?
        .cast(&dst_dtype)?;
        let unchanged_child = unchanged.as_union().child().vortex_expect("present");
        assert_eq!(unchanged_child, Scalar::from(42_i32));
        assert_eq!(
            unchanged_child.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        let changed_child = changed.as_union().child().vortex_expect("present");
        assert_eq!(changed_child, Scalar::utf8("hello", Nullability::Nullable));
        assert_eq!(changed_child.dtype(), &DType::Utf8(Nullability::Nullable));

        // Outer nullability widening preserves selected child nullability and inner null.
        let nullable_outer = DType::Union(src.clone(), Nullability::Nullable);
        let widened = Scalar::union(src, 5, Scalar::from(42_i32), Nullability::NonNullable)?
            .cast(&nullable_outer)?;
        assert_eq!(widened.dtype(), &nullable_outer);
        assert_eq!(widened.as_union().type_id(), Some(5));

        let nullable_child = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let nonnull_child = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            vec![5],
        )?;
        let inner_null = Scalar::union(
            nullable_child.clone(),
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::NonNullable,
        )?;
        assert!(
            inner_null
                .cast(&DType::Union(
                    nonnull_child.clone(),
                    Nullability::NonNullable
                ))
                .is_err()
        );
        let widened_inner_null =
            inner_null.cast(&DType::Union(nullable_child.clone(), Nullability::Nullable))?;
        assert!(
            widened_inner_null
                .as_union()
                .child()
                .vortex_expect("present")
                .is_null()
        );

        // Recurses inside List.
        let list = Scalar::list(
            DType::Union(nonnull_child.clone(), Nullability::NonNullable),
            vec![Scalar::union(
                nonnull_child,
                5,
                Scalar::from(42_i32),
                Nullability::NonNullable,
            )?],
            Nullability::NonNullable,
        );
        let target_list = DType::List(
            Arc::new(DType::Union(nullable_child, Nullability::NonNullable)),
            Nullability::Nullable,
        );
        let cast_list = list.cast(&target_list)?;
        assert_eq!(cast_list.dtype(), &target_list);
        let cast_elem_child = cast_list
            .as_list()
            .element(0)
            .vortex_expect("elem")
            .as_union()
            .child()
            .vortex_expect("present");
        assert_eq!(
            cast_elem_child,
            Scalar::primitive(42_i32, Nullability::Nullable)
        );
        assert_eq!(
            cast_elem_child.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn union_cast_rejects_schema_changes() -> VortexResult<()> {
        let source = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let scalar = Scalar::union(
            source,
            5,
            Scalar::primitive(42_i32, Nullability::Nullable),
            Nullability::NonNullable,
        )?;

        for variants in [
            UnionVariants::try_new(
                ["integer"].into(),
                vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
                vec![5],
            )?,
            UnionVariants::try_new(
                ["int"].into(),
                vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
                vec![6],
            )?,
            UnionVariants::try_new(
                ["int"].into(),
                vec![DType::Primitive(PType::I64, Nullability::Nullable)],
                vec![5],
            )?,
        ] {
            assert!(
                scalar
                    .cast(&DType::Union(variants, Nullability::NonNullable))
                    .is_err()
            );
        }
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
        assert!(
            scalar
                .cast(&DType::FixedSizeBinary(2, Nullability::NonNullable))
                .is_err()
        );
        Ok(())
    }
}
