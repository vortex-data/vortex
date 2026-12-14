// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Focused corner-case tests for nested scalar structures (`List`, `FixedSizeList`, `Struct`).
//!
//! General nested construction, equality, ordering, casting, and proto roundtrips are covered by
//! `scalar::tests::hegel`.

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::hash::DefaultHasher;
    use std::hash::Hash;
    use std::hash::Hasher;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::half::f16;
    use crate::scalar::DecimalValue;
    use crate::scalar::PValue;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;

    #[test]
    fn test_list_cast_element_overflow_error() {
        let list = Scalar::new(
            DType::List(
                Arc::from(DType::Primitive(PType::U16, Nullability::Nullable)),
                Nullability::Nullable,
            ),
            Some(ScalarValue::Tuple(vec![
                Some(ScalarValue::Primitive(PValue::U16(100))),
                Some(ScalarValue::Primitive(PValue::U16(256))),
            ])),
        );
        let target = DType::List(
            Arc::from(DType::Primitive(PType::U8, Nullability::Nullable)),
            Nullability::Nullable,
        );
        let err = list.cast(&target).unwrap_err();
        assert!(
            err.to_string().contains("Cannot cast 256u16 to u8"),
            "{err}"
        );
    }

    #[test]
    fn test_list_cast_incompatible_element_types() {
        let int_list = Scalar::list(
            Arc::from(DType::Primitive(PType::I32, Nullability::NonNullable)),
            vec![Scalar::primitive(1i32, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
        let target = DType::List(
            Arc::from(DType::Utf8(Nullability::NonNullable)),
            Nullability::NonNullable,
        );
        assert!(int_list.cast(&target).is_err());
    }

    #[test]
    fn test_fixed_size_list_size_zero_and_empty_cast() -> VortexResult<()> {
        let elem = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let empty_fsl =
            Scalar::fixed_size_list(Arc::clone(&elem), vec![], Nullability::NonNullable);
        assert!(matches!(empty_fsl.dtype(), DType::FixedSizeList(_, 0, _)));
        assert!(empty_fsl.as_list().is_empty());
        assert!(!empty_fsl.as_list().is_null());
        assert_eq!(empty_fsl.approx_nbytes(), 0);

        let as_list = empty_fsl.cast(&DType::List(Arc::clone(&elem), Nullability::NonNullable))?;
        assert!(as_list.as_list().is_empty());

        let target_fsl = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I64, Nullability::NonNullable)),
            0,
            Nullability::NonNullable,
        );
        assert_eq!(as_list.cast(&target_fsl)?.dtype(), &target_fsl);
        Ok(())
    }

    #[test]
    fn test_fixed_size_list_size_mismatch_errors() {
        let elem = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let list = Scalar::list(
            Arc::clone(&elem),
            vec![
                Scalar::primitive(1i32, Nullability::NonNullable),
                Scalar::primitive(2i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );

        let larger = DType::FixedSizeList(Arc::clone(&elem), 3, Nullability::NonNullable);
        let err = list.cast(&larger).unwrap_err();
        assert!(
            err.to_string()
                .contains("tried to cast to a `FixedSizeList[3]` but had 2 elements"),
            "{err}"
        );

        let smaller = DType::FixedSizeList(elem, 1, Nullability::NonNullable);
        assert!(list.cast(&smaller).is_err());
    }

    #[test]
    fn test_fixed_size_list_display() {
        let fixed_list = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            vec![
                Scalar::primitive(100i32, Nullability::NonNullable),
                Scalar::primitive(200i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );

        let display_str = format!("{}", fixed_list.as_list());
        assert!(display_str.contains("fixed_size<2>"));
        assert!(display_str.contains("100"));
        assert!(display_str.contains("200"));
    }

    #[test]
    fn test_nested_fixed_size_list_nbytes() {
        let i32_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let inner = Scalar::fixed_size_list(
            Arc::clone(&i32_dtype),
            vec![
                Scalar::primitive(1i32, Nullability::NonNullable),
                Scalar::primitive(2i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );
        let outer = Scalar::fixed_size_list(
            Arc::new(DType::FixedSizeList(i32_dtype, 2, Nullability::NonNullable)),
            vec![inner.clone(), inner],
            Nullability::NonNullable,
        );
        assert_eq!(outer.approx_nbytes(), 16);

        let string_list = Scalar::fixed_size_list(
            Arc::new(DType::Utf8(Nullability::NonNullable)),
            vec![
                Scalar::utf8("ab", Nullability::NonNullable),
                Scalar::utf8("cde", Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );
        assert_eq!(string_list.approx_nbytes(), 5);
    }

    #[test]
    fn test_scalar_hash_ignores_nested_nullability() {
        let hash_of = |s: &Scalar| {
            let mut h = DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };

        let list_nullable = Scalar::list(
            DType::Primitive(PType::I32, Nullability::Nullable),
            vec![Scalar::primitive(42i32, Nullability::Nullable)],
            Nullability::NonNullable,
        );
        let list_nonnull = Scalar::list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::primitive(42i32, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
        assert_eq!(list_nullable, list_nonnull);
        assert_eq!(hash_of(&list_nullable), hash_of(&list_nonnull));

        let struct_nullable = Scalar::struct_(
            DType::struct_(
                [("v", DType::Primitive(PType::I32, Nullability::Nullable))],
                Nullability::NonNullable,
            ),
            vec![Scalar::primitive(42i32, Nullability::Nullable)],
        );
        let struct_nonnull = Scalar::struct_(
            DType::struct_(
                [("v", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            ),
            vec![Scalar::primitive(42i32, Nullability::NonNullable)],
        );
        assert_eq!(struct_nullable, struct_nonnull);
        assert_eq!(hash_of(&struct_nullable), hash_of(&struct_nonnull));
    }

    #[rstest]
    #[case::decimal(
        Scalar::decimal(
            DecimalValue::I32(100),
            DecimalDType::new(5, 2),
            Nullability::NonNullable,
        ),
        Scalar::decimal(
            DecimalValue::I32(200),
            DecimalDType::new(5, 2),
            Nullability::NonNullable,
        )
    )]
    #[case::f16(
        Scalar::primitive(f16::from_f32(-1.5), Nullability::NonNullable),
        Scalar::primitive(f16::from_f32(2.5), Nullability::NonNullable),
    )]
    #[case::f32(
        Scalar::primitive(-1.5f32, Nullability::NonNullable),
        Scalar::primitive(2.5f32, Nullability::NonNullable),
    )]
    #[case::f64(
        Scalar::primitive(1.5f64, Nullability::NonNullable),
        Scalar::primitive(f64::NAN, Nullability::NonNullable)
    )]
    #[case::list(
        Scalar::list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::from(1i32), Scalar::from(2i32)],
            Nullability::NonNullable,
        ),
        Scalar::list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::from(1i32), Scalar::from(3i32)],
            Nullability::NonNullable,
        ),
    )]
    #[case::fixed_size_list(
        Scalar::fixed_size_list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::from(1i32), Scalar::from(2i32)],
            Nullability::NonNullable,
        ),
        Scalar::fixed_size_list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::from(1i32), Scalar::from(3i32)],
            Nullability::NonNullable,
        ),
    )]
    #[case::struct_(
        Scalar::struct_(
            DType::struct_(
                [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            ),
            vec![Scalar::from(1i32)],
        ),
        Scalar::struct_(
            DType::struct_(
                [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            ),
            vec![Scalar::from(2i32)],
        ),
    )]
    fn test_scalar_ordering_direction(#[case] smaller: Scalar, #[case] larger: Scalar) {
        assert_ne!(smaller, larger);
        assert_eq!(smaller.partial_cmp(&larger), Some(Ordering::Less));
        assert_eq!(larger.partial_cmp(&smaller), Some(Ordering::Greater));
    }
}
