// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Focused nullability corner-case tests for [`Scalar`].
//!
//! General nested nullability, casting, equality, and ordering properties are covered by
//! `scalar::tests::hegel`.

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::extension::datetime::Date;
    use crate::extension::datetime::TimeUnit;
    use crate::extension::datetime::Timestamp;
    use crate::scalar::PValue;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;

    /// A zoned timestamp, so that `cast` converts no pair of the extension dtypes below. A date
    /// converts only to a timestamp without a time zone.
    fn utc_timestamp() -> ExtDTypeRef {
        Timestamp::new_with_tz(TimeUnit::Seconds, Some("UTC".into()), Nullability::Nullable)
            .erased()
    }

    #[test]
    fn null_cast_to_nullable_dtype() -> VortexResult<()> {
        let dtypes = [
            DType::Null,
            DType::Bool(Nullability::Nullable),
            DType::Primitive(PType::I32, Nullability::Nullable),
            DType::Extension(Date::new(TimeUnit::Days, Nullability::Nullable).erased()),
            DType::Extension(utc_timestamp()),
        ];

        for source_dtype in &dtypes {
            for target_dtype in &dtypes {
                let changes_type = *source_dtype != DType::Null && source_dtype != target_dtype;
                let involves_extension = source_dtype.is_extension() || target_dtype.is_extension();
                let result = Scalar::null(source_dtype.clone()).cast(target_dtype);

                if changes_type && involves_extension {
                    assert!(
                        result.is_err(),
                        "expected {source_dtype} -> {target_dtype} null cast to fail"
                    );
                } else {
                    let casted = result?;
                    assert_eq!(casted.dtype(), target_dtype);
                    assert!(casted.is_null());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_null_to_nonnull_errors() {
        let list_with_null = Scalar::new(
            DType::List(
                Arc::from(DType::Primitive(PType::U16, Nullability::Nullable)),
                Nullability::Nullable,
            ),
            Some(ScalarValue::Tuple(vec![
                Some(ScalarValue::Primitive(PValue::U16(6))),
                None,
            ])),
        );
        assert!(
            list_with_null
                .cast(&DType::List(
                    Arc::from(DType::Primitive(PType::U32, Nullability::NonNullable)),
                    Nullability::Nullable,
                ))
                .is_err()
        );

        let fsl_with_nulls = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
            vec![
                Scalar::primitive(1i32, Nullability::Nullable),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        assert!(
            fsl_with_nulls
                .cast(&DType::FixedSizeList(
                    Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
                    2,
                    Nullability::NonNullable,
                ))
                .is_err()
        );

        let null_fsl = Scalar::null(DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
            2,
            Nullability::Nullable,
        ));
        assert!(
            null_fsl
                .cast(&DType::FixedSizeList(
                    Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
                    2,
                    Nullability::NonNullable,
                ))
                .is_err()
        );
    }

    #[test]
    fn test_scalar_nbytes_with_nulls() {
        assert_eq!(
            Scalar::null(DType::Utf8(Nullability::Nullable)).approx_nbytes(),
            0
        );
        assert_eq!(
            Scalar::null(DType::Binary(Nullability::Nullable)).approx_nbytes(),
            0
        );

        let struct_with_null = Scalar::struct_(
            DType::struct_(
                [
                    ("a", DType::Primitive(PType::I32, Nullability::Nullable)),
                    ("b", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ],
                Nullability::NonNullable,
            ),
            vec![
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                Scalar::primitive(100i64, Nullability::NonNullable),
            ],
        );
        assert_eq!(struct_with_null.approx_nbytes(), 4 + 8);

        let list_with_null = Scalar::list(
            Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
            vec![
                Scalar::primitive(1i32, Nullability::Nullable),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                Scalar::primitive(3i32, Nullability::Nullable),
            ],
            Nullability::NonNullable,
        );
        assert_eq!(list_with_null.approx_nbytes(), 3 * 4);
    }

    #[test]
    fn test_null_container_distinct_from_container_of_nulls() {
        let elem = Arc::new(DType::Primitive(PType::I32, Nullability::Nullable));
        let null_list = Scalar::null(DType::FixedSizeList(
            Arc::clone(&elem),
            2,
            Nullability::Nullable,
        ));
        let null_list_diff_size = Scalar::null(DType::FixedSizeList(
            Arc::clone(&elem),
            3,
            Nullability::Nullable,
        ));
        let list_of_nulls = Scalar::fixed_size_list(
            elem,
            vec![
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::Nullable,
        );

        assert!(null_list.is_null());
        assert!(!null_list.is_valid());
        assert!(list_of_nulls.is_valid());
        assert_ne!(null_list, list_of_nulls);
        assert_ne!(null_list, null_list_diff_size);
    }

    #[test]
    fn test_default_values_with_nullable_nested() {
        let nullable_fsl = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            3,
            Nullability::Nullable,
        );
        let default_nullable = Scalar::default_value(&nullable_fsl);
        assert!(default_nullable.is_null());
        assert_eq!(default_nullable.dtype(), &nullable_fsl);

        let nonnull_fsl = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            2,
            Nullability::NonNullable,
        );
        let default_nonnull = Scalar::default_value(&nonnull_fsl);
        assert!(!default_nonnull.is_null());
        assert_eq!(default_nonnull.as_list().len(), 2);
        assert_eq!(
            default_nonnull
                .as_list()
                .element(0)
                .unwrap()
                .as_primitive()
                .typed_value::<i32>(),
            Some(0)
        );
    }
}
