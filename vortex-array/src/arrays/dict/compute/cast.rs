// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use super::Dict;
use super::DictArray;
use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_is_infallible_for_values;

impl CastReduce for Dict {
    fn cast(array: ArrayView<'_, Dict>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        // Casting unused entries must not introduce errors that a cast over the rows would skip.
        if !array.has_all_values_referenced()
            && !cast_is_infallible_for_values(array.dtype(), dtype)
        {
            return Ok(None);
        }

        // Do not push a fallible non-nullable cast onto nullable codes: values-side `take`
        // shortcuts (such as `Constant` or all-true/all-false `Bool`) inspect `codes.validity()`
        // without executing the lazy cast and would silently swallow null-to-non-null errors.
        if !dtype.is_nullable() && !array.codes().validity()?.definitely_no_nulls() {
            return Ok(None);
        }

        // An unused null entry must not make a cast to a non-nullable dtype fail.
        if !dtype.is_nullable() && !array.values().validity()?.definitely_no_nulls() {
            return Ok(None);
        }

        // Cast the dictionary values to the target type
        let casted_values = array.values().cast(dtype.clone())?;

        // If the codes are nullable (with `Validity::AllValid`) and we are casting to a
        // non-nullable dtype, strip nullability from codes as well.
        let casted_codes = if array.codes().dtype().is_nullable() && !dtype.is_nullable() {
            array
                .codes()
                .cast(array.codes().dtype().with_nullability(dtype.nullability()))?
        } else {
            array.codes().clone()
        };

        // SAFETY: casting does not alter invariants of the codes
        Ok(Some(
            unsafe {
                DictArray::new_unchecked(casted_codes, casted_values)
                    .set_all_values_referenced(array.has_all_values_referenced())
            }
            .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::Constant;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::builders::dict::dict_encode;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_cast_dict_to_wider_type() {
        let ctx = &mut SESSION.create_execution_ctx();
        let values = buffer![1i32, 2, 3, 2, 1].into_array();
        let dict = dict_encode(&values, ctx).unwrap();

        let casted = dict
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::I64, Nullability::NonNullable)
        );

        assert_arrays_eq!(casted, PrimitiveArray::from_iter([1i64, 2, 3, 2, 1]), ctx);
    }

    #[test]
    fn test_cast_dict_nullable() {
        let values =
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(10), None]);
        let dict = dict_encode(&values.into_array(), &mut SESSION.create_execution_ctx()).unwrap();

        let casted = dict
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::Nullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::I64, Nullability::Nullable)
        );
        assert_arrays_eq!(
            casted,
            PrimitiveArray::from_option_iter([Some(10i64), None, Some(20), Some(10), None]),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_cast_dict_allvalid_to_nonnullable_and_back() {
        let ctx = &mut SESSION.create_execution_ctx();
        // Create an AllValid dict array (no nulls)
        let values = buffer![10i32, 20, 30, 40].into_array();
        let dict = dict_encode(&values, ctx).unwrap();

        // Verify initial state - codes should be NonNullable, values should be NonNullable
        assert_eq!(dict.codes().dtype().nullability(), Nullability::NonNullable);
        assert_eq!(
            dict.values().dtype().nullability(),
            Nullability::NonNullable
        );

        // Cast to NonNullable (should be identity since already NonNullable)
        let non_nullable = dict
            .into_array()
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))
            .unwrap()
            .optimize_ctx(&SESSION)
            .unwrap();
        assert_eq!(
            non_nullable.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );

        // Check that codes and values are still NonNullable
        let non_nullable_dict = non_nullable.as_::<Dict>();
        assert_eq!(
            non_nullable_dict.codes().dtype().nullability(),
            Nullability::NonNullable
        );
        assert_eq!(
            non_nullable_dict.values().dtype().nullability(),
            Nullability::NonNullable
        );

        // Cast to Nullable
        let nullable = non_nullable
            .cast(DType::Primitive(PType::I32, Nullability::Nullable))
            .unwrap()
            .optimize_ctx(&SESSION)
            .unwrap();
        assert_eq!(
            nullable.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );

        // Check that both codes and values are now Nullable
        let nullable_dict = nullable.as_::<Dict>();
        assert_eq!(
            nullable_dict.codes().dtype().nullability(),
            Nullability::NonNullable
        );
        assert_eq!(
            nullable_dict.values().dtype().nullability(),
            Nullability::Nullable
        );

        // Cast back to NonNullable
        let back_to_non_nullable = nullable
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))
            .unwrap()
            .optimize_ctx(&SESSION)
            .unwrap();
        assert_eq!(
            back_to_non_nullable.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );

        let expected = PrimitiveArray::from_iter([10i32, 20, 30, 40]);
        assert_arrays_eq!(back_to_non_nullable, expected, ctx);
    }

    #[rstest]
    #[case(dict_encode(&buffer![1i32, 2, 3, 2, 1, 3].into_array(), &mut SESSION.create_execution_ctx()).unwrap().into_array())]
    #[case(dict_encode(&buffer![100u32, 200, 100, 300, 200].into_array(), &mut SESSION.create_execution_ctx()).unwrap().into_array())]
    #[case(dict_encode(&PrimitiveArray::from_option_iter([Some(1i32), None, Some(2), Some(1), None]).into_array(), &mut SESSION.create_execution_ctx()).unwrap().into_array())]
    #[case(dict_encode(&buffer![1.5f32, 2.5, 1.5, 3.5].into_array(), &mut SESSION.create_execution_ctx()).unwrap().into_array())]
    fn test_cast_dict_conformance(#[case] array: ArrayRef) {
        test_cast_conformance(&array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_dict_with_unreferenced_null_values_to_nonnullable() {
        let ctx = &mut SESSION.create_execution_ctx();
        // Create a dict with nullable values that have unreferenced null entries.
        // Values: [1.0, null, 3.0] (index 1 is null but no code points to it)
        // Codes: [0, 2, 0] (only reference indices 0 and 2, never 1)
        let values = PrimitiveArray::new(
            buffer![1.0f64, 0.0f64, 3.0f64],
            Validity::from(BitBuffer::from(vec![true, false, true])),
        )
        .into_array();
        let codes = buffer![0u32, 2, 0].into_array();
        let dict = DictArray::try_new(codes, values).unwrap();

        // The dict is Nullable (because values are nullable), but all codes point to valid values.
        assert_eq!(
            dict.dtype(),
            &DType::Primitive(PType::F64, Nullability::Nullable)
        );

        // Casting to NonNullable should succeed since all logical values are non-null.
        let result = dict
            .into_array()
            .cast(DType::Primitive(PType::F64, Nullability::NonNullable));
        assert!(
            result.is_ok(),
            "cast to NonNullable should succeed for dict with only unreferenced null values"
        );
        let casted = result.unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::F64, Nullability::NonNullable)
        );
        assert_arrays_eq!(casted, PrimitiveArray::from_iter([1.0f64, 3.0, 1.0]), ctx);
    }

    /// Slicing keeps the whole dictionary, so the value `1000` stays in `values` although no
    /// remaining row references it. The cast must only consider the rows: `[1, 1, 1]` fits in i8.
    #[test]
    fn test_cast_dict_after_slice_ignores_unreferenced_values() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let dict = dict_encode(&buffer![1000i64, 1, 1, 1].into_array(), ctx)?;
        let rows = dict.into_array().slice(1..4)?.optimize_ctx(&SESSION)?;

        let casted = rows
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(ctx)?;

        assert_arrays_eq!(casted, PrimitiveArray::from_iter([1i8, 1, 1]), ctx);
        Ok(())
    }

    #[test]
    fn test_cast_dict_with_unreferenced_values_preserves_nullability_rewrite() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            buffer![1u8, 1, 1].into_array(),
            buffer![1000i64, 1].into_array(),
        )?
        .into_array();

        let nullable = dict
            .cast(DType::Primitive(PType::I64, Nullability::Nullable))?
            .optimize_ctx(&SESSION)?;
        assert!(nullable.is::<Dict>());
        let non_nullable = nullable
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;
        assert!(non_nullable.is::<Dict>());

        assert_arrays_eq!(non_nullable, PrimitiveArray::from_iter([1i64, 1, 1]), ctx);
        Ok(())
    }

    #[test]
    fn null_check_on_cast_evaluates_only_referenced_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = buffer![300i32, 5].into_array();
        let target = DType::Primitive(PType::I8, Nullability::NonNullable);
        let valid = DictArray::try_new(buffer![1u8, 1].into_array(), values.clone())?
            .into_array()
            .cast(target.clone())?
            .is_not_null()?;
        assert_arrays_eq!(valid, BoolArray::from_iter([true, true]), &mut ctx);

        let invalid = DictArray::try_new(buffer![0u8, 1].into_array(), values)?
            .into_array()
            .cast(target)?
            .is_not_null()?;
        assert!(invalid.execute::<BoolArray>(&mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn test_cast_dict_rejects_referenced_out_of_range_value() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let dict = dict_encode(&buffer![1000i64, 1, 1, 1].into_array(), ctx)?;
        let casted = dict
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;

        assert!(casted.is::<Dict>());
        let error = casted.execute::<Canonical>(ctx).unwrap_err();
        assert!(error.to_string().contains("values exceed target range"));
        Ok(())
    }

    #[test]
    fn test_cast_dict_nullable_codes_with_constant_values_to_nonnullable_fails() -> VortexResult<()>
    {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let ctx = &mut session.create_execution_ctx();
        let values = ConstantArray::new(42i32, 1).into_array();
        let target = DType::Primitive(PType::I32, Nullability::NonNullable);

        for (codes, expected_err) in [
            (
                PrimitiveArray::new(buffer![0u32], Validity::AllInvalid).into_array(),
                "Cannot cast AllInvalid to NonNullable",
            ),
            (
                PrimitiveArray::new(buffer![0u32, 0], Validity::from_iter([true, false]))
                    .into_array(),
                "Cannot cast array with invalid values to non-nullable type",
            ),
        ] {
            let dict = DictArray::try_new(codes, values.clone())?.into_array();
            let err = dict
                .cast(target.clone())?
                .optimize_ctx(&session)?
                .execute::<Canonical>(ctx)
                .unwrap_err();
            assert!(
                err.to_string().contains(expected_err),
                "unexpected error: {err}"
            );
        }

        let valid_codes = PrimitiveArray::new(buffer![0u32, 0], Validity::AllValid).into_array();
        let dict = DictArray::try_new(valid_codes, values)?.into_array();
        let casted = dict.cast(target)?.optimize_ctx(&session)?;
        assert!(casted.is::<Constant>());
        assert_arrays_eq!(casted, PrimitiveArray::from_iter([42i32, 42]), ctx);
        Ok(())
    }

    #[test]
    fn test_cast_dict_nullable_codes_with_bool_values_to_nonnullable_fails() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let ctx = &mut session.create_execution_ctx();
        let values = BoolArray::from_iter([false]).into_array();
        let target = DType::Bool(Nullability::NonNullable);

        for (codes, expected_err) in [
            (
                PrimitiveArray::new(buffer![0u64], Validity::AllInvalid).into_array(),
                "Cannot cast AllInvalid to NonNullable",
            ),
            (
                PrimitiveArray::new(buffer![0u64, 0], Validity::from_iter([true, false]))
                    .into_array(),
                "Cannot cast array with invalid values to non-nullable type",
            ),
        ] {
            let dict = DictArray::try_new(codes, values.clone())?.into_array();
            let err = dict
                .cast(target.clone())?
                .optimize_ctx(&session)?
                .execute::<Canonical>(ctx)
                .unwrap_err();
            assert!(
                err.to_string().contains(expected_err),
                "unexpected error: {err}"
            );
        }

        // Chained takes fold into a Dict with nullable codes over all-false Bool values.
        let chained = values
            .take(PrimitiveArray::new(buffer![0u64], Validity::AllInvalid).into_array())?
            .take(buffer![0u64].into_array())?
            .optimize_ctx(&session)?;
        let err = chained
            .cast(target.clone())?
            .optimize_ctx(&session)?
            .execute::<Canonical>(ctx)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Cannot cast AllInvalid to NonNullable"),
            "unexpected error: {err}"
        );

        let valid_codes = PrimitiveArray::new(buffer![0u64], Validity::AllValid).into_array();
        let dict = DictArray::try_new(valid_codes, values)?.into_array();
        let casted = dict.cast(target)?.optimize_ctx(&session)?;
        assert_eq!(
            casted.as_::<Dict>().codes().dtype().nullability(),
            Nullability::NonNullable
        );
        assert_arrays_eq!(casted, BoolArray::from_iter([false]), ctx);
        Ok(())
    }
}
