// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::StructCastMode;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_error::VortexResult;

use crate::Sparse;
use crate::SparseExt as _;

impl CastReduce for Sparse {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let casted_patches = array
            .patches()
            .map_values(|values| values.cast(dtype.clone()))?;

        let casted_fill = if array.patches().num_patches() == array.len() {
            // When every position is patched the fill scalar is unused and can be undefined.
            // We skip casting it entirely and substitute a default value for the target dtype.
            Scalar::default_value(dtype)
        } else {
            // A fill that cannot be cast fails the cast over the rows, so leave it to execution.
            match array
                .fill_scalar()
                .cast_with_mode(dtype, StructCastMode::ByName)
            {
                Ok(fill) => fill,
                Err(_) => return Ok(None),
            }
        };

        Ok(Some(
            Sparse::try_new_from_patches(casted_patches, casted_fill)?.into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::cast::test_cast_conformance;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::Sparse;
    use crate::SparseArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_cast_sparse_with_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let sparse = Sparse::try_new(
            buffer![1u64, 3, 5].into_array(),
            PrimitiveArray::from_option_iter([Some(42i32), Some(84), Some(126)]).into_array(),
            8,
            Scalar::null_native::<i32>(),
            &mut ctx,
        )
        .unwrap();

        let casted = sparse
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::Nullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::I64, Nullability::Nullable)
        );
    }

    #[rstest]
    #[case(Sparse::try_new(
        buffer![2u64, 5, 8].into_array(),
        buffer![100i32, 200, 300].into_array(),
        10,
        Scalar::from(0i32),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    #[case(Sparse::try_new(
        buffer![0u64, 4, 9].into_array(),
        buffer![1.5f32, 2.5, 3.5].into_array(),
        10,
        Scalar::from(0.0f32),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    #[case(Sparse::try_new(
        buffer![1u64, 3, 7].into_array(),
        PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)]).into_array(),
        10,
        Scalar::null_native::<i32>(),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    #[case(Sparse::try_new(
        buffer![5u64].into_array(),
        buffer![42u8].into_array(),
        10,
        Scalar::from(0u8),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    fn test_cast_sparse_conformance(#[case] array: SparseArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_sparse_null_fill_all_patched_to_non_nullable() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Regression test for https://github.com/vortex-data/vortex/issues/6932
        //
        // When all positions are patched the null fill is unused, so a cast to
        // non-nullable is valid.  Sparse::cast detects this case, substitutes a
        // zero fill, and keeps the result in the Sparse encoding.
        let sparse = Sparse::try_new(
            buffer![0u64, 1, 2, 3, 4].into_array(),
            // Nullable values to match the null (nullable) fill.
            PrimitiveArray::from_option_iter([Some(10u64), Some(20), Some(30), Some(40), Some(50)])
                .into_array(),
            5,
            Scalar::null_native::<u64>(),
            &mut ctx,
        )?;

        let casted = sparse
            .into_array()
            .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
            .assert_not_null()?;

        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::U64, Nullability::NonNullable)
        );

        let expected = PrimitiveArray::from_iter([10u64, 20, 30, 40, 50]);
        assert_arrays_eq!(casted, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_optimize_cast_sparse_null_fill_to_non_nullable_fails_on_execute()
    -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let sparse = Sparse::try_new(
            buffer![0u64].into_array(),
            PrimitiveArray::from_option_iter([Some(1u64)]).into_array(),
            2,
            Scalar::null_native::<u64>(),
            &mut ctx,
        )?;

        let casted = sparse
            .into_array()
            .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
            .assert_not_null()?
            .optimize_ctx(&*SESSION)?;

        assert!(casted.execute::<Canonical>(&mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn test_cast_bool_sparse_to_f64() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let sparse = Sparse::try_new(
            buffer![1u64, 3].into_array(),
            BoolArray::from_iter([false, false]).into_array(),
            5,
            Scalar::bool(true, Nullability::NonNullable),
            &mut ctx,
        )?;

        let casted = sparse
            .into_array()
            .cast(DType::Primitive(PType::F64, Nullability::NonNullable))?;

        let expected = PrimitiveArray::from_iter([1.0f64, 0.0, 1.0, 0.0, 1.0]);
        assert_arrays_eq!(casted, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_fill_null_sparse_with_null_fill() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Regression test for https://github.com/vortex-data/vortex/issues/6932
        // fill_null on a sparse array with null fill triggers an internal cast to
        // non-nullable, which must not panic.
        let sparse = Sparse::try_new(
            buffer![1u64, 3].into_array(),
            // Nullable values to match the null (nullable) fill.
            PrimitiveArray::from_option_iter([Some(10u64), Some(20)]).into_array(),
            5,
            Scalar::null_native::<u64>(),
            &mut ctx,
        )?;

        let filled = sparse.into_array().fill_null(Scalar::from(0u64))?;

        assert_eq!(
            filled.dtype(),
            &DType::Primitive(PType::U64, Nullability::NonNullable)
        );
        Ok(())
    }

    #[test]
    fn test_cast_sparse_struct_null_fill_added_nullable_field() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let src_dtype = DType::struct_(
            [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
            Nullability::Nullable,
        );
        let patches = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::from_iter([10_i32, 20]).into_array()],
            2,
            Validity::AllValid,
        )?;
        let sparse = Sparse::try_new(
            buffer![1u64, 3].into_array(),
            patches.into_array(),
            4,
            Scalar::null(src_dtype),
            &mut ctx,
        )?;

        let target_dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::Nullable,
        );
        let casted = sparse.into_array().cast(target_dtype)?;
        let expected = StructArray::try_new(
            FieldNames::from(["a", "b"]),
            vec![
                PrimitiveArray::from_iter([0_i64, 10, 0, 20]).into_array(),
                PrimitiveArray::from_option_iter([None::<i32>, None, None, None]).into_array(),
            ],
            4,
            Validity::from_iter([false, true, false, true]),
        )?;
        assert_arrays_eq!(casted, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_cast_sparse_struct_non_null_fill_reordered_fields() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let src_dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let patches = StructArray::try_new(
            FieldNames::from(["a", "b"]),
            vec![
                PrimitiveArray::from_iter([10_i32]).into_array(),
                PrimitiveArray::from_iter([20_i32]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )?;
        let fill = Scalar::struct_(src_dtype, [Scalar::from(1_i32), Scalar::from(2_i32)]);
        let sparse = Sparse::try_new(
            buffer![1u64].into_array(),
            patches.into_array(),
            3,
            fill,
            &mut ctx,
        )?;

        let target_dtype = DType::struct_(
            [
                ("b", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("a", DType::Primitive(PType::I64, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let casted = sparse.into_array().cast(target_dtype)?;
        let expected = StructArray::try_new(
            FieldNames::from(["b", "a"]),
            vec![
                PrimitiveArray::from_iter([2_i64, 20, 2]).into_array(),
                PrimitiveArray::from_iter([1_i64, 10, 1]).into_array(),
            ],
            3,
            Validity::NonNullable,
        )?;
        assert_arrays_eq!(casted, expected, &mut ctx);
        Ok(())
    }
}
