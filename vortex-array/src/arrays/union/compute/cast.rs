// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Outer-nullability casts for canonical sparse [`Union`] arrays.
//!
//! Only casts that keep [`UnionVariants`](crate::dtype::UnionVariants) identical are supported;
//! variant-changing and non-union casts return `Ok(None)`.

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::PrimitiveArray;
use crate::arrays::Union;
use crate::arrays::UnionArray;
use crate::arrays::union::UnionArrayExt;
use crate::arrays::union::UnionArraySlotsExt;
use crate::arrays::union::union_type_ids_dtype;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;

impl CastReduce for Union {
    fn cast(array: ArrayView<'_, Union>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let DType::Union(target_variants, target_nullability) = dtype else {
            return Ok(None);
        };
        if target_variants != array.variants() {
            return Ok(None);
        }

        if !target_nullability.is_nullable()
            && array
                .type_ids()
                .validity()?
                .trivially_cast_nullability(*target_nullability, array.len())?
                .is_none()
        {
            return Ok(None);
        }

        let new_type_ids = array
            .type_ids()
            .cast(union_type_ids_dtype(*target_nullability))?;
        UnionArray::try_new(
            new_type_ids,
            target_variants.clone(),
            array.iter_children().cloned(),
        )
        .map(UnionArray::into_array)
        .map(Some)
    }
}

impl CastKernel for Union {
    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        matches!(
            (source, target),
            (DType::Union(src, _), DType::Union(dst, _)) if src == dst
        )
    }

    fn cast(
        array: ArrayView<'_, Union>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let DType::Union(target_variants, target_nullability) = dtype else {
            return Ok(None);
        };
        if target_variants != array.variants() {
            return Ok(None);
        }

        // Execute `type_ids` so narrowing casts with outer nulls fail immediately even under
        // shallow canonical execution, while leaving all variant children untouched.
        let new_type_ids = array
            .type_ids()
            .cast(union_type_ids_dtype(*target_nullability))?
            .execute::<PrimitiveArray>(ctx)?
            .into_array();

        UnionArray::try_new(
            new_type_ids,
            target_variants.clone(),
            array.iter_children().cloned(),
        )
        .map(UnionArray::into_array)
        .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::RecursiveCanonical;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::arrays::Union;
    use crate::arrays::UnionArray;
    use crate::arrays::union::UnionArrayExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::cast::CastKernel;
    use crate::scalar_fn::builtin::cast::CastReduce;
    use crate::test_harness::ExpectedOutcome;
    use crate::test_harness::assert_execution_paths;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn variants() -> VortexResult<UnionVariants> {
        UnionVariants::try_new(
            ["number", "flag"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Bool(Nullability::NonNullable),
            ],
            vec![5, 9],
        )
    }

    fn nullable_child_variants() -> VortexResult<UnionVariants> {
        UnionVariants::try_new(
            ["number", "optional"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Primitive(PType::I64, Nullability::Nullable),
            ],
            vec![5, 9],
        )
    }

    fn non_nullable_union() -> VortexResult<UnionArray> {
        UnionArray::try_new(
            buffer![5u8, 9, 5].into_array(),
            variants()?,
            vec![
                buffer![10i32, 0, 30].into_array(),
                BoolArray::from_iter([false, true, false]).into_array(),
            ],
        )
    }

    #[test]
    fn test_cast_widens_non_nullable_to_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = variants()?;
        let input = non_nullable_union()?.into_array();
        let target = DType::Union(variants.clone(), Nullability::Nullable);
        let expected = UnionArray::try_new(
            PrimitiveArray::new(buffer![5u8, 9, 5], Validity::AllValid).into_array(),
            variants,
            vec![
                buffer![10i32, 0, 30].into_array(),
                BoolArray::from_iter([false, true, false]).into_array(),
            ],
        )?
        .into_array();

        let reduced = input.cast(target.clone())?.optimize_ctx(&SESSION)?;
        assert!(
            reduced.is::<Union>(),
            "widening cast should reduce directly to Union, got {}",
            reduced.encoding_id()
        );
        let reduced_union = reduced.as_::<Union>();
        assert_eq!(
            reduced_union.child_by_name("number")?.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(
            reduced_union.child_by_name("flag")?.dtype(),
            &DType::Bool(Nullability::NonNullable)
        );

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].cast(target.clone()),
            ExpectedOutcome::Array(expected),
            &mut ctx,
        );
        Ok(())
    }

    #[rstest]
    #[case::all_valid(Validity::AllValid, true)]
    #[case::array_all_true(
        Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
        false
    )]
    fn test_cast_narrows_all_valid_nullable_preserving_inner_nulls(
        #[case] type_ids_validity: Validity,
        #[case] reduces_statically: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = nullable_child_variants()?;
        // Row 1 is a present outer union row whose selected variant child is an inner null.
        let input = UnionArray::try_new(
            PrimitiveArray::new(buffer![5u8, 9, 9], type_ids_validity).into_array(),
            variants.clone(),
            vec![
                buffer![10i32, 0, 0].into_array(),
                PrimitiveArray::from_option_iter([Some(0i64), None, Some(40)]).into_array(),
            ],
        )?
        .into_array();
        let target = DType::Union(variants.clone(), Nullability::NonNullable);
        let expected = UnionArray::try_new(
            buffer![5u8, 9, 9].into_array(),
            variants,
            vec![
                buffer![10i32, 0, 0].into_array(),
                PrimitiveArray::from_option_iter([Some(0i64), None, Some(40)]).into_array(),
            ],
        )?
        .into_array();

        let cast_reduced = <Union as CastReduce>::cast(input.as_::<Union>(), &target)?;
        assert_eq!(cast_reduced.is_some(), reduces_statically);

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].cast(target.clone()),
            ExpectedOutcome::Array(expected),
            &mut ctx,
        );
        Ok(())
    }

    #[rstest]
    #[case::array_with_null(Validity::Array(BoolArray::from_iter([true, false, true]).into_array()))]
    #[case::all_invalid(Validity::AllInvalid)]
    fn test_cast_rejects_outer_nulls_to_non_nullable(
        #[case] type_ids_validity: Validity,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = variants()?;
        let input = UnionArray::try_new(
            PrimitiveArray::new(buffer![5u8, 9, 5], type_ids_validity).into_array(),
            variants.clone(),
            vec![
                buffer![10i32, 0, 30].into_array(),
                BoolArray::from_iter([false, true, false]).into_array(),
            ],
        )?
        .into_array();
        let target = DType::Union(variants, Nullability::NonNullable);

        assert!(
            input
                .cast(target.clone())?
                .execute::<Canonical>(&mut ctx)
                .is_err(),
            "shallow canonical execution must reject outer nulls when narrowing"
        );
        assert!(
            input
                .cast(target)?
                .execute::<RecursiveCanonical>(&mut ctx)
                .is_err(),
            "recursive canonical execution must reject outer nulls when narrowing"
        );
        Ok(())
    }

    #[test]
    fn test_cast_empty_union_both_directions() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = variants()?;
        let non_nullable_dtype = DType::Union(variants.clone(), Nullability::NonNullable);
        let nullable_dtype = DType::Union(variants.clone(), Nullability::Nullable);

        let empty_non_nullable =
            UnionArray::try_empty(variants.clone(), Nullability::NonNullable)?.into_array();
        let empty_nullable = UnionArray::try_new(
            PrimitiveArray::new(buffer![0u8; 0], Validity::AllInvalid).into_array(),
            variants,
            vec![
                PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array(),
                BoolArray::from_iter(std::iter::empty::<bool>()).into_array(),
            ],
        )?
        .into_array();

        let widened = empty_non_nullable.cast(nullable_dtype)?;
        assert_arrays_eq!(widened, empty_nullable, &mut ctx);

        let narrowed = empty_nullable.cast(non_nullable_dtype)?;
        assert_arrays_eq!(narrowed, empty_non_nullable, &mut ctx);
        Ok(())
    }

    fn union_dtype(
        names: [&'static str; 2],
        dtypes: [DType; 2],
        type_ids: [u8; 2],
        nullability: Nullability,
    ) -> VortexResult<DType> {
        Ok(DType::Union(
            UnionVariants::try_new(names.into(), dtypes.into(), type_ids.into())?,
            nullability,
        ))
    }

    #[rstest]
    #[case::different_variant_dtype(union_dtype(
        ["number", "flag"],
        [
            DType::Primitive(PType::I64, Nullability::NonNullable),
            DType::Bool(Nullability::NonNullable),
        ],
        [5, 9],
        Nullability::Nullable,
    ))]
    #[case::different_inner_nullability(union_dtype(
        ["number", "flag"],
        [
            DType::Primitive(PType::I32, Nullability::Nullable),
            DType::Bool(Nullability::NonNullable),
        ],
        [5, 9],
        Nullability::Nullable,
    ))]
    #[case::different_variant_name(union_dtype(
        ["num", "flag"],
        [
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Bool(Nullability::NonNullable),
        ],
        [5, 9],
        Nullability::Nullable,
    ))]
    #[case::different_type_ids(union_dtype(
        ["number", "flag"],
        [
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Bool(Nullability::NonNullable),
        ],
        [0, 1],
        Nullability::Nullable,
    ))]
    #[case::non_union_target(Ok(DType::Primitive(PType::I32, Nullability::NonNullable)))]
    fn test_cast_rejects_variant_and_type_changes(
        #[case] target: VortexResult<DType>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = non_nullable_union()?.into_array();
        let target = target?;

        assert!(<Union as CastReduce>::cast(input.as_::<Union>(), &target)?.is_none());
        assert!(<Union as CastKernel>::cast(input.as_::<Union>(), &target, &mut ctx)?.is_none());

        let err = input
            .cast(target)?
            .execute::<Canonical>(&mut ctx)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("No CastKernel to cast canonical array vortex.union"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn test_mask_constant_true_widens_union() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = variants()?;
        let input = non_nullable_union()?.into_array();
        let mask = ConstantArray::new(Scalar::from(true), input.len()).into_array();
        let expected = UnionArray::try_new(
            PrimitiveArray::new(buffer![5u8, 9, 5], Validity::AllValid).into_array(),
            variants,
            vec![
                buffer![10i32, 0, 30].into_array(),
                BoolArray::from_iter([false, true, false]).into_array(),
            ],
        )?
        .into_array();

        let masked = input.clone().mask(mask.clone())?;
        assert_arrays_eq!(masked, expected, &mut ctx);

        let optimized = input.mask(mask)?.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(optimized, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_struct_get_item_all_valid_widens_union_field() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variants = variants()?;
        let union = non_nullable_union()?.into_array();
        let struct_array =
            StructArray::try_new(FieldNames::from(["u"]), vec![union], 3, Validity::AllValid)?
                .into_array();
        let expected: ArrayRef = UnionArray::try_new(
            PrimitiveArray::new(buffer![5u8, 9, 5], Validity::AllValid).into_array(),
            variants,
            vec![
                buffer![10i32, 0, 30].into_array(),
                BoolArray::from_iter([false, true, false]).into_array(),
            ],
        )?
        .into_array();

        let field = struct_array.get_item("u")?;
        assert_arrays_eq!(field, expected, &mut ctx);
        Ok(())
    }
}
