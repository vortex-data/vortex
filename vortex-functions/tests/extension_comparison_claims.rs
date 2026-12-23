// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Comparison claims for extension types defined outside `vortex-array`.
//!
//! JSON has no equality claim. Vectors support equality and membership, but neither range
//! comparisons nor pruning that depends on ordering.

#[cfg(test)]
mod tests {
    use std::fmt::Display;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::EmptyMetadata;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::Claim;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::col;
    use vortex_expr::compare;
    use vortex_expr::eq;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::root;
    use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_functions::expr::between;
    use vortex_functions::expr::list_contains_with_mode;
    use vortex_functions::list_contains::ListContains;
    use vortex_json::Json;
    use vortex_session::VortexSession;
    use vortex_temporal::arrays::TemporalArray;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_tensor::vector::Vector;
    use vortex_tensor::vector::VectorMetadata;
    use vortex_uuid::Uuid;
    use vortex_uuid::UuidMetadata;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_functions::initialize(&session);
        vortex_temporal::initialize(&session);
        session
    });

    fn json_dtype() -> VortexResult<DType> {
        Ok(DType::Extension(
            ExtDType::<Json>::try_new(EmptyMetadata, NonNullable)?.erased(),
        ))
    }

    fn vector_dtype() -> VortexResult<DType> {
        let metadata = VectorMetadata::try_new(PType::F32, 2)?;
        Ok(DType::Extension(
            ExtDType::<Vector>::try_new(metadata, NonNullable)?.erased(),
        ))
    }

    fn timestamp_struct(values: [i64; 2]) -> VortexResult<ArrayRef> {
        let storage = Buffer::from_iter(values).into_array();
        let timestamps = TemporalArray::new_timestamp(storage, TimeUnit::Milliseconds, None);
        Ok(StructArray::from_fields(&[("ts", timestamps.into_array())])?.into_array())
    }

    fn vectors(rows: &[[f32; 2]]) -> VortexResult<ArrayRef> {
        let elements = Buffer::from_iter(rows.iter().flatten().copied()).into_array();
        let storage = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, rows.len())?;
        Vector::try_new_vector_array(storage.into_array())
    }

    #[track_caller]
    fn assert_missing_claim(expr: Expression, dtype: &DType, function: impl Display, claim: Claim) {
        let error = expr.bind(dtype).expect_err("binding requires a claim");
        let expected =
            format!("{function} requires the {claim} claim, but {dtype} does not hold it");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
    }

    #[rstest]
    #[case::json(json_dtype()?, CompareOperator::Eq, Claim::Eq)]
    #[case::vector(vector_dtype()?, CompareOperator::Lt, Claim::Ord)]
    fn test_comparison_requires_operator_claim(
        #[case] dtype: DType,
        #[case] operator: CompareOperator,
        #[case] claim: Claim,
    ) -> VortexResult<()> {
        let expr = compare(operator, root(), root());
        assert_missing_claim(expr, &dtype, operator, claim);

        Ok(())
    }

    #[test]
    fn test_vector_equality_binds_without_ordered_pruning() -> VortexResult<()> {
        let result = eq(root(), root()).bind(&vector_dtype()?)?;
        assert_eq!(result.dtype(), &DType::Bool(NonNullable));
        assert!(result.falsify(&SESSION)?.is_none());

        Ok(())
    }

    #[test]
    fn test_struct_equality_requires_equality_on_json_field() -> VortexResult<()> {
        let document = DType::struct_([("doc", json_dtype()?)], NonNullable);
        assert_missing_claim(eq(root(), root()), &document, "=", Claim::Eq);

        Ok(())
    }

    #[test]
    fn test_struct_ordering_uses_timestamp_field() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = StructArray::from_fields(&[
            ("lhs", timestamp_struct([1000, 2000])?),
            ("rhs", timestamp_struct([2000, 1000])?),
        ])?
        .into_array();

        let result = input.apply(&lt(col("lhs"), col("rhs")))?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, false]), &mut ctx);

        Ok(())
    }

    #[test]
    fn test_uuid_equality_on_every_execution_path() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = ExtDType::<Uuid>::try_new(UuidMetadata::default(), NonNullable)?.erased();
        let bytes = Buffer::from_iter([0u8; 16].into_iter().chain([1u8; 16])).into_array();
        let storage = FixedSizeListArray::try_new(bytes, 16, Validity::NonNullable, 2)?;
        let lhs = ExtensionArray::new(dtype, storage.into_array()).into_array();
        let rhs = ConstantArray::new(lhs.execute_scalar(0, &mut ctx)?, lhs.len()).into_array();

        assert_execution_paths(
            &[lhs, rhs],
            |inputs| {
                inputs[0].compare(
                    inputs[1].clone(),
                    CompareOperator::Eq,
                    CompareMode::TOTAL_ORDER,
                )
            },
            ExpectedOutcome::Array(BoolArray::from_iter([true, false]).into_array()),
            &mut ctx,
        );

        Ok(())
    }

    #[test]
    fn test_between_requires_ordering_on_vectors() -> VortexResult<()> {
        let options = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::NonStrict,
        };
        let expr = between(root(), root(), root(), options);
        assert_missing_claim(expr, &vector_dtype()?, "between", Claim::Ord);

        Ok(())
    }

    #[rstest]
    #[case::total_order(FloatOrder::TotalOrder, [true, false, false])]
    #[case::zeros_equal(FloatOrder::ZerosEqual, [true, true, false])]
    #[case::canonical(FloatOrder::Canonical, [true, true, true])]
    #[case::ieee754(FloatOrder::Ieee754, [true, true, false])]
    fn test_vector_set_membership_follows_the_float_order(
        #[case] order: FloatOrder,
        #[case] expected: [bool; 3],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = vectors(&[[0.0, 1.0], [f32::NAN, 1.0]])?;
        let set = Scalar::list(
            elements.dtype().clone(),
            vec![
                elements.execute_scalar(0, &mut ctx)?,
                elements.execute_scalar(1, &mut ctx)?,
            ],
            NonNullable,
        );
        let needles = vectors(&[[0.0, 1.0], [-0.0, 1.0], [-f32::NAN, 1.0]])?;

        let expr = list_contains_with_mode(lit(set), root(), CompareMode::new(order));
        let expr = expr.bind(needles.dtype())?.optimize()?;
        assert_arrays_eq!(
            needles.apply_bound(&expr)?,
            BoolArray::from_iter(expected),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_vector_membership_needs_only_equality() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = vectors(&[
            [1.0, 2.0], // First list.
            [1.0, 3.0], // Matches the first needle.
            [4.0, 5.0], // Second list.
        ])?;
        let list = ListArray::try_new(
            elements,
            buffer![0u32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let needle = vectors(&[
            [1.0, 3.0], // Matches both coordinates.
            [4.0, 6.0], // Matches only the first coordinate.
        ])?;

        assert_execution_paths(
            &[list, needle],
            |inputs| {
                ListContains::try_new(inputs[0].clone(), inputs[1].clone())
                    .map(IntoArray::into_array)
            },
            ExpectedOutcome::Array(BoolArray::from_iter([true, false]).into_array()),
            &mut ctx,
        );

        Ok(())
    }
}
