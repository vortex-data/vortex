// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BitPattern;
use vortex_buffer::classify_bits;
use vortex_error::VortexResult;

use super::Dict;
use super::DictArray;
use super::contains_fallible_scalar_fn;
use crate::ArrayRef;
use crate::Canonical;
use crate::Columnar;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Bool;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::match_each_integer_ptype;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::validity::Validity;

impl CompareKernel for Dict {
    fn compare(
        lhs: ArrayView<'_, Dict>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // if we have more values than codes, it is faster to canonicalise first.
        if lhs.values().len() > lhs.codes().len() {
            return Ok(None);
        }

        // If the RHS is constant, then we just need to compare against our encoded values.
        if let Some(rhs) = rhs.as_constant() {
            let result_nullability = lhs.dtype().nullability() | rhs.dtype().nullability();

            if lhs.is_empty() {
                return Ok(Some(
                    Canonical::empty(&DType::Bool(result_nullability)).into_array(),
                ));
            }

            let compare_result = lhs.values().clone().compare(
                ConstantArray::new(rhs.clone(), lhs.values().len()).into_array(),
                operator,
                CompareMode::TOTAL_ORDER,
            )?;

            if !lhs.values().is_empty()
                && !lhs.codes().is::<Constant>()
                && !lhs.codes().validity()?.definitely_all_null()
                && !contains_fallible_scalar_fn(lhs.codes())
                && (lhs.has_all_values_referenced() || !contains_fallible_scalar_fn(lhs.values()))
            {
                match compare_result.execute::<Columnar>(ctx)? {
                    Columnar::Constant(constant) => {
                        return constant_bool_for_codes(
                            lhs.codes(),
                            constant.scalar().as_bool().value(),
                            result_nullability,
                        )
                        .map(Some);
                    }
                    Columnar::Canonical(canonical) => {
                        let bool_values = canonical.into_bool();
                        if let Some(fast) = try_take_bool_via_codes(
                            bool_values.as_view(),
                            lhs.codes(),
                            result_nullability,
                            ctx,
                        )? {
                            return Ok(Some(fast));
                        }

                        // Preserve encoded codes (e.g. RunEnd) so encoding-specific take kernels
                        // such as `RunEndTakeFrom` can gather at run granularity.
                        // SAFETY: values len preserved, codes all still point to valid values
                        let result = unsafe {
                            DictArray::new_unchecked(lhs.codes().clone(), bool_values.into_array())
                                .set_all_values_referenced(lhs.has_all_values_referenced())
                                .into_array()
                        };

                        // We canonicalize the result because dictionary-encoded bools is dumb.
                        return Ok(Some(result.execute::<Canonical>(ctx)?.into_array()));
                    }
                }
            }

            // SAFETY: values len preserved, codes all still point to valid values
            let result = unsafe {
                DictArray::new_unchecked(lhs.codes().clone(), compare_result)
                    .set_all_values_referenced(lhs.has_all_values_referenced())
                    .into_array()
            };

            // We canonicalize the result because dictionary-encoded bools is dumb.
            return Ok(Some(result.execute::<Canonical>(ctx)?.into_array()));
        }

        // It's a little more complex, but we could perform a comparison against the dictionary
        // values in the future.
        Ok(None)
    }
}

/// Builds a boolean result for `codes` when every dictionary value evaluates to `value`,
/// preserving `codes` validity and `result_nullability` without decoding `codes`.
pub(crate) fn constant_bool_for_codes(
    codes: &ArrayRef,
    value: Option<bool>,
    result_nullability: Nullability,
) -> VortexResult<ArrayRef> {
    let len = codes.len();
    let Some(value) = value else {
        return Ok(
            ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), len).into_array(),
        );
    };

    Ok(
        match codes.validity()?.union_nullability(result_nullability) {
            Validity::NonNullable | Validity::AllValid => {
                ConstantArray::new(Scalar::bool(value, result_nullability), len).into_array()
            }
            Validity::AllInvalid => {
                ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), len)
                    .into_array()
            }
            Validity::Array(validity) => {
                ConstantArray::new(Scalar::bool(value, result_nullability), len)
                    .into_array()
                    .mask(validity)?
            }
        },
    )
}

/// Rewrites a boolean dictionary gather onto `codes` when `values` is all-null, uniform, or has a
/// single true or false entry, avoiding unpacking compressed codes.
pub(crate) fn try_take_bool_via_codes(
    values: ArrayView<'_, Bool>,
    codes: &ArrayRef,
    result_nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let values_len = values.len();
    if values_len == 0 || values_len > codes.len().saturating_mul(64) {
        return Ok(None);
    }

    match values.validity()? {
        Validity::NonNullable | Validity::AllValid => {}
        Validity::AllInvalid => {
            return constant_bool_for_codes(codes, None, result_nullability).map(Some);
        }
        Validity::Array(validity_arr) => {
            // Do not eagerly evaluate a fallible validity expression across unselected rows.
            if contains_fallible_scalar_fn(&validity_arr) {
                return Ok(None);
            }
            let mask = Validity::Array(validity_arr).execute_mask(values_len, ctx)?;
            if mask.all_false() {
                return constant_bool_for_codes(codes, None, result_nullability).map(Some);
            }
            if !mask.all_true() {
                return Ok(None);
            }
        }
    }

    let (target_idx, op) = match classify_bits(values.bit_buffer_view()) {
        BitPattern::AllUnset => {
            return constant_bool_for_codes(codes, Some(false), result_nullability).map(Some);
        }
        BitPattern::AllSet => {
            return constant_bool_for_codes(codes, Some(true), result_nullability).map(Some);
        }
        BitPattern::SingleSet(idx) => (idx, CompareOperator::Eq),
        BitPattern::SingleUnset(idx) => (idx, CompareOperator::NotEq),
        BitPattern::Mixed => return Ok(None),
    };

    let target_scalar = match_each_integer_ptype!(codes.dtype().as_ptype(), |T| {
        T::try_from(target_idx)
            .ok()
            .map(|code| Scalar::primitive(code, result_nullability))
    });

    match target_scalar {
        Some(scalar) => Ok(Some(
            Compare::try_new(
                codes.clone(),
                ConstantArray::new(scalar, codes.len()).into_array(),
                op,
                CompareMode::TOTAL_ORDER,
            )?
            .into_array(),
        )),
        // `target_idx` cannot be represented by `codes`'s integer type, so no code matches it.
        None => constant_bool_for_codes(
            codes,
            Some(op == CompareOperator::NotEq),
            result_nullability,
        )
        .map(Some),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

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
    use crate::arrays::RunEnd;
    use crate::arrays::ScalarFn;
    use crate::arrays::VarBinViewArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::IntegerPType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::compare::CompareKernel;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn compare_dict_and_canonical(
        dict: &DictArray,
        rhs: Scalar,
        op: CompareOperator,
    ) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let rhs_arr = ConstantArray::new(rhs, dict.len()).into_array();

        let kernel_result =
            <Dict as CompareKernel>::compare(dict.as_view(), &rhs_arr, op, &mut ctx)?
                .expect("Dict CompareKernel should handle constant rhs");

        let canonical_dict = dict
            .clone()
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array();
        let expected = canonical_dict.compare(rhs_arr.clone(), op, CompareMode::TOTAL_ORDER)?;
        assert_eq!(kernel_result.dtype(), expected.dtype());
        assert_arrays_eq!(kernel_result, expected, &mut ctx);

        // Also verify the full optimizer + executor path matches.
        let end_to_end =
            dict.clone()
                .into_array()
                .compare(rhs_arr, op, CompareMode::TOTAL_ORDER)?;
        assert_eq!(end_to_end.dtype(), expected.dtype());
        assert_arrays_eq!(end_to_end, expected, &mut ctx);

        Ok(kernel_result)
    }

    #[test]
    fn single_match_and_single_non_match_rewrite_to_code_compare() -> VortexResult<()> {
        let codes = buffer![0u16, 2, 1, 2, 0, 3].into_array();
        let values =
            VarBinViewArray::from_iter_str(["apple", "banana", "cherry", "date"]).into_array();
        let dict = DictArray::try_new(codes, values)?;

        // Single true bit (index 2) -> Compare(codes, 2, Eq).
        let eq = compare_dict_and_canonical(&dict, Scalar::from("cherry"), CompareOperator::Eq)?;
        assert!(eq.is::<ScalarFn>());

        // Single false bit (index 2) -> Compare(codes, 2, NotEq).
        let neq =
            compare_dict_and_canonical(&dict, Scalar::from("cherry"), CompareOperator::NotEq)?;
        assert!(neq.is::<ScalarFn>());

        // Ordered operators producing a single match ("apple" < "banana") or single non-match.
        let lt = compare_dict_and_canonical(&dict, Scalar::from("banana"), CompareOperator::Lt)?;
        assert!(lt.is::<ScalarFn>());
        let gte = compare_dict_and_canonical(&dict, Scalar::from("banana"), CompareOperator::Gte)?;
        assert!(gte.is::<ScalarFn>());

        // Multiple matches (2 of 4) fall back cleanly.
        let _multi =
            compare_dict_and_canonical(&dict, Scalar::from("cherry"), CompareOperator::Lt)?;

        Ok(())
    }

    #[test]
    fn zero_and_all_matches_produce_constants() -> VortexResult<()> {
        let codes = buffer![0u8, 1, 2, 1, 0].into_array();
        let values = VarBinViewArray::from_iter_str(["apple", "banana", "cherry"]).into_array();
        let dict = DictArray::try_new(codes, values)?;

        let zero = compare_dict_and_canonical(&dict, Scalar::from("mango"), CompareOperator::Eq)?;
        assert!(zero.is::<Constant>());

        let all = compare_dict_and_canonical(&dict, Scalar::from("mango"), CompareOperator::NotEq)?;
        assert!(all.is::<Constant>());

        // Single-entry dictionary always resolves to a constant rather than comparing codes.
        let single_dict = DictArray::try_new(
            buffer![0u8, 0, 0].into_array(),
            VarBinViewArray::from_iter_str(["apple"]).into_array(),
        )?;
        assert!(
            compare_dict_and_canonical(&single_dict, Scalar::from("apple"), CompareOperator::Eq)?
                .is::<Constant>()
        );
        assert!(
            compare_dict_and_canonical(&single_dict, Scalar::from("mango"), CompareOperator::Eq)?
                .is::<Constant>()
        );

        Ok(())
    }

    #[test]
    fn nullable_codes_preserve_nulls_across_all_fast_paths() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_str(["apple", "banana", "cherry"]).into_array();
        let code_variants = [
            PrimitiveArray::new(buffer![0u16, 1, 2, 1, 0], Validity::AllValid).into_array(),
            PrimitiveArray::new(buffer![0u16, 1, 2, 1, 0], Validity::AllInvalid).into_array(),
            PrimitiveArray::from_option_iter([Some(0u16), None, Some(2), None, Some(1)])
                .into_array(),
            PrimitiveArray::new(
                buffer![0u16, 1, 2, 1, 0],
                Validity::Array(BoolArray::from_iter([true; 5]).into_array()),
            )
            .into_array(),
            PrimitiveArray::new(
                buffer![0u16, 1, 2, 1, 0],
                Validity::Array(BoolArray::from_iter([false; 5]).into_array()),
            )
            .into_array(),
        ];

        for codes in code_variants {
            let dict = DictArray::try_new(codes, values.clone())?;
            for (needle, op) in [
                ("banana", CompareOperator::Eq),
                ("banana", CompareOperator::NotEq),
                ("mango", CompareOperator::Eq),
                ("mango", CompareOperator::NotEq),
            ] {
                compare_dict_and_canonical(&dict, Scalar::from(needle), op)?;
            }
        }

        Ok(())
    }

    #[test]
    fn nullable_values_with_and_without_actual_nulls() -> VortexResult<()> {
        let codes = buffer![0u32, 1, 2, 1, 0, 2].into_array();

        // Nullable values with no actual nulls (AllValid and array-backed all-true).
        for validity in [
            Validity::AllValid,
            Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
        ] {
            let values = PrimitiveArray::new(buffer![10i32, 20, 30], validity).into_array();
            let dict = DictArray::try_new(codes.clone(), values)?;
            for (rhs, op) in [
                (Scalar::from(20i32), CompareOperator::Eq),
                (Scalar::from(20i32), CompareOperator::NotEq),
                (Scalar::from(99i32), CompareOperator::Eq),
                (Scalar::from(99i32), CompareOperator::NotEq),
            ] {
                let res = compare_dict_and_canonical(&dict, rhs, op)?;
                assert_eq!(res.dtype(), &DType::Bool(Nullability::Nullable));
            }
        }

        // Nullable values WITH actual nulls: null values must remain null, never false/true.
        let mixed_values =
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]).into_array();
        let mixed_dict = DictArray::try_new(codes.clone(), mixed_values)?;
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Gte,
        ] {
            compare_dict_and_canonical(&mixed_dict, Scalar::from(10i32), op)?;
            compare_dict_and_canonical(&mixed_dict, Scalar::from(99i32), op)?;
        }

        // All-null values (AllInvalid and array-backed all-false).
        for validity in [
            Validity::AllInvalid,
            Validity::Array(BoolArray::from_iter([false, false, false]).into_array()),
        ] {
            let values = PrimitiveArray::new(buffer![10i32, 20, 30], validity).into_array();
            let dict = DictArray::try_new(codes.clone(), values)?;
            let res = compare_dict_and_canonical(&dict, Scalar::from(10i32), CompareOperator::Eq)?;
            assert!(res.is::<Constant>());
        }

        Ok(())
    }

    #[test]
    fn nullable_and_null_rhs_scalar() -> VortexResult<()> {
        let dict = DictArray::try_new(
            buffer![0u8, 1, 2, 0].into_array(),
            buffer![10i32, 20, 30].into_array(),
        )?;

        // Non-null scalar with nullable dtype widens output nullability to Nullable.
        let nullable_rhs = Scalar::primitive(20i32, Nullability::Nullable);
        for op in [CompareOperator::Eq, CompareOperator::NotEq] {
            let res = compare_dict_and_canonical(&dict, nullable_rhs.clone(), op)?;
            assert_eq!(res.dtype(), &DType::Bool(Nullability::Nullable));
        }

        // Null scalar produces all-null bool result.
        let null_rhs = Scalar::null_native::<i32>();
        let res = compare_dict_and_canonical(&dict, null_rhs, CompareOperator::Eq)?;
        assert!(res.is::<Constant>());
        assert_eq!(res.dtype(), &DType::Bool(Nullability::Nullable));

        Ok(())
    }

    #[test]
    fn empty_dict_and_empty_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Empty dict (non-nullable and nullable).
        for nullability in [Nullability::NonNullable, Nullability::Nullable] {
            let dict = DictArray::try_new(
                PrimitiveArray::empty::<u8>(nullability).into_array(),
                PrimitiveArray::empty::<i32>(nullability).into_array(),
            )?;
            let rhs = ConstantArray::new(Scalar::primitive(1i32, nullability), 0).into_array();
            let res = <Dict as CompareKernel>::compare(
                dict.as_view(),
                &rhs,
                CompareOperator::Eq,
                &mut ctx,
            )?
            .expect("empty dict compare");
            assert_eq!(res.len(), 0);
            assert_eq!(res.dtype(), &DType::Bool(nullability));
        }

        // Empty values with all-null codes returns all-null.
        let all_null_dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([None::<u8>, None]).into_array(),
            PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array(),
        )?;
        compare_dict_and_canonical(&all_null_dict, Scalar::from(1i32), CompareOperator::Eq)?;

        // Empty values with non-null codes must still fail rather than returning constant false.
        let invalid_dict = DictArray::try_new(
            buffer![0u8, 1].into_array(),
            PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array(),
        )?;
        let rhs = ConstantArray::new(1i32, 2).into_array();
        assert!(
            <Dict as CompareKernel>::compare(
                invalid_dict.as_view(),
                &rhs,
                CompareOperator::Eq,
                &mut ctx,
            )
            .is_err()
        );

        Ok(())
    }

    #[test]
    fn target_index_outside_narrow_code_ptype_range() -> VortexResult<()> {
        // 130 values with i8 codes (max 127): value at index 129 cannot match any i8 code.
        let values = PrimitiveArray::from_iter(0i32..130).into_array();
        let i8_codes = PrimitiveArray::from_iter((0..200).map(|i| (i % 100) as i8)).into_array();
        let i8_dict = DictArray::try_new(i8_codes, values)?;
        assert!(
            compare_dict_and_canonical(&i8_dict, Scalar::from(129i32), CompareOperator::Eq)?
                .is::<Constant>()
        );
        assert!(
            compare_dict_and_canonical(&i8_dict, Scalar::from(129i32), CompareOperator::NotEq)?
                .is::<Constant>()
        );

        // 260 values with nullable u8 codes (max 255): value at index 259 cannot match any u8
        // code, while null codes must still produce null.
        let values_u8 = PrimitiveArray::from_iter(0i32..260).into_array();
        let u8_codes = PrimitiveArray::from_option_iter(
            (0..300).map(|i| (i % 7 != 0).then_some((i % 200) as u8)),
        )
        .into_array();
        let u8_dict = DictArray::try_new(u8_codes, values_u8)?;
        compare_dict_and_canonical(&u8_dict, Scalar::from(259i32), CompareOperator::Eq)?;
        compare_dict_and_canonical(&u8_dict, Scalar::from(259i32), CompareOperator::NotEq)?;

        Ok(())
    }

    #[test]
    fn all_integer_code_ptypes() -> VortexResult<()> {
        fn check_code_type<T: IntegerPType + TryFrom<usize>>() -> VortexResult<()>
        where
            T::Error: std::fmt::Debug,
        {
            let codes = PrimitiveArray::from_iter(
                [0usize, 1, 2, 1, 0, 2]
                    .into_iter()
                    .map(|i| T::try_from(i).unwrap()),
            )
            .into_array();
            let values = buffer![10i32, 20, 30].into_array();
            let dict = DictArray::try_new(codes, values)?;
            for op in [CompareOperator::Eq, CompareOperator::NotEq] {
                compare_dict_and_canonical(&dict, Scalar::from(20i32), op)?;
                compare_dict_and_canonical(&dict, Scalar::from(99i32), op)?;
            }
            Ok(())
        }

        check_code_type::<u8>()?;
        check_code_type::<u16>()?;
        check_code_type::<u32>()?;
        check_code_type::<u64>()?;
        check_code_type::<i8>()?;
        check_code_type::<i16>()?;
        check_code_type::<i32>()?;
        check_code_type::<i64>()?;
        Ok(())
    }

    #[test]
    fn single_bit_across_word_boundaries_and_non_zero_offset() -> VortexResult<()> {
        // 70 values span past one 64-bit word, exercising both word-loop and remainder paths of
        // `first_unset_bit` and `select(0)`.
        let values = PrimitiveArray::from_iter(0i32..70).into_array();
        let codes = PrimitiveArray::from_iter((0..140u32).map(|i| i % 70)).into_array();
        let dict = DictArray::try_new(codes, values)?;
        for target in [0i32, 63, 64, 69] {
            compare_dict_and_canonical(&dict, Scalar::from(target), CompareOperator::Eq)?;
            compare_dict_and_canonical(&dict, Scalar::from(target), CompareOperator::NotEq)?;
        }

        // Also test `try_take_bool_via_codes` directly on a sliced BoolArray with non-zero bit offset.
        let mut ctx = SESSION.create_execution_ctx();
        let bits = BitBuffer::collect_bool(75, |i| i != 68);
        let bools = BoolArray::from(bits)
            .slice(3..73)?
            .execute::<BoolArray>(&mut ctx)?;
        let codes = PrimitiveArray::from_iter((0..140u32).map(|i| i % 70)).into_array();
        let fast = super::try_take_bool_via_codes(
            bools.as_view(),
            &codes,
            Nullability::NonNullable,
            &mut ctx,
        )?
        .expect("single unset bit should engage fast path");
        let expected = BoolArray::from_iter((0..140u32).map(|i| i % 70 != 65));
        assert_arrays_eq!(fast, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn compressed_codes_execute_compare_without_unpacking() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let raw_codes = PrimitiveArray::from_iter((0..200u32).map(|i| (i / 25) % 4)).into_array();
        let encoded_codes = RunEnd::encode(raw_codes, &mut ctx)?.into_array();
        let values =
            VarBinViewArray::from_iter_str(["apple", "banana", "cherry", "date"]).into_array();
        let dict = DictArray::try_new(encoded_codes, values)?;

        for (needle, op) in [
            ("cherry", CompareOperator::Eq),
            ("cherry", CompareOperator::NotEq),
            ("mango", CompareOperator::Eq),
            ("mango", CompareOperator::NotEq),
        ] {
            compare_dict_and_canonical(&dict, Scalar::from(needle), op)?;
        }

        Ok(())
    }

    #[test]
    fn unreferenced_fallible_values_and_all_null_codes_do_not_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Entry 1 (1000i32) overflows i8 when cast; entry 0 (10i32) succeeds.
        let fallible_values = buffer![10i32, 1000i32].into_array().cast(DType::Primitive(
            crate::dtype::PType::I8,
            Nullability::NonNullable,
        ))?;

        // Codes only reference index 0, so the overflowing entry 1 must not be evaluated.
        let dict = DictArray::try_new(buffer![0u8, 0, 0].into_array(), fallible_values.clone())?;
        let rhs = ConstantArray::new(10i8, 3).into_array();
        let res =
            <Dict as CompareKernel>::compare(dict.as_view(), &rhs, CompareOperator::Eq, &mut ctx)?
                .expect("Dict CompareKernel handles constant rhs");
        assert_arrays_eq!(res, BoolArray::from_iter([true, true, true]), &mut ctx);

        // All-null codes must not evaluate fallible values even if all_values_referenced were set.
        let all_null_codes =
            PrimitiveArray::new(buffer![0u8, 1, 0], Validity::AllInvalid).into_array();
        let all_null_dict = DictArray::try_new(all_null_codes, fallible_values)?;
        let res = <Dict as CompareKernel>::compare(
            all_null_dict.as_view(),
            &rhs,
            CompareOperator::Eq,
            &mut ctx,
        )?
        .expect("Dict CompareKernel handles constant rhs");
        assert_arrays_eq!(
            res,
            BoolArray::from_iter([None::<bool>, None, None]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn bool_take_with_unselected_fallible_validity_and_oob_constant_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Row 0 divides by zero in the validity expression; chunked indices select only rows 1..=2.
        let fallible_validity = ConstantArray::new(12i32, 3)
            .into_array()
            .numeric(
                buffer![0i32, 1, 1].into_array(),
                crate::scalar::NumericOperator::Div,
            )?
            .compare(
                ConstantArray::new(12i32, 3).into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )?;
        let bool_values = BoolArray::new(
            BitBuffer::from_iter([false, true, false]),
            Validity::Array(fallible_validity),
        )
        .into_array();
        let chunked_indices = crate::arrays::ChunkedArray::try_new(
            vec![buffer![1u32].into_array(), buffer![2u32].into_array()],
            DType::Primitive(crate::dtype::PType::U32, Nullability::NonNullable),
        )?
        .into_array();
        let taken = bool_values.take(chunked_indices)?;
        assert_arrays_eq!(
            taken,
            BoolArray::from_iter([Some(true), Some(false)]),
            &mut ctx
        );

        // Out-of-range constant code on non-empty values must error rather than returning false.
        let oob_dict = DictArray::try_new(
            ConstantArray::new(2u8, 2).into_array(),
            buffer![10i32, 20].into_array(),
        )?;
        let rhs = ConstantArray::new(20i32, 2).into_array();
        assert!(
            <Dict as CompareKernel>::compare(
                oob_dict.as_view(),
                &rhs,
                CompareOperator::Eq,
                &mut ctx,
            )
            .is_err()
        );

        // Multi-match comparison on RunEnd codes preserves correctness across multiple runs.
        let raw_codes = PrimitiveArray::from_iter((0..200u32).map(|i| (i / 25) % 4)).into_array();
        let encoded_codes = RunEnd::encode(raw_codes, &mut ctx)?.into_array();
        let values =
            VarBinViewArray::from_iter_str(["apple", "banana", "cherry", "date"]).into_array();
        let dict = DictArray::try_new(encoded_codes, values)?;
        compare_dict_and_canonical(&dict, Scalar::from("cherry"), CompareOperator::Lt)?;

        Ok(())
    }
}
