// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayEq;
use crate::ArrayRef;
use crate::EqMode;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Filter;
use crate::arrays::ScalarFn;
use crate::arrays::ScalarFnArray;
use crate::arrays::Slice;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::dict::compute::select::has_fallible_scalar_fn;
use crate::arrays::dict::compute::slice::slice_constant_code;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::builtins::ArrayBuiltins;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::optimizer::rules::ArrayReduceRule;
use crate::optimizer::rules::ReduceRuleSet;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;
use crate::scalar_fn::builtin::pack::Pack;
use crate::validity::Validity;

pub(crate) const RULES: ReduceRuleSet<Dict> = ReduceRuleSet::new(&[&DictConstantCodesRule]);

/// Keep only the referenced value when every code is the same.
///
/// Lazy codes, such as a filter or a slice of the codes, can reduce to a constant code only after
/// the dictionary is built, so the filter and slice kernels cannot see it.
#[derive(Debug)]
struct DictConstantCodesRule;

impl ArrayReduceRule<Dict> for DictConstantCodesRule {
    fn reduce(&self, array: ArrayView<'_, Dict>) -> VortexResult<Option<ArrayRef>> {
        let Some(code) = array.codes().as_opt::<Constant>() else {
            return Ok(None);
        };

        // A single value is the reduced form, so stop here to reach a fixpoint.
        if array.is_empty() || array.values().len() <= 1 {
            return Ok(None);
        }

        let Some(opt_code) = code.scalar().as_primitive().as_opt::<usize>() else {
            return Ok(None);
        };
        if opt_code.is_some_and(|idx| idx >= array.values().len()) {
            return Ok(None);
        }

        slice_constant_code(array, code.scalar(), array.len())
    }
}

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Filter, Dict, const { &FilterReduceAdaptor(Dict) });
    kernels.register_reduce_parent_rule(Cast, Dict, const { &CastReduceAdaptor(Dict) });
    kernels.register_reduce_parent_rule(MaskFn, Dict, const { &MaskReduceAdaptor(Dict) });
    kernels.register_reduce_parent_rule(
        Chunked,
        Dict,
        const { &DictionaryChunkedValuesPullUpRule },
    );
    kernels.register_reduce_parent_rule(
        AnyScalarFn,
        Dict,
        const { &DictionaryScalarFnValuesPushDownRule },
    );
    kernels.register_reduce_parent_rule(
        AnyScalarFn,
        Dict,
        const { &DictionaryScalarFnCodesPullUpRule },
    );
    kernels.register_reduce_parent_rule(Slice, Dict, const { &SliceReduceAdaptor(Dict) });
}

/// Pull a common dictionary values array above chunked dictionary codes.
///
/// Rewrites `Chunked<Dict<codes_i, values>>` into `Dict<Chunked<codes_i>, values>` only when
/// every child dictionary shares the exact same values array allocation.
#[derive(Debug)]
struct DictionaryChunkedValuesPullUpRule;

impl ArrayParentReduceRule<Dict> for DictionaryChunkedValuesPullUpRule {
    type Parent = Chunked;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Dict>,
        parent: ArrayView<'_, Chunked>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let values = array.values();
        let codes_dtype = array.codes().dtype().clone();
        let mut all_values_referenced = array.has_all_values_referenced();

        for chunk in parent.iter_chunks() {
            let Some(dict) = chunk.as_opt::<Dict>() else {
                return Ok(None);
            };
            if dict.codes().dtype() != &codes_dtype {
                return Ok(None);
            }
            if !ArrayRef::ptr_eq(dict.values(), values) {
                return Ok(None);
            }
            all_values_referenced |= dict.has_all_values_referenced();
        }

        let code_chunks = parent
            .iter_chunks()
            .map(|chunk| chunk.as_::<Dict>().codes().clone());
        let codes = ChunkedArray::try_new(code_chunks, codes_dtype)?.into_array();
        let dict = DictArray::try_new(codes, values.clone())?;
        let dict = if all_values_referenced {
            unsafe { dict.set_all_values_referenced(true) }
        } else {
            dict
        };

        Ok(Some(dict.into_array()))
    }
}

/// Push down a scalar function to run only over the values of a dictionary array.
#[derive(Debug)]
struct DictionaryScalarFnValuesPushDownRule;

impl ArrayParentReduceRule<Dict> for DictionaryScalarFnValuesPushDownRule {
    type Parent = AnyScalarFn;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Dict>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let scalar_fn = parent.scalar_fn();
        let signature = scalar_fn.signature();

        // Preserve pack expressions so exporters can unpack them later.
        if scalar_fn.is::<Pack>() {
            return Ok(None);
        }

        // CastReduceAdaptor handles casts eagerly. If it declines the rewrite, leave the cast on
        // the dictionary instead of creating a lazy cast over its values.
        if scalar_fn.is::<Cast>() {
            return Ok(None);
        }

        // A sliced dictionary can have more values than code rows. Do not increase the work in
        // that case.
        if array.values().len() > array.codes().len() {
            return Ok(None);
        }

        // A fallible function could fail on an unreferenced value that row-wise evaluation would
        // never visit.
        if !array.has_all_values_referenced() && !signature.is_infallible() {
            tracing::trace!(
                "Not pushing down fallible scalar function {} over dictionary with sparse codes {}",
                scalar_fn,
                Dict.id(),
            );
            return Ok(None);
        }

        // TODO(ngates): Support dictionary siblings when their values match.
        let other_children_are_constant = parent
            .iter_children()
            .enumerate()
            .all(|(idx, child)| idx == child_idx || child.is::<Constant>());
        if !other_children_are_constant {
            return Ok(None);
        }

        // Before this rewrite, a null code supplies null for this argument while the constant
        // arguments retain their values. After the rewrite, the null code masks the function's
        // result. Those are equivalent only for a strict function.
        let codes_have_nulls = array.codes().dtype().is_nullable()
            && !matches!(
                array.codes().validity()?,
                Validity::NonNullable | Validity::AllValid
            );
        if codes_have_nulls && !signature.is_strict() {
            tracing::trace!(
                "Not pushing down non-strict scalar function {} over dictionary with null codes {}",
                scalar_fn,
                Dict.id(),
            );
            return Ok(None);
        }

        let values_len = array.values().len();
        let mut value_children = Vec::with_capacity(parent.nchildren());
        for (idx, child) in parent.iter_children().enumerate() {
            if idx == child_idx {
                value_children.push(array.values().clone());
            } else {
                let scalar = child.as_::<Constant>().scalar().clone();
                value_children.push(ConstantArray::new(scalar, values_len).into_array());
            }
        }

        // Null codes can make the dictionary nullable even when its values are non-nullable.
        // A function bound to the exact argument dtype may reject that substitution.
        let transformed_values = match ScalarFnArray::try_new(scalar_fn.clone(), value_children) {
            Ok(values) => values.into_array(),
            Err(_) if array.values().dtype() != array.dtype() => return Ok(None),
            Err(err) => return Err(err),
        };

        // A non-strict function reaches this point only when the codes are all valid, but their
        // dtype may still be nullable. Remove that declared nullability while rebuilding the
        // dictionary, then cast its output to the function's declared dtype.
        if !signature.is_strict() && array.codes().dtype().is_nullable() {
            let non_nullable_codes = array.codes().cast(array.codes().dtype().as_nonnullable())?;

            // SAFETY: The validity guard proves that the codes contain no nulls. Removing their
            // declared nullability preserves every code, and `transformed_values` has one entry
            // for each original dictionary value.
            let transformed_dict = unsafe {
                DictArray::new_unchecked(non_nullable_codes, transformed_values)
                    .set_all_values_referenced(array.has_all_values_referenced())
            }
            .into_array();

            return Ok(Some(transformed_dict.cast(parent.dtype().clone())?));
        }

        // SAFETY: The codes are unchanged and `transformed_values` has one entry for each original
        // dictionary value, so code bounds and `all_values_referenced` remain unchanged.
        let transformed_dict = unsafe {
            DictArray::new_unchecked(array.codes().clone(), transformed_values)
                .set_all_values_referenced(array.has_all_values_referenced())
        };

        Ok(Some(transformed_dict.into_array()))
    }
}

#[derive(Debug)]
struct DictionaryScalarFnCodesPullUpRule;

impl ArrayParentReduceRule<Dict> for DictionaryScalarFnCodesPullUpRule {
    type Parent = AnyScalarFn;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Dict>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Don't attempt to pull up if there are less than 2 siblings.
        if parent.nchildren() < 2 {
            return Ok(None);
        }

        if !parent.scalar_fn().signature().is_strict() && array.codes().dtype().is_nullable() {
            return Ok(None);
        }

        // Pulling up the codes evaluates every dictionary value, including unreferenced entries
        // on which a fallible function could fail even though no row would evaluate them.
        if !array.has_all_values_referenced() && !parent.scalar_fn().signature().is_infallible() {
            return Ok(None);
        }

        // Pulling `Mask` into fallible values would evaluate masked-out values before applying the
        // mask; leave it to `Dict`'s mask kernel so only unmasked rows evaluate.
        if parent.scalar_fn().is::<MaskFn>()
            && parent
                .get_child(0)
                .as_opt::<Dict>()
                .is_some_and(|d| has_fallible_scalar_fn(d.values()))
        {
            return Ok(None);
        }

        // Check that all siblings are dictionaries, and have the same number of values as us.
        // This is a cheap first loop.
        if !parent.iter_children().enumerate().all(|(idx, c)| {
            idx == child_idx
                || c.as_opt::<Dict>()
                    .is_some_and(|c| c.values().len() == array.values().len())
        }) {
            return Ok(None);
        }

        // Now run the slightly more expensive check that all siblings have the same codes as us.
        if !parent.iter_children().enumerate().all(|(idx, c)| {
            idx == child_idx
                || c.as_opt::<Dict>()
                    .is_some_and(|c| c.codes().array_eq(array.codes(), EqMode::Value))
        }) {
            return Ok(None);
        }

        let mut new_children = Vec::with_capacity(parent.nchildren());
        for (idx, child) in parent.iter_children().enumerate() {
            if idx == child_idx {
                new_children.push(array.values().clone());
            } else {
                new_children.push(child.as_::<Dict>().values().clone());
            }
        }

        let new_values =
            ScalarFnArray::try_new(parent.scalar_fn().clone(), new_children)?.into_array();

        // SAFETY: All siblings share the same codes and values length, so `array`'s
        // `all_values_referenced` invariant holds for `new_values` as well.
        let new_dict = unsafe {
            DictArray::new_unchecked(array.codes().clone(), new_values)
                .set_all_values_referenced(array.has_all_values_referenced())
        }
        .into_array();

        if new_dict.dtype() != parent.dtype() {
            return Ok(None);
        }

        Ok(Some(new_dict))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::DictionaryScalarFnCodesPullUpRule;
    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::arrays::BoolArray;
    use crate::arrays::Chunked;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::ScalarFnArray;
    use crate::arrays::Struct;
    use crate::arrays::StructArray;
    use crate::arrays::chunked::ChunkedArrayExt;
    use crate::arrays::dict::DictArrayExt;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::executor::VortexSessionExecute;
    use crate::optimizer::ArrayOptimizer;
    use crate::optimizer::rules::ArrayParentReduceRule;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::boolean::Boolean;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::not::Not;
    use crate::scalar_fn::builtin::numeric::Numeric;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::scalar_fn::builtin::pack::Pack;
    use crate::scalar_fn::builtin::pack::PackOptions;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn chunked_dict_with_shared_values_pulls_values_up() -> VortexResult<()> {
        let values = buffer![10u32, 20, 30].into_array();
        let chunk0 = DictArray::try_new(buffer![0u8, 1].into_array(), values.clone())?.into_array();
        let chunk1 =
            DictArray::try_new(buffer![2u8, 0, 1].into_array(), values.clone())?.into_array();
        let array =
            ChunkedArray::try_new(vec![chunk0, chunk1], values.dtype().clone())?.into_array();

        let optimized = array.optimize_ctx(&SESSION)?;
        let dict = optimized.as_::<Dict>();
        let codes = dict.codes().as_::<Chunked>();

        assert!(ArrayRef::ptr_eq(dict.values(), &values));
        assert_eq!(codes.nchunks(), 2);
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            PrimitiveArray::from_iter([10u32, 20, 30, 10, 20]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn chunked_dict_with_distinct_values_stays_chunked() -> VortexResult<()> {
        let values0 = buffer![10u32, 20, 30].into_array();
        let values1 = buffer![10u32, 20, 30].into_array();
        let chunk0 =
            DictArray::try_new(buffer![0u8, 1].into_array(), values0.clone())?.into_array();
        let chunk1 = DictArray::try_new(buffer![2u8, 0, 1].into_array(), values1)?.into_array();
        let array =
            ChunkedArray::try_new(vec![chunk0, chunk1], values0.dtype().clone())?.into_array();

        let optimized = array.optimize_ctx(&SESSION)?;

        assert!(optimized.is::<Chunked>());
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            PrimitiveArray::from_iter([10u32, 20, 30, 10, 20]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn scalar_fn_values_pushdown_preserves_all_values_referenced() -> VortexResult<()> {
        let dict = unsafe {
            DictArray::try_new(
                buffer![0u8, 1, 0, 1].into_array(),
                BoolArray::from_iter([true, false]).into_array(),
            )?
            .set_all_values_referenced(true)
        }
        .into_array();

        let result = Not::try_new(dict)?.into_array().optimize_ctx(&SESSION)?;
        let result = result.as_::<Dict>();

        assert!(result.has_all_values_referenced());
        assert_arrays_eq!(
            result.array(),
            BoolArray::from_iter([false, true, false, true]),
            &mut SESSION.create_execution_ctx()
        );

        Ok(())
    }

    #[test]
    fn kleene_and_dict_values_pushdown_counterexample() -> VortexResult<()> {
        let codes = PrimitiveArray::from_option_iter([Some(0u8), Some(1), None]).into_array();
        let values = BoolArray::from_iter([true, false]).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();
        let const_false =
            ConstantArray::new(Scalar::bool(false, Nullability::NonNullable), 3).into_array();
        let expr = Boolean::try_new(dict, const_false, BooleanOperator::And)?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        // Kleene AND: null AND false == false
        let expected = BoolArray::from_iter([Some(false), Some(false), Some(false)]).into_array();
        let optimized = expr.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(optimized, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn kleene_or_dict_values_pushdown_counterexample() -> VortexResult<()> {
        let codes = PrimitiveArray::from_option_iter([Some(0u8), Some(1), None]).into_array();
        let values = BoolArray::from_iter([true, false]).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();
        let const_true =
            ConstantArray::new(Scalar::bool(true, Nullability::NonNullable), 3).into_array();
        let expr = Boolean::try_new(dict, const_true, BooleanOperator::Or)?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        // Kleene OR: null OR true == true
        let expected = BoolArray::from_iter([Some(true), Some(true), Some(true)]).into_array();
        let optimized = expr.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(optimized, expected, &mut ctx);
        Ok(())
    }

    /// Both slices share the codes `[1, 1, 1]`, so the codes pull-up divides the two values
    /// arrays. The divisor still holds the unreferenced `0`, which no row divides by, so the
    /// result must be `[8, 8, 8] / [2, 2, 2]`.
    #[test]
    fn codes_pull_up_skips_fallible_fn_over_unreferenced_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dividend = DictArray::try_new(
            buffer![0u8, 1, 1, 1].into_array(),
            buffer![7i32, 8].into_array(),
        )?
        .into_array()
        .slice(1..4)?
        .optimize_ctx(&SESSION)?;
        let divisor = DictArray::try_new(
            buffer![0u8, 1, 1, 1].into_array(),
            buffer![0i32, 2].into_array(),
        )?
        .into_array()
        .slice(1..4)?
        .optimize_ctx(&SESSION)?;
        let expr = Numeric::try_new(dividend, divisor, NumericOperator::Div)?.into_array();

        let quotient = expr
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(&mut ctx)?;

        assert_arrays_eq!(quotient, PrimitiveArray::from_iter([4i32, 4, 4]), &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::infallible(
        false,
        |lhs, rhs| Compare::try_new(lhs, rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER),
        BoolArray::from_iter([false, true, false, true]).into_array()
    )]
    #[case::all_values_referenced(
        true,
        |lhs, rhs| Numeric::try_new(lhs, rhs, NumericOperator::Div),
        buffer![4i32, 1, 4, 1].into_array()
    )]
    fn codes_pull_up_preserves_safe_rewrites(
        #[case] all_values_referenced: bool,
        #[case] binary: fn(ArrayRef, ArrayRef) -> VortexResult<ScalarFnArray>,
        #[case] expected: ArrayRef,
    ) -> VortexResult<()> {
        let codes = buffer![0u8, 1, 0, 1].into_array();
        // SAFETY: Both dictionary entries are referenced by valid codes.
        let lhs = unsafe {
            DictArray::try_new(codes.clone(), buffer![8i32, 9].into_array())?
                .set_all_values_referenced(all_values_referenced)
        }
        .into_array();
        let rhs = DictArray::try_new(codes, buffer![2i32, 9].into_array())?.into_array();

        let optimized = binary(lhs, rhs)?.into_array().optimize_ctx(&SESSION)?;
        assert_eq!(
            optimized.as_::<Dict>().has_all_values_referenced(),
            all_values_referenced
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = optimized.execute::<Canonical>(&mut ctx)?;
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn codes_pull_up_rejects_referenced_zero_divisor() -> VortexResult<()> {
        let codes = buffer![0u8, 1, 0, 1].into_array();
        let dividend =
            DictArray::try_new(codes.clone(), buffer![7i32, 8].into_array())?.into_array();
        let divisor = DictArray::try_new(codes, buffer![0i32, 2].into_array())?.into_array();
        let expr = Numeric::try_new(dividend, divisor, NumericOperator::Div)?.into_array();

        let error = expr
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .unwrap_err();
        assert!(error.to_string().contains("division by zero"));
        Ok(())
    }

    #[test]
    fn codes_pull_up_preserves_pack_over_nullable_dicts() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let names = FieldNames::from(["a", "b"]);

        // Nullable codes with a null entry: Nullable Pack must yield `Some({a: None, b: None})`
        // at row 1, not outer `None`.
        let codes_with_null =
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array();
        let dict_a = DictArray::try_new(
            codes_with_null.clone(),
            PrimitiveArray::from_option_iter([Some(10i32), Some(20)]).into_array(),
        )?
        .into_array();
        let dict_b = DictArray::try_new(
            codes_with_null,
            PrimitiveArray::from_option_iter([Some(30i32), Some(40)]).into_array(),
        )?
        .into_array();
        let packed_nullable = ScalarFnArray::try_new(
            Pack.bind(PackOptions {
                names: names.clone(),
                nullability: Nullability::Nullable,
            }),
            vec![dict_a.clone(), dict_b],
        )?
        .into_array();
        assert!(
            DictionaryScalarFnCodesPullUpRule
                .reduce_parent(dict_a.as_::<Dict>(), packed_nullable.as_::<ScalarFn>(), 0)?
                .is_none()
        );
        let optimized = packed_nullable.optimize_ctx(&SESSION)?;
        assert!(optimized.is::<Struct>());
        assert_arrays_eq!(
            optimized,
            StructArray::try_new(
                names.clone(),
                vec![
                    PrimitiveArray::from_option_iter([Some(10i32), None, Some(20)]).into_array(),
                    PrimitiveArray::from_option_iter([Some(30i32), None, Some(40)]).into_array(),
                ],
                3,
                Validity::AllValid,
            )?,
            &mut ctx
        );

        // Nullable AllValid codes over NonNullable values: Pack dtype and structure stay intact.
        let all_valid_codes = PrimitiveArray::new(buffer![0u8, 1], Validity::AllValid).into_array();
        let dict_c = DictArray::try_new(all_valid_codes.clone(), buffer![1i32, 2].into_array())?
            .into_array();
        let dict_d =
            DictArray::try_new(all_valid_codes, buffer![3i32, 4].into_array())?.into_array();
        let packed_nonnull = ScalarFnArray::try_new(
            Pack.bind(PackOptions {
                names: names.clone(),
                nullability: Nullability::NonNullable,
            }),
            vec![dict_c.clone(), dict_d],
        )?
        .into_array();
        assert!(
            DictionaryScalarFnCodesPullUpRule
                .reduce_parent(dict_c.as_::<Dict>(), packed_nonnull.as_::<ScalarFn>(), 0)?
                .is_none()
        );
        let expected_dtype = packed_nonnull.dtype().clone();
        let optimized_nonnull = packed_nonnull.optimize_ctx(&SESSION)?;
        assert!(optimized_nonnull.is::<Struct>());
        assert_eq!(optimized_nonnull.dtype(), &expected_dtype);
        assert_arrays_eq!(
            optimized_nonnull,
            StructArray::try_new(
                names,
                vec![
                    PrimitiveArray::new(buffer![1i32, 2], Validity::AllValid).into_array(),
                    PrimitiveArray::new(buffer![3i32, 4], Validity::AllValid).into_array(),
                ],
                2,
                Validity::NonNullable,
            )?,
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn codes_pull_up_skips_non_strict_fn_with_nullable_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let all_valid_codes = PrimitiveArray::new(buffer![0u8, 1], Validity::AllValid).into_array();
        let lhs = DictArray::try_new(
            all_valid_codes.clone(),
            BoolArray::from_iter([true, false]).into_array(),
        )?
        .into_array();
        let rhs = DictArray::try_new(
            all_valid_codes,
            BoolArray::from_iter([false, true]).into_array(),
        )?
        .into_array();

        let expr = Boolean::try_new(lhs, rhs, BooleanOperator::And)?.into_array();
        let expected_dtype = expr.dtype().clone();
        let optimized = expr.optimize_ctx(&SESSION)?;
        assert_eq!(optimized.dtype(), &expected_dtype);
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([Some(false), Some(false)]),
            &mut ctx
        );
        Ok(())
    }
}
