// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::AsPrimitive;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayEq;
use crate::ArrayRef;
use crate::Canonical;
use crate::Columnar;
use crate::EqMode;
use crate::ExecutionCtx;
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
use crate::arrays::PrimitiveArray;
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
use crate::dtype::NativePType;
use crate::kernel::ExecuteParentKernel;
use crate::match_each_integer_ptype;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::optimizer::rules::ArrayReduceRule;
use crate::optimizer::rules::ReduceRuleSet;
use crate::scalar::Scalar;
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
        if array.values().len() <= 1 {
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

        if !can_push_down_scalar_fn(array, parent, child_idx) {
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

        let transformed_values = build_value_scalar_fn(array.values().clone(), parent, child_idx)?;
        let codes = array.codes().clone();

        // SAFETY: `codes` are unchanged and `transformed_values` has one entry per original
        // dictionary value, so code bounds and `all_values_referenced` remain valid. When
        // `!signature.is_strict()`, the guard above established that `codes` has no nulls.
        let dict = unsafe {
            wrap_pushed_down_dict(
                codes,
                transformed_values,
                array.has_all_values_referenced(),
                parent,
            )?
        };

        Ok(Some(dict))
    }
}

/// Compact a sparse dictionary at execution time and push a fallible scalar function down to the
/// referenced values.
///
/// [`DictionaryScalarFnValuesPushDownRule`] skips fallible functions when
/// `has_all_values_referenced()` is false because reduce rules cannot inspect codes to avoid
/// evaluating unreferenced entries. At execution time, scanning the codes lets us drop
/// unreferenced values and evaluate the scalar function once per distinct referenced value.
#[derive(Debug)]
pub(crate) struct DictSparseScalarFnKernel;

impl ExecuteParentKernel<Dict> for DictSparseScalarFnKernel {
    type Parent = AnyScalarFn;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Dict>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let signature = parent.scalar_fn().signature();

        // Infallible functions and dictionaries with all values referenced are already handled by
        // `DictionaryScalarFnValuesPushDownRule`.
        if array.has_all_values_referenced() || signature.is_infallible() {
            return Ok(None);
        }

        if !can_push_down_scalar_fn(array, parent, child_idx) {
            return Ok(None);
        }

        // Empty inputs are cheap to evaluate directly, and skipping the function would bypass
        // execution-time checks that run even on empty inputs.
        if array.is_empty() {
            return Ok(None);
        }

        // A strict function with a null constant sibling short-circuits to null without evaluating
        // the dictionary. Decline here so we do not execute codes or values unnecessarily.
        let has_null_constant_sibling = signature.is_strict()
            && parent
                .iter_children()
                .enumerate()
                .any(|(idx, child)| idx != child_idx && child.as_::<Constant>().scalar().is_null());
        if has_null_constant_sibling {
            return Ok(None);
        }

        let codes = array.codes().clone().execute::<PrimitiveArray>(ctx)?;
        if !codes.buffer_handle().is_on_host() {
            return Ok(None);
        }

        let codes_validity = codes.validity()?;
        let codes_mask = codes_validity.execute_mask(codes.len(), ctx)?;

        if !codes_mask.all_true() && !signature.is_strict() {
            return Ok(None);
        }

        if codes_mask.all_false() {
            let null_scalar = Scalar::null(parent.dtype().clone());
            return Ok(Some(
                ConstantArray::new(null_scalar, array.len()).into_array(),
            ));
        }

        let Some(compacted) =
            compact_dict_codes(&codes, &codes_validity, &codes_mask, array.values().len())
        else {
            return Ok(None);
        };

        let (new_codes, new_values) = match compacted {
            CompactedCodes::AllReferenced => (codes.into_array(), array.values().clone()),
            CompactedCodes::Compacted {
                referenced_indices,
                remapped_codes,
            } => {
                // Execute the gathered values to canonical so `ScalarFnArray` sees non-`Dict`
                // values and only referenced entries are passed to the fallible function.
                let values = array
                    .values()
                    .take(referenced_indices.into_array())?
                    .execute::<Canonical>(ctx)?
                    .into_array();
                (remapped_codes, values)
            }
        };

        let transformed_values = build_value_scalar_fn(new_values, parent, child_idx)?
            .execute::<Columnar>(ctx)?
            .into_array();

        // SAFETY: `compact_dict_codes` verified every valid code is in bounds and every value in
        // `new_values` (and thus `transformed_values`) is referenced by at least one valid code.
        // When `!signature.is_strict()`, the guard above verified `codes_mask.all_true()`.
        let dict = unsafe { wrap_pushed_down_dict(new_codes, transformed_values, true, parent)? };

        Ok(Some(dict))
    }
}

fn can_push_down_scalar_fn(
    array: ArrayView<'_, Dict>,
    parent: ArrayView<'_, ScalarFn>,
    child_idx: usize,
) -> bool {
    let scalar_fn = parent.scalar_fn();

    // Preserve pack expressions so exporters can unpack them later.
    if scalar_fn.is::<Pack>() {
        return false;
    }

    // CastReduceAdaptor handles casts eagerly. If it declines the rewrite, leave the cast on
    // the dictionary instead of creating a lazy cast over its values.
    if scalar_fn.is::<Cast>() {
        return false;
    }

    // A sliced dictionary can have more values than code rows. Do not increase the work in
    // that case.
    if array.values().len() > array.codes().len() {
        return false;
    }

    // TODO(ngates): Support dictionary siblings when their values match.
    parent
        .iter_children()
        .enumerate()
        .all(|(idx, child)| idx == child_idx || child.is::<Constant>())
}

fn build_value_scalar_fn(
    values: ArrayRef,
    parent: ArrayView<'_, ScalarFn>,
    child_idx: usize,
) -> VortexResult<ArrayRef> {
    let scalar_fn = parent.scalar_fn();
    let values_len = values.len();
    let mut value_children = Vec::with_capacity(parent.nchildren());

    for (idx, child) in parent.iter_children().enumerate() {
        if idx == child_idx {
            value_children.push(values.clone());
        } else {
            let scalar = child.as_::<Constant>().scalar().clone();
            value_children.push(ConstantArray::new(scalar, values_len).into_array());
        }
    }

    Ok(ScalarFnArray::try_new(scalar_fn.clone(), value_children)?.into_array())
}

/// Rebuild a dictionary around pushed-down scalar function values, stripping declared code
/// nullability when a non-strict function was pushed down over all-valid codes.
///
/// # Safety
///
/// The caller **must** ensure:
/// - Every valid code in `codes` is strictly less than `transformed_values.len()`.
/// - If `all_values_referenced` is `true`, every index in `0..transformed_values.len()` is
///   referenced by at least one valid code.
/// - If `!parent.scalar_fn().signature().is_strict()`, `codes` contains no nulls.
///
/// Violating code bounds can cause undefined behavior in downstream dictionary indexing; violating
/// `all_values_referenced` or non-strict code validity can produce incorrect results.
unsafe fn wrap_pushed_down_dict(
    codes: ArrayRef,
    transformed_values: ArrayRef,
    all_values_referenced: bool,
    parent: ArrayView<'_, ScalarFn>,
) -> VortexResult<ArrayRef> {
    // A non-strict function reaches this point only when the codes are all valid, but their
    // dtype may still be nullable. Remove that declared nullability while rebuilding the
    // dictionary, then cast its output to the function's declared dtype.
    if !parent.scalar_fn().signature().is_strict() && codes.dtype().is_nullable() {
        let non_nullable_codes = codes.cast(codes.dtype().as_nonnullable())?;

        // SAFETY: Upheld by this function's safety contract (`codes` has no nulls, all codes are
        // in bounds, and `all_values_referenced` holds).
        let transformed_dict = unsafe {
            DictArray::new_unchecked(non_nullable_codes, transformed_values)
                .set_all_values_referenced(all_values_referenced)
        };

        return transformed_dict.into_array().cast(parent.dtype().clone());
    }

    // SAFETY: Upheld by this function's safety contract (all valid codes are in bounds and
    // `all_values_referenced` holds).
    let transformed_dict = unsafe {
        DictArray::new_unchecked(codes, transformed_values)
            .set_all_values_referenced(all_values_referenced)
    };

    Ok(transformed_dict.into_array())
}

enum CompactedCodes {
    /// Every dictionary value index is referenced by at least one valid code.
    AllReferenced,
    /// Only a strict subset of dictionary values is referenced.
    Compacted {
        /// Original value indices in ascending order, one per referenced value.
        referenced_indices: Buffer<u32>,
        /// Remapped code array whose valid entries index into `referenced_indices`.
        remapped_codes: ArrayRef,
    },
}

fn compact_dict_codes(
    codes: &PrimitiveArray,
    codes_validity: &Validity,
    codes_mask: &Mask,
    values_len: usize,
) -> Option<CompactedCodes> {
    match_each_integer_ptype!(codes.ptype(), |P| {
        compact_codes(
            codes.as_slice::<P>(),
            codes_validity,
            codes_mask,
            values_len,
        )
    })
}

fn compact_codes<P>(
    codes: &[P],
    codes_validity: &Validity,
    codes_mask: &Mask,
    values_len: usize,
) -> Option<CompactedCodes>
where
    P: NativePType + AsPrimitive<usize>,
    u32: AsPrimitive<P>,
{
    if u32::try_from(values_len).is_err() {
        return None;
    }

    let words = mark_referenced_values(codes, codes_mask, values_len)?;

    let referenced_count: usize = words.iter().map(|w| w.count_ones() as usize).sum();
    if referenced_count == values_len {
        return Some(CompactedCodes::AllReferenced);
    }

    let mut referenced_indices = BufferMut::with_capacity(referenced_count);
    let mut ranks = vec![0u32; values_len];

    for (block, mut word) in words.into_iter().enumerate() {
        while word != 0 {
            let idx = block * 64 + word.trailing_zeros() as usize;
            let rank = u32::try_from(referenced_indices.len()).ok()?;
            ranks[idx] = rank;
            referenced_indices.push(u32::try_from(idx).ok()?);
            word &= word - 1;
        }
    }

    // Payloads at null positions can be out of bounds; validity masks their remapped codes.
    let remapped = Buffer::from_trusted_len_iter(
        codes
            .iter()
            .map(|code| ranks.get(code.as_()).copied().unwrap_or(0).as_()),
    );
    let remapped_codes = PrimitiveArray::new(remapped, codes_validity.clone()).into_array();

    Some(CompactedCodes::Compacted {
        referenced_indices: referenced_indices.freeze(),
        remapped_codes,
    })
}

/// Build a bitset of value indices referenced by valid codes. Returns `None` if any valid code is
/// out of bounds or if `validity` is all-false.
fn mark_referenced_values<P>(codes: &[P], validity: &Mask, values_len: usize) -> Option<Vec<u64>>
where
    P: NativePType + AsPrimitive<usize>,
{
    let mut words = vec![0u64; values_len.div_ceil(64)];

    match validity.bit_buffer() {
        AllOr::All => {
            for &code in codes {
                let idx = code.as_();
                if idx >= values_len {
                    return None;
                }
                words[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        AllOr::None => return None,
        AllOr::Some(bits) => {
            for i in bits.set_indices() {
                let idx = codes[i].as_();
                if idx >= values_len {
                    return None;
                }
                words[idx / 64] |= 1u64 << (idx % 64);
            }
        }
    }

    Some(words)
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

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::arrays::BoolArray;
    use crate::arrays::Chunked;
    use crate::arrays::ChunkedArray;
    use crate::arrays::Constant;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFnArray;
    use crate::arrays::chunked::ChunkedArrayExt;
    use crate::arrays::dict::DictArrayExt;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::dtype::Nullability;
    use crate::executor::VortexSessionExecute;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::boolean::Boolean;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::not::Not;
    use crate::scalar_fn::builtin::numeric::Numeric;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;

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

    /// Build a `dividend / Dict(codes, values)` expression for testing sparse dictionary pushdown.
    fn sparse_div_expr(
        dividend: Scalar,
        codes: ArrayRef,
        values: &[i32],
    ) -> VortexResult<ArrayRef> {
        let len = codes.len();
        let divisor = DictArray::try_new(
            codes,
            PrimitiveArray::from_iter(values.iter().copied()).into_array(),
        )?
        .into_array();
        let dividend = ConstantArray::new(dividend, len).into_array();

        Ok(Numeric::try_new(dividend, divisor, NumericOperator::Div)?.into_array())
    }

    #[track_caller]
    fn assert_compacted_dict(stepped: &ArrayRef, expected_values_len: usize) {
        let dict = stepped
            .as_opt::<Dict>()
            .unwrap_or_else(|| panic!("expected Dict after sparse pushdown, got {stepped}"));
        assert!(dict.has_all_values_referenced());
        assert_eq!(dict.values().len(), expected_values_len);
    }

    #[test]
    fn sparse_dict_scalar_fn_compacts_referenced_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expr = sparse_div_expr(
            Scalar::from(16i32),
            buffer![1u8, 2, 1, 2, 1].into_array(),
            &[0, 2, 4],
        )?;

        let stepped = expr.execute::<ArrayRef>(&mut ctx)?;
        assert_compacted_dict(&stepped, 2);
        assert_arrays_eq!(
            stepped,
            PrimitiveArray::from_iter([8i32, 4, 8, 4, 8]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn sparse_dict_scalar_fn_handles_null_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_option_iter([None, Some(1u8), None, Some(1)]).into_array();
        let expr = sparse_div_expr(Scalar::from(16i32), codes, &[0, 2])?;

        let stepped = expr.execute::<ArrayRef>(&mut ctx)?;
        assert_compacted_dict(&stepped, 1);
        assert_arrays_eq!(
            stepped,
            PrimitiveArray::from_option_iter([None, Some(8i32), None, Some(8)]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn sparse_dict_scalar_fn_all_null_codes_returns_null_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_option_iter([None::<u8>, None, None]).into_array();
        let expr = sparse_div_expr(Scalar::from(16i32), codes, &[0, 2])?;

        let stepped = expr.execute::<ArrayRef>(&mut ctx)?;
        assert!(
            stepped.is::<Constant>(),
            "expected all-null sparse dict to collapse to Constant, got {stepped}"
        );
        assert_arrays_eq!(
            stepped,
            PrimitiveArray::from_option_iter([None::<i32>, None, None]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn sparse_dict_scalar_fn_marks_all_referenced_without_compacting() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expr = sparse_div_expr(
            Scalar::from(16i32),
            buffer![0u8, 1, 0, 1].into_array(),
            &[2, 4],
        )?;

        let stepped = expr.execute::<ArrayRef>(&mut ctx)?;
        assert_compacted_dict(&stepped, 2);
        assert_arrays_eq!(
            stepped,
            PrimitiveArray::from_iter([8i32, 4, 8, 4]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn sparse_dict_scalar_fn_still_errors_on_referenced_invalid_value() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expr = sparse_div_expr(
            Scalar::from(16i32),
            buffer![0u8, 1, 0, 1].into_array(),
            &[0, 2],
        )?;

        let error = expr.execute::<Canonical>(&mut ctx).unwrap_err();
        assert!(error.to_string().contains("division by zero"));

        Ok(())
    }

    #[test]
    fn sparse_dict_scalar_fn_declines_on_null_constant_sibling() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expr = sparse_div_expr(
            Scalar::from(None::<i32>),
            buffer![0u8, 1, 0, 1].into_array(),
            &[0, 2],
        )?;

        assert_arrays_eq!(
            expr,
            PrimitiveArray::from_option_iter([None::<i32>, None, None, None]),
            &mut ctx
        );

        Ok(())
    }
}
