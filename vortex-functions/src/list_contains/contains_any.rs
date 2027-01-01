// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused multi-needle list membership predicate and OR-fusion rules.
//!
//! Disjunctions of `list_contains` predicates over the same list column with constant, non-null
//! needles and matching [`CompareMode`]:
//!
//! ```text
//! list_contains(x, lit(a)) OR list_contains(x, lit(b))
//! ```
//!
//! are semantically equivalent to testing whether each row of `x` contains any element of `{a, b}`:
//!
//! - If `x[i]` is null, both `list_contains` terms evaluate to `null`, and `null OR null = null`.
//! - If `x[i]` is non-null, each term evaluates to `true` or `false` (never `null`, because every
//!   needle is non-null), so the disjunction is `true` iff any element of `x[i]` equals at least
//!   one needle.
//!
//! [`ListContainsAny`] evaluates the element array once via [`ListContains`] against a shared
//! [`PreparedSet`] (automatically pushing through `Dict`, `Chunked`, `RunEnd`, and other element
//! kernels), then folds the element match bitmap per list in a single pass.

use std::borrow::Cow;
use std::fmt::Display;
use std::fmt::Formatter;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ReduceNodeValidity;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::scalar_fn::is_not_null_node;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::bound::or_collect;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use super::ListContains;
use super::PreparedSet;
use super::PreparedSetData;
use super::fold_lists;
use super::list_false_or_null;
use super::list_is_not_empty;
use super::membership_supports;
use super::normalize::FloatNormalization;
use super::validate_needle;

/// Threshold above which needle deduplication switches from linear scan to a hash set.
const DEDUP_HASH_THRESHOLD: usize = 16;

/// Options for [`ListContainsAny`]: a prepared set of non-null needles and the comparison mode.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListContainsAnyOptions {
    /// Non-null constant list of non-null needles prepared as a lookup set.
    needles: PreparedSetData,
    /// Outer nullability recorded from the fused needle dtypes so [`ListContainsAny::return_dtype`]
    /// preserves the exact nullability of the unfused `OR` and `Eq`/`Hash` distinguish options
    /// with different return nullabilities.
    needle_nullability: Nullability,
    compare_mode: CompareMode,
}

impl ListContainsAnyOptions {
    /// Builds options from a non-null list scalar whose elements are all non-null.
    ///
    /// # Errors
    ///
    /// Returns an error if `needles` is null, is not a list, contains any null element, or its
    /// element dtype lacks [`Claim::Eq`].
    pub fn try_new(needles: Scalar, compare_mode: CompareMode) -> VortexResult<Self> {
        let needles = PreparedSetData::try_new(needles)?;
        vortex_ensure!(
            !needles.has_null_element(),
            "list_contains_any needles must not contain null elements"
        );
        needles
            .element_dtype()
            .require_claim(Claim::Eq, "list_contains_any")?;
        let needle_nullability = needles.list().dtype().nullability();
        Ok(Self {
            needles,
            needle_nullability,
            compare_mode,
        })
    }

    /// The prepared set of non-null needles.
    pub fn needles(&self) -> &PreparedSetData {
        &self.needles
    }

    /// How list elements and needles compare floats, at the top level and in nested values.
    pub fn compare_mode(&self) -> CompareMode {
        self.compare_mode
    }
}

impl Display for ListContainsAnyOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "needles={}", self.needles)?;
        if !self.compare_mode.is_total_order() {
            write!(f, ", opts={}", self.compare_mode)?;
        }
        Ok(())
    }
}

/// Tests whether each row of a list array contains at least one element of a constant non-null
/// needle set.
///
/// Built at runtime by fusing `OR` disjunctions of [`ListContains`] predicates over the same list
/// input. Not serialized on the wire.
#[derive(Clone)]
pub struct ListContainsAny;

impl ListContainsAny {
    /// Creates a lazy `list_contains_any` array using total-order float comparisons.
    ///
    /// # Errors
    ///
    /// Returns an error if `needles` is invalid for [`ListContainsAnyOptions::try_new`] or `list`
    /// is not a list array with a matching element dtype.
    pub fn try_new(list: ArrayRef, needles: Scalar) -> VortexResult<ScalarFnArray> {
        Self::try_new_with_mode(list, needles, CompareMode::TOTAL_ORDER)
    }

    /// Creates a lazy `list_contains_any` array using `compare_mode`.
    ///
    /// # Errors
    ///
    /// Returns an error if `needles` is invalid for [`ListContainsAnyOptions::try_new`] or `list`
    /// is not a list array with a matching element dtype.
    pub fn try_new_with_mode(
        list: ArrayRef,
        needles: Scalar,
        compare_mode: CompareMode,
    ) -> VortexResult<ScalarFnArray> {
        let options = ListContainsAnyOptions::try_new(needles, compare_mode)?;
        Self::try_new_with_options(list, options)
    }

    /// Creates a lazy `list_contains_any` array from prebuilt [`ListContainsAnyOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if `list` is not a list array with a matching element dtype.
    pub fn try_new_with_options(
        list: ArrayRef,
        options: ListContainsAnyOptions,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(ListContainsAny.bind(options), [list])
    }
}

impl ScalarFnVTable for ListContainsAny {
    type Options = ListContainsAnyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.list.contains_any");
        *ID
    }

    fn arity(&self, _: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("list"),
            _ => unreachable!("Invalid child index {child_idx} for ListContainsAny"),
        }
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        write!(
            f,
            "{}({}, {}",
            self.id(),
            expr.display_child(0),
            options.needles
        )?;
        if !options.compare_mode.is_total_order() {
            write!(f, ", opts={}", options.compare_mode)?;
        }
        write!(f, ")")
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let DType::List(element_dtype, list_nullability) = &arg_dtypes[0] else {
            vortex_bail!(
                "Expected a List for list_contains_any, got {}",
                arg_dtypes[0]
            );
        };
        validate_needle(
            element_dtype,
            options.needles.element_dtype(),
            "list_contains_any",
        )?;

        Ok(DType::Bool(*list_nullability | options.needle_nullability))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [list] => membership_supports(list, options.needles.element_dtype()),
            _ => false,
        }
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let list = args.get(0)?;
        let return_dtype = self.return_dtype(options, &[list.dtype().clone()])?;

        execute_list_contains_any(&list, options, return_dtype.nullability(), ctx)
    }

    fn reduce<T: ReduceNode>(&self, options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let list = node.child(0);
        if !options.needles.element_dtype().holds(Claim::Eq) {
            return Ok(None);
        }

        let Some(list_scalar) = list.as_constant() else {
            return Ok(None);
        };
        let nullability = node.node_dtype()?.nullability();
        if list_scalar.is_null() {
            return Ok(Some(
                node.new_constant(Scalar::null(DType::Bool(nullability))),
            ));
        }

        let Some(elements) = list_scalar.as_list_opt().and_then(|l| l.elements()) else {
            return Ok(None);
        };
        if elements.is_empty() || options.needles.is_empty() {
            return Ok(Some(node.new_constant(Scalar::bool(false, nullability))));
        }

        if FloatNormalization::try_new(options.compare_mode, options.needles.element_dtype())?
            .is_identity()
            && let Some(needles) = options.needles.list().as_list().elements()
        {
            let contains = elements
                .iter()
                .any(|elem| !elem.is_null() && needles.iter().any(|needle| elem == needle));
            return Ok(Some(node.new_constant(Scalar::bool(contains, nullability))));
        }

        Ok(None)
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        // Every needle is non-null, so a row is valid iff the list itself is non-null.
        Ok(ReduceNodeValidity::Reduced(is_not_null_node(
            &node.child(0),
        )?))
    }

    fn is_strict(&self, _: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _: &Self::Options) -> bool {
        true
    }
}

fn execute_list_contains_any(
    array: &ArrayRef,
    options: &ListContainsAnyOptions,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if array.is_empty() {
        return Ok(BoolArray::new(BitBuffer::empty(), nullability.into()).into_array());
    }

    if array.all_invalid(ctx)? {
        return Ok(
            ConstantArray::new(Scalar::null(DType::Bool(nullability)), array.len()).into_array(),
        );
    }

    // If the list array is constant, evaluate a single row and broadcast.
    if array.len() > 1 && array.is::<Constant>() {
        let contains = execute_list_contains_any(&array.slice(0..1)?, options, nullability, ctx)?;
        return Ok(ConstantArray::new(contains.execute_scalar(0, ctx)?, array.len()).into_array());
    }

    let list_array = array.clone().execute::<ListViewArray>(ctx)?;

    let elems = list_array.elements();
    if elems.is_empty() || options.needles.is_empty() {
        return list_false_or_null(&list_array, nullability, ctx);
    }

    // Evaluate `elems IN needles` once via `ListContains` over the shared `PreparedSet`.
    // This reuses every needle encoding rule/kernel (e.g. `Dict` evaluates its dictionary values
    // once rather than per element) and then folds element matches per list in one pass.
    let needles = PreparedSet::new_array(options.needles.clone(), elems.len());
    let matching_elements =
        ListContains::try_new_with_mode(needles, elems.clone(), options.compare_mode)?.into_array();

    let mut matches = match matching_elements.execute::<Columnar>(ctx)? {
        Columnar::Constant(constant) => {
            return match constant.scalar().as_bool().value() {
                None | Some(false) => list_false_or_null(&list_array, nullability, ctx),
                Some(true) => list_is_not_empty(&list_array, nullability, ctx),
            };
        }
        Columnar::Canonical(canonical) => canonical.into_bool(),
    };

    // Null elements produce null comparisons with unspecified value bits; clear them before fold.
    let valid = matches.validity()?.execute_mask(matches.len(), ctx)?;
    if !valid.all_true() {
        matches = BoolArray::new(
            &matches.to_bit_buffer() & &valid.to_bit_buffer(),
            Validity::NonNullable,
        );
    }

    let list_matches = fold_lists(matches, &list_array, ctx)?;

    Ok(BoolArray::new(
        list_matches,
        list_array.validity()?.union_nullability(nullability),
    )
    .into_array())
}

/// Needles extracted from a [`ListContains`] or [`ListContainsAny`] term.
#[derive(Clone, Copy)]
enum NeedleTerms<'a> {
    Single(&'a Scalar),
    Set(&'a PreparedSetData),
}

impl<'a> NeedleTerms<'a> {
    fn element_dtype(self) -> DType {
        match self {
            NeedleTerms::Single(scalar) => scalar.dtype().as_nonnullable(),
            NeedleTerms::Set(set) => set.element_dtype().as_nonnullable(),
        }
    }

    fn nullability(self) -> Nullability {
        match self {
            NeedleTerms::Single(scalar) => scalar.dtype().nullability(),
            NeedleTerms::Set(set) => set.list().dtype().nullability(),
        }
    }

    fn count(self) -> usize {
        match self {
            NeedleTerms::Single(_) => 1,
            NeedleTerms::Set(set) => set
                .list()
                .as_list()
                .element_values()
                .map_or(0, |elems| elems.len()),
        }
    }
}

/// Merges two or more [`NeedleTerms`] with the same `compare_mode` into a single
/// [`ListContainsAnyOptions`], preserving combined nullability and deduplicating identical needles.
///
/// Returns `Ok(None)` if the terms have incompatible non-nullable element dtypes (for example,
/// structs differing in nested field nullability).
fn merge_needle_terms(
    terms: &[NeedleTerms<'_>],
    compare_mode: CompareMode,
) -> VortexResult<Option<ListContainsAnyOptions>> {
    debug_assert!(terms.len() >= 2);

    let elem_dtype = terms[0].element_dtype();
    if !elem_dtype.holds(Claim::Eq) {
        return Ok(None);
    }
    if terms[1..].iter().any(|t| t.element_dtype() != elem_dtype) {
        return Ok(None);
    }

    let combined_nullability = terms.iter().fold(Nullability::NonNullable, |acc, term| {
        acc | term.nullability()
    });
    let total_needles: usize = terms.iter().map(|t| t.count()).sum();
    let mut needles = Vec::with_capacity(total_needles);

    if total_needles <= DEDUP_HASH_THRESHOLD {
        for &term in terms {
            push_term_needles(term, &elem_dtype, |scalar| {
                if !needles.contains(&scalar) {
                    needles.push(scalar);
                }
            })?;
        }
    } else {
        let mut seen = HashSet::with_capacity(total_needles);
        for &term in terms {
            push_term_needles(term, &elem_dtype, |scalar| {
                if seen.insert(scalar.clone()) {
                    needles.push(scalar);
                }
            })?;
        }
    }

    let list_scalar = Scalar::list(elem_dtype, needles, combined_nullability);
    ListContainsAnyOptions::try_new(list_scalar, compare_mode).map(Some)
}

fn push_term_needles(
    term: NeedleTerms<'_>,
    elem_dtype: &DType,
    mut push: impl FnMut(Scalar),
) -> VortexResult<()> {
    match term {
        NeedleTerms::Single(scalar) => {
            push(scalar.cast(elem_dtype)?);
        }
        NeedleTerms::Set(set) => {
            if let Some(elements) = set.list().as_list().elements() {
                for elem in elements {
                    push(elem.cast(elem_dtype)?);
                }
            }
        }
    }
    Ok(())
}

/// Array-level parent-reduce rule that fuses `OR` disjunctions of [`ListContains`] /
/// [`ListContainsAny`] over the same list input into a single [`ListContainsAny`].
///
/// Flattens the `OR` tree iteratively in a single pass so multi-needle chains construct each
/// [`PreparedSetData`] once rather than quadratically, while treating any fallible disjunct as a
/// short-circuit barrier that preserves exact left-to-right error semantics.
#[derive(Debug)]
pub(super) struct ListContainsOrFusionRule;

impl ArrayParentReduceRule<ScalarFn> for ListContainsOrFusionRule {
    type Parent = ExactScalarFn<Boolean>;

    fn reduce_parent(
        &self,
        _child: ArrayView<'_, ScalarFn>,
        parent: ScalarFnArrayView<'_, Boolean>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Every fusible term (and any nested `OR` tree containing one) is a `ScalarFn`, so
        // checking only on `child_idx == 0` visits every fusible `OR` once.
        if child_idx != 0 || *parent.options != BooleanOperator::Or {
            return Ok(None);
        }

        let mut disjuncts = Vec::new();
        for child in parent.children() {
            collect_array_or_disjuncts(child, &mut disjuncts);
        }

        let mut replacements: Vec<Option<Option<ArrayRef>>> = vec![None; disjuncts.len()];
        let mut any_fused = false;

        // Partition disjuncts into contiguous runs separated by fallible subexpressions so we
        // never move a predicate across a short-circuiting fallible operand.
        let mut seg_start = 0;
        while seg_start < disjuncts.len() {
            if !is_infallible_array(&disjuncts[seg_start]) {
                seg_start += 1;
                continue;
            }
            let mut seg_end = seg_start + 1;
            while seg_end < disjuncts.len() && is_infallible_array(&disjuncts[seg_end]) {
                seg_end += 1;
            }

            if seg_end - seg_start >= 2 {
                let mut groups: Vec<(ArrayTerm<'_>, Vec<usize>)> = Vec::new();
                for (offset, disjunct) in disjuncts[seg_start..seg_end].iter().enumerate() {
                    let idx = seg_start + offset;
                    let Some(term) = extract_array_term(disjunct) else {
                        continue;
                    };
                    if let Some((_, indices)) = groups.iter_mut().find(|(rep, _)| {
                        rep.compare_mode == term.compare_mode
                            && rep.needles.element_dtype() == term.needles.element_dtype()
                            && same_array_expr(rep.list, term.list)
                    }) {
                        indices.push(idx);
                    } else {
                        groups.push((term, vec![idx]));
                    }
                }

                for (rep, indices) in groups {
                    if indices.len() < 2 {
                        continue;
                    }
                    let needle_terms: Vec<_> = indices
                        .iter()
                        .map(|&idx| {
                            extract_array_term(&disjuncts[idx])
                                .vortex_expect("grouped index has an extracted term")
                                .needles
                        })
                        .collect();
                    let Some(options) = merge_needle_terms(&needle_terms, rep.compare_mode)? else {
                        continue;
                    };
                    let fused = ListContainsAny::try_new_with_options(rep.list.clone(), options)?
                        .into_array();
                    replacements[indices[0]] = Some(Some(fused));
                    for &drop_idx in &indices[1..] {
                        replacements[drop_idx] = Some(None);
                    }
                    any_fused = true;
                }
            }

            seg_start = seg_end;
        }

        if !any_fused {
            return Ok(None);
        }

        let mut surviving = Vec::with_capacity(disjuncts.len());
        for (disjunct, replacement) in disjuncts.into_iter().zip(replacements) {
            match replacement {
                None => surviving.push(disjunct),
                Some(Some(fused)) => surviving.push(fused),
                Some(None) => {}
            }
        }

        or_collect_arrays(surviving).map(Some)
    }
}

struct ArrayTerm<'a> {
    list: &'a ArrayRef,
    compare_mode: CompareMode,
    needles: NeedleTerms<'a>,
}

fn extract_array_term(array: &ArrayRef) -> Option<ArrayTerm<'_>> {
    let scalar_fn = array.as_opt::<ScalarFn>()?;
    let func = scalar_fn.data().scalar_fn();
    let slots = array.slots();

    if let Some(&compare_mode) = func.as_opt::<ListContains>() {
        let list = slots[0].as_ref()?;
        if !matches!(list.dtype(), DType::List(..)) {
            return None;
        }
        let needle = slots[1].as_ref()?.as_constant()?;
        if needle.is_null() {
            return None;
        }
        return Some(ArrayTerm {
            list,
            compare_mode,
            needles: NeedleTerms::Single(needle),
        });
    }

    if let Some(options) = func.as_opt::<ListContainsAny>() {
        let list = slots[0].as_ref()?;
        return Some(ArrayTerm {
            list,
            compare_mode: options.compare_mode,
            needles: NeedleTerms::Set(&options.needles),
        });
    }

    None
}

fn as_or_children(array: &ArrayRef) -> Option<(&ArrayRef, &ArrayRef)> {
    let scalar_fn = array.as_opt::<ScalarFn>()?;
    if scalar_fn.data().scalar_fn().as_opt::<Boolean>() == Some(&BooleanOperator::Or) {
        let slots = array.slots();
        Some((slots[0].as_ref()?, slots[1].as_ref()?))
    } else {
        None
    }
}

fn collect_array_or_disjuncts(array: ArrayRef, out: &mut Vec<ArrayRef>) {
    let mut pending = vec![array];
    while let Some(node) = pending.pop() {
        if let Some((lhs, rhs)) = as_or_children(&node) {
            pending.push(rhs.clone());
            pending.push(lhs.clone());
        } else {
            out.push(node);
        }
    }
}

fn or_collect_arrays(mut items: Vec<ArrayRef>) -> VortexResult<ArrayRef> {
    debug_assert!(!items.is_empty());
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some(lhs) = iter.next() {
            match iter.next() {
                Some(rhs) => next.push(lhs.boolean(rhs, BooleanOperator::Or)?),
                None => next.push(lhs),
            }
        }
        items = next;
    }
    Ok(items
        .into_iter()
        .next()
        .vortex_expect("OR tree always has at least one surviving disjunct"))
}

/// Returns whether every scalar function reachable from `array` is infallible, conservatively
/// returning `false` if traversal exceeds a small node budget to keep optimization linear on DAGs.
fn is_infallible_array(array: &ArrayRef) -> bool {
    const MAX_VISITS: usize = 256;
    let mut seen = HashSet::new();
    let mut stack = vec![array.clone()];
    let mut visits = 0usize;

    while let Some(node) = stack.pop() {
        visits += 1;
        if visits > MAX_VISITS {
            return false;
        }
        if let Some(scalar_fn) = node.as_opt::<ScalarFn>() {
            let ptr = std::ptr::from_ref(scalar_fn.data()) as usize;
            if !seen.insert(ptr) {
                continue;
            }
            if !scalar_fn.scalar_fn().signature().is_infallible() {
                return false;
            }
        }
        for child in node.children_iter() {
            stack.push(child.clone());
        }
    }
    true
}

/// Returns whether every node in `expr` is infallible.
fn is_infallible_expr(expr: &BoundExpression) -> bool {
    let mut stack = vec![expr];
    while let Some(node) = stack.pop() {
        if let Some(scalar_fn) = node.as_scalar()
            && !scalar_fn.signature().is_infallible()
        {
            return false;
        }
        for child in node.children() {
            stack.push(child);
        }
    }
    true
}

/// Structural identity check for array expressions without reading buffers.
///
/// Two arrays match if they are pointer-equal, or if they have identical exact dtypes (including
/// nullability) and both are `ScalarFnArray`s with equal functions and recursively matching
/// children. Pair memoization bounds traversal on shared DAGs.
fn same_array_expr(a: &ArrayRef, b: &ArrayRef) -> bool {
    let mut seen = HashSet::new();
    same_array_expr_memo(a, b, &mut seen)
}

fn same_array_expr_memo(a: &ArrayRef, b: &ArrayRef, seen: &mut HashSet<(usize, usize)>) -> bool {
    if ArrayRef::ptr_eq(a, b) {
        return true;
    }
    if a.dtype() != b.dtype() {
        return false;
    }
    if let (Some(a_fn), Some(b_fn)) = (a.as_opt::<ScalarFn>(), b.as_opt::<ScalarFn>()) {
        let pair = (
            std::ptr::from_ref(a_fn.data()) as usize,
            std::ptr::from_ref(b_fn.data()) as usize,
        );
        if !seen.insert(pair) {
            return true;
        }
        return a_fn.scalar_fn() == b_fn.scalar_fn()
            && a_fn.nchildren() == b_fn.nchildren()
            && a_fn
                .iter_children()
                .zip(b_fn.iter_children())
                .all(|(ac, bc)| same_array_expr_memo(ac, bc, seen));
    }
    false
}

/// Fuses disjunctions of [`ListContains`] predicates over the same list expression within `expr`
/// into single [`ListContainsAny`] nodes sharing a [`PreparedSet`].
///
/// Like [`find_between`](crate::between::find_between), this pass runs once on a scan filter so
/// that the resulting [`PreparedSetData`] is constructed once per scan and shared across all
/// batches, and non-adjacent disjuncts in an `OR` tree are merged in a single linear pass.
/// Subtrees without a match keep their identity.
pub fn fuse_list_contains_or(expr: BoundExpression) -> VortexResult<BoundExpression> {
    Ok(try_fuse_list_contains_or(&expr)?.unwrap_or(expr))
}

fn try_fuse_list_contains_or(expr: &BoundExpression) -> VortexResult<Option<BoundExpression>> {
    if is_or(expr) {
        return fuse_or_tree(expr);
    }

    let children = expr.children();
    let mut new_children: Option<Vec<BoundExpression>> = None;
    for (idx, child) in children.iter().enumerate() {
        if let Some(rewritten) = try_fuse_list_contains_or(child)? {
            new_children
                .get_or_insert_with(|| children[..idx].to_vec())
                .push(rewritten);
        } else if let Some(new_children) = new_children.as_mut() {
            new_children.push(child.clone());
        }
    }

    new_children
        .map(|children| expr.clone().with_children(children))
        .transpose()
}

fn fuse_or_tree(expr: &BoundExpression) -> VortexResult<Option<BoundExpression>> {
    let mut raw_disjuncts = Vec::new();
    collect_or_disjuncts(expr, &mut raw_disjuncts);

    let mut any_child_changed = false;
    let mut disjuncts: Vec<Cow<'_, BoundExpression>> = Vec::with_capacity(raw_disjuncts.len());
    for raw in raw_disjuncts {
        if let Some(rewritten) = try_fuse_list_contains_or(raw)? {
            any_child_changed = true;
            disjuncts.push(Cow::Owned(rewritten));
        } else {
            disjuncts.push(Cow::Borrowed(raw));
        }
    }

    // Group fusible disjuncts by `(list_expr, compare_mode, non_null_elem_dtype)` within each
    // contiguous infallible segment, treating fallible disjuncts as short-circuit barriers.
    let mut replacements: Vec<Option<Option<BoundExpression>>> = vec![None; disjuncts.len()];
    let mut any_fused = false;

    let mut seg_start = 0;
    while seg_start < disjuncts.len() {
        if !is_infallible_expr(disjuncts[seg_start].as_ref()) {
            seg_start += 1;
            continue;
        }
        let mut seg_end = seg_start + 1;
        while seg_end < disjuncts.len() && is_infallible_expr(disjuncts[seg_end].as_ref()) {
            seg_end += 1;
        }

        if seg_end - seg_start >= 2 {
            let mut group_indices: HashMap<(&BoundExpression, CompareMode, DType), usize> =
                HashMap::new();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut extracted: Vec<Option<ExprTerm<'_>>> = Vec::with_capacity(seg_end - seg_start);

            for (offset, disjunct) in disjuncts[seg_start..seg_end].iter().enumerate() {
                let idx = seg_start + offset;
                let term = extract_expr_term(disjunct.as_ref());
                if let Some(term_ref) = &term {
                    let key = (
                        term_ref.list,
                        term_ref.compare_mode,
                        term_ref.needles.element_dtype(),
                    );
                    let group_idx = match group_indices.get(&key) {
                        Some(&group_idx) => group_idx,
                        None => {
                            let group_idx = groups.len();
                            group_indices.insert(key, group_idx);
                            groups.push(Vec::new());
                            group_idx
                        }
                    };
                    groups[group_idx].push(idx);
                }
                extracted.push(term);
            }

            for indices in groups {
                if indices.len() < 2 {
                    continue;
                }
                let first_term = extracted[indices[0] - seg_start]
                    .as_ref()
                    .vortex_expect("grouped index has an extracted term");
                let needle_terms: Vec<_> = indices
                    .iter()
                    .map(|&idx| {
                        extracted[idx - seg_start]
                            .as_ref()
                            .vortex_expect("grouped index has an extracted term")
                            .needles
                    })
                    .collect();

                let Some(options) = merge_needle_terms(&needle_terms, first_term.compare_mode)?
                else {
                    continue;
                };

                let Ok(fused) =
                    ListContainsAny.try_new_bound_expr(options, [first_term.list.clone()])
                else {
                    continue;
                };

                replacements[indices[0]] = Some(Some(fused));
                for &drop_idx in &indices[1..] {
                    replacements[drop_idx] = Some(None);
                }
                any_fused = true;
            }
        }

        seg_start = seg_end;
    }

    if !any_fused && !any_child_changed {
        return Ok(None);
    }

    let mut surviving = Vec::with_capacity(disjuncts.len());
    for (disjunct, replacement) in disjuncts.into_iter().zip(replacements) {
        match replacement {
            None => surviving.push(disjunct.into_owned()),
            Some(Some(fused)) => surviving.push(fused),
            Some(None) => {}
        }
    }

    // Preserve left-to-right order without turning a wide filter into a linear chain.
    Ok(or_collect(surviving))
}

struct ExprTerm<'a> {
    list: &'a BoundExpression,
    compare_mode: CompareMode,
    needles: NeedleTerms<'a>,
}

fn extract_expr_term(expr: &BoundExpression) -> Option<ExprTerm<'_>> {
    if let Some(&compare_mode) = expr.as_opt::<ListContains>() {
        let list = expr.child(0);
        if !matches!(list.dtype(), DType::List(..)) {
            return None;
        }
        let needle = expr.child(1).as_opt::<Literal>()?;
        if needle.is_null() {
            return None;
        }
        return Some(ExprTerm {
            list,
            compare_mode,
            needles: NeedleTerms::Single(needle),
        });
    }

    if let Some(options) = expr.as_opt::<ListContainsAny>() {
        return Some(ExprTerm {
            list: expr.child(0),
            compare_mode: options.compare_mode,
            needles: NeedleTerms::Set(&options.needles),
        });
    }

    None
}

fn is_or(expr: &BoundExpression) -> bool {
    expr.as_opt::<Boolean>() == Some(&BooleanOperator::Or)
}

fn collect_or_disjuncts<'a>(expr: &'a BoundExpression, out: &mut Vec<&'a BoundExpression>) {
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if is_or(node) {
            pending.push(node.child(1));
            pending.push(node.child(0));
        } else {
            out.push(node);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::ScalarFn;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::boolean::Boolean;
    use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::and;
    use vortex_expr::col;
    use vortex_expr::eq;
    use vortex_expr::lit;
    use vortex_expr::not;
    use vortex_expr::or;
    use vortex_session::VortexSession;

    use super::ListContainsAny;
    use super::fuse_list_contains_or;
    use crate::expr::list_contains;
    use crate::expr::list_contains_with_mode;
    use crate::list_contains::ListContains;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    });

    /// Reference evaluation: executes each `ListContains` term independently to a canonical
    /// `BoolArray` and combines the resulting boolean arrays with Kleene `OR`, bypassing OR-fusion.
    fn eval_unfused_or(
        list: &ArrayRef,
        needles: &[Scalar],
        mode: CompareMode,
    ) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut iter = needles.iter();
        let first = iter.next().expect("needles must be non-empty");
        let mut acc = ListContains::try_new_with_mode(
            list.clone(),
            ConstantArray::new(first.clone(), list.len()).into_array(),
            mode,
        )?
        .into_array()
        .execute::<BoolArray>(&mut ctx)?
        .into_array();

        for needle in iter {
            let next = ListContains::try_new_with_mode(
                list.clone(),
                ConstantArray::new(needle.clone(), list.len()).into_array(),
                mode,
            )?
            .into_array()
            .execute::<BoolArray>(&mut ctx)?
            .into_array();
            acc = acc
                .boolean(next, BooleanOperator::Or)?
                .execute::<BoolArray>(&mut ctx)?
                .into_array();
        }
        Ok(acc)
    }

    fn utf8_scope() -> DType {
        let list_utf8 = DType::List(
            Arc::new(DType::Utf8(Nullability::Nullable)),
            Nullability::Nullable,
        );
        DType::Struct(
            StructFields::new(
                ["keywords", "other_tags", "flag"].into(),
                vec![
                    list_utf8.clone(),
                    list_utf8,
                    DType::Bool(Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        )
    }

    fn sample_keywords_list_view() -> VortexResult<ArrayRef> {
        // Rows:
        // 0: ["apple", "banana"]
        // 1: [] (empty)
        // 2: null (null list)
        // 3: [null, "nvidia", "nvidia"] (null elem + duplicate match)
        // 4: ["cherry", "date"] (no match)
        // 5: [null] (only null elem)
        let elements = VarBinViewArray::from_iter_nullable_str([
            Some("apple"),
            Some("banana"),
            None,
            Some("nvidia"),
            Some("nvidia"),
            Some("cherry"),
            Some("date"),
            None,
        ])
        .into_array();
        let offsets = buffer![0u32, 2, 2, 2, 5, 7].into_array();
        let sizes = buffer![2u32, 0, 0, 3, 2, 1].into_array();
        let validity = Validity::from_iter([true, true, false, true, true, true]);
        let mut ctx = SESSION.create_execution_ctx();
        Ok(ListViewArray::try_new(elements, offsets, sizes, validity, &mut ctx)?.into_array())
    }

    fn sample_dict_keywords_list_view() -> VortexResult<ArrayRef> {
        // Dictionary-encoded elements with 4 distinct values, plus a null code.
        let dict_values =
            VarBinViewArray::from_iter_str(["apple", "banana", "nvidia", "cherry"]).into_array();
        let codes = PrimitiveArray::from_option_iter([
            Some(0u32), // "apple"
            Some(1),    // "banana"
            None,       // null
            Some(2),    // "nvidia"
            Some(2),    // "nvidia"
            Some(3),    // "cherry"
            None,       // null
        ])
        .into_array();
        let elements = DictArray::try_new(codes, dict_values)?.into_array();
        let offsets = buffer![0u32, 2, 2, 2, 5, 6].into_array();
        let sizes = buffer![2u32, 0, 0, 3, 1, 1].into_array();
        let validity = Validity::from_iter([true, true, false, true, true, true]);
        let mut ctx = SESSION.create_execution_ctx();
        Ok(ListViewArray::try_new(elements, offsets, sizes, validity, &mut ctx)?.into_array())
    }

    fn sample_keywords_list_array() -> VortexResult<ArrayRef> {
        let elements = VarBinViewArray::from_iter_nullable_str([
            Some("apple"),
            Some("banana"),
            None,
            Some("nvidia"),
            Some("nvidia"),
            Some("cherry"),
            Some("date"),
            None,
        ])
        .into_array();
        let offsets = buffer![0u32, 2, 2, 2, 5, 7, 8].into_array();
        let validity = Validity::from_iter([true, true, false, true, true, true]);
        let mut ctx = SESSION.create_execution_ctx();
        Ok(ListArray::try_new(elements, offsets, validity, &mut ctx)?.into_array())
    }

    #[test]
    fn array_optimizer_fuses_two_way_and_three_way_or() -> VortexResult<()> {
        let list = sample_keywords_list_view()?;
        let apple = ConstantArray::new(Scalar::utf8("apple", Nullability::NonNullable), list.len())
            .into_array();
        let nvidia =
            ConstantArray::new(Scalar::utf8("nvidia", Nullability::NonNullable), list.len())
                .into_array();
        let cherry =
            ConstantArray::new(Scalar::utf8("cherry", Nullability::NonNullable), list.len())
                .into_array();

        let lc_apple = ListContains::try_new(list.clone(), apple)?.into_array();
        let lc_nvidia = ListContains::try_new(list.clone(), nvidia)?.into_array();
        let lc_cherry = ListContains::try_new(list.clone(), cherry)?.into_array();

        // 2-way OR fuses to a single ListContainsAny.
        let two_way = lc_apple.boolean(lc_nvidia.clone(), BooleanOperator::Or)?;
        let opt_two = two_way.optimize_ctx(&SESSION)?;
        let fn_two = opt_two.as_::<ScalarFn>();
        let opts_two = fn_two
            .scalar_fn()
            .as_opt::<ListContainsAny>()
            .expect("2-way OR should fuse into ListContainsAny");
        assert_eq!(opts_two.needles().list().as_list().len(), 2);

        // 3-way left-nested `(a | b) | c` fuses to a single ListContainsAny with 3 needles.
        let three_left = two_way.boolean(lc_cherry.clone(), BooleanOperator::Or)?;
        let opt_three_left = three_left.optimize_ctx(&SESSION)?;
        let fn_three_left = opt_three_left.as_::<ScalarFn>();
        let opts_three_left = fn_three_left
            .scalar_fn()
            .as_opt::<ListContainsAny>()
            .expect("3-way left-nested OR should fuse into ListContainsAny");
        assert_eq!(opts_three_left.needles().list().as_list().len(), 3);

        // 3-way right-nested `a | (b | c)` fuses to a single ListContainsAny with 3 needles.
        let three_right = lc_apple.boolean(
            lc_nvidia.boolean(lc_cherry, BooleanOperator::Or)?,
            BooleanOperator::Or,
        )?;
        let opt_three_right = three_right.optimize_ctx(&SESSION)?;
        let fn_three_right = opt_three_right.as_::<ScalarFn>();
        let opts_three_right = fn_three_right
            .scalar_fn()
            .as_opt::<ListContainsAny>()
            .expect("3-way right-nested OR should fuse into ListContainsAny");
        assert_eq!(opts_three_right.needles().list().as_list().len(), 3);

        let mut ctx = SESSION.create_execution_ctx();
        let expected_two = eval_unfused_or(
            &list,
            &[
                Scalar::utf8("apple", Nullability::NonNullable),
                Scalar::utf8("nvidia", Nullability::NonNullable),
            ],
            CompareMode::TOTAL_ORDER,
        )?;
        assert_arrays_eq!(opt_two, expected_two, &mut ctx);

        let expected_three = eval_unfused_or(
            &list,
            &[
                Scalar::utf8("apple", Nullability::NonNullable),
                Scalar::utf8("nvidia", Nullability::NonNullable),
                Scalar::utf8("cherry", Nullability::NonNullable),
            ],
            CompareMode::TOTAL_ORDER,
        )?;
        assert_arrays_eq!(opt_three_left, expected_three, &mut ctx);
        assert_arrays_eq!(opt_three_right, expected_three, &mut ctx);
        Ok(())
    }

    #[test]
    fn array_optimizer_fuses_struct_apply_expression() -> VortexResult<()> {
        let list = sample_dict_keywords_list_view()?;
        let batch = StructArray::from_fields(&[("keywords", list)])?.into_array();

        let expr = or(
            or(
                list_contains(col("keywords"), lit("apple")),
                list_contains(col("keywords"), lit("nvidia")),
            ),
            list_contains(col("keywords"), lit("missing")),
        );

        let applied = batch.apply(&expr)?;
        let optimized = applied.optimize_ctx(&SESSION)?;
        assert!(
            optimized
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().is::<ListContainsAny>()),
            "expected struct apply OR to fuse into ListContainsAny, got {optimized:?}"
        );

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
                Some(false)
            ]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn wide_or_preserves_order_and_rebuilds_a_balanced_tree() -> VortexResult<()> {
        use vortex_expr::bound::or as bound_or;

        let scope = utf8_scope();
        let flag = col("flag").bind(&scope)?;
        let mut expr = list_contains(col("keywords"), lit("apple")).bind(&scope)?;
        for _ in 0..4095 {
            expr = bound_or(expr, flag.clone());
        }
        expr = bound_or(
            expr,
            list_contains(col("keywords"), lit("pear")).bind(&scope)?,
        );
        let fused = fuse_list_contains_or(expr)?;
        let mut pending = vec![(&fused, 0)];
        let mut leaves = 0;
        while let Some((node, depth)) = pending.pop() {
            assert!(depth <= 12);
            if super::is_or(node) {
                pending.push((node.child(1), depth + 1));
                pending.push((node.child(0), depth + 1));
            } else {
                if leaves == 0 {
                    assert!(node.is::<ListContainsAny>());
                } else {
                    assert_eq!(node, &flag);
                }
                leaves += 1;
            }
        }
        assert_eq!(leaves, 4096);
        Ok(())
    }

    #[test]
    fn expr_pass_fuses_two_way_three_way_and_non_adjacent_disjuncts() -> VortexResult<()> {
        let scope = utf8_scope();

        // 2-way OR
        let expr2 = or(
            list_contains(col("keywords"), lit("apple")),
            list_contains(col("keywords"), lit("nvidia")),
        )
        .bind(&scope)?;
        let fused2 = fuse_list_contains_or(expr2)?;
        let opts2 = fused2
            .as_opt::<ListContainsAny>()
            .expect("2-way OR should fuse into ListContainsAny");
        assert_eq!(opts2.needles().list().as_list().len(), 2);

        // 3-way OR with duplicate needle deduplicated
        let expr3 = or(
            or(
                list_contains(col("keywords"), lit("apple")),
                list_contains(col("keywords"), lit("nvidia")),
            ),
            or(
                list_contains(col("keywords"), lit("cherry")),
                list_contains(col("keywords"), lit("apple")),
            ),
        )
        .bind(&scope)?;
        let fused3 = fuse_list_contains_or(expr3)?;
        let opts3 = fused3
            .as_opt::<ListContainsAny>()
            .expect("3-way OR should fuse into ListContainsAny");
        assert_eq!(opts3.needles().list().as_list().len(), 3);

        // Non-adjacent disjuncts mixed with another predicate and another column:
        // (flag | lc(keywords, "a")) | (lc(other_tags, "x") | lc(keywords, "b")) | lc(other_tags, "y")
        let mixed = or(
            or(
                or(col("flag"), list_contains(col("keywords"), lit("apple"))),
                or(
                    list_contains(col("other_tags"), lit("x")),
                    list_contains(col("keywords"), lit("nvidia")),
                ),
            ),
            list_contains(col("other_tags"), lit("y")),
        )
        .bind(&scope)?;
        let fused_mixed = fuse_list_contains_or(mixed)?;
        // Should be `(flag | ListContainsAny(keywords, [apple, nvidia])) | ListContainsAny(other_tags, [x, y])`
        assert!(fused_mixed.as_opt::<Boolean>() == Some(&BooleanOperator::Or));
        assert!(fused_mixed.child(1).is::<ListContainsAny>());
        assert!(fused_mixed.child(0).child(1).is::<ListContainsAny>());
        assert_eq!(fused_mixed.child(0).child(0), &col("flag").bind(&scope)?);

        // Nested inside AND and NOT
        let nested = and(
            not(or(
                list_contains(col("keywords"), lit("apple")),
                list_contains(col("keywords"), lit("nvidia")),
            )),
            eq(col("flag"), lit(true)),
        )
        .bind(&scope)?;
        let fused_nested = fuse_list_contains_or(nested)?;
        assert!(fused_nested.child(0).child(0).is::<ListContainsAny>());

        Ok(())
    }

    #[test]
    fn does_not_fuse_null_needle_or_different_compare_modes_or_different_columns()
    -> VortexResult<()> {
        let scope = utf8_scope();

        // Null needle must NOT fuse (Kleene OR: `null | false = null`, not `false`).
        let null_utf8 = lit(Scalar::null(DType::Utf8(Nullability::Nullable)));
        let expr_null = or(
            list_contains(col("keywords"), null_utf8.clone()),
            list_contains(col("keywords"), lit("apple")),
        )
        .bind(&scope)?;
        let fused_null = fuse_list_contains_or(expr_null.clone())?;
        assert_eq!(fused_null, expr_null);

        // Check execution semantics with null needle on actual data too!
        let list = sample_keywords_list_view()?;
        let batch = StructArray::from_fields(&[("keywords", list)])?.into_array();
        let arr_null = batch
            .apply(&or(
                list_contains(col("keywords"), null_utf8),
                list_contains(col("keywords"), lit("apple")),
            ))?
            .optimize_ctx(&SESSION)?;
        assert!(
            arr_null
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().as_opt::<Boolean>() == Some(&BooleanOperator::Or)),
            "OR with null needle must not fuse"
        );
        let mut ctx = SESSION.create_execution_ctx();
        // Row 0: ["apple", "banana"] -> null | true = true
        // Row 1: [] -> false | false = false
        // Row 2: null -> null | null = null
        // Row 3: [null, "nvidia", "nvidia"] -> null | false = null
        // Row 4: ["cherry", "date"] -> null | false = null
        // Row 5: [null] -> null | false = null
        assert_arrays_eq!(
            arr_null,
            BoolArray::from_iter([Some(true), Some(false), None, None, None, None]),
            &mut ctx
        );

        // Different compare modes must NOT fuse.
        let float_scope = DType::Struct(
            StructFields::new(
                ["nums"].into(),
                vec![DType::List(
                    Arc::new(DType::Primitive(PType::F64, Nullability::NonNullable)),
                    Nullability::NonNullable,
                )],
            ),
            Nullability::NonNullable,
        );
        let diff_modes = or(
            list_contains_with_mode(col("nums"), lit(-0.0f64), CompareMode::TOTAL_ORDER),
            list_contains_with_mode(
                col("nums"),
                lit(1.0f64),
                CompareMode::new(FloatOrder::ZerosEqual),
            ),
        )
        .bind(&float_scope)?;
        assert_eq!(fuse_list_contains_or(diff_modes.clone())?, diff_modes);

        let nums_list = ListViewArray::try_new(
            buffer![0.0f64, 2.0f64].into_array(),
            buffer![0u32].into_array(),
            buffer![2u32].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let lc1 = ListContains::try_new_with_mode(
            nums_list.clone(),
            ConstantArray::new(-0.0f64, 1).into_array(),
            CompareMode::TOTAL_ORDER,
        )?
        .into_array();
        let lc2 = ListContains::try_new_with_mode(
            nums_list,
            ConstantArray::new(1.0f64, 1).into_array(),
            CompareMode::new(FloatOrder::ZerosEqual),
        )?
        .into_array();
        let diff_arr = lc1
            .boolean(lc2, BooleanOperator::Or)?
            .optimize_ctx(&SESSION)?;
        assert!(
            diff_arr
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().as_opt::<Boolean>() == Some(&BooleanOperator::Or))
        );

        // Different columns must NOT fuse.
        let diff_cols = or(
            list_contains(col("keywords"), lit("apple")),
            list_contains(col("other_tags"), lit("nvidia")),
        )
        .bind(&scope)?;
        assert_eq!(fuse_list_contains_or(diff_cols.clone())?, diff_cols);

        // AND must NOT fuse.
        let and_expr = and(
            list_contains(col("keywords"), lit("apple")),
            list_contains(col("keywords"), lit("nvidia")),
        )
        .bind(&scope)?;
        assert_eq!(fuse_list_contains_or(and_expr.clone())?, and_expr);

        Ok(())
    }

    #[rstest]
    #[case::list_view(sample_keywords_list_view)]
    #[case::dict_elements(sample_dict_keywords_list_view)]
    #[case::list_array(sample_keywords_list_array)]
    fn equivalence_across_list_encodings(
        #[case] make_list: fn() -> VortexResult<ArrayRef>,
    ) -> VortexResult<()> {
        let list = make_list()?;
        let mut ctx = SESSION.create_execution_ctx();
        let needle_sets: &[&[&str]] = &[
            &["apple", "nvidia"],
            &["missing1", "missing2"],
            &["apple", "banana", "nvidia", "cherry", "date"],
            &["nvidia", "nvidia"],
        ];

        for &set in needle_sets {
            let scalars: Vec<Scalar> = set
                .iter()
                .map(|s| Scalar::utf8(*s, Nullability::NonNullable))
                .collect();
            let expected = eval_unfused_or(&list, &scalars, CompareMode::TOTAL_ORDER)?;

            let mut expr_arr = ListContains::try_new(
                list.clone(),
                ConstantArray::new(scalars[0].clone(), list.len()).into_array(),
            )?
            .into_array();
            for s in &scalars[1..] {
                let next = ListContains::try_new(
                    list.clone(),
                    ConstantArray::new(s.clone(), list.len()).into_array(),
                )?
                .into_array();
                expr_arr = expr_arr.boolean(next, BooleanOperator::Or)?;
            }

            let optimized = expr_arr.optimize_ctx(&SESSION)?;
            assert!(
                optimized
                    .as_opt::<ScalarFn>()
                    .is_some_and(|f| f.scalar_fn().is::<ListContainsAny>())
            );
            assert_arrays_eq!(optimized, expected, &mut ctx);
        }

        Ok(())
    }

    #[test]
    fn mixed_needle_nullability_preserves_exact_dtype() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Non-nullable list with one NonNullable needle and one Nullable (non-null value) needle.
        let list = ListViewArray::try_new(
            VarBinViewArray::from_iter_str(["apple", "banana"]).into_array(),
            buffer![0u32, 1].into_array(),
            buffer![1u32, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let n1 = Scalar::utf8("apple", Nullability::NonNullable);
        let n2 = Scalar::utf8("nvidia", Nullability::Nullable);

        let unfused =
            ListContains::try_new(list.clone(), ConstantArray::new(n1.clone(), 2).into_array())?
                .into_array()
                .boolean(
                    ListContains::try_new(
                        list.clone(),
                        ConstantArray::new(n2.clone(), 2).into_array(),
                    )?
                    .into_array(),
                    BooleanOperator::Or,
                )?;
        assert_eq!(unfused.dtype(), &DType::Bool(Nullability::Nullable));

        let optimized = unfused.optimize_ctx(&SESSION)?;
        assert_eq!(optimized.dtype(), &DType::Bool(Nullability::Nullable));
        assert!(
            optimized
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().is::<ListContainsAny>())
        );

        let expected = eval_unfused_or(&list, &[n1, n2], CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(optimized, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn edge_cases_empty_all_null_constant_and_chunked_lists() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let needles = [
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(3i32, Nullability::NonNullable),
        ];

        // Empty list array (0 rows)
        let empty = ListViewArray::try_new(
            PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array(),
            PrimitiveArray::empty::<u32>(Nullability::NonNullable).into_array(),
            PrimitiveArray::empty::<u32>(Nullability::NonNullable).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        // All-null list array
        let all_null = ConstantArray::new(
            Scalar::null(DType::List(
                Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
                Nullability::Nullable,
            )),
            4,
        )
        .into_array();

        // Constant non-null list array (broadcast)
        let const_list = ConstantArray::new(
            Scalar::list(
                DType::Primitive(PType::I32, Nullability::NonNullable),
                vec![Scalar::primitive(3i32, Nullability::NonNullable)],
                Nullability::NonNullable,
            ),
            4,
        )
        .into_array();

        // Chunked list array
        let chunk1 = ListViewArray::try_new(
            buffer![1i32, 2].into_array(),
            buffer![0u32, 1].into_array(),
            buffer![1u32, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let chunk2 = ListViewArray::try_new(
            buffer![3i32, 4].into_array(),
            buffer![0u32, 1].into_array(),
            buffer![1u32, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let chunked = ChunkedArray::try_new(vec![chunk1.clone(), chunk2], chunk1.dtype().clone())?
            .into_array();

        for list in [empty, all_null, const_list, chunked] {
            let expected = eval_unfused_or(&list, &needles, CompareMode::TOTAL_ORDER)?;
            let fused = ListContains::try_new(
                list.clone(),
                ConstantArray::new(needles[0].clone(), list.len()).into_array(),
            )?
            .into_array()
            .boolean(
                ListContains::try_new(
                    list.clone(),
                    ConstantArray::new(needles[1].clone(), list.len()).into_array(),
                )?
                .into_array(),
                BooleanOperator::Or,
            )?
            .optimize_ctx(&SESSION)?;
            assert_arrays_eq!(fused, expected, &mut ctx);
        }

        Ok(())
    }

    #[rstest]
    #[case::total_order(CompareMode::TOTAL_ORDER)]
    #[case::zeros_equal(CompareMode::new(FloatOrder::ZerosEqual))]
    #[case::canonical(CompareMode::new(FloatOrder::Canonical))]
    #[case::ieee754(CompareMode::new(FloatOrder::Ieee754))]
    fn float_compare_modes_match_unfused_or(#[case] mode: CompareMode) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![-0.0f64, 0.0f64, f64::NAN, 1.5f64, 2.5f64].into_array();
        let list = ListViewArray::try_new(
            elements,
            buffer![0u32, 1, 2, 3, 4].into_array(),
            buffer![1u32, 1, 1, 1, 1].into_array(),
            Validity::from_iter([true, true, true, true, false]),
            &mut ctx,
        )?
        .into_array();

        let needles = [
            Scalar::primitive(0.0f64, Nullability::NonNullable),
            Scalar::primitive(f64::NAN, Nullability::NonNullable),
        ];
        let expected = eval_unfused_or(&list, &needles, mode)?;
        let fused = ListContains::try_new_with_mode(
            list.clone(),
            ConstantArray::new(needles[0].clone(), list.len()).into_array(),
            mode,
        )?
        .into_array()
        .boolean(
            ListContains::try_new_with_mode(
                list.clone(),
                ConstantArray::new(needles[1].clone(), list.len()).into_array(),
                mode,
            )?
            .into_array(),
            BooleanOperator::Or,
        )?
        .optimize_ctx(&SESSION)?;
        assert!(
            fused
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().is::<ListContainsAny>())
        );
        assert_arrays_eq!(fused, expected, &mut ctx);
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 50)]
    fn prop_fused_or_matches_unfused_list_contains(tc: TestCase) {
        let num_rows = tc.draw(gs::integers::<usize>().min_value(0).max_value(20));
        let mut flat_elems: Vec<Option<i32>> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(num_rows);
        let mut sizes: Vec<u32> = Vec::with_capacity(num_rows);
        let mut list_valid: Vec<bool> = Vec::with_capacity(num_rows);

        for _ in 0..num_rows {
            let valid = tc.draw(gs::booleans());
            list_valid.push(valid);
            let row_len = tc.draw(gs::integers::<usize>().min_value(0).max_value(6));
            offsets.push(u32::try_from(flat_elems.len()).unwrap());
            sizes.push(u32::try_from(row_len).unwrap());
            for _ in 0..row_len {
                let is_elem_valid = tc.draw(gs::booleans());
                if is_elem_valid {
                    flat_elems.push(Some(
                        tc.draw(gs::integers::<i32>().min_value(0).max_value(8)),
                    ));
                } else {
                    flat_elems.push(None);
                }
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        let elements = PrimitiveArray::from_option_iter(flat_elems).into_array();
        let list = ListViewArray::try_new(
            elements,
            PrimitiveArray::from_iter(offsets).into_array(),
            PrimitiveArray::from_iter(sizes).into_array(),
            Validity::from_iter(list_valid),
            &mut ctx,
        )
        .unwrap()
        .into_array();

        let num_needles = tc.draw(gs::integers::<usize>().min_value(2).max_value(5));
        let needles: Vec<Scalar> = (0..num_needles)
            .map(|_| {
                let v = tc.draw(gs::integers::<i32>().min_value(0).max_value(8));
                let nullable = tc.draw(gs::booleans());
                Scalar::primitive(v, Nullability::from(nullable))
            })
            .collect();

        let expected = eval_unfused_or(&list, &needles, CompareMode::TOTAL_ORDER).unwrap();

        let mut or_arr = ListContains::try_new(
            list.clone(),
            ConstantArray::new(needles[0].clone(), list.len()).into_array(),
        )
        .unwrap()
        .into_array();
        for needle in &needles[1..] {
            let next = ListContains::try_new(
                list.clone(),
                ConstantArray::new(needle.clone(), list.len()).into_array(),
            )
            .unwrap()
            .into_array();
            or_arr = or_arr.boolean(next, BooleanOperator::Or).unwrap();
        }

        let optimized = or_arr.optimize_ctx(&SESSION).unwrap();
        assert!(
            optimized
                .as_opt::<ScalarFn>()
                .is_some_and(|f| f.scalar_fn().is::<ListContainsAny>())
        );

        assert_arrays_eq!(optimized, expected, &mut ctx);
    }

    #[test]
    fn options_eq_distinguishes_needle_nullability() -> VortexResult<()> {
        let elem = DType::Primitive(PType::I32, Nullability::NonNullable);
        let values = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let non_nullable = super::ListContainsAnyOptions::try_new(
            Scalar::list(elem.clone(), values.clone(), Nullability::NonNullable),
            CompareMode::TOTAL_ORDER,
        )?;
        let nullable = super::ListContainsAnyOptions::try_new(
            Scalar::list(elem, values, Nullability::Nullable),
            CompareMode::TOTAL_ORDER,
        )?;
        assert_ne!(non_nullable, nullable);
        Ok(())
    }

    #[test]
    fn sliced_listview_and_constant_float_list_match_unfused_or() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![10i32, 20, 30, 40, 50].into_array();
        let full_list = ListViewArray::try_new(
            elements,
            buffer![0u32, 1, 3, 4].into_array(),
            buffer![1u32, 2, 1, 1].into_array(),
            Validity::from_iter([true, true, false, true]),
            &mut ctx,
        )?
        .into_array();
        let sliced = full_list.slice(1..4)?;
        let needles = [
            Scalar::primitive(20i32, Nullability::NonNullable),
            Scalar::primitive(50i32, Nullability::NonNullable),
        ];
        let expected = eval_unfused_or(&sliced, &needles, CompareMode::TOTAL_ORDER)?;
        let fused = ListContainsAny::try_new(
            sliced,
            Scalar::list(
                DType::Primitive(PType::I32, Nullability::NonNullable),
                needles.to_vec(),
                Nullability::NonNullable,
            ),
        )?
        .into_array();
        assert_arrays_eq!(fused, expected, &mut ctx);

        // Constant float list under ZerosEqual and Ieee754 exercises non-identity constant path.
        let const_float_list = ConstantArray::new(
            Scalar::list(
                DType::Primitive(PType::F64, Nullability::NonNullable),
                vec![
                    Scalar::primitive(-0.0f64, Nullability::NonNullable),
                    Scalar::primitive(f64::NAN, Nullability::NonNullable),
                ],
                Nullability::NonNullable,
            ),
            4,
        )
        .into_array();
        let float_needles = [
            Scalar::primitive(0.0f64, Nullability::NonNullable),
            Scalar::primitive(f64::NAN, Nullability::NonNullable),
        ];
        for mode in [
            CompareMode::new(FloatOrder::ZerosEqual),
            CompareMode::new(FloatOrder::Ieee754),
        ] {
            let expected = eval_unfused_or(&const_float_list, &float_needles, mode)?;
            let fused = ListContainsAny::try_new_with_mode(
                const_float_list.clone(),
                Scalar::list(
                    DType::Primitive(PType::F64, Nullability::NonNullable),
                    float_needles.to_vec(),
                    Nullability::NonNullable,
                ),
                mode,
            )?
            .into_array();
            assert_arrays_eq!(fused, expected, &mut ctx);
        }

        Ok(())
    }

    #[test]
    fn differently_nullable_prepared_lists_are_not_merged() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elem = DType::Primitive(PType::I32, Nullability::NonNullable);
        let elems = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let non_null_list = super::PreparedSet::new_array(
            super::PreparedSetData::try_new(Scalar::list(
                elem.clone(),
                elems.clone(),
                Nullability::NonNullable,
            ))?,
            3,
        );
        let nullable_list = super::PreparedSet::new_array(
            super::PreparedSetData::try_new(Scalar::list(elem, elems, Nullability::Nullable))?,
            3,
        );

        let needle_a = ConstantArray::new(1i32, 3).into_array();
        let needle_b = ConstantArray::new(3i32, 3).into_array();

        for (lhs_list, rhs_list) in [
            (non_null_list.clone(), nullable_list.clone()),
            (nullable_list, non_null_list),
        ] {
            let lhs = ListContains::try_new(lhs_list, needle_a.clone())?.into_array();
            let rhs = ListContains::try_new(rhs_list, needle_b.clone())?.into_array();
            let expr = lhs.boolean(rhs, BooleanOperator::Or)?;
            assert_eq!(expr.dtype(), &DType::Bool(Nullability::Nullable));
            let optimized = expr.optimize_ctx(&SESSION)?;
            assert_eq!(optimized.dtype(), &DType::Bool(Nullability::Nullable));
            assert_arrays_eq!(
                optimized,
                BoolArray::from_iter([Some(true), Some(true), Some(true)]),
                &mut ctx
            );
        }

        Ok(())
    }

    #[test]
    fn fallible_disjunct_acts_as_short_circuit_barrier() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let list = ListViewArray::try_new(
            buffer![1i32, 2].into_array(),
            buffer![0u32, 1].into_array(),
            buffer![1u32, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        use vortex_array::scalar::NumericOperator;
        use vortex_array::scalar_fn::builtin::operators::CompareOperator;

        let vals = buffer![i32::MAX, 0i32].into_array();

        let contains_one =
            ListContains::try_new(list.clone(), ConstantArray::new(1i32, 2).into_array())?
                .into_array();
        let contains_two =
            ListContains::try_new(list.clone(), ConstantArray::new(2i32, 2).into_array())?
                .into_array();
        // Overflows on row 0 (`i32::MAX + i32::MAX`), where `contains_one` is already true.
        let fallible = vals
            .clone()
            .numeric(vals.clone(), NumericOperator::Add)?
            .compare(
                ConstantArray::new(0i32, 2).into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )?;

        // Array-level: `contains_one OR (fallible OR contains_two)` must keep `contains_one`
        // before `fallible`.
        let array_or = contains_one
            .boolean(
                fallible.boolean(contains_two, BooleanOperator::Or)?,
                BooleanOperator::Or,
            )?
            .optimize_ctx(&SESSION)?;
        assert_eq!(
            array_or.execute_scalar(0, &mut ctx)?,
            Scalar::bool(true, Nullability::NonNullable)
        );

        // Expression-level: `fuse_list_contains_or` must not move `contains_two` across
        // `checked_add`.
        let scope = DType::Struct(
            StructFields::new(
                ["list", "x"].into(),
                vec![list.dtype().clone(), vals.dtype().clone()],
            ),
            Nullability::NonNullable,
        );
        let raw_expr = or(
            list_contains(col("list"), lit(1i32)),
            or(
                eq(vortex_expr::checked_add(col("x"), col("x")), lit(0i32)),
                list_contains(col("list"), lit(2i32)),
            ),
        )
        .bind(&scope)?;
        let fused_expr = fuse_list_contains_or(raw_expr)?;
        let table = StructArray::from_fields(&[("list", list), ("x", vals)])?.into_array();
        let applied = table.apply_bound(&fused_expr)?.optimize_ctx(&SESSION)?;
        assert_eq!(
            applied.execute_scalar(0, &mut ctx)?,
            Scalar::bool(true, Nullability::NonNullable)
        );

        Ok(())
    }
}
