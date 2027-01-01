// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! List membership predicates and their shared lookup kernels.
//!
//! [`ListContains`] and [`InList`] interpret nulls differently. Both require the needle and list
//! elements to have the same logical dtype, ignoring nullability. That dtype must hold
//! [`Claim::Eq`] even for an empty list or a null needle.

mod chunked;
mod dict;
mod fold;
mod haystack;
mod normalize;
mod runend;

mod in_list;
pub use in_list::InList;

mod kernel;
pub use kernel::*;

mod prepared;
use std::fmt::Formatter;
use std::hash::Hash;
use std::iter;
use std::ops::BitOr;

use num_traits::Zero;
pub use prepared::PreparedSet;
pub use prepared::PreparedSetData;
use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::List;
use vortex_array::arrays::ListView;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::Nullability;
use vortex_array::kernel::SupportsFn;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::matcher::Matcher;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ReduceNodeValidity;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::scalar_fn::is_not_null_node;
use vortex_array::session::SessionRegisterExt;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::list_contains::normalize::FloatNormalization;

/// Registers the membership predicates and their rules for chunked, dictionary, and run-end needles.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(ListContains);
    session.register_scalar_fn(InList);
    session.register_scalar_fn(PreparedSet);

    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        ListContains,
        Chunked,
        const { &ListContainsElementReduceAdaptor(Chunked) },
    );
    kernels.register_reduce_parent_rule(
        ListContains,
        Dict,
        const { &ListContainsElementReduceAdaptor(Dict) },
    );
    kernels.register_reduce_parent_rule(
        ListContains,
        RunEnd,
        const { &ListContainsElementReduceAdaptor(RunEnd) },
    );
    kernels.register_reduce_parent_rule(
        InList,
        Chunked,
        const { &ListContainsElementReduceAdaptor(Chunked) },
    );
    kernels.register_reduce_parent_rule(
        InList,
        Dict,
        const { &ListContainsElementReduceAdaptor(Dict) },
    );
    kernels.register_reduce_parent_rule(
        InList,
        RunEnd,
        const { &ListContainsElementReduceAdaptor(RunEnd) },
    );
}

/// Tests ordinary membership in a list.
///
/// Null elements never match. A null needle yields null for a nonempty list and `false` for an
/// empty list. A null list yields null.
#[derive(Clone)]
pub struct ListContains;

/// Null and float-comparison policy shared by [`ListContains`] and [`InList`] kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MembershipOptions {
    /// Whether to use [`InList`]'s SQL null semantics.
    pub sql_null_semantics: bool,
    /// How the needle and the elements compare floats, at the top level and in nested values.
    pub compare_mode: CompareMode,
}

impl MembershipOptions {
    /// Policy for ordinary list membership ([`ListContains`]).
    pub const fn list_contains(compare_mode: CompareMode) -> Self {
        Self {
            sql_null_semantics: false,
            compare_mode,
        }
    }

    /// Policy for SQL three-valued membership ([`InList`]).
    pub const fn in_list(compare_mode: CompareMode) -> Self {
        Self {
            sql_null_semantics: true,
            compare_mode,
        }
    }

    /// Constructs the lazy [`ListContains`] or [`InList`] array matching this policy.
    pub fn try_new_array(self, list: ArrayRef, needle: ArrayRef) -> VortexResult<ScalarFnArray> {
        if self.sql_null_semantics {
            InList::try_new_with_mode(needle, list, self.compare_mode)
        } else {
            ListContains::try_new_with_mode(list, needle, self.compare_mode)
        }
    }

    /// Constructs a reduced [`ListContains`] or [`InList`] node in the function's child order.
    fn new_node<T: ReduceNode>(self, node: &T, list: T, needle: T) -> VortexResult<T> {
        if self.sql_null_semantics {
            node.new_node(InList.bind(self.compare_mode), &[needle, list])
        } else {
            node.new_node(ListContains.bind(self.compare_mode), &[list, needle])
        }
    }

    /// The declared nullability of a membership result.
    ///
    /// A null list or needle can yield null. Under SQL null semantics, a null element can too.
    pub fn result_nullability(&self, list_dtype: &DType, needle_dtype: &DType) -> Nullability {
        let mut nullability = list_dtype.nullability().bitor(needle_dtype.nullability());
        if self.sql_null_semantics
            && let Some(element_dtype) = list_dtype.as_any_size_list_element_opt()
        {
            nullability |= element_dtype.nullability();
        }

        nullability
    }

    /// Builds a membership result from precomputed membership `bits` and needle validity,
    /// applying the null semantics of a constant list with `is_empty` and `has_null_element`.
    pub fn result_from_bits(
        &self,
        bits: BitBuffer,
        needle_validity: Validity,
        list_dtype: &DType,
        needle_dtype: &DType,
        is_empty: bool,
        has_null_element: bool,
    ) -> VortexResult<ArrayRef> {
        let nullability = self.result_nullability(list_dtype, needle_dtype);
        let validity = if is_empty && !self.sql_null_semantics {
            Validity::NonNullable
        } else if self.sql_null_semantics && has_null_element {
            // Only a match is known. A comparison with the null element makes a non-match unknown.
            needle_validity.and(Validity::from(bits.clone()))?
        } else {
            needle_validity
        };

        Ok(BoolArray::new(bits, validity.union_nullability(nullability)).into_array())
    }

    /// Builds a membership result when no valid needle row can match any list element.
    pub fn all_false_result(
        &self,
        len: usize,
        needle_validity: Validity,
        list_dtype: &DType,
        needle_dtype: &DType,
        is_empty: bool,
        has_null_element: bool,
    ) -> VortexResult<ArrayRef> {
        let nullability = self.result_nullability(list_dtype, needle_dtype);
        if self.sql_null_semantics && has_null_element {
            return Ok(
                ConstantArray::new(Scalar::null(DType::Bool(nullability)), len).into_array(),
            );
        }
        if is_empty && !self.sql_null_semantics {
            return Ok(ConstantArray::new(Scalar::bool(false, nullability), len).into_array());
        }

        match needle_validity.union_nullability(nullability) {
            Validity::NonNullable | Validity::AllValid => {
                Ok(ConstantArray::new(Scalar::bool(false, nullability), len).into_array())
            }
            Validity::AllInvalid => {
                Ok(ConstantArray::new(Scalar::null(DType::Bool(nullability)), len).into_array())
            }
            Validity::Array(validity) => ConstantArray::new(Scalar::bool(false, nullability), len)
                .into_array()
                .mask(validity),
        }
    }
}

impl ListContains {
    /// Creates a lazy list membership check for `needle` in `list` using total-order float
    /// comparisons.
    ///
    /// See [`Self::try_new_with_mode`] for input requirements and error conditions.
    pub fn try_new(list: ArrayRef, needle: ArrayRef) -> VortexResult<ScalarFnArray> {
        Self::try_new_with_mode(list, needle, CompareMode::TOTAL_ORDER)
    }

    /// Creates a lazy list membership check for `needle` in `list` using `compare_mode` to
    /// compare elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the arrays differ in length or `list` is not a list array. Its element
    /// dtype must hold [`Claim::Eq`] and match the needle's dtype, ignoring nullability.
    pub fn try_new_with_mode(
        list: ArrayRef,
        needle: ArrayRef,
        compare_mode: CompareMode,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(ListContains.bind(compare_mode), [list, needle])
    }
}

impl ScalarFnVTable for ListContains {
    type Options = CompareMode;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.list.contains");
        *ID
    }

    fn serialize(&self, compare_mode: &CompareMode) -> VortexResult<Option<Vec<u8>>> {
        serialize_compare_mode(compare_mode)
    }

    fn deserialize(&self, metadata: &[u8], _: &VortexSession) -> VortexResult<CompareMode> {
        deserialize_compare_mode(metadata)
    }

    fn arity(&self, _: &CompareMode) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _: &CompareMode, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("list"),
            1 => ChildName::from("needle"),
            _ => unreachable!("Invalid child index {child_idx} for ListContains"),
        }
    }

    fn fmt_sql(
        &self,
        compare_mode: &CompareMode,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        fmt_membership(self.id(), *compare_mode, expr, f)
    }

    fn return_dtype(
        &self,
        compare_mode: &CompareMode,
        arg_dtypes: &[DType],
    ) -> VortexResult<DType> {
        membership_dtype(
            &MembershipOptions::list_contains(*compare_mode),
            &arg_dtypes[0],
            &arg_dtypes[1],
        )
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        match args {
            [list, needle] => membership_supports(list, needle),
            _ => false,
        }
    }

    fn execute(
        &self,
        compare_mode: &CompareMode,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let list = args.get(0)?;
        let needle = args.get(1)?;

        execute_membership(
            &MembershipOptions::list_contains(*compare_mode),
            list,
            needle,
            args.row_count(),
            ctx,
        )
    }

    fn reduce<T: ReduceNode>(
        &self,
        compare_mode: &CompareMode,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let list = node.child(0);
        let needle = node.child(1);

        reduce_membership(
            &MembershipOptions::list_contains(*compare_mode),
            node,
            list,
            needle,
        )
    }

    fn validity<T: ReduceNode>(
        &self,
        _: &CompareMode,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        let list = node.child(0);
        let needle = node.child(1);

        membership_validity(false, node, &list, &needle)
    }

    fn is_infallible(&self, _: &CompareMode) -> bool {
        true
    }
}

fn serialize_compare_mode(compare_mode: &CompareMode) -> VortexResult<Option<Vec<u8>>> {
    Ok(Some(pb::CompareMode::from(*compare_mode).encode_to_vec()))
}

fn deserialize_compare_mode(metadata: &[u8]) -> VortexResult<CompareMode> {
    CompareMode::try_from(pb::CompareMode::decode(metadata)?)
}

/// Writes both children in child order, then the compare mode when it is not total order.
fn fmt_membership(
    id: ScalarFnId,
    compare_mode: CompareMode,
    expr: &dyn ExprDisplay,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    write!(
        f,
        "{id}({}, {}",
        expr.display_child(0),
        expr.display_child(1)
    )?;
    if !compare_mode.is_total_order() {
        write!(f, ", opts={compare_mode}")?;
    }

    write!(f, ")")
}

/// Report a mismatched needle before checking whether the element type supports equality.
fn validate_needle(element: &DType, needle: &DType, function: &str) -> VortexResult<()> {
    vortex_ensure!(
        element.eq_ignore_nullability(needle),
        "Element type {element} of list does not match search value {needle}"
    );
    element.require_claim(Claim::Eq, function)
}

fn membership_dtype(
    options: &MembershipOptions,
    list_dtype: &DType,
    needle_dtype: &DType,
) -> VortexResult<DType> {
    let DType::List(element_dtype, _) = list_dtype else {
        vortex_bail!("Expected a List for the membership check, got {list_dtype}");
    };
    let function = if options.sql_null_semantics {
        "in_list"
    } else {
        "list_contains"
    };
    validate_needle(element_dtype, needle_dtype, function)?;

    Ok(DType::Bool(
        options.result_nullability(list_dtype, needle_dtype),
    ))
}

fn membership_supports(list_dtype: &DType, needle_dtype: &DType) -> bool {
    let DType::List(element, _) = list_dtype else {
        return false;
    };

    element.eq_ignore_nullability(needle_dtype) && element.holds(Claim::Eq)
}

fn execute_membership(
    options: &MembershipOptions,
    list_array: ArrayRef,
    value_array: ArrayRef,
    row_count: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    membership_dtype(options, list_array.dtype(), value_array.dtype())?;

    // Borrow the list: a constant list scalar owns every element, so cloning it is not free.
    // Scalar equality compares the bits of floats, so a compare mode that normalizes them
    // takes the lookup below.
    if let Some(value_scalar) = value_array.as_constant()
        && let Some(list) = constant_list(&list_array)
        && FloatNormalization::try_new(options.compare_mode, value_scalar.dtype())?.is_identity()
    {
        let result = compute_contains_scalar(list, value_scalar, options)?;
        return Ok(ConstantArray::new(result, row_count).into_array());
    }

    compute_list_contains(&list_array, &value_array, options, ctx)
}

/// Reduces membership in a constant list in both expression and array trees.
///
/// Only a dtype with [`Claim::Eq`] can use these reductions.
///
/// 1. A null list folds to null without evaluating the needle.
/// 2. If the needle is also constant, every row has the same answer. For example, `2 IN (1, 2, 3)`
///    folds to `true`. Scalar equality compares float bits, so comparisons that need float
///    normalization use the lookup in case 3 instead.
/// 3. When the needle varies by row, all batches and chunks share one [`PreparedSet`] for the
///    list. For example, `x IN (1, 2, 3)` looks up each row's value of `x` in the same set.
fn reduce_membership<T: ReduceNode>(
    options: &MembershipOptions,
    node: &T,
    list: T,
    needle: T,
) -> VortexResult<Option<T>> {
    if !needle.node_dtype()?.holds(Claim::Eq) {
        return Ok(None);
    }

    if list.as_constant().is_some_and(Scalar::is_null) {
        return Ok(Some(node.new_constant(Scalar::null(node.node_dtype()?))));
    }

    if let Some(needle) = needle.as_constant()
        && let Some(list) = constant_list_node(&list)
        && FloatNormalization::try_new(options.compare_mode, needle.dtype())?.is_identity()
    {
        let result = compute_contains_scalar(list, needle, options)?;
        return Ok(Some(node.new_constant(result)));
    }

    let Some(set) = prepare_constant_list(&list, &needle)? else {
        return Ok(None);
    };

    // Off SQL null semantics an empty list answers `false` for every needle, a null one
    // included. A variable list with no elements never evaluates its needle, so a constant one
    // must not either: the needle may fail.
    if set.is_empty() && !options.sql_null_semantics {
        let nullability = options.result_nullability(set.list().dtype(), &needle.node_dtype()?);
        return Ok(Some(node.new_constant(Scalar::bool(false, nullability))));
    }

    let set = node.new_node(PreparedSet.bind(set), &[])?;

    Ok(Some(options.new_node(node, set, needle)?))
}

/// Derives validity of a constant-list predicate without preparing or searching the list.
///
/// A null list always gives null. For SQL membership, a null element makes validity depend on
/// whether a needle matches, so the predicate must be evaluated. Ordinary membership can
/// decide validity for an empty list without looking at the needle.
fn membership_validity<T: ReduceNode>(
    sql_null_semantics: bool,
    node: &T,
    list: &T,
    needle: &T,
) -> VortexResult<ReduceNodeValidity<T>> {
    let Some(list) = constant_list_node(list) else {
        return Ok(ReduceNodeValidity::Irreducible);
    };
    if !matches!(list.dtype(), DType::List(..)) {
        return Ok(ReduceNodeValidity::Irreducible);
    }
    let Some(elements) = list.as_list().element_values() else {
        return Ok(ReduceNodeValidity::Reduced(node.new_constant(false.into())));
    };

    if sql_null_semantics && elements.iter().any(Option::is_none) {
        return Ok(ReduceNodeValidity::Irreducible);
    }
    if elements.is_empty() && !sql_null_semantics {
        return Ok(ReduceNodeValidity::Reduced(node.new_constant(true.into())));
    }

    Ok(ReduceNodeValidity::Reduced(is_not_null_node(needle)?))
}

fn compute_contains_scalar(
    list: &Scalar,
    needle: &Scalar,
    options: &MembershipOptions,
) -> VortexResult<Scalar> {
    if !matches!(list.dtype(), DType::List(..)) {
        vortex_bail!(
            "Expected a List for the membership check, got {}",
            list.dtype()
        );
    }
    let nullability = options.result_nullability(list.dtype(), needle.dtype());

    if list.is_null() {
        return Ok(Scalar::null(DType::Bool(nullability)));
    }

    let list_scalar = list.as_list();
    let elements = list_scalar
        .elements()
        .ok_or_else(|| vortex_err!("Expected non-null list"))?;

    if needle.is_null() {
        return Ok(if elements.is_empty() && !options.sql_null_semantics {
            Scalar::bool(false, nullability)
        } else {
            Scalar::null(DType::Bool(nullability))
        });
    }

    let contains = elements.iter().any(|elem| elem == needle);
    if !contains && options.sql_null_semantics && elements.iter().any(Scalar::is_null) {
        return Ok(Scalar::null(DType::Bool(nullability)));
    }
    Ok(Scalar::bool(contains, nullability))
}

fn compute_list_contains(
    array: &ArrayRef,
    value: &ArrayRef,
    options: &MembershipOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullability = options.result_nullability(array.dtype(), value.dtype());
    if array.is_empty() {
        return Ok(BoolArray::new(BitBuffer::empty(), nullability.into()).into_array());
    }

    // A null needle is null against every list only when the function is strict: otherwise an
    // empty list still answers `false`, which the paths below work out per list.
    if array.all_invalid(ctx)? || (options.sql_null_semantics && value.all_invalid(ctx)?) {
        return Ok(ConstantArray::new(
            Scalar::null(DType::Bool(Nullability::Nullable)),
            array.len(),
        )
        .into_array());
    }

    // The reduce step has already replaced a constant list with a prepared set.
    if let Some(set) = PreparedSet::set_of(array) {
        return set.contains(value, options, ctx);
    }

    if let Some(value_scalar) = value.as_constant() {
        return list_contains_scalar(array, value_scalar, nullability, options, ctx);
    }
    lists_contain_needles(array, value, nullability, options, ctx)
}

/// The list that every row of `array` holds: a constant, or a set prepared from one.
fn constant_list(array: &ArrayRef) -> Option<&Scalar> {
    if let Some(constant) = array.as_opt::<Constant>() {
        return Some(constant.data().scalar());
    }
    PreparedSet::set_of(array).map(PreparedSetData::list)
}

/// The set of `list` when it is a non-null constant list, a literal in an expression tree or a
/// constant array in an array tree, whose elements have the dtype of `needle`.
///
/// A null list has no set, and a needle of another dtype is an error for execution to report.
fn prepare_constant_list<T: ReduceNode>(
    list: &T,
    needle: &T,
) -> VortexResult<Option<PreparedSetData>> {
    let DType::List(element_dtype, _) = list.node_dtype()? else {
        return Ok(None);
    };
    if !element_dtype.eq_ignore_nullability(&needle.node_dtype()?) {
        return Ok(None);
    }

    // A literal shares its list with the set, so the list is not cloned. Any other scalar
    // function, a prepared set included, is not a constant list.
    if let Some(scalar_fn) = list.scalar_fn() {
        return match scalar_fn.as_opt::<Literal>() {
            Some(literal) if !literal.is_null() => {
                PreparedSetData::try_from_literal(scalar_fn.clone()).map(Some)
            }
            _ => Ok(None),
        };
    }

    match list.as_constant() {
        Some(list) if !list.is_null() => PreparedSetData::try_new(list.clone()).map(Some),
        _ => Ok(None),
    }
}

/// The list a reduce node holds when it is a constant or a prepared set, in an expression or an
/// array tree.
fn constant_list_node<T: ReduceNode>(node: &T) -> Option<&Scalar> {
    if let Some(list) = node.as_constant() {
        return Some(list);
    }
    node.scalar_fn()?
        .as_opt::<PreparedSet>()
        .map(|set| set.list())
}

static SEQUENCE_ID: CachedId = CachedId::new("vortex.sequence");

/// Matches an `Array<List>` or `Array<ListView>`.
struct ListOrListView;

impl Matcher for ListOrListView {
    type Match<'a> = ();

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.as_opt::<List>().is_some() || array.as_opt::<ListView>().is_some()).then_some(())
    }
}

/// Resolved offset representation for a [`vortex_array::arrays::ListArray`], avoiding
/// decompression when offsets have constant stride (such as `vortex.sequence` or constant).
enum ListOffsets {
    ConstantStride { base: usize, stride: usize },
    Primitive(PrimitiveArray),
}

impl ListOffsets {
    fn try_from_list(
        list_array: ArrayView<'_, List>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let offsets = list_array.offsets().optimize_ctx(ctx)?;

        if let Some(constant) = offsets.as_constant() {
            let base = constant
                .as_primitive()
                .as_::<usize>()
                .ok_or_else(|| vortex_err!("offset value does not fit in usize"))?;
            return Ok(Self::ConstantStride { base, stride: 0 });
        }

        if offsets.encoding_id() == *SEQUENCE_ID && offsets.len() >= 2 {
            let base = offsets
                .execute_scalar(0, ctx)?
                .as_primitive()
                .as_::<usize>()
                .ok_or_else(|| vortex_err!("offset value does not fit in usize"))?;
            let second = offsets
                .execute_scalar(1, ctx)?
                .as_primitive()
                .as_::<usize>()
                .ok_or_else(|| vortex_err!("offset value does not fit in usize"))?;
            let stride = second.checked_sub(base).ok_or_else(|| {
                vortex_err!("ListArray offsets must be monotonically non-decreasing")
            })?;
            return Ok(Self::ConstantStride { base, stride });
        }

        let primitive = offsets.execute::<PrimitiveArray>(ctx)?;
        let unsigned = primitive.reinterpret_cast(primitive.ptype().to_unsigned());
        Ok(Self::Primitive(unsigned))
    }

    fn span(&self, list_len: usize) -> VortexResult<(usize, usize)> {
        match self {
            Self::ConstantStride { base, stride } => {
                let end = list_len
                    .checked_mul(*stride)
                    .and_then(|span| base.checked_add(span))
                    .ok_or_else(|| vortex_err!("ListArray offset span overflows usize"))?;
                Ok((*base, end))
            }
            Self::Primitive(offsets) => {
                Ok(match_each_unsigned_integer_ptype!(offsets.ptype(), |O| {
                    primitive_offset_endpoints(offsets.as_slice::<O>(), list_len)
                }))
            }
        }
    }

    fn fold(
        &self,
        matches: &BitBuffer,
        first_offset: usize,
        list_len: usize,
        ctx: &ExecutionCtx,
    ) -> BitBuffer {
        let allocator = ctx.allocator().clone();
        match self {
            Self::ConstantStride { stride, .. } => {
                fold::fold_constant_stride(matches, list_len, *stride, allocator)
            }
            Self::Primitive(offsets) => {
                let bits = matches.as_view();
                match_each_unsigned_integer_ptype!(offsets.ptype(), |O| {
                    fold::fold_primitive_offsets(
                        bits,
                        offsets.as_slice::<O>(),
                        first_offset,
                        list_len,
                        allocator,
                    )
                })
            }
        }
    }
}

fn primitive_offset_endpoints<O: IntegerPType>(offsets: &[O], list_len: usize) -> (usize, usize) {
    (offsets[0].as_(), offsets[list_len].as_())
}

fn non_empty_from_offsets<O: IntegerPType>(
    offsets: &[O],
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    BitBuffer::collect_bool_in(list_len, |idx| offsets[idx] != offsets[idx + 1], allocator)
}

fn empty_from_offsets<O: IntegerPType>(
    offsets: &[O],
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    BitBuffer::collect_bool_in(list_len, |idx| offsets[idx] == offsets[idx + 1], allocator)
}

/// Returns a [`BoolArray`] where each bit represents if a list contains the scalar.
fn list_contains_scalar(
    array: &ArrayRef,
    value: &Scalar,
    nullability: Nullability,
    options: &MembershipOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // If the list array is constant, we perform a single comparison.
    if array.len() > 1 && array.is::<Constant>() {
        let contains = list_contains_scalar(&array.slice(0..1)?, value, nullability, options, ctx)?;
        return Ok(ConstantArray::new(contains.execute_scalar(0, ctx)?, array.len()).into_array());
    }

    let any_list = array.clone().execute_until::<ListOrListView>(ctx)?;
    if let Some(list_array) = any_list.as_opt::<List>() {
        return list_contains_scalar_list(list_array, value, nullability, options, ctx);
    }

    let list_array = any_list.execute::<ListViewArray>(ctx)?;
    list_contains_scalar_listview(&list_array, value, nullability, options, ctx)
}

fn list_contains_scalar_list(
    list_array: ArrayView<'_, List>,
    value: &Scalar,
    nullability: Nullability,
    options: &MembershipOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let len = list_array.len();
    if len == 0 {
        return Ok(BoolArray::new(BitBuffer::empty(), nullability.into()).into_array());
    }

    let list_validity = list_array.list_validity();
    let offsets = ListOffsets::try_from_list(list_array, ctx)?;

    if value.is_null() {
        return null_needle_in_list_offsets(&offsets, len, list_validity, nullability, ctx);
    }

    let (first_offset, last_offset) = offsets.span(len)?;
    if first_offset == last_offset {
        return list_const_or_null(false, len, list_validity, nullability, ctx);
    }

    let elems = list_array.elements();
    let active_elems = if first_offset == 0 && last_offset == elems.len() {
        elems.clone()
    } else {
        elems.slice(first_offset..last_offset)?
    };

    let rhs = ConstantArray::new(value.clone(), active_elems.len());
    let matching_elements = Compare::try_new(
        active_elems,
        rhs.into_array(),
        CompareOperator::Eq,
        options.compare_mode,
    )?
    .into_array();

    let matches = match matching_elements.execute::<Columnar>(ctx)? {
        Columnar::Constant(constant) => {
            return match constant.scalar().as_bool().value() {
                None if options.sql_null_semantics => {
                    null_needle_in_list_offsets(&offsets, len, list_validity, nullability, ctx)
                }
                None | Some(false) => {
                    list_const_or_null(false, len, list_validity, nullability, ctx)
                }
                Some(true) => {
                    list_is_not_empty_offsets(&offsets, len, list_validity, nullability, ctx)
                }
            };
        }
        Columnar::Canonical(canonical) => canonical.into_bool(),
    };
    let valid = matches.validity()?.execute_mask(matches.len(), ctx)?;

    if options.sql_null_semantics && !valid.all_true() {
        let valid = valid.to_bit_buffer();
        let matched = &matches.to_bit_buffer() & &valid;
        let any_true = offsets.fold(&matched, first_offset, len, ctx);
        let any_null = offsets.fold(&!valid, first_offset, len, ctx);
        let decided = &any_true | &!any_null;
        let validity = list_validity
            .and(Validity::from(decided))?
            .union_nullability(nullability);
        return Ok(BoolArray::new(any_true, validity).into_array());
    }

    let match_bits = if valid.all_true() {
        matches.to_bit_buffer()
    } else {
        &matches.to_bit_buffer() & &valid.to_bit_buffer()
    };

    let list_matches = offsets.fold(&match_bits, first_offset, len, ctx);
    Ok(BoolArray::new(list_matches, list_validity.union_nullability(nullability)).into_array())
}

fn list_contains_scalar_listview(
    list_array: &ListViewArray,
    value: &Scalar,
    nullability: Nullability,
    options: &MembershipOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if value.is_null() {
        return null_needle_in_lists(list_array, nullability, ctx);
    }

    let elems = list_array.elements();
    if elems.is_empty() {
        // Must return false when a list is empty (but valid), or null when the list itself is null.
        return list_const_or_null(
            false,
            list_array.len(),
            list_array.validity()?,
            nullability,
            ctx,
        );
    }

    let rhs = ConstantArray::new(value.clone(), elems.len());
    let matching_elements = Compare::try_new(
        elems.clone(),
        rhs.into_array(),
        CompareOperator::Eq,
        options.compare_mode,
    )?
    .into_array();

    let mut matches = match matching_elements.execute::<Columnar>(ctx)? {
        Columnar::Constant(constant) => {
            return match constant.scalar().as_bool().value() {
                // The needle is not null, so every comparison is null only if every element is.
                None if options.sql_null_semantics => {
                    null_needle_in_lists(list_array, nullability, ctx)
                }
                // No element matches: false, unless the list itself is null.
                None | Some(false) => list_const_or_null(
                    false,
                    list_array.len(),
                    list_array.validity()?,
                    nullability,
                    ctx,
                ),
                // Every element matches: true, unless the list itself is empty or null.
                Some(true) => list_is_not_empty(list_array, nullability, ctx),
            };
        }
        Columnar::Canonical(canonical) => canonical.into_bool(),
    };
    let valid = matches.validity()?.execute_mask(matches.len(), ctx)?;

    // Under SQL null semantics a list holding a null element answers `null` for a needle that
    // matches none of its other elements. The needle is non-null here, so a null comparison is a
    // null element; fold "any match" and "any null" per list and keep only the decided rows.
    if options.sql_null_semantics && !valid.all_true() {
        let valid = valid.to_bit_buffer();
        let any_true = fold_lists(
            BoolArray::new(&matches.to_bit_buffer() & &valid, Validity::NonNullable),
            list_array,
            ctx,
        )?;
        let any_null = fold_lists(
            BoolArray::new(!valid, Validity::NonNullable),
            list_array,
            ctx,
        )?;
        let decided = &any_true | &!any_null;
        let validity = list_array
            .validity()?
            .and(Validity::from(decided))?
            .union_nullability(nullability);
        return Ok(BoolArray::new(any_true, validity).into_array());
    }

    // Null comparisons carry unspecified value bits, which must not contribute a match.
    if !valid.all_true() {
        matches = BoolArray::new(
            &matches.to_bit_buffer() & &valid.to_bit_buffer(),
            Validity::NonNullable,
        );
    }

    let list_matches = fold_lists(matches, list_array, ctx)?;

    Ok(BoolArray::new(
        list_matches,
        list_array.validity()?.union_nullability(nullability),
    )
    .into_array())
}

/// Neither side is constant: row `i` asks whether list `i` holds needle `i`.
///
/// Each list's elements are gathered next to one copy of its row's needle, so a single equality
/// answers every comparison, and a fold over each list's contiguous range answers each row.
fn lists_contain_needles(
    array: &ArrayRef,
    values: &ArrayRef,
    nullability: Nullability,
    options: &MembershipOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let list_array = array.clone().execute::<ListViewArray>(ctx)?;
    let len = list_array.len();
    let list_valid = list_array.validity()?.execute_mask(len, ctx)?;

    let offsets = list_array
        .offsets()
        .clone()
        .execute::<PrimitiveArray>(ctx)?;
    let offsets = offsets.reinterpret_cast(offsets.ptype().to_unsigned());
    let sizes = list_array.sizes().clone().execute::<PrimitiveArray>(ctx)?;
    let sizes = sizes.reinterpret_cast(sizes.ptype().to_unsigned());
    let gathered = match_each_unsigned_integer_ptype!(offsets.ptype(), |O| {
        match_each_unsigned_integer_ptype!(sizes.ptype(), |S| {
            GatheredLists::new(
                offsets.as_slice::<O>(),
                sizes.as_slice::<S>(),
                &list_valid,
                ctx,
            )
        })
    });

    let elements = list_array
        .elements()
        .take(PrimitiveArray::new(gathered.element_idx, Validity::NonNullable).into_array())?;
    let needles =
        values.take(PrimitiveArray::new(gathered.row_idx, Validity::NonNullable).into_array())?;
    // A valid list with elements gathered at least one comparison. A null list gathered none,
    // and its row is null whatever its bit here.
    let non_empty =
        BitBuffer::collect_bool_in(len, |row| gathered.lens[row] != 0, ctx.allocator().clone());

    // `any_null` is only read under SQL null semantics.
    let comparisons =
        Compare::try_new(elements, needles, CompareOperator::Eq, options.compare_mode)?
            .into_array();
    let (any_true, any_null) = match comparisons.execute::<Columnar>(ctx)? {
        // One answer for every comparison decides each row from whether it compared anything.
        Columnar::Constant(constant) => match constant.scalar().as_bool().value() {
            Some(true) => (non_empty.clone(), Mask::new_false(len)),
            Some(false) => (BitBuffer::new_unset(len), Mask::new_false(len)),
            None => (BitBuffer::new_unset(len), Mask::from(non_empty.clone())),
        },
        Columnar::Canonical(canonical) => {
            let matches = canonical.into_bool();
            let compared = matches.validity()?.execute_mask(matches.len(), ctx)?;
            let starts = PrimitiveArray::new(gathered.starts, Validity::NonNullable);
            let lens = PrimitiveArray::new(gathered.lens, Validity::NonNullable);

            let matched = Mask::from(matches.to_bit_buffer()) & &compared;
            let any_true = process_matches::<u64, u64>(
                BoolArray::new(matched.into_bit_buffer(), Validity::NonNullable),
                len,
                starts.clone(),
                lens.clone(),
                ctx,
            );

            let any_null = if options.sql_null_semantics && !compared.all_true() {
                Mask::from(process_matches::<u64, u64>(
                    BoolArray::new((!&compared).into_bit_buffer(), Validity::NonNullable),
                    len,
                    starts,
                    lens,
                    ctx,
                ))
            } else {
                Mask::new_false(len)
            };
            (any_true, any_null)
        }
    };

    // A null needle is null against a list with elements, but an empty list holds nothing to
    // compare it to unless the function is strict.
    let needle_valid = values.validity()?.execute_mask(len, ctx)?;
    let decided = if options.sql_null_semantics {
        // A comparison with a null element leaves a non-match unknown.
        needle_valid & &(Mask::from(any_true.clone()) | &!any_null)
    } else {
        &needle_valid | &!Mask::from(non_empty)
    };

    // A non-nullable result has non-null lists and needles, and no null element that could leave
    // a row undecided.
    let validity = match nullability {
        Nullability::NonNullable => Validity::NonNullable,
        Nullability::Nullable => list_array
            .validity()?
            .and(Validity::from_mask(decided, Nullability::Nullable))?,
    };
    Ok(BoolArray::new(any_true, validity).into_array())
}

/// The elements of every valid list laid out contiguously, each next to the row it belongs to.
struct GatheredLists {
    /// The position of each gathered element in the list view's elements.
    element_idx: Buffer<u64>,
    /// The row, and so the needle, each gathered element is compared to.
    row_idx: Buffer<u64>,
    /// Where each row's run of gathered elements starts.
    starts: Buffer<u64>,
    /// How long each row's run is: the list's size, or zero for a null list.
    lens: Buffer<u64>,
}

impl GatheredLists {
    fn new<O: IntegerPType, S: IntegerPType>(
        offsets: &[O],
        sizes: &[S],
        list_valid: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        let rows = sizes.len();
        let total: usize = (0..rows)
            .filter(|&row| list_valid.value(row))
            .map(|row| sizes[row].as_())
            .sum();
        let allocator = ctx.allocator();
        let mut element_idx = BufferMut::<u64>::with_capacity_in(total, allocator.clone());
        let mut row_idx = BufferMut::<u64>::with_capacity_in(total, allocator.clone());
        let mut starts = BufferMut::<u64>::with_capacity_in(rows, allocator.clone());
        let mut lens = BufferMut::<u64>::with_capacity_in(rows, allocator.clone());

        for row in 0..rows {
            starts.push(element_idx.len() as u64);
            // A null list's offset and size need not point at anything.
            if !list_valid.value(row) {
                lens.push(0);
                continue;
            }
            let offset: usize = offsets[row].as_();
            let size: usize = sizes[row].as_();
            element_idx.extend((offset..offset + size).map(|idx| idx as u64));
            row_idx.extend(iter::repeat_n(row as u64, size));
            lens.push(size as u64);
        }

        Self {
            element_idx: element_idx.freeze(),
            row_idx: row_idx.freeze(),
            starts: starts.freeze(),
            lens: lens.freeze(),
        }
    }
}

/// For each list, whether any set bit of `matches` falls in the list's element range.
fn fold_lists(
    matches: BoolArray,
    list_array: &ListViewArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<BitBuffer> {
    // Get the offsets and sizes as primitive arrays. They are non-negative, so reinterpret to
    // unsigned and dispatch over the 4 unsigned widths each (4x4 instead of 8x8).
    let offsets = list_array
        .offsets()
        .clone()
        .execute::<PrimitiveArray>(ctx)?;
    let offsets = offsets.reinterpret_cast(offsets.ptype().to_unsigned());
    let sizes = list_array.sizes().clone().execute::<PrimitiveArray>(ctx)?;
    let sizes = sizes.reinterpret_cast(sizes.ptype().to_unsigned());

    Ok(match_each_unsigned_integer_ptype!(offsets.ptype(), |O| {
        match_each_unsigned_integer_ptype!(sizes.ptype(), |S| {
            process_matches::<O, S>(matches, list_array.len(), offsets, sizes, ctx)
        })
    }))
}

/// Returns a [`BitBuffer`] where each bit represents if a list contains the scalar, derived from a
/// [`BoolArray`] of matches on the child elements array.
fn process_matches<O, S>(
    matches: BoolArray,
    list_array_len: usize,
    offsets: PrimitiveArray,
    sizes: PrimitiveArray,
    ctx: &mut ExecutionCtx,
) -> BitBuffer
where
    O: IntegerPType,
    S: IntegerPType,
{
    let offsets_slice = offsets.as_slice::<O>();
    let sizes_slice = sizes.as_slice::<S>();
    let bits = matches.bit_buffer_view();
    let bytes = bits.inner();
    let bit_offset = bits.offset();

    BitBuffer::collect_bool_in(
        list_array_len,
        |idx| {
            let offset = offsets_slice[idx].as_();
            let size = sizes_slice[idx].as_();
            fold::any_bit_set(bytes, bit_offset, offset, offset + size)
        },
        ctx.allocator().clone(),
    )
}

/// Returns a `Bool` array with `value` for lists that are valid, or `NULL` if the list is null.
fn list_const_or_null(
    value: bool,
    len: usize,
    validity: Validity,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match validity.union_nullability(nullability) {
        Validity::NonNullable => {
            Ok(ConstantArray::new(Scalar::bool(value, Nullability::NonNullable), len).into_array())
        }
        Validity::AllValid => {
            Ok(ConstantArray::new(Scalar::bool(value, Nullability::Nullable), len).into_array())
        }
        Validity::AllInvalid => Ok(ConstantArray::new(
            Scalar::null(DType::Bool(Nullability::Nullable)),
            len,
        )
        .into_array()),
        Validity::Array(validity_array) => {
            let buffer = BitBuffer::full_in(value, len, ctx.allocator().clone());
            Ok(BoolArray::new(buffer, Validity::Array(validity_array)).into_array())
        }
    }
}

fn null_needle_in_list_offsets(
    offsets: &ListOffsets,
    len: usize,
    list_validity: Validity,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match offsets {
        ListOffsets::ConstantStride { stride: 0, .. } => {
            list_const_or_null(false, len, list_validity, nullability, ctx)
        }
        ListOffsets::ConstantStride { .. } => Ok(ConstantArray::new(
            Scalar::null(DType::Bool(Nullability::Nullable)),
            len,
        )
        .into_array()),
        ListOffsets::Primitive(prim) => {
            let empty = match_each_unsigned_integer_ptype!(prim.ptype(), |O| {
                empty_from_offsets(prim.as_slice::<O>(), len, ctx.allocator().clone())
            });
            let validity = list_validity
                .and(Validity::from(empty))?
                .union_nullability(nullability);
            Ok(BoolArray::new(
                BitBuffer::new_unset_in(len, ctx.allocator().clone()),
                validity,
            )
            .into_array())
        }
    }
}

fn list_is_not_empty_offsets(
    offsets: &ListOffsets,
    len: usize,
    list_validity: Validity,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if list_validity.definitely_all_null() {
        return Ok(
            ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), len).into_array(),
        );
    }

    match offsets {
        ListOffsets::ConstantStride { stride: 0, .. } => {
            list_const_or_null(false, len, list_validity, nullability, ctx)
        }
        ListOffsets::ConstantStride { .. } => {
            list_const_or_null(true, len, list_validity, nullability, ctx)
        }
        ListOffsets::Primitive(prim) => {
            let non_empty = match_each_unsigned_integer_ptype!(prim.ptype(), |O| {
                non_empty_from_offsets(prim.as_slice::<O>(), len, ctx.allocator().clone())
            });
            Ok(
                BoolArray::new(non_empty, list_validity.union_nullability(nullability))
                    .into_array(),
            )
        }
    }
}

/// `false` for an empty list, which holds nothing to compare against, and `null` for any other list.
///
/// This is a null needle off SQL null semantics, or under them a needle against lists that hold
/// only nulls.
fn null_needle_in_lists(
    list_array: &ListViewArray,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let empty = !&non_empty_lists(list_array, ctx)?;
    let validity = list_array
        .validity()?
        .and(Validity::from(empty))?
        .union_nullability(nullability);
    Ok(BoolArray::new(
        BitBuffer::new_unset_in(list_array.len(), ctx.allocator().clone()),
        validity,
    )
    .into_array())
}

/// One bit per list, set when the list holds at least one element.
fn non_empty_lists(list_array: &ListViewArray, ctx: &mut ExecutionCtx) -> VortexResult<BitBuffer> {
    let sizes = list_array.sizes().clone().execute::<PrimitiveArray>(ctx)?;
    Ok(match_each_integer_ptype!(sizes.ptype(), |S| {
        let sizes = sizes.as_slice::<S>();
        BitBuffer::collect_bool_in(
            sizes.len(),
            |idx| sizes[idx] != S::zero(),
            ctx.allocator().clone(),
        )
    }))
}

/// Returns a `Bool` array with `true` for lists which are NOT empty, or `false` if they are empty,
/// or `NULL` if the list itself is null.
fn list_is_not_empty(
    list_array: &ListViewArray,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // Short-circuit for all invalid.
    if list_array.validity()?.definitely_all_null() {
        return Ok(ConstantArray::new(
            Scalar::null(DType::Bool(Nullability::Nullable)),
            list_array.len(),
        )
        .into_array());
    }

    // Copy over the validity mask from the input.
    Ok(BoolArray::new(
        non_empty_lists(list_array, ctx)?,
        list_array.validity()?.union_nullability(nullability),
    )
    .into_array())
}

#[cfg(test)]
mod tests;
