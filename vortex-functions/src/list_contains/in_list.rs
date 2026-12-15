// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! SQL list membership with three-valued null semantics.

use std::fmt::Formatter;

use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ReduceNodeValidity;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::MembershipOptions;
use super::PreparedSet;
use super::deserialize_compare_mode;
use super::execute_membership;
use super::fmt_membership;
use super::membership_dtype;
use super::membership_supports;
use super::membership_validity;
use super::reduce_membership;
use super::serialize_compare_mode;

/// Tests SQL membership in a list.
///
/// A null list or needle yields null. A matching element yields `true`. If no element matches,
/// the result is null when the list contains a null element and `false` otherwise.
///
/// Children are ordered `[needle, list]`, matching SQL `needle IN list`.
#[derive(Clone)]
pub struct InList;

impl InList {
    /// Creates a lazy SQL membership check using total-order float comparisons.
    ///
    /// See [`Self::try_new_with_mode`] for input requirements and error conditions.
    pub fn try_new(needle: ArrayRef, list: ArrayRef) -> VortexResult<ScalarFnArray> {
        Self::try_new_with_mode(needle, list, CompareMode::TOTAL_ORDER)
    }

    /// Creates a lazy SQL membership check using `compare_mode` to compare elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the operands have different lengths, `list` is not a list array, or its
    /// element dtype differs from the needle's dtype ignoring nullability.
    pub fn try_new_with_mode(
        needle: ArrayRef,
        list: ArrayRef,
        compare_mode: CompareMode,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(InList.bind(compare_mode), [needle, list])
    }
}

impl ScalarFnVTable for InList {
    type Options = CompareMode;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.in_list");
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
            0 => ChildName::from("needle"),
            1 => ChildName::from("list"),
            _ => unreachable!("Invalid child index {child_idx} for InList"),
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
            &MembershipOptions::in_list(*compare_mode),
            &arg_dtypes[1],
            &arg_dtypes[0],
        )
    }

    fn supports(&self, _supports: SupportsFn<'_>, _: &Self::Options, args: &[DType]) -> bool {
        match args {
            [needle, list] => membership_supports(list, needle),
            _ => false,
        }
    }

    fn execute_step(
        &self,
        compare_mode: &CompareMode,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        // Gathering needles for nonempty lists can otherwise discard an error on a null list.
        // Leave encoded inputs and the prepared set available to the membership kernels.
        if args.input_matches(0, |input| input.is::<ScalarFn>())? {
            return Ok(ScalarFnExecutionResult::execute_input::<AnyColumnar>(0));
        }
        if args.input_matches(1, |list| {
            list.is::<ScalarFn>() && PreparedSet::set_of(list).is_none()
        })? {
            return Ok(ScalarFnExecutionResult::execute_input::<AnyColumnar>(1));
        }
        self.execute(compare_mode, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn execute(
        &self,
        compare_mode: &CompareMode,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let needle = args.get(0)?;
        let list = args.get(1)?;

        execute_membership(
            &MembershipOptions::in_list(*compare_mode),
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
        let needle = node.child(0);
        let list = node.child(1);

        reduce_membership(
            &MembershipOptions::in_list(*compare_mode),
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
        let needle = node.child(0);
        let list = node.child(1);

        membership_validity(true, node, &list, &needle)
    }

    fn is_strict(&self, _: &CompareMode) -> bool {
        true
    }

    fn is_infallible(&self, _: &CompareMode) -> bool {
        true
    }
}
