// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_error::VortexResult;

use super::InList;
use super::ListContains;
use super::MembershipOptions;

/// Check list-contains without reading buffers (metadata-only).
///
/// This trait dispatches on the **needle** child of either membership function. `Self` is the
/// concrete needle encoding, while the list is passed as an opaque `&ArrayRef`.
///
/// Return `None` if the operation cannot be resolved from metadata alone.
pub trait ListContainsElementReduce: VTable {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        options: &MembershipOptions,
    ) -> VortexResult<Option<ArrayRef>>;
}

/// Check list-contains, potentially reading buffers.
///
/// Like [`ListContainsElementReduce`], this dispatches on the needle child. Implementations may
/// read and execute on buffers via the provided [`ExecutionCtx`].
///
/// The list of an optimized node is a [`PreparedSet`], so a kernel can get the prepared set with
/// [`PreparedSet::set_of`] and look up its own values with
/// [`PreparedSetData::contains`] or [`PreparedSetData::contains_scalar`], or make its result from
/// matches it found another way with [`PreparedSetData::result_from_bits`].
///
/// [`PreparedSet`]: crate::list_contains::PreparedSet
/// [`PreparedSet::set_of`]: crate::list_contains::PreparedSet::set_of
/// [`PreparedSetData::contains`]: crate::list_contains::PreparedSetData::contains
/// [`PreparedSetData::contains_scalar`]: crate::list_contains::PreparedSetData::contains_scalar
/// [`PreparedSetData::result_from_bits`]: crate::list_contains::PreparedSetData::result_from_bits
pub trait ListContainsElementKernel: VTable {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        options: &MembershipOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;
}

/// Adaptor that wraps a [`ListContainsElementReduce`] impl as an [`ArrayParentReduceRule`].
#[derive(Default, Debug)]
pub struct ListContainsElementReduceAdaptor<V>(pub V);

impl<V> ArrayParentReduceRule<V> for ListContainsElementReduceAdaptor<V>
where
    V: ListContainsElementReduce,
{
    type Parent = ScalarFn;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(membership) = membership_parent(parent, child_idx) else {
            return Ok(None);
        };

        <V as ListContainsElementReduce>::list_contains(
            parent.get_child(membership.list_idx),
            array,
            &membership.options,
        )
    }
}

/// Adaptor that wraps a [`ListContainsElementKernel`] impl as an [`ExecuteParentKernel`].
#[derive(Default, Debug)]
pub struct ListContainsElementExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for ListContainsElementExecuteAdaptor<V>
where
    V: ListContainsElementKernel,
{
    type Parent = ScalarFn;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(membership) = membership_parent(parent, child_idx) else {
            return Ok(None);
        };

        <V as ListContainsElementKernel>::list_contains(
            parent.get_child(membership.list_idx),
            array,
            &membership.options,
            ctx,
        )
    }
}

/// List child index and membership policy resolved from a parent membership scalar function.
struct MembershipParent {
    list_idx: usize,
    options: MembershipOptions,
}

/// Extracts the list child index and membership policy when `child_idx` is the needle of
/// [`ListContains`] (`[list, needle]`) or [`InList`] (`[needle, list]`).
fn membership_parent(
    parent: ArrayView<'_, ScalarFn>,
    child_idx: usize,
) -> Option<MembershipParent> {
    let function = parent.scalar_fn();

    if let Some(&mode) = function.as_opt::<ListContains>() {
        return (child_idx == 1).then_some(MembershipParent {
            list_idx: 0,
            options: MembershipOptions::list_contains(mode),
        });
    }

    if let Some(&mode) = function.as_opt::<InList>() {
        return (child_idx == 0).then_some(MembershipParent {
            list_idx: 1,
            options: MembershipOptions::in_list(mode),
        });
    }

    None
}
