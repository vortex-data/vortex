// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::array::probe::ProbeState;
use crate::scalar::Scalar;
use crate::vtable::NotSupported;

/// Element-level operations for an array encoding.
///
/// This trait is separated from [`VTable`] so encodings can organize scalar
/// access independently from traversal, serialization, and execution. The erased
/// [`ArrayRef`](crate::ArrayRef)
/// methods perform common checks before dispatching here.
pub trait OperationsVTable<V: VTable> {
    /// Encoding-specific state retained by repeated scalar access.
    ///
    /// Built once per repeated probe and never for a one-off read. Preparation belongs in
    /// [`Self::probe_scalar`]. State owns its preparation and may hold shared buffer or array
    /// handles. Use `()` when no state is needed.
    type ProbeState: Default + 'static;

    /// Read the scalar at `index` of the array in `state`, including its nullness.
    ///
    /// Caller must guarantee `index < len`. The row may be null, and a null row must come back
    /// as `Scalar::null` of the array's dtype. Check the array's own validity with
    /// [`ProbeState::is_valid`].
    ///
    /// `state` carries the typed view of the array and, for a read through a
    /// [`RepeatedArrayProbe`](crate::RepeatedArrayProbe), the state that probe keeps. Read
    /// children through [`ProbeState::slot`], which follows the read's policy without the
    /// encoding having to know it. Take encoding state from [`ProbeState::retained`]. The scalar
    /// must retain the source's logical dtype, including nullability.
    fn probe_scalar(
        state: &mut ProbeState<'_, V>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar>;

    // TODO(0.100.0): Remove `scalar_at` once 0.99.0 has been released, along with every
    // remaining override. The overrides are unreachable: nothing dispatches to this method.
    /// Fetch the scalar at the given index.
    ///
    /// Nothing dispatches to this method any more: reads go through [`Self::probe_scalar`].
    /// The default forwards to [`Self::probe_scalar`] with a one-off [`ProbeState`].
    #[deprecated(
        since = "0.99.0",
        note = "implement `probe_scalar` instead; `scalar_at` is no longer called and will be removed"
    )]
    fn scalar_at(
        array: ArrayView<'_, V>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl<V: VTable> OperationsVTable<V> for NotSupported {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, V>,
        _index: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        vortex_bail!(
            "Scalar access is not supported for {} arrays",
            state.array().encoding_id()
        )
    }
}
