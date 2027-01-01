// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::ProbeState;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_error::VortexResult;

use super::Delta;
use crate::probe;
use crate::probe::DeltaProbeState;

impl OperationsVTable<Delta> for Delta {
    type ProbeState = DeltaProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, Delta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        probe::scalar_at(state, index, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, Delta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        probe::scalar_at(&mut ProbeState::once(array), index, ctx)
    }
}
