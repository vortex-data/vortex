// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::scalar_fn::AnyScalarFn;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;
use crate::arrays::shared::SharedArraySlotsExt;

/// Registers the kernels of [`Shared`] arrays with `session`.
pub(crate) fn initialize(session: &VortexSession) {
    session
        .kernels()
        .register_execute_parent_kernel(AnyScalarFn.id(), Shared, SharedSourceKernel);
}

/// Runs a scalar function's execute-parent kernel for the source of an uncomputed [`Shared`].
///
/// Kernels are keyed by the child's encoding, so none is registered for a `Shared` child, and a
/// function over the source's encoded form, such as `LIKE` over compressed strings, would
/// otherwise canonicalize the whole source. Once the Shared is computed, this declines so
/// execution reuses the cached canonical form.
#[derive(Debug)]
struct SharedSourceKernel;

impl ExecuteParentKernel<Shared> for SharedSourceKernel {
    type Parent = AnyScalarFn;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Shared>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_computed() {
            return Ok(None);
        }
        // SAFETY: the source holds the same logical values as the Shared that wraps it.
        let rebuilt = unsafe {
            parent
                .array()
                .clone()
                .with_slot(child_idx, array.source().clone())
        }?;
        ctx.try_execute_parent(&rebuilt)
    }
}
