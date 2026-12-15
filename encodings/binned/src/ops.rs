// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_error::VortexResult;

use crate::Binned;
use crate::decompress::decode_binned;

impl OperationsVTable<Binned> for Binned {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        decode_binned(array, ctx)?
            .as_array()
            .execute_scalar(index, ctx)
    }
}
