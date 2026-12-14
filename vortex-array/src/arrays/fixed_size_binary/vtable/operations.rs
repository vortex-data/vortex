// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::arrays::FixedSizeBinary;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::scalar::Scalar;

impl OperationsVTable<FixedSizeBinary> for FixedSizeBinary {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, FixedSizeBinary>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if !state.is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }

        let byte_width = array.byte_width() as usize;
        let value = if byte_width == 0 {
            ByteBuffer::empty()
        } else if array.buffer_handle().is_on_host() {
            ByteBuffer::copy_from(array.value(index))
        } else {
            let start = index * byte_width;
            array
                .buffer_handle()
                .slice(start..start + byte_width)
                .try_into_host_sync()?
        };

        Ok(Scalar::fixed_size_binary(value, array.nullability()))
    }

    fn scalar_at(
        array: ArrayView<'_, FixedSizeBinary>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}
