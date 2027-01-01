// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use super::Dict;
use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::dict::DictSlots;
use crate::scalar::Scalar;

impl OperationsVTable<Dict> for Dict {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, Dict>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let dtype = state.array().dtype().clone();
        let values_len = state.array().values().len();
        let code = state
            .slot(DictSlots::CODES)?
            .ok_or_else(|| vortex_err!("Dict codes slot is missing"))?
            .execute_scalar(index, ctx)?;
        let code = code.as_primitive();
        let dict_index = match code.as_opt::<usize>() {
            Some(Some(dict_index)) => dict_index,
            Some(None) => return Ok(Scalar::null(dtype)),
            None => vortex_bail!("index {code} out of bounds from 0 to {values_len}"),
        };

        Ok(state
            .slot(DictSlots::VALUES)?
            .ok_or_else(|| vortex_err!("Dict values slot is missing"))?
            .execute_scalar(dict_index, ctx)?
            .cast(&dtype)
            .vortex_expect("Array dtype will only differ by nullability"))
    }

    fn scalar_at(
        array: ArrayView<'_, Dict>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}
