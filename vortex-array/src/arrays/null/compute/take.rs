// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Null;
use crate::arrays::NullArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::dict::TakeExecute;
use crate::arrays::dict::all_take_indices_in_bounds;
use crate::arrays::dict::validate_take_indices;
use crate::match_each_integer_ptype;

impl TakeExecute for Null {
    fn take(
        array: ArrayView<'_, Null>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let mask = if indices.dtype().is_nullable() {
            let mask = indices.validity()?.execute_mask(indices.len(), ctx)?;
            if matches!(mask, Mask::AllFalse(_)) {
                return Ok(Some(NullArray::new(indices.len()).into_array()));
            }
            mask
        } else {
            Mask::AllTrue(indices.len())
        };

        if all_take_indices_in_bounds(indices.dtype().as_ptype(), array.len()) {
            return Ok(Some(NullArray::new(indices.len()).into_array()));
        }

        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;

        // Enforce all valid indices are in bounds; null positions may hold arbitrary payloads.
        match_each_integer_ptype!(indices.ptype(), |T| {
            validate_take_indices(indices.as_slice::<T>(), &mask, array.len())?;
        });

        Ok(Some(NullArray::new(indices.len()).into_array()))
    }
}
