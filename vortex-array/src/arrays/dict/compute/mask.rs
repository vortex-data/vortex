// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::scalar_fn::builtin::mask::Mask as MaskExpr;
use crate::scalar_fn::builtin::mask::MaskKernel;
use crate::scalar_fn::builtin::mask::MaskReduce;

impl MaskReduce for Dict {
    fn mask(array: ArrayView<'_, Dict>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        mask_dict(array, mask)
    }
}

impl MaskKernel for Dict {
    fn mask(
        array: ArrayView<'_, Dict>,
        mask: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        mask_dict(array, mask)
    }
}

fn mask_dict(array: ArrayView<'_, Dict>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
    let masked_codes = MaskExpr::try_new(array.codes().clone(), mask.clone())?.into_array();
    // SAFETY: masking codes preserves code type and bounds; `new_unchecked` resets
    // `all_values_referenced` so `Dict::execute` skips unreferenced fallible values.
    Ok(Some(unsafe {
        DictArray::new_unchecked(masked_codes, array.values().clone()).into_array()
    }))
}
