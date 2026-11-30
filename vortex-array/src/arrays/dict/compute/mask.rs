// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use super::select::select_codes;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Dict;
use crate::arrays::dict::DictArraySlotsExt;
use crate::scalar_fn::builtin::mask::Mask as MaskExpr;
use crate::scalar_fn::builtin::mask::MaskKernel;
use crate::scalar_fn::builtin::mask::MaskReduce;

impl MaskReduce for Dict {
    fn mask(array: ArrayView<'_, Dict>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        mask_dict(array, mask, None)
    }
}

impl MaskKernel for Dict {
    fn mask(
        array: ArrayView<'_, Dict>,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        mask_dict(array, mask, Some(ctx))
    }
}

fn mask_dict(
    array: ArrayView<'_, Dict>,
    mask: &ArrayRef,
    ctx: Option<&mut ExecutionCtx>,
) -> VortexResult<Option<ArrayRef>> {
    let masked_codes = MaskExpr::try_new(array.codes().clone(), mask.clone())?.into_array();
    select_codes(array, masked_codes, ctx)
}
