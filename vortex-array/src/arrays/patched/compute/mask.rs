// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::arrays::patched::BoolPatchStrategy;
use crate::arrays::patched::FloatPatchStrategy;
use crate::arrays::patched::IntegerPatchStrategy;
use crate::arrays::patched::PatchStrategy;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::compute::select_rows;
use crate::builtins::ArrayBuiltins;
use crate::scalar_fn::builtin::mask::MaskKernel;
use crate::validity::Validity;

impl MaskKernel for Patched {
    fn mask(
        array: ArrayView<'_, Self>,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let (PatchStrategy::Bool(BoolPatchStrategy::Replace)
        | PatchStrategy::Integer(IntegerPatchStrategy::Replace)
        | PatchStrategy::Float(FloatPatchStrategy::Replace)) = array.strategy();
        let inner = array.inner().clone().mask(mask.clone())?;
        // Patches replace validity, so dropping the patches of masked rows exposes the masked inner.
        let masked_rows = Validity::Array(mask.not()?).execute_mask(array.len(), ctx)?;
        let patches = array.absolute_patches(ctx)?.mask(&masked_rows, ctx)?;
        select_rows(array, inner, patches, ctx)
    }
}
