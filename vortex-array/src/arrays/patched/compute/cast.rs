// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::arrays::patched::BoolPatchStrategy;
use crate::arrays::patched::FloatPatchStrategy;
use crate::arrays::patched::IntegerPatchStrategy;
use crate::arrays::patched::PatchStrategy;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::compute::map_children;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastReduce;

impl CastReduce for Patched {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let (PatchStrategy::Bool(BoolPatchStrategy::Replace)
        | PatchStrategy::Integer(IntegerPatchStrategy::Replace)
        | PatchStrategy::Float(FloatPatchStrategy::Replace)) = array.strategy();
        // Patched rows of `inner` never reach the result, so pushing the cast into `inner` is only
        // exact when no value or null there can fail it. Every patch value reaches a row, so the
        // cast of the values fails exactly when the canonical cast does.
        if !casts_every_value(array.dtype(), dtype)
            || (!dtype.is_nullable() && !array.inner().validity()?.definitely_no_nulls())
        {
            return Ok(None);
        }
        map_children(array, |child| child.cast(dtype.clone())).map(Some)
    }
}

/// Whether casting from `source` to `target` accepts every non-null value.
fn casts_every_value(source: &DType, target: &DType) -> bool {
    match (source, target) {
        (DType::Bool(_), DType::Bool(_)) => true,
        // Float targets accept every value, rounding or saturating to infinity.
        (DType::Primitive(source, _), DType::Primitive(target, _)) => {
            target.is_float() || source.casts_losslessly_to(*target)
        }
        _ => false,
    }
}
