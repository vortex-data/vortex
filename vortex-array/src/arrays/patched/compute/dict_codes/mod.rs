// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Keep dictionary lookups over patched codes proportional to the number of patches.
//!
//! ```text
//! Dict(Patched(inner, positions, codes), values)
//!     -> Patched(Dict(inner, values), positions, Dict(codes, values))
//! ```
//!
//! The compressor writes mostly-constant codes as `Patched(Constant(fill))`. Rewriting the lookup
//! leaves `Dict(Constant(fill), values)` as the base, which reduces to a constant, so the codes are
//! never expanded to the full length.

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Slice;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::patched::PatchStrategy;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::slice::SliceArraySlotsExt;
use crate::arrays::slice::SliceKernel;
use crate::kernel::ExecuteParentKernel;
use crate::optimizer::rules::ArrayParentReduceRule;

/// Moves a dictionary lookup into the base and the patches of patched codes.
#[derive(Debug)]
pub(crate) struct PatchedCodes;

impl ArrayParentReduceRule<Patched> for PatchedCodes {
    type Parent = Dict;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Patched>,
        parent: ArrayView<'_, Dict>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Dictionary child 0 holds codes; child 1 holds values, which the take kernel handles.
        if child_idx != 0 {
            return Ok(None);
        }
        // Patched only stores the dtypes it has a replace strategy for.
        let Ok(strategy) = PatchStrategy::replace(parent.dtype()) else {
            return Ok(None);
        };

        // Replacement takes validity from the patch, so a null patch code yields a null row,
        // as the dictionary would. Both lookups have the dictionary's dtype: the base and the
        // patch codes share the codes' dtype.
        let values = parent.values();
        let inner = DictArray::try_new(array.inner().clone(), values.clone())?.into_array();
        let patch_values = values.take(array.patch_values().clone())?;
        Ok(Some(
            Patched::from_relative(
                inner,
                array.patch_indices().clone(),
                patch_values,
                array.patch_chunk_offsets().clone(),
                array.offset,
                strategy,
                array.checked_positions(),
            )?
            .into_array(),
        ))
    }
}

impl ExecuteParentKernel<Patched> for PatchedCodes {
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Patched>,
        parent: ArrayView<'_, Dict>,
        child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        self.reduce_parent(array, parent, child_idx)
    }
}

/// Preserves the rewrite when a lazy slice sits between the dictionary and its patched codes.
#[derive(Debug)]
pub(crate) struct SlicedPatchedCodes;

impl ExecuteParentKernel<Slice> for SlicedPatchedCodes {
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Slice>,
        parent: ArrayView<'_, Dict>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || array.is_empty() || PatchStrategy::replace(parent.dtype()).is_err() {
            return Ok(None);
        }
        let Some(codes) = array.child().as_opt::<Patched>() else {
            return Ok(None);
        };

        // Executing the slice as primitive codes would apply the patches before the dictionary
        // can see them. Slice the patches first, then reuse the rewrite.
        let Some(sliced) =
            <Patched as SliceKernel>::slice(codes, array.slice_range().clone(), ctx)?
        else {
            return Ok(None);
        };

        if let Some(codes) = sliced.as_opt::<Patched>() {
            return PatchedCodes.reduce_parent(codes, parent, child_idx);
        }

        // A range with no patches leaves only the base codes. Look those up directly.
        Ok(Some(parent.values().take(sliced)?))
    }
}

#[cfg(test)]
mod tests;
