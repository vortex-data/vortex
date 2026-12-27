// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::gather::FULL_ARRAY_DECODE_RATIO;
use super::gather::gather;
use crate::Binned;

impl FilterKernel for Binned {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() || mask.true_count() > array.len() / FULL_ARRAY_DECODE_RATIO {
            return Ok(None);
        }
        let indices = mask.values().map_or(&[][..], |values| values.indices());
        gather(
            array,
            indices.iter().copied().zip(0..),
            indices.len(),
            Binned::validity(array)?.filter(mask)?,
            ctx,
        )
    }
}
