// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceKernel;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;
use crate::ALPArraySlotsExt;

impl SliceKernel for ALP {
    fn slice(
        array: ArrayView<'_, Self>,
        range: Range<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let sliced_alp = ALP::new_with_scale(
            array.encoded().slice(range.clone())?,
            array.scale(),
            array
                .patches()
                .map(|p| p.slice(range, ctx))
                .transpose()?
                .flatten(),
        )
        .into_array();
        Ok(Some(sliced_alp))
    }
}
