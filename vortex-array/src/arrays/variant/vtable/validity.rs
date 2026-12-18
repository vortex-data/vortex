// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::ValidityVTable;
use crate::arrays::Variant;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::validity::Validity;

impl ValidityVTable<Variant> for Variant {
    fn validity(array: ArrayView<'_, Variant>) -> VortexResult<Validity> {
        array.core_storage().validity()
    }

    fn is_valid(
        array: ArrayView<'_, Variant>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        array.core_storage().is_valid(index, ctx)
    }
}
