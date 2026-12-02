// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::scalar_fn::builtin::mask::MaskReduce;
use crate::validity::Validity;

impl MaskReduce for FixedSizeBinary {
    const VALIDITY_IS_METADATA_ONLY: bool = true;

    fn mask(
        array: ArrayView<'_, FixedSizeBinary>,
        mask: &ArrayRef,
    ) -> VortexResult<Option<ArrayRef>> {
        let masked = FixedSizeBinaryArray::try_new_handle(
            array.buffer_handle().clone(),
            array.byte_width(),
            array.validity()?.and(Validity::Array(mask.clone()))?,
            array.len(),
        )?;
        Ok(Some(masked.into_array()))
    }
}
