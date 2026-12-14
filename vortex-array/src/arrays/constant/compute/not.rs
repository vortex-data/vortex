// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::scalar_fn::builtin::not::NotReduce;
use crate::scalar_fn::builtin::not::not_scalar;

impl NotReduce for Constant {
    fn invert(array: ArrayView<'_, Constant>) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            ConstantArray::new(not_scalar(array.scalar()), array.len()).into_array(),
        ))
    }
}
