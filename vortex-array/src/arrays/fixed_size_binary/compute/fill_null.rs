// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Null replacement for fixed-size binary arrays.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::fixed_width;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::fill_null::FillNullKernel;
use crate::validity::Validity;

impl FillNullKernel for FixedSizeBinary {
    fn fill_null(
        array: ArrayView<'_, Self>,
        fill_value: &Scalar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let result_validity = Validity::from(fill_value.dtype().nullability());
        let fill_bytes = fill_value
            .as_binary()
            .value()
            .vortex_expect("fill_null dispatch validates that the fill value is non-null");

        fixed_width::fill_null(array, fill_bytes, result_validity, ctx)
            .map(|filled| Some(filled.into_array()))
    }

    fn supports(_supports: SupportsFn<'_>, input: &DType, _fill: &DType) -> bool {
        input.is_fixed_size_binary()
    }
}
