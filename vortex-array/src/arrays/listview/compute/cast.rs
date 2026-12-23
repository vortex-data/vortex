// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ListView;
use crate::arrays::ListViewArray;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::listview::ListViewRebuildMode;
use crate::arrays::nested_cast::cast_child;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_supported;
use crate::validity::Validity;

fn build_with_validity(
    array: ArrayView<'_, ListView>,
    new_elements: ArrayRef,
    validity: Validity,
) -> ArrayRef {
    // SAFETY: Each offset and size addresses the same range in the length-preserving cast.
    // The new validity has one bit per list and does not change which lists are present.
    unsafe {
        ListViewArray::new_unchecked(
            new_elements,
            array.offsets().clone(),
            array.sizes().clone(),
            validity,
        )
        .with_zero_copy_to_list(array.is_zero_copy_to_list())
    }
    .into_array()
}

impl CastReduce for ListView {
    fn cast(array: ArrayView<'_, ListView>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let Some(target_element_type) = dtype.as_list_element_opt() else {
            return Ok(None);
        };
        if array.elements().dtype() != target_element_type.as_ref() {
            return Ok(None);
        }
        let Some(validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };

        Ok(Some(build_with_validity(
            array,
            array.elements().clone(),
            validity,
        )))
    }
}

impl CastKernel for ListView {
    fn supports(supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        match (source, target) {
            (DType::List(source, _), DType::List(target, _)) => {
                cast_supported(supports, source, target)
            }
            _ => false,
        }
    }

    fn cast(
        array: ArrayView<'_, ListView>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(target_element_type) = dtype.as_list_element_opt() else {
            return Ok(None);
        };

        let validity = array
            .validity()?
            .cast_nullability(dtype.nullability(), array.len(), ctx)?;
        if array.elements().dtype() == target_element_type.as_ref() {
            return Ok(Some(build_with_validity(
                array,
                array.elements().clone(),
                validity,
            )));
        }
        let view = array
            .into_owned()
            .rebuild(ListViewRebuildMode::MakeExactWithEmptyNulls, ctx)?;
        let elements = cast_child(view.elements(), target_element_type, ctx)?;
        Ok(Some(build_with_validity(
            view.as_view(),
            elements,
            validity,
        )))
    }
}
