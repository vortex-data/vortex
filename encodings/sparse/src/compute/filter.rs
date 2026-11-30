// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::filter::FilterKernel;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::ConstantArray;
use crate::Sparse;
use crate::SparseExt as _;
impl FilterKernel for Sparse {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let new_length = mask.true_count();

        let Some(new_patches) = array.patches().filter(mask, ctx)? else {
            return Ok(Some(
                ConstantArray::new(array.fill_scalar().clone(), new_length).into_array(),
            ));
        };

        Ok(Some(
            Sparse::try_new_from_patches(new_patches, array.fill_scalar().clone())?.into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::filter::test_filter_conformance;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::Sparse;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_filter_sparse_array() {
        let mut ctx = SESSION.create_execution_ctx();
        let null_fill_value = Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable));
        test_filter_conformance(
            &Sparse::try_new(
                buffer![1u64, 2, 4].into_array(),
                buffer![100i32, 200, 300]
                    .into_array()
                    .cast(null_fill_value.dtype().clone())
                    .unwrap(),
                5,
                null_fill_value,
                &mut ctx,
            )
            .unwrap()
            .into_array(),
            &mut SESSION.create_execution_ctx(),
        );

        let ten_fill_value = Scalar::from(10i32);
        test_filter_conformance(
            &Sparse::try_new(
                buffer![1u64, 2, 4].into_array(),
                buffer![100i32, 200, 300].into_array(),
                5,
                ten_fill_value,
                &mut ctx,
            )
            .unwrap()
            .into_array(),
            &mut SESSION.create_execution_ctx(),
        )
    }
}
