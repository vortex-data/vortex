// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_error::VortexResult;

use crate::ConstantArray;
use crate::Sparse;
use crate::SparseExt as _;
impl TakeExecute for Sparse {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let patches_take = if array.fill_scalar().is_null() {
            array.patches().take(indices, ctx)?
        } else {
            array.patches().take_with_nulls(indices, ctx)?
        };

        let Some(new_patches) = patches_take else {
            let result_fill_scalar = array.fill_scalar().cast(
                &array
                    .dtype()
                    .union_nullability(indices.dtype().nullability()),
            )?;
            return Ok(Some(
                ConstantArray::new(result_fill_scalar, indices.len()).into_array(),
            ));
        };

        // See `SparseEncoding::slice`.
        if new_patches.array_len() == new_patches.values().len() {
            return Ok(Some(new_patches.into_values()));
        }

        Ok(Some(
            Sparse::try_new_from_patches(
                new_patches,
                array.fill_scalar().cast(
                    &array
                        .dtype()
                        .union_nullability(indices.dtype().nullability()),
                )?,
            )?
            .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::Sparse;
    use crate::SparseArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case(Sparse::try_new(
        buffer![0u64, 37, 47, 99].into_array(),
        PrimitiveArray::new(buffer![1.23f64, 0.47, 9.99, 3.5], Validity::AllValid).into_array(),
        100,
        Scalar::null_native::<f64>(),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    #[case(Sparse::try_new(
        buffer![1u32, 3, 7, 8, 9].into_array(),
        buffer![10, 8, 3, 2, 1].into_array(),
        10,
        Scalar::from(0i32),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    #[case({
        let nullable_values = PrimitiveArray::from_option_iter([Some(100i64), None, Some(300)]);
        Sparse::try_new(
            buffer![2u64, 4, 6].into_array(),
            nullable_values.into_array(),
            10,
            Scalar::null_native::<i64>(),
            &mut SESSION.create_execution_ctx(),
        ).unwrap()
    })]
    #[case(Sparse::try_new(
        buffer![5u64].into_array(),
        buffer![999i32].into_array(),
        20,
        Scalar::from(-1i32),
        &mut SESSION.create_execution_ctx(),
    ).unwrap())]
    fn test_take_sparse_conformance(#[case] sparse: SparseArray) {
        test_take_conformance(&sparse.into_array(), &mut SESSION.create_execution_ctx());
    }
}
