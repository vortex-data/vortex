// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::fill_null::FillNullKernel;
use vortex_array::scalar_fn::builtin::fill_null::fill_null_scalar;
use vortex_error::VortexResult;

use crate::Sparse;
use crate::SparseExt as _;

/// Fill the default value once and each patch separately to keep the array sparse.
impl FillNullKernel for Sparse {
    fn fill_null(
        array: ArrayView<'_, Self>,
        fill_value: &Scalar,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let new_fill = fill_null_scalar(array.fill_scalar(), fill_value)?;
        let new_patches = array
            .patches()
            .map_values(|values| values.fill_null(fill_value.clone()))?;

        Ok(Some(
            Sparse::try_new_from_patches(new_patches, new_fill)?.into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Sparse;
    use crate::initialize;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        initialize(&session);
        session
    });

    #[rstest]
    #[case::null_default(
        buffer![1u64, 3, 5].into_array(),
        PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]).into_array(),
        8,
        Scalar::from(None::<i32>),
    )]
    #[case::present_default(
        buffer![0u64, 2].into_array(),
        PrimitiveArray::from_option_iter([Some(7i32), None]).into_array(),
        4,
        Scalar::primitive(1i32, Nullability::Nullable),
    )]
    fn fill_null_matches_canonical(
        #[case] indices: ArrayRef,
        #[case] values: ArrayRef,
        #[case] len: usize,
        #[case] default: Scalar,
        #[values(Nullability::NonNullable, Nullability::Nullable)] nullability: Nullability,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = Sparse::try_new(indices, values, len, default, &mut ctx)?.into_array();
        let fill = Scalar::primitive(0i32, nullability);

        let kernel = array.fill_null(fill.clone())?;
        let canonical_input = array.execute::<Canonical>(&mut ctx)?.into_array();
        let baseline = canonical_input.fill_null(fill)?;

        assert_arrays_eq!(kernel, baseline, &mut ctx);
        Ok(())
    }
}
