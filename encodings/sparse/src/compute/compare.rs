// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::compare::scalar_cmp;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexResult;

use crate::Sparse;
use crate::SparseExt as _;

/// Sparse-specific compare kernel.
///
/// When the RHS is a constant scalar, the result of any comparison is itself sparse:
/// every unpatched position resolves to `compare(fill, rhs)`, and every patched position
/// to `compare(patch, rhs)`. We push the comparison into the patches and rebuild a
/// `Sparse<Bool>` with the new fill, preserving downstream sparsity (filter masks, etc.).
///
/// For non-constant RHS we decline and let the canonical fallback handle it.
impl CompareKernel for Sparse {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !lhs.dtype().holds(operator.required_claim()) {
            return Ok(None);
        }

        let Some(rhs_scalar) = rhs.as_constant() else {
            return Ok(None);
        };

        let fill_bool = scalar_cmp(lhs.fill_scalar(), rhs_scalar, operator)?;
        let patches = lhs.patches();

        let new_patches = patches.map_values(|values| {
            let len = values.len();
            values.compare(
                ConstantArray::new(rhs_scalar.clone(), len).into_array(),
                operator,
                CompareMode::TOTAL_ORDER,
            )
        })?;

        Ok(Some(
            Sparse::try_new_from_patches(new_patches, fill_bool)?.into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::compare::CompareKernel;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Sparse;
    use crate::SparseArray;
    use crate::initialize;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        initialize(&session);
        session
    });

    #[test]
    fn sparse_kernel_declines_unclaimed_fill_comparison() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let fill = Scalar::null(DType::Variant(Nullability::Nullable));
        let array = Sparse::try_new(
            buffer![1u64].into_array(),
            ConstantArray::new(fill.clone(), 1).into_array(),
            2,
            fill.clone(),
            &mut ctx,
        )?;
        let rhs = ConstantArray::new(fill, 2).into_array();
        assert!(
            <Sparse as CompareKernel>::compare(
                array.as_view(),
                &rhs,
                CompareOperator::Eq,
                &mut ctx
            )?
            .is_none()
        );
        Ok(())
    }

    #[rstest]
    #[case::eq_fill(Scalar::from(1i32), CompareOperator::Eq)]
    #[case::eq_patch(Scalar::from(10i32), CompareOperator::Eq)]
    #[case::gt(Scalar::from(5i32), CompareOperator::Gt)]
    #[case::lte(Scalar::from(10i32), CompareOperator::Lte)]
    #[case::neq(Scalar::from(1i32), CompareOperator::NotEq)]
    fn compare_matches_canonical(#[case] rhs: Scalar, #[case] op: CompareOperator) {
        let mut ctx = SESSION.create_execution_ctx();
        let array: SparseArray = Sparse::try_new(
            buffer![1u64, 3, 5].into_array(),
            buffer![10i32, 20, 30].into_array(),
            8,
            Scalar::from(1i32),
            &mut ctx,
        )
        .unwrap();
        let arr = array.into_array();
        let len = arr.len();

        // Kernel path: compare pushes through the Sparse encoding.
        let kernel_bool = arr
            .compare(
                ConstantArray::new(rhs.clone(), len).into_array(),
                op,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();

        // Baseline: canonicalize first, then compare on the PrimitiveArray.
        let canonical_input = arr.execute::<Canonical>(&mut ctx).unwrap().into_array();
        let canonical_bool = canonical_input
            .compare(
                ConstantArray::new(rhs, len).into_array(),
                op,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();

        assert_arrays_eq!(kernel_bool, canonical_bool, &mut ctx);
    }
}
