// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ConstantArray;
use crate::arrays::Null;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;

impl CastReduce for Null {
    fn cast(array: ArrayView<'_, Null>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !dtype.is_nullable() {
            vortex_bail!("Cannot cast Null to {}", dtype);
        }
        if dtype == &DType::Null {
            return Ok(Some(array.array().clone()));
        }

        let scalar = Scalar::null(dtype.clone());
        Ok(Some(ConstantArray::new(scalar, array.len()).into_array()))
    }
}

/// Executes the same cast as [`CastReduce`], so that the cast has an execute-parent kernel on
/// `Null` to declare which targets it supports.
impl CastKernel for Null {
    fn cast(
        array: ArrayView<'_, Null>,
        dtype: &DType,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Null as CastReduce>::cast(array, dtype)
    }

    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        matches!(source, DType::Null) && target.is_nullable()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::NullArray;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_cast_null_to_null() {
        let null_array = NullArray::new(5);
        let result = null_array.into_array().cast(DType::Null).unwrap();
        assert_eq!(result.len(), 5);
        assert_eq!(result.dtype(), &DType::Null);
    }

    #[test]
    fn test_cast_null_to_nullable_succeeds() {
        let null_array = NullArray::new(5);
        let result = null_array
            .into_array()
            .cast(DType::Primitive(PType::I32, Nullability::Nullable))
            .unwrap();

        // Should create a ConstantArray of nulls
        assert_eq!(result.len(), 5);
        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );

        // Verify all values are null
        for i in 0..5 {
            assert!(
                result
                    .execute_scalar(i, &mut SESSION.create_execution_ctx())
                    .unwrap()
                    .is_null()
            );
        }
    }

    #[test]
    fn test_cast_null_to_non_nullable_fails() {
        let null_array = NullArray::new(5);
        let result = null_array
            .into_array()
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))
            .and_then(|cast| cast.assert_not_null())
            .and_then(|cast| cast.optimize_ctx(&SESSION))
            .and_then(|cast| cast.execute::<Canonical>(&mut SESSION.create_execution_ctx()));
        assert!(result.is_err());
    }

    #[rstest]
    #[case(NullArray::new(5))]
    #[case(NullArray::new(1))]
    #[case(NullArray::new(100))]
    #[case(NullArray::new(0))]
    fn test_cast_null_conformance(#[case] array: NullArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
