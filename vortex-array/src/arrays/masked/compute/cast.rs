// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::arrays::Masked;
use crate::arrays::masked::MaskedArrayExt;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;

impl CastReduce for Masked {
    fn cast(array: ArrayView<'_, Masked>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if dtype.is_nullable() {
            return Ok(None);
        }
        if array
            .masked_validity()
            .trivially_cast_nullability(Nullability::NonNullable, array.len())?
            .is_none()
        {
            return Ok(None);
        }
        let child = array.child();
        if child.dtype() == dtype {
            Ok(Some(child.clone()))
        } else {
            child.cast(dtype.clone()).map(Some)
        }
    }
}

impl CastKernel for Masked {
    fn cast(
        array: ArrayView<'_, Masked>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if dtype.is_nullable() {
            return Ok(None);
        }
        array
            .masked_validity()
            .cast_nullability(Nullability::NonNullable, array.len(), ctx)?;
        let child = array.child();
        if child.dtype() == dtype {
            Ok(Some(child.clone()))
        } else {
            child.cast(dtype.clone()).map(Some)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::MaskedArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::all_valid(Validity::AllValid)]
    #[case::array_all_true(Validity::Array(BoolArray::from_iter([true, true, true]).into_array()))]
    #[case::mixed(Validity::from_iter([true, false, true]))]
    #[case::all_invalid(Validity::AllInvalid)]
    fn test_cast_masked_conformance(#[case] validity: Validity) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let child = buffer![1i32, 2, 3].into_array();
        let masked = MaskedArray::try_new(child, validity, &mut ctx)?.into_array();
        test_cast_conformance(&masked, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_cast_masked_all_valid_unwraps_in_optimizer() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let child = ConstantArray::new(7i32, 3).into_array();
        let inner = MaskedArray::try_new(child.clone(), Validity::AllValid, &mut ctx)?.into_array();
        let outer = MaskedArray::try_new(inner, Validity::AllValid, &mut ctx)?.into_array();

        let narrowed = outer
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))?
            .optimize_ctx(&*SESSION)?;
        assert!(ArrayRef::ptr_eq(&narrowed, &child));
        assert_arrays_eq!(narrowed, PrimitiveArray::from_iter([7i32, 7, 7]), &mut ctx);
        Ok(())
    }
}
