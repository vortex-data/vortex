// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::fill_null::FillNullReduce;
use crate::scalar_fn::builtin::fill_null::fill_null_constant;

impl FillNullReduce for Constant {
    fn fill_null(
        array: ArrayView<'_, Constant>,
        fill_value: &Scalar,
    ) -> VortexResult<Option<ArrayRef>> {
        fill_null_constant(array, fill_value).map(Some)
    }
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray as _;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::fill_null::FillNull;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_null() {
        let mut ctx = SESSION.create_execution_ctx();
        let actual = ConstantArray::new(Scalar::null_native::<i32>(), 3)
            .into_array()
            .fill_null(Scalar::from(1))
            .unwrap();
        let expected = ConstantArray::new(Scalar::from(1), 3).into_array();

        assert!(!actual.dtype().is_nullable());

        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    #[test]
    fn test_non_null() {
        let mut ctx = SESSION.create_execution_ctx();
        let actual = ConstantArray::new(Scalar::from(Some(1)), 3)
            .into_array()
            .fill_null(Scalar::from(2))
            .unwrap();
        let expected = ConstantArray::new(Scalar::from(1), 3).into_array();

        assert!(!actual.dtype().is_nullable());

        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    #[test]
    fn test_non_nullable_with_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        let actual = ConstantArray::new(Scalar::from(1), 3)
            .into_array()
            .fill_null(Scalar::new(
                DType::Primitive(PType::I32, Nullability::Nullable),
                Some(2.into()),
            ))
            .unwrap();
        let expected = ConstantArray::new(
            Scalar::new(
                DType::Primitive(PType::I32, Nullability::Nullable),
                Some(1.into()),
            ),
            3,
        )
        .into_array();

        assert!(!Scalar::from(1).dtype().is_nullable());

        assert!(actual.dtype().is_nullable());

        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A null fill fails when the array executes, not when it is optimized.
    #[test]
    fn null_fill_fails_on_execute() -> VortexResult<()> {
        let null = ConstantArray::new(Scalar::null_native::<i32>(), 1).into_array();

        let array = FillNull::try_new(null.clone(), null)?
            .into_array()
            .optimize_ctx(&*SESSION)?;

        let error = array
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .unwrap_err();
        assert!(error.to_string().contains("non-null fill value"));
        Ok(())
    }
}
