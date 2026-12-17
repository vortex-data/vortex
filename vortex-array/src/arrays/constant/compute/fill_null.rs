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

    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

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
        let expected = ConstantArray::new(Scalar::from(1), 3).into_array();

        // A non-nullable input has no nulls to fill, so a nullable fill leaves it non-nullable.
        assert!(!actual.dtype().is_nullable());

        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A null fill leaves the input as it is, when optimized and when executed.
    #[test]
    fn null_fill_returns_input() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let null = ConstantArray::new(Scalar::null_native::<i32>(), 1).into_array();

        let array = FillNull::try_new(null.clone(), null.clone())?
            .into_array()
            .optimize_ctx(&*SESSION)?;

        assert_arrays_eq!(array, null, &mut ctx);
        Ok(())
    }

    /// A fill whose nested nullability differs from the input's gives the dtype that fill_null
    /// declares: the input's dtype with the fill's nullability.
    #[rstest]
    #[case::valid_input(Scalar::struct_(input_dtype(), [Scalar::from(101u8)]))]
    #[case::null_input(Scalar::null(input_dtype()))]
    fn fill_with_other_nested_nullability(#[case] input: Scalar) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let fill_dtype = DType::struct_(
            [("a", DType::Primitive(PType::U8, Nullability::Nullable))],
            Nullability::Nullable,
        );
        let fill = Scalar::struct_(fill_dtype, [Scalar::primitive(69u8, Nullability::Nullable)]);
        let expected_value = if input.is_null() {
            Scalar::struct_(input_dtype(), [Scalar::from(69u8)])
        } else {
            input.clone()
        };

        let array = FillNull::try_new(
            ConstantArray::new(input, 2).into_array(),
            ConstantArray::new(fill, 2).into_array(),
        )?
        .into_array();
        let optimized = array.optimize_ctx(&*SESSION)?;

        assert_eq!(optimized.dtype(), array.dtype());
        assert_arrays_eq!(
            optimized,
            ConstantArray::new(expected_value, 2).into_array(),
            &mut ctx
        );
        Ok(())
    }

    fn input_dtype() -> DType {
        DType::struct_(
            [("a", DType::Primitive(PType::U8, Nullability::NonNullable))],
            Nullability::Nullable,
        )
    }
}
