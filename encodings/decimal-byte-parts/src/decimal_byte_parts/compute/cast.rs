// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_error::VortexResult;

use crate::DecimalByteParts;
use crate::decimal_byte_parts::DecimalBytePartsArrayExt;
use crate::decimal_byte_parts::DecimalBytePartsArraySlotsExt;

impl CastReduce for DecimalByteParts {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        // Check if this is just a nullability change.
        // TODO(mk): Support non-nullability changes as well, e.g. precision.
        if !dtype.eq_ignore_nullability(array.dtype()) {
            return Ok(None);
        }
        // DecimalBytePartsArray can only have Decimal dtype.
        let DType::Decimal(_, target_nullability) = dtype else {
            return Ok(None);
        };

        // Cast the msp array to handle nullability change
        let new_msp = array
            .msp()
            .cast(array.msp().dtype().with_nullability(*target_nullability))?;

        array.with_msp(new_msp).map(|a| Some(a.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::cast::test_cast_conformance;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::DecimalByteParts;
    use crate::DecimalBytePartsArray;
    use crate::decimal_byte_parts::testing::widen_msp;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_cast_decimal_byte_parts_nullability() {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal_dtype = DecimalDType::new(10, 2);
        let array = DecimalByteParts::try_new(
            widen_msp(buffer![100i32, 200, 300, 400].into_array(), decimal_dtype).unwrap(),
            decimal_dtype,
        )
        .unwrap();

        // Cast to nullable decimal
        let casted = array
            .into_array()
            .cast(DType::Decimal(decimal_dtype, Nullability::Nullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Decimal(decimal_dtype, Nullability::Nullable)
        );

        // Verify the values are preserved
        assert_arrays_eq!(
            casted,
            DecimalArray::new(
                buffer![100i64, 200, 300, 400],
                decimal_dtype,
                Validity::AllValid,
                &mut ctx,
            ),
            &mut ctx
        );
    }

    #[test]
    fn test_cast_decimal_byte_parts_nullable_to_non_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal_dtype = DecimalDType::new(10, 2);
        let array = DecimalByteParts::try_new(
            widen_msp(
                PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)]).into_array(),
                decimal_dtype,
            )
            .unwrap(),
            decimal_dtype,
        )
        .unwrap();

        // Cast to non-nullable should fail due to nulls - force evaluation via execute::<Canonical>
        let result = array
            .into_array()
            .cast(DType::Decimal(decimal_dtype, Nullability::NonNullable))
            .and_then(|a| a.assert_not_null())
            .and_then(|a| a.execute::<Canonical>(&mut ctx).map(|c| c.into_array()));
        assert!(result.is_err());
    }

    #[rstest]
    #[case::i32(DecimalByteParts::try_new(
        widen_msp(
            buffer![100i32, 200, 300, 400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2),
    ).unwrap())]
    #[case::i64(DecimalByteParts::try_new(
        buffer![1000i64, 2000, 3000, 4000].into_array(),
        DecimalDType::new(19, 4),
    ).unwrap())]
    #[case::nullable(DecimalByteParts::try_new(
        widen_msp(
            PrimitiveArray::from_option_iter([Some(100i32), None, Some(300), Some(400), None])
            .into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2),
    ).unwrap())]
    #[case::single(DecimalByteParts::try_new(
        buffer![42i32].into_array(),
        DecimalDType::new(5, 1),
    ).unwrap())]
    #[case::negative(DecimalByteParts::try_new(
        widen_msp(
            buffer![-100i32, -200, 300, -400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2),
    ).unwrap())]
    fn test_cast_decimal_byte_parts_conformance(#[case] array: DecimalBytePartsArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
