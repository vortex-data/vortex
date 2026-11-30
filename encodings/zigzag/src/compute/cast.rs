// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_error::VortexResult;

use crate::ZigZag;
use crate::array::ZigZagArraySlotsExt;
impl CastReduce for ZigZag {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !dtype.is_signed_int() {
            return Ok(None);
        }

        let new_encoded_dtype =
            DType::Primitive(dtype.as_ptype().to_unsigned(), dtype.nullability());
        let new_encoded = array.encoded().cast(new_encoded_dtype)?;
        Ok(Some(ZigZag::try_new(new_encoded)?.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::cast::test_cast_conformance;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ZigZagArray;
    use crate::zigzag_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_cast_zigzag_preserves_encoding() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter([-100i32, -50, 0, 25, 100]);
        let zigzag = zigzag_encode(values.as_view())?;

        let widened = zigzag
            .clone()
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;
        assert_eq!(widened.encoding_id().as_ref(), "vortex.zigzag");
        assert_arrays_eq!(
            widened,
            PrimitiveArray::from_iter([-100i64, -50, 0, 25, 100]),
            &mut ctx
        );

        let narrowed = zigzag
            .into_array()
            .cast(DType::Primitive(PType::I16, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;
        assert_eq!(narrowed.encoding_id().as_ref(), "vortex.zigzag");
        assert_arrays_eq!(
            narrowed,
            PrimitiveArray::from_iter([-100i16, -50, 0, 25, 100]),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case(zigzag_encode(PrimitiveArray::from_iter([-100i32, -50, -1, 0, 1, 50, 100]).as_view()).unwrap())]
    #[case(zigzag_encode(PrimitiveArray::from_iter([-1000i64, -1, 0, 1, 1000]).as_view()).unwrap())]
    #[case(zigzag_encode(PrimitiveArray::from_option_iter([Some(-5i16), None, Some(0), Some(5), None]).as_view()).unwrap())]
    #[case(zigzag_encode(PrimitiveArray::from_iter([i32::MIN, -1, 0, 1, i32::MAX]).as_view()).unwrap())]
    fn test_cast_zigzag_conformance(#[case] array: ZigZagArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
