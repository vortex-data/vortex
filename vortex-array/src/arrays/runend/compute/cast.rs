// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::IntoArray;
use crate::arrays::runend::RunEnd;
use crate::arrays::runend::array::RunEndArrayExt;
use crate::arrays::runend::array::RunEndArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_is_infallible_for_values;

impl CastReduce for RunEnd {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !cast_is_infallible_for_values(array.dtype(), dtype)
            || (!dtype.is_nullable() && !array.values().validity()?.definitely_no_nulls())
        {
            return Ok(None);
        }

        let ends = array.ends().clone();
        let values = array.values().cast(dtype.clone())?;
        // SAFETY: The cast preserves the number of values paired with the original ends.
        Ok(Some(
            unsafe { RunEnd::new_unchecked(ends, values, array.offset(), array.len()) }
                .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::EmptyMetadata;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ExtensionArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::runend::RunEnd;
    use crate::arrays::runend::RunEndArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDType;
    use crate::extension::tests::Opaque;
    use crate::test_harness::ExpectedOutcome;
    use crate::test_harness::assert_execution_paths;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_cast_runend_ignores_unreferenced_null_extension() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let ext_dtype = ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::Nullable)?.erased();
        let values = ExtensionArray::try_new(
            ext_dtype,
            PrimitiveArray::from_option_iter([None, Some(5i64)]).into_array(),
        )?;
        let runs = RunEnd::try_new_offset_length(
            buffer![1u32, 2].into_array(),
            values.into_array(),
            1,
            1,
            &mut ctx,
        )?;
        let target = ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::NonNullable)?.erased();
        let expected = ExtensionArray::try_new(target.clone(), buffer![5i64].into_array())?;
        assert_execution_paths(
            &[runs.into_array()],
            |inputs| {
                inputs[0]
                    .cast(DType::Extension(target.clone()))?
                    .assert_not_null()
            },
            ExpectedOutcome::Array(expected.into_array()),
            &mut ctx,
        );
        Ok(())
    }

    #[test]
    fn decode_skips_unused_runs_with_lazy_cast_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = buffer![300i32, 5, 400]
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?;
        let runs = RunEnd::try_new_offset_length(
            buffer![1u32, 3, 4].into_array(),
            values,
            1,
            2,
            &mut ctx,
        )?;
        assert_arrays_eq!(runs, buffer![5i8, 5].into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_cast_runend_ignores_unreferenced_overflow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let runs = RunEnd::try_new_offset_length(
            buffer![1u32, 2].into_array(),
            buffer![5i64, i64::MAX].into_array(),
            0,
            1,
            &mut ctx,
        )?;
        assert_execution_paths(
            &[runs.into_array()],
            |inputs| inputs[0].cast(DType::Primitive(PType::I32, Nullability::NonNullable)),
            ExpectedOutcome::Array(buffer![5i32].into_array()),
            &mut ctx,
        );
        Ok(())
    }

    #[test]
    fn test_cast_empty_runend_rejects_unsupported_dtype() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let runs = RunEnd::try_new_offset_length(
            buffer![1u32].into_array(),
            buffer![5i64].into_array(),
            0,
            0,
            &mut ctx,
        )?;
        assert_execution_paths(
            &[runs.into_array()],
            |inputs| inputs[0].cast(DType::Utf8(Nullability::NonNullable)),
            ExpectedOutcome::Error,
            &mut ctx,
        );
        Ok(())
    }

    #[test]
    fn test_cast_runend_i32_to_i64() {
        let mut ctx = SESSION.create_execution_ctx();
        let runend = RunEnd::try_new(
            buffer![3u64, 5, 8, 10].into_array(),
            buffer![100i32, 200, 100, 300].into_array(),
            &mut ctx,
        )
        .unwrap();

        let casted = runend
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::I64, Nullability::NonNullable)
        );

        assert_arrays_eq!(
            casted,
            PrimitiveArray::from_iter([100i64, 100, 100, 200, 200, 100, 100, 100, 300, 300]),
            &mut ctx
        );
    }

    #[test]
    fn test_cast_runend_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        let runend = RunEnd::try_new(
            buffer![2u64, 4, 7].into_array(),
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(20)]).into_array(),
            &mut ctx,
        )
        .unwrap();

        let casted = runend
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::Nullable))
            .unwrap();
        assert_eq!(
            casted.dtype(),
            &DType::Primitive(PType::I64, Nullability::Nullable)
        );
        assert_arrays_eq!(
            casted,
            PrimitiveArray::from_option_iter([
                Some(10i64),
                Some(10),
                None,
                None,
                Some(20),
                Some(20),
                Some(20)
            ]),
            &mut ctx
        );
    }

    #[test]
    fn test_cast_runend_with_offset() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a RunEndArray: [100, 100, 100, 200, 200, 300, 300, 300, 300, 300]
        let runend = RunEnd::try_new(
            buffer![3u64, 5, 10].into_array(),
            buffer![100i32, 200, 300].into_array(),
            &mut ctx,
        )
        .unwrap();

        // Slice it to get offset 3, length 5: [200, 200, 300, 300, 300]
        let sliced = runend.slice(3..8).unwrap();

        // Verify the slice is correct before casting
        assert_arrays_eq!(
            sliced,
            PrimitiveArray::from_iter([200, 200, 300, 300, 300]),
            &mut ctx
        );

        // Cast the sliced array
        let casted = sliced
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))
            .unwrap();

        // Verify the cast preserved the offset
        assert_arrays_eq!(
            casted,
            PrimitiveArray::from_iter([200i64, 200, 300, 300, 300]),
            &mut ctx
        );
    }

    type RunEndBuilder = fn(&mut crate::ExecutionCtx) -> RunEndArray;

    #[rstest]
    #[case(|ctx: &mut crate::ExecutionCtx| RunEnd::try_new(
        buffer![3u64, 5, 8].into_array(),
        buffer![100i32, 200, 300].into_array(),
        ctx,
    ).unwrap())]
    #[case(|ctx: &mut crate::ExecutionCtx| RunEnd::try_new(
        buffer![1u64, 4, 10].into_array(),
        buffer![1.5f32, 2.5, 3.5].into_array(),
        ctx,
    ).unwrap())]
    #[case(|ctx: &mut crate::ExecutionCtx| RunEnd::try_new(
        buffer![2u64, 3, 5].into_array(),
        PrimitiveArray::from_option_iter([Some(42i32), None, Some(84)]).into_array(),
        ctx,
    ).unwrap())]
    #[case(|ctx: &mut crate::ExecutionCtx| RunEnd::try_new(
        buffer![10u64].into_array(),
        buffer![255u8].into_array(),
        ctx,
    ).unwrap())]
    #[case(|ctx: &mut crate::ExecutionCtx| RunEnd::try_new(
        buffer![2u64, 4, 6, 8, 10].into_array(),
        BoolArray::from_iter(vec![true, false, true, false, true]).into_array(),
        ctx,
    ).unwrap())]
    fn test_cast_runend_conformance(#[case] build: RunEndBuilder) {
        let mut ctx = SESSION.create_execution_ctx();
        let array = build(&mut ctx);
        test_cast_conformance(&array.into_array(), &mut ctx);
    }
}
