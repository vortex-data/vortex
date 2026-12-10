// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::List;
use crate::arrays::ListArray;
use crate::arrays::list::ListArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_is_infallible_for_values;

impl CastReduce for List {
    fn cast(array: ArrayView<'_, List>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let Some(target_element_type) = dtype.as_list_element_opt() else {
            return Ok(None);
        };

        let Some(validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        // A fallible cast must not be pushed onto unreferenced or null-list elements.
        if !cast_is_infallible_for_values(array.elements().dtype(), target_element_type)
            || (!target_element_type.is_nullable()
                && !array.elements().validity()?.definitely_no_nulls())
        {
            return Ok(None);
        }

        let new_elements = array.elements().cast((**target_element_type).clone())?;

        Ok(Some(
            unsafe { ListArray::new_unchecked(new_elements, array.offsets().clone(), validity) }
                .into_array(),
        ))
    }
}

impl CastKernel for List {
    fn cast(
        array: ArrayView<'_, List>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(target_element_type) = dtype.as_list_element_opt() else {
            return Ok(None);
        };

        let validity = array
            .validity()?
            .cast_nullability(dtype.nullability(), array.len(), ctx)?;
        let array = if cast_is_infallible_for_values(array.elements().dtype(), target_element_type)
            && (target_element_type.is_nullable()
                || array.elements().validity()?.definitely_no_nulls())
        {
            array.into_owned()
        } else {
            // Drop unreferenced and null-list elements so a fallible cast does not fail on
            // values no valid list references.
            array.into_owned().compact(ctx)?
        };
        let new_elements = array.elements().cast((**target_element_type).clone())?;

        Ok(Some(
            unsafe { ListArray::new_unchecked(new_elements, array.offsets().clone(), validity) }
                .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray;
    use crate::RecursiveCanonical;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ListArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_cast_list_success() {
        let mut ctx = SESSION.create_execution_ctx();
        let list = ListArray::try_new(
            buffer![1i32, 2, 3, 4].into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .unwrap();

        let target_dtype = DType::List(
            Arc::new(DType::Primitive(PType::U64, Nullability::Nullable)),
            Nullability::Nullable,
        );

        let result = list
            .clone()
            .into_array()
            .cast(target_dtype.clone())
            .unwrap();
        assert_eq!(result.dtype(), &target_dtype);
        assert_eq!(result.len(), list.len());
        let expected = ListArray::new(
            PrimitiveArray::from_option_iter([Some(1u64), Some(2), Some(3)]).into_array(),
            buffer![0u32, 2, 3].into_array(),
            Validity::AllValid,
            &mut ctx,
        );
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_to_wrong_type() {
        let mut ctx = SESSION.create_execution_ctx();
        let list = ListArray::try_new(
            buffer![0i32, 2, 3, 4].into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .unwrap();

        let target_dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
        // can't cast list to u64

        let result = list
            .into_array()
            .cast(target_dtype)
            .and_then(|a| a.execute::<Canonical>(&mut SESSION.create_execution_ctx()))
            .map(|c| c.into_array());
        assert!(result.is_err());
    }

    #[test]
    fn test_cant_cast_nulls_to_non_null() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test that if list has nulls, the conversion will fail

        // Nulls in the list itself
        let list = ListArray::try_new(
            buffer![0i32, 2, 3, 4].into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::Array(BoolArray::from_iter(vec![false, true]).into_array()),
            &mut ctx,
        )
        .unwrap();

        let target_dtype = DType::List(
            Arc::new(DType::Primitive(PType::U64, Nullability::Nullable)),
            Nullability::NonNullable,
        );

        let result = list
            .into_array()
            .cast(target_dtype)
            .and_then(|a| a.execute::<Canonical>(&mut SESSION.create_execution_ctx()))
            .map(|c| c.into_array());
        assert!(result.is_err());

        // Nulls in list element array — the inner cast error is deferred until
        // the elements are executed.
        let list = ListArray::try_new(
            PrimitiveArray::from_option_iter([Some(0i32), Some(2), None, None]).into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .unwrap();

        let target_dtype = DType::List(
            Arc::new(DType::Primitive(PType::U64, Nullability::NonNullable)),
            Nullability::NonNullable,
        );

        let result = list.into_array().cast(target_dtype).and_then(|a| {
            a.execute::<RecursiveCanonical>(&mut SESSION.create_execution_ctx())
                .map(|c| c.0.into_array())
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_cast_list_ignores_unreferenced_and_null_list_elements() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // Elements contain out-of-range values before the first list, under the null list, and
        // after the last list.
        let list = ListArray::try_new(
            buffer![256u16, 10, 20, 256, 30, 256].into_array(),
            buffer![1u32, 3, 4, 5].into_array(),
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
            &mut ctx,
        )?;
        let target_dtype = DType::List(
            Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
            Nullability::Nullable,
        );

        let casted = list
            .into_array()
            .cast(target_dtype)?
            .optimize_ctx(&session)?;
        let expected = ListArray::try_new(
            buffer![10u8, 20, 30].into_array(),
            buffer![0u32, 2, 2, 3].into_array(),
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
            &mut ctx,
        )?;
        assert_arrays_eq!(casted, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case(create_simple_list())]
    #[case(create_nullable_list())]
    #[case(create_string_list())]
    #[case(create_nested_list())]
    #[case(create_empty_lists())]
    fn test_cast_list_conformance(#[case] array: ListArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    fn create_simple_list() -> ListArray {
        let mut ctx = SESSION.create_execution_ctx();
        let data = buffer![1i32, 2, 3, 4, 5, 6].into_array();
        let offsets = buffer![0i64, 2, 2, 5, 6].into_array();

        ListArray::try_new(data, offsets, Validity::NonNullable, &mut ctx).unwrap()
    }

    fn create_nullable_list() -> ListArray {
        let mut ctx = SESSION.create_execution_ctx();
        let data = PrimitiveArray::from_option_iter([
            Some(10i64),
            None,
            Some(20),
            Some(30),
            None,
            Some(40),
        ])
        .into_array();
        let offsets = buffer![0i64, 3, 6].into_array();
        let validity = Validity::Array(BoolArray::from_iter(vec![true, false]).into_array());

        ListArray::try_new(data, offsets, validity, &mut ctx).unwrap()
    }

    fn create_string_list() -> ListArray {
        let mut ctx = SESSION.create_execution_ctx();
        let data = VarBinArray::from_iter(
            vec![Some("hello"), Some("world"), Some("foo"), Some("bar")],
            DType::Utf8(Nullability::NonNullable),
        )
        .into_array();
        let offsets = buffer![0i64, 2, 4].into_array();

        ListArray::try_new(data, offsets, Validity::NonNullable, &mut ctx).unwrap()
    }

    fn create_nested_list() -> ListArray {
        let mut ctx = SESSION.create_execution_ctx();
        // Create inner lists: [[1, 2], [3], [4, 5, 6]]
        let inner_data = buffer![1i32, 2, 3, 4, 5, 6].into_array();
        let inner_offsets = buffer![0i64, 2, 3, 6].into_array();
        let inner_list =
            ListArray::try_new(inner_data, inner_offsets, Validity::NonNullable, &mut ctx)
                .unwrap()
                .into_array();

        // Create outer list: [[[1, 2], [3]], [[4, 5, 6]]]
        let outer_offsets = buffer![0i64, 2, 3].into_array();

        ListArray::try_new(inner_list, outer_offsets, Validity::NonNullable, &mut ctx).unwrap()
    }

    fn create_empty_lists() -> ListArray {
        let mut ctx = SESSION.create_execution_ctx();
        let data = buffer![42u8].into_array();
        let offsets = buffer![0i64, 0, 0, 1].into_array();

        ListArray::try_new(data, offsets, Validity::NonNullable, &mut ctx).unwrap()
    }
}
