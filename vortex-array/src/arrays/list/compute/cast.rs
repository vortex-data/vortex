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
use crate::arrays::nested_cast::cast_child;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;

impl CastReduce for List {
    fn cast(array: ArrayView<'_, List>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let Some(target_element_type) = dtype.as_list_element_opt() else {
            return Ok(None);
        };
        if array.elements().dtype() != target_element_type.as_ref() {
            return Ok(None);
        }

        let Some(validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };

        // SAFETY: Only the outer nullability changes. The offsets and elements stay paired.
        Ok(Some(
            unsafe {
                ListArray::new_unchecked(
                    array.elements().clone(),
                    array.offsets().clone(),
                    validity,
                )
            }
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

        let list = array.into_owned().compact(ctx)?;
        let new_elements = cast_child(list.elements(), target_element_type, ctx)?;

        // SAFETY: The compacted offsets still address one result per retained element.
        Ok(Some(
            unsafe { ListArray::new_unchecked(new_elements, list.offsets().clone(), validity) }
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
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::ListArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn cast_skips_unused_ends_and_null_lists() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = Validity::from_iter([true, false, true]);
        let list = ListArray::try_new(
            buffer![1000i32, 1, 1000, 2, 1000].into_array(),
            buffer![1u32, 2, 3, 4].into_array(),
            validity.clone(),
            &mut ctx,
        )?;
        let expected = ListArray::try_new(
            buffer![1i8, 2].into_array(),
            buffer![0u32, 1, 1, 2].into_array(),
            validity,
            &mut ctx,
        )?;
        let cast = list.into_array().cast(expected.dtype().clone())?;
        assert_arrays_eq!(cast, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn cast_preserves_null_lists_but_requires_valid_elements() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let target = DType::list(DType::from(PType::I64), Nullability::NonNullable);
        let elements = PrimitiveArray::from_option_iter([Some(1i32), None]).into_array();
        let offsets = buffer![0u32, 2].into_array();
        let list = ListArray::try_new(
            elements.clone(),
            offsets.clone(),
            Validity::AllInvalid,
            &mut ctx,
        )?;
        let cast = list.into_array().cast(target.clone())?;
        assert_eq!(cast.dtype(), &target.as_nullable());
        let expected = ConstantArray::new(Scalar::null(target.as_nullable()), 1);
        assert_arrays_eq!(cast, expected, &mut ctx);

        let list = ListArray::try_new(elements, offsets, Validity::AllValid, &mut ctx)?;
        let cast = list.into_array().cast(target)?;
        assert!(cast.execute::<Canonical>(&mut ctx).is_err());
        Ok(())
    }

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
        let list = ListArray::try_new(
            buffer![0i32, 2, 3, 4].into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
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

        // Nulls in the list itself survive the cast, which keeps the input's outer nullability.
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
            .cast(target_dtype.clone())
            .and_then(|a| a.execute::<Canonical>(&mut SESSION.create_execution_ctx()))
            .map(|c| c.into_array())
            .unwrap();
        assert_eq!(result.dtype(), &target_dtype.as_nullable());

        // Removing that outer nullability rejects the null row.
        let list = ListArray::try_new(
            buffer![0i32, 2, 3, 4].into_array(),
            buffer![0, 2, 3].into_array(),
            Validity::Array(BoolArray::from_iter(vec![false, true]).into_array()),
            &mut ctx,
        )
        .unwrap();
        let result = list
            .into_array()
            .cast(target_dtype)
            .and_then(|a| a.assert_not_null())
            .and_then(|a| a.execute::<Canonical>(&mut SESSION.create_execution_ctx()))
            .map(|c| c.into_array());
        assert!(result.is_err());

        // A reachable null element must fail before a consumer can skip the elements.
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

        let result = list
            .into_array()
            .cast(target_dtype)
            .and_then(|a| a.execute::<Canonical>(&mut ctx));
        assert!(result.is_err());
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
