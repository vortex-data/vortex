// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Extension;
use crate::arrays::ExtensionArray;
use crate::arrays::extension::ExtensionArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_supported;

impl CastReduce for Extension {
    fn cast(array: ArrayView<'_, Extension>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if array.dtype().as_nullable() != dtype.as_nullable() {
            return Ok(None);
        }

        let DType::Extension(ext_dtype) = dtype else {
            unreachable!("Already verified we have an extension dtype");
        };

        let new_storage = array
            .storage_array()
            .cast(ext_dtype.storage_dtype().clone())?;

        Ok(Some(
            ExtensionArray::new(ext_dtype.clone(), new_storage).into_array(),
        ))
    }
}

/// Executes the same cast as [`CastReduce`], so that the cast has an execute-parent kernel on
/// `Extension` to declare which targets it supports.
impl CastKernel for Extension {
    fn cast(
        array: ArrayView<'_, Extension>,
        dtype: &DType,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Extension as CastReduce>::cast(array, dtype)
    }

    fn supports(supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        match (source, target) {
            // The same extension type, whose storage casts.
            (DType::Extension(source), DType::Extension(target)) => {
                source.with_nullability(Nullability::Nullable)
                    == target.with_nullability(Nullability::Nullable)
                    && cast_supported(supports, source.storage_dtype(), target.storage_dtype())
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_session::VortexSession;

    use super::*;
    use crate::EmptyMetadata;
    use crate::IntoArray;
    use crate::RecursiveCanonical;
    use crate::arrays::ConstantArray;
    use crate::arrays::ListArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::extension::ExtDType;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::executor::VortexSessionExecute;
    use crate::extension::tests::Opaque;
    use crate::extension::tests::extension_dtype as make_extension_dtype;
    use crate::extension::tests::extension_dtype_with_id as make_extension_dtype_with_id;
    use crate::scalar::Scalar;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::cast::Cast;
    use crate::test_harness::ExpectedOutcome;
    use crate::test_harness::assert_execution_paths;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn cast_same_ext_dtype() {
        let ext_dtype = first_extension_ext_dtype(0, Nullability::NonNullable);
        let storage = Buffer::<i64>::empty().into_array();

        let arr = ExtensionArray::new(ext_dtype.clone(), storage);

        let output = arr
            .clone()
            .into_array()
            .cast(DType::Extension(ext_dtype.clone()))
            .unwrap();
        assert_eq!(arr.len(), output.len());
        assert_eq!(arr.dtype(), output.dtype());
        assert_eq!(output.dtype(), &DType::Extension(ext_dtype));
    }

    #[test]
    fn cast_same_ext_dtype_differet_nullability() {
        let ext_dtype = first_extension_ext_dtype(0, Nullability::NonNullable);
        let storage = Buffer::<i64>::empty().into_array();

        let arr = ExtensionArray::new(ext_dtype.clone(), storage);
        assert!(!arr.dtype().is_nullable());

        let new_dtype = DType::Extension(ext_dtype).with_nullability(Nullability::Nullable);

        let output = arr.clone().into_array().cast(new_dtype.clone()).unwrap();
        assert_eq!(arr.len(), output.len());
        assert!(arr.dtype().eq_ignore_nullability(output.dtype()));
        assert_eq!(output.dtype(), &new_dtype);
    }

    #[rstest]
    #[case::to_storage(
        create_first_extension_array(0, false).into_array(),
        DType::Primitive(PType::I64, Nullability::NonNullable),
    )]
    #[case::from_storage(
        buffer![1_000i64, 2_000].into_array(),
        first_extension_dtype(0, Nullability::NonNullable),
    )]
    #[case::coarser_unit(
        create_first_extension_array(1, false).into_array(),
        first_extension_dtype(0, Nullability::NonNullable),
    )]
    #[case::different_zone(
        create_first_extension_array(0, false).into_array(),
        DType::Extension(
            make_extension_dtype(
                vec![0, 1],
                DType::Primitive(PType::I64, Nullability::NonNullable),
            )
            .expect("build foreign extension dtype"),
        ),
    )]
    #[case::nullable_to_storage(
        create_first_extension_array(0, true).into_array(),
        DType::Primitive(PType::I64, Nullability::Nullable),
    )]
    #[case::typed_null_to_extension(
        PrimitiveArray::from_option_iter([None::<i64>, None]).into_array(),
        first_extension_dtype(0, Nullability::Nullable),
    )]
    #[case::nested_in_struct(
        in_struct(create_first_extension_array(0, false).into_array()),
        struct_dtype(DType::Primitive(PType::I64, Nullability::NonNullable)),
    )]
    #[case::nested_rescale(
        in_struct(create_first_extension_array(0, false).into_array()),
        struct_dtype(first_extension_dtype(1, Nullability::NonNullable)),
    )]
    #[case::nested_in_list(
        in_list(create_first_extension_array(0, false).into_array()),
        list_dtype(DType::Primitive(PType::I64, Nullability::NonNullable), Nullability::NonNullable),
    )]
    #[case::null_list_constant(
        ConstantArray::new(
            Scalar::null(list_dtype(
                first_extension_dtype(0, Nullability::NonNullable),
                Nullability::Nullable,
            )),
            2,
        )
        .into_array(),
        list_dtype(DType::Primitive(PType::I64, Nullability::NonNullable), Nullability::Nullable),
    )]
    #[case::empty_list_constant(
        ConstantArray::new(
            Scalar::list_empty(
                Arc::new(first_extension_dtype(0, Nullability::NonNullable)),
                Nullability::NonNullable,
            ),
            2,
        )
        .into_array(),
        list_dtype(DType::Primitive(PType::I64, Nullability::NonNullable), Nullability::NonNullable),
    )]
    #[case::second_extension_to_storage(
        create_second_extension_array(0, false).into_array(),
        DType::Primitive(PType::I64, Nullability::NonNullable),
    )]
    #[case::storage_to_second_extension(
        buffer![1_000i64, 2_000].into_array(),
        second_extension_dtype(0, Nullability::NonNullable),
    )]
    #[case::different_extension_metadata(
        create_second_extension_array(0, false).into_array(),
        second_extension_dtype(2, Nullability::NonNullable),
    )]
    #[case::extension_type_change(
        create_second_extension_array(0, false).into_array(),
        first_extension_dtype_with_id("test.first", 0, Nullability::NonNullable),
    )]
    fn cast_never_reinterprets_storage(#[case] input: ArrayRef, #[case] target: DType) {
        assert!(
            Cast.bind(target.clone())
                .return_dtype(std::slice::from_ref(input.dtype()))
                .is_err()
        );
        assert!(input.cast(target.clone()).is_err());

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].cast(target.clone()),
            ExpectedOutcome::Error,
            &mut SESSION.create_execution_ctx(),
        );
    }

    #[test]
    fn untyped_null_casts_to_nullable_extension_on_every_path() {
        let target = first_extension_dtype(0, Nullability::Nullable);
        let expected = ExtensionArray::new(
            target.as_extension().clone(),
            PrimitiveArray::from_option_iter([None::<i64>, None]).into_array(),
        );

        assert_execution_paths(
            &[NullArray::new(2).into_array()],
            |inputs| inputs[0].cast(first_extension_dtype(0, Nullability::NonNullable)),
            ExpectedOutcome::Array(expected.into_array()),
            &mut SESSION.create_execution_ctx(),
        );
    }

    #[test]
    fn cast_extension_nullability_on_every_path() {
        let input = create_first_extension_array(0, false);
        let target = input.dtype().as_nullable();
        let expected = ExtensionArray::new(
            target.as_extension().clone(),
            PrimitiveArray::from_option_iter([
                Some(1_000_000i64),
                Some(2_000_000),
                Some(3_000_000),
                Some(4_000_000),
                Some(5_000_000),
            ])
            .into_array(),
        );

        assert_execution_paths(
            &[input.into_array()],
            |inputs| inputs[0].cast(target.clone()),
            ExpectedOutcome::Array(expected.into_array()),
            &mut SESSION.create_execution_ctx(),
        );
    }

    #[test]
    fn same_type_cast_returns_the_storage_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let storage = PrimitiveArray::from_option_iter([Some(1i64), None]).into_array();
        let input = ExtensionArray::try_new(
            ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::Nullable)?.erased(),
            storage.clone(),
        )?;
        let storage_error = storage
            .cast(storage.dtype().as_nonnullable())
            .and_then(|cast| cast.assert_not_null())
            .and_then(|cast| cast.execute::<RecursiveCanonical>(&mut ctx))
            .err()
            .expect("storage with nulls cannot cast to non-nullable");

        let target = DType::Extension(
            ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::NonNullable)?.erased(),
        );
        let error = input
            .into_array()
            .cast(target)
            .and_then(|cast| cast.assert_not_null())
            .and_then(|cast| cast.execute::<RecursiveCanonical>(&mut ctx))
            .err()
            .expect("extension with nulls cannot cast to non-nullable");

        assert_eq!(
            error.to_string().lines().next(),
            storage_error.to_string().lines().next(),
        );
        Ok(())
    }

    #[rstest]
    #[case(create_first_extension_array(0, false))]
    #[case(create_first_extension_array(3, true))]
    #[case(create_first_extension_array(1, false))]
    #[case(create_first_extension_array(2, true))]
    #[case(create_second_extension_array(0, false))]
    #[case(create_second_extension_array(3, true))]
    #[case(create_second_extension_array(1, false))]
    #[case(create_second_extension_array(2, true))]
    fn test_cast_extension_conformance(#[case] array: ExtensionArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    fn create_first_extension_array(metadata_byte: u8, nullable: bool) -> ExtensionArray {
        let dtype = first_extension_dtype(metadata_byte, nullable.into());

        let storage = if nullable {
            PrimitiveArray::from_option_iter([
                Some(1_000_000i64),
                None,
                Some(2_000_000),
                Some(3_000_000),
                None,
            ])
            .into_array()
        } else {
            buffer![1_000_000i64, 2_000_000, 3_000_000, 4_000_000, 5_000_000].into_array()
        };

        ExtensionArray::new(dtype.as_extension().clone(), storage)
    }

    fn in_struct(field: ArrayRef) -> ArrayRef {
        StructArray::from_fields(&[("a", field)])
            .vortex_expect("a struct of one field is valid")
            .into_array()
    }

    fn struct_dtype(field: DType) -> DType {
        DType::Struct(
            StructFields::new(FieldNames::from(["a"]), vec![field]),
            Nullability::NonNullable,
        )
    }

    /// The lists `[0, 2)` and `[2, 5)` of `elements`, which must hold five values.
    fn in_list(elements: ArrayRef) -> ArrayRef {
        ListArray::try_new(
            elements,
            buffer![0u32, 2, 5].into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )
        .vortex_expect("the offsets fit five elements")
        .into_array()
    }

    fn list_dtype(element: DType, nullability: Nullability) -> DType {
        DType::List(Arc::new(element), nullability)
    }

    fn first_extension_ext_dtype(metadata_byte: u8, nullability: Nullability) -> ExtDTypeRef {
        make_extension_dtype(
            vec![metadata_byte, 0],
            DType::Primitive(PType::I64, nullability),
        )
        .expect("build foreign extension dtype")
    }

    fn first_extension_dtype(metadata_byte: u8, nullability: Nullability) -> DType {
        DType::Extension(first_extension_ext_dtype(metadata_byte, nullability))
    }

    fn first_extension_dtype_with_id(
        id: &str,
        metadata_byte: u8,
        nullability: Nullability,
    ) -> DType {
        DType::Extension(
            make_extension_dtype_with_id(
                id,
                vec![metadata_byte, 0],
                DType::Primitive(PType::I64, nullability),
            )
            .expect("build foreign extension dtype"),
        )
    }

    fn create_second_extension_array(metadata_byte: u8, nullable: bool) -> ExtensionArray {
        let dtype = second_extension_dtype(metadata_byte, nullable.into());

        let storage = if nullable {
            PrimitiveArray::from_option_iter([
                Some(-1_000_000i64),
                None,
                Some(0),
                Some(2_000_000),
                None,
            ])
            .into_array()
        } else {
            buffer![-1_000_000i64, 0, 1_000_000, 2_000_000, 3_000_000].into_array()
        };

        ExtensionArray::new(dtype.as_extension().clone(), storage)
    }

    fn second_extension_dtype(metadata_byte: u8, nullability: Nullability) -> DType {
        DType::Extension(
            make_extension_dtype(
                vec![metadata_byte, 1],
                DType::Primitive(PType::I64, nullability),
            )
            .expect("build foreign extension dtype"),
        )
    }
}
