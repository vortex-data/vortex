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
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::fill_null::FillNullKernel;
use crate::scalar_fn::builtin::fill_null::fill_null_supported;

/// Fills the nulls of the storage array with the storage value of the fill scalar, then wraps the
/// result in the extension type.
impl FillNullKernel for Extension {
    fn fill_null(
        array: ArrayView<'_, Extension>,
        fill_value: &Scalar,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let nullability = fill_value.dtype().nullability();
        let fill_value = fill_value.cast(&array.dtype().with_nullability(nullability))?;
        let storage_fill = fill_value.as_extension().to_storage_scalar();

        let storage = array.storage_array().fill_null(storage_fill)?;
        let ext_dtype = array
            .ext_dtype()
            .with_nullability(storage.dtype().nullability());

        Ok(Some(
            ExtensionArray::try_new(ext_dtype, storage)?.into_array(),
        ))
    }

    fn supports(supports: SupportsFn<'_>, input: &DType, fill: &DType) -> bool {
        match (input, fill) {
            (DType::Extension(input), DType::Extension(fill)) => {
                fill_null_supported(supports, input.storage_dtype(), fill.storage_dtype())
            }
            _ => false,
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

    use crate::EmptyMetadata;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::DictArray;
    use crate::arrays::ExtensionArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::Nullability;
    use crate::dtype::extension::ExtDType;
    use crate::extension::tests::Opaque;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_fill_opaque_dictionary_nulls() -> VortexResult<()> {
        let dtype = ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::NonNullable)?.erased();
        let values = ExtensionArray::new(dtype.clone(), buffer![10i64, 30].into_array());
        let codes = PrimitiveArray::from_option_iter([Some(1u8), None, Some(0)]);
        let input = DictArray::try_new(codes.into_array(), values.into_array())?;
        let fill = Scalar::extension_ref(dtype.clone(), Scalar::from(99i64));

        let result = input.into_array().fill_null(fill)?;
        let expected = ExtensionArray::new(dtype, buffer![30i64, 99, 10].into_array());
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    /// Null extension values take the fill values, and the result has the fill's nullability.
    #[rstest]
    #[case::non_nullable_fill(Nullability::NonNullable)]
    #[case::nullable_fill(Nullability::Nullable)]
    fn fill_null_extension_values(#[case] nullability: Nullability) -> VortexResult<()> {
        let input = ExtensionArray::new(
            ExtDType::<Opaque>::try_new(EmptyMetadata, Nullability::Nullable)?.erased(),
            PrimitiveArray::from_option_iter([Some(10i64), None, Some(30), None]).into_array(),
        )
        .into_array();
        let dtype = ExtDType::<Opaque>::try_new(EmptyMetadata, nullability)?.erased();
        let fill = Scalar::extension_ref(dtype.clone(), Scalar::primitive(99i64, nullability));

        let mut ctx = SESSION.create_execution_ctx();
        let result = input.fill_null(fill)?;

        let expected = ExtensionArray::new(
            dtype,
            PrimitiveArray::new(buffer![10i64, 99, 30, 99], Validity::from(nullability))
                .into_array(),
        );
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }
}
