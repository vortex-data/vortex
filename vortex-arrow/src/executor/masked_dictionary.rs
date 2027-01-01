// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export a masked constant to a dictionary with a single value, keyed by its validity.

use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;

use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowSession;
use crate::ArrowTypeKind;
use crate::ExecuteArrowExt;
use crate::dtype::ptype_from_arrow;

/// Registers the [`Masked`] exporter for dictionary targets.
pub(super) fn register_masked_dictionary_exporter(session: &ArrowSession) {
    let kind = ArrowTypeKind::of(&DataType::Dictionary(
        Box::new(DataType::Int32),
        Box::new(DataType::Null),
    ));
    session.register_encoding_exporter(kind, Masked.id(), export_masked_constant);
}

/// Export a [`Masked`] array over a [`Constant`] child to the dictionary `data_type`, with one
/// value and a key per row that is null where the validity is. Hands back any other array.
fn export_masked_constant(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let Some(masked) = array.as_opt::<Masked>() else {
        return Ok(ArrowExport::Unsupported(array));
    };
    let Some(constant) = masked.child().as_opt::<Constant>() else {
        return Ok(ArrowExport::Unsupported(array));
    };
    let DataType::Dictionary(key_type, _) = data_type else {
        return Ok(ArrowExport::Unsupported(array));
    };
    if !key_type.is_integer() {
        return Ok(ArrowExport::Unsupported(array));
    }
    let len = array.len();
    let scalar = constant.scalar().clone().into_nullable();
    let field = Field::new("", data_type.clone(), true);

    let validity = if scalar.is_null() {
        Validity::AllInvalid
    } else {
        masked.masked_validity()
    };
    let rewritten = match validity {
        Validity::AllInvalid => {
            ConstantArray::new(Scalar::null(array.dtype().as_nullable()), len).into_array()
        }
        Validity::AllValid | Validity::NonNullable => ConstantArray::new(scalar, len).into_array(),
        Validity::Array(validity) => {
            let codes = match_each_integer_ptype!(ptype_from_arrow(key_type)?, |P| {
                PrimitiveArray::new(Buffer::<P>::zeroed(len), Validity::Array(validity))
            });
            let values = ConstantArray::new(scalar, 1);
            DictArray::try_new(codes.into_array(), values.into_array())?.into_array()
        }
    };
    let exported = rewritten.execute_arrow_with_options(Some(&field), options, ctx)?;
    Ok(ArrowExport::Exported(exported))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use arrow_array::Array as _;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_cast::cast;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn dict_utf8() -> DataType {
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    }

    fn masked(validity: Validity) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        Ok(
            MaskedArray::try_new(ConstantArray::new("x", 5).into_array(), validity, &mut ctx)?
                .into_array(),
        )
    }

    fn bitmap() -> Validity {
        Validity::Array(BoolArray::from_iter([true, false, true, true, false]).into_array())
    }

    /// Exports `array` to the dictionary target, checks it against the flat export and returns it.
    fn export_checked(array: ArrayRef) -> VortexResult<ArrowArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let nullable = array.dtype().is_nullable();
        let exported = array
            .clone()
            .execute_arrow(Some(&Field::new("", dict_utf8(), nullable)), &mut ctx)?;
        assert_eq!(exported.data_type(), &dict_utf8());
        let expected =
            array.execute_arrow(Some(&Field::new("", DataType::Utf8, nullable)), &mut ctx)?;
        assert_eq!(&cast(exported.as_ref(), &DataType::Utf8)?, &expected);
        Ok(exported)
    }

    #[test]
    fn bitmap_validity_exports_one_value() -> VortexResult<()> {
        let exported = export_checked(masked(bitmap())?)?;
        let dict = exported.as_dictionary::<Int32Type>();
        assert_eq!(dict.values().len(), 1);
        assert_eq!(dict.keys().null_count(), 2);
        Ok(())
    }

    #[test]
    fn all_invalid_exports_null_keys() -> VortexResult<()> {
        let exported = export_checked(masked(Validity::AllInvalid)?)?;
        let dict = exported.as_dictionary::<Int32Type>();
        assert_eq!(dict.keys().null_count(), 5);
        Ok(())
    }

    #[test]
    fn all_valid_exports_one_value() -> VortexResult<()> {
        let exported = export_checked(masked(Validity::AllValid)?)?;
        assert_eq!(exported.as_dictionary::<Int32Type>().values().len(), 1);
        Ok(())
    }

    #[test]
    fn slices_match_flat_export() -> VortexResult<()> {
        let array = masked(bitmap())?;
        for start in 0..5 {
            for end in start + 1..=5 {
                export_checked(array.slice(start..end)?)?;
            }
        }
        Ok(())
    }
}
