// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayAccessor;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::DictionaryArray;
use arrow_array::LargeStringArray;
use arrow_array::StringArray;
use arrow_array::builder::StringViewBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_enum::Enum;
use vortex_enum::EnumMetadata;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::ArrowExportOptions;
use crate::ExecuteArrowExt;
use crate::convert::from_arrow_dyn;

/// Rejects schema-only inference for an ordered dictionary because its variants live in the array.
pub(crate) fn ordered_dictionary_dtype(
    field: &Field,
    values_type: &DataType,
) -> VortexResult<DType> {
    ensure_string_values(field, values_type)?;

    vortex_bail!(
        "Arrow field {:?} is an ordered dictionary of strings whose variants are only known from \
         the dictionary data; import the array instead",
        field.name()
    )
}

/// Builds the default ordered dictionary field for a Vortex enum.
pub(crate) fn enum_arrow_field(name: &str, nullability: Nullability) -> Field {
    // TODO(connor): Use Widen's narrower storage codes as Arrow dictionary keys when possible.
    Field::new_dictionary(
        name,
        DataType::UInt32,
        DataType::Utf8,
        nullability.is_nullable(),
    )
    .with_dict_is_ordered(true)
}

/// Imports an ordered string dictionary without renumbering variants.
///
/// Arrow validates live keys against the dictionary. If the field is non-nullable, null keys
/// become code zero and the enum dtype requires at least one variant.
pub(crate) fn import_ordered_dictionary(
    array: &dyn Array,
    field: &Field,
    values_type: &DataType,
) -> VortexResult<ArrayRef> {
    ensure_string_values(field, values_type)?;

    let dict = array.as_any_dictionary_opt().ok_or_else(|| {
        vortex_err!(
            "Arrow ordered dictionary {:?} must be a DictionaryArray, got {}",
            field.name(),
            array.data_type()
        )
    })?;

    let metadata = enum_metadata(dict.values().as_ref()).map_err(|err| {
        err.with_context(format!(
            "Failed to import Arrow field {:?} as vortex.enum",
            field.name()
        ))
    })?;

    let nullability = Nullability::from(field.is_nullable());
    let ext_dtype = ExtDType::<Enum>::try_new(metadata, nullability)?.erased();
    let codes = from_arrow_dyn(dict.keys(), field.is_nullable())?
        .cast(DType::Primitive(PType::U32, nullability))?;

    Ok(ExtensionArray::try_new(ext_dtype, codes)?.into_array())
}

/// Exports an enum to an ordered dictionary without dropping unused variants.
pub(crate) fn export_ordered_dictionary(
    array: &ArrayRef,
    metadata: &EnumMetadata,
    target: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let DataType::Dictionary(keys_type, values_type) = target.data_type() else {
        vortex_bail!(
            "vortex.enum must export to an Arrow dictionary, got {}",
            target.data_type()
        );
    };

    vortex_ensure!(
        keys_type.as_ref() == &DataType::UInt32,
        "vortex.enum must export to an Arrow dictionary with UInt32 keys, got {keys_type}"
    );

    let variants = metadata.variants();
    let values: ArrowArrayRef = match values_type.as_ref() {
        DataType::Utf8 => {
            let byte_len = metadata.variants().map(str::len).sum::<usize>();
            vortex_ensure!(
                i32::try_from(byte_len).is_ok(),
                "Arrow Utf8 dictionary values must fit in i32 offsets, got {byte_len} bytes; use LargeUtf8"
            );
            Arc::new(StringArray::from_iter_values(variants))
        }
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from_iter_values(variants)),
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(variants.len());
            for variant in variants {
                builder.try_append_value(variant)?;
            }
            Arc::new(builder.finish())
        }
        values_type => vortex_bail!(
            "vortex.enum must export to an Arrow dictionary of Utf8, LargeUtf8, or Utf8View \
             values, got {values_type}"
        ),
    };

    let storage = array
        .clone()
        .execute::<ExtensionArray>(ctx)?
        .storage_array()
        .clone();
    let keys_field = Field::new("", DataType::UInt32, storage.dtype().is_nullable());
    let keys = storage.execute_arrow_with_options(Some(&keys_field), options, ctx)?;

    // `try_new` checks that every code names a variant, which Vortex storage does not ensure.
    let dict = DictionaryArray::try_new(keys.as_primitive::<UInt32Type>().clone(), values)?;

    Ok(Arc::new(dict))
}

fn ensure_string_values(field: &Field, values_type: &DataType) -> VortexResult<()> {
    vortex_ensure!(
        matches!(
            values_type,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        "Arrow ordered dictionary field {:?} must have string values, got {values_type}",
        field.name()
    );

    Ok(())
}

/// Reads Arrow dictionary values as enum variants, which must be non-null and unique strings.
///
/// Duplicates fail rather than merge, because merging would renumber the codes after them.
fn enum_metadata(values: &dyn Array) -> VortexResult<EnumMetadata> {
    let null_count = values.null_count();
    vortex_ensure!(
        null_count == 0,
        "enum variants must not contain nulls, got {null_count} nulls"
    );

    match values.data_type() {
        DataType::Utf8 => metadata_from_strings(values.as_string::<i32>()),
        DataType::LargeUtf8 => metadata_from_strings(values.as_string::<i64>()),
        DataType::Utf8View => metadata_from_strings(values.as_string_view()),
        values_type => vortex_bail!("enum variants must be strings, got {values_type}"),
    }
}

/// Builds enum metadata from non-null Arrow strings in their array order.
fn metadata_from_strings<'a>(
    values: impl ArrayAccessor<Item = &'a str>,
) -> VortexResult<EnumMetadata> {
    EnumMetadata::try_new((0..values.len()).map(|index| values.value(index)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Array;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::DictionaryArray;
    use arrow_array::Int8Array;
    use arrow_array::Int32Array;
    use arrow_array::LargeStringArray;
    use arrow_array::ListArray;
    use arrow_array::StringArray;
    use arrow_array::StringViewArray;
    use arrow_array::StructArray;
    use arrow_array::UInt32Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt32Type;
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::Field;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_enum::Enum;
    use vortex_enum::EnumMetadata;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrowSessionExt;
    use crate::ExecuteArrowExt;

    #[rstest]
    #[case::large_utf8(Arc::new(LargeStringArray::from(vec!["b", "a"])))]
    #[case::utf8_view(Arc::new(StringViewArray::from(vec!["b", "a"])))]
    fn test_explicit_string_layout_round_trips(#[case] values: ArrowArrayRef) -> VortexResult<()> {
        let keys = UInt32Array::from(vec![Some(1), None]);
        let dict: ArrowArrayRef = Arc::new(DictionaryArray::try_new(keys, values)?);
        let field = Field::new("e", dict.data_type().clone(), true).with_dict_is_ordered(true);
        let session = VortexSession::empty();

        let imported = session
            .arrow()
            .from_arrow_array(Arc::clone(&dict), &field)?;
        let exported = imported.execute_arrow(Some(&field), &mut session.create_execution_ctx())?;
        let exported = exported.as_dictionary::<UInt32Type>();
        let expected = dict.as_dictionary::<UInt32Type>();
        assert_eq!(exported.keys(), expected.keys());
        assert_eq!(exported.values().to_data(), expected.values().to_data());

        Ok(())
    }

    #[rstest]
    #[case::duplicate(Arc::new(StringArray::from(vec!["a", "a"])), &[0], "must be unique")]
    #[case::null(Arc::new(StringArray::from(vec![None::<&str>])), &[0], "must not contain nulls")]
    #[case::non_string(Arc::new(Int32Array::from(vec![1])), &[0], "must have string values")]
    #[case::non_nullable_empty(Arc::new(StringArray::new_null(0)), &[], "must be nullable")]
    fn test_import_rejects_invalid_dictionaries(
        #[case] values: ArrowArrayRef,
        #[case] keys: &[u32],
        #[case] message: &str,
    ) -> VortexResult<()> {
        let dict = Arc::new(DictionaryArray::try_new(
            UInt32Array::from_iter_values(keys.iter().copied()),
            values,
        )?);
        let field = Field::new("e", dict.data_type().clone(), false).with_dict_is_ordered(true);

        let result = VortexSession::empty()
            .arrow()
            .from_arrow_array(dict, &field);
        assert!(result.is_err_and(|err| err.to_string().contains(message)));

        Ok(())
    }

    #[test]
    fn test_export_rejects_code_outside_variants() -> VortexResult<()> {
        let dtype =
            ExtDType::<Enum>::try_new(EnumMetadata::try_new(["a"])?, Nullability::NonNullable)?
                .erased();
        let codes = PrimitiveArray::from_iter([1u32]).into_array();
        let array = ExtensionArray::try_new(dtype, codes)?;
        let session = VortexSession::empty();

        let result = array.execute_arrow(None, &mut session.create_execution_ctx());
        assert!(result.is_err_and(|err| err.to_string().contains("Invalid dictionary key")));

        Ok(())
    }

    #[test]
    fn test_nested_default_export_keeps_ordering() -> VortexResult<()> {
        let dict: ArrowArrayRef = Arc::new(DictionaryArray::try_new(
            Int8Array::from(vec![1]),
            Arc::new(StringArray::from(vec!["b", "a"])),
        )?);
        let element =
            Arc::new(Field::new("e", dict.data_type().clone(), false).with_dict_is_ordered(true));
        let list = Arc::new(ListArray::try_new(
            Arc::clone(&element),
            OffsetBuffer::from_lengths([1]),
            Arc::clone(&dict),
            None,
        )?);
        let fields = vec![
            element,
            Arc::new(Field::new("l", list.data_type().clone(), false)),
        ];
        let input = Arc::new(StructArray::try_new(fields.into(), vec![dict, list], None)?);
        let session = VortexSession::empty();

        let imported = session.arrow().from_arrow_array(input, false)?;
        let dtype = imported.dtype().clone();
        let exported = imported.execute_arrow(None, &mut session.create_execution_ctx())?;
        let dictionary = exported.as_struct().column(0).as_dictionary::<UInt32Type>();
        assert_eq!(dictionary.keys(), &UInt32Array::from(vec![1]));
        let reimported = session.arrow().from_arrow_array(exported, false)?;
        assert_eq!(reimported.dtype(), &dtype);

        Ok(())
    }
}
