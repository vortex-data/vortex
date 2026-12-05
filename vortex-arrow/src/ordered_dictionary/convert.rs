// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayAccessor;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::DictionaryArray;
use arrow_array::LargeStringArray;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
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
use vortex_error::vortex_ensure_eq;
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

/// Imports an ordered string dictionary as an enum with the same codes and variant order.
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
    let metadata = variants(dict.values().as_ref()).map_err(|err| {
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
    vortex_ensure_eq!(
        keys_type.as_ref(),
        &DataType::UInt32,
        "vortex.enum must export to an Arrow dictionary with UInt32 keys"
    );

    let variants = metadata.variants();
    let values: ArrowArrayRef = match values_type.as_ref() {
        DataType::Utf8 => Arc::new(StringArray::from_iter_values(variants)),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from_iter_values(variants)),
        DataType::Utf8View => Arc::new(StringViewArray::from_iter_values(variants)),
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
fn variants(values: &dyn Array) -> VortexResult<EnumMetadata> {
    vortex_ensure_eq!(
        values.null_count(),
        0,
        "enum variants must not contain nulls"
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
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_enum::Enum;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrowSessionExt;
    use crate::ExecuteArrowExt;

    fn check_round_trip(tc: &TestCase) -> VortexResult<()> {
        let variants = ["b", "a", "unused"];
        let values: ArrowArrayRef = match tc.draw(gs::integers::<u8>().max_value(2)) {
            0 => Arc::new(StringArray::from_iter_values(variants)),
            1 => Arc::new(LargeStringArray::from_iter_values(variants)),
            _ => Arc::new(StringViewArray::from_iter_values(variants)),
        };
        let keys = tc.draw(gs::vecs(gs::optional(gs::integers::<u32>().max_value(1))).max_size(8));
        let dict: ArrowArrayRef =
            Arc::new(DictionaryArray::try_new(UInt32Array::from(keys), values)?);
        let field = Field::new("e", dict.data_type().clone(), true).with_dict_is_ordered(true);

        let session = VortexSession::empty();
        let imported = session
            .arrow()
            .from_arrow_array(Arc::clone(&dict), &field)?;
        let metadata = imported
            .dtype()
            .as_extension_opt()
            .and_then(|dtype| dtype.metadata_opt::<Enum>())
            .vortex_expect("ordered dictionary must import as vortex.enum");
        assert!(metadata.variants().eq(variants));
        assert!(imported.dtype().is_nullable());

        let exported = imported.execute_arrow(Some(&field), &mut session.create_execution_ctx())?;
        assert_eq!(exported.to_data(), dict.to_data());
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 30, print_blob = true)]
    fn test_ordered_dictionary_round_trips(tc: TestCase) {
        check_round_trip(&tc).vortex_expect("ordered dictionary must round-trip");
    }

    #[rstest]
    #[case::duplicate(Arc::new(StringArray::from(vec!["a", "a"])), "must be unique")]
    #[case::null(Arc::new(StringArray::from(vec![None::<&str>])), "must not contain nulls")]
    #[case::non_string(Arc::new(Int32Array::from(vec![1])), "must have string values")]
    fn test_import_rejects_invalid_variants(
        #[case] values: ArrowArrayRef,
        #[case] message: &str,
    ) -> VortexResult<()> {
        let dict = Arc::new(DictionaryArray::try_new(
            UInt32Array::from(vec![0]),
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
    fn test_import_rejects_non_nullable_empty_enum() -> VortexResult<()> {
        let dict = Arc::new(DictionaryArray::try_new(
            UInt32Array::from(Vec::<u32>::new()),
            Arc::new(StringArray::from(Vec::<&str>::new())),
        )?);
        let field = Field::new("e", dict.data_type().clone(), false).with_dict_is_ordered(true);
        let result = VortexSession::empty()
            .arrow()
            .from_arrow_array(dict, &field);
        assert!(result.is_err_and(|err| err.to_string().contains("must be nullable")));
        Ok(())
    }

    #[test]
    fn test_import_requires_dictionary_data() {
        let field = Field::new_dictionary("e", DataType::UInt32, DataType::Utf8, false)
            .with_dict_is_ordered(true);
        let result = VortexSession::empty().arrow().from_arrow_field(&field);
        assert!(result.is_err_and(|err| err.to_string().contains("import the array instead")));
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
