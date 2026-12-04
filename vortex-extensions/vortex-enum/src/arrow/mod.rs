// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arrow conversion for enums.
//!
//! An enum is the Vortex form of an Arrow ordered dictionary of strings, which is how a Polars
//! `Enum` or a pandas ordered categorical reaches Arrow. The dictionary values are every variant in
//! declared order, including unused ones, and the keys are the codes. An ordered dictionary needs
//! no Arrow extension name, so [`EnumArrow`] is an [`ArrowOrderedDictionaryVTable`] rather than an
//! [`ArrowExtVTable`]. An Arrow field does not carry the dictionary values, so an enum imports only
//! from an array, and importing a field alone fails.
//!
//! An enum exports as `dictionary<UInt32, Utf8, ordered=true>` whose keys are the storage codes, or
//! with `LargeUtf8` or `Utf8View` values if the target asks for them. An ordered dictionary already
//! imports back as an enum, so the export adds no extension metadata.
//!
//! [`ArrowExtVTable`]: vortex_arrow::ArrowExtVTable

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
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowImport;
use vortex_arrow::ArrowOrderedDictionaryVTable;
use vortex_arrow::ArrowSession;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::convert::from_arrow_dyn;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::Enum;
use crate::EnumMetadata;

/// Converts enums to and from Arrow ordered dictionaries of strings.
#[derive(Debug)]
pub(crate) struct EnumArrow;

impl ArrowOrderedDictionaryVTable for EnumArrow {
    fn from_arrow_field(
        &self,
        field: &Field,
        _session: &ArrowSession,
    ) -> VortexResult<Option<DType>> {
        if !has_string_values(field) {
            return Ok(None);
        }

        vortex_bail!(
            "Arrow field {:?} is an ordered dictionary of strings, which imports as vortex.enum, but \
             its variants are only known from the dictionary data, so import the array instead",
            field.name()
        )
    }

    fn from_arrow_array(
        &self,
        array: ArrowArrayRef,
        field: &Field,
        _session: &ArrowSession,
    ) -> VortexResult<ArrowImport> {
        if !has_string_values(field) {
            return Ok(ArrowImport::Unsupported(array));
        }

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

        // A non-nullable import fills null keys with code zero, which must name a variant.
        let keys = dict.keys();
        vortex_ensure!(
            field.is_nullable() || keys.is_empty() || metadata.variants().len() != 0,
            "non-nullable Arrow field {:?} must have a variant for its {} rows, got none",
            field.name(),
            keys.len()
        );

        let nullability = Nullability::from(field.is_nullable());
        let codes = from_arrow_dyn(keys, field.is_nullable())?
            .cast(DType::Primitive(PType::U32, nullability))?;
        let ext_dtype = ExtDType::<Enum>::try_new(metadata, nullability)?.erased();

        Ok(ArrowImport::Imported(
            ExtensionArray::try_new(ext_dtype, codes)?.into_array(),
        ))
    }

    fn to_arrow_field(
        &self,
        name: &str,
        dtype: &DType,
        _session: &ArrowSession,
    ) -> VortexResult<Option<Field>> {
        if !dtype.as_extension_opt().is_some_and(|ext| ext.is::<Enum>()) {
            return Ok(None);
        }

        // TODO(connor): Use Widen's narrower storage codes as Arrow dictionary keys when possible.
        Ok(Some(
            Field::new_dictionary(name, DataType::UInt32, DataType::Utf8, dtype.is_nullable())
                .with_dict_is_ordered(true),
        ))
    }

    fn execute_arrow(
        &self,
        array: ArrayRef,
        target: &Field,
        options: &ArrowExportOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        let Some(metadata) = array
            .dtype()
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<Enum>())
        else {
            return Ok(ArrowExport::Unsupported(array));
        };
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
            .execute::<ExtensionArray>(ctx)?
            .storage_array()
            .clone();
        let keys_field = Field::new("", DataType::UInt32, storage.dtype().is_nullable());
        let keys = storage.execute_arrow_with_options(Some(&keys_field), options, ctx)?;

        // `try_new` checks that every code names a variant, which Vortex storage does not ensure.
        let dict = DictionaryArray::try_new(keys.as_primitive::<UInt32Type>().clone(), values)?;

        Ok(ArrowExport::Exported(Arc::new(dict)))
    }
}

/// Returns whether `field` is a dictionary of string values, the only kind that imports as an enum.
fn has_string_values(field: &Field) -> bool {
    let DataType::Dictionary(_, values_type) = field.data_type() else {
        return false;
    };

    matches!(
        values_type.as_ref(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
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
mod tests;
