// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shreds unshredded Parquet Variant storage.
//!
//! A reader of an unshredded Variant decodes every value to extract one field of it. Shredding
//! the fields that the values have in common moves each into a typed column of its own, which a
//! reader extracts without touching the rest.
//!
//! Shredding never changes what a Variant holds: a row whose value does not fit the schema keeps
//! it in the residual binary value. So the schema only has to fit most rows to be worth it, and
//! [`InferredShredding`] infers it from a sample.
//!
//! Integer leaves keep their original widths. Rows that parquet-rs would coerce into a
//! different integer type stay entirely in the residual, including scale-zero decimals.

mod infer;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
pub use infer::InferredShredding;
use parquet_variant::Variant as PqVariant;
use parquet_variant_compute::shred_variant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_functions::builtins::ArrayFunctions;
use vortex_mask::Mask;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;

/// Shreds the unshredded storage `array` by `schema`.
///
/// The result holds the same values as `array`, in Parquet Variant storage with a shredded
/// child, and is `nullable` or not.
pub(crate) fn shred(
    array: &ArrayView<'_, ParquetVariant>,
    schema: &DType,
    nullable: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let shredding = shredding_type(schema)?;
    // Check only paths that Arrow can coerce, even for a wide inferred schema.
    let integers = Fields::from(vec![Field::new("root", shredding.clone(), true)])
        .filter_leaves(|_, field| field.data_type().is_integer());
    let mut conflicts = Vec::new();
    visit_rows(array, ctx, |row, value| {
        if let Some(field) = integers.first()
            && coerces_integer(field.data_type(), &value)
        {
            conflicts.push(row);
        }
        Ok(())
    })?;

    let variants = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    let shredded = shred_variant(&variants, &shredding)?;
    let result = ParquetVariant::from_arrow_variant_with_nullability(
        &shredded,
        nullable,
        &ctx.session().arrow(),
    )?;
    if conflicts.is_empty() {
        return Ok(result);
    }

    // The original value still references the same metadata dictionary. Replacing the
    // whole row also handles conflicting integers inside arbitrarily nested lists.
    let storage = result.as_::<ParquetVariant>();
    let conflict = Mask::from_indices(array.len(), conflicts);
    let original = array
        .value()
        .ok_or_else(|| vortex_err!("missing Variant value"))?;
    let residual = storage
        .value()
        .ok_or_else(|| vortex_err!("missing residual"))?;
    let typed = storage
        .typed_value()
        .ok_or_else(|| vortex_err!("missing typed value"))?;
    let typed = typed.clone().mask((!&conflict).into_array())?;
    let value = conflict
        .into_array()
        .zip(original.clone(), residual.clone())?
        .execute::<VarBinViewArray>(ctx)?
        .into_array();
    ParquetVariant::try_new(
        storage.parquet_variant_validity(),
        storage.metadata().clone(),
        Some(value),
        Some(typed),
    )
    .map(IntoArray::into_array)
}

/// Arrow's VariantArray::value and even try_value use the panicking Variant::new for
/// binary storage. Validate the bytes before handing them to the Arrow shredder.
fn visit_rows(
    array: &ArrayView<'_, ParquetVariant>,
    ctx: &mut ExecutionCtx,
    mut visit: impl FnMut(usize, PqVariant<'_, '_>) -> VortexResult<()>,
) -> VortexResult<()> {
    let value = array
        .value()
        .ok_or_else(|| vortex_err!("missing Variant value"))?;
    let valid = array
        .parquet_variant_validity()
        .execute_mask(array.len(), ctx)?;
    let present = value.validity()?.execute_mask(array.len(), ctx)?;
    let metadata = array.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let values = value.clone().execute::<VarBinViewArray>(ctx)?;
    let metadata = metadata.resolved_views();
    let values = values.resolved_views();
    for (row, (valid, present)) in valid.iter().zip(present.iter()).enumerate() {
        if valid {
            let value = if present {
                PqVariant::try_new(metadata.bytes(row), values.bytes(row))?
            } else {
                PqVariant::Null
            };
            visit(row, value)?;
        }
    }
    Ok(())
}

fn coerces_integer(dtype: &DataType, value: &PqVariant<'_, '_>) -> bool {
    match (dtype, value) {
        (DataType::Int8, v) => !matches!(v, PqVariant::Int8(_)) && v.as_int8().is_some(),
        (DataType::Int16, v) => !matches!(v, PqVariant::Int16(_)) && v.as_int16().is_some(),
        (DataType::Int32, v) => !matches!(v, PqVariant::Int32(_)) && v.as_int32().is_some(),
        (DataType::Int64, v) => !matches!(v, PqVariant::Int64(_)) && v.as_int64().is_some(),
        (DataType::Struct(fields), PqVariant::Object(obj)) => fields.iter().any(|field| {
            obj.get(field.name())
                .is_some_and(|child| coerces_integer(field.data_type(), &child))
        }),
        (DataType::List(field), PqVariant::List(list)) => list
            .iter()
            .any(|child| coerces_integer(field.data_type(), &child)),
        _ => false,
    }
}

/// Converts a Vortex schema into the Arrow type accepted by the Parquet shredder.
pub(crate) fn shredding_type(dtype: &DType) -> VortexResult<DataType> {
    if let DType::Struct(fields, _) = dtype {
        vortex_ensure!(fields.nfields() > 0, "empty Variant shredding schema");
    }
    Ok(match dtype {
        DType::Utf8(_) => DataType::Utf8,
        DType::Bool(_) => DataType::Boolean,
        DType::Primitive(PType::I8, _) => DataType::Int8,
        DType::Primitive(PType::I16, _) => DataType::Int16,
        DType::Primitive(PType::I32, _) => DataType::Int32,
        DType::Primitive(PType::I64, _) => DataType::Int64,
        DType::Primitive(PType::F32, _) => DataType::Float32,
        DType::Primitive(PType::F64, _) => DataType::Float64,
        DType::Struct(fields, _) => DataType::Struct(
            fields
                .names()
                .iter()
                .zip(fields.fields())
                .map(|(name, field)| Ok(Field::new(name.as_ref(), shredding_type(&field)?, true)))
                .collect::<VortexResult<Fields>>()?,
        ),
        DType::List(element, _) => DataType::List(Arc::new(Field::new_list_field(
            shredding_type(element)?,
            true,
        ))),
        _ => vortex_bail!(
            "unsupported dtype {dtype} in Vortex's Parquet Variant shredding schema (expected UTF-8, bool, signed integer, float, struct or list)"
        ),
    })
}
