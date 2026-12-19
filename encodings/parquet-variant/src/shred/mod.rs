// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shreds Parquet Variant storage.
//!
//! A reader of an unshredded Variant decodes every value to extract one field of it. Shredding
//! the fields that the values have in common moves each into a typed column of its own, which a
//! reader extracts without touching the rest.
//!
//! A schema can specify strings, booleans, signed integers and floats at the root or nested
//! in structs and lists. Arrow's shredder keeps values that do not fit in the residual binary
//! column. Fitting signed integers may change width on an untyped read. Decimals stay in
//! the residual because converting them to integers can change typed reads as well.
//!
//! [`InferredShredding`] chooses a schema from a sample.

mod decimal;
mod infer;
mod metadata;
mod object;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use decimal::preserve_decimals;
pub use infer::InferredShredding;
pub(crate) use metadata::has_nested_variant;
pub(crate) use metadata::nested_metadata;
pub(crate) use metadata::prepare_unshredding;
pub(crate) use metadata::visit_different_dictionaries;
pub(crate) use object::try_promote_shadowed_fields;
use object::try_reshred_object;
use parquet_variant::Variant as PqVariant;
use parquet_variant_compute::shred_variant;
use parquet_variant_compute::unshred_variant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;
use crate::arrow::PrepareMode;
use crate::arrow::prepare_variant_for_export_with_mode;

/// Materialize the requested representation, preserving the input's logical dtype.
pub(crate) fn shred(
    input: ArrayRef,
    schema: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let target = (!schema.is_variant())
        .then(|| shredding_type(schema))
        .transpose()?;
    let storage = if input.is::<ParquetVariant>() {
        input
    } else {
        prepare_variant_for_export_with_mode(input, None, PrepareMode::Unify, None, ctx)?
    };
    let array = storage.as_::<ParquetVariant>();
    if let Some(DataType::Struct(fields)) = &target
        && let Some(result) = try_reshred_object(array, fields, ctx)?
    {
        return Ok(result);
    }
    let prepared = prepare_unshredding(array, None, ctx)?;
    rewrite(prepared.as_view(), target.as_ref(), ctx)
}

/// Fold any remaining typed values into the residual before shredding it.
fn rewrite(
    array: ArrayView<'_, ParquetVariant>,
    target: Option<&DataType>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if array.typed_value().is_none() {
        if target.is_none() {
            return Ok(array.array().clone());
        }
        // Arrow's shredder uses the panicking Variant::new on binary storage.
        let valid = array.validity()?.execute_mask(array.len(), ctx)?;
        visit_values(array.metadata(), array.value(), &valid, ctx, |_| Ok(()))?;
    }
    let mut rows = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    if array.typed_value().is_some() {
        rows = unshred_variant(&rows)?;
    }
    if let Some(target) = target {
        rows = preserve_decimals(&rows, shred_variant(&rows, target)?)?;
    }
    ParquetVariant::from_arrow_variant_with_nullability(
        &rows,
        array.dtype().is_nullable(),
        &ctx.session().arrow(),
    )
}

/// Visit only present residuals. Fully typed fields need neither their
/// metadata nor a binary value buffer. Return the rows visited so a partial
/// object with both residual and typed fields is counted just once.
fn visit_values(
    metadata: &ArrayRef,
    value: Option<&ArrayRef>,
    valid: &Mask,
    ctx: &mut ExecutionCtx,
    mut visit: impl FnMut(PqVariant<'_, '_>) -> VortexResult<()>,
) -> VortexResult<Mask> {
    let Some(value) = value else {
        return Ok(Mask::new_false(valid.len()));
    };
    let present = valid & &value.validity()?.execute_mask(valid.len(), ctx)?;
    if present.all_false() {
        return Ok(present);
    }
    let metadata = metadata.clone().execute::<VarBinViewArray>(ctx)?;
    let values = value.clone().execute::<VarBinViewArray>(ctx)?;
    let metadata = metadata.resolved_views();
    let values = values.resolved_views();
    let mut visit_row = |row| visit(PqVariant::try_new(metadata.bytes(row), values.bytes(row))?);
    if let Mask::Values(mask) = &present
        && let Some(rows) = mask.cached_indices()
    {
        rows.iter().copied().try_for_each(visit_row)?;
    } else {
        for (row, present) in present.iter().enumerate() {
            if present {
                visit_row(row)?;
            }
        }
    }
    Ok(present)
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
