// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shreds Parquet Variant storage.
//!
//! A reader of an unshredded Variant decodes every value to extract one field of it. Shredding
//! the fields that the values have in common moves each into a typed column of its own, which a
//! reader extracts without touching the rest.
//!
//! Shredding never changes what a Variant holds: a row whose value does not fit the schema keeps
//! it in the residual binary value. So the schema only has to fit most rows to be worth it, and
//! [`InferredShredding`] infers it from a sample.
//!
//! Vortex currently accepts UTF-8 shredding leaves at the root or nested in structs and lists.
//! Numeric schemas need a separate type-preservation decision. For example, parquet-rs permits a
//! scale-zero decimal to occupy an integer column, which would change its type on an untyped read.

mod infer;
mod metadata;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
pub use infer::InferredShredding;
pub(crate) use metadata::has_nested_variant;
pub(crate) use metadata::nested_metadata;
pub(crate) use metadata::prepare_unshredding;
pub(crate) use metadata::visit_different_dictionaries;
use parquet_variant::Variant as PqVariant;
use parquet_variant_compute::shred_variant;
use parquet_variant_compute::unshred_variant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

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
        visit_rows(&array, 0..array.len(), ctx, |_| Ok(()))?;
    }
    let mut rows = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    if array.typed_value().is_some() {
        rows = unshred_variant(&rows)?;
    }
    if let Some(target) = target {
        rows = shred_variant(&rows, target)?;
    }
    ParquetVariant::from_arrow_variant_with_nullability(
        &rows,
        array.dtype().is_nullable(),
        &ctx.session().arrow(),
    )
}

/// Arrow's VariantArray::value and even try_value use the panicking Variant::new for
/// binary storage. Validate the bytes before handing them to the Arrow shredder.
fn visit_rows(
    array: &ArrayView<'_, ParquetVariant>,
    rows: impl Iterator<Item = usize>,
    ctx: &mut ExecutionCtx,
    mut visit: impl FnMut(PqVariant<'_, '_>) -> VortexResult<()>,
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
    for row in rows {
        if valid.value(row) {
            let value = if present.value(row) {
                PqVariant::try_new(metadata.bytes(row), values.bytes(row))?
            } else {
                PqVariant::Null
            };
            visit(value)?;
        }
    }
    Ok(())
}

/// Converts a Vortex schema into the Arrow type accepted by the Parquet shredder.
pub(crate) fn shredding_type(dtype: &DType) -> VortexResult<DataType> {
    if let DType::Struct(fields, _) = dtype {
        vortex_ensure!(fields.nfields() > 0, "empty Variant shredding schema");
    }
    Ok(match dtype {
        DType::Utf8(_) => DataType::Utf8,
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
            "unsupported dtype {dtype} in Vortex's Parquet Variant shredding schema (expected UTF-8, struct, or list)"
        ),
    })
}
