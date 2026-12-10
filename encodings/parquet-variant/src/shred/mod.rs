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
//! Vortex accepts UTF-8, boolean, signed integer (`I8`–`I64`), and floating-point (`F32`, `F64`)
//! shredding leaves at the root or nested in structs and lists.

mod infer;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
pub use infer::InferredShredding;
use parquet_variant_compute::shred_variant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;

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
    let variants = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    let shredded = shred_variant(&variants, &shredding)?;

    ParquetVariant::from_arrow_variant_with_nullability(&shredded, nullable, &ctx.session().arrow())
}

/// The Arrow type that Parquet Variant shredding takes for the schema `dtype`.
fn shredding_type(dtype: &DType) -> VortexResult<DataType> {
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
            "unsupported dtype {dtype} in Vortex's Parquet Variant shredding schema (expected UTF-8, bool, signed integer, float, struct, or list)"
        ),
    })
}
