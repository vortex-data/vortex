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
//! Vortex currently accepts UTF-8 shredding leaves at the root or nested in structs and lists.
//! Numeric schemas need a separate type-preservation decision. For example, parquet-rs permits a
//! scale-zero decimal to occupy an integer column, which would change its type on an untyped read.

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
use vortex_aggregates::variant_keys::KeyFilter;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;

/// The key statistic must include unsampled fields and fields with Variant null values.
#[derive(Debug)]
pub(crate) struct ParquetVariantKeys;

impl DynAggregateKernel for ParquetVariantKeys {
    fn aggregate(
        &self,
        _: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let storage = batch.as_::<ParquetVariant>();
        if storage.typed_value().is_some() || storage.value().is_none() {
            // The binary value alone cannot prove absence on a partially shredded input.
            return Ok(Some(Scalar::null(DType::Binary(Nullability::Nullable))));
        }
        let mut keys = KeyFilter::default();
        visit_rows(&storage, ctx, |_, value| {
            if let PqVariant::Object(object) = value {
                for field in object.iter_try() {
                    keys.insert(field?.0);
                }
            }
            Ok(())
        })?;
        Ok(Some(keys.scalar()))
    }
}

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
    visit_rows(array, ctx, |_, _| Ok(()))?;
    let variants = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    let shredded = shred_variant(&variants, &shredding)?;

    ParquetVariant::from_arrow_variant_with_nullability(&shredded, nullable, &ctx.session().arrow())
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
