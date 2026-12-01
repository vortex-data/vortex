// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array as _;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StructArray;
use arrow_array::cast::AsArray;
use arrow_schema::ArrowError;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use parquet_variant::BuilderSpecificState;
use parquet_variant::ObjectBuilder;
use parquet_variant::ParentState;
use parquet_variant::ReadOnlyMetadataBuilder;
use parquet_variant::ValueBuilder;
use parquet_variant::Variant as PqVariant;
use parquet_variant::VariantBuilder;
use parquet_variant::VariantObject;
use parquet_variant_compute::GetOptions;
use parquet_variant_compute::VariantArray as ArrowVariantArray;
use parquet_variant_compute::unshred_variant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::List;
use vortex_array::arrays::Masked;
use vortex_array::arrays::Struct;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::matcher::Matcher;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowExportVTable;
use vortex_arrow::ArrowImport;
use vortex_arrow::ArrowImportVTable;
use vortex_arrow::ArrowSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::to_arrow_null_buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_functions::builtins::ArrayFunctions;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;
use vortex_session::registry::Id;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;
use crate::array::try_parquet_typed_value_from_logical_shredded;
use crate::builder::StorageBuilder;
use crate::extract::find_object_field_conflicts;
use crate::extract::is_non_empty_object;
use crate::extract::metadata_contains_any;

/// Arrow canonical extension name for Parquet Variant storage.
const PARQUET_VARIANT_ARROW_EXTENSION_NAME: &str = "arrow.parquet.variant";
static ARROW_PARQUET_VARIANT: CachedId = CachedId::new(PARQUET_VARIANT_ARROW_EXTENSION_NAME);

fn parquet_variant_storage_request(fields: &Fields) -> Option<(bool, bool)> {
    let mut has_metadata = false;
    let mut has_value = false;
    let mut has_typed_value = false;

    for field in fields {
        match field.name().as_str() {
            "metadata" if !has_metadata => has_metadata = true,
            "value" if !has_value => has_value = true,
            "typed_value" if !has_typed_value => has_typed_value = true,
            _ => return None,
        }
    }

    (has_metadata && (has_value || has_typed_value)).then_some((has_value, has_typed_value))
}

pub(crate) fn export_storage_to_target<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    target_fields: &Fields,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let mut arrays = Vec::with_capacity(target_fields.len());

    for field in target_fields {
        let child = match field.name().as_str() {
            "metadata" => Some(parquet_array.metadata().clone()),
            "value" => parquet_array.value().cloned(),
            "typed_value" => parquet_array.typed_value().cloned(),
            _ => unreachable!("storage fields were validated before export"),
        };
        let Some(child) = child else {
            vortex_bail!(
                "cannot export Parquet Variant storage field '{}' because source has no {} child",
                field.name(),
                field.name()
            );
        };

        arrays.push(child.execute_arrow_with_options(Some(field.as_ref()), options, ctx)?);
    }

    let nulls = to_arrow_null_buffer(
        ParquetVariantArrayExt::parquet_variant_validity(parquet_array),
        parquet_array.as_ref().len(),
        ctx,
    )?;
    Ok(Arc::new(StructArray::try_new(
        target_fields.clone(),
        arrays,
        nulls,
    )?))
}

fn export_unshredded_storage_to_target<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    target_fields: &Fields,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let arrow_variant = parquet_array.to_arrow(options, ctx)?;
    let unshredded = unshred_variant(&arrow_variant)?;
    export_arrow_variant_to_target(&unshredded, target_fields)
}

fn export_arrow_variant_to_target(
    unshredded: &ArrowVariantArray,
    target_fields: &Fields,
) -> VortexResult<ArrowArrayRef> {
    let mut arrays = Vec::with_capacity(target_fields.len());
    for field in target_fields {
        let col = match field.name().as_str() {
            "metadata" => unshredded.metadata_column(),
            "value" => unshredded.value_column(),
            _ => unreachable!("unshredded storage fields were validated before export"),
        };
        let col = if col.data_type() == field.data_type() {
            ArrowArrayRef::clone(col)
        } else {
            arrow_cast::cast(col.as_ref(), field.data_type())?
        };
        arrays.push(col);
    }
    Ok(Arc::new(StructArray::try_new(
        target_fields.clone(),
        arrays,
        unshredded.nulls().cloned(),
    )?))
}

fn is_shadowed_residual_error(err: &ArrowError) -> bool {
    matches!(
        err,
        ArrowError::InvalidArgumentError(msg)
            if msg.contains("appears in both typed_value and value")
    )
}

/// Optimistically exports `array` to unshredded `target_fields` without pre-scanning rows,
/// returning `Ok(None)` if `unshred_variant` detects a shadowed residual field.
fn try_export_unshredded(
    array: ArrayRef,
    target_fields: &Fields,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    let Some(parquet_array) = try_prepare_variant_for_export(array, None, false, ctx)? else {
        return Ok(None);
    };
    let parquet_array = parquet_array.as_::<ParquetVariant>();
    if parquet_array.typed_value().is_none() {
        return export_storage_to_target(&parquet_array, target_fields, options, ctx).map(Some);
    }
    let arrow_variant = parquet_array.to_arrow(options, ctx)?;
    match unshred_variant(&arrow_variant) {
        Ok(unshredded) => export_arrow_variant_to_target(&unshredded, target_fields).map(Some),
        Err(err) if is_shadowed_residual_error(&err) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Merges the `typed_value` of Parquet Variant storage into its `value`, giving storage with the
/// same rows and no `typed_value`.
fn unshred_storage<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    Ok(try_unshred_storage(parquet_array, options, true, ctx)?
        .vortex_expect("resolving shadowed residuals cannot request a retry"))
}

fn try_unshred_storage<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    options: &ArrowExportOptions,
    resolve_shadowed: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let arrow_variant = parquet_array.to_arrow(options, ctx)?;
    let unshredded = match unshred_variant(&arrow_variant) {
        Ok(unshredded) => unshredded,
        Err(err) if !resolve_shadowed && is_shadowed_residual_error(&err) => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let imported = if parquet_array.as_ref().dtype().is_nullable() {
        ParquetVariant::from_arrow_variant_nullable(&unshredded, &ctx.session().arrow())?
    } else {
        ParquetVariant::from_arrow_variant(&unshredded, &ctx.session().arrow())?
    };
    Ok(Some(imported))
}

/// Stop before canonicalization hides constant, masked, and chunked storage behind a Variant
/// wrapper.
struct ParquetVariantExportable;

impl Matcher for ParquetVariantExportable {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is_empty()
            || array.is::<ParquetVariant>()
            || array.is::<Constant>()
            || array.is::<Masked>()
            || is_non_empty_chunked(array))
        .then_some(array)
    }
}

/// An empty `ChunkedArray` has no chunk storage to export, so it is left to canonicalize.
fn is_non_empty_chunked(array: &ArrayRef) -> bool {
    array
        .as_opt::<Chunked>()
        .is_some_and(|chunked| chunked.nchunks() > 0)
}

/// Executes the Variant `array` down to one Parquet Variant storage array, attaching
/// `typed_value` as its shredded child.
pub(crate) fn prepare_variant_for_export(
    array: ArrayRef,
    typed_value: Option<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    Ok(
        try_prepare_variant_for_export(array, typed_value, true, ctx)?
            .vortex_expect("resolving shadowed residuals cannot request a retry"),
    )
}

pub(crate) fn try_prepare_variant_for_export(
    array: ArrayRef,
    typed_value: Option<ArrayRef>,
    resolve_shadowed: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let array = array.execute_until::<ParquetVariantExportable>(ctx)?;

    if let Some(variant) = array.as_opt::<Variant>() {
        let core = variant.core_storage().clone();
        let Some(shredded) = variant.shredded() else {
            return try_prepare_variant_for_export(core, typed_value, resolve_shadowed, ctx);
        };
        let Some(inner) =
            try_parquet_typed_value_from_logical_shredded(shredded.clone(), resolve_shadowed, ctx)?
        else {
            return Ok(None);
        };
        let Some(storage) =
            try_prepare_variant_for_export(core, Some(inner), resolve_shadowed, ctx)?
        else {
            return Ok(None);
        };
        return try_attach_typed_value(storage, typed_value, resolve_shadowed, ctx);
    }

    if array.is::<ParquetVariant>() {
        return try_attach_typed_value(array, typed_value, resolve_shadowed, ctx);
    }

    // Empty storage, such as the empty chunked storage of an empty canonical Variant, has no
    // chunk to take Parquet Variant children from.
    if array.is_empty() {
        return empty_variant_storage(array.dtype(), typed_value).map(Some);
    }

    if is_non_empty_chunked(&array) {
        return try_prepare_chunked_variant_for_export(&array, typed_value, resolve_shadowed, ctx);
    }

    // `MaskedArray` children have no nulls, so the mask alone is the validity of the result.
    if let Some(masked) = array.as_opt::<Masked>() {
        let Some(child) = try_prepare_variant_for_export(
            masked.child().clone(),
            typed_value,
            resolve_shadowed,
            ctx,
        )?
        else {
            return Ok(None);
        };
        let storage = child.as_::<ParquetVariant>();

        return ParquetVariant::try_new(
            masked.masked_validity(),
            storage.metadata().clone(),
            storage.value().cloned(),
            storage.typed_value().cloned(),
        )
        .map(|pv| Some(pv.into_array()));
    }

    if let Some(constant) = array.as_opt::<Constant>() {
        let scalar = constant.scalar();
        if scalar.is_null() || scalar.as_variant().is_variant_null() == Some(true) {
            return constant_null_variant_storage(scalar, array.len(), typed_value).map(Some);
        }

        vortex_bail!("cannot export non-null constant Variant to Arrow");
    }

    vortex_bail!("cannot export Variant without ParquetVariant core storage")
}

/// Prepares every chunk of the `ChunkedArray` `array`, then concatenates their storage into one
/// Parquet Variant array.
///
/// A chunked Variant whose chunks are not all plain Parquet Variant storage, such as a constant
/// run beside stored values, canonicalizes to a Variant over chunked storage again, so executing
/// it never reaches Parquet Variant storage.
///
/// A chunk can keep a shredding of its own that the other chunks do not share: `VariantBuilder`
/// leaves a Variant whose typed value conflicts with the shared shredding in core storage. Storage
/// concatenates only if every chunk has the same children, so when they differ, each chunk with a
/// `typed_value` is unshredded into its `value`.
fn try_prepare_chunked_variant_for_export(
    array: &ArrayRef,
    typed_value: Option<ArrayRef>,
    resolve_shadowed: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let chunked = array.as_::<Chunked>();

    let mut offset = 0;
    let mut chunks = Vec::with_capacity(chunked.nchunks());
    for chunk in chunked.iter_chunks() {
        let end = offset + chunk.len();
        let typed_value = typed_value
            .as_ref()
            .map(|typed_value| typed_value.slice(offset..end))
            .transpose()?;
        let Some(prepared) =
            try_prepare_variant_for_export(chunk.clone(), typed_value, resolve_shadowed, ctx)?
        else {
            return Ok(None);
        };
        chunks.push(prepared);
        offset = end;
    }

    // Storage without `value` has a `typed_value`, so unshredding leaves every chunk with only
    // `metadata` and `value`.
    let children = |chunk: &ArrayRef| {
        let storage = chunk.as_::<ParquetVariant>();
        (
            storage.value().is_some(),
            storage
                .typed_value()
                .map(|typed_value| typed_value.dtype().as_nullable()),
        )
    };
    let mut non_empty = chunks.iter().filter(|chunk| !chunk.is_empty());
    let unshred = non_empty.next().is_some_and(|first| {
        let first = children(first);
        non_empty.any(|chunk| children(chunk) != first)
    });

    let mut storage = StorageBuilder::new(array.dtype());
    for chunk in chunks {
        let chunk = if unshred && chunk.as_::<ParquetVariant>().typed_value().is_some() {
            let Some(unshredded) = try_unshred_storage(
                &chunk.as_::<ParquetVariant>(),
                &ArrowExportOptions::default(),
                resolve_shadowed,
                ctx,
            )?
            else {
                return Ok(None);
            };
            unshredded
        } else {
            chunk
        };
        storage.append(chunk.as_::<ParquetVariant>())?;
    }
    storage.finish_storage().map(Some)
}

fn try_attach_typed_value(
    storage: ArrayRef,
    typed_value: Option<ArrayRef>,
    resolve_shadowed: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(typed_value) = typed_value else {
        return Ok(Some(storage));
    };

    // An incompatible chunk keeps its own typed values and has all-null padding in the
    // shared shredded column. Fold its values into the residual before attaching that padding.
    let storage = if storage.as_::<ParquetVariant>().typed_value().is_some() {
        vortex_ensure!(
            typed_value.all_invalid(ctx)?,
            "multiple levels of Variant shredding are unsupported during Arrow export"
        );
        let Some(unshredded) = try_unshred_storage(
            &storage.as_::<ParquetVariant>(),
            &ArrowExportOptions::default(),
            resolve_shadowed,
            ctx,
        )?
        else {
            return Ok(None);
        };
        unshredded
    } else {
        storage
    };
    let storage = storage.as_::<ParquetVariant>();
    let (value, typed_value) = if resolve_shadowed {
        resolve_shadowed_residual_rows(&storage, typed_value, ctx)?
    } else {
        (storage.value().cloned(), typed_value)
    };
    ParquetVariant::try_new(
        ParquetVariantArrayExt::parquet_variant_validity(&storage),
        storage.metadata().clone(),
        value,
        Some(typed_value),
    )
    .map(|pv| Some(pv.into_array()))
}

/// Parquet Variant forbids a residual object in `value` from repeating a field in `typed_value`.
/// Merges conflicting rows into `value` and masks `typed_value` on those rows.
fn resolve_shadowed_residual_rows(
    storage: &ArrayView<'_, ParquetVariant>,
    typed_value: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(Option<ArrayRef>, ArrayRef)> {
    let Some(value) = storage.value().cloned() else {
        return Ok((None, typed_value));
    };
    let DType::Struct(shredded_fields, _) = typed_value.dtype().clone() else {
        return Ok((Some(value), typed_value));
    };
    if shredded_fields.nfields() == 0 {
        return Ok((Some(value), typed_value));
    }

    let len = value.len();
    let residual_valid = value.validity()?.execute_mask(len, ctx)?;
    if residual_valid.all_false() {
        return Ok((Some(value), typed_value));
    }
    let object_valid = typed_value.validity()?.execute_mask(len, ctx)?;
    let outer_valid =
        ParquetVariantArrayExt::parquet_variant_validity(storage).execute_mask(len, ctx)?;
    let active = &(&residual_valid & &object_valid) & &outer_valid;
    if active.all_false()
        || !value_may_hold_shadowed_object(storage.metadata(), &value, &shredded_fields, ctx)?
        || !metadata_may_contain_shredded(
            storage.metadata(),
            shredded_fields.names().as_ref(),
            ctx,
        )?
    {
        return Ok((Some(value), typed_value));
    }

    let residual = value.clone().execute::<VarBinViewArray>(ctx)?;
    let row_metadata = storage.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let residual_views = residual.resolved_views();
    let metadata_views = row_metadata.resolved_views();

    let conflict_rows = find_object_field_conflicts(
        &metadata_views,
        &residual_views,
        &active,
        shredded_fields.names().as_ref(),
        |row| {
            row_has_shadowed_field(
                metadata_views.bytes(row),
                residual_views.bytes(row),
                &shredded_fields,
            )
        },
    )?;
    if conflict_rows.is_empty() {
        return Ok((Some(residual.into_array()), typed_value));
    }

    let conflict_mask = Mask::from_indices(len, conflict_rows.iter().copied());
    let typed_only = ParquetVariant::try_new(
        Validity::NonNullable,
        row_metadata
            .clone()
            .into_array()
            .filter(conflict_mask.clone())?,
        None,
        Some(typed_value.filter(conflict_mask.clone())?),
    )?;
    let unshredded = unshred_storage(&typed_only, &ArrowExportOptions::default(), ctx)?;
    let unshredded_value = unshredded
        .as_::<ParquetVariant>()
        .value()
        .ok_or_else(|| vortex_err!("unshredded Variant storage must have a value child"))?
        .clone()
        .execute::<VarBinViewArray>(ctx)?;
    let unshredded_views = unshredded_value.resolved_views();

    let mut merged = Vec::with_capacity(conflict_rows.len());
    for (conflict_idx, &row) in conflict_rows.iter().enumerate() {
        let bytes = merge_shadowed_row(
            metadata_views.bytes(row),
            residual_views.bytes(row),
            unshredded_views.bytes(conflict_idx),
            &shredded_fields,
        )?;
        merged.push((row, bytes));
    }

    let mut merged_iter = merged.iter().peekable();
    let updated_value = VarBinViewArray::from_iter(
        (0..len).map(|row| {
            if let Some((_, bytes)) = merged_iter.next_if(|(idx, _)| *idx == row) {
                Some(bytes.as_slice())
            } else {
                residual_valid.value(row).then(|| residual_views.bytes(row))
            }
        }),
        DType::Binary(value.dtype().nullability()),
    )
    .into_array();
    let updated_typed_value = typed_value
        .mask((!&conflict_mask).into_array())?
        .optimize_ctx(ctx)?;

    Ok((Some(updated_value), updated_typed_value))
}

fn value_may_hold_shadowed_object(
    metadata: &ArrayRef,
    value: &ArrayRef,
    shredded_fields: &StructFields,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if let Some(scalar) = value.as_constant() {
        let Some(val_bytes) = scalar.as_binary().value() else {
            return Ok(false);
        };
        if is_non_empty_object(val_bytes.as_slice()) == Some(false) {
            return Ok(false);
        }
        if let Some(meta_scalar) = metadata.as_constant()
            && let Some(meta_bytes) = meta_scalar.as_binary().value()
        {
            return row_has_shadowed_field(
                meta_bytes.as_slice(),
                val_bytes.as_slice(),
                shredded_fields,
            );
        }
        return Ok(true);
    }

    if let Some(dict) = value.as_opt::<Dict>() {
        return dict_values_may_shadow(metadata, dict.values(), shredded_fields, ctx);
    }

    Ok(true)
}

fn dict_values_may_shadow(
    metadata: &ArrayRef,
    values: &ArrayRef,
    shredded_fields: &StructFields,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let valid = values.validity()?.execute_mask(values.len(), ctx)?;
    if valid.all_false() {
        return Ok(false);
    }
    let bin = values.clone().execute::<VarBinViewArray>(ctx)?;
    let views = bin.resolved_views();
    let const_meta = metadata
        .as_constant()
        .and_then(|scalar| scalar.as_binary().value());
    for idx in 0..bin.len() {
        if !valid.value(idx) {
            continue;
        }
        let val_bytes = views.bytes(idx);
        if is_non_empty_object(val_bytes) == Some(false) {
            continue;
        }
        match const_meta {
            Some(meta_bytes)
                if !row_has_shadowed_field(meta_bytes.as_slice(), val_bytes, shredded_fields)? => {}
            _ => return Ok(true),
        }
    }
    Ok(false)
}

fn metadata_may_contain_shredded(
    metadata: &ArrayRef,
    names: &[FieldName],
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if let Some(scalar) = metadata.as_constant() {
        let Some(bytes) = scalar.as_binary().value() else {
            return Ok(false);
        };
        return Ok(metadata_contains_any(bytes.as_slice(), names) != Some(false));
    }

    if let Some(dict) = metadata.as_opt::<Dict>() {
        let values = dict.values();
        let valid = values.validity()?.execute_mask(values.len(), ctx)?;
        if valid.all_false() {
            return Ok(false);
        }
        let bin = values.clone().execute::<VarBinViewArray>(ctx)?;
        let views = bin.resolved_views();
        return Ok((0..bin.len()).any(|idx| {
            valid.value(idx) && metadata_contains_any(views.bytes(idx), names) != Some(false)
        }));
    }

    Ok(true)
}

fn row_has_shadowed_field(
    metadata_bytes: &[u8],
    residual_bytes: &[u8],
    shredded_fields: &StructFields,
) -> VortexResult<bool> {
    let PqVariant::Object(residual_object) = PqVariant::try_new(metadata_bytes, residual_bytes)?
    else {
        return Ok(false);
    };
    for entry in residual_object.iter_try() {
        let (name, _) = entry?;
        if shredded_fields.find(name).is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn merge_shadowed_row(
    metadata_bytes: &[u8],
    residual_bytes: &[u8],
    typed_bytes: &[u8],
    shredded_fields: &StructFields,
) -> VortexResult<Vec<u8>> {
    let PqVariant::Object(residual_object) = PqVariant::try_new(metadata_bytes, residual_bytes)?
    else {
        unreachable!("conflict rows were verified to hold residual objects");
    };
    let PqVariant::Object(typed_object) = PqVariant::try_new(metadata_bytes, typed_bytes)? else {
        vortex_bail!("unshredded struct typed_value must produce a Variant object");
    };

    let mut metadata_builder = ReadOnlyMetadataBuilder::new(&residual_object.metadata);
    let mut value_builder = ValueBuilder::new();
    let mut object_builder = ObjectBuilder::new(
        ParentState::variant(&mut value_builder, &mut metadata_builder),
        false,
    );
    merge_variant_objects(
        &mut object_builder,
        &typed_object,
        &residual_object,
        shredded_fields,
    )?;
    object_builder.finish();
    Ok(value_builder.into_inner())
}

fn merge_variant_objects<S: BuilderSpecificState>(
    builder: &mut ObjectBuilder<'_, S>,
    typed: &VariantObject<'_, '_>,
    residual: &VariantObject<'_, '_>,
    shredded_fields: &StructFields,
) -> VortexResult<()> {
    for entry in typed.iter_try() {
        let (name, typed_field) = entry?;
        if let PqVariant::Object(typed_child) = &typed_field
            && let Some(nested_fields) = bare_shredded_object_fields(shredded_fields, name)
            && let Some(PqVariant::Object(residual_child)) = residual.get(name)
        {
            let mut nested = builder.try_new_object(name)?;
            merge_variant_objects(&mut nested, typed_child, &residual_child, &nested_fields)?;
            nested.finish();
        } else {
            builder.try_insert_bytes(name, typed_field)?;
        }
    }
    for entry in residual.iter_try() {
        let (name, residual_field) = entry?;
        if typed.get(name).is_none() {
            builder.try_insert_bytes(name, residual_field)?;
        }
    }
    Ok(())
}

fn bare_shredded_object_fields(shredded_fields: &StructFields, name: &str) -> Option<StructFields> {
    let DType::Struct(wrapper, _) = shredded_fields.field(name)? else {
        return None;
    };
    // A wrapper with `value` is a nested Variant, which replaces a residual field wholesale.
    if wrapper.find("value").is_some() {
        return None;
    }
    match wrapper.field("typed_value")? {
        DType::Struct(fields, _) => Some(fields),
        _ => None,
    }
}

fn empty_variant_storage(dtype: &DType, typed_value: Option<ArrayRef>) -> VortexResult<ArrayRef> {
    let empty_binary = || Canonical::empty(&DType::Binary(Nullability::NonNullable)).into_array();
    ParquetVariant::try_new(
        Validity::from(dtype.nullability()),
        empty_binary(),
        Some(empty_binary()),
        typed_value,
    )
    .map(IntoArray::into_array)
}

fn constant_null_variant_storage(
    scalar: &Scalar,
    len: usize,
    typed_value: Option<ArrayRef>,
) -> VortexResult<ArrayRef> {
    // All rows of an outer-null constant are null, so no row reads shredded field names.
    let mut field_names = Vec::new();
    if !scalar.is_null()
        && let Some(typed_value) = &typed_value
    {
        collect_shredded_field_names(typed_value, &mut field_names)?;
    }

    let mut builder =
        VariantBuilder::new().with_field_names(field_names.iter().map(|s| s.as_ref()));
    builder.append_value(PqVariant::Null);
    let (metadata, value) = builder.finish();

    let validity = if scalar.is_null() {
        Validity::AllInvalid
    } else if scalar.dtype().is_nullable() {
        Validity::AllValid
    } else {
        Validity::NonNullable
    };

    let value =
        ConstantArray::new(Scalar::binary(value, Nullability::NonNullable), len).into_array();
    // Synthesized nulls are fallbacks, not residual objects to merge with shredded fields.
    let value = match &typed_value {
        Some(typed_value) => value.mask(typed_value.is_null()?)?,
        None => value,
    };

    ParquetVariant::try_new(
        validity,
        ConstantArray::new(Scalar::binary(metadata, Nullability::NonNullable), len).into_array(),
        Some(value),
        typed_value,
    )
    .map(IntoArray::into_array)
}

// Walk the encodings, not the dtype: `parquet_typed_value_from_logical_shredded` adds field
// wrappers only under `List` and `Struct` encodings, and passes other encodings through as
// leaves. Only object names belong in metadata; residual field bytes require their original
// metadata dictionary.
fn collect_shredded_field_names(
    typed_value: &ArrayRef,
    names: &mut Vec<FieldName>,
) -> VortexResult<()> {
    if let Some(list) = typed_value.as_opt::<List>() {
        return collect_shredded_wrapper_names(list.elements(), names);
    }

    if let Some(object) = typed_value.as_opt::<Struct>() {
        for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
            names.push(name.clone());
            collect_shredded_wrapper_names(field, names)?;
        }
    }

    Ok(())
}

fn collect_shredded_wrapper_names(
    wrapper: &ArrayRef,
    names: &mut Vec<FieldName>,
) -> VortexResult<()> {
    let Some(wrapper) = wrapper.as_opt::<Struct>() else {
        vortex_bail!("expected a Parquet shredded field wrapper");
    };

    vortex_ensure!(
        wrapper.unmasked_field_by_name_opt("value").is_none(),
        "nested residual values over a null-constant Variant core are unsupported during Arrow export"
    );

    collect_shredded_field_names(wrapper.unmasked_field_by_name("typed_value")?, names)
}

impl ArrowExportVTable for ParquetVariant {
    fn arrow_ext_id(&self) -> Id {
        *ARROW_PARQUET_VARIANT
    }

    fn vortex_id(&self) -> Id {
        ParquetVariant.id()
    }

    fn to_arrow_field(
        &self,
        _name: &str,
        _dtype: &DType,
        _session: &ArrowSession,
    ) -> VortexResult<Option<Field>> {
        // Variant field inference is handled by `ArrowSession::to_arrow_field` directly; this
        // plugin hook is only consulted for `DType::Extension`, never for `DType::Variant`.
        Ok(None)
    }

    fn execute_arrow(
        &self,
        array: ArrayRef,
        target: &Field,
        options: &ArrowExportOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        if target
            .metadata()
            .get(EXTENSION_TYPE_NAME_KEY)
            .is_some_and(|ext| ext != PARQUET_VARIANT_ARROW_EXTENSION_NAME)
            || !array.dtype().is_variant()
        {
            return Ok(ArrowExport::Unsupported(array));
        }

        if let DataType::Struct(fields) = target.data_type()
            && let Some((request_has_value, request_has_typed_value)) =
                parquet_variant_storage_request(fields)
        {
            if request_has_value
                && !request_has_typed_value
                && let Some(exported) = try_export_unshredded(array.clone(), fields, options, ctx)?
            {
                return Ok(ArrowExport::Exported(exported));
            }

            let parquet_array = prepare_variant_for_export(array, None, ctx)?;
            let parquet_array = parquet_array.as_::<ParquetVariant>();
            let has_value = parquet_array.value().is_some();
            let has_typed_value = parquet_array.typed_value().is_some();

            if request_has_value && !request_has_typed_value && has_typed_value {
                return Ok(ArrowExport::Exported(export_unshredded_storage_to_target(
                    &parquet_array,
                    fields,
                    options,
                    ctx,
                )?));
            }
            if has_value && !request_has_value {
                vortex_bail!("cannot export Parquet Variant storage without losing value child");
            }
            if has_typed_value && !request_has_typed_value {
                vortex_bail!(
                    "cannot export Parquet Variant storage without losing typed_value child"
                );
            }

            return Ok(ArrowExport::Exported(export_storage_to_target(
                &parquet_array,
                fields,
                options,
                ctx,
            )?));
        }

        let parquet_array = prepare_variant_for_export(array, None, ctx)?;
        let parquet_array = parquet_array.as_::<ParquetVariant>();

        let arrow_variant =
            Arc::new(parquet_array.to_arrow(options, ctx)?.into_inner()) as ArrowArrayRef;

        if arrow_variant.data_type() == target.data_type() {
            Ok(ArrowExport::Exported(arrow_variant))
        } else {
            Ok(ArrowExport::Exported(parquet_variant_compute::variant_get(
                &arrow_variant,
                GetOptions::new().with_as_type(Some(target.clone().into())),
            )?))
        }
    }
}

impl ArrowImportVTable for ParquetVariant {
    fn arrow_ext_id(&self) -> Id {
        *ARROW_PARQUET_VARIANT
    }

    fn from_arrow_field(
        &self,
        field: &Field,
        _session: &ArrowSession,
    ) -> VortexResult<Option<DType>> {
        if field
            .metadata()
            .get(EXTENSION_TYPE_NAME_KEY)
            .is_some_and(|ext| ext != PARQUET_VARIANT_ARROW_EXTENSION_NAME)
        {
            return Ok(None);
        }

        Ok(Some(DType::Variant(field.is_nullable().into())))
    }

    fn from_arrow_array(
        &self,
        array: ArrowArrayRef,
        field: &Field,
        dtype: &DType,
        session: &ArrowSession,
    ) -> VortexResult<ArrowImport> {
        if !dtype.is_variant()
            || field
                .metadata()
                .get(EXTENSION_TYPE_NAME_KEY)
                .is_some_and(|ext| ext != PARQUET_VARIANT_ARROW_EXTENSION_NAME)
            || !matches!(array.data_type(), DataType::Struct(_))
        {
            return Ok(ArrowImport::Unsupported(array));
        }

        let arrow_variant = ArrowVariantArray::try_new(array.as_struct())?;
        let imported = ParquetVariant::from_arrow_variant_with_nullability(
            &arrow_variant,
            dtype.is_nullable(),
            session,
        )?;

        Ok(ArrowImport::Imported(imported))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Array as _;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::StructArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_buffer::NullBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
    use parquet_variant::Variant as PqVariant;
    use parquet_variant::VariantBuilder;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::VariantArrayBuilder;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray as VortexStructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_session::VortexSession;

    use super::PARQUET_VARIANT_ARROW_EXTENSION_NAME;
    use crate::ParquetVariant;

    #[fixture]
    fn session() -> VortexSession {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    }

    fn export_variant(session: &VortexSession, array: ArrayRef) -> VortexResult<ArrowVariantArray> {
        let mut ctx = session.create_execution_ctx();
        let field = session.arrow().to_arrow_field("variant", array.dtype())?;
        let result = array.execute_arrow(Some(&field), &mut ctx)?;

        Ok(ArrowVariantArray::try_new(result.as_ref())?)
    }

    fn variant_null_core(len: usize) -> ArrayRef {
        ConstantArray::new(Scalar::variant(Scalar::null(DType::Null)), len).into_array()
    }

    /// Shredded object `{a}` where `a` is a partially shredded Variant with residual bytes.
    fn shredded_with_nested_residual() -> VortexResult<ArrayRef> {
        let mut builder = VariantBuilder::new();
        let mut obj = builder.new_object();
        obj.insert("x", 1i32);
        obj.finish();
        let (meta, val) = builder.finish();

        let nested_core = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([meta.as_slice(), meta.as_slice()]).into_array(),
            Some(VarBinViewArray::from_iter_bin([val.as_slice(), val.as_slice()]).into_array()),
            None,
        )?
        .into_array();
        let nested = VariantArray::try_new(nested_core, None)?.into_array();

        Ok(VortexStructArray::try_new(
            FieldNames::from_iter(["a"]),
            vec![nested],
            2,
            Validity::NonNullable,
        )?
        .into_array())
    }

    #[rstest]
    #[case::outer_null(Scalar::null(DType::Variant(Nullability::Nullable)), true)]
    #[case::variant_null(Scalar::variant(Scalar::null(DType::Null)), false)]
    #[case::nullable_variant_null(Scalar::variant(Scalar::null(DType::Null)).into_nullable(), false)]
    fn test_export_constant_null_variant(
        session: VortexSession,
        #[case] scalar: Scalar,
        #[case] is_null: bool,
        #[values(0, 3)] len: usize,
        #[values(false, true)] wrap_canonical: bool,
    ) -> VortexResult<()> {
        let array = ConstantArray::new(scalar, len).into_array();
        let array = if wrap_canonical {
            VariantArray::try_new(array, None)?.into_array()
        } else {
            array
        };

        let result = export_variant(&session, array)?;

        assert_eq!(result.len(), len);
        for index in 0..len {
            assert_eq!(result.is_null(index), is_null);
            if !is_null {
                assert_eq!(result.value(index), PqVariant::Null);
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum MaskAt {
        Nothing,
        Core,
        Variant,
    }

    #[rstest]
    fn test_export_shredded_values_over_null_core(
        session: VortexSession,
        #[values(MaskAt::Nothing, MaskAt::Core, MaskAt::Variant)] mask_at: MaskAt,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let validity = Validity::from(BitBuffer::from_iter([true, true, false]));

        let core = if mask_at == MaskAt::Core {
            MaskedArray::try_new(variant_null_core(3), validity.clone(), &mut ctx)?.into_array()
        } else {
            variant_null_core(3)
        };
        let shredded = PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]).into_array();
        let array = VariantArray::try_new(core, Some(shredded))?.into_array();
        let array = if mask_at == MaskAt::Variant {
            MaskedArray::try_new(array, validity, &mut ctx)?.into_array()
        } else {
            array
        };

        let result = export_variant(&session, array)?;

        let masked = mask_at != MaskAt::Nothing;
        assert_eq!(result.value(0), PqVariant::Int32(10));
        assert_eq!(result.value(1), PqVariant::Null);
        assert_eq!(result.is_null(2), masked);
        if !masked {
            assert_eq!(result.value(2), PqVariant::Int32(30));
        }
        assert_eq!(result.inner().null_count(), usize::from(masked));
        Ok(())
    }

    #[rstest]
    fn test_export_object_shredding_over_null_core(session: VortexSession) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let a = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array();

        // Object names that match Parquet wrapper names must still go into the metadata.
        let elements = VortexStructArray::try_new(
            FieldNames::from_iter(["typed_value"]),
            vec![PrimitiveArray::from_iter([42i32, 7]).into_array()],
            2,
            Validity::NonNullable,
        )?
        .into_array();
        let list = ListArray::try_new(
            elements,
            PrimitiveArray::from_iter([0u32, 1, 1, 2]).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let shredded = VortexStructArray::try_new(
            FieldNames::from_iter(["a", "value"]),
            vec![a, list],
            3,
            Validity::from(BitBuffer::from_iter([true, true, false])),
        )?
        .into_array();
        let array = VariantArray::try_new(variant_null_core(3), Some(shredded))?.into_array();

        let result = export_variant(&session, array)?;

        assert_eq!(result.len(), 3);

        let first = result.try_value(0)?;
        assert_eq!(first.get_object_field("a"), Some(PqVariant::Int32(1)));
        let item = first
            .get_object_field("value")
            .and_then(|list| list.get_list_element(0))
            .and_then(|item| item.get_object_field("typed_value"));
        assert_eq!(item, Some(PqVariant::Int32(42)));

        let missing_field = result.try_value(1)?;
        assert!(matches!(missing_field, PqVariant::Object(_)));
        assert_eq!(missing_field.get_object_field("a"), None);

        assert_eq!(result.try_value(2)?, PqVariant::Null);
        Ok(())
    }

    #[rstest]
    fn export_nested_field_preserves_missing_and_variant_null(
        session: VortexSession,
    ) -> VortexResult<()> {
        let (metadata, null) = VariantBuilder::new()
            .with_field_names(["a"])
            .with_value(PqVariant::Null)
            .finish();
        let metadata = VarBinViewArray::from_iter_bin([metadata.as_slice(); 3]).into_array();
        let null = Some(null.as_slice());
        let raw = VarBinViewArray::from_iter_nullable_bin([null, null, None]);
        let nested_core = ParquetVariant::try_new(
            Validity::from_iter([false, true, true]),
            metadata.clone(),
            Some(raw.into_array()),
            None,
        )?;
        // Both children have physical values under the first, missing field.
        let typed = PrimitiveArray::from_option_iter([Some(7i32), None, Some(7)]).into_array();
        let nested = VariantArray::try_new(nested_core.into_array(), Some(typed))?;
        let object = VortexStructArray::from_fields(&[("a", nested.into_array())])?;
        let core = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata,
            Some(VarBinViewArray::from_iter_nullable_bin([None::<&[u8]>; 3]).into_array()),
            None,
        )?;
        let array = VariantArray::try_new(core.into_array(), Some(object.into_array()))?;
        let exported = export_variant(&session, array.into_array())?;

        for (row, expected) in [None, Some(PqVariant::Null), Some(PqVariant::Int32(7))]
            .into_iter()
            .enumerate()
        {
            let object = exported.try_value(row)?;
            assert!(matches!(object, PqVariant::Object(_)));
            assert_eq!(object.get_object_field("a"), expected);
        }
        Ok(())
    }

    #[rstest]
    fn test_export_rejects_nested_residual_over_null_core(
        session: VortexSession,
    ) -> VortexResult<()> {
        let shredded = shredded_with_nested_residual()?;
        let array = VariantArray::try_new(variant_null_core(2), Some(shredded))?.into_array();

        let Err(error) = export_variant(&session, array) else {
            vortex_bail!("export must reject a nested residual over a variant-null core");
        };

        assert!(
            error.to_string().contains(
                "nested residual values over a null-constant Variant core are unsupported"
            ),
            "{error}"
        );
        Ok(())
    }

    #[rstest]
    fn test_export_nested_residual_over_outer_null_core(
        session: VortexSession,
    ) -> VortexResult<()> {
        let core =
            ConstantArray::new(Scalar::null(DType::Variant(Nullability::Nullable)), 2).into_array();
        let shredded = shredded_with_nested_residual()?;
        let array = VariantArray::try_new(core, Some(shredded))?.into_array();

        let result = export_variant(&session, array)?;

        assert_eq!(result.len(), 2);
        assert_eq!(result.inner().null_count(), 2);
        Ok(())
    }

    #[rstest]
    fn test_export_nested_shredding_under_mask(
        session: VortexSession,
        #[values(false, true)] canonical_inner: bool,
        #[values(false, true)] outer_has_values: bool,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let (meta, val) = VariantBuilder::new().with_value("residual").finish();
        let inner_shredded =
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), None]).into_array();
        let inner = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([meta.as_slice(); 3]).into_array(),
            Some(
                VarBinViewArray::from_iter_nullable_bin([None, None, Some(val.as_slice())])
                    .into_array(),
            ),
            Some(inner_shredded),
        )?
        .into_array();
        let inner = if canonical_inner {
            inner.execute::<VariantArray>(&mut ctx)?.into_array()
        } else {
            inner
        };

        let masked = MaskedArray::try_new(
            inner,
            Validity::from(BitBuffer::from_iter([true, true, true])),
            &mut ctx,
        )?
        .into_array();
        let outer_shredded =
            PrimitiveArray::from_option_iter([outer_has_values.then_some(100i32), None, None]);
        let array = VariantArray::try_new(masked, Some(outer_shredded.into_array()))?.into_array();

        if !outer_has_values {
            let result = export_variant(&session, array)?;
            assert_eq!(result.try_value(0)?, PqVariant::Int32(1));
            assert_eq!(result.try_value(1)?, PqVariant::Int32(2));
            assert_eq!(result.try_value(2)?, PqVariant::from("residual"));
            return Ok(());
        }
        let Err(error) = export_variant(&session, array) else {
            vortex_bail!("export must reject two levels of Variant shredding");
        };

        assert!(
            error
                .to_string()
                .contains("multiple levels of Variant shredding are unsupported"),
            "{error}"
        );
        Ok(())
    }

    fn arrow_variant_storage() -> StructArray {
        let mut builder = VariantArrayBuilder::new(3);
        builder.append_variant(PqVariant::from(42i8));
        builder.append_variant(PqVariant::from(true));
        builder.append_variant(PqVariant::from("vortex"));
        builder.build().into_inner()
    }

    fn arrow_variant_field(storage: &StructArray) -> Field {
        Field::new("variant", storage.data_type().clone(), false).with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )])
    }

    fn assert_struct_arrays_eq(actual: &StructArray, expected: &StructArray) {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.column_names(), expected.column_names());
        assert_eq!(actual.fields(), expected.fields());
        assert_eq!(actual.nulls(), expected.nulls());
        for (actual, expected) in actual.columns().iter().zip(expected.columns()) {
            assert_eq!(actual.to_data(), expected.to_data());
        }
    }

    fn assert_variant_scalars_eq(
        actual: &ArrayRef,
        expected: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<()> {
        assert_eq!(actual.len(), expected.len());
        let mut actual_ctx = session.create_execution_ctx();
        let mut expected_ctx = session.create_execution_ctx();
        for index in 0..actual.len() {
            assert_eq!(
                actual.execute_scalar(index, &mut actual_ctx)?,
                expected.execute_scalar(index, &mut expected_ctx)?
            );
        }
        Ok(())
    }

    #[rstest]
    fn roundtrip_parquet_variant_extension_array_from_arrow(
        session: VortexSession,
    ) -> VortexResult<()> {
        let storage = arrow_variant_storage();
        let field = arrow_variant_field(&storage);
        let imported = session
            .arrow()
            .from_arrow_array(Arc::new(storage.clone()) as ArrowArrayRef, &field)?;

        assert_eq!(imported.dtype(), &DType::Variant(Nullability::NonNullable));
        assert!(imported.as_opt::<ParquetVariant>().is_some());

        let mut ctx = session.create_execution_ctx();
        let exported = imported.execute_arrow(Some(&field), &mut ctx)?;
        let exported = exported.as_struct();

        assert_struct_arrays_eq(exported, &storage);
        Ok(())
    }

    #[rstest]
    fn test_import_non_nullable_variant_keeps_storage_under_null_row(
        session: VortexSession,
    ) -> VortexResult<()> {
        let storage = arrow_variant_storage();
        let field = arrow_variant_field(&storage);
        let arrow = StructArray::try_new(
            storage.fields().clone(),
            storage.columns().to_vec(),
            Some(NullBuffer::from(vec![true, false, true])),
        )?;

        let imported = session.arrow().from_arrow_array(Arc::new(arrow), &field)?;
        let expected = ParquetVariant::from_arrow_variant(
            &ArrowVariantArray::try_new(&storage)?,
            &session.arrow(),
        )?;
        assert_arrays_eq!(imported, expected, &mut session.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn export_canonical_variant_with_parquet_variant_core_storage(
        session: VortexSession,
    ) -> VortexResult<()> {
        let storage = arrow_variant_storage();
        let field = arrow_variant_field(&storage);
        let core_storage = session
            .arrow()
            .from_arrow_array(Arc::new(storage.clone()) as ArrowArrayRef, &field)?;
        let canonical = VariantArray::try_new(core_storage, None)?.into_array();

        let mut ctx = session.create_execution_ctx();
        let exported = canonical.execute_arrow(Some(&field), &mut ctx)?;
        let exported = exported.as_struct();

        assert_struct_arrays_eq(exported, &storage);
        Ok(())
    }

    #[rstest]
    fn export_canonical_variant_reattaches_shredded_child(
        session: VortexSession,
    ) -> VortexResult<()> {
        let rows = [
            VariantBuilder::new().with_value(10i32).finish(),
            VariantBuilder::new().with_value(20i32).finish(),
            VariantBuilder::new().with_value(30i32).finish(),
        ];
        let metadata =
            VarBinViewArray::from_iter_bin(rows.iter().map(|(metadata, _)| metadata.as_slice()))
                .into_array();
        let typed_value = buffer![10i32, 20, 30].into_array();
        let expected =
            ParquetVariant::try_new(Validity::NonNullable, metadata, None, Some(typed_value))?
                .into_array();

        let mut ctx = session.create_execution_ctx();
        let canonical = expected
            .clone()
            .execute::<VariantArray>(&mut ctx)?
            .into_array();
        let field = Field::new(
            "variant",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::BinaryView, false),
                    Field::new("value", DataType::BinaryView, false),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);

        let exported = canonical.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(exported.data_type(), field.data_type());

        let actual = session.arrow().from_arrow_array(exported, &field)?;
        assert_variant_scalars_eq(&actual, &expected, &session)
    }

    /// A Variant column read from a file arrives as one chunk per written chunk.
    #[rstest]
    fn test_export_chunked_variant(
        session: VortexSession,
        #[values(false, true)] wrap_canonical: bool,
    ) -> VortexResult<()> {
        let chunk = |values: &[i32]| -> VortexResult<ArrayRef> {
            let rows = values
                .iter()
                .map(|value| VariantBuilder::new().with_value(*value).finish())
                .collect::<Vec<_>>();
            let metadata = VarBinViewArray::from_iter_bin(rows.iter().map(|(m, _)| m.as_slice()));
            let value = VarBinViewArray::from_iter_bin(rows.iter().map(|(_, v)| v.as_slice()));
            let storage = ParquetVariant::try_new(
                Validity::NonNullable,
                metadata.into_array(),
                Some(value.into_array()),
                None,
            )?
            .into_array();
            Ok(if wrap_canonical {
                VariantArray::try_new(storage, None)?.into_array()
            } else {
                storage
            })
        };
        let array = ChunkedArray::try_new(
            [chunk(&[1, 2])?, chunk(&[3])?],
            DType::Variant(Nullability::NonNullable),
        )?
        .into_array();

        let result = export_variant(&session, array)?;

        assert_eq!(result.len(), 3);
        for (index, expected) in [1i32, 2, 3].into_iter().enumerate() {
            assert_eq!(result.value(index), PqVariant::from(expected));
        }
        Ok(())
    }

    #[rstest]
    fn roundtrip_parquet_variant_extension_array_from_vortex(
        session: VortexSession,
    ) -> VortexResult<()> {
        let rows = [
            VariantBuilder::new().with_value(42i32).finish(),
            VariantBuilder::new().with_value(true).finish(),
            VariantBuilder::new().with_value("vortex").finish(),
        ];
        let metadata =
            VarBinViewArray::from_iter_bin(rows.iter().map(|(metadata, _)| metadata.as_slice()))
                .into_array();
        let value = VarBinViewArray::from_iter_bin(rows.iter().map(|(_, value)| value.as_slice()))
            .into_array();
        let array = ParquetVariant::try_new(Validity::NonNullable, metadata, Some(value), None)?
            .into_array();
        let expected = array.clone();

        let mut ctx = session.create_execution_ctx();
        let exported = array.clone().execute_arrow(None, &mut ctx)?;

        let field = Field::new(
            "",
            exported.data_type().clone(),
            array.dtype().is_nullable(),
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);

        let actual = session
            .arrow()
            .from_arrow_array(Arc::clone(&exported), &field)?;

        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn export_fully_shredded_to_inferred_storage_unshreds_value(
        session: VortexSession,
    ) -> VortexResult<()> {
        let rows = [
            VariantBuilder::new().with_value(10i32).finish(),
            VariantBuilder::new().with_value(20i32).finish(),
            VariantBuilder::new().with_value(30i32).finish(),
        ];
        let metadata =
            VarBinViewArray::from_iter_bin(rows.iter().map(|(metadata, _)| metadata.as_slice()))
                .into_array();
        let typed_value = buffer![10i32, 20, 30].into_array();
        let expected =
            ParquetVariant::try_new(Validity::NonNullable, metadata, None, Some(typed_value))?
                .into_array();

        let mut ctx = session.create_execution_ctx();
        let exported = expected.clone().execute_arrow(None, &mut ctx)?;

        assert_eq!(
            exported.data_type(),
            &DataType::Struct(
                vec![
                    Field::new("metadata", DataType::BinaryView, false),
                    Field::new("value", DataType::BinaryView, false),
                ]
                .into()
            )
        );

        let field = Field::new("", exported.data_type().clone(), false).with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);
        let actual = session.arrow().from_arrow_array(exported, &field)?;
        assert_variant_scalars_eq(&actual, &expected, &session)
    }

    #[rstest]
    fn export_partially_shredded_to_metadata_value_preserves_typed_rows(
        session: VortexSession,
    ) -> VortexResult<()> {
        let (metadata0, value0) = VariantBuilder::new().with_value("fallback-0").finish();
        let (metadata1, _value1) = VariantBuilder::new().with_value(20i32).finish();
        let (metadata2, value2) = VariantBuilder::new().with_value("fallback-2").finish();
        let metadata = VarBinViewArray::from_iter_bin([
            metadata0.as_slice(),
            metadata1.as_slice(),
            metadata2.as_slice(),
        ])
        .into_array();
        let value = VarBinViewArray::from_iter_nullable_bin([
            Some(value0.as_slice()),
            None,
            Some(value2.as_slice()),
        ])
        .into_array();
        let typed_value = PrimitiveArray::from_option_iter([None, Some(20i32), None]).into_array();
        let expected = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata,
            Some(value),
            Some(typed_value),
        )?
        .into_array();
        let field = Field::new(
            "variant",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::BinaryView, false),
                    Field::new("value", DataType::BinaryView, true),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);

        let mut ctx = session.create_execution_ctx();
        let exported = expected.clone().execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(exported.data_type(), field.data_type());

        let actual = session.arrow().from_arrow_array(exported, &field)?;
        assert_variant_scalars_eq(&actual, &expected, &session)
    }

    #[rstest]
    fn export_partial_storage_target_rejects_data_loss(session: VortexSession) -> VortexResult<()> {
        let (metadata0, value0) = VariantBuilder::new().with_value("fallback-0").finish();
        let (metadata1, _value1) = VariantBuilder::new().with_value(20i32).finish();
        let metadata = VarBinViewArray::from_iter_bin([metadata0.as_slice(), metadata1.as_slice()])
            .into_array();
        let value =
            VarBinViewArray::from_iter_nullable_bin([Some(value0.as_slice()), None]).into_array();
        let typed_value = PrimitiveArray::from_option_iter([None, Some(20i32)]).into_array();
        let array = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata,
            Some(value),
            Some(typed_value),
        )?
        .into_array();
        let field = Field::new(
            "variant",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::BinaryView, false),
                    Field::new("typed_value", DataType::Int32, true),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);

        let mut ctx = session.create_execution_ctx();
        let err = array
            .execute_arrow(Some(&field), &mut ctx)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cannot export Parquet Variant storage without losing value child"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[rstest]
    fn roundtrip_shredded_parquet_variant_extension_array_from_vortex(
        session: VortexSession,
    ) -> VortexResult<()> {
        let rows = [
            VariantBuilder::new().with_value(10i32).finish(),
            VariantBuilder::new().with_value(20i32).finish(),
            VariantBuilder::new().with_value(30i32).finish(),
        ];
        let metadata =
            VarBinViewArray::from_iter_bin(rows.iter().map(|(metadata, _)| metadata.as_slice()))
                .into_array();

        let typed_value = buffer![10i32, 20, 30].into_array();
        let array =
            ParquetVariant::try_new(Validity::NonNullable, metadata, None, Some(typed_value))?
                .into_array();
        let expected = array.clone();

        let field = Field::new(
            "variant",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::Binary, false),
                    Field::new("typed_value", DataType::Int32, false),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);
        let mut ctx = session.create_execution_ctx();
        let exported = array.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(
            exported.data_type(),
            field.data_type(),
            "Parquet Variant export should honor the requested storage schema"
        );

        let actual = session.arrow().from_arrow_array(exported, &field)?;

        assert_variant_scalars_eq(&actual, &expected, &session)
    }

    #[rstest]
    fn export_shadowed_residual_fields(
        session: VortexSession,
        #[values(false, true)] dict_encoded: bool,
    ) -> VortexResult<()> {
        let mut conflicted = VariantBuilder::new();
        {
            let mut obj = conflicted.new_object();
            obj.insert("extra", 1i32);
            let mut inner = obj.new_object("a");
            inner.insert("x", 7i32);
            inner.insert("y", "z");
            inner.finish();
            obj.new_object("b").with_field("y", "z").finish();
            obj.finish();
        }
        let (conflict_meta, conflict_val) = conflicted.finish();

        let mut clean = VariantBuilder::new().with_field_names(["a", "b", "x"]);
        clean.new_object().with_field("extra", 2i32).finish();
        let (clean_meta, clean_val) = clean.finish();

        let flat_metadata = VarBinViewArray::from_iter_bin([
            conflict_meta.as_slice(),
            conflict_meta.as_slice(),
            clean_meta.as_slice(),
        ])
        .into_array();
        let (metadata, value) = if dict_encoded {
            let codes = buffer![0u32, 0, 1].into_array();
            let dict_meta =
                VarBinViewArray::from_iter_bin([conflict_meta.as_slice(), clean_meta.as_slice()])
                    .into_array();
            let dict_val =
                VarBinViewArray::from_iter_bin([conflict_val.as_slice(), clean_val.as_slice()])
                    .into_array();
            (
                DictArray::try_new(codes.clone(), dict_meta)?.into_array(),
                DictArray::try_new(codes, dict_val)?.into_array(),
            )
        } else {
            let flat_value = VarBinViewArray::from_iter_bin([
                conflict_val.as_slice(),
                conflict_val.as_slice(),
                clean_val.as_slice(),
            ])
            .into_array();
            (flat_metadata.clone(), flat_value)
        };
        let core = ParquetVariant::try_new(Validity::NonNullable, metadata, Some(value), None)?
            .into_array();

        let a_x = PrimitiveArray::from_option_iter([Some(99i32), None, Some(5)]);
        let bare_a = VortexStructArray::try_from_iter_with_validity(
            [("x", a_x)],
            Validity::from_iter([true, false, true]),
        )?
        .into_array();
        let b_core = ParquetVariant::try_new(
            Validity::from_iter([true, false, false]),
            flat_metadata,
            Some(VarBinViewArray::from_iter_nullable_bin([None::<&[u8]>; 3]).into_array()),
            None,
        )?
        .into_array();
        let b_x = PrimitiveArray::from_option_iter([Some(10i32), None, None]);
        let b_shredded = VortexStructArray::try_from_iter_with_validity(
            [("x", b_x)],
            Validity::from_iter([true, false, false]),
        )?
        .into_array();
        let variant_b = VariantArray::try_new(b_core, Some(b_shredded))?.into_array();
        let shredded = VortexStructArray::from_fields(&[("a", bare_a), ("b", variant_b)])?;
        let array = VariantArray::try_new(core, Some(shredded.into_array()))?.into_array();

        // Exercises the optimistic unshredded path and its fallback on conflict.
        let exported = export_variant(&session, array.clone())?;
        let field = session.arrow().to_arrow_field("variant", array.dtype())?;
        let restored = session
            .arrow()
            .from_arrow_array(Arc::new(exported.into_inner()), &field)?;
        assert_variant_scalars_eq(&restored, &array, &session)?;

        // Exercises `prepare_variant_for_export(..., resolve_shadowed = true)` via `variant_get`.
        let projected_field = Field::new(
            "variant",
            DataType::Struct(vec![Field::new("extra", DataType::Int32, true)].into()),
            true,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);
        let mut ctx = session.create_execution_ctx();
        let projected = array.execute_arrow(Some(&projected_field), &mut ctx)?;
        let extra = projected.as_struct().column(0).as_primitive::<Int32Type>();
        assert_eq!(extra.values(), &[1, 1, 2]);
        Ok(())
    }

    #[rstest]
    fn export_shredded_disjoint_constant_and_dict_fast_paths(
        session: VortexSession,
        #[values(false, true)] empty_object: bool,
    ) -> VortexResult<()> {
        let mut builder = VariantBuilder::new();
        let mut obj = builder.new_object();
        if !empty_object {
            obj.insert("extra", 7i32);
        }
        obj.finish();
        let (meta, val) = builder.finish();

        let metadata = DictArray::try_new(
            buffer![0u32, 0].into_array(),
            VarBinViewArray::from_iter_bin([meta.as_slice()]).into_array(),
        )?
        .into_array();
        let value =
            ConstantArray::new(Scalar::binary(val, Nullability::NonNullable), 2).into_array();
        let core = ParquetVariant::try_new(Validity::NonNullable, metadata, Some(value), None)?
            .into_array();
        let shredded = VortexStructArray::from_fields(&[(
            "a",
            PrimitiveArray::from_option_iter([None::<i32>, None]).into_array(),
        )])?
        .into_array();
        let array = VariantArray::try_new(core, Some(shredded))?.into_array();

        let target = Field::new(
            "variant",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::BinaryView, false),
                    Field::new("value", DataType::BinaryView, false),
                    Field::new(
                        "typed_value",
                        DataType::Struct(
                            vec![Field::new(
                                "a",
                                DataType::Struct(
                                    vec![Field::new("typed_value", DataType::Int32, true)].into(),
                                ),
                                false,
                            )]
                            .into(),
                        ),
                        false,
                    ),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            PARQUET_VARIANT_ARROW_EXTENSION_NAME.to_string(),
        )]);

        let mut ctx = session.create_execution_ctx();
        let exported = array.clone().execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &array, &session)
    }
}
