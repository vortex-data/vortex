// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::collections::BTreeMap;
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
use parquet_variant::MetadataBuilder;
use parquet_variant::ObjectBuilder;
use parquet_variant::ParentState;
use parquet_variant::ReadOnlyMetadataBuilder;
use parquet_variant::ValueBuilder;
use parquet_variant::Variant as PqVariant;
use parquet_variant::VariantBuilder;
use parquet_variant::VariantMetadata;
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
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray as VortexStructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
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
use vortex_error::VortexError;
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
use crate::array::NestedMetadataTree;
use crate::array::parquet_typed_value_from_logical_shredded_with_mode;
use crate::builder::StorageBuilder;
use crate::extract::find_object_field_conflicts;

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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrepareMode {
    /// Export to unshredded `(metadata, value)`: `unshred_variant` validates residual rows.
    ExportUnshredded,
    /// Export to shredded storage or `variant_get`: probe residual headers for shadowed fields.
    ExportShredded,
    /// Explicitly unify mixed chunk schemas, conflicting types, and shadowed residual fields.
    Unify,
}

/// Unifies the shredding of `array` into a single [`ParquetVariant`] storage array, unioning
/// compatible shredded object fields, folding conflicting types into `value`, and merging any
/// residual object fields that overlap with `typed_value`.
pub fn unify_variant_shredding(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        array.dtype().is_variant(),
        "unify_variant_shredding requires a Variant array, found {}",
        array.dtype()
    );
    let array = array.execute_until::<ParquetVariantExportable>(ctx)?;
    if array.is::<ParquetVariant>() || array.is_empty() {
        return Ok(array);
    }
    let array = if is_non_empty_chunked(&array) {
        array.execute::<VariantArray>(ctx)?.into_array()
    } else if let Some(masked) = array.as_opt::<Masked>()
        && is_non_empty_chunked(masked.child())
    {
        let child = masked
            .child()
            .clone()
            .execute::<VariantArray>(ctx)?
            .into_array();
        MaskedArray::try_new(child, masked.masked_validity(), ctx)?.into_array()
    } else {
        array
    };
    prepare_variant_for_export_with_mode(array, None, PrepareMode::Unify, ctx)
}

fn export_unshredded_storage_to_target<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    target_fields: &Fields,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let arrow_variant = to_arrow_for_unshredding(parquet_array, options, ctx)?;
    let unshredded = unshred_variant(&arrow_variant).map_err(|err| {
        let shadowed = is_shadowed_residual_error(&err);
        let err = VortexError::from(err);
        if shadowed {
            err.with_context(
                "cannot export Variant with shadowed residual fields to Arrow; call unify_variant_shredding first",
            )
        } else {
            err
        }
    })?;
    export_arrow_variant_to_target(&unshredded, target_fields)
}

fn to_arrow_for_unshredding<T: ParquetVariantArrayExt>(
    storage: &T,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowVariantArray> {
    match prune_all_null_shredded_storage(storage, ctx)? {
        Some(pruned) => pruned.as_::<ParquetVariant>().to_arrow(options, ctx),
        None => storage.to_arrow(options, ctx),
    }
}

/// Small-batch threshold for checking full validity masks when pruning all-null shredded fields
/// before Arrow export + unshredding (e.g., Top-K late-materialization point-takes).
const PRUNE_CHECK_VALIDITY_MAX_LEN: usize = 64;

/// Returns `true` when `array` is known to be all-null without decoding its data buffers.
fn is_all_null_cheap(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    if array.as_constant().is_some_and(|s| s.is_null()) {
        return Ok(true);
    }
    if !array.dtype().is_nullable() {
        return Ok(false);
    }
    if matches!(array.validity()?, Validity::AllInvalid) {
        return Ok(true);
    }
    if array.len() <= PRUNE_CHECK_VALIDITY_MAX_LEN {
        return array.all_invalid(ctx);
    }
    Ok(false)
}

/// Checks whether a struct represents a Parquet Variant shredded field container
/// (`Struct { value?, typed_value? }`).
fn is_shredded_field_struct(st: &ArrayView<'_, Struct>) -> bool {
    let names = st.names();
    !names.is_empty()
        && names.len() <= 2
        && (names.len() == 1 || names[0] != names[1])
        && names
            .iter()
            .all(|n| matches!(n.as_ref(), "value" | "typed_value"))
}

/// Only skip leaves supported by Arrow's unshredder. Arrow accepts Null
/// when constructing a Variant, but unshredding that leaf must still fail.
/// Containers can also hide unsupported children.
fn prunable_leaf(dtype: &DType) -> bool {
    match dtype {
        DType::Bool(_) | DType::Utf8(_) | DType::Binary(_) => true,
        DType::Primitive(ptype, _) => {
            ptype.is_signed_int() || matches!(ptype, PType::F32 | PType::F64)
        }
        _ => false,
    }
}

/// Recursively drops all-null shredded fields from an object `typed_value` struct when its
/// enclosing object has no non-null residual `value` column (so no shadowed-residual conflict
/// can be hidden).
fn prune_shredded_object_struct(
    array: &ArrayRef,
    parent_has_residual: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    // StorageBuilder keeps equal-schema batches as separate structs. Prune before
    // concatenation, but never concatenate different projections as one object.
    if let Some(chunks) = array.as_opt::<Chunked>() {
        let mut projected: Vec<ArrayRef> = Vec::with_capacity(chunks.nchunks());
        for chunk in chunks.iter_chunks().filter(|chunk| !chunk.is_empty()) {
            let Some(pruned) = prune_shredded_object_struct(chunk, parent_has_residual, ctx)?
            else {
                return Ok(None);
            };
            if let Some(first) = projected.first()
                && pruned.dtype() != first.dtype()
            {
                return Ok(None);
            }
            projected.push(pruned);
        }
        let Some(first) = projected.first() else {
            return Ok(None);
        };
        let dtype = first.dtype().clone();
        return Ok(Some(ChunkedArray::try_new(projected, dtype)?.into_array()));
    }
    let Some(st) = array.as_opt::<Struct>() else {
        return Ok(None);
    };
    let nfields = st.names().len();
    // Parquet shredded object names must be unique and sorted. Vortex structs
    // can still contain duplicates (first match wins), and Arrow unshreds the
    // last match. Leave such inputs untouched so pruning cannot change the winner.
    if nfields == 0 || !st.names().iter().is_sorted_by(|a, b| a < b) {
        return Ok(None);
    }

    // Verify children have shredded-field container shape (`{ value?, typed_value? }`).
    let first_field = st.unmasked_field(0);
    let Some(first_st) = first_field.as_opt::<Struct>() else {
        return Ok(None);
    };
    if !is_shredded_field_struct(&first_st) {
        return Ok(None);
    }

    let mut kept_names = Vec::with_capacity(nfields);
    let mut kept_fields = Vec::with_capacity(nfields);
    let mut changed = false;

    for i in 0..nfields {
        let name = st.names()[i].clone();
        let field = st.unmasked_field(i);
        let Some(field_st) = field.as_opt::<Struct>() else {
            kept_names.push(name);
            kept_fields.push(field.clone());
            continue;
        };
        if !is_shredded_field_struct(&field_st) {
            kept_names.push(name);
            kept_fields.push(field.clone());
            continue;
        }

        let tv = field_st
            .names()
            .iter()
            .position(|n| n.as_ref() == "typed_value")
            .map(|j| (j, field_st.unmasked_field(j)));
        let object = tv.filter(|(_, child)| child.dtype().is_struct());
        // A residual can shadow any field, and an object must keep its last field.
        // In either case only the children of a nested object can be pruned.
        if (parent_has_residual || nfields == 1) && object.is_none() {
            kept_names.push(name);
            kept_fields.push(field.clone());
            continue;
        }
        let no_residual = match field_st.names().iter().position(|n| n.as_ref() == "value") {
            Some(j) => {
                let value = field_st.unmasked_field(j);
                value.dtype().is_binary() && is_all_null_cheap(value, ctx)?
            }
            None => true,
        };
        if !parent_has_residual
            && no_residual
            && match tv {
                Some((_, child)) => prunable_leaf(child.dtype()) && is_all_null_cheap(child, ctx)?,
                None => true,
            }
        {
            changed = true;
            continue;
        }

        if let Some((tv_idx, tv)) = object
            && let Some(pruned_tv) = prune_shredded_object_struct(tv, !no_residual, ctx)?
        {
            let mut inner_fields: Vec<ArrayRef> = (0..field_st.names().len())
                .map(|j| field_st.unmasked_field(j).clone())
                .collect();
            inner_fields[tv_idx] = pruned_tv;
            let rebuilt = VortexStructArray::try_new(
                field_st.names().clone(),
                inner_fields,
                field_st.len(),
                field_st.validity()?,
            )?
            .into_array();
            kept_names.push(name);
            kept_fields.push(rebuilt);
            changed = true;
            continue;
        }

        kept_names.push(name);
        kept_fields.push(field.clone());
    }

    if !changed {
        return Ok(None);
    }

    // Retain at least one field so `parquet_variant_compute::unshred_variant` always receives a
    // non-empty object `typed_value` struct.
    if kept_fields.is_empty() {
        kept_names.push(st.names()[0].clone());
        kept_fields.push(st.unmasked_field(0).clone());
    }

    Ok(Some(
        VortexStructArray::try_new(kept_names.into(), kept_fields, st.len(), st.validity()?)?
            .into_array(),
    ))
}

fn prune_all_null_shredded_storage<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(typed_value) = parquet_array.typed_value() else {
        return Ok(None);
    };
    if !typed_value.dtype().is_struct() {
        return Ok(None);
    }
    let parent_has_residual = match parquet_array.value() {
        Some(v) => !is_all_null_cheap(v, ctx)?,
        None => false,
    };
    let Some(pruned_tv) = prune_shredded_object_struct(typed_value, parent_has_residual, ctx)?
    else {
        return Ok(None);
    };
    Ok(Some(
        ParquetVariant::try_new(
            ParquetVariantArrayExt::parquet_variant_validity(parquet_array),
            parquet_array.metadata().clone(),
            parquet_array.value().cloned(),
            Some(pruned_tv),
        )?
        .into_array(),
    ))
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

/// Merges the `typed_value` of Parquet Variant storage into its `value`, giving storage with the
/// same rows and no `typed_value`.
fn unshred_storage<T: ParquetVariantArrayExt>(
    parquet_array: &T,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let arrow_variant = to_arrow_for_unshredding(parquet_array, options, ctx)?;
    let unshredded = unshred_variant(&arrow_variant)?;
    if parquet_array.as_ref().dtype().is_nullable() {
        ParquetVariant::from_arrow_variant_nullable(&unshredded, &ctx.session().arrow())
    } else {
        ParquetVariant::from_arrow_variant(&unshredded, &ctx.session().arrow())
    }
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
pub(crate) fn prepare_variant_for_export_with_mode(
    array: ArrayRef,
    typed_value: Option<ArrayRef>,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    prepare_variant_for_export_inner(array, typed_value, None, mode, ctx)
}

fn prepare_variant_for_export_inner(
    array: ArrayRef,
    typed_value: Option<ArrayRef>,
    nested_meta: Option<&NestedMetadataTree>,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let array = array.execute_until::<ParquetVariantExportable>(ctx)?;

    if let Some(variant) = array.as_opt::<Variant>() {
        let core = variant.core_storage().clone();
        let Some(shredded) = variant.shredded() else {
            return prepare_variant_for_export_inner(core, typed_value, nested_meta, mode, ctx);
        };
        let (inner, inner_meta) =
            parquet_typed_value_from_logical_shredded_with_mode(shredded.clone(), mode, ctx)?;
        let storage =
            prepare_variant_for_export_inner(core, Some(inner), inner_meta.as_ref(), mode, ctx)?;
        return attach_typed_value(storage, typed_value, nested_meta, mode, ctx);
    }

    if array.is::<ParquetVariant>() {
        return attach_typed_value(array, typed_value, nested_meta, mode, ctx);
    }

    // Empty storage, such as the empty chunked storage of an empty canonical Variant, has no
    // chunk to take Parquet Variant children from.
    if array.is_empty() {
        return empty_variant_storage(array.dtype(), typed_value);
    }

    if is_non_empty_chunked(&array) {
        return prepare_chunked_variant_for_export(&array, typed_value, nested_meta, mode, ctx);
    }

    // `MaskedArray` children have no nulls, so the mask alone is the validity of the result.
    if let Some(masked) = array.as_opt::<Masked>() {
        let child = prepare_variant_for_export_inner(
            masked.child().clone(),
            typed_value,
            nested_meta,
            mode,
            ctx,
        )?;
        let storage = child.as_::<ParquetVariant>();

        return ParquetVariant::try_new(
            masked.masked_validity(),
            storage.metadata().clone(),
            storage.value().cloned(),
            storage.typed_value().cloned(),
        )
        .map(IntoArray::into_array);
    }

    if let Some(constant) = array.as_opt::<Constant>() {
        let scalar = constant.scalar();
        if scalar.is_null() || scalar.as_variant().is_variant_null() == Some(true) {
            return constant_null_variant_storage(scalar, array.len(), typed_value);
        }

        vortex_bail!("cannot export non-null constant Variant to Arrow");
    }

    vortex_bail!("cannot export Variant without ParquetVariant core storage")
}

/// Prepares every chunk of the `ChunkedArray` `array`, then concatenates their storage into one
/// Parquet Variant array.
fn prepare_chunked_variant_for_export(
    array: &ArrayRef,
    typed_value: Option<ArrayRef>,
    nested_meta: Option<&NestedMetadataTree>,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let chunked = array.as_::<Chunked>();

    let mut offset = 0;
    let mut chunks = Vec::with_capacity(chunked.nchunks());
    for chunk in chunked.iter_chunks() {
        let end = offset + chunk.len();
        let typed_value = typed_value
            .as_ref()
            .map(|typed_value| typed_value.slice(offset..end))
            .transpose()?;
        let chunk_meta = nested_meta
            .map(|tree| tree.slice(offset..end))
            .transpose()?;
        chunks.push(prepare_variant_for_export_inner(
            chunk.clone(),
            typed_value,
            chunk_meta.as_ref(),
            mode,
            ctx,
        )?);
        offset = end;
    }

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
    if unshred {
        vortex_ensure!(
            mode == PrepareMode::Unify,
            "cannot export chunked Variant with mixed shredding schemas to Arrow; call unify_variant_shredding first"
        );
    }

    let mut storage = StorageBuilder::new(array.dtype());
    for chunk in chunks {
        let chunk = if unshred && chunk.as_::<ParquetVariant>().typed_value().is_some() {
            unshred_storage(
                &chunk.as_::<ParquetVariant>(),
                &ArrowExportOptions::default(),
                ctx,
            )?
        } else {
            chunk
        };
        storage.append(chunk.as_::<ParquetVariant>())?;
    }
    storage.finish_storage()
}

fn attach_typed_value(
    storage: ArrayRef,
    typed_value: Option<ArrayRef>,
    nested_meta: Option<&NestedMetadataTree>,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let Some(typed_value) = typed_value else {
        return Ok(storage);
    };

    // An incompatible chunk keeps its own typed values and has all-null padding in the
    // shared shredded column. Unification folds those values into the residual before attaching.
    let storage = if storage.as_::<ParquetVariant>().typed_value().is_some() {
        vortex_ensure!(
            typed_value.all_invalid(ctx)?,
            "multiple levels of Variant shredding are unsupported during Arrow export"
        );
        vortex_ensure!(
            mode == PrepareMode::Unify,
            "cannot export Variant with conflicting chunk shredding to Arrow; call unify_variant_shredding first"
        );
        unshred_storage(
            &storage.as_::<ParquetVariant>(),
            &ArrowExportOptions::default(),
            ctx,
        )?
    } else {
        storage
    };
    let (storage, typed_value) = match nested_meta {
        Some(tree) => {
            let pv = storage.as_::<ParquetVariant>();
            let outer_active = ParquetVariantArrayExt::parquet_variant_validity(&pv)
                .execute_mask(pv.as_ref().len(), ctx)?;
            if outer_active.all_false() {
                (storage, typed_value)
            } else {
                let mut row_metadata = pv.metadata().clone();
                let aligned_typed = align_typed_value_to_row_metadata(
                    &mut row_metadata,
                    typed_value,
                    tree,
                    &outer_active,
                    ctx,
                )?;
                let updated_storage = if ArrayRef::ptr_eq(&row_metadata, pv.metadata()) {
                    storage
                } else {
                    ParquetVariant::try_new(
                        ParquetVariantArrayExt::parquet_variant_validity(&pv),
                        row_metadata,
                        pv.value().cloned(),
                        pv.typed_value().cloned(),
                    )?
                    .into_array()
                };
                (updated_storage, aligned_typed)
            }
        }
        None => (storage, typed_value),
    };
    let storage = storage.as_::<ParquetVariant>();
    let (value, typed_value) = match mode {
        PrepareMode::ExportUnshredded => (storage.value().cloned(), typed_value),
        PrepareMode::ExportShredded => {
            ensure_no_shadowed_residual_rows(&storage, &typed_value, ctx)?;
            (storage.value().cloned(), typed_value)
        }
        PrepareMode::Unify => resolve_shadowed_residual_rows(&storage, typed_value, ctx)?,
    };
    ParquetVariant::try_new(
        ParquetVariantArrayExt::parquet_variant_validity(&storage),
        storage.metadata().clone(),
        value,
        Some(typed_value),
    )
    .map(IntoArray::into_array)
}

struct LoadedRowMetadata {
    views: VarBinViewArray,
    overrides: Option<Vec<Option<Vec<u8>>>>,
}

impl LoadedRowMetadata {
    fn finish(self, original: ArrayRef) -> ArrayRef {
        let Some(overrides) = self.overrides else {
            return original;
        };
        let resolved = self.views.resolved_views();
        VarBinViewArray::from_iter_bin((0..self.views.len()).map(|row| {
            overrides[row]
                .as_deref()
                .unwrap_or_else(|| resolved.bytes(row))
        }))
        .into_array()
    }
}

/// Mutable view over the enclosing `ParquetVariant`'s row metadata column while aligning nested
/// residual `value` bytes against it. Materializes and rebuilds the metadata array only if a
/// nested value actually differs in dictionary or needs new field names appended.
struct RowMetadataEditor {
    original: ArrayRef,
    loaded: Option<LoadedRowMetadata>,
}

impl RowMetadataEditor {
    fn new(metadata: ArrayRef) -> Self {
        Self {
            original: metadata,
            loaded: None,
        }
    }

    fn has_overrides(&self) -> bool {
        self.loaded
            .as_ref()
            .is_some_and(|loaded| loaded.overrides.is_some())
    }

    fn load(&mut self, ctx: &mut ExecutionCtx) -> VortexResult<&mut LoadedRowMetadata> {
        if self.loaded.is_none() {
            let views = self.original.clone().execute::<VarBinViewArray>(ctx)?;
            self.loaded = Some(LoadedRowMetadata {
                views,
                overrides: None,
            });
        }
        Ok(self.loaded.as_mut().unwrap_or_else(|| unreachable!()))
    }

    fn finish(self) -> ArrayRef {
        match self.loaded {
            Some(loaded) => loaded.finish(self.original),
            None => self.original,
        }
    }
}

/// Re-encodes any nested residual `value` columns tracked in `tree` so their object field IDs
/// reference `row_metadata` rather than a discarded nested metadata dictionary.
fn align_typed_value_to_row_metadata(
    row_metadata: &mut ArrayRef,
    typed_value: ArrayRef,
    tree: &NestedMetadataTree,
    active: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut dst = RowMetadataEditor::new(row_metadata.clone());
    let aligned = align_node(&mut dst, typed_value, tree, active, None, None, None, ctx)?;
    *row_metadata = dst.finish();
    Ok(aligned)
}

#[expect(clippy::too_many_arguments)]
fn align_node(
    dst: &mut RowMetadataEditor,
    array: ArrayRef,
    tree: &NestedMetadataTree,
    active: &Mask,
    active_src_metadata: Option<&ArrayRef>,
    src_row_map: Option<&[Option<usize>]>,
    dst_row_map: Option<&[Option<usize>]>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if active.all_false() {
        return Ok(array);
    }

    match tree {
        NestedMetadataTree::Struct(field_trees) => {
            let struct_array = array.execute::<VortexStructArray>(ctx)?;
            let names = struct_array.names().clone();
            let len = struct_array.len();
            let validity = struct_array.validity()?;
            let child_active = active & &validity.execute_mask(len, ctx)?;
            if child_active.all_false() {
                return Ok(struct_array.into_array());
            }
            let mut fields: Vec<ArrayRef> = struct_array.iter_unmasked_fields().cloned().collect();
            for (field_idx, child_tree) in field_trees {
                let field = fields[*field_idx].clone();
                fields[*field_idx] = align_node(
                    dst,
                    field,
                    child_tree,
                    &child_active,
                    active_src_metadata,
                    src_row_map,
                    dst_row_map,
                    ctx,
                )?;
            }
            Ok(VortexStructArray::try_new(names, fields, len, validity)?.into_array())
        }
        NestedMetadataTree::List(elem_tree) => {
            let list_array = match array.as_opt::<List>() {
                Some(list) => list.into_owned(),
                None => list_from_list_view(array.execute::<ListViewArray>(ctx)?, ctx)?,
            };
            let list_len = list_array.len();
            if list_len == 0 {
                return Ok(list_array.into_array());
            }
            let list_valid = list_array.list_validity().execute_mask(list_len, ctx)?;
            let list_active = active & &list_valid;
            if list_active.all_false() {
                return Ok(list_array.into_array());
            }

            let raw_offsets = list_array
                .offsets()
                .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
                .execute::<PrimitiveArray>(ctx)?;
            let off_slice = raw_offsets.as_slice::<u64>();
            let first_off = usize::try_from(off_slice[0])?;
            let last_off = usize::try_from(off_slice[list_len])?;
            let full_elem_len = list_array.elements().len();
            vortex_ensure!(
                first_off <= last_off && last_off <= full_elem_len,
                "list offsets {first_off}..{last_off} exceed {full_elem_len} elements"
            );

            // Trim to the slice's offset span so chunked exports only process and retain elements
            // belonging to this chunk.
            let (list_array, sliced_tree) = if first_off > 0 || last_off < full_elem_len {
                (
                    list_array.reset_offsets(false, ctx)?,
                    Some(elem_tree.slice(first_off..last_off)?),
                )
            } else {
                (list_array, None)
            };
            let elem_tree = sliced_tree.as_ref().unwrap_or(elem_tree);
            let trimmed_elem_len = last_off - first_off;

            let mut elem_active_bits = vec![false; trimmed_elem_len];
            let mut elem_dst_map = vec![None; trimmed_elem_len];
            let mut elem_src_map = active_src_metadata.map(|_| vec![None; trimmed_elem_len]);
            for (row, bounds) in off_slice.windows(2).enumerate() {
                if !list_active.value(row) {
                    continue;
                }
                let start = usize::try_from(bounds[0])? - first_off;
                let end = usize::try_from(bounds[1])? - first_off;
                let dst_row = match dst_row_map {
                    Some(map) => map[row],
                    None => Some(row),
                };
                if let Some(target) = elem_dst_map.get_mut(start..end) {
                    target.fill(dst_row);
                    elem_active_bits[start..end].fill(dst_row.is_some());
                } else {
                    vortex_bail!("list offsets {start}..{end} exceed {trimmed_elem_len} elements");
                }
                if let Some(src_map_out) = &mut elem_src_map {
                    let src_row = match src_row_map {
                        Some(map) => map[row],
                        None => Some(row),
                    };
                    src_map_out[start..end].fill(src_row);
                }
            }
            let elem_active = Mask::from_iter(elem_active_bits);
            let elements = align_node(
                dst,
                list_array.elements().clone(),
                elem_tree,
                &elem_active,
                active_src_metadata,
                elem_src_map.as_deref(),
                Some(&elem_dst_map),
                ctx,
            )?;
            Ok(ListArray::try_new(
                elements,
                list_array.offsets().clone(),
                list_array.list_validity(),
                ctx,
            )?
            .into_array())
        }
        NestedMetadataTree::Wrapper {
            src_metadata,
            reencode_value,
            typed_value,
        } => {
            let (cur_src_meta, cur_src_map) = match src_metadata {
                Some(meta) => (Some(meta), None),
                None => (active_src_metadata, src_row_map),
            };
            let struct_array = array.execute::<VortexStructArray>(ctx)?;
            let names = struct_array.names().clone();
            let len = struct_array.len();
            let validity = struct_array.validity()?;
            let child_active = active & &validity.execute_mask(len, ctx)?;
            if child_active.all_false() {
                return Ok(struct_array.into_array());
            }
            let mut fields: Vec<ArrayRef> = struct_array.iter_unmasked_fields().cloned().collect();

            if *reencode_value
                && let Some(value_idx) = names.find("value")
                && let Some(src_meta) = cur_src_meta
            {
                let value = fields[value_idx].clone();
                fields[value_idx] = reencode_value_column(
                    dst,
                    src_meta,
                    value,
                    &child_active,
                    cur_src_map,
                    dst_row_map,
                    ctx,
                )?;
            }

            if let Some(typed_tree) = typed_value
                && let Some(typed_idx) = names.find("typed_value")
            {
                let typed = fields[typed_idx].clone();
                fields[typed_idx] = align_node(
                    dst,
                    typed,
                    typed_tree,
                    &child_active,
                    cur_src_meta,
                    cur_src_map,
                    dst_row_map,
                    ctx,
                )?;
            }

            Ok(VortexStructArray::try_new(names, fields, len, validity)?.into_array())
        }
    }
}

fn reencode_value_column(
    dst: &mut RowMetadataEditor,
    src_metadata: &ArrayRef,
    value: ArrayRef,
    active: &Mask,
    src_row_map: Option<&[Option<usize>]>,
    dst_row_map: Option<&[Option<usize>]>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if src_row_map.is_none()
        && dst_row_map.is_none()
        && !dst.has_overrides()
        && ArrayRef::ptr_eq(src_metadata, &dst.original)
    {
        return Ok(value);
    }

    let len = value.len();
    let value_valid = value.validity()?.execute_mask(len, ctx)?;
    let active_rows = &value_valid & active;
    if active_rows.all_false() {
        return Ok(value);
    }

    let src_meta_varbin = src_metadata.clone().execute::<VarBinViewArray>(ctx)?;
    let src_meta_views = src_meta_varbin.resolved_views();
    let value_varbin = value.clone().execute::<VarBinViewArray>(ctx)?;
    let value_views = value_varbin.resolved_views();
    let LoadedRowMetadata {
        views: dst_views_arr,
        overrides: dst_overrides,
    } = dst.load(ctx)?;
    let dst_len = dst_views_arr.len();
    let dst_meta_views = dst_views_arr.resolved_views();

    let mut replacements: Vec<(usize, Vec<u8>)> = Vec::new();
    for row in active_rows.to_bit_buffer().set_indices() {
        let dst_row = match dst_row_map {
            Some(map) => match map[row] {
                Some(idx) => idx,
                None => continue,
            },
            None => row,
        };
        let src_row = match src_row_map {
            Some(map) => match map[row] {
                Some(idx) => idx,
                None => continue,
            },
            None => row,
        };
        let src_meta_bytes = src_meta_views.bytes(src_row);
        let dst_meta_bytes = dst_overrides
            .as_ref()
            .and_then(|overrides| overrides[dst_row].as_deref())
            .unwrap_or_else(|| dst_meta_views.bytes(dst_row));
        if src_meta_bytes == dst_meta_bytes {
            continue;
        }

        let (new_val, new_dst_meta) =
            reencode_variant_bytes(src_meta_bytes, value_views.bytes(row), dst_meta_bytes)?;
        if let Some(updated_meta) = new_dst_meta {
            let overrides = dst_overrides.get_or_insert_with(|| vec![None; dst_len]);
            overrides[dst_row] = Some(updated_meta);
        }
        replacements.push((row, new_val));
    }

    if replacements.is_empty() {
        return Ok(value);
    }

    let mut rep_iter = replacements.iter().peekable();
    Ok(VarBinViewArray::from_iter(
        (0..len).map(|row| {
            if let Some((_, bytes)) = rep_iter.next_if(|(idx, _)| *idx == row) {
                Some(bytes.as_slice())
            } else {
                value_valid.value(row).then(|| value_views.bytes(row))
            }
        }),
        value.dtype().clone(),
    )
    .into_array())
}

/// Extends an existing Parquet Variant metadata dictionary by appending missing field names
/// without deduplicating or renumbering any existing entries (including duplicates permitted in
/// unsorted Variant dictionaries).
#[derive(Debug)]
struct PreservingMetadataBuilder<'a> {
    entries: Vec<Cow<'a, str>>,
    lookup: BTreeMap<Cow<'a, str>, u32>,
    buffer: Vec<u8>,
}

impl<'a> PreservingMetadataBuilder<'a> {
    fn from_existing(metadata: &VariantMetadata<'a>) -> VortexResult<Self> {
        let mut entries = Vec::with_capacity(metadata.len());
        let mut lookup = BTreeMap::new();
        for (idx, name) in metadata.iter().enumerate() {
            let id = u32::try_from(idx)?;
            let cow = Cow::Borrowed(name);
            lookup.entry(cow.clone()).or_insert(id);
            entries.push(cow);
        }
        Ok(Self {
            entries,
            lookup,
            buffer: Vec::new(),
        })
    }

    fn into_inner(self) -> Vec<u8> {
        self.buffer
    }
}

impl MetadataBuilder for PreservingMetadataBuilder<'_> {
    fn try_upsert_field_name(&mut self, field_name: &str) -> Result<u32, ArrowError> {
        if let Some(&id) = self.lookup.get(field_name) {
            return Ok(id);
        }
        let id = u32::try_from(self.entries.len()).map_err(|_| {
            ArrowError::InvalidArgumentError("Variant metadata dictionary exceeds u32::MAX".into())
        })?;
        let owned: Cow<'_, str> = Cow::Owned(field_name.to_owned());
        self.lookup.insert(owned.clone(), id);
        self.entries.push(owned);
        Ok(id)
    }

    fn field_name(&self, field_id: usize) -> &str {
        self.entries[field_id].as_ref()
    }

    fn num_field_names(&self) -> usize {
        self.entries.len()
    }

    fn truncate_field_names(&mut self, new_size: usize) {
        for removed in self.entries.drain(new_size..) {
            if self
                .lookup
                .get(&removed)
                .is_some_and(|&id| id as usize >= new_size)
            {
                self.lookup.remove(&removed);
            }
        }
    }

    fn finish(&mut self) -> usize {
        const VARIANT_SPEC_VERSION: u8 = 1;
        let write_le = |buf: &mut Vec<u8>, val: usize, nbytes: u8| {
            let bytes = val.to_le_bytes();
            buf.extend_from_slice(&bytes[..usize::from(nbytes)]);
        };

        let nkeys = self.entries.len();
        let total_dict_size: usize = self.entries.iter().map(|s| s.len()).sum();
        let max_offset = total_dict_size.max(nkeys);
        let offset_size: u8 = if max_offset <= usize::from(u8::MAX) {
            1
        } else if max_offset <= usize::from(u16::MAX) {
            2
        } else if max_offset <= 0x00FF_FFFF {
            3
        } else {
            4
        };
        let is_sorted = nkeys == 1
            || (nkeys > 1
                && self
                    .entries
                    .windows(2)
                    .all(|w| w[0].as_ref() < w[1].as_ref()));

        self.buffer.clear();
        self.buffer
            .reserve(1 + (nkeys + 2) * usize::from(offset_size) + total_dict_size);
        self.buffer
            .push(VARIANT_SPEC_VERSION | (u8::from(is_sorted) << 4) | ((offset_size - 1) << 6));
        write_le(&mut self.buffer, nkeys, offset_size);

        let mut offset = 0usize;
        for entry in &self.entries {
            write_le(&mut self.buffer, offset, offset_size);
            offset += entry.len();
        }
        write_le(&mut self.buffer, offset, offset_size);
        for entry in &self.entries {
            self.buffer.extend_from_slice(entry.as_bytes());
        }
        self.buffer.len()
    }
}

fn reencode_variant_bytes(
    src_meta_bytes: &[u8],
    src_val_bytes: &[u8],
    dst_meta_bytes: &[u8],
) -> VortexResult<(Vec<u8>, Option<Vec<u8>>)> {
    let variant = PqVariant::try_new(src_meta_bytes, src_val_bytes)?;
    let dst_meta = VariantMetadata::try_new(dst_meta_bytes)?;
    let mut ro_meta = ReadOnlyMetadataBuilder::new(&dst_meta);
    let mut value_builder = ValueBuilder::new();
    if ValueBuilder::try_append_variant(
        ParentState::variant(&mut value_builder, &mut ro_meta),
        variant.clone(),
    )
    .is_ok()
    {
        return Ok((value_builder.into_inner(), None));
    }

    // Append missing field names onto the existing dictionary without deduplicating or renumbering
    // existing entries so all existing field IDs remain valid for the root and sibling residuals.
    let mut preserving_meta = PreservingMetadataBuilder::from_existing(&dst_meta)?;
    let mut value_builder = ValueBuilder::new();
    ValueBuilder::try_append_variant(
        ParentState::variant(&mut value_builder, &mut preserving_meta),
        variant,
    )?;
    preserving_meta.finish();
    Ok((
        value_builder.into_inner(),
        Some(preserving_meta.into_inner()),
    ))
}

fn ensure_no_shadowed_residual_rows(
    storage: &ArrayView<'_, ParquetVariant>,
    typed_value: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if let Some((_, _, _, _, conflict_rows)) =
        shadowed_residual_conflicts(storage, typed_value, ctx)?
    {
        vortex_ensure!(
            conflict_rows.is_empty(),
            "cannot export Variant with shadowed residual fields to Arrow; call unify_variant_shredding first"
        );
    }
    Ok(())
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
    let Some((shredded_fields, residual_valid, residual, row_metadata, conflict_rows)) =
        shadowed_residual_conflicts(storage, &typed_value, ctx)?
    else {
        return Ok((Some(value), typed_value));
    };
    if conflict_rows.is_empty() {
        return Ok((Some(residual.into_array()), typed_value));
    }

    let len = value.len();
    let residual_views = residual.resolved_views();
    let metadata_views = row_metadata.resolved_views();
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

#[expect(clippy::type_complexity)]
fn shadowed_residual_conflicts(
    storage: &ArrayView<'_, ParquetVariant>,
    typed_value: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<
    Option<(
        StructFields,
        Mask,
        VarBinViewArray,
        VarBinViewArray,
        Vec<usize>,
    )>,
> {
    let Some(value) = storage.value() else {
        return Ok(None);
    };
    let DType::Struct(shredded_fields, _) = typed_value.dtype().clone() else {
        return Ok(None);
    };
    if shredded_fields.nfields() == 0 {
        return Ok(None);
    }

    let len = value.len();
    let residual_valid = value.validity()?.execute_mask(len, ctx)?;
    if residual_valid.all_false() {
        return Ok(None);
    }
    let object_valid = typed_value.validity()?.execute_mask(len, ctx)?;
    let outer_valid =
        ParquetVariantArrayExt::parquet_variant_validity(storage).execute_mask(len, ctx)?;
    let active = &(&residual_valid & &object_valid) & &outer_valid;
    if active.all_false() {
        return Ok(None);
    }

    let residual = value.clone().execute::<VarBinViewArray>(ctx)?;
    let row_metadata = storage.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let conflict_rows = {
        let residual_views = residual.resolved_views();
        let metadata_views = row_metadata.resolved_views();
        find_object_field_conflicts(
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
        )?
    };
    Ok(Some((
        shredded_fields,
        residual_valid,
        residual,
        row_metadata,
        conflict_rows,
    )))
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
            let mode = if request_has_value && !request_has_typed_value {
                PrepareMode::ExportUnshredded
            } else {
                PrepareMode::ExportShredded
            };
            let parquet_array = prepare_variant_for_export_with_mode(array, None, mode, ctx)?;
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

        let parquet_array =
            prepare_variant_for_export_with_mode(array, None, PrepareMode::ExportShredded, ctx)?;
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
    use arrow_array::StringArray;
    use arrow_array::StructArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_buffer::NullBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
    use parquet_variant::Variant as PqVariant;
    use parquet_variant::VariantBuilder;
    use parquet_variant::VariantMetadata;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::VariantArrayBuilder;
    use parquet_variant_compute::json_to_variant;
    use parquet_variant_compute::shred_variant;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Struct;
    use vortex_array::arrays::StructArray as VortexStructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::Variant;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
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
    use vortex_functions::variant_pack::VariantPack;
    use vortex_session::VortexSession;

    use super::PARQUET_VARIANT_ARROW_EXTENSION_NAME;
    use super::prune_all_null_shredded_storage;
    use super::unify_variant_shredding;
    use crate::ParquetVariant;
    use crate::ParquetVariantArraySlotsExt;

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

    /// A partially shredded field read from a file is a lazy pack of its stored columns. It must
    /// export as a `{value, typed_value}` field, as the canonical Variant does, and not as a
    /// typed leaf of Variant storage.
    #[rstest]
    fn test_export_lazy_nested_residual(session: VortexSession) -> VortexResult<()> {
        let core =
            ConstantArray::new(Scalar::null(DType::Variant(Nullability::Nullable)), 2).into_array();
        let nested = shredded_with_nested_residual()?;
        let nested = nested.as_::<Struct>();
        let a = nested.unmasked_field_by_name("a")?.as_::<Variant>();
        let a_shredded = VortexStructArray::try_new(
            FieldNames::from_iter(["y"]),
            vec![PrimitiveArray::from_option_iter([Some(5i32), None]).into_array()],
            2,
            Validity::NonNullable,
        )?
        .into_array();

        let shredded = |a: ArrayRef| -> VortexResult<ArrayRef> {
            Ok(VortexStructArray::try_new(
                FieldNames::from_iter(["a"]),
                vec![a],
                2,
                Validity::NonNullable,
            )?
            .into_array())
        };
        let canonical = VariantArray::try_new(a.core_storage().clone(), Some(a_shredded.clone()))?;
        let lazy = VariantPack::try_new(a.core_storage().clone(), a_shredded, false)?;
        let expected =
            VariantArray::try_new(core.clone(), Some(shredded(canonical.into_array())?))?;
        let actual = VariantArray::try_new(core, Some(shredded(lazy.into_array())?))?;

        let expected = export_variant(&session, expected.into_array())?;
        let actual = export_variant(&session, actual.into_array())?;

        assert_struct_arrays_eq(actual.inner(), expected.inner());
        Ok(())
    }

    /// A shredded list read from a file is a list view. Its elements must export as
    /// `{value, typed_value}` fields, as those of a list do.
    #[rstest]
    fn test_export_list_view_shredding(session: VortexSession) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let list = ListArray::try_new(
            PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
            PrimitiveArray::from_iter([0u32, 2, 3]).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let list_view = list
            .clone()
            .execute::<ListViewArray>(&mut ctx)?
            .into_array();

        let expected = VariantArray::try_new(variant_null_core(2), Some(list))?;
        let actual = VariantArray::try_new(variant_null_core(2), Some(list_view))?;

        let expected = export_variant(&session, expected.into_array())?;
        let actual = export_variant(&session, actual.into_array())?;

        assert_struct_arrays_eq(actual.inner(), expected.inner());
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
            let Err(err) = export_variant(&session, array.clone()) else {
                vortex_bail!("export must reject conflicting shredding without unification");
            };
            assert!(err.to_string().contains("unify_variant_shredding"), "{err}");

            let unified = unify_variant_shredding(array, &mut ctx)?;
            let result = export_variant(&session, unified)?;
            assert_eq!(result.try_value(0)?, PqVariant::Int32(1));
            assert_eq!(result.try_value(1)?, PqVariant::Int32(2));
            assert_eq!(result.try_value(2)?, PqVariant::from("residual"));
            return Ok(());
        }
        let Err(error) = export_variant(&session, array.clone()) else {
            vortex_bail!("export must reject two levels of Variant shredding");
        };
        assert!(
            error
                .to_string()
                .contains("multiple levels of Variant shredding are unsupported"),
            "{error}"
        );
        assert!(unify_variant_shredding(array, &mut ctx).is_err());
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

    /// Each residual `{extra: 1, a: {x: 7, y: "z"}, b: {y: "z"}}` repeats the shredded fields `a`
    /// (a bare object, merged field by field) and `b` (a nested Variant, replaced as a whole).
    /// Row 0 has typed values. Row 1 has none, so its residual fields stay.
    #[rstest]
    fn unify_and_export_shadowed_residual_fields(session: VortexSession) -> VortexResult<()> {
        let mut builder = VariantBuilder::new();
        let mut obj = builder.new_object();
        obj.insert("extra", 1i32);
        obj.new_object("a")
            .with_field("x", 7i32)
            .with_field("y", "z")
            .finish();
        obj.new_object("b").with_field("y", "z").finish();
        obj.finish();
        let (meta, val) = builder.finish();

        let metadata = VarBinViewArray::from_iter_bin([meta.as_slice(); 2]).into_array();
        let value = VarBinViewArray::from_iter_bin([val.as_slice(); 2]).into_array();
        let core =
            ParquetVariant::try_new(Validity::NonNullable, metadata.clone(), Some(value), None)?
                .into_array();

        let typed_rows = Validity::from_iter([true, false]);
        let a = VortexStructArray::try_from_iter_with_validity(
            [("x", PrimitiveArray::from_option_iter([Some(99i32), None]))],
            typed_rows.clone(),
        )?
        .into_array();
        let b_core = ParquetVariant::try_new(
            typed_rows.clone(),
            metadata,
            Some(VarBinViewArray::from_iter_nullable_bin([None::<&[u8]>; 2]).into_array()),
            None,
        )?
        .into_array();
        let b_shredded = VortexStructArray::try_from_iter_with_validity(
            [("x", PrimitiveArray::from_option_iter([Some(10i32), None]))],
            typed_rows,
        )?
        .into_array();
        let b = VariantArray::try_new(b_core, Some(b_shredded))?.into_array();
        let shredded = VortexStructArray::from_fields(&[("a", a), ("b", b)])?.into_array();
        let array = VariantArray::try_new(core, Some(shredded))?.into_array();

        let field = session.arrow().to_arrow_field("variant", array.dtype())?;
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

        for target in [&field, &projected_field] {
            let err = array
                .clone()
                .execute_arrow(Some(target), &mut ctx)
                .unwrap_err();
            assert!(err.to_string().contains("unify_variant_shredding"), "{err}");
        }

        let unified = unify_variant_shredding(array.clone(), &mut ctx)?;
        let exported = unified.clone().execute_arrow(Some(&field), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &field)?;
        assert_variant_scalars_eq(&restored, &array, &session)?;

        let projected = unified.execute_arrow(Some(&projected_field), &mut ctx)?;
        let extra = projected.as_struct().column(0).as_primitive::<Int32Type>();
        assert_eq!(extra.values(), &[1, 1]);
        Ok(())
    }

    #[rstest]
    fn duplicate_wrapper_names_do_not_hide_the_first_value(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let a = VortexStructArray::try_new(
            FieldNames::from(["typed_value", "typed_value"]),
            vec![
                PrimitiveArray::from_option_iter([Some(7i32)]).into_array(),
                PrimitiveArray::from_option_iter([None::<i32>]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )?;
        let b =
            VortexStructArray::try_from_iter([("typed_value", PrimitiveArray::from_iter([1i32]))])?;
        let object = VortexStructArray::try_from_iter([("a", a), ("b", b)])?.into_array();
        assert!(super::prune_shredded_object_struct(&object, false, &mut ctx)?.is_none());
        Ok(())
    }

    fn two_field_storage(second_name: &str, second_value: ArrayRef) -> VortexResult<ArrayRef> {
        let (metadata, _) = VariantBuilder::new()
            .with_field_names(["a", "b"])
            .with_value(PqVariant::Null)
            .finish();
        let a = VortexStructArray::try_from_iter([(
            "typed_value",
            PrimitiveArray::from_option_iter([Some(7i32)]),
        )])?;
        let second = VortexStructArray::try_from_iter([("typed_value", second_value)])?;
        let object = VortexStructArray::try_new(
            FieldNames::from(["a", second_name]),
            vec![a.into_array(), second.into_array()],
            1,
            Validity::AllValid,
        )?;
        Ok(ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([metadata]).into_array(),
            None,
            Some(object.into_array()),
        )?
        .into_array())
    }

    #[rstest]
    fn export_preserves_last_duplicate_object_field(session: VortexSession) -> VortexResult<()> {
        let array = two_field_storage(
            "a",
            PrimitiveArray::from_option_iter([None::<i32>]).into_array(),
        )?;
        let exported = export_variant(&session, array)?;
        assert!(matches!(exported.try_value(0)?, PqVariant::Object(object) if object.is_empty()));
        Ok(())
    }

    #[rstest]
    #[case::unsigned(PrimitiveArray::from_option_iter([None::<u32>]).into_array(), "Illegal shredded value type: UInt32")]
    #[case::null(NullArray::new(1).into_array(), "Unshredding not yet supported for type: Null")]
    fn export_rejects_unsupported_all_null_field(
        session: VortexSession,
        #[case] field: ArrayRef,
        #[case] message: &str,
    ) -> VortexResult<()> {
        let array = two_field_storage("b", field)?;
        let err = export_variant(&session, array).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
        Ok(())
    }

    #[rstest]
    fn skips_equal_width_projections_with_different_names(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let schema = DataType::Struct(
            ["a", "b", "c"]
                .map(|name| Field::new(name, DataType::Utf8, true))
                .to_vec()
                .into(),
        );
        let chunk = |row: &str| -> VortexResult<ArrayRef> {
            let json = Arc::new(StringArray::from(vec![Some(row)])) as ArrowArrayRef;
            let shredded = shred_variant(&json_to_variant(&json)?, &schema)?;
            ParquetVariant::from_arrow_variant(&shredded, &session.arrow())
        };
        let a = chunk(r#"{"a":"first"}"#)?;
        let b = chunk(r#"{"b":"second"}"#)?;
        let mut builder = super::StorageBuilder::new(a.dtype());
        for (chunk, expected) in [(&a, "a"), (&b, "b")] {
            let storage = chunk.as_::<ParquetVariant>();
            let projected = prune_all_null_shredded_storage(&storage, &mut ctx)?.unwrap();
            let typed = projected.as_::<ParquetVariant>().typed_value().unwrap();
            assert_eq!(
                typed.dtype().as_struct_fields().names(),
                &FieldNames::from([expected])
            );
            builder.append(storage)?;
        }
        let combined = builder.finish_storage()?;
        let storage = combined.as_::<ParquetVariant>();
        assert!(storage.typed_value().unwrap().is::<super::Chunked>());
        assert!(prune_all_null_shredded_storage(&storage, &mut ctx)?.is_none());
        Ok(())
    }

    #[rstest]
    fn prunes_matching_sparse_chunks_together(session: VortexSession) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let json = Arc::new(StringArray::from(vec![Some(r#"{"a":"keep"}"#)])) as ArrowArrayRef;
        let schema = DataType::Struct(
            vec![
                Field::new("a", DataType::Utf8, true),
                Field::new("b", DataType::Int64, true),
            ]
            .into(),
        );
        let shredded = shred_variant(&json_to_variant(&json)?, &schema)?;
        let chunk = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;
        let mut builder = super::StorageBuilder::new(chunk.dtype());
        builder.append(chunk.as_::<ParquetVariant>())?;
        builder.append(chunk.as_::<ParquetVariant>())?;
        let combined = builder.finish_storage()?;
        let storage = combined.as_::<ParquetVariant>();
        assert!(storage.typed_value().unwrap().is::<super::Chunked>());
        let pruned = prune_all_null_shredded_storage(&storage, &mut ctx)?.unwrap();
        let typed = pruned.as_::<ParquetVariant>().typed_value().unwrap();
        assert_eq!(
            typed.dtype().as_struct_fields().names(),
            &FieldNames::from(["a"])
        );
        let target = session.arrow().to_arrow_field("v", combined.dtype())?;
        let exported = combined.clone().execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &combined, &session)?;
        Ok(())
    }

    #[rstest]
    fn prunes_children_of_a_sole_populated_object(session: VortexSession) -> VortexResult<()> {
        let json =
            Arc::new(StringArray::from(vec![Some(r#"{"event":{"a":"one"}}"#)])) as ArrowArrayRef;
        let nested = DataType::Struct(
            vec![
                Field::new("a", DataType::Utf8, true),
                Field::new("b", DataType::Utf8, true),
            ]
            .into(),
        );
        let schema = DataType::Struct(vec![Field::new("event", nested, true)].into());
        let shredded = shred_variant(&json_to_variant(&json)?, &schema)?;
        let arr = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;
        let mut ctx = session.create_execution_ctx();
        let pruned =
            prune_all_null_shredded_storage(&arr.as_::<ParquetVariant>(), &mut ctx)?.unwrap();
        let event = pruned
            .as_::<ParquetVariant>()
            .typed_value()
            .unwrap()
            .as_::<Struct>()
            .unmasked_field_by_name("event")?
            .as_::<Struct>()
            .unmasked_field_by_name("typed_value")?
            .clone();
        assert_eq!(
            event.dtype().as_struct_fields().names(),
            &FieldNames::from(["a"])
        );
        assert_variant_scalars_eq(&arr, &pruned, &session)?;
        Ok(())
    }

    #[rstest]
    fn prune_all_null_shredded_fields_preserves_unshredded_export(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();

        // Build a shredded ParquetVariant where only 1 of 4 shredded fields is populated on the
        // taken rows (mirroring sparse Top-K point-takes over wide shredded Variant columns).
        let json = Arc::new(StringArray::from(vec![
            Some(r#"{"a":"keep","b":null}"#),
            Some(r#"{"a":"two"}"#),
        ])) as ArrowArrayRef;
        let variant = json_to_variant(&json)?;
        let schema = DataType::Struct(
            vec![
                Field::new("a", DataType::Utf8, true),
                Field::new("b", DataType::Utf8, true),
                Field::new("c", DataType::Int64, true),
                Field::new("d", DataType::Boolean, true),
            ]
            .into(),
        );
        let shredded = shred_variant(&variant, &schema)?;
        let vortex_arr = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;
        let pv = vortex_arr.as_::<ParquetVariant>();

        let pruned = prune_all_null_shredded_storage(&pv, &mut ctx)?
            .expect("expected all-null shredded fields to be pruned");
        let pruned_tv = pruned
            .as_::<ParquetVariant>()
            .typed_value()
            .expect("typed_value present")
            .as_::<Struct>();
        // `b` is explicit JSON null (in `value`), while `c` and `d` are absent (all-null) and pruned.
        assert_eq!(pruned_tv.names().len(), 2);

        let target = session.arrow().to_arrow_field("v", vortex_arr.dtype())?;
        let exported = vortex_arr.clone().execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &vortex_arr, &session)?;
        Ok(())
    }

    #[rstest]
    fn unify_reencodes_nested_residual_against_root_metadata(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        // Root dictionary has ["", "\0"] (ID 0 = "", ID 1 = "\0"), while the completely shredded
        // nested field "" receives a synthetic constant dictionary ["\0"] (ID 0 = "\0").
        // Unifying chunk 0 with unshredded null chunks unshreds the nested field against its
        // synthetic dictionary, so export must re-encode its residual bytes against the root dict.
        let json =
            Arc::new(StringArray::from(vec![Some("{\"\":{\"\\u0000\":\"\"}}")])) as ArrowArrayRef;
        let inner = DataType::Struct(vec![Field::new("\0", DataType::Utf8, true)].into());
        let schema = DataType::Struct(vec![Field::new("", inner, true)].into());
        let shredded = shred_variant(&json_to_variant(&json)?, &schema)?;
        let chunk0 = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;

        let null_variant =
            ConstantArray::new(Scalar::variant(Scalar::null(DType::Null)), 1).into_array();
        let chunked = ChunkedArray::try_new(
            vec![chunk0, null_variant.clone(), null_variant],
            DType::Variant(Nullability::NonNullable),
        )?
        .into_array();

        let unified = unify_variant_shredding(chunked.clone(), &mut ctx)?;
        assert_variant_scalars_eq(&unified, &chunked, &session)?;

        let target = session.arrow().to_arrow_field("v", unified.dtype())?;
        let exported = unified.execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &chunked, &session)?;
        Ok(())
    }

    #[rstest]
    fn unify_reencodes_list_element_nested_residual_against_root_metadata(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        // Root dicts assign "z" ID 2 in row 0 (["a", "items", "z"]) and ID 3 in row 1
        // (["a", "items", "y", "z"]), whereas the shredded list elements' synthetic dict assigns
        // "z" ID 0 or 1. Unifying with an unshredded null chunk unshreds the list elements and
        // requires remapping each element's field IDs to its enclosing row's dictionary.
        let json = Arc::new(StringArray::from(vec![
            Some(r#"{"a":1,"items":[{"z":"v"}]}"#),
            Some(r#"{"a":2,"items":[{"y":"w","z":"x"}]}"#),
        ])) as ArrowArrayRef;
        let elem_schema = DataType::Struct(
            vec![
                Field::new("y", DataType::Utf8, true),
                Field::new("z", DataType::Utf8, true),
            ]
            .into(),
        );
        let schema = DataType::Struct(
            vec![
                Field::new("a", DataType::Int64, true),
                Field::new(
                    "items",
                    DataType::List(Arc::new(Field::new("item", elem_schema, true))),
                    true,
                ),
            ]
            .into(),
        );
        let shredded = shred_variant(&json_to_variant(&json)?, &schema)?;
        let chunk0 = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;

        let null_variant =
            ConstantArray::new(Scalar::variant(Scalar::null(DType::Null)), 1).into_array();
        let chunked = ChunkedArray::try_new(
            vec![chunk0, null_variant],
            DType::Variant(Nullability::NonNullable),
        )?
        .into_array();

        let unified = unify_variant_shredding(chunked.clone(), &mut ctx)?;
        assert_variant_scalars_eq(&unified, &chunked, &session)?;

        let target = session.arrow().to_arrow_field("v", unified.dtype())?;
        let exported = unified.execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &chunked, &session)?;
        Ok(())
    }

    #[test]
    fn reencode_preserves_duplicate_entries_in_unsorted_metadata() -> VortexResult<()> {
        // Construct an unsorted metadata dictionary with duplicate entry: ["a", "a", "b"].
        // ID 0 = "a", ID 1 = "a", ID 2 = "b".
        // Header: version=1, is_sorted=0, offset_size=1 => 0x01; dict_size=3; offsets=[0,1,2,3].
        let dst_meta_bytes: Vec<u8> = vec![0x01, 3, 0, 1, 2, 3, b'a', b'a', b'b'];
        let dst_meta = VariantMetadata::try_new(&dst_meta_bytes)?;
        assert_eq!(dst_meta.get(2)?, "b");

        // Encode nested residual {"c": 1} with its own dictionary ["c"].
        let mut src_builder = VariantBuilder::new();
        let mut obj = src_builder.new_object();
        obj.insert("c", 1i64);
        obj.finish();
        let (src_meta_bytes, src_val_bytes) = src_builder.finish();

        let (reencoded_val, updated_meta) =
            super::reencode_variant_bytes(&src_meta_bytes, &src_val_bytes, &dst_meta_bytes)?;
        let updated_meta_bytes = updated_meta.expect("expected metadata to be extended with 'c'");
        let updated_meta = VariantMetadata::try_new(&updated_meta_bytes)?;

        // Existing ID 2 must still resolve to "b", and "c" must be appended at ID 3.
        assert_eq!(updated_meta.get(0)?, "a");
        assert_eq!(updated_meta.get(1)?, "a");
        assert_eq!(updated_meta.get(2)?, "b");
        assert_eq!(updated_meta.get(3)?, "c");

        let decoded = PqVariant::try_new(&updated_meta_bytes, &reencoded_val)?;
        assert_eq!(decoded.get_object_field("c"), Some(PqVariant::Int64(1)));
        Ok(())
    }

    #[rstest]
    fn export_skips_hidden_nested_residual_under_null_outer_row(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let mut valid_builder = VariantBuilder::new();
        let mut obj = valid_builder.new_object();
        obj.insert("a", 1i64);
        obj.finish();
        let (valid_meta, valid_val) = valid_builder.finish();

        let mut nested_builder = VariantBuilder::new();
        let mut nobj = nested_builder.new_object();
        nobj.insert("z", "hidden");
        nobj.finish();
        let (nested_meta, nested_val) = nested_builder.finish();

        // Row 0 is valid with valid metadata; row 1 is outer-null with invalid empty placeholder
        // metadata, while the nested field physically holds a residual in a different dictionary.
        let core = ParquetVariant::try_new(
            Validity::from_iter([true, false]),
            VarBinViewArray::from_iter_bin([valid_meta.as_slice(), &[]]).into_array(),
            Some(VarBinViewArray::from_iter_bin([valid_val.as_slice(), &[]]).into_array()),
            None,
        )?
        .into_array();
        let nested_core = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([nested_meta.as_slice(), nested_meta.as_slice()])
                .into_array(),
            Some(
                VarBinViewArray::from_iter_bin([nested_val.as_slice(), nested_val.as_slice()])
                    .into_array(),
            ),
            None,
        )?
        .into_array();
        let nested_variant = VariantArray::try_new(nested_core, None)?.into_array();
        let shredded = VortexStructArray::try_new(
            FieldNames::from(["nested"]),
            vec![nested_variant],
            2,
            Validity::from_iter([false, true]),
        )?
        .into_array();
        let variant = VariantArray::try_new(core, Some(shredded))?.into_array();

        let target = session.arrow().to_arrow_field("v", variant.dtype())?;
        let exported = variant.execute_arrow(Some(&target), &mut ctx)?;
        assert_eq!(exported.len(), 2);
        assert!(exported.is_null(1));
        Ok(())
    }

    #[rstest]
    fn chunked_list_with_non_nullable_nested_residual_exports_cleanly(
        session: VortexSession,
    ) -> VortexResult<()> {
        let mut ctx = session.create_execution_ctx();
        let build_meta = |keys: &[&str]| {
            let mut b = VariantBuilder::new().with_field_names(keys.iter().copied());
            b.append_value(PqVariant::Null);
            b.finish()
        };
        let (root_meta0, _) = build_meta(&["a", "z"]);
        let (root_meta1, _) = build_meta(&["b", "c", "z"]);

        let mut elem_builder = VariantBuilder::new();
        let mut obj = elem_builder.new_object();
        obj.insert("z", "val");
        obj.finish();
        let (elem_meta, elem_val) = elem_builder.finish();

        // Two chunks in the core force `prepare_chunked_variant_for_export` to slice the shared
        // shredded list, whose nested Variant has a non-nullable binary `value` column.
        let core_chunk0 = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([root_meta0.as_slice()]).into_array(),
            Some(
                ConstantArray::new(Scalar::null(DType::Binary(Nullability::Nullable)), 1)
                    .into_array(),
            ),
            None,
        )?
        .into_array();
        let core_chunk1 = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([root_meta1.as_slice()]).into_array(),
            Some(
                ConstantArray::new(Scalar::null(DType::Binary(Nullability::Nullable)), 1)
                    .into_array(),
            ),
            None,
        )?
        .into_array();
        let chunked_core = ChunkedArray::try_new(
            vec![core_chunk0, core_chunk1],
            DType::Variant(Nullability::NonNullable),
        )?
        .into_array();

        let elem_pv = ParquetVariant::try_new(
            Validity::NonNullable,
            VarBinViewArray::from_iter_bin([elem_meta.as_slice(), elem_meta.as_slice()])
                .into_array(),
            Some(
                VarBinViewArray::from_iter_bin([elem_val.as_slice(), elem_val.as_slice()])
                    .into_array(),
            ),
            None,
        )?
        .into_array();
        let elem_variant = VariantArray::try_new(elem_pv, None)?.into_array();
        let list = ListArray::try_new(
            elem_variant,
            PrimitiveArray::from_iter([0u32, 1, 2]).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let variant = VariantArray::try_new(chunked_core, Some(list))?.into_array();

        let target = session.arrow().to_arrow_field("v", variant.dtype())?;
        let exported = variant.clone().execute_arrow(Some(&target), &mut ctx)?;
        let restored = session.arrow().from_arrow_array(exported, &target)?;
        assert_variant_scalars_eq(&restored, &variant, &session)?;
        Ok(())
    }
}
