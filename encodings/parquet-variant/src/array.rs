// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_schema::Field;
use parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
use parquet_variant::Variant as PqVariant;
use parquet_variant::VariantBuilder;
use parquet_variant_compute::VariantArray as ArrowVariantArray;
use vortex_array::Array;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::EmptyArrayData;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSession;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::level_validity;
use vortex_arrow::to_arrow_null_buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ParquetVariant;
use crate::ParquetVariantArray;
use crate::arrow::PrepareMode;
use crate::arrow::prepare_variant_for_export_with_mode;

#[array_slots(ParquetVariant)]
pub struct ParquetVariantSlots {
    /// The validity bitmap indicating which elements are non-null.
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
    /// The metadata array for the Parquet variant values.
    #[slot(1)]
    pub metadata: ArrayRef,
    /// The value array containing the Parquet variant data.
    #[slot(2)]
    pub value: Option<ArrayRef>,
    /// The typed value array for strongly-typed Parquet variant data.
    #[slot(3)]
    pub typed_value: Option<ArrayRef>,
}

impl ParquetVariant {
    /// Creates a Parquet Variant array from canonical extension storage slots.
    ///
    /// The `metadata` slot must be non-nullable binary, `value` must be binary when present, and
    /// at least one of `value` or `typed_value` must be present.
    pub fn try_new(
        validity: Validity,
        metadata: ArrayRef,
        value: Option<ArrayRef>,
        typed_value: Option<ArrayRef>,
    ) -> VortexResult<Array<Self>> {
        let len = metadata.len();
        let dtype = DType::Variant(validity.nullability());
        let slots = ParquetVariantSlots {
            validity_child: validity_to_child(&validity, len),
            metadata,
            value,
            typed_value,
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(
            ParquetVariant,
            dtype,
            len,
            EmptyArrayData,
            slots,
        ))
    }

    /// Import Arrow Parquet Variant storage through the session.
    ///
    /// The result is nullable when the Arrow variant has a null buffer. See the
    /// [import nullability rules](ArrowSession::from_arrow_array) for how the children import.
    pub fn from_arrow_variant(
        arrow_variant: &ArrowVariantArray,
        session: &ArrowSession,
    ) -> VortexResult<ArrayRef> {
        Self::from_arrow_variant_with_nullability(
            arrow_variant,
            arrow_variant.nulls().is_some(),
            session,
        )
    }

    pub(crate) fn from_arrow_variant_nullable(
        arrow_variant: &ArrowVariantArray,
        session: &ArrowSession,
    ) -> VortexResult<ArrayRef> {
        Self::from_arrow_variant_with_nullability(arrow_variant, true, session)
    }

    pub(crate) fn from_arrow_variant_with_nullability(
        arrow_variant: &ArrowVariantArray,
        nullable: bool,
        session: &ArrowSession,
    ) -> VortexResult<ArrayRef> {
        let storage = arrow_variant.inner();
        let mut value_nullable = false;
        let mut typed_value_nullable = false;
        for field in storage.fields() {
            match field.name().as_str() {
                "value" => value_nullable = field.is_nullable(),
                "typed_value" => typed_value_nullable = field.is_nullable(),
                _ => {}
            }
        }
        let validity = level_validity(arrow_variant.nulls(), nullable)?;

        let metadata = session
            .from_arrow_array(ArrowArrayRef::clone(arrow_variant.metadata_column()), false)?;

        // Arrow may declare `value` non-nullable yet leave nulls under rows where the variant
        // itself is null, so import it as nullable whenever it physically contains nulls.
        let value_column = arrow_variant.value_column();
        let value = Some(session.from_arrow_array(
            ArrowArrayRef::clone(value_column),
            value_nullable || value_column.null_count() > 0,
        )?);

        let typed_value = arrow_variant
            .typed_value_column()
            .map(|tv| session.from_arrow_array(ArrowArrayRef::clone(tv), typed_value_nullable))
            .transpose()?;

        ParquetVariant::try_new(validity, metadata, value, typed_value).map(IntoArray::into_array)
    }
}

pub(crate) fn core_storage_without_typed_value(
    array: &ParquetVariantArray,
) -> VortexResult<ArrayRef> {
    // The spec requires at least one of `value`/`typed_value` to be present
    // (matching the Arrow canonical extension contract). When we lift `typed_value` out into
    // the outer `VariantArray::shredded` slot and the original had no `value`, synthesize an
    // all-null `value` so the remaining `ParquetVariant` still satisfies that invariant and
    // can round-trip back through `to_arrow`.
    let value = array.value().cloned().or_else(|| {
        array.typed_value().map(|_| {
            ConstantArray::new(
                Scalar::null(DType::Binary(Nullability::Nullable)),
                array.len(),
            )
            .into_array()
        })
    });

    ParquetVariant::try_new(array.validity()?, array.metadata().clone(), value, None)
        .map(IntoArray::into_array)
}

/// Converts a Parquet `typed_value` tree into the storage-agnostic canonical shredded tree.
///
/// Parquet shredding represents nested fields with wrapper structs containing `value` and/or
/// `typed_value`. This strips those wrappers, preserves list/struct shape, and leaves primitive
/// typed values unchanged.
pub(crate) fn logical_shredded_from_parquet_typed_value(
    metadata: &ArrayRef,
    typed_value: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    logical_shredded_with_residual(metadata, typed_value, ctx).map(|(shredded, _)| shredded)
}

/// Converts a Parquet `typed_value` tree and reports whether any nested field carries non-null
/// residual `value` bytes that still reference `metadata`.
fn logical_shredded_with_residual(
    metadata: &ArrayRef,
    typed_value: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, bool)> {
    if typed_value.dtype().is_list() {
        // Lists keep their offsets and validity. Each element reads its row's metadata, so the
        // elements are taken from a `ListArray` whose offsets map elements to rows.
        let list_array = match typed_value.as_opt::<List>() {
            Some(list_array) => list_array.into_owned(),
            None => list_from_list_view(typed_value.execute::<ListViewArray>(ctx)?, ctx)?,
        };

        // A sliced list keeps elements that no row uses. Remove them, so that each element
        // has the metadata of a row and no work is done for unused elements.
        let list_array = list_array.reset_offsets(false, ctx)?;
        let elements = list_array.elements().clone();
        let element_metadata =
            element_metadata(metadata, list_array.offsets(), elements.len(), ctx)?;
        let (elements, has_residual) =
            match logical_shredded_from_parquet_field(&element_metadata, elements.clone(), ctx)? {
                Some((field, has_residual)) => (field, has_residual),
                None => (elements, false),
            };
        return Ok((
            ListArray::try_new(
                elements,
                list_array.offsets().clone(),
                list_array.list_validity(),
                ctx,
            )?
            .into_array(),
            has_residual,
        ));
    }

    if !typed_value.dtype().is_struct() {
        return Ok((typed_value, false));
    }
    let struct_array = typed_value.execute::<StructArray>(ctx)?;

    // For object shredding, each struct field is a logical object field.
    let mut names = Vec::new();
    let mut fields = Vec::new();
    let mut has_residual = false;
    for (name, field) in struct_array
        .names()
        .iter()
        .zip(struct_array.iter_unmasked_fields())
    {
        if let Some((logical_field, field_has_residual)) =
            logical_shredded_from_parquet_field(metadata, field.clone(), ctx)?
        {
            names.push(FieldName::from(name.as_ref()));
            fields.push(logical_field);
            has_residual |= field_has_residual;
        }
    }

    Ok((
        StructArray::try_new(
            FieldNames::from_iter(names),
            fields,
            struct_array.len(),
            struct_array.validity()?,
        )?
        .into_array(),
        has_residual,
    ))
}

/// Converts one Parquet shredded field to the corresponding canonical shredded child, reporting
/// whether it or any descendant carries non-null residual `value` bytes.
///
/// A wrapper with only a `value` column becomes an unshredded Variant child, because the Parquet
/// shredding spec keeps a shredded field's value in its own wrapper, not in the parent residual.
/// Returns `None` only for a wrapper with neither column.
fn logical_shredded_from_parquet_field(
    metadata: &ArrayRef,
    field: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(ArrayRef, bool)>> {
    if !field.dtype().is_struct() {
        return Ok(Some((field, false)));
    }
    let field_struct = field.execute::<StructArray>(ctx)?;

    let only_parquet_fields = field_struct
        .names()
        .iter()
        .all(|name| matches!(name.as_ref(), "value" | "typed_value"));
    if !only_parquet_fields {
        return logical_shredded_with_residual(metadata, field_struct.into_array(), ctx).map(Some);
    }

    let validity = field_struct.struct_validity();
    let mut child = |name: &str| {
        field_struct
            .unmasked_field_by_name_opt(name)
            .map(|child| mask_shredded_child(child, &validity, ctx))
            .transpose()
    };
    let value = child("value")?;
    let typed_value = child("typed_value")?;

    let (shredded, typed_has_residual) = match typed_value {
        Some(typed) => {
            let (shredded, has_residual) = logical_shredded_with_residual(metadata, typed, ctx)?;
            (Some(shredded), has_residual)
        }
        None => (None, false),
    };
    let mut has_residual = typed_has_residual;
    let core = value
        .map(|value| {
            let len = field_struct.len();
            let raw = value.validity()?.execute_mask(len, ctx)?;
            let validity = match &shredded {
                Some(typed) => {
                    let typed = typed.validity()?.execute_mask(len, ctx)?;
                    Validity::from_mask(&raw | &typed, Nullability::Nullable)
                }
                None if raw.all_false() => Validity::AllInvalid,
                None => value.validity()?.into_nullable(),
            };
            // A shredded field with no residual bytes never consults the root dictionary; cloning
            // `metadata` here would store a full copy of it for every complete field.
            let (metadata, value) = if raw.all_false() {
                let metadata = if typed_has_residual {
                    metadata.clone()
                } else {
                    shredded_field_metadata(shredded.as_ref(), len)
                };
                (
                    metadata,
                    ConstantArray::new(Scalar::null(value.dtype().clone()), len).into_array(),
                )
            } else {
                has_residual = true;
                (metadata.clone(), value)
            };
            ParquetVariant::try_new(validity, metadata, Some(value), None)
        })
        .transpose()?;
    match core {
        Some(core) => Ok(Some((
            VariantArray::try_new(core.into_array(), shredded)?.into_array(),
            has_residual,
        ))),
        None => Ok(shredded.map(|shredded| (shredded, has_residual))),
    }
}

/// Builds a constant metadata column sufficient to unshred `shredded` when no residual bytes
/// exist in the subtree.
fn shredded_field_metadata(shredded: Option<&ArrayRef>, len: usize) -> ArrayRef {
    let mut names = Vec::new();
    if let Some(shredded) = shredded {
        collect_logical_field_names(shredded, &mut names);
    }
    let bytes = if names.is_empty() {
        EMPTY_VARIANT_METADATA_BYTES.to_vec()
    } else {
        let mut builder =
            VariantBuilder::new().with_field_names(names.iter().map(FieldName::as_ref));
        builder.append_value(PqVariant::Null);
        builder.finish().0
    };
    ConstantArray::new(Scalar::binary(bytes, Nullability::NonNullable), len).into_array()
}

fn collect_logical_field_names(shredded: &ArrayRef, names: &mut Vec<FieldName>) {
    if let Some(variant) = shredded.as_opt::<Variant>() {
        if let Some(inner) = variant.shredded() {
            collect_logical_field_names(inner, names);
        }
        return;
    }
    match shredded.dtype() {
        DType::Struct(fields, _) => {
            names.extend(fields.names().iter().cloned());
            if let Some(struct_array) = shredded.as_opt::<Struct>() {
                for field in struct_array.iter_unmasked_fields() {
                    collect_logical_field_names(field, names);
                }
            }
        }
        DType::List(..) => {
            if let Some(list_array) = shredded.as_opt::<List>() {
                collect_logical_field_names(list_array.elements(), names);
            }
        }
        _ => {}
    }
}

/// Returns the metadata of each list element: the metadata of the row whose list holds it.
fn element_metadata(
    metadata: &ArrayRef,
    offsets: &ArrayRef,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = offsets
        .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
        .execute::<PrimitiveArray>(ctx)?;

    let mut rows = BufferMut::<u64>::zeroed(len);
    for (row, bounds) in offsets.as_slice::<u64>().windows(2).enumerate() {
        let start = usize::try_from(bounds[0])?;
        let end = usize::try_from(bounds[1])?;
        rows.get_mut(start..end)
            .ok_or_else(|| vortex_err!("list offsets {start}..{end} exceed {len} elements"))?
            .fill(row as u64);
    }
    metadata.take(rows.freeze().into_array())
}

/// Applies wrapper validity to a child before the wrapper is removed.
fn mask_shredded_child(
    child: &ArrayRef,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if validity.definitely_no_nulls() {
        return Ok(child.clone());
    }
    child
        .clone()
        .mask(validity.to_array(child.len()))?
        .optimize_ctx(ctx)
}

/// Reconstructs a Parquet `typed_value` tree from the storage-agnostic canonical shredded tree.
///
/// This is the inverse of [`logical_shredded_from_parquet_typed_value`]: canonicalization strips
/// the Parquet `value`/`typed_value` wrapper shells out of the shredded tree (representing
/// partially shredded fields as nested [`VariantArray`]s), and this re-adds them. The result is a
/// valid Parquet `typed_value` that can be reattached to a [`ParquetVariant`] and serialized to
/// Arrow, where [`parquet_variant_compute::unshred_variant`] merges it back with the residual
/// `value`.
///
/// `forward` then `inverse` is structure-preserving for the shapes canonicalization produces.
/// A Parquet wrapper shell with only a `value` column becomes a nested unshredded Variant in the
/// forward transform, and this changes it back to a `value`-only shell.
/// Tracks nested Variant metadata dictionaries for any non-null residual `value` columns inside
/// a reconstructed Parquet `typed_value` tree, so they can be re-encoded against the enclosing
/// row metadata before export or unshredding.
#[derive(Clone)]
pub(crate) enum NestedMetadataTree {
    /// A Parquet field wrapper `{value, typed_value?}` whose `value` (when `reencode_value` is
    /// true) and any descendant `value`s in `typed_value` are encoded against `src_metadata` (or
    /// the enclosing Variant's `src_metadata` when `None`).
    Wrapper {
        src_metadata: Option<ArrayRef>,
        reencode_value: bool,
        typed_value: Option<Box<NestedMetadataTree>>,
    },
    /// A shredded object `Struct` with child trees at `(field_idx, tree)`.
    Struct(Vec<(usize, NestedMetadataTree)>),
    /// A shredded `List` whose element wrapper has a child tree.
    List(Box<NestedMetadataTree>),
}

impl NestedMetadataTree {
    pub(crate) fn slice(&self, range: Range<usize>) -> VortexResult<Self> {
        match self {
            Self::Wrapper {
                src_metadata,
                reencode_value,
                typed_value,
            } => Ok(Self::Wrapper {
                src_metadata: src_metadata
                    .as_ref()
                    .map(|metadata| metadata.slice(range.clone()))
                    .transpose()?,
                reencode_value: *reencode_value,
                typed_value: typed_value
                    .as_ref()
                    .map(|inner| inner.slice(range.clone()).map(Box::new))
                    .transpose()?,
            }),
            Self::Struct(fields) => Ok(Self::Struct(
                fields
                    .iter()
                    .map(|(idx, tree)| Ok((*idx, tree.slice(range.clone())?)))
                    .collect::<VortexResult<Vec<_>>>()?,
            )),
            // Slicing a `ListArray` slices its offsets while retaining the full elements array, so
            // element metadata stays aligned to the elements buffer.
            Self::List(inner) => Ok(Self::List(inner.clone())),
        }
    }
}

#[cfg(test)]
pub(crate) fn parquet_typed_value_from_logical_shredded(
    shredded: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    parquet_typed_value_from_logical_shredded_with_mode(shredded, PrepareMode::ExportShredded, ctx)
        .map(|(typed_value, _)| typed_value)
}

pub(crate) fn parquet_typed_value_from_logical_shredded_with_mode(
    shredded: ArrayRef,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Option<NestedMetadataTree>)> {
    // A shredded list read from a file can be chunked, lazy or a list view, which hides its
    // elements.
    let shredded = if shredded.dtype().is_list() && !shredded.is::<List>() {
        let list_view = shredded.execute::<ListViewArray>(ctx)?;
        list_from_list_view(list_view, ctx)?.into_array()
    } else {
        shredded
    };
    if let Some(list_array) = shredded.as_opt::<List>() {
        let (elements, elem_meta) =
            parquet_shredded_field_from_logical(list_array.elements().clone(), mode, ctx)?;
        return Ok((
            ListArray::try_new(
                elements,
                list_array.offsets().clone(),
                list_array.list_validity(),
                ctx,
            )?
            .into_array(),
            elem_meta.map(|tree| NestedMetadataTree::List(Box::new(tree))),
        ));
    }

    // A shredded object read from a file can be chunked, which hides its fields.
    let shredded = if shredded.dtype().is_struct() && !shredded.is::<Struct>() {
        shredded.execute::<StructArray>(ctx)?.into_array()
    } else {
        shredded
    };
    let Some(struct_array) = shredded.as_opt::<Struct>() else {
        // A bare typed leaf (a fully shredded scalar) is already a valid Parquet `typed_value`.
        return Ok((shredded, None));
    };

    // Parquet Variant shredded object fields must be sorted lexicographically by name, as required
    // by the Parquet Variant shredding spec (and checked by `unshred_variant`).
    let indices = struct_array.struct_fields().indices_sorted_by_name();
    let mut names = Vec::with_capacity(indices.len());
    let mut fields = Vec::with_capacity(indices.len());
    let mut nested_meta = Vec::new();
    for i in indices {
        let name = &struct_array.names()[i];
        if names.last() == Some(name) {
            return Err(vortex_err!("duplicate Parquet Variant object field {name}"));
        }
        names.push(name.clone());
        let (field, field_meta) =
            parquet_shredded_field_from_logical(struct_array.unmasked_field(i).clone(), mode, ctx)?;
        if let Some(tree) = field_meta {
            nested_meta.push((fields.len(), tree));
        }
        fields.push(field);
    }

    let nested_meta = (!nested_meta.is_empty()).then_some(NestedMetadataTree::Struct(nested_meta));
    Ok((
        StructArray::try_new(
            FieldNames::from_iter(names),
            fields,
            struct_array.len(),
            struct_array.validity()?,
        )?
        .into_array(),
        nested_meta,
    ))
}

/// Reconstructs one Parquet shredded field shell (`{value?, typed_value?}`) from its canonical
/// representation, the inverse of [`logical_shredded_from_parquet_field`].
///
/// A nested Variant with no shredded tree gives a shell with only a `value` column.
fn parquet_shredded_field_from_logical(
    logical_field: ArrayRef,
    mode: PrepareMode,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Option<NestedMetadataTree>)> {
    if logical_field.dtype().is_variant() {
        let storage = prepare_variant_for_export_with_mode(logical_field, None, mode, ctx)?;
        let storage = storage.as_::<ParquetVariant>();
        let value = storage.value().ok_or_else(|| {
            vortex_err!("cannot rebuild Parquet shredded field: partially shredded Variant has no residual value")
        })?;

        // A missing field has a non-null wrapper with both children null. Bytes and typed
        // values hidden under the nested Variant's validity must stay hidden in that wrapper.
        let validity = storage.parquet_variant_validity();
        let masked_value = mask_shredded_child(value, &validity, ctx)?;
        let reencode_value = !masked_value.all_invalid(ctx)?;
        let mut fields = vec![("value", masked_value)];
        let mut nested_typed = None;
        if let Some(typed) = storage.typed_value() {
            let masked_typed = mask_shredded_child(typed, &validity, ctx)?;
            nested_typed = nested_tree_for_parquet_typed_value(&masked_typed, ctx)?;
            fields.push(("typed_value", masked_typed));
        }
        let wrapper = StructArray::try_from_iter(fields)?.into_array();
        let tree =
            (reencode_value || nested_typed.is_some()).then(|| NestedMetadataTree::Wrapper {
                src_metadata: Some(storage.metadata().clone()),
                reencode_value,
                typed_value: nested_typed.map(Box::new),
            });
        return Ok((wrapper, tree));
    }

    let (typed_value, nested_typed) =
        parquet_typed_value_from_logical_shredded_with_mode(logical_field, mode, ctx)?;
    let wrapper = StructArray::try_from_iter([("typed_value", typed_value)])?.into_array();
    let tree = nested_typed.map(|inner| NestedMetadataTree::Wrapper {
        src_metadata: None,
        reencode_value: false,
        typed_value: Some(Box::new(inner)),
    });
    Ok((wrapper, tree))
}

/// Returns whether a Parquet shredded `typed_value` dtype can contain any nested `{value, ...}`
/// wrapper fields.
fn dtype_has_parquet_value_wrapper(dtype: &DType) -> bool {
    match dtype {
        DType::List(elem, _) => wrapper_dtype_has_value(elem),
        DType::Struct(fields, _) => fields.fields().any(|field| wrapper_dtype_has_value(&field)),
        _ => false,
    }
}

fn wrapper_dtype_has_value(dtype: &DType) -> bool {
    let DType::Struct(fields, _) = dtype else {
        return false;
    };
    if fields.find("value").is_some() {
        return true;
    }
    fields
        .field("typed_value")
        .is_some_and(|typed| dtype_has_parquet_value_wrapper(&typed))
}

/// Builds a [`NestedMetadataTree`] for an already-prepared Parquet `typed_value` whose nested
/// `value` columns are encoded against its enclosing `ParquetVariant`'s metadata.
fn nested_tree_for_parquet_typed_value(
    typed_value: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<NestedMetadataTree>> {
    if !dtype_has_parquet_value_wrapper(typed_value.dtype()) {
        return Ok(None);
    }

    if typed_value.dtype().is_list() {
        let list = match typed_value.as_opt::<List>() {
            Some(list) => list.into_owned(),
            None => list_from_list_view(typed_value.clone().execute::<ListViewArray>(ctx)?, ctx)?,
        };
        let Some(elem_tree) = nested_tree_for_parquet_wrapper(list.elements(), ctx)? else {
            return Ok(None);
        };
        return Ok(Some(NestedMetadataTree::List(Box::new(elem_tree))));
    }

    let struct_array = typed_value.clone().execute::<StructArray>(ctx)?;
    let mut nested = Vec::new();
    for (idx, field) in struct_array.iter_unmasked_fields().enumerate() {
        if let Some(tree) = nested_tree_for_parquet_wrapper(field, ctx)? {
            nested.push((idx, tree));
        }
    }
    Ok((!nested.is_empty()).then_some(NestedMetadataTree::Struct(nested)))
}

fn nested_tree_for_parquet_wrapper(
    wrapper: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<NestedMetadataTree>> {
    if !wrapper_dtype_has_value(wrapper.dtype()) {
        return Ok(None);
    }
    let struct_array = wrapper.clone().execute::<StructArray>(ctx)?;
    let reencode_value = match struct_array.unmasked_field_by_name_opt("value") {
        Some(value) => !value.all_invalid(ctx)?,
        None => false,
    };
    let typed_value = match struct_array.unmasked_field_by_name_opt("typed_value") {
        Some(typed) => nested_tree_for_parquet_typed_value(typed, ctx)?,
        None => None,
    };
    Ok(
        (reencode_value || typed_value.is_some()).then(|| NestedMetadataTree::Wrapper {
            src_metadata: None,
            reencode_value,
            typed_value: typed_value.map(Box::new),
        }),
    )
}

/// Non-slot accessors and Arrow conversion for Parquet Variant storage arrays.
pub trait ParquetVariantArrayExt: TypedArrayRef<ParquetVariant> {
    /// Returns the outer row validity for the Variant values.
    fn parquet_variant_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }

    /// Converts this storage array to Arrow's canonical Parquet Variant extension storage.
    fn to_arrow(
        &self,
        options: &ArrowExportOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowVariantArray> {
        let metadata = self.metadata();
        let len = metadata.len();
        let nulls = to_arrow_null_buffer(self.parquet_variant_validity(), len, ctx)?;

        let mut fields = Vec::with_capacity(3);
        let mut arrays: Vec<ArrowArrayRef> = Vec::with_capacity(3);

        let metadata_arrow = metadata
            .clone()
            .execute_arrow_with_options(None, options, ctx)?;
        fields.push(Arc::new(Field::new(
            "metadata",
            metadata_arrow.data_type().clone(),
            false,
        )));
        arrays.push(metadata_arrow);

        if let Some(value) = self.value() {
            let value_arrow = value
                .clone()
                .execute_arrow_with_options(None, options, ctx)?;
            fields.push(Arc::new(Field::new(
                "value",
                value_arrow.data_type().clone(),
                value.dtype().is_nullable(),
            )));
            arrays.push(value_arrow);
        }

        if let Some(typed_value) = self.typed_value() {
            let tv_arrow = typed_value
                .clone()
                .execute_arrow_with_options(None, options, ctx)?;
            fields.push(Arc::new(Field::new(
                "typed_value",
                tv_arrow.data_type().clone(),
                typed_value.dtype().is_nullable(),
            )));
            arrays.push(tv_arrow);
        }

        let struct_array = arrow_array::StructArray::try_new(fields.into(), arrays, nulls)?;
        Ok(ArrowVariantArray::try_new(&struct_array)?)
    }
}

impl<T: TypedArrayRef<ParquetVariant>> ParquetVariantArrayExt for T {}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array as _;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::Int32Array;
    use arrow_array::StringArray;
    use arrow_array::StructArray;
    use arrow_array::builder::BinaryViewBuilder;
    use arrow_buffer::NullBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use parquet_variant::Variant as PqVariant;
    use parquet_variant_compute::ShreddedSchemaBuilder;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::VariantArrayBuilder;
    use parquet_variant_compute::json_to_variant;
    use parquet_variant_compute::shred_variant;
    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::List;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Struct;
    use vortex_array::arrays::StructArray as VortexStructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::list::ListArraySlotsExt;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_arrow::ArrowExportOptions;
    use vortex_arrow::ArrowSessionExt;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::ParquetVariant;
    use crate::array::ParquetVariantArrayExt;
    use crate::array::ParquetVariantArraySlotsExt;
    use crate::array::logical_shredded_from_parquet_typed_value;
    use crate::array::parquet_typed_value_from_logical_shredded;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn assert_arrow_variant_storage_roundtrip(struct_array: StructArray) -> VortexResult<()> {
        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;
        let vortex_arr = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        assert_eq!(vortex_arr.len(), struct_array.len());
        assert_eq!(
            vortex_arr.dtype(),
            &DType::Variant(if struct_array.nulls().is_some() {
                Nullability::Nullable
            } else {
                Nullability::NonNullable
            })
        );
        let inner = vortex_arr
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant child"))?;

        let mut ctx = SESSION.create_execution_ctx();
        let roundtripped = inner.to_arrow(&ArrowExportOptions::default(), &mut ctx)?;
        let roundtripped = roundtripped.inner();

        assert_eq!(struct_array.len(), roundtripped.len());
        assert_eq!(struct_array.column_names(), roundtripped.column_names());
        assert_eq!(struct_array.nulls(), roundtripped.nulls());
        assert_eq!(struct_array.fields().len(), roundtripped.fields().len());

        for (expected, actual) in struct_array
            .fields()
            .iter()
            .zip(roundtripped.fields().iter())
        {
            assert_eq!(expected.name(), actual.name());
            assert_eq!(expected.data_type(), actual.data_type());
            assert_eq!(expected.is_nullable(), actual.is_nullable());
        }

        for (expected, actual) in struct_array
            .columns()
            .iter()
            .zip(roundtripped.columns().iter())
        {
            assert_eq!(expected.to_data(), actual.to_data());
        }

        Ok(())
    }

    fn binary_view_array<const N: usize>(values: [&[u8]; N]) -> ArrowArrayRef {
        let mut builder = BinaryViewBuilder::new();
        for value in values {
            builder.append_value(value);
        }
        Arc::new(builder.finish())
    }

    #[test]
    fn test_from_arrow_variant_with_shredded_typed_value() -> VortexResult<()> {
        let mut metadata_builder = BinaryViewBuilder::new();
        let min_metadata = parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
        for _ in 0..3 {
            metadata_builder.append_value(min_metadata);
        }
        let metadata = metadata_builder.finish();

        let typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(30)]));

        let struct_fields: Fields = vec![
            Arc::new(Field::new("metadata", DataType::BinaryView, false)),
            Arc::new(Field::new("typed_value", DataType::Int32, true)),
        ]
        .into();
        let struct_array =
            StructArray::try_new(struct_fields, vec![Arc::new(metadata), typed_value], None)?;

        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;

        let vortex_arr = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        assert_eq!(vortex_arr.len(), 3);
        assert_eq!(
            vortex_arr.dtype(),
            &DType::Variant(Nullability::NonNullable)
        );

        let parquet_array = vortex_arr
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        let typed_value = parquet_array
            .typed_value()
            .ok_or_else(|| vortex_err!("expected typed_value child"))?;
        assert_arrays_eq!(
            typed_value,
            PrimitiveArray::from_option_iter([Some(10), None, Some(30)]),
            &mut SESSION.create_execution_ctx()
        );

        Ok(())
    }

    #[test]
    fn test_to_arrow_basic() -> VortexResult<()> {
        let metadata = VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00"]).into_array();
        let value = VarBinViewArray::from_iter_bin([b"\x10", b"\x11"]).into_array();
        let pv_array = ParquetVariant::try_new(Validity::NonNullable, metadata, Some(value), None)?;

        let mut ctx = SESSION.create_execution_ctx();
        let variant_arr = pv_array.to_arrow(&ArrowExportOptions::default(), &mut ctx)?;
        let struct_arr = variant_arr.inner();

        assert_eq!(struct_arr.num_columns(), 2);
        assert_eq!(struct_arr.column_names(), &["metadata", "value"]);

        assert_eq!(struct_arr.len(), 2);
        assert_eq!(struct_arr.null_count(), 0);
        assert_eq!(
            struct_arr.column(0).to_data(),
            binary_view_array([b"\x01\x00", b"\x01\x00"]).to_data()
        );
        assert_eq!(
            struct_arr.column(1).to_data(),
            binary_view_array([b"\x10", b"\x11"]).to_data()
        );
        Ok(())
    }

    #[test]
    fn test_to_arrow_with_typed_value() -> VortexResult<()> {
        let metadata = VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00"]).into_array();
        let value = VarBinViewArray::from_iter_bin([b"\x10", b"\x11"]).into_array();
        let typed_value = buffer![1i32, 2].into_array();
        let pv_array = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata,
            Some(value),
            Some(typed_value),
        )?;

        let mut ctx = SESSION.create_execution_ctx();
        let variant_arr = pv_array.to_arrow(&ArrowExportOptions::default(), &mut ctx)?;
        let struct_arr = variant_arr.inner();

        assert_eq!(struct_arr.num_columns(), 3);
        assert_eq!(
            struct_arr.column_names(),
            &["metadata", "value", "typed_value"]
        );

        assert_eq!(struct_arr.len(), 2);
        assert_eq!(struct_arr.null_count(), 0);
        assert_eq!(
            struct_arr.column(0).to_data(),
            binary_view_array([b"\x01\x00", b"\x01\x00"]).to_data()
        );
        assert_eq!(
            struct_arr.column(1).to_data(),
            binary_view_array([b"\x10", b"\x11"]).to_data()
        );
        assert_eq!(
            struct_arr.column(2).to_data(),
            Int32Array::from(vec![1, 2]).to_data()
        );
        Ok(())
    }

    #[test]
    fn test_arrow_variant_roundtrip_unshredded_storage() -> VortexResult<()> {
        let mut builder = VariantArrayBuilder::new(3);
        builder.append_variant(PqVariant::from(42i32));
        builder.append_variant(PqVariant::from("hello"));
        builder.append_variant(PqVariant::from(true));

        assert_arrow_variant_storage_roundtrip(builder.build().into_inner())
    }

    #[test]
    fn test_arrow_variant_import_typed_value_only_normalizes_storage() -> VortexResult<()> {
        let metadata = binary_view_array([b"\x01\x00", b"\x01\x00", b"\x01\x00"]);
        let typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30]));

        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("typed_value", DataType::Int32, false)),
            ]
            .into(),
            vec![metadata, typed_value],
            None,
        )?;

        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;
        let vortex_arr = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        let parquet_array = vortex_arr
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        let mut ctx = SESSION.create_execution_ctx();
        let value = parquet_array
            .value()
            .ok_or_else(|| vortex_err!("expected synthesized value child"))?;
        assert!(value.all_invalid(&mut ctx)?);

        let typed_value = parquet_array
            .typed_value()
            .ok_or_else(|| vortex_err!("expected typed_value child"))?;
        assert_arrays_eq!(
            typed_value,
            PrimitiveArray::from_option_iter([Some(10i32), Some(20), Some(30)]),
            &mut ctx
        );
        Ok(())
    }

    /// A shredded object field whose shell has only a `value` column holds its value there, not
    /// in the residual object, so canonicalizing must keep the field.
    #[test]
    fn canonical_keeps_shredded_field_with_only_value() -> VortexResult<()> {
        // Metadata with the dictionary `["a"]`, and the Variant int8 7.
        let metadata = binary_view_array([b"\x01\x01\x00\x01a"]);
        let a_value = binary_view_array([b"\x0c\x07"]);
        let a_shell: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![Arc::new(Field::new("value", DataType::BinaryView, true))].into(),
            vec![a_value],
            None,
        )?);
        let typed_value: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![Arc::new(Field::new(
                "a",
                a_shell.data_type().clone(),
                false,
            ))]
            .into(),
            vec![a_shell],
            None,
        )?);
        let residual: ArrowArrayRef = Arc::new({
            let mut builder = BinaryViewBuilder::new();
            builder.append_null();
            builder.finish()
        });
        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
                Arc::new(Field::new(
                    "typed_value",
                    typed_value.data_type().clone(),
                    true,
                )),
            ]
            .into(),
            vec![metadata, residual, typed_value],
            None,
        )?;

        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;
        let parquet_array = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let expected = parquet_array.execute_scalar(0, &mut ctx)?;
        let canonical = parquet_array.execute::<Canonical>(&mut ctx)?.into_array();
        assert_eq!(canonical.execute_scalar(0, &mut ctx)?, expected);
        Ok(())
    }

    /// Each list element reads the metadata of the row that holds it. The lists differ in length
    /// and hold objects whose field names differ, so every row has its own metadata dictionary and
    /// field `p` has another ID in the first row than in the last. Filtering makes the shredded
    /// list lazy, so canonicalizing must execute it first. Slicing keeps elements that no row
    /// uses, and an empty slice has no metadata for them.
    #[rstest]
    #[case::list(Rows::All)]
    #[case::filtered(Rows::Filtered)]
    #[case::sliced(Rows::Slice(1..3))]
    #[case::empty_slice(Rows::Slice(1..1))]
    fn canonical_reads_list_elements_with_their_row_metadata(
        #[case] rows: Rows,
    ) -> VortexResult<()> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"tags":[{"p":1},{"p":2},"x"]}"#,
            r#"{"tags":[{"q":"z"}]}"#,
            r#"{"tags":[10,{"r":true,"p":3}]}"#,
        ]));
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("tags", &list_type)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let array = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let array = match rows {
            Rows::All => array,
            Rows::Filtered => array.filter(Mask::from_iter([true, false, true]))?,
            Rows::Slice(range) => array.slice(range)?,
        };

        let mut ctx = SESSION.create_execution_ctx();
        let canonical = array.clone().execute::<Canonical>(&mut ctx)?.into_array();

        assert_arrays_eq!(canonical, array, &mut ctx);
        Ok(())
    }

    /// A shredded list keeps only the elements that its rows use, so that no element is mapped to
    /// the metadata of another row. The offsets do not start at zero, as in a sliced list, and an
    /// empty list still holds elements.
    #[rstest]
    #[case::sliced(buffer![2u32, 3, 5], 2, 3)]
    #[case::no_rows(buffer![1u32], 0, 0)]
    fn shredded_list_keeps_only_used_elements(
        #[case] offsets: Buffer<u32>,
        #[case] rows: usize,
        #[case] used_elements: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let typed_value = ListArray::try_new(
            buffer![0i32, 1, 2, 3, 4, 5].into_array(),
            offsets.into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let metadata = VarBinViewArray::from_iter_bin(vec![[1u8, 0]; rows]).into_array();

        let shredded = logical_shredded_from_parquet_typed_value(&metadata, typed_value, &mut ctx)?;
        let list = shredded
            .as_opt::<List>()
            .ok_or_else(|| vortex_err!("expected a list"))?;

        assert_eq!(list.elements().len(), used_elements);
        Ok(())
    }

    /// The rows of the input that a test case keeps.
    #[derive(Debug)]
    enum Rows {
        All,
        Filtered,
        Slice(Range<usize>),
    }

    #[test]
    fn test_arrow_variant_import_value_and_typed_value_preserves_storage() -> VortexResult<()> {
        let metadata = binary_view_array([b"\x01\x00", b"\x01\x00"]);
        let value = binary_view_array([b"\x10", b"\x11"]);
        let typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![1, 2]));

        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
                Arc::new(Field::new("typed_value", DataType::Int32, false)),
            ]
            .into(),
            vec![metadata, value, typed_value],
            None,
        )?;

        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;
        let vortex_arr = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        let parquet_array = vortex_arr
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        assert!(parquet_array.value().is_some());
        assert!(parquet_array.typed_value().is_some());

        let mut ctx = SESSION.create_execution_ctx();
        let roundtripped = parquet_array.to_arrow(&ArrowExportOptions::default(), &mut ctx)?;
        let roundtripped = roundtripped.inner();
        assert_eq!(
            roundtripped.column_names(),
            &["metadata", "value", "typed_value"]
        );
        for idx in 0..3 {
            assert_eq!(
                struct_array.column(idx).to_data(),
                roundtripped.column(idx).to_data()
            );
        }
        Ok(())
    }

    #[test]
    fn test_arrow_variant_roundtrip_with_outer_nulls() -> VortexResult<()> {
        let metadata = binary_view_array([b"\x01\x00", b"\x01\x00", b"\x01\x00"]);
        let value = binary_view_array([b"\x10", b"\x00", b"\x11"]);
        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
            ]
            .into(),
            vec![metadata, value],
            Some(NullBuffer::from(vec![true, false, true])),
        )?;

        assert_arrow_variant_storage_roundtrip(struct_array)
    }

    #[test]
    fn test_arrow_variant_roundtrip_with_variant_null_and_outer_null() -> VortexResult<()> {
        let mut builder = VariantArrayBuilder::new(3);
        builder.append_variant(PqVariant::Null);
        builder.append_variant(PqVariant::from(42i32));
        builder.append_variant(PqVariant::from("present"));
        let inner = builder.build().into_inner();

        let struct_array = StructArray::try_new(
            inner.fields().clone(),
            inner.columns().to_vec(),
            Some(NullBuffer::from(vec![true, false, true])),
        )?;

        assert_arrow_variant_storage_roundtrip(struct_array)
    }

    /// `parquet_typed_value_from_logical_shredded` must invert the wrapper-stripping that
    /// canonicalization performs: an object-shredded Parquet variant, once canonicalized and then
    /// rebuilt, must produce the same per-row values as the original.
    #[test]
    fn parquet_typed_value_inverse_roundtrips_object_shredding() -> VortexResult<()> {
        // Shred `$.a` as Int32 over conforming, non-conforming, and missing-field rows.
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"a":1,"b":"x"}"#),
            Some(r#"{"a":"not-a-number","b":"y"}"#),
            Some(r#"{"b":"z"}"#),
        ]));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &DataType::Int32)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let original = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        assert!(
            original
                .as_opt::<ParquetVariant>()
                .ok_or_else(|| vortex_err!("expected parquet variant"))?
                .typed_value()
                .is_some(),
            "fixture must be shredded"
        );

        // Canonicalize: the forward transform lifts `typed_value` into a logical shredded child.
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = original.clone().execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant"));
        };
        let core = canonical
            .core_storage()
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant core storage"))?;
        let logical = canonical
            .shredded()
            .ok_or_else(|| vortex_err!("expected canonical shredded child"))?
            .clone();

        // Inverse transform: rebuild a Parquet `typed_value` and reattach it.
        let rebuilt_typed_value = parquet_typed_value_from_logical_shredded(logical, &mut ctx)?;
        let rebuilt = ParquetVariant::try_new(
            ParquetVariantArrayExt::parquet_variant_validity(&core),
            core.metadata().clone(),
            core.value().cloned(),
            Some(rebuilt_typed_value),
        )?
        .into_array();

        assert_eq!(rebuilt.len(), original.len());
        for idx in 0..original.len() {
            assert_eq!(
                rebuilt.execute_scalar(idx, &mut ctx)?,
                original.execute_scalar(idx, &mut ctx)?,
                "row {idx}"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_duplicate_shredded_object_fields() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let object = VortexStructArray::try_new(
            FieldNames::from(["a", "z", "a"]),
            vec![
                PrimitiveArray::from_iter([1i32]).into_array(),
                PrimitiveArray::from_iter([2i32]).into_array(),
                PrimitiveArray::from_iter([3i32]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )?;
        assert_eq!(object.struct_fields().indices_sorted_by_name(), [0, 2, 1]);
        let err =
            parquet_typed_value_from_logical_shredded(object.into_array(), &mut ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("duplicate Parquet Variant object field a")
        );
        Ok(())
    }

    #[test]
    fn parquet_typed_value_sorts_shredded_object_fields_lexicographically() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let logical_unsorted = VortexStructArray::try_new(
            FieldNames::from(["z", "a"]),
            vec![
                PrimitiveArray::from_iter([10i32, 20]).into_array(),
                PrimitiveArray::from_iter([1i32, 2]).into_array(),
            ],
            2,
            Validity::NonNullable,
        )?
        .into_array();

        let rebuilt = parquet_typed_value_from_logical_shredded(logical_unsorted, &mut ctx)?;
        let rebuilt_struct = rebuilt
            .as_opt::<Struct>()
            .ok_or_else(|| vortex_err!("expected rebuilt struct"))?;
        let field_names: Vec<&str> = rebuilt_struct.names().iter().map(AsRef::as_ref).collect();
        assert_eq!(field_names, vec!["a", "z"]);
        Ok(())
    }
}
