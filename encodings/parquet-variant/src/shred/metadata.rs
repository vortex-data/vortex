// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Complete object dictionaries before passing them to Arrow's read-only unshredder.

use std::collections::BTreeSet;

use parquet_variant::VARIANT_SPEC_VERSION;
use parquet_variant::VariantMetadata;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Masked;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::varbinview::ResolvedViews;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_utils::aliases::hash_map::Entry;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ParquetVariant;
use crate::ParquetVariantArray;
use crate::ParquetVariantArraySlotsExt;
use crate::array::element_metadata;
use crate::array::mask_shredded_child;
use crate::array::shredded_list;
use crate::arrow::execute_for_export;

/// Arrow looks up each field name in a read-only dictionary and panics if a
/// name is missing. Complete the dictionary before projecting the fields to
/// fold back into bytes so retained fields also have IDs on the next read.
pub(crate) fn prepare_unshredding(
    array: ArrayView<'_, ParquetVariant>,
    projection: Option<&[FieldName]>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ParquetVariantArray> {
    let Some(typed) = array.typed_value() else {
        return Ok(array.into_owned());
    };
    let valid = array.validity()?.execute_mask(array.len(), ctx)?;
    let mut fields = Vec::new();
    collect_fields(typed, &valid, &mut fields, ctx)?;
    if fields.is_empty() && projection.is_none() {
        return Ok(array.into_owned());
    }
    let metadata = field_metadata(array.metadata(), &valid, &fields, ctx)?;
    let typed = match projection {
        Some(names) => typed
            .clone()
            .execute::<StructArray>(ctx)?
            .project(names)?
            .into_array(),
        None => typed.clone(),
    };
    ParquetVariant::try_new(
        array.validity()?,
        metadata,
        array.value().cloned(),
        Some(typed),
    )
}

fn field_metadata(
    original: &ArrayRef,
    valid: &Mask,
    fields: &[(FieldName, Mask)],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // A shared dictionary needs one check for the union of present names.
    // If any are missing, only the rows that use them may acquire new slots.
    if !valid.all_false()
        && let Some(scalar) = original.as_constant()
        && let Some(bytes) = scalar.as_binary().value()
    {
        let dict = VariantMetadata::try_new(bytes.as_slice())?;
        if fields
            .iter()
            .all(|(name, present)| present.all_false() || dict.get_entry(name.as_ref()).is_some())
        {
            return Ok(original.clone());
        }
    }

    let metadata = original.clone().execute::<VarBinViewArray>(ctx)?;
    let views = metadata.resolved_views();
    let start = if original.as_constant().is_some() {
        // The shared dictionary already failed the coverage check.
        0
    } else {
        covered_prefix(&views, valid, fields)?
    };
    if start == valid.len() {
        return Ok(original.clone());
    }
    extend_metadata(original, &views, valid, start, |row| {
        fields
            .iter()
            .filter(move |(_, present)| present.value(row))
            .map(|(name, _)| name.as_ref())
    })
}

/// Number of leading rows whose dictionaries already contain every name they use.
/// Interleaved objects can share a dictionary without sharing the same fields.
fn covered_prefix(
    views: &ResolvedViews<'_>,
    valid: &Mask,
    fields: &[(FieldName, Mask)],
) -> VortexResult<usize> {
    // One bit per distinct dictionary in each field's word. On high-cardinality
    // input, resume ordinary extension at the first dictionary that doesn't fit.
    let mut dictionaries = HashMap::<&[u8], (u64, VariantMetadata<'_>)>::default();
    let mut checked = vec![0u64; fields.len()];
    for (row, valid) in valid.iter().enumerate() {
        if !valid {
            continue;
        }
        let bytes = views.bytes(row);
        let next = dictionaries.len();
        let (bit, dict) = match dictionaries.entry(bytes) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                if next == u64::BITS as usize {
                    return Ok(row);
                }
                entry.insert((1u64 << next, VariantMetadata::try_new(bytes)?))
            }
        };
        for ((name, present), seen) in fields.iter().zip(&mut checked) {
            if *seen & *bit == 0 && present.value(row) {
                if dict.get_entry(name.as_ref()).is_none() {
                    return Ok(row);
                }
                *seen |= *bit;
            }
        }
    }
    Ok(valid.len())
}

fn extend_metadata<'a, I: Iterator<Item = &'a str>>(
    original: &ArrayRef,
    views: &ResolvedViews<'_>,
    valid: &Mask,
    start: usize,
    names: impl Fn(usize) -> I,
) -> VortexResult<ArrayRef> {
    let mut updates = Vec::new();
    for (row, valid) in valid.iter().enumerate().skip(start) {
        if !valid {
            continue;
        }
        let dict = VariantMetadata::try_new(views.bytes(row))?;
        let mut missing: Vec<_> = names(row)
            .filter(|name| dict.get_entry(name).is_none())
            .collect();
        if missing.is_empty() {
            continue;
        }
        missing.sort_unstable();
        missing.dedup();
        updates.push((row, append_names(&dict, &missing)?));
    }
    if updates.is_empty() {
        return Ok(original.clone());
    }
    let mut updates = updates.iter().peekable();
    Ok(
        VarBinViewArray::from_iter_bin((0..original.len()).map(|row| {
            if let Some((_, bytes)) = updates.next_if(|(idx, _)| *idx == row) {
                bytes.as_slice()
            } else {
                views.bytes(row)
            }
        }))
        .into_array(),
    )
}

/// Residuals reference dictionary slots by index. Arrow's writable builder
/// deduplicates names, which would shift IDs in a valid unsorted dictionary.
/// Write the original slots verbatim, followed by the new names.
fn append_names(dict: &VariantMetadata<'_>, missing: &[&str]) -> VortexResult<Vec<u8>> {
    let mut names = dict.iter_try().collect::<Result<Vec<_>, _>>()?;
    names.extend_from_slice(missing);
    let count = u32::try_from(names.len())?;
    let size = u32::try_from(names.iter().map(|name| name.len()).sum::<usize>())?;
    // Parquet uses the same little-endian width for the count and every byte offset.
    let width = (u32::BITS - count.max(size).leading_zeros())
        .div_ceil(8)
        .max(1) as usize;
    let sorted = names.windows(2).all(|pair| pair[0] < pair[1]);
    let mut bytes = Vec::with_capacity(1 + (names.len() + 2) * width + size as usize);
    bytes.push(VARIANT_SPEC_VERSION | (u8::from(sorted) << 4) | (u8::try_from(width - 1)? << 6));
    bytes.extend_from_slice(&count.to_le_bytes()[..width]);
    let mut offset = 0u32;
    bytes.extend_from_slice(&offset.to_le_bytes()[..width]);
    for name in &names {
        offset += u32::try_from(name.len())?;
        bytes.extend_from_slice(&offset.to_le_bytes()[..width]);
    }
    for name in names {
        bytes.extend_from_slice(name.as_bytes());
    }
    Ok(bytes)
}

#[derive(Clone)]
enum Contribution {
    Field(FieldName),
    Dictionary(ByteBuffer),
}

// List elements may all share the same large dictionary. Carry only zero-copy
// views up through list offsets, then expand each dictionary once per owner.
fn owner_names(contributions: Vec<Contribution>) -> VortexResult<Vec<FieldName>> {
    let mut seen = BTreeSet::<ByteBuffer>::new();
    let mut names = Vec::new();
    for contribution in contributions {
        match contribution {
            Contribution::Field(name) => names.push(name),
            Contribution::Dictionary(bytes) => {
                if seen.len() == 1
                    && seen
                        .first()
                        .is_some_and(|key| std::ptr::eq(key.as_slice(), bytes.as_slice()))
                {
                    continue;
                }
                if seen.insert(bytes.clone()) {
                    for name in VariantMetadata::try_new(&bytes)?.iter_try() {
                        names.push(FieldName::from(name?));
                    }
                }
            }
        }
    }
    Ok(names)
}

/// A nested Variant's wrapper stores bytes but no dictionary. Reserve names in
/// the owning row before any sibling folds its own chunks into residual bytes.
pub(crate) fn nested_metadata(
    core: ArrayView<'_, ParquetVariant>,
    shredded: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = core.validity()?;
    let valid = validity.execute_mask(core.len(), ctx)?;
    // A child can have bytes under a null parent. Carry parent validity
    // through chunk slices and list takes so those bytes are never remapped.
    let mask = |metadata: ArrayRef| {
        if valid.all_true() {
            Ok(metadata)
        } else {
            metadata.mask(validity.to_array(core.len()))
        }
    };
    let owner = mask(core.metadata().clone())?;
    if valid.all_false() {
        return Ok(owner);
    }
    let mut rows = vec![Vec::new(); core.len()];
    collect_nested(shredded, &owner, &mut rows, false, ctx)?;
    if rows.iter().all(Vec::is_empty) {
        return Ok(owner);
    }
    let rows = rows
        .into_iter()
        .map(owner_names)
        .collect::<VortexResult<Vec<_>>>()?;
    let metadata = core.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    mask(extend_metadata(
        core.metadata(),
        &metadata.resolved_views(),
        &valid,
        0,
        |row| rows[row].iter().map(FieldName::as_ref),
    )?)
}

pub(crate) fn has_nested_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::Struct(fields, _) => fields.fields().any(|dtype| has_nested_variant(&dtype)),
        DType::List(element, _) => has_nested_variant(element),
        _ => false,
    }
}

/// A residual can keep its bytes when every old dictionary slot still has
/// the same name. The owner may have appended names for other children.
pub(crate) fn visit_different_dictionaries(
    storage: ArrayView<'_, ParquetVariant>,
    owner: &ArrayRef,
    ctx: &mut ExecutionCtx,
    mut visit: impl FnMut(
        &mut ExecutionCtx,
        usize,
        &VarBinViewArray,
        &VariantMetadata<'_>,
        &VariantMetadata<'_>,
    ) -> VortexResult<()>,
) -> VortexResult<()> {
    if ArrayRef::ptr_eq(storage.metadata(), owner) {
        return Ok(());
    }
    let mut valid = storage.validity()?.execute_mask(storage.len(), ctx)?
        & &owner.validity()?.execute_mask(owner.len(), ctx)?;
    if storage.typed_value().is_none()
        && let Some(value) = storage.value()
    {
        valid = valid & &value.validity()?.execute_mask(storage.len(), ctx)?;
    }
    if valid.all_false() {
        return Ok(());
    }
    let child = storage.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let parent = owner.clone().execute::<VarBinViewArray>(ctx)?;
    let views = child.resolved_views();
    let parent = parent.resolved_views();
    // Repeated list elements commonly have the same pair of dictionaries.
    // Keep this cache bounded even for a column of unique dictionaries.
    let mut previous: Option<(&[u8], &[u8], bool)> = None;
    for (row, present) in valid.iter().enumerate() {
        if !present {
            continue;
        }
        let source_bytes = views.bytes(row);
        let target_bytes = parent.bytes(row);
        // Check both view identities before touching the dictionary contents.
        // Equal dictionaries may reside in different allocations.
        if let Some((source, target, different)) = previous
            && std::ptr::eq::<[u8]>(source_bytes, source)
            && std::ptr::eq::<[u8]>(target_bytes, target)
        {
            if different {
                visit(
                    ctx,
                    row,
                    &child,
                    &VariantMetadata::try_new(source_bytes)?,
                    &VariantMetadata::try_new(target_bytes)?,
                )?;
            }
            continue;
        }
        if std::ptr::eq(source_bytes, target_bytes) || source_bytes == target_bytes {
            previous = Some((source_bytes, target_bytes, false));
            continue;
        }
        let source = VariantMetadata::try_new(source_bytes)?;
        let target = VariantMetadata::try_new(target_bytes)?;
        let mut different = false;
        for (id, name) in source.iter_try().enumerate() {
            if id >= target.len() || target.get(id)? != name? {
                different = true;
                break;
            }
        }
        previous = Some((source_bytes, target_bytes, different));
        if different {
            visit(ctx, row, &child, &source, &target)?;
        }
    }
    Ok(())
}

/// Walk the logical tree until we reach physical storage. Keep each chunk's
/// contributions in its own range and gather list elements into their parent.
fn collect_nested(
    array: &ArrayRef,
    owner: &ArrayRef,
    rows: &mut [Vec<Contribution>],
    may_fold: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if array.is_empty() || (!may_fold && !has_nested_variant(array.dtype())) {
        return Ok(());
    }
    // Carry each ancestor's validity through chunk slices and element gathers.
    let owner = &mask_shredded_child(owner, &array.validity()?, ctx)?;
    if owner.validity()?.definitely_all_null() {
        return Ok(());
    }
    match array.dtype() {
        DType::Variant(_) => {
            let array = execute_for_export(array, ctx)?;
            if let Some(chunks) = array.as_opt::<Chunked>() {
                let mut offset = 0;
                for chunk in chunks.iter_chunks() {
                    let end = offset + chunk.len();
                    collect_nested(
                        chunk,
                        &owner.slice(offset..end)?,
                        &mut rows[offset..end],
                        true,
                        ctx,
                    )?;
                    offset = end;
                }
            } else if let Some(variant) = array.as_opt::<Variant>() {
                let core = variant.core_storage();
                collect_nested(core, owner, rows, true, ctx)?;
                if let Some(typed) = variant.shredded() {
                    // Fully typed fields need no IDs until they are actually folded.
                    // Outside mixed chunks, only a residual can force that merge.
                    let may_shadow = match core.as_opt::<ParquetVariant>() {
                        Some(storage) => match storage.value() {
                            Some(value) => !value.validity()?.definitely_all_null(),
                            None => false,
                        },
                        None => true,
                    };
                    collect_nested(typed, owner, rows, may_fold || may_shadow, ctx)?;
                }
            } else if let Some(masked) = array.as_opt::<Masked>() {
                collect_nested(masked.child(), owner, rows, may_fold, ctx)?;
            } else if let Some(storage) = array.as_opt::<ParquetVariant>() {
                // A packed child can come from a different Parquet file. Reserve
                // its names before any sibling starts encoding against the owner.
                let mut independent = false;
                visit_different_dictionaries(storage, owner, ctx, |_, row, child, _, _| {
                    independent = true;
                    rows[row].push(Contribution::Dictionary(child.bytes_at(row)));
                    Ok(())
                })?;
                if (may_fold || independent)
                    && let Some(typed) = storage.typed_value()
                {
                    let valid = owner.validity()?.execute_mask(storage.len(), ctx)?;
                    let mut fields = Vec::new();
                    collect_fields(typed, &valid, &mut fields, ctx)?;
                    for (name, present) in fields {
                        record_present(rows, &name, &present);
                    }
                }
            }
        }
        DType::Struct(..) => {
            let object = array.clone().execute::<StructArray>(ctx)?;
            let visible = may_fold
                .then(|| owner.validity()?.execute_mask(object.len(), ctx))
                .transpose()?;
            for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
                if let Some(parent) = &visible {
                    let valid = field.validity()?.execute_mask(field.len(), ctx)?;
                    record_present(rows, name, &(parent & &valid));
                }
                if field.dtype().is_nested() {
                    collect_nested(field, owner, rows, may_fold, ctx)?;
                }
            }
        }
        DType::List(..) => {
            let list = shredded_list(array.clone(), ctx)?;
            let mut elements = vec![Vec::new(); list.elements().len()];
            let owners = element_metadata(owner, list.offsets(), elements.len(), ctx)?;
            collect_nested(list.elements(), &owners, &mut elements, may_fold, ctx)?;
            let offsets = list
                .offsets()
                .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
                .execute::<PrimitiveArray>(ctx)?;
            for (row, bounds) in rows.iter_mut().zip(offsets.as_slice::<u64>().windows(2)) {
                let range = usize::try_from(bounds[0])?..usize::try_from(bounds[1])?;
                for fields in elements
                    .get_mut(range)
                    .ok_or_else(|| vortex_err!("invalid Variant list offsets"))?
                {
                    row.append(fields);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn record_present(rows: &mut [Vec<Contribution>], name: &FieldName, present: &Mask) {
    for (row, valid) in rows.iter_mut().zip(present.iter()) {
        if valid {
            row.push(Contribution::Field(name.clone()));
        }
    }
}

/// A missing field has two null children. Do not add every schema name to
/// every row of a sparse object.
fn collect_fields(
    typed: &ArrayRef,
    parent: &Mask,
    fields: &mut Vec<(FieldName, Mask)>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if typed.dtype().is_list() {
        return collect_list_fields(typed, parent, fields, ctx);
    }
    if !typed.dtype().is_struct() {
        return Ok(());
    }
    let object = typed.clone().execute::<StructArray>(ctx)?;
    let valid = parent & &object.validity()?.execute_mask(object.len(), ctx)?;
    for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
        let wrapper = field.clone().execute::<StructArray>(ctx)?;
        let mut present = Mask::new_false(object.len());
        for child in wrapper.iter_unmasked_fields() {
            present = present | &child.validity()?.execute_mask(object.len(), ctx)?;
        }
        fields.push((name.clone(), present & &valid));
        if let Some(child) = wrapper.unmasked_field_by_name_opt("typed_value") {
            collect_fields(child, &valid, fields, ctx)?;
        }
    }
    Ok(())
}

/// Collect names at element granularity, then reduce each presence mask to
/// the owning rows. Repeating this at each list boundary handles nested lists.
fn collect_list_fields(
    typed: &ArrayRef,
    parent: &Mask,
    fields: &mut Vec<(FieldName, Mask)>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let list = shredded_list(typed.clone(), ctx)?;
    let elements = list.elements().clone().execute::<StructArray>(ctx)?;
    let Some(child) = elements.unmasked_field_by_name_opt("typed_value") else {
        return Ok(());
    };
    let start = fields.len();
    let active = elements.validity()?.execute_mask(elements.len(), ctx)?;
    collect_fields(child, &active, fields, ctx)?;
    if fields.len() == start {
        return Ok(());
    }

    let valid = parent & &list.validity()?.execute_mask(list.len(), ctx)?;
    let offsets = list
        .offsets()
        .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
        .execute::<PrimitiveArray>(ctx)?;
    let offsets = offsets
        .as_slice::<u64>()
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    for (_, present) in &mut fields[start..] {
        let counts = present.valid_counts_for_indices(&offsets);
        *present = Mask::from_iter(counts.windows(2).map(|pair| pair[0] != pair[1])) & &valid;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use parquet_variant::VariantMetadata;
    use vortex_array::dtype::FieldName;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use super::Contribution;
    use super::append_names;
    use super::owner_names;

    #[test]
    fn expand_shared_dictionary_once_per_owner() -> VortexResult<()> {
        let dict = ByteBuffer::copy_from([1, 2, 0, 1, 2, b'x', b'y']);
        let other = ByteBuffer::copy_from([1, 1, 0, 1, b'z']);
        let mut elements = vec![Contribution::Dictionary(dict.clone()); 1024];
        elements.push(Contribution::Dictionary(other));
        elements.push(Contribution::Dictionary(ByteBuffer::copy_from(&dict)));
        let names = owner_names(elements)?;
        assert_eq!(
            names.iter().map(FieldName::as_ref).collect::<Vec<&str>>(),
            ["x", "y", "z"]
        );
        assert_eq!(owner_names(vec![Contribution::Dictionary(dict)])?.len(), 2);
        Ok(())
    }

    #[test]
    fn extending_duplicate_names_widens_offsets() -> VortexResult<()> {
        let dict = VariantMetadata::try_new(&[1, 2, 0, 1, 2, b'x', b'x'])?;
        let long = "y".repeat(254);
        let bytes = append_names(&dict, &[&long])?;
        let extended = VariantMetadata::try_new(&bytes)?.with_full_validation()?;
        assert_eq!(extended.iter().collect::<Vec<_>>(), ["x", "x", &long]);
        Ok(())
    }
}
