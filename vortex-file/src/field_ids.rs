// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Standardized schema field IDs stored in Vortex file metadata.
//!
//! Table formats such as Apache Iceberg and Delta Lake identify columns across schema evolutions
//! using stable integer field IDs rather than column names. Rather than embedding field IDs inside
//! [`DType`], Vortex stores them in a standardized [`FIELD_IDS_METADATA_KEY`] postscript metadata
//! segment aligned positionally with the file's root [`DType`].
//!
//! Keeping field IDs out of [`DType`] preserves structural type equality, FlatBuffers DAG
//! deduplication, and zero-overhead non-table-format files while giving all engines a single,
//! schema-validated wire representation. [`crate::VortexFile::field_ids`] reads the segment on
//! demand, reusing the initial tail read when covered and never fetching unrelated user metadata.
//!
//! # Canonical Slot Order
//!
//! Slots are assigned in depth-first pre-order over the container nodes of the root [`DType`]:
//!
//! - [`DType::Struct`]: for each field `i`, emit one slot for field `i` and recurse into its dtype.
//! - [`DType::List`] / [`DType::FixedSizeList`]: emit one slot for the element and recurse into it.
//! - [`DType::Map`]: emit one slot for the key and recurse into it, then emit one slot for the
//!   value and recurse into it.
//! - [`DType::Union`]: for each variant `i`, emit one slot for variant `i` and recurse into it.
//! - [`DType::Extension`]: recurse into its storage dtype (emitting no slot for the wrapper itself).
//! - All leaf dtypes emit zero slots.
//!
//! # Wire Encoding
//!
//! The [`FIELD_IDS_METADATA_KEY`] metadata segment stores a FlatBuffers `FieldIds` table (defined
//! in `vortex-file/flatbuffers/vortex-file/footer.fbs`) wrapping a `FieldIdsEncoding` union
//! (currently `DenseFieldIds { ids: [int32], validity: [ubyte] }`). New optional fields appended
//! to `FieldIds` or `DenseFieldIds` are ignored by older readers, and new union variants leave
//! readers that do not inspect field IDs unaffected while failing explicitly on older readers that
//! do call [`crate::VortexFile::field_ids`].

use std::fmt::Display;
use std::fmt::Formatter;
use std::str::FromStr;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::UnionFields;
use flatbuffers::FlatBufferBuilder;
use flatbuffers::root;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::flatbuffers::footer as fb;

/// Standardized postscript metadata key under which Vortex stores file-level [`FieldIds`].
pub const FIELD_IDS_METADATA_KEY: &str = "vortex:field_ids";

/// Default Arrow field metadata key used when extracting or applying [`FieldIds`] to Arrow schemas.
pub const VORTEX_FIELD_ID_ARROW_META_KEY: &str = "vortex:field_id";

/// Stable integer column identifier assigned by a table format (e.g., Apache Iceberg).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct FieldId(i32);

impl FieldId {
    /// Creates a new [`FieldId`].
    pub const fn new(id: i32) -> Self {
        Self(id)
    }

    /// Returns the underlying `i32` identifier.
    pub const fn as_i32(self) -> i32 {
        self.0
    }
}

impl From<i32> for FieldId {
    fn from(id: i32) -> Self {
        Self(id)
    }
}

impl From<FieldId> for i32 {
    fn from(id: FieldId) -> Self {
        id.0
    }
}

impl Display for FieldId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for FieldId {
    type Err = std::num::ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(s.parse()?))
    }
}

/// A single step along a path to an addressable container slot inside a [`DType`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FieldIdStep {
    /// A named field of a [`DType::Struct`].
    Struct(FieldName),
    /// The element of a [`DType::List`] or [`DType::FixedSizeList`].
    ListElement,
    /// The key of a [`DType::Map`].
    MapKey,
    /// The value of a [`DType::Map`].
    MapValue,
    /// A positional variant of a [`DType::Union`].
    UnionVariant(usize),
}

impl Display for FieldIdStep {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Struct(name) => write!(f, "{name}"),
            Self::ListElement => write!(f, "[]"),
            Self::MapKey => write!(f, "key"),
            Self::MapValue => write!(f, "value"),
            Self::UnionVariant(idx) => write!(f, "[{idx}]"),
        }
    }
}

/// A path from a file's root [`DType`] to a container slot addressed by a [`FieldId`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldIdPath(Arc<[FieldIdStep]>);

impl FieldIdPath {
    /// Creates a single-step path to a top-level struct field.
    pub fn from_name(name: impl Into<FieldName>) -> Self {
        Self(Arc::from([FieldIdStep::Struct(name.into())]))
    }

    /// Returns the steps that make up this path.
    pub fn parts(&self) -> &[FieldIdStep] {
        &self.0
    }
}

impl FromIterator<FieldIdStep> for FieldIdPath {
    fn from_iter<T: IntoIterator<Item = FieldIdStep>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl Display for FieldIdPath {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        for (i, step) in self.0.iter().enumerate() {
            match step {
                FieldIdStep::ListElement | FieldIdStep::UnionVariant(_) => write!(f, "{step}")?,
                _ if i == 0 => write!(f, "{step}")?,
                _ => write!(f, ".{step}")?,
            }
        }
        Ok(())
    }
}

/// File-level mapping between container slots of a root [`DType`] and optional [`FieldId`]s.
///
/// All present field IDs are guaranteed to be globally unique within the file schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldIds {
    slots: Arc<[Option<FieldId>]>,
}

impl FieldIds {
    /// Builds a [`FieldIds`] from pre-order slot assignments validated against `dtype`.
    pub fn from_pre_order(
        dtype: &DType,
        slots: impl IntoIterator<Item = Option<FieldId>>,
    ) -> VortexResult<Self> {
        let slots: Arc<[Option<FieldId>]> = slots.into_iter().collect();
        Self::validate_slot_count(dtype, slots.len())?;
        Self::from_slots_unchecked(slots)
    }

    /// Builds a [`FieldIds`] from raw pre-order `ids` and an optional LSB-first validity bitmask
    /// validated against `dtype`.
    ///
    /// When `validity` is `Some`, its length must be `ids.len().div_ceil(8)` and unused trailing
    /// bits must be 0. When `validity` is `None`, every entry in `ids` is present.
    pub fn from_raw_parts(
        dtype: &DType,
        ids: &[i32],
        validity: Option<&[u8]>,
    ) -> VortexResult<Self> {
        Self::validate_slot_count(dtype, ids.len())?;
        Self::from_validated_ids(ids, validity)
    }

    /// The caller validated the ID count against the dtype. The mapping below
    /// preserves that count, including slots whose validity bit is clear.
    fn from_validated_ids(ids: &[i32], validity: Option<&[u8]>) -> VortexResult<Self> {
        let slot_count = ids.len();
        if let Some(bitmap) = validity {
            let expected_len = slot_count.div_ceil(8);
            vortex_ensure_eq!(
                bitmap.len(),
                expected_len,
                "FieldIds validity bitmap length ({}) does not match expected length ({expected_len})",
                bitmap.len()
            );
            if !slot_count.is_multiple_of(8) {
                let trailing_mask = !((1u8 << (slot_count % 8)) - 1);
                let last_byte = bitmap[expected_len - 1];
                vortex_ensure!(
                    last_byte & trailing_mask == 0,
                    "FieldIds validity bitmap has non-zero trailing padding bits"
                );
            }
        }
        let slots: Arc<[Option<FieldId>]> = ids
            .iter()
            .enumerate()
            .map(|(idx, &raw)| {
                let is_valid = validity.is_none_or(|bm| ((bm[idx / 8] >> (idx % 8)) & 1) != 0);
                is_valid.then_some(FieldId::new(raw))
            })
            .collect();
        Self::from_slots_unchecked(slots)
    }

    /// Builds a [`FieldIds`] from `(path, id)` pairs resolved against `dtype`.
    ///
    /// Unmentioned slots default to `None`. Fails if any path does not exist in `dtype`, is
    /// ambiguous due to duplicate struct field names, is repeated, or assigns a duplicate
    /// [`FieldId`].
    pub fn from_paths<I>(dtype: &DType, entries: I) -> VortexResult<Self>
    where
        I: IntoIterator<Item = (FieldIdPath, FieldId)>,
    {
        let mut path_to_slot: HashMap<FieldIdPath, Option<usize>> = HashMap::new();
        let mut slot_count = 0usize;
        let mut path = Vec::new();
        walk_dtype_paths(dtype, &mut path, &mut |current_path| {
            let slot = slot_count;
            slot_count += 1;
            path_to_slot
                .entry(FieldIdPath(Arc::from(current_path)))
                .and_modify(|existing| *existing = None)
                .or_insert(Some(slot));
        });

        let mut slots = vec![None; slot_count];
        for (target_path, id) in entries {
            let Some(&maybe_slot) = path_to_slot.get(&target_path) else {
                vortex_bail!("Field path `{target_path}` does not exist in dtype {dtype}");
            };
            let Some(slot) = maybe_slot.filter(|_| is_unambiguous_path(dtype, &target_path)) else {
                vortex_bail!(
                    "Field path `{target_path}` is ambiguous because dtype {dtype} contains \
                     duplicate field names"
                );
            };
            if slots[slot].replace(id).is_some() {
                vortex_bail!("Duplicate field path `{target_path}` in FieldIds");
            }
        }

        Self::from_slots_unchecked(Arc::from(slots))
    }

    /// Extracts [`FieldIds`] from an Arrow [`Schema`] using [`VORTEX_FIELD_ID_ARROW_META_KEY`].
    ///
    /// Returns `Ok(None)` when no field in `schema` carries the metadata key.
    pub fn from_arrow_schema(schema: &Schema) -> VortexResult<Option<Self>> {
        Self::from_arrow_schema_with_key(schema, VORTEX_FIELD_ID_ARROW_META_KEY)
    }

    /// Extracts [`FieldIds`] from an Arrow [`Schema`] using a caller-specified Arrow field
    /// metadata key (for example, [`VORTEX_FIELD_ID_ARROW_META_KEY`] or `"PARQUET:field_id"`).
    ///
    /// Returns `Ok(None)` when no field in `schema` carries `key`.
    pub fn from_arrow_schema_with_key(schema: &Schema, key: &str) -> VortexResult<Option<Self>> {
        let mut slots = Vec::new();
        collect_arrow_fields(schema.fields(), key, &mut slots)?;
        if slots.iter().all(Option::is_none) {
            return Ok(None);
        }
        Ok(Some(Self::from_slots_unchecked(Arc::from(slots))?))
    }

    /// Returns a copy of `schema` with every present field ID stamped under
    /// [`VORTEX_FIELD_ID_ARROW_META_KEY`].
    pub fn apply_to_arrow_schema(&self, schema: &Schema) -> VortexResult<Schema> {
        self.apply_to_arrow_schema_with_key(schema, VORTEX_FIELD_ID_ARROW_META_KEY)
    }

    /// Returns a copy of `schema` with every present field ID stamped under `key`.
    pub fn apply_to_arrow_schema_with_key(
        &self,
        schema: &Schema,
        key: &str,
    ) -> VortexResult<Schema> {
        let mut cursor = 0usize;
        let fields = apply_arrow_fields(schema.fields(), &self.slots, &mut cursor, key)?;
        vortex_ensure_eq!(
            cursor,
            self.slots.len(),
            "FieldIds has {} slots, but Arrow schema has {cursor} slots",
            self.slots.len()
        );
        Ok(Schema::new_with_metadata(fields, schema.metadata().clone()))
    }

    /// Returns the raw pre-order slot slice.
    pub fn slots(&self) -> &[Option<FieldId>] {
        &self.slots
    }

    /// Returns the total number of container slots covered by this mapping.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns whether this mapping has zero slots.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Validates that this mapping's slot count matches `dtype`.
    pub fn validate_for_dtype(&self, dtype: &DType) -> VortexResult<()> {
        Self::validate_slot_count(dtype, self.slots.len())
    }

    fn validate_slot_count(dtype: &DType, actual: usize) -> VortexResult<()> {
        let Some(remaining) = remaining_slots(dtype, actual) else {
            vortex_bail!(
                "FieldIds slot count ({actual}) does not match dtype slot count (more than {actual})"
            );
        };
        let expected = actual - remaining;
        vortex_ensure_eq!(
            actual,
            expected,
            "FieldIds slot count ({actual}) does not match dtype slot count ({expected})"
        );
        Ok(())
    }

    /// Encodes this mapping as a FlatBuffers `FieldIds` table for [`FIELD_IDS_METADATA_KEY`].
    pub fn to_bytes(&self) -> VortexResult<ByteBuffer> {
        let mut fbb = FlatBufferBuilder::new();
        let raw_ids: Vec<i32> = self
            .slots
            .iter()
            .map(|id| id.map_or(0, FieldId::as_i32))
            .collect();
        let ids = fbb.create_vector(&raw_ids);

        let validity = self.slots.iter().any(Option::is_none).then(|| {
            let mut bitmap = vec![0u8; self.slots.len().div_ceil(8)];
            for (idx, id) in self.slots.iter().enumerate() {
                if id.is_some() {
                    bitmap[idx / 8] |= 1u8 << (idx % 8);
                }
            }
            fbb.create_vector(&bitmap)
        });

        let dense = fb::DenseFieldIds::create(
            &mut fbb,
            &fb::DenseFieldIdsArgs {
                ids: Some(ids),
                validity,
            },
        );
        let table = fb::FieldIds::create(
            &mut fbb,
            &fb::FieldIdsArgs {
                encoding_type: fb::FieldIdsEncoding::DenseFieldIds,
                encoding: Some(dense.as_union_value()),
            },
        );
        fbb.finish_minimal(table);
        Ok(ByteBuffer::copy_from_aligned(
            fbb.finished_data(),
            Alignment::new(4),
        ))
    }

    /// Decodes a FlatBuffers `FieldIds` buffer from [`FIELD_IDS_METADATA_KEY`] and validates it
    /// against `dtype`.
    pub fn from_bytes(bytes: &[u8], dtype: &DType) -> VortexResult<Self> {
        let fb_field_ids = root::<fb::FieldIds>(bytes)?;
        match fb_field_ids.encoding_type() {
            fb::FieldIdsEncoding::DenseFieldIds => {
                let dense = fb_field_ids
                    .encoding_as_dense_field_ids()
                    .ok_or_else(|| vortex_err!("FieldIds DenseFieldIds table is missing"))?;
                let ids = dense.ids();
                Self::validate_slot_count(dtype, ids.as_ref().map_or(0, |v| v.len()))?;
                let ids: Vec<i32> = ids.map(|v| v.iter().collect()).unwrap_or_default();
                let validity = dense.validity().map(|v| v.bytes());
                Self::from_validated_ids(&ids, validity)
            }
            fb::FieldIdsEncoding::NONE => {
                vortex_bail!("FieldIds table has no encoding")
            }
            other => {
                vortex_bail!(
                    "Unsupported FieldIds encoding variant {} (file may require a newer Vortex reader)",
                    other.0
                )
            }
        }
    }

    /// Looks up the [`FieldId`] assigned to `target_path` in `dtype`.
    ///
    /// Returns `None` if `target_path` is absent, has no assigned ID, or is ambiguous due to
    /// duplicate struct field names.
    pub fn id_for_path(&self, dtype: &DType, target_path: &FieldIdPath) -> Option<FieldId> {
        if !is_unambiguous_path(dtype, target_path) {
            return None;
        }
        let mut cursor = 0usize;
        let mut path = Vec::new();
        let mut found = None;
        walk_dtype_paths(dtype, &mut path, &mut |current_path| {
            if current_path == target_path.parts() {
                found = self.slots.get(cursor).copied().flatten();
            }
            cursor += 1;
        });
        found
    }

    /// Looks up the [`FieldIdPath`] in `dtype` that carries `target_id`.
    ///
    /// Returns `None` if `target_id` is absent or if its path in `dtype` is ambiguous due to
    /// duplicate struct field names.
    pub fn path_for_id(&self, dtype: &DType, target_id: FieldId) -> Option<FieldIdPath> {
        let target_slot = self.slots.iter().position(|id| *id == Some(target_id))?;
        let mut cursor = 0usize;
        let mut path = Vec::new();
        let mut found = None;
        walk_dtype_paths(dtype, &mut path, &mut |current_path| {
            if cursor == target_slot {
                found = Some(FieldIdPath(Arc::from(current_path)));
            }
            cursor += 1;
        });
        found.filter(|resolved| is_unambiguous_path(dtype, resolved))
    }

    /// Resolves a top-level struct column name in `dtype` from its [`FieldId`].
    ///
    /// Returns `None` if the field is shadowed by an earlier duplicate name in the top-level
    /// struct, since name-based projection would select the earlier column.
    pub fn top_level_field_name(&self, dtype: &DType, target_id: FieldId) -> Option<FieldName> {
        let sf = dtype.as_struct_fields_opt()?;
        let mut cursor = 0usize;
        for (idx, (name, field_dtype)) in sf.names().iter().zip(sf.fields()).enumerate() {
            let Some(&slot) = self.slots.get(cursor) else {
                break;
            };
            if slot == Some(target_id) {
                return (sf.find(name) == Some(idx)).then(|| name.clone());
            }
            let budget = self.slots.len() - (cursor + 1);
            let Some(remaining) = remaining_slots(&field_dtype, budget) else {
                break;
            };
            cursor += 1 + (budget - remaining);
        }
        None
    }

    /// Resolves a list of requested top-level [`FieldId`]s to the matching column names present
    /// in `dtype`, preserving request order and skipping IDs that are absent or shadowed by an
    /// earlier duplicate field name.
    pub fn resolve_top_level_names(
        &self,
        dtype: &DType,
        ids: impl IntoIterator<Item = FieldId>,
    ) -> Vec<FieldName> {
        let Some(sf) = dtype.as_struct_fields_opt() else {
            return Vec::new();
        };
        let mut by_id = HashMap::with_capacity(sf.nfields());
        let mut cursor = 0usize;
        for (idx, (name, field_dtype)) in sf.names().iter().zip(sf.fields()).enumerate() {
            let Some(&slot) = self.slots.get(cursor) else {
                break;
            };
            if let Some(id) = slot
                && sf.find(name) == Some(idx)
            {
                by_id.insert(id, name);
            }
            let budget = self.slots.len() - (cursor + 1);
            let Some(remaining) = remaining_slots(&field_dtype, budget) else {
                break;
            };
            cursor += 1 + (budget - remaining);
        }
        ids.into_iter()
            .filter_map(|id| by_id.get(&id).map(|name| (*name).clone()))
            .collect()
    }

    fn from_slots_unchecked(slots: Arc<[Option<FieldId>]>) -> VortexResult<Self> {
        let mut seen = HashSet::with_capacity(slots.len());
        for id in slots.iter().flatten() {
            if !seen.insert(*id) {
                vortex_bail!("Duplicate field ID {id} in FieldIds");
            }
        }
        Ok(Self { slots })
    }
}

/// Spend one slot per occurrence, even when fields share a child dtype.
/// Stop at the first slot without an ID instead of expanding the remaining tree.
fn remaining_slots(dtype: &DType, budget: usize) -> Option<usize> {
    match dtype {
        DType::Struct(sf, _) => sf.fields().try_fold(budget, |left, child| {
            remaining_slots(&child, left.checked_sub(1)?)
        }),
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => {
            remaining_slots(elem, budget.checked_sub(1)?)
        }
        DType::Map(map, _) => {
            let left = remaining_slots(&map.key_dtype(), budget.checked_sub(2)?)?;
            remaining_slots(&map.value_dtype(), left)
        }
        DType::Union(variants, _) => variants.variants().try_fold(budget, |left, child| {
            remaining_slots(&child, left.checked_sub(1)?)
        }),
        DType::Extension(ext) => remaining_slots(ext.storage_dtype(), budget),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Variant(_) => Some(budget),
    }
}

fn is_unambiguous_path(dtype: &DType, path: &FieldIdPath) -> bool {
    let mut current = dtype.clone();
    for step in path.parts() {
        while let DType::Extension(ext) = current {
            current = ext.storage_dtype().clone();
        }
        match (step, &current) {
            (FieldIdStep::Struct(name), DType::Struct(sf, _)) => {
                let mut matched = None;
                for (idx, field_name) in sf.names().iter().enumerate() {
                    if field_name == name {
                        if matched.is_some() {
                            return false;
                        }
                        matched = Some(idx);
                    }
                }
                let Some(idx) = matched else {
                    return false;
                };
                let Some(next) = sf.field_by_index(idx) else {
                    return false;
                };
                current = next;
            }
            (FieldIdStep::ListElement, DType::List(elem, _) | DType::FixedSizeList(elem, ..)) => {
                current = elem.as_ref().clone();
            }
            (FieldIdStep::MapKey, DType::Map(map, _)) => {
                current = map.key_dtype();
            }
            (FieldIdStep::MapValue, DType::Map(map, _)) => {
                current = map.value_dtype();
            }
            (FieldIdStep::UnionVariant(idx), DType::Union(variants, _)) => {
                let Some(next) = variants.variants().nth(*idx) else {
                    return false;
                };
                current = next;
            }
            _ => return false,
        }
    }
    true
}

fn walk_dtype_paths(
    dtype: &DType,
    path: &mut Vec<FieldIdStep>,
    visit: &mut impl FnMut(&[FieldIdStep]),
) {
    match dtype {
        DType::Struct(sf, _) => {
            for (name, field_dtype) in sf.names().iter().zip(sf.fields()) {
                path.push(FieldIdStep::Struct(name.clone()));
                visit(path);
                walk_dtype_paths(&field_dtype, path, visit);
                path.pop();
            }
        }
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => {
            path.push(FieldIdStep::ListElement);
            visit(path);
            walk_dtype_paths(elem, path, visit);
            path.pop();
        }
        DType::Map(map, _) => {
            path.push(FieldIdStep::MapKey);
            visit(path);
            walk_dtype_paths(&map.key_dtype(), path, visit);
            path.pop();

            path.push(FieldIdStep::MapValue);
            visit(path);
            walk_dtype_paths(&map.value_dtype(), path, visit);
            path.pop();
        }
        DType::Union(variants, _) => {
            for (idx, variant_dtype) in variants.variants().enumerate() {
                path.push(FieldIdStep::UnionVariant(idx));
                visit(path);
                walk_dtype_paths(&variant_dtype, path, visit);
                path.pop();
            }
        }
        DType::Extension(ext) => walk_dtype_paths(ext.storage_dtype(), path, visit),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Variant(_) => {}
    }
}

fn is_arrow_variant_field(field: &Field) -> bool {
    field
        .metadata()
        .get("ARROW:extension:name")
        .map(String::as_str)
        == Some("arrow.parquet.variant")
}

fn parse_arrow_field_id(field: &Field, key: &str) -> VortexResult<Option<FieldId>> {
    let Some(raw) = field.metadata().get(key) else {
        return Ok(None);
    };
    let id = raw.parse::<FieldId>().map_err(|err| {
        vortex_err!(
            "Invalid `{key}` metadata value {raw:?} on Arrow field `{}`: {err}",
            field.name()
        )
    })?;
    Ok(Some(id))
}

fn collect_arrow_field(
    field: &Field,
    key: &str,
    out: &mut Vec<Option<FieldId>>,
) -> VortexResult<()> {
    out.push(parse_arrow_field_id(field, key)?);
    if !is_arrow_variant_field(field) {
        collect_arrow_data_type(field.data_type(), key, out)?;
    }
    Ok(())
}

fn collect_arrow_fields(
    fields: &Fields,
    key: &str,
    out: &mut Vec<Option<FieldId>>,
) -> VortexResult<()> {
    for field in fields.iter() {
        collect_arrow_field(field.as_ref(), key, out)?;
    }
    Ok(())
}

fn collect_arrow_data_type(
    data_type: &DataType,
    key: &str,
    out: &mut Vec<Option<FieldId>>,
) -> VortexResult<()> {
    match data_type {
        DataType::Struct(fields) => collect_arrow_fields(fields, key, out),
        DataType::List(elem)
        | DataType::LargeList(elem)
        | DataType::ListView(elem)
        | DataType::LargeListView(elem)
        | DataType::FixedSizeList(elem, _) => collect_arrow_field(elem.as_ref(), key, out),
        DataType::Map(entries, _) => {
            let DataType::Struct(fields) = entries.data_type() else {
                vortex_bail!(
                    "Arrow map entries field must have Struct type, got {:?}",
                    entries.data_type()
                );
            };
            vortex_ensure_eq!(
                fields.len(),
                2,
                "Arrow map entries struct must contain exactly two fields"
            );
            collect_arrow_fields(fields, key, out)
        }
        DataType::Union(union_fields, _) => {
            for (_, field) in union_fields.iter() {
                collect_arrow_field(field.as_ref(), key, out)?;
            }
            Ok(())
        }
        DataType::Dictionary(_, value_type) => collect_arrow_data_type(value_type, key, out),
        DataType::RunEndEncoded(_, value_field) if !is_arrow_variant_field(value_field) => {
            collect_arrow_data_type(value_field.data_type(), key, out)
        }
        _ => Ok(()),
    }
}

fn next_slot(slots: &[Option<FieldId>], cursor: &mut usize) -> VortexResult<Option<FieldId>> {
    let slot = slots.get(*cursor).copied().ok_or_else(|| {
        vortex_err!(
            "Arrow schema has more container slots than FieldIds ({})",
            slots.len()
        )
    })?;
    *cursor += 1;
    Ok(slot)
}

fn stamp_arrow_field(field: &Field, id: Option<FieldId>, key: &str, data_type: DataType) -> Field {
    let mut updated = field.clone().with_data_type(data_type);
    match id {
        Some(id) => {
            updated
                .metadata_mut()
                .insert(key.to_owned(), id.to_string());
        }
        None => {
            updated.metadata_mut().remove(key);
        }
    }
    updated
}

fn apply_arrow_fields(
    fields: &Fields,
    slots: &[Option<FieldId>],
    cursor: &mut usize,
    key: &str,
) -> VortexResult<Fields> {
    fields
        .iter()
        .map(|field| apply_arrow_child_field(field, slots, cursor, key))
        .collect::<VortexResult<Vec<_>>>()
        .map(Fields::from)
}

fn apply_arrow_data_type(
    data_type: &DataType,
    slots: &[Option<FieldId>],
    cursor: &mut usize,
    key: &str,
) -> VortexResult<DataType> {
    match data_type {
        DataType::Struct(fields) => Ok(DataType::Struct(apply_arrow_fields(
            fields, slots, cursor, key,
        )?)),
        DataType::List(elem) => Ok(DataType::List(apply_arrow_child_field(
            elem, slots, cursor, key,
        )?)),
        DataType::LargeList(elem) => Ok(DataType::LargeList(apply_arrow_child_field(
            elem, slots, cursor, key,
        )?)),
        DataType::ListView(elem) => Ok(DataType::ListView(apply_arrow_child_field(
            elem, slots, cursor, key,
        )?)),
        DataType::LargeListView(elem) => Ok(DataType::LargeListView(apply_arrow_child_field(
            elem, slots, cursor, key,
        )?)),
        DataType::FixedSizeList(elem, size) => Ok(DataType::FixedSizeList(
            apply_arrow_child_field(elem, slots, cursor, key)?,
            *size,
        )),
        DataType::Map(entries, keys_sorted) => {
            let DataType::Struct(fields) = entries.data_type() else {
                vortex_bail!(
                    "Arrow map entries field must have Struct type, got {:?}",
                    entries.data_type()
                );
            };
            vortex_ensure_eq!(
                fields.len(),
                2,
                "Arrow map entries struct must contain exactly two fields"
            );
            let new_fields = apply_arrow_fields(fields, slots, cursor, key)?;
            let new_entries = Arc::new(
                entries
                    .as_ref()
                    .clone()
                    .with_data_type(DataType::Struct(new_fields)),
            );
            Ok(DataType::Map(new_entries, *keys_sorted))
        }
        DataType::Union(union_fields, mode) => {
            let mut new_fields = Vec::with_capacity(union_fields.len());
            for (type_id, field) in union_fields.iter() {
                let updated = apply_arrow_child_field(field, slots, cursor, key)?;
                new_fields.push((type_id, updated));
            }
            let union_fields: UnionFields = new_fields.into_iter().collect();
            Ok(DataType::Union(union_fields, *mode))
        }
        DataType::Dictionary(key_type, value_type) => Ok(DataType::Dictionary(
            key_type.clone(),
            Box::new(apply_arrow_data_type(value_type, slots, cursor, key)?),
        )),
        DataType::RunEndEncoded(run_ends, value_field) if !is_arrow_variant_field(value_field) => {
            let new_dt = apply_arrow_data_type(value_field.data_type(), slots, cursor, key)?;
            Ok(DataType::RunEndEncoded(
                Arc::clone(run_ends),
                Arc::new(value_field.as_ref().clone().with_data_type(new_dt)),
            ))
        }
        other => Ok(other.clone()),
    }
}

fn apply_arrow_child_field(
    field: &Arc<Field>,
    slots: &[Option<FieldId>],
    cursor: &mut usize,
    key: &str,
) -> VortexResult<Arc<Field>> {
    let id = next_slot(slots, cursor)?;
    let data_type = if is_arrow_variant_field(field.as_ref()) {
        field.data_type().clone()
    } else {
        apply_arrow_data_type(field.data_type(), slots, cursor, key)?
    };
    Ok(Arc::new(stamp_arrow_field(
        field.as_ref(),
        id,
        key,
        data_type,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::Schema;
    use arrow_schema::UnionFields;
    use arrow_schema::UnionMode;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::test_harness::check_metadata;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::registry::CachedId;

    use super::*;

    #[test]
    fn shared_subtrees_stop_at_the_supplied_slot_count() {
        let mut dtype = DType::Null;
        for depth in 0..30 {
            let list = DType::List(Arc::new(dtype), Nullability::Nullable);
            dtype = DType::Struct(
                StructFields::from_iter([("a", list.clone()), ("b", list)]),
                Nullability::NonNullable,
            );
            if depth == 0 {
                assert_eq!(remaining_slots(&dtype, 4), Some(0));
                assert_eq!(remaining_slots(&dtype, 3), None);
            }
        }
        assert!(FieldIds::from_raw_parts(&dtype, &[], None).is_err());
        assert!(FieldIds::from_raw_parts(&dtype, &[1, 2], None).is_err());
    }

    fn sample_nested_dtype() -> VortexResult<DType> {
        let inner = DType::Struct(
            StructFields::from_iter([
                ("x", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("y", DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::Nullable,
        );
        let list_of_struct = DType::List(Arc::new(inner), Nullability::Nullable);
        let map = DType::map(
            DType::Utf8(Nullability::NonNullable),
            DType::Primitive(PType::I64, Nullability::Nullable),
            false,
            Nullability::Nullable,
        )?;
        Ok(DType::Struct(
            StructFields::from_iter([
                ("id", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("items", list_of_struct),
                ("attrs", map),
            ]),
            Nullability::NonNullable,
        ))
    }

    #[test]
    fn round_trip_dense_and_partial_flatbuffer() -> VortexResult<()> {
        let dtype = sample_nested_dtype()?;
        // Slots: id(1), items(2), items[](3), items[].x(4), items[].y(5), attrs(6), attrs.key(7), attrs.value(8)
        let dense = FieldIds::from_pre_order(&dtype, (1..=8).map(|i| Some(FieldId::new(i))))?;
        let dense_bytes = dense.to_bytes()?;
        let dense_fb = root::<fb::FieldIds>(&dense_bytes)?;
        assert_eq!(
            dense_fb.encoding_type(),
            fb::FieldIdsEncoding::DenseFieldIds
        );
        let dense_inner = dense_fb
            .encoding_as_dense_field_ids()
            .ok_or_else(|| vortex_err!("missing DenseFieldIds"))?;
        assert!(dense_inner.validity().is_none());
        assert_eq!(dense_inner.ids().map(|v| v.len()), Some(8));
        assert_eq!(FieldIds::from_bytes(&dense_bytes, &dtype)?, dense);

        let partial = FieldIds::from_pre_order(
            &dtype,
            [
                Some(FieldId::new(10)),
                Some(FieldId::new(20)),
                None,
                Some(FieldId::new(40)),
                None,
                Some(FieldId::new(60)),
                Some(FieldId::new(70)),
                Some(FieldId::new(80)),
            ],
        )?;
        let partial_bytes = partial.to_bytes()?;
        let partial_fb = root::<fb::FieldIds>(&partial_bytes)?;
        let partial_inner = partial_fb
            .encoding_as_dense_field_ids()
            .ok_or_else(|| vortex_err!("missing DenseFieldIds"))?;
        assert_eq!(partial_inner.validity().map(|v| v.len()), Some(1));
        assert_eq!(FieldIds::from_bytes(&partial_bytes, &dtype)?, partial);
        Ok(())
    }

    #[test]
    fn path_and_id_lookups() -> VortexResult<()> {
        let dtype = sample_nested_dtype()?;
        let items_x_path = FieldIdPath::from_iter([
            FieldIdStep::Struct("items".into()),
            FieldIdStep::ListElement,
            FieldIdStep::Struct("x".into()),
        ]);
        let attrs_val_path =
            FieldIdPath::from_iter([FieldIdStep::Struct("attrs".into()), FieldIdStep::MapValue]);
        let field_ids = FieldIds::from_paths(
            &dtype,
            [
                (FieldIdPath::from_name("id"), FieldId::new(1)),
                (FieldIdPath::from_name("attrs"), FieldId::new(6)),
                (items_x_path.clone(), FieldId::new(4)),
                (attrs_val_path.clone(), FieldId::new(8)),
            ],
        )?;

        assert_eq!(
            field_ids.id_for_path(&dtype, &items_x_path),
            Some(FieldId::new(4))
        );
        assert_eq!(
            field_ids.path_for_id(&dtype, FieldId::new(4)),
            Some(items_x_path)
        );
        assert_eq!(
            field_ids.path_for_id(&dtype, FieldId::new(8)),
            Some(attrs_val_path)
        );
        assert_eq!(
            field_ids.top_level_field_name(&dtype, FieldId::new(6)),
            Some(FieldName::from("attrs"))
        );
        assert_eq!(
            field_ids.top_level_field_name(&dtype, FieldId::new(4)),
            None
        );
        assert_eq!(
            field_ids.resolve_top_level_names(
                &dtype,
                [FieldId::new(6), FieldId::new(999), FieldId::new(1)]
            ),
            vec![FieldName::from("attrs"), FieldName::from("id")]
        );
        Ok(())
    }

    #[test]
    fn rejects_corrupt_wire_inputs() -> VortexResult<()> {
        let dtype = sample_nested_dtype()?;
        let valid = FieldIds::from_pre_order(&dtype, (1..=8).map(|i| Some(FieldId::new(i))))?;
        let bytes = valid.to_bytes()?;

        // Truncated FlatBuffer
        assert!(FieldIds::from_bytes(&bytes[..bytes.len() - 1], &dtype).is_err());

        // Duplicate field IDs
        assert!(
            FieldIds::from_pre_order(
                &dtype,
                [1, 2, 3, 4, 5, 6, 7, 1].map(|i| Some(FieldId::new(i)))
            )
            .is_err()
        );

        // Non-zero trailing validity padding bits (on a 3-slot dtype)
        let small = DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("c", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ]),
            Nullability::NonNullable,
        );
        let mut fbb = FlatBufferBuilder::new();
        let ids = fbb.create_vector(&[1i32, 0, 3]);
        let bad_validity = fbb.create_vector(&[0b1000_0101u8]);
        let dense = fb::DenseFieldIds::create(
            &mut fbb,
            &fb::DenseFieldIdsArgs {
                ids: Some(ids),
                validity: Some(bad_validity),
            },
        );
        let table = fb::FieldIds::create(
            &mut fbb,
            &fb::FieldIdsArgs {
                encoding_type: fb::FieldIdsEncoding::DenseFieldIds,
                encoding: Some(dense.as_union_value()),
            },
        );
        fbb.finish_minimal(table);
        assert!(FieldIds::from_bytes(fbb.finished_data(), &small).is_err());

        // Wrong validity bitmap byte length
        let mut fbb = FlatBufferBuilder::new();
        let ids = fbb.create_vector(&[1i32, 2, 3]);
        let wrong_len = fbb.create_vector(&[0b0000_0111u8, 0u8]);
        let dense = fb::DenseFieldIds::create(
            &mut fbb,
            &fb::DenseFieldIdsArgs {
                ids: Some(ids),
                validity: Some(wrong_len),
            },
        );
        let table = fb::FieldIds::create(
            &mut fbb,
            &fb::FieldIdsArgs {
                encoding_type: fb::FieldIdsEncoding::DenseFieldIds,
                encoding: Some(dense.as_union_value()),
            },
        );
        fbb.finish_minimal(table);
        assert!(FieldIds::from_bytes(fbb.finished_data(), &small).is_err());

        // Unknown future FieldIdsEncoding union variant fails explicitly
        let mut fbb = FlatBufferBuilder::new();
        let empty = fb::DenseFieldIds::create(&mut fbb, &fb::DenseFieldIdsArgs::default());
        let table = fb::FieldIds::create(
            &mut fbb,
            &fb::FieldIdsArgs {
                encoding_type: fb::FieldIdsEncoding(99),
                encoding: Some(empty.as_union_value()),
            },
        );
        fbb.finish_minimal(table);
        let err = FieldIds::from_bytes(fbb.finished_data(), &small)
            .expect_err("unknown FieldIdsEncoding variant must fail");
        assert!(
            err.to_string()
                .contains("Unsupported FieldIds encoding variant 99"),
            "unexpected error: {err}"
        );

        // Missing encoding (NONE) fails explicitly
        let mut fbb = FlatBufferBuilder::new();
        let table = fb::FieldIds::create(&mut fbb, &fb::FieldIdsArgs::default());
        fbb.finish_minimal(table);
        assert!(FieldIds::from_bytes(fbb.finished_data(), &small).is_err());

        Ok(())
    }

    #[test]
    fn run_end_encoded_variant_has_no_internal_slots() -> VortexResult<()> {
        let storage = Fields::from(vec![
            Field::new("metadata", DataType::Binary, false),
            Field::new("value", DataType::Binary, true),
        ]);
        let mut values = Field::new("values", DataType::Struct(storage), true);
        values.metadata_mut().insert(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        );
        let encoded = DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(values),
        );
        let mut field = Field::new("events", encoded, true);
        field
            .metadata_mut()
            .insert(VORTEX_FIELD_ID_ARROW_META_KEY.to_owned(), "7".to_owned());
        let schema = Schema::new(vec![field]);
        let ids = FieldIds::from_arrow_schema(&schema)?.vortex_expect("field ID");
        assert_eq!(ids.slots(), &[Some(FieldId::new(7))]);
        assert_eq!(ids.apply_to_arrow_schema(&schema)?, schema);
        Ok(())
    }

    #[test]
    fn arrow_schema_round_trip_and_custom_key() -> VortexResult<()> {
        fn with_id(mut field: Field, key: &str, id: i32) -> Field {
            field.metadata_mut().insert(key.to_owned(), id.to_string());
            field
        }

        let entries = Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                with_id(
                    Field::new("key", DataType::Utf8, false),
                    "vortex:field_id",
                    5,
                ),
                with_id(
                    Field::new("value", DataType::Int64, true),
                    "vortex:field_id",
                    6,
                ),
            ])),
            false,
        );
        let arrow_schema = Schema::new(vec![
            with_id(
                Field::new("id", DataType::Int64, false),
                "vortex:field_id",
                1,
            ),
            with_id(
                Field::new(
                    "tags",
                    DataType::List(Arc::new(with_id(
                        Field::new("item", DataType::Utf8, true),
                        "vortex:field_id",
                        3,
                    ))),
                    true,
                ),
                "vortex:field_id",
                2,
            ),
            with_id(
                Field::new("attrs", DataType::Map(Arc::new(entries), false), true),
                "vortex:field_id",
                4,
            ),
            Field::new("_pos", DataType::Int64, false),
        ]);

        let extracted = FieldIds::from_arrow_schema(&arrow_schema)?
            .ok_or_else(|| vortex_err!("expected field IDs"))?;
        assert_eq!(
            extracted.slots(),
            &[
                Some(FieldId::new(1)),
                Some(FieldId::new(2)),
                Some(FieldId::new(3)),
                Some(FieldId::new(4)),
                Some(FieldId::new(5)),
                Some(FieldId::new(6)),
                None,
            ]
        );

        // Strip metadata, re-apply, and verify exact match (including PARQUET:field_id custom key).
        let plain_entries = Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Int64, true),
            ])),
            false,
        );
        let plain_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
            Field::new("attrs", DataType::Map(Arc::new(plain_entries), false), true),
            Field::new("_pos", DataType::Int64, false),
        ]);

        assert!(FieldIds::from_arrow_schema(&plain_schema)?.is_none());
        let restored = extracted.apply_to_arrow_schema(&plain_schema)?;
        assert_eq!(restored, arrow_schema);

        let parquet_restored =
            extracted.apply_to_arrow_schema_with_key(&plain_schema, "PARQUET:field_id")?;
        assert_eq!(
            FieldIds::from_arrow_schema_with_key(&parquet_restored, "PARQUET:field_id")?,
            Some(extracted)
        );
        Ok(())
    }

    #[test]
    fn apply_partial_mapping_clears_stale_field_ids() -> VortexResult<()> {
        let mut field_a = Field::new("a", DataType::Int32, false);
        field_a
            .metadata_mut()
            .insert("vortex:field_id".to_owned(), "1".to_owned());
        field_a
            .metadata_mut()
            .insert("custom".to_owned(), "keep_a".to_owned());
        let mut field_b = Field::new("b", DataType::Int32, false);
        field_b
            .metadata_mut()
            .insert("vortex:field_id".to_owned(), "2".to_owned());
        field_b
            .metadata_mut()
            .insert("custom".to_owned(), "keep_b".to_owned());
        let existing_schema = Schema::new(vec![field_a, field_b]);
        let dtype = DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ]),
            Nullability::NonNullable,
        );
        let partial = FieldIds::from_pre_order(&dtype, [Some(FieldId::new(2)), None])?;

        let updated = partial.apply_to_arrow_schema(&existing_schema)?;
        assert_eq!(
            updated.field(0).metadata().get("vortex:field_id"),
            Some(&"2".to_owned())
        );
        assert_eq!(
            updated.field(0).metadata().get("custom"),
            Some(&"keep_a".to_owned())
        );
        assert_eq!(updated.field(1).metadata().get("vortex:field_id"), None);
        assert_eq!(
            updated.field(1).metadata().get("custom"),
            Some(&"keep_b".to_owned())
        );
        assert_eq!(FieldIds::from_arrow_schema(&updated)?, Some(partial));
        Ok(())
    }

    #[test]
    fn nested_fixed_size_list_union_and_extension_storage_round_trip() -> VortexResult<()> {
        let fsl_elem_dtype = DType::Struct(
            StructFields::from_iter([(
                "k",
                DType::Primitive(PType::I32, Nullability::NonNullable),
            )]),
            Nullability::Nullable,
        );
        let fsl_dtype = DType::FixedSizeList(Arc::new(fsl_elem_dtype), 2, Nullability::Nullable);

        let union_variants = UnionVariants::try_new(
            FieldNames::from(["first", "second"]),
            vec![
                DType::Utf8(Nullability::Nullable),
                DType::Struct(
                    StructFields::from_iter([(
                        "v",
                        DType::Primitive(PType::I64, Nullability::Nullable),
                    )]),
                    Nullability::Nullable,
                ),
            ],
            vec![10, 2],
        )?;
        let union_dtype = DType::Union(union_variants, Nullability::NonNullable);

        let ext_storage = DType::Struct(
            StructFields::from_iter([
                (
                    "lat",
                    DType::Primitive(PType::F64, Nullability::NonNullable),
                ),
                (
                    "lon",
                    DType::Primitive(PType::F64, Nullability::NonNullable),
                ),
            ]),
            Nullability::Nullable,
        );
        static TEST_POINT_ID: CachedId = CachedId::new("test.point");
        let ext_dtype = DType::Extension(ForeignExtDType::from_parts(
            *TEST_POINT_ID,
            Vec::new(),
            ext_storage,
        )?);

        let dtype = DType::Struct(
            StructFields::from_iter([
                ("vec", fsl_dtype),
                ("choice", union_dtype),
                ("loc", ext_dtype),
            ]),
            Nullability::NonNullable,
        );

        // Pre-order slots:
        // 0: vec (1), 1: vec[] (2), 2: vec[].k (3),
        // 3: choice (4), 4: choice[0] (5), 5: choice[1] (6), 6: choice[1].v (7),
        // 7: loc (8), 8: loc.lat (9), 9: loc.lon (10)
        let expected_paths = [
            (FieldIdPath::from_name("vec"), FieldId::new(1)),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("vec".into()),
                    FieldIdStep::ListElement,
                ]),
                FieldId::new(2),
            ),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("vec".into()),
                    FieldIdStep::ListElement,
                    FieldIdStep::Struct("k".into()),
                ]),
                FieldId::new(3),
            ),
            (FieldIdPath::from_name("choice"), FieldId::new(4)),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("choice".into()),
                    FieldIdStep::UnionVariant(0),
                ]),
                FieldId::new(5),
            ),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("choice".into()),
                    FieldIdStep::UnionVariant(1),
                ]),
                FieldId::new(6),
            ),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("choice".into()),
                    FieldIdStep::UnionVariant(1),
                    FieldIdStep::Struct("v".into()),
                ]),
                FieldId::new(7),
            ),
            (FieldIdPath::from_name("loc"), FieldId::new(8)),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("loc".into()),
                    FieldIdStep::Struct("lat".into()),
                ]),
                FieldId::new(9),
            ),
            (
                FieldIdPath::from_iter([
                    FieldIdStep::Struct("loc".into()),
                    FieldIdStep::Struct("lon".into()),
                ]),
                FieldId::new(10),
            ),
        ];

        let from_paths = FieldIds::from_paths(&dtype, expected_paths.clone())?;
        let from_pre_order =
            FieldIds::from_pre_order(&dtype, (1..=10).map(|i| Some(FieldId::new(i))))?;
        assert_eq!(from_paths, from_pre_order);
        assert_eq!(
            FieldIds::from_bytes(&from_paths.to_bytes()?, &dtype)?,
            from_paths
        );

        for (path, id) in &expected_paths {
            assert_eq!(from_paths.id_for_path(&dtype, path), Some(*id));
            assert_eq!(from_paths.path_for_id(&dtype, *id).as_ref(), Some(path));
        }

        // Mirror the exact schema in Arrow (including non-consecutive Union type IDs [10, 2]
        // and an extension field over Struct storage) and verify apply + extract agree on every
        // nested field.
        let union_fields: UnionFields = [
            (10i8, Arc::new(Field::new("first", DataType::Utf8, true))),
            (
                2i8,
                Arc::new(Field::new(
                    "second",
                    DataType::Struct(Fields::from(vec![Field::new("v", DataType::Int64, true)])),
                    true,
                )),
            ),
        ]
        .into_iter()
        .collect();
        let mut ext_field = Field::new(
            "loc",
            DataType::Struct(Fields::from(vec![
                Field::new("lat", DataType::Float64, false),
                Field::new("lon", DataType::Float64, false),
            ])),
            true,
        );
        ext_field
            .metadata_mut()
            .insert("ARROW:extension:name".to_owned(), "test.point".to_owned());

        let arrow_schema = Schema::new(vec![
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new(
                        "item",
                        DataType::Struct(Fields::from(vec![Field::new(
                            "k",
                            DataType::Int32,
                            false,
                        )])),
                        true,
                    )),
                    2,
                ),
                true,
            ),
            Field::new(
                "choice",
                DataType::Union(union_fields, UnionMode::Sparse),
                false,
            ),
            ext_field,
        ]);

        let annotated = from_paths.apply_to_arrow_schema(&arrow_schema)?;
        assert_eq!(FieldIds::from_arrow_schema(&annotated)?, Some(from_paths));

        // Verify each nested Arrow field carries the exact expected ID.
        fn id_of(f: &Field) -> Option<&str> {
            f.metadata()
                .get(VORTEX_FIELD_ID_ARROW_META_KEY)
                .map(String::as_str)
        }
        assert_eq!(id_of(annotated.field(0)), Some("1"));
        let DataType::FixedSizeList(fsl_item, 2) = annotated.field(0).data_type() else {
            vortex_bail!("expected FixedSizeList");
        };
        assert_eq!(id_of(fsl_item), Some("2"));
        let DataType::Struct(fsl_fields) = fsl_item.data_type() else {
            vortex_bail!("expected Struct inside FixedSizeList");
        };
        assert_eq!(id_of(&fsl_fields[0]), Some("3"));

        assert_eq!(id_of(annotated.field(1)), Some("4"));
        let DataType::Union(u_fields, _) = annotated.field(1).data_type() else {
            vortex_bail!("expected Union");
        };
        let u_vec: Vec<_> = u_fields.iter().collect();
        assert_eq!(u_vec[0].0, 10);
        assert_eq!(id_of(u_vec[0].1), Some("5"));
        assert_eq!(u_vec[1].0, 2);
        assert_eq!(id_of(u_vec[1].1), Some("6"));
        let DataType::Struct(u_second_fields) = u_vec[1].1.data_type() else {
            vortex_bail!("expected Struct inside Union");
        };
        assert_eq!(id_of(&u_second_fields[0]), Some("7"));

        assert_eq!(id_of(annotated.field(2)), Some("8"));
        let DataType::Struct(ext_fields) = annotated.field(2).data_type() else {
            vortex_bail!("expected Struct extension storage");
        };
        assert_eq!(id_of(&ext_fields[0]), Some("9"));
        assert_eq!(id_of(&ext_fields[1]), Some("10"));

        Ok(())
    }

    #[test]
    fn duplicate_struct_names_reject_ambiguous_paths_and_shadowed_resolutions() -> VortexResult<()>
    {
        let dup_dtype = DType::Struct(
            StructFields::from_iter([
                ("x", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("x", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("y", DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::NonNullable,
        );

        let err =
            FieldIds::from_paths(&dup_dtype, [(FieldIdPath::from_name("x"), FieldId::new(1))])
                .expect_err("ambiguous duplicate field path must be rejected");
        assert!(err.to_string().contains("ambiguous"), "{err}");

        // Non-ambiguous paths in the same struct still succeed.
        let y_only =
            FieldIds::from_paths(&dup_dtype, [(FieldIdPath::from_name("y"), FieldId::new(3))])?;
        assert_eq!(y_only.slots(), &[None, None, Some(FieldId::new(3))]);

        // Positional pre-order IDs still work, while name-based lookups refuse shadowed slots.
        let ids = FieldIds::from_pre_order(
            &dup_dtype,
            [
                Some(FieldId::new(1)),
                Some(FieldId::new(2)),
                Some(FieldId::new(3)),
            ],
        )?;
        assert_eq!(
            ids.id_for_path(&dup_dtype, &FieldIdPath::from_name("x")),
            None
        );
        assert_eq!(
            ids.id_for_path(&dup_dtype, &FieldIdPath::from_name("y")),
            Some(FieldId::new(3))
        );
        assert_eq!(ids.path_for_id(&dup_dtype, FieldId::new(1)), None);
        assert_eq!(ids.path_for_id(&dup_dtype, FieldId::new(2)), None);
        assert_eq!(
            ids.path_for_id(&dup_dtype, FieldId::new(3)),
            Some(FieldIdPath::from_name("y"))
        );
        assert_eq!(
            ids.top_level_field_name(&dup_dtype, FieldId::new(1)),
            Some(FieldName::from("x"))
        );
        assert_eq!(ids.top_level_field_name(&dup_dtype, FieldId::new(2)), None);
        assert_eq!(
            ids.resolve_top_level_names(
                &dup_dtype,
                [FieldId::new(2), FieldId::new(1), FieldId::new(3)]
            ),
            vec![FieldName::from("x"), FieldName::from("y")]
        );

        // Nested fields under a duplicated struct name are also ambiguous by name.
        let nested_dup = DType::Struct(
            StructFields::from_iter([
                (
                    "a",
                    DType::Struct(
                        StructFields::from_iter([(
                            "x",
                            DType::Primitive(PType::I32, Nullability::NonNullable),
                        )]),
                        Nullability::NonNullable,
                    ),
                ),
                (
                    "a",
                    DType::Struct(
                        StructFields::from_iter([(
                            "y",
                            DType::Primitive(PType::I64, Nullability::NonNullable),
                        )]),
                        Nullability::NonNullable,
                    ),
                ),
            ]),
            Nullability::NonNullable,
        );
        let a_y = FieldIdPath::from_iter([
            FieldIdStep::Struct("a".into()),
            FieldIdStep::Struct("y".into()),
        ]);
        assert!(FieldIds::from_paths(&nested_dup, [(a_y.clone(), FieldId::new(4))]).is_err());
        let nested_ids =
            FieldIds::from_pre_order(&nested_dup, (1..=4).map(|i| Some(FieldId::new(i))))?;
        assert_eq!(nested_ids.id_for_path(&nested_dup, &a_y), None);
        assert_eq!(nested_ids.path_for_id(&nested_dup, FieldId::new(4)), None);
        Ok(())
    }

    #[test]
    fn field_ids_wire_golden() -> VortexResult<()> {
        let dtype = DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I64, Nullability::Nullable)),
                ("c", DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::NonNullable,
        );
        let partial =
            FieldIds::from_pre_order(&dtype, [Some(FieldId::new(1)), None, Some(FieldId::new(3))])?;
        let bytes = partial.to_bytes()?;
        check_metadata("field_ids.metadata", bytes.as_slice());
        assert_eq!(FieldIds::from_bytes(bytes.as_slice(), &dtype)?, partial);
        Ok(())
    }
}
