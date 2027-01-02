// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Verbatim metadata conversion between Apache Arrow [`ArrowSchema`] and Vortex [`VortexSchema`].
//!
//! Converting through [`DType`] alone drops Arrow schema metadata and per-field metadata. The
//! [`ArrowSession`] methods in this module preserve those entries as UTF-8 bytes inside
//! [`VortexSchema`] and [`FieldMeta`] while keeping plain schemas metadata-free.
//!
//! Container child field names are not stored in [`FieldMeta`], so export uses Vortex's default
//! Arrow names (`"item"`, `"entries"`, `"key"`, and `"value"`). `Map` `entries` struct metadata,
//! `RunEndEncoded` inner `run_ends` and `values` field metadata, and `Variant` child field
//! metadata are dropped because [`FieldMeta`] has no corresponding child node for those fields.
//! Child [`FieldMeta`] under a [`DType::Extension`] is applied only when the exported Arrow data
//! type preserves the storage dtype's container shape, and export returns an error if a custom
//! extension exporter changes container shape rather than silently dropping child metadata.
//! Consumers that require exact Arrow container names, encoding widths, or those dropped field
//! metadata entries can pass a target field to [`crate::ExecuteArrowExt::execute_arrow`].

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema as ArrowSchema;
use arrow_schema::extension::EXTENSION_TYPE_METADATA_KEY;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMeta;
use vortex_array::dtype::Schema as VortexSchema;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrowSession;
use crate::ext_metadata::EXTENSION_METADATA_ENCODING_KEY;
use crate::ext_metadata::VORTEX_EXTENSION_METADATA_KEY;

impl ArrowSession {
    /// Converts an Arrow [`ArrowSchema`] into a Vortex [`VortexSchema`], preserving schema and
    /// field metadata verbatim as UTF-8 bytes.
    ///
    /// Extension metadata keys that [`Self::to_arrow_field`] already reproduces identically from
    /// the converted [`DType`] are skipped to omit redundant [`FieldMeta`] entries on plain
    /// extension schemas.
    ///
    /// # Errors
    ///
    /// Returns an error if converting the schema via [`Self::from_arrow_schema`] fails, if
    /// generating reference extension metadata via [`Self::to_arrow_field`] fails, if a field index
    /// exceeds `u32::MAX`, or if [`VortexSchema::try_new`] rejects the metadata.
    pub fn from_arrow_schema_with_meta(&self, schema: &ArrowSchema) -> VortexResult<VortexSchema> {
        let root_dtype = self.from_arrow_schema(schema)?;
        let struct_fields = root_dtype.as_struct_fields();
        let mut children_meta = Vec::new();

        for (idx, (field, field_dtype)) in schema
            .fields()
            .iter()
            .zip(struct_fields.field_dtypes())
            .enumerate()
        {
            if let Some(field_meta) = self.import_field_meta(field.as_ref(), field_dtype)? {
                children_meta.push((u32::try_from(idx)?, field_meta));
            }
        }

        if schema.metadata().is_empty() && children_meta.is_empty() {
            return Ok(VortexSchema::from_dtype(root_dtype));
        }

        let metadata: HashMap<String, ByteBuffer> = schema
            .metadata()
            .iter()
            .map(|(key, value)| (key.clone(), ByteBuffer::copy_from(value.as_bytes())))
            .collect();
        let root_meta = FieldMeta::try_new_auto(metadata, children_meta)?;

        VortexSchema::try_new(root_dtype, Some(root_meta))
    }

    /// Builds an Arrow [`ArrowSchema`] from a Vortex [`VortexSchema`], decoding stored metadata
    /// bytes as UTF-8 strings.
    ///
    /// # Errors
    ///
    /// Returns an error if the root dtype is not a [`DType::Struct`], if converting a field via
    /// [`Self::to_arrow_field`] fails, if any metadata value contains invalid UTF-8 bytes, if
    /// child [`FieldMeta`] cannot be mapped onto an exported Arrow data type (for example, when an
    /// extension exporter changes container shape), or if overlaid extension metadata changes a
    /// field's logical [`DType`].
    pub fn to_arrow_schema_with_meta(&self, schema: &VortexSchema) -> VortexResult<ArrowSchema> {
        let DType::Struct(struct_dtype, _) = schema.dtype() else {
            vortex_bail!(
                "to_arrow_schema_with_meta requires a top-level struct dtype, got {}",
                schema.dtype()
            );
        };

        let root_meta = schema.root_meta();
        let mut fields = Vec::with_capacity(struct_dtype.names().len());
        for (idx, (name, field_dtype)) in struct_dtype
            .names()
            .iter()
            .zip(struct_dtype.field_dtypes())
            .enumerate()
        {
            let child_meta = root_meta.and_then(|root| root.struct_child(idx));
            fields.push(self.to_arrow_field_with_meta(name.as_ref(), field_dtype, child_meta)?);
        }

        let Some(root_meta) = root_meta.filter(|root| root.has_metadata()) else {
            return Ok(ArrowSchema::new(fields));
        };

        let arrow_metadata = decode_utf8_metadata(root_meta.metadata(), "schema")?;

        Ok(ArrowSchema::new_with_metadata(fields, arrow_metadata))
    }

    fn to_arrow_field_with_meta(
        &self,
        name: &str,
        dtype: &DType,
        meta: Option<&FieldMeta>,
    ) -> VortexResult<Field> {
        let field = self.to_arrow_field(name, dtype)?;
        match meta {
            Some(meta) => self.apply_meta_to_existing_field(field, dtype, meta),
            None => Ok(field),
        }
    }

    fn apply_children_meta(
        &self,
        data_type: DataType,
        dtype: &DType,
        meta: &FieldMeta,
    ) -> VortexResult<DataType> {
        let data_type = match data_type {
            DataType::Dictionary(key_type, value_type) => {
                let updated = self.apply_children_meta(*value_type, dtype, meta)?;

                return Ok(DataType::Dictionary(key_type, Box::new(updated)));
            }
            DataType::RunEndEncoded(run_ends, values) => {
                let updated = self.apply_children_meta(values.data_type().clone(), dtype, meta)?;
                let updated_values = values.as_ref().clone().with_data_type(updated);

                return Ok(DataType::RunEndEncoded(run_ends, Arc::new(updated_values)));
            }
            other => other,
        };

        let storage_dtype = peel_extension_dtype(dtype);
        if let DType::List(elem_dtype, _) = storage_dtype {
            type ListConstructor = fn(Arc<Field>) -> DataType;

            let (elem_field, wrap): (Arc<Field>, ListConstructor) = match data_type {
                DataType::List(elem) => (elem, DataType::List),
                DataType::LargeList(elem) => (elem, DataType::LargeList),
                DataType::ListView(elem) => (elem, DataType::ListView),
                DataType::LargeListView(elem) => (elem, DataType::LargeListView),
                other => {
                    vortex_bail!(
                        "cannot apply child FieldMeta to Arrow data type {other:?} for Vortex \
                         dtype {dtype}"
                    );
                }
            };
            let updated =
                self.apply_optional_meta_to_field(elem_field, elem_dtype, meta.list_element())?;

            return Ok(wrap(updated));
        }

        match (data_type, storage_dtype) {
            (DataType::Struct(arrow_fields), DType::Struct(fields, _))
                if arrow_fields.len() == fields.nfields() =>
            {
                let updated: Vec<Arc<Field>> = arrow_fields
                    .iter()
                    .zip(fields.field_dtypes())
                    .enumerate()
                    .map(|(idx, (child_field, child_dtype))| {
                        self.apply_optional_meta_to_field(
                            Arc::clone(child_field),
                            child_dtype,
                            meta.struct_child(idx),
                        )
                    })
                    .collect::<VortexResult<_>>()?;

                Ok(DataType::Struct(Fields::from(updated)))
            }
            (DataType::FixedSizeList(elem_field, size), DType::FixedSizeList(elem_dtype, ..)) => {
                Ok(DataType::FixedSizeList(
                    self.apply_optional_meta_to_field(elem_field, elem_dtype, meta.list_element())?,
                    size,
                ))
            }
            (DataType::Map(entries, keys_sorted), DType::Map(map_dtype, _)) => {
                let DataType::Struct(entry_fields) = entries.data_type() else {
                    vortex_bail!(
                        "cannot apply child FieldMeta to Arrow Map entries {entries:?} for Vortex \
                         dtype {dtype}"
                    );
                };
                if entry_fields.len() != 2 {
                    vortex_bail!(
                        "cannot apply child FieldMeta to Arrow Map with {} entry fields for \
                         Vortex dtype {dtype}",
                        entry_fields.len()
                    );
                }

                let key = self.apply_optional_meta_to_field(
                    Arc::clone(&entry_fields[0]),
                    &map_dtype.key_dtype(),
                    meta.map_key(),
                )?;
                let value = self.apply_optional_meta_to_field(
                    Arc::clone(&entry_fields[1]),
                    &map_dtype.value_dtype(),
                    meta.map_value(),
                )?;
                let updated_entries = entries
                    .as_ref()
                    .clone()
                    .with_data_type(DataType::Struct(Fields::from(vec![key, value])));

                Ok(DataType::Map(Arc::new(updated_entries), keys_sorted))
            }
            // Fail closed when an extension exporter changes container shape (or for unsupported
            // containers such as Union) instead of silently discarding child metadata.
            (data_type, _) => {
                vortex_bail!(
                    "cannot apply child FieldMeta to Arrow data type {data_type:?} for Vortex \
                     dtype {dtype}"
                );
            }
        }
    }

    fn apply_optional_meta_to_field(
        &self,
        field: Arc<Field>,
        dtype: &DType,
        meta: Option<&FieldMeta>,
    ) -> VortexResult<Arc<Field>> {
        let Some(meta) = meta else {
            return Ok(field);
        };

        Ok(Arc::new(self.apply_meta_to_existing_field(
            field.as_ref().clone(),
            dtype,
            meta,
        )?))
    }

    fn apply_meta_to_existing_field(
        &self,
        mut field: Field,
        dtype: &DType,
        meta: &FieldMeta,
    ) -> VortexResult<Field> {
        if meta.has_children() {
            let data_type = self.apply_children_meta(field.data_type().clone(), dtype, meta)?;
            field = field.with_data_type(data_type);
        }
        let overlaid_extension_key = apply_field_metadata(&mut field, meta)?;
        if overlaid_extension_key {
            // Re-validate after overlaying extension keys so arbitrary FieldMeta cannot silently
            // reinterpret a field as a different Vortex dtype (such as `arrow.parquet.variant`).
            vortex_ensure_eq!(
                self.from_arrow_field(&field)?,
                *dtype,
                "Arrow field {:?} metadata must preserve its Vortex dtype",
                field.name()
            );
        }

        Ok(field)
    }

    fn import_field_meta(&self, field: &Field, dtype: &DType) -> VortexResult<Option<FieldMeta>> {
        let entries = self.extract_field_metadata(field, dtype)?;
        let children = self.import_children_meta(field.data_type(), dtype)?;
        if entries.is_empty() && children.is_empty() {
            return Ok(None);
        }

        Ok(Some(FieldMeta::try_new_auto(entries, children)?))
    }

    fn extract_field_metadata(
        &self,
        field: &Field,
        dtype: &DType,
    ) -> VortexResult<HashMap<String, ByteBuffer>> {
        if field.metadata().is_empty() {
            return Ok(HashMap::new());
        }

        let has_extension_keys = field
            .metadata()
            .keys()
            .any(|key| is_extension_metadata_key(key));
        // Only `DType::Extension` and `DType::Variant` synthesize outer `ARROW:extension:*`
        // metadata in `to_arrow_field`, so skipping it avoids recursing into composite subtrees
        // that carry unknown extension metadata.
        let generated_field =
            if has_extension_keys && matches!(dtype, DType::Extension(_) | DType::Variant(_)) {
                Some(self.to_arrow_field(field.name(), dtype)?)
            } else {
                None
            };
        let generated_meta = generated_field.as_ref().map(Field::metadata);
        let preserves_unmarked_arrow_metadata = !field
            .metadata()
            .contains_key(EXTENSION_METADATA_ENCODING_KEY)
            && generated_meta.is_some_and(|generated| {
                generated.contains_key(EXTENSION_METADATA_ENCODING_KEY)
                    && !generated.contains_key(VORTEX_EXTENSION_METADATA_KEY)
            });

        let mut entries = HashMap::with_capacity(field.metadata().len());
        let mut kept_extension_payload = false;
        for (key, value) in field.metadata() {
            if key == EXTENSION_METADATA_ENCODING_KEY {
                continue;
            }
            // Preserve unmarked `ARROW:extension:metadata` (including `""`) when `to_arrow_field`
            // attaches a base64 encoding marker for it, so export strips that marker verbatim.
            let keep_unmarked_arrow_metadata =
                key == EXTENSION_TYPE_METADATA_KEY && preserves_unmarked_arrow_metadata;
            if !keep_unmarked_arrow_metadata
                && is_extension_metadata_key(key)
                && generated_meta.is_some_and(|generated| generated.get(key) == Some(value))
            {
                continue;
            }
            if key == EXTENSION_TYPE_METADATA_KEY || key == VORTEX_EXTENSION_METADATA_KEY {
                kept_extension_payload = true;
            }
            entries.insert(key.clone(), ByteBuffer::copy_from(value.as_bytes()));
        }

        if let Some(encoding) = field.metadata().get(EXTENSION_METADATA_ENCODING_KEY) {
            let keep_encoding = kept_extension_payload
                || generated_meta.is_none_or(|generated| {
                    generated.get(EXTENSION_METADATA_ENCODING_KEY) != Some(encoding)
                });
            if keep_encoding {
                entries.insert(
                    EXTENSION_METADATA_ENCODING_KEY.to_owned(),
                    ByteBuffer::copy_from(encoding.as_bytes()),
                );
            }
        }

        Ok(entries)
    }

    fn import_children_meta(
        &self,
        data_type: &DataType,
        dtype: &DType,
    ) -> VortexResult<Vec<(u32, FieldMeta)>> {
        let inner_type = peel_encoding_wrapper(data_type);

        match dtype {
            DType::Struct(struct_fields, _) => {
                let DataType::Struct(arrow_fields) = inner_type else {
                    return Ok(Vec::new());
                };
                if arrow_fields.len() != struct_fields.nfields() {
                    return Ok(Vec::new());
                }

                let mut children = Vec::new();
                for (idx, (child, child_dtype)) in arrow_fields
                    .iter()
                    .zip(struct_fields.field_dtypes())
                    .enumerate()
                {
                    if let Some(child_meta) = self.import_field_meta(child.as_ref(), child_dtype)? {
                        children.push((u32::try_from(idx)?, child_meta));
                    }
                }

                Ok(children)
            }
            DType::List(elem_dtype, _) | DType::FixedSizeList(elem_dtype, ..) => {
                let elem_field = match inner_type {
                    DataType::List(elem)
                    | DataType::LargeList(elem)
                    | DataType::ListView(elem)
                    | DataType::LargeListView(elem)
                    | DataType::FixedSizeList(elem, _) => elem.as_ref(),
                    _ => return Ok(Vec::new()),
                };

                if let Some(elem_meta) = self.import_field_meta(elem_field, elem_dtype)? {
                    Ok(vec![(0, elem_meta)])
                } else {
                    Ok(Vec::new())
                }
            }
            DType::Map(map_dtype, _) => {
                let DataType::Map(entries, _) = inner_type else {
                    return Ok(Vec::new());
                };
                let DataType::Struct(entry_fields) = entries.data_type() else {
                    return Ok(Vec::new());
                };
                if entry_fields.len() != 2 {
                    return Ok(Vec::new());
                }

                let mut children = Vec::new();
                if let Some(key_meta) =
                    self.import_field_meta(entry_fields[0].as_ref(), &map_dtype.key_dtype())?
                {
                    children.push((0, key_meta));
                }
                if let Some(value_meta) =
                    self.import_field_meta(entry_fields[1].as_ref(), &map_dtype.value_dtype())?
                {
                    children.push((1, value_meta));
                }

                Ok(children)
            }
            DType::Extension(ext) => self.import_children_meta(inner_type, ext.storage_dtype()),
            // TODO(connor)[Union]: handle union variant metadata when Union Arrow conversion lands.
            DType::Union(..)
            | DType::Null
            | DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
            | DType::FixedSizeBinary(..)
            | DType::Variant(_) => Ok(Vec::new()),
        }
    }
}

fn peel_extension_dtype(mut dtype: &DType) -> &DType {
    while let DType::Extension(ext) = dtype {
        dtype = ext.storage_dtype();
    }

    dtype
}

/// Peels Arrow dictionary and run-end wrappers to reach the container data type whose children
/// correspond to the converted Vortex [`DType`].
fn peel_encoding_wrapper(mut data_type: &DataType) -> &DataType {
    loop {
        match data_type {
            DataType::Dictionary(_, value_type) => data_type = value_type.as_ref(),
            DataType::RunEndEncoded(_, value_field) => data_type = value_field.data_type(),
            _ => return data_type,
        }
    }
}

fn is_extension_metadata_key(key: &str) -> bool {
    matches!(
        key,
        EXTENSION_TYPE_NAME_KEY
            | EXTENSION_TYPE_METADATA_KEY
            | EXTENSION_METADATA_ENCODING_KEY
            | VORTEX_EXTENSION_METADATA_KEY
    )
}

fn decode_utf8_metadata<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a ByteBuffer)>,
    scope: &str,
) -> VortexResult<BTreeMap<String, String>> {
    let mut decoded = BTreeMap::new();
    for (key, value) in entries {
        let value = std::str::from_utf8(value.as_slice()).map_err(|err| {
            vortex_err!("{scope} metadata value for key {key:?} must be valid UTF-8: {err}")
        })?;
        decoded.insert(key.to_owned(), value.to_owned());
    }

    Ok(decoded)
}

fn apply_field_metadata(field: &mut Field, meta: &FieldMeta) -> VortexResult<bool> {
    if !meta.has_metadata() {
        return Ok(false);
    }

    let scope = format!("field {:?}", field.name());
    let decoded = decode_utf8_metadata(meta.metadata(), &scope)?;
    let overlaid_extension_key = decoded.keys().any(|key| is_extension_metadata_key(key));
    let overrides_payload_without_encoding = (decoded.contains_key(EXTENSION_TYPE_METADATA_KEY)
        || decoded.contains_key(VORTEX_EXTENSION_METADATA_KEY))
        && !decoded.contains_key(EXTENSION_METADATA_ENCODING_KEY);
    if overrides_payload_without_encoding
        && !field.metadata().contains_key(VORTEX_EXTENSION_METADATA_KEY)
    {
        // Avoid leaving the base64 marker from `to_arrow_field` on an unmarked UTF-8 payload.
        field.metadata_mut().remove(EXTENSION_METADATA_ENCODING_KEY);
    }
    field.metadata_mut().extend(decoded);

    Ok(overlaid_extension_key)
}

#[cfg(test)]
mod tests {
    use arrow_schema::DataType as Dt;
    use arrow_schema::TimeUnit;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtId;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::dtype::session::DTypeSessionExt;
    use vortex_session::VortexSession;

    use super::*;
    use crate::ArrowSessionExt;

    const FID: &str = "PARQUET:field_id";
    const EXT_NAME: &str = EXTENSION_TYPE_NAME_KEY;
    const EXT_META: &str = EXTENSION_TYPE_METADATA_KEY;

    fn meta<const N: usize>(entries: [(&str, &str); N]) -> [(String, String); N] {
        entries.map(|(key, val)| (key.to_owned(), val.to_owned()))
    }

    fn tag<const N: usize>(name: &str, dt: Dt, null: bool, entries: [(&str, &str); N]) -> Field {
        Field::new(name, dt, null).with_metadata(meta(entries))
    }

    fn ext(name: &str, dt: Dt, null: bool, id: &str, extra: (&str, &str)) -> Field {
        tag(name, dt, null, [(EXT_NAME, id), extra])
    }

    fn struct_dt(fields: impl IntoIterator<Item = Field>) -> Dt {
        Dt::Struct(fields.into_iter().collect())
    }

    fn map_dt(key: Field, val: Field) -> Dt {
        let entries = Field::new_struct("entries", vec![key, val], false);
        Dt::Map(entries.into(), false)
    }

    fn session_with_foreign(names: &[&str]) -> VortexSession {
        let session = VortexSession::empty();
        for name in names {
            #[expect(clippy::disallowed_methods, reason = "test fixture id")]
            let ext_id = ExtId::new(name);
            session.dtypes().register(ForeignExtDType::new(ext_id));
        }

        session
    }

    fn round_trip(session: &VortexSession, arrow: &ArrowSchema) -> VortexResult<ArrowSchema> {
        let vortex = session.arrow().from_arrow_schema_with_meta(arrow)?;
        session.arrow().to_arrow_schema_with_meta(&vortex)
    }

    #[test]
    fn plain_schema_and_builtin_extensions_omit_metadata() -> VortexResult<()> {
        let session = VortexSession::empty();
        let variant_dt = struct_dt([
            Field::new("metadata", Dt::BinaryView, true),
            Field::new("value", Dt::BinaryView, true),
        ]);
        let variant = tag("v", variant_dt, true, [(EXT_NAME, "arrow.parquet.variant")]);
        let ts_dt = Dt::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        let arrow = ArrowSchema::new(vec![
            Field::new("id", Dt::Int32, false),
            Field::new("name", Dt::Utf8View, true),
            Field::new("ts", ts_dt, true),
            variant,
        ]);

        let vortex = session.arrow().from_arrow_schema_with_meta(&arrow)?;
        assert!(vortex.root_meta().is_none());
        assert_eq!(session.arrow().to_arrow_schema_with_meta(&vortex)?, arrow);

        Ok(())
    }

    #[test]
    fn round_trips_verbatim_metadata_across_containers_duplicates_and_wrappers() -> VortexResult<()>
    {
        let session = VortexSession::empty();
        let nested_dt = struct_dt([
            tag("x", Dt::Int32, true, [(FID, "01")]),
            tag("x", Dt::Utf8View, true, [("slot", "second")]),
        ]);
        let map_type = map_dt(
            tag("key", Dt::Utf8View, false, [(FID, "not-an-int")]),
            tag("value", Dt::Int32, true, [(FID, "2")]),
        );
        let dict_struct = struct_dt([tag("d", Dt::Int32, false, [("child", "dict")])]);
        let dict_dt = Dt::Dictionary(Dt::Int32.into(), dict_struct.clone().into());
        let ree_struct = struct_dt([tag("r", Dt::Int32, false, [("child", "ree")])]);
        let run_ends = Field::new("run_ends", Dt::Int32, false).into();
        let ree_vals = tag("values", ree_struct.clone(), true, [("dropped", "values")]);
        let ree_dt = Dt::RunEndEncoded(run_ends, ree_vals.into());
        let list_elem = tag("item", Dt::Int32, true, [(FID, "4")]);
        let fsl_elem = tag("item", Dt::Int64, false, [("empty", "")]);
        let fields = vec![
            tag("id", Dt::Int32, false, [(FID, "1"), ("doc", "primary")]),
            tag("nested", nested_dt, false, [(FID, "2")]),
            Field::new_list("items", list_elem, true).with_metadata(meta([(FID, "3")])),
            Field::new_fixed_size_list("vec", fsl_elem, 2, false),
            tag("map", map_type, true, [(FID, "5")]),
            tag("dict", dict_dt, true, [("outer", "dict")]),
            tag("ree", ree_dt, true, [("outer", "ree")]),
        ];
        let arrow = ArrowSchema::new_with_metadata(fields, meta([("schema.version", "3")]));

        let exported = round_trip(&session, &arrow)?;
        assert_eq!(exported.metadata(), arrow.metadata());
        assert_eq!(exported.fields()[..5], arrow.fields()[..5]);
        for (idx, expected_dt) in [(5, &dict_struct), (6, &ree_struct)] {
            assert_eq!(exported.field(idx).metadata(), arrow.field(idx).metadata());
            assert_eq!(exported.field(idx).data_type(), expected_dt);
        }
        assert!(!exported.field(6).metadata().contains_key("dropped"));

        Ok(())
    }

    #[test]
    fn non_default_container_names_and_list_variants_normalize() -> VortexResult<()> {
        let session = VortexSession::empty();
        let item = |name, dt, val| tag(name, dt, true, [("k", val)]);
        let map_key = |name| tag(name, Dt::Utf8View, false, [("k", "map_key")]);
        let map_val = |name| tag(name, Dt::Int32, true, [("k", "map_val")]);
        let entries = Field::new_struct("key_value", vec![map_key("k"), map_val("v")], false)
            .with_metadata(meta([("dropped", "entries")]));
        let view_dt = Dt::ListView(item("element", Dt::Int64, "view").into());
        let arrow = ArrowSchema::new(vec![
            Field::new_list("list", item("element", Dt::Int32, "list"), true),
            Field::new_large_list("large", item("element", Dt::Int32, "large"), true),
            Field::new("view", view_dt, true),
            Field::new("map", Dt::Map(entries.into(), false), false),
        ]);
        let expected = ArrowSchema::new(vec![
            Field::new_list("list", item("item", Dt::Int32, "list"), true),
            Field::new_list("large", item("item", Dt::Int32, "large"), true),
            Field::new_list("view", item("item", Dt::Int64, "view"), true),
            Field::new("map", map_dt(map_key("key"), map_val("value")), false),
        ]);

        assert_eq!(round_trip(&session, &arrow)?, expected);

        Ok(())
    }

    #[test]
    fn extension_metadata_round_trips_unknown_utf8_and_composite_types() -> VortexResult<()> {
        let session = session_with_foreign(&["test.utf8", "test.map"]);
        // `"data"` is valid standard base64, so a base64 marker would corrupt it on re-import.
        let unk_dt = struct_dt([tag("inner", Dt::Int32, false, [("k", "child")])]);
        let unk = ext("unk", unk_dt, false, "acme.unknown", ("extra", "val"));
        let utf8 = ext("utf8", Dt::Int32, true, "test.utf8", (EXT_META, "data"));
        let empty = ext("empty", Dt::Int32, true, "test.utf8", (EXT_META, ""));
        let map_ext_dt = map_dt(
            tag("key", Dt::Utf8View, false, [("k", "map_key")]),
            tag("value", Dt::Int32, true, [("k", "map_val")]),
        );
        let map_ext = ext("ext_m", map_ext_dt, true, "test.map", ("outer", "map"));
        let arrow = ArrowSchema::new(vec![unk, utf8, empty, map_ext]);

        let exported = round_trip(&session, &arrow)?;
        assert_eq!(exported.fields()[..3], arrow.fields()[..3]);
        for idx in [1, 2] {
            assert!(
                !exported
                    .field(idx)
                    .metadata()
                    .contains_key(EXTENSION_METADATA_ENCODING_KEY)
            );
        }
        let map_field = exported.field(3);
        assert_eq!(
            map_field.metadata().get(EXT_NAME).map(String::as_str),
            Some("test.map")
        );
        assert_eq!(
            map_field.metadata().get("outer").map(String::as_str),
            Some("map")
        );
        assert_eq!(map_field.data_type(), arrow.field(3).data_type());

        let reimported = session.arrow().from_arrow_schema_with_meta(&exported)?;
        let fields = reimported.dtype().as_struct_fields();
        let ext_dt = fields.field_by_index(1).expect("utf8 field");
        assert_eq!(ext_dt.as_extension().serialize_metadata()?, b"data");
        let empty_dt = fields.field_by_index(2).expect("empty field");
        assert_eq!(empty_dt.as_extension().serialize_metadata()?, b"");

        Ok(())
    }

    #[test]
    fn invalid_metadata_and_type_changing_overlay_error_on_export() -> VortexResult<()> {
        let session = VortexSession::empty();
        let arrow = session.arrow();
        let i32_dt = DType::Primitive(PType::I32, Nullability::NonNullable);
        let root_dt = DType::struct_([("a", i32_dt.clone())], Nullability::NonNullable);
        let bad = |key: &str, val: &[u8]| {
            let mut map = HashMap::new();
            map.insert(key.to_owned(), ByteBuffer::copy_from(val));
            FieldMeta::new(map)
        };
        let root = VortexSchema::try_new(root_dt.clone(), Some(bad("bad_root", &[0xff, 0xfe])))?;
        let child_meta =
            FieldMeta::try_new_dense(HashMap::new(), vec![Some(bad("bad_field", &[0x80]))])?;
        let child = VortexSchema::try_new(root_dt, Some(child_meta))?;

        let plain_struct = DType::struct_(
            [
                ("metadata", DType::Binary(Nullability::Nullable)),
                ("value", DType::Binary(Nullability::Nullable)),
            ],
            Nullability::Nullable,
        );
        let spoof_dt = DType::struct_([("s", plain_struct)], Nullability::NonNullable);
        let spoof_meta = FieldMeta::try_new_dense(
            HashMap::new(),
            vec![Some(bad(EXT_NAME, b"arrow.parquet.variant"))],
        )?;
        let spoof = VortexSchema::try_new(spoof_dt, Some(spoof_meta))?;

        let cases: [(_, &[&str]); 4] = [
            (root, &["bad_root", "valid UTF-8"]),
            (child, &["field \"a\"", "bad_field", "valid UTF-8"]),
            (VortexSchema::from_dtype(i32_dt), &["top-level struct"]),
            (spoof, &["field \"s\"", "must preserve its Vortex dtype"]),
        ];

        for (schema, needles) in cases {
            let err = arrow.to_arrow_schema_with_meta(&schema).unwrap_err();
            let msg = err.to_string();
            for needle in needles {
                assert!(msg.contains(needle), "missing {needle:?} in {msg}");
            }
        }

        Ok(())
    }
}
