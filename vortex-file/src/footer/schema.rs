// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FlatBuffers serialization and deserialization for `SchemaMeta` in `Postscript.schema`.
//!
//! This module dictionary-encodes metadata keys once across the entire [`FieldMeta`] tree so wide
//! schemas do not repeat key strings per column. Arbitrary byte values are written
//! deterministically by sorting keys and per-node entries by key ID. Deserialization enforces
//! node and value-byte budgets and validates child indices against the paired [`DType`] when
//! provided so malformed or DAG-amplified FlatBuffers fail before allocating.

use std::collections::BTreeSet;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::WIPOffset;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMeta;
use vortex_array::flatbuffers::FlatBufferRoot;
use vortex_array::flatbuffers::WriteFlatBuffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::flatbuffers::footer as fb;

/// Maximum number of distinct metadata keys representable by a `uint16` key ID.
const MAX_SCHEMA_META_KEYS: usize = u16::MAX as usize + 1;

pub(crate) struct SchemaMetaFlatBuffer<'a>(pub(crate) &'a FieldMeta);

impl FlatBufferRoot for SchemaMetaFlatBuffer<'_> {}

/// Validates that `root_meta` fits within the wire dictionary key limit.
pub(crate) fn validate_schema_meta(root_meta: &FieldMeta) -> VortexResult<()> {
    let mut distinct_keys = BTreeSet::new();
    collect_keys(root_meta, &mut distinct_keys);
    ensure_key_count_within_limit(distinct_keys.len())
}

fn ensure_key_count_within_limit(key_count: usize) -> VortexResult<()> {
    vortex_ensure!(
        key_count <= MAX_SCHEMA_META_KEYS,
        "schema metadata supports at most {MAX_SCHEMA_META_KEYS} distinct keys, got {key_count}"
    );

    Ok(())
}

impl WriteFlatBuffer for SchemaMetaFlatBuffer<'_> {
    type Target<'a> = fb::SchemaMeta<'a>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        let mut distinct_keys = BTreeSet::new();
        collect_keys(self.0, &mut distinct_keys);
        ensure_key_count_within_limit(distinct_keys.len())?;

        // BTreeSet iteration sorts keys so serialized footer bytes are deterministic.
        let mut key_ids = HashMap::with_capacity(distinct_keys.len());
        let mut key_offsets = Vec::with_capacity(distinct_keys.len());
        for (idx, key) in distinct_keys.into_iter().enumerate() {
            let key_id = u16::try_from(idx)?;
            key_ids.insert(key, key_id);
            key_offsets.push(fbb.create_string(key));
        }

        let keys = (!key_offsets.is_empty()).then(|| fbb.create_vector(&key_offsets));
        let root = write_field_meta(fbb, self.0, &key_ids);

        Ok(fb::SchemaMeta::create(
            fbb,
            &fb::SchemaMetaArgs {
                keys,
                root: Some(root),
            },
        ))
    }
}

fn collect_keys<'a>(meta: &'a FieldMeta, keys: &mut BTreeSet<&'a str>) {
    for (key, _) in meta.metadata() {
        keys.insert(key);
    }
    for (_, child) in meta.children() {
        collect_keys(child, keys);
    }
}

/// Returns `true` when `DenseChildren` uses fewer or equal FlatBuffers bytes than `SparseChildren`
/// for `annotated_count` non-empty children up to `max_index`.
fn should_encode_dense(annotated_count: usize, max_index: u32, has_index_zero: bool) -> bool {
    let count = u64::try_from(annotated_count).unwrap_or(u64::MAX);
    let dense_len = u64::from(max_index) + 1;
    // Sparse: 4B vector uoffset + 4B ChildMeta soffset + 4B meta uoffset + 4B index (omitted for 0).
    let sparse_bytes = count
        .saturating_mul(16)
        .saturating_sub(if has_index_zero { 4 } else { 0 });
    // Dense: 4B vector uoffset per slot + 4B empty FieldMeta table per unannotated gap.
    let gaps = dense_len.saturating_sub(count);
    let dense_bytes = dense_len
        .saturating_mul(4)
        .saturating_add(gaps.saturating_mul(4));

    dense_bytes <= sparse_bytes
}

fn write_field_meta<'fb>(
    fbb: &mut FlatBufferBuilder<'fb>,
    meta: &FieldMeta,
    key_ids: &HashMap<&str, u16>,
) -> WIPOffset<fb::FieldMeta<'fb>> {
    let metadata = if !meta.has_metadata() {
        None
    } else {
        let mut entries: Vec<(u16, &[u8])> = meta
            .metadata()
            .map(|(key, value)| {
                let key_id = key_ids
                    .get(key)
                    .copied()
                    .vortex_expect("collect_keys visited every metadata key in the tree");
                (key_id, value.as_slice())
            })
            .collect();
        entries.sort_unstable_by_key(|(key_id, _)| *key_id);

        let entry_offsets: Vec<_> = entries
            .into_iter()
            .map(|(key_id, value)| {
                let value = (!value.is_empty()).then(|| fbb.create_vector(value));
                fb::MetaEntry::create(fbb, &fb::MetaEntryArgs { key_id, value })
            })
            .collect();
        Some(fbb.create_vector(&entry_offsets))
    };

    let (children_type, children) = if !meta.has_children() {
        (fb::FieldMetaChildren::NONE, None)
    } else {
        let mut annotated_count = 0usize;
        let mut max_index = 0u32;
        let mut has_index_zero = false;
        for (index, _) in meta.children() {
            if index == 0 {
                has_index_zero = true;
            }
            annotated_count += 1;
            max_index = index;
        }

        if should_encode_dense(annotated_count, max_index, has_index_zero) {
            let dense_len = usize::try_from(max_index)
                .ok()
                .and_then(|idx| idx.checked_add(1))
                .vortex_expect("dense encoding requires dense_len to fit in usize");
            let mut entry_offsets = Vec::with_capacity(dense_len);
            let mut next_index = 0u32;
            for (index, child) in meta.children() {
                while next_index < index {
                    entry_offsets.push(fb::FieldMeta::create(fbb, &fb::FieldMetaArgs::default()));
                    next_index += 1;
                }
                entry_offsets.push(write_field_meta(fbb, child, key_ids));
                next_index = index.saturating_add(1);
            }
            let entries = fbb.create_vector(&entry_offsets);
            let dense = fb::DenseChildren::create(
                fbb,
                &fb::DenseChildrenArgs {
                    entries: Some(entries),
                },
            );
            (
                fb::FieldMetaChildren::DenseChildren,
                Some(dense.as_union_value()),
            )
        } else {
            let entry_offsets: Vec<_> = meta
                .children()
                .map(|(index, child)| {
                    let child_fb = write_field_meta(fbb, child, key_ids);
                    fb::ChildMeta::create(
                        fbb,
                        &fb::ChildMetaArgs {
                            index,
                            meta: Some(child_fb),
                        },
                    )
                })
                .collect();
            let entries = fbb.create_vector(&entry_offsets);
            let sparse = fb::SparseChildren::create(
                fbb,
                &fb::SparseChildrenArgs {
                    entries: Some(entries),
                },
            );
            (
                fb::FieldMetaChildren::SparseChildren,
                Some(sparse.as_union_value()),
            )
        }
    };

    fb::FieldMeta::create(
        fbb,
        &fb::FieldMetaArgs {
            metadata,
            children_type,
            children,
        },
    )
}

pub(crate) fn read_schema_meta(
    fb: &fb::SchemaMeta<'_>,
    dtype: Option<&DType>,
    max_value_bytes: usize,
) -> VortexResult<FieldMeta> {
    let keys: Vec<&str> = match fb.keys() {
        Some(fb_keys) => {
            ensure_key_count_within_limit(fb_keys.len())?;

            let mut seen = HashSet::with_capacity(fb_keys.len());
            let mut decoded = Vec::with_capacity(fb_keys.len());
            for key in fb_keys.iter() {
                vortex_ensure!(
                    seen.insert(key),
                    "SchemaMeta keys must be unique, got duplicate key {key:?}"
                );
                decoded.push(key);
            }
            decoded
        }
        None => Vec::new(),
    };

    let mut remaining_value_bytes = max_value_bytes;
    let mut remaining_nodes = max_value_bytes.max(16);
    read_field_meta(
        &fb.root(),
        &keys,
        dtype,
        &mut remaining_value_bytes,
        &mut remaining_nodes,
    )
}

fn peel_extension_dtype(mut dtype: &DType) -> &DType {
    while let DType::Extension(ext) = dtype {
        dtype = ext.storage_dtype();
    }

    dtype
}

fn read_field_meta(
    fb: &fb::FieldMeta<'_>,
    keys: &[&str],
    dtype: Option<&DType>,
    remaining_value_bytes: &mut usize,
    remaining_nodes: &mut usize,
) -> VortexResult<FieldMeta> {
    *remaining_nodes = remaining_nodes
        .checked_sub(1)
        .ok_or_else(|| vortex_err!("SchemaMeta exceeds maximum node budget"))?;

    let metadata = if let Some(entries) = fb.metadata() {
        vortex_ensure!(
            entries.len() <= keys.len(),
            "FieldMeta metadata entry count {} exceeds dictionary size {}",
            entries.len(),
            keys.len()
        );

        // Check key ID bounds, uniqueness, and value-byte budget before copying payloads so
        // malformed or DAG-amplified tables fail without large allocations.
        let mut seen_key_ids = HashSet::with_capacity(entries.len());
        let mut map = HashMap::with_capacity(entries.len());
        for entry in entries.iter() {
            let raw_key_id = entry.key_id();
            let key_id = usize::from(raw_key_id);
            let &key = keys.get(key_id).ok_or_else(|| {
                vortex_err!(
                    "MetaEntry key_id must be less than {}, got {key_id}",
                    keys.len()
                )
            })?;
            vortex_ensure!(
                seen_key_ids.insert(raw_key_id),
                "field metadata keys must be unique, got duplicate key {key:?}"
            );
            let value = match entry.value() {
                Some(bytes) => {
                    let slice = bytes.bytes();
                    *remaining_value_bytes = remaining_value_bytes
                        .checked_sub(slice.len())
                        .ok_or_else(|| {
                            vortex_err!("SchemaMeta total value bytes exceed segment size limit")
                        })?;
                    ByteBuffer::copy_from(slice)
                }
                None => ByteBuffer::empty(),
            };
            map.insert(key.to_owned(), value);
        }

        map
    } else {
        HashMap::new()
    };

    match fb.children_type() {
        fb::FieldMetaChildren::NONE => {
            vortex_ensure!(
                fb.children().is_none(),
                "FieldMeta with NONE children_type must not carry a children table"
            );
            Ok(FieldMeta::new(metadata))
        }
        fb::FieldMetaChildren::SparseChildren => {
            let sparse = fb.children_as_sparse_children().ok_or_else(|| {
                vortex_err!("FieldMeta with SparseChildren tag is missing its children table")
            })?;
            let entries = sparse.entries();
            let storage_dtype = dtype.map(peel_extension_dtype);

            if let Some(dt) = storage_dtype {
                let limit = max_children(dt);
                vortex_ensure!(
                    entries.len() <= limit,
                    "FieldMeta child count {} exceeds maximum {limit} for dtype",
                    entries.len()
                );
            }

            let capacity = entries.len().min(*remaining_nodes);
            let mut seen_children = HashSet::with_capacity(capacity);
            let mut parsed = Vec::with_capacity(capacity);
            for child in entries.iter() {
                let index = child.index();
                vortex_ensure!(
                    seen_children.insert(index),
                    "field metadata child indices must be unique, got duplicate index {index}"
                );
                let resolved_child_dtype =
                    storage_dtype.map(|dt| child_dtype(dt, index)).transpose()?;
                parsed.push((
                    index,
                    read_field_meta(
                        &child.meta(),
                        keys,
                        resolved_child_dtype.as_ref(),
                        remaining_value_bytes,
                        remaining_nodes,
                    )?,
                ));
            }
            parsed.sort_unstable_by_key(|(index, _)| *index);

            FieldMeta::try_new_sparse(metadata, parsed)
        }
        fb::FieldMetaChildren::DenseChildren => {
            let dense = fb.children_as_dense_children().ok_or_else(|| {
                vortex_err!("FieldMeta with DenseChildren tag is missing its children table")
            })?;
            let entries = dense.entries();
            let storage_dtype = dtype.map(peel_extension_dtype);

            if let Some(dt) = storage_dtype {
                let limit = max_children(dt);
                vortex_ensure!(
                    entries.len() <= limit,
                    "FieldMeta child count {} exceeds maximum {limit} for dtype",
                    entries.len()
                );
            } else if let Some(last_idx) = entries.len().checked_sub(1) {
                vortex_ensure!(
                    u32::try_from(last_idx).is_ok(),
                    "dense FieldMeta child index {last_idx} exceeds u32::MAX"
                );
            }

            let capacity = entries.len().min(*remaining_nodes);
            let mut parsed = Vec::with_capacity(capacity);
            for (idx, child_fb) in entries.iter().enumerate() {
                let index = u32::try_from(idx)?;
                let resolved_child_dtype =
                    storage_dtype.map(|dt| child_dtype(dt, index)).transpose()?;
                let child_meta = read_field_meta(
                    &child_fb,
                    keys,
                    resolved_child_dtype.as_ref(),
                    remaining_value_bytes,
                    remaining_nodes,
                )?;
                if child_meta.has_metadata() || child_meta.has_children() {
                    parsed.push(Some(child_meta));
                } else {
                    parsed.push(None);
                }
            }

            FieldMeta::try_new_dense(metadata, parsed)
        }
        other => {
            vortex_bail!("unsupported FieldMetaChildren variant {}", other.0);
        }
    }
}

fn max_children(dtype: &DType) -> usize {
    match dtype {
        DType::Struct(fields, _) => fields.nfields(),
        DType::List(..) | DType::FixedSizeList(..) => 1,
        DType::Map(..) => 2,
        DType::Union(variants, _) => variants.len(),
        DType::Extension(ext) => max_children(ext.storage_dtype()),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Variant(_) => 0,
    }
}

fn child_dtype(dtype: &DType, index: u32) -> VortexResult<DType> {
    match dtype {
        DType::Struct(fields, _) => usize::try_from(index)
            .ok()
            .and_then(|idx| fields.field_by_index(idx))
            .ok_or_else(|| {
                vortex_err!(
                    "struct FieldMeta child index must be less than {}, got {index}",
                    fields.nfields()
                )
            }),
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => {
            vortex_ensure!(
                index == 0,
                "list or fixed-size list FieldMeta child index must be 0, got {index}"
            );
            Ok(elem.as_ref().clone())
        }
        DType::Map(map_dtype, _) => match index {
            0 => Ok(map_dtype.key_dtype()),
            1 => Ok(map_dtype.value_dtype()),
            other => Err(vortex_err!(
                "map FieldMeta child index must be 0 or 1, got {other}"
            )),
        },
        DType::Union(union_dtype, _) => usize::try_from(index)
            .ok()
            .and_then(|idx| union_dtype.variant_by_index(idx))
            .ok_or_else(|| {
                vortex_err!(
                    "union FieldMeta child index must be less than {}, got {index}",
                    union_dtype.len()
                )
            }),
        DType::Extension(ext) => child_dtype(ext.storage_dtype(), index),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Variant(_) => Err(vortex_err!(
            "leaf or variant FieldMeta must have no children, got child index {index}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::MapDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::Schema;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::dtype::extension::ExtId;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::flatbuffers::FlatBuffer;
    use vortex_array::flatbuffers::ReadFlatBuffer;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_buffer::Alignment;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::scan::layout::LayoutReaderDataSource;
    use vortex_layout::scan::multi::MultiLayoutDataSource;
    use vortex_layout::segments::SegmentId;
    use vortex_layout::segments::TestSegments;
    use vortex_scan::DataSource;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::OpenOptionsSessionExt;
    use crate::WriteOptionsSessionExt;
    use crate::footer::postscript::Postscript;
    use crate::footer::postscript::PostscriptSegment;

    fn test_session() -> VortexSession {
        let session = VortexSession::empty()
            .with::<vortex_layout::session::LayoutSession>()
            .with::<vortex_io::session::RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        vortex_functions::initialize(&session);
        session
    }

    fn i32_dt() -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    fn kv(key: &str, value: &[u8]) -> FieldMeta {
        let mut map = HashMap::new();
        map.insert(key.to_owned(), ByteBuffer::copy_from(value));
        FieldMeta::new(map)
    }

    #[track_caller]
    fn assert_err<T>(result: VortexResult<T>, needle: &str) {
        let err = result.err().expect("expected error");
        assert!(err.to_string().contains(needle), "{err}");
    }

    async fn write_sample(sess: &VortexSession, sch: Option<Schema>) -> VortexResult<Vec<u8>> {
        let col = vortex_buffer::buffer![1i32, 2].into_array();
        let arr = StructArray::from_fields(&[("a", col)])?.into_array();
        let opts = sch.map_or_else(
            || sess.write_options(),
            |sc| sess.write_options().with_schema(sc),
        );
        let mut bytes = Vec::new();
        opts.write(&mut bytes, arr.to_array_stream()).await?;

        Ok(bytes)
    }

    fn ps_offset(bytes: &[u8]) -> usize {
        let eof = bytes.len() - crate::EOF_SIZE;
        let off = eof + crate::VERSION_BYTES;
        eof - usize::from(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
    }

    fn read_postscript(bytes: &[u8]) -> VortexResult<Postscript> {
        Postscript::read_flatbuffer_bytes(&bytes[ps_offset(bytes)..bytes.len() - crate::EOF_SIZE])
    }

    fn replace_schema_segment(raw: &[u8], seg: &[u8], a: Alignment) -> VortexResult<ByteBuffer> {
        let mut ps = read_postscript(raw)?;
        let mut out = vortex_buffer::ByteBufferMut::with_capacity(raw.len() + seg.len() + 64);
        out.extend_from_slice(&raw[..ps_offset(raw)]);
        let (offset, length, alignment) = (out.len() as u64, u32::try_from(seg.len())?, a);
        out.extend_from_slice(seg);
        ps.schema = Some(PostscriptSegment {
            offset,
            length,
            alignment,
        });
        let ps_bytes = ps.write_flatbuffer_bytes()?;
        out.extend_from_slice(&ps_bytes);
        out.extend_from_slice(&crate::VERSION.to_le_bytes());
        out.extend_from_slice(&u16::try_from(ps_bytes.len())?.to_le_bytes());
        out.extend_from_slice(&crate::MAGIC_BYTES);

        Ok(out.freeze())
    }

    fn open_patched_schema_err(
        raw: &[u8],
        seg: &[u8],
        a: Alignment,
    ) -> VortexResult<vortex_error::VortexError> {
        let patched = replace_schema_segment(raw, seg, a)?;
        let res = test_session().open_options().open_buffer(patched);
        res.err().ok_or_else(|| vortex_err!("expected schema err"))
    }

    fn build_schema_meta_fb(keys: &[&str], ents: &[(u16, Option<&[u8]>)], kids: &[u32]) -> Vec<u8> {
        let mut fbb = FlatBufferBuilder::new();
        let k_offs: Vec<_> = keys.iter().map(|key| fbb.create_string(key)).collect();
        let e_offs: Vec<_> = ents
            .iter()
            .map(|&(key_id, val)| {
                let value = val.map(|bytes| fbb.create_vector(bytes));
                fb::MetaEntry::create(&mut fbb, &fb::MetaEntryArgs { key_id, value })
            })
            .collect();
        let meta = Some(fb::FieldMeta::create(&mut fbb, &Default::default()));
        let c_offs: Vec<_> = kids
            .iter()
            .map(|&index| fb::ChildMeta::create(&mut fbb, &fb::ChildMetaArgs { index, meta }))
            .collect();
        let keys = (!k_offs.is_empty()).then(|| fbb.create_vector(&k_offs));
        let metadata = (!e_offs.is_empty()).then(|| fbb.create_vector(&e_offs));
        let (children_type, children) = if c_offs.is_empty() {
            (fb::FieldMetaChildren::NONE, None)
        } else {
            let entries = Some(fbb.create_vector(&c_offs));
            let sparse = fb::SparseChildren::create(&mut fbb, &fb::SparseChildrenArgs { entries });
            (
                fb::FieldMetaChildren::SparseChildren,
                Some(sparse.as_union_value()),
            )
        };
        let root_args = fb::FieldMetaArgs {
            metadata,
            children_type,
            children,
        };
        let root = Some(fb::FieldMeta::create(&mut fbb, &root_args));
        let schema = fb::SchemaMeta::create(&mut fbb, &fb::SchemaMetaArgs { keys, root });
        fbb.finish(schema, None);

        fbb.finished_data().to_vec()
    }

    fn build_dense_schema_meta_fb(count: usize) -> Vec<u8> {
        let mut fbb = FlatBufferBuilder::new();
        let c_offs: Vec<_> = (0..count)
            .map(|_| fb::FieldMeta::create(&mut fbb, &Default::default()))
            .collect();
        let entries = Some(fbb.create_vector(&c_offs));
        let dense = fb::DenseChildren::create(&mut fbb, &fb::DenseChildrenArgs { entries });
        let root = Some(fb::FieldMeta::create(
            &mut fbb,
            &fb::FieldMetaArgs {
                metadata: None,
                children_type: fb::FieldMetaChildren::DenseChildren,
                children: Some(dense.as_union_value()),
            },
        ));
        let schema = fb::SchemaMeta::create(&mut fbb, &fb::SchemaMetaArgs { keys: None, root });
        fbb.finish(schema, None);

        fbb.finished_data().to_vec()
    }

    fn build_unknown_children_variant_fb(variant: u8) -> Vec<u8> {
        let mut fbb = FlatBufferBuilder::new();
        let empty = fb::FieldMeta::create(&mut fbb, &Default::default());
        let root = Some(fb::FieldMeta::create(
            &mut fbb,
            &fb::FieldMetaArgs {
                metadata: None,
                children_type: fb::FieldMetaChildren(variant),
                children: Some(empty.as_union_value()),
            },
        ));
        let schema = fb::SchemaMeta::create(&mut fbb, &fb::SchemaMetaArgs { keys: None, root });
        fbb.finish(schema, None);

        fbb.finished_data().to_vec()
    }

    #[test]
    fn schema_meta_dictionary_deduplication_and_wire_validation() -> VortexResult<()> {
        let kids: Vec<_> = (0u32..100)
            .map(|ix| Some(kv("shared.id", ix.to_string().as_bytes())))
            .collect();
        let root_meta = FieldMeta::try_new_dense(HashMap::new(), kids)?;
        validate_schema_meta(&root_meta)?;
        let bytes = SchemaMetaFlatBuffer(&root_meta).write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::SchemaMeta>(bytes.as_slice())?;
        assert_eq!(
            fb.root().children_type(),
            fb::FieldMetaChildren::DenseChildren
        );
        assert_eq!(
            fb.root()
                .children_as_dense_children()
                .map(|dense| dense.entries().len()),
            Some(100)
        );
        let keys: Option<Vec<_>> = fb.keys().map(|dict| dict.iter().collect());
        assert_eq!(keys, Some(vec!["shared.id"]));
        assert_eq!(read_schema_meta(&fb, None, bytes.len())?, root_meta);
        assert_err(read_schema_meta(&fb, None, 1), "value bytes");

        let unsorted = build_schema_meta_fb(&["alpha", "beta"], &[(1, None), (0, None)], &[1, 0]);
        let decoded = read_schema_meta(
            &flatbuffers::root::<fb::SchemaMeta>(&unsorted)?,
            None,
            unsorted.len(),
        )?;
        let child_indices: Vec<u32> = decoded.children().map(|(ix, _)| ix).collect();
        assert_eq!(child_indices, vec![0, 1]);
        assert!(decoded.metadata_value("alpha").is_some());
        assert!(decoded.metadata_value("beta").is_some());

        let many: Vec<_> = (0..=MAX_SCHEMA_META_KEYS)
            .map(|ix| format!("k{ix}"))
            .collect();
        let many_refs: Vec<_> = many.iter().map(String::as_str).collect();
        type WireEntry<'a> = (u16, Option<&'a [u8]>);
        type InvalidCase<'a> = (&'a [&'a str], &'a [WireEntry<'a>], &'a [u32], &'a str);

        let cases: [InvalidCase<'_>; 6] = [
            (&["dup", "dup"], &[], &[], "duplicate key"),
            (&[], &[(0, None)], &[], "exceeds dictionary size"),
            (&["k"], &[(1, None)], &[], "less than 1, got 1"),
            (
                &["k", "other"],
                &[(0, None), (0, None)],
                &[],
                "duplicate key",
            ),
            (&[], &[], &[0, 0], "duplicate index 0"),
            (&many_refs, &[], &[], "at most 65536"),
        ];
        for (keys, entries, children, expected) in cases {
            let raw = build_schema_meta_fb(keys, entries, children);
            let fb = flatbuffers::root::<fb::SchemaMeta>(&raw)?;
            assert_err(read_schema_meta(&fb, None, raw.len()), expected);
        }

        let unknown = build_unknown_children_variant_fb(99);
        let fb = flatbuffers::root::<fb::SchemaMeta>(&unknown)?;
        assert_err(
            read_schema_meta(&fb, None, unknown.len()),
            "unsupported FieldMetaChildren variant 99",
        );

        let dense_over_budget = build_dense_schema_meta_fb(32);
        let fb = flatbuffers::root::<fb::SchemaMeta>(&dense_over_budget)?;
        assert_err(read_schema_meta(&fb, None, 16), "maximum node budget");

        Ok(())
    }

    #[test]
    fn schema_meta_selects_dense_or_sparse_per_level() -> VortexResult<()> {
        // Root has 3 children at indices 0, 2, 3 (dense: 4 slots, 1 gap -> 20B vs sparse 44B).
        // Child 0 has a single child at index 50 (sparse: 16B vs dense 404B).
        // Child 2 has a single child at index 0 (dense: 4B vs sparse 12B).
        let sparse_nested = FieldMeta::try_new_sparse(HashMap::new(), vec![(50, kv("id", b"50"))])?;
        let dense_nested = FieldMeta::try_new_dense(HashMap::new(), vec![Some(kv("id", b"0"))])?;
        let root_meta = FieldMeta::try_new_sparse(
            HashMap::new(),
            vec![(0, sparse_nested), (2, dense_nested), (3, kv("id", b"3"))],
        )?;

        let bytes = SchemaMetaFlatBuffer(&root_meta).write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::SchemaMeta>(bytes.as_slice())?;
        assert_eq!(
            fb.root().children_type(),
            fb::FieldMetaChildren::DenseChildren
        );
        let root_dense = fb
            .root()
            .children_as_dense_children()
            .ok_or_else(|| vortex_err!("expected dense root children"))?;
        assert_eq!(root_dense.entries().len(), 4);
        assert_eq!(
            root_dense.entries().get(0).children_type(),
            fb::FieldMetaChildren::SparseChildren
        );
        assert_eq!(
            root_dense.entries().get(1).children_type(),
            fb::FieldMetaChildren::NONE
        );
        assert_eq!(
            root_dense.entries().get(2).children_type(),
            fb::FieldMetaChildren::DenseChildren
        );
        assert_eq!(read_schema_meta(&fb, None, bytes.len())?, root_meta);

        let one_field = DType::struct_([("a", i32_dt())], Nullability::NonNullable);
        let dense_two = build_dense_schema_meta_fb(2);
        let fb = flatbuffers::root::<fb::SchemaMeta>(&dense_two)?;
        assert_err(
            read_schema_meta(&fb, Some(&one_field), dense_two.len()),
            "exceeds maximum 1",
        );
        let dense_one = build_dense_schema_meta_fb(1);
        let fb = flatbuffers::root::<fb::SchemaMeta>(&dense_one)?;
        assert_err(
            read_schema_meta(&fb, Some(&i32_dt()), dense_one.len()),
            "exceeds maximum 0",
        );

        Ok(())
    }

    #[test]
    fn footer_schema_invariants() -> VortexResult<()> {
        let nn = Nullability::NonNullable;
        let ctx = || ReadContext::new(Arc::from([]));
        let flat = |dt| FlatLayout::new(1, dt, SegmentId::from(0), ctx()).into_layout();
        let (la, lb) = (flat(i32_dt()), flat(DType::Utf8(nn)));
        let schema_a = Schema::try_new(i32_dt(), Some(kv("k", b"v")))?;
        let footer = crate::footer::Footer::new(Arc::clone(&la), Arc::from([]), None, ctx())
            .with_approx_byte_size(42)
            .with_schema(schema_a.clone())?;
        assert_eq!(footer.approx_byte_size(), None);
        assert_eq!(footer.schema(), &schema_a);
        assert_eq!(footer.with_root_layout(la).schema(), &schema_a);
        assert!(footer.with_root_layout(lb).schema().root_meta().is_none());
        assert!(
            footer
                .with_schema(Schema::from_dtype(DType::Bool(nn)))
                .is_err()
        );

        Ok(())
    }

    #[tokio::test]
    async fn plain_file_omits_postscript_schema() -> VortexResult<()> {
        let session = test_session();
        let bytes = write_sample(&session, None).await?;
        assert!(read_postscript(&bytes)?.schema.is_none());
        let file = session.open_options().open_buffer(bytes)?;
        assert!(file.schema().root_meta().is_none());
        assert_eq!(file.schema().dtype(), file.dtype());

        Ok(())
    }

    #[tokio::test]
    async fn schema_meta_round_trips_nested_containers_extensions_and_options() -> VortexResult<()>
    {
        let (nn, nl) = (Nullability::NonNullable, Nullability::Nullable);
        let map_dt = DType::Map(MapDType::try_new(i32_dt(), DType::Utf8(nl), false)?, nn);
        let variants = UnionVariants::new(["int", "flag"].into(), vec![i32_dt(), DType::Bool(nn)])?;
        #[expect(clippy::disallowed_methods, reason = "test fixture id")]
        let ext_id = ExtId::new("test.composite");
        let ext_in = DType::struct_([("inner", i32_dt())], nn);
        let ext_dt = DType::Extension(ForeignExtDType::from_parts(ext_id, Vec::new(), ext_in)?);
        let dtype = DType::struct_(
            [
                ("sparse", i32_dt()),
                ("s", DType::struct_([("x", i32_dt())], nl)),
                ("l", DType::List(Arc::new(i32_dt()), nn)),
                ("fsl", DType::FixedSizeList(Arc::new(i32_dt()), 2, nn)),
                ("m", map_dt),
                ("u", DType::Union(variants, nn)),
                ("ext", ext_dt),
            ],
            nn,
        );
        let child0 = |meta| FieldMeta::try_new_dense(HashMap::new(), vec![Some(meta)]);
        let children01 =
            |c0, c1| FieldMeta::try_new_dense(HashMap::new(), vec![Some(c0), Some(c1)]);
        let mut bin_map = HashMap::new();
        bin_map.insert(
            "bin".to_owned(),
            ByteBuffer::copy_from([0, 0xff, 0x80, 0xfe]),
        );
        let bin = FieldMeta::try_new_dense(bin_map, vec![Some(kv("k", b"x"))])?;
        let mut root_entries = HashMap::new();
        root_entries.insert("empty".to_owned(), ByteBuffer::empty());
        root_entries.insert(String::new(), ByteBuffer::copy_from(b"empty-key"));
        let root_meta = FieldMeta::try_new_sparse(
            root_entries,
            vec![
                (1, bin),
                (2, child0(kv("k", b"elem"))?),
                (3, child0(kv("k", b"fsl"))?),
                (4, children01(kv("k", b"key"), kv("k", b"val"))?),
                (5, children01(kv("k", b"v0"), kv("k", b"v1"))?),
                (6, child0(kv("k", b"ext"))?),
            ],
        )?;
        let schema = Schema::try_new(dtype.clone(), Some(root_meta))?;

        let session = test_session();
        session.allow_unknown();
        let empty = vortex_array::Canonical::empty(&dtype).into_array();
        let (mut bytes, mut excl) = (Vec::new(), Vec::new());
        let opts = session.write_options().disable_editions();
        let opts = opts.with_schema(schema.clone());
        opts.write(&mut bytes, empty.clone().to_array_stream())
            .await?;
        assert!(read_postscript(&bytes)?.schema.is_some());

        let opened = session.open_options().open_buffer(bytes.clone())?;
        assert_eq!(opened.schema(), &schema);
        assert_eq!(opened.data_source()?.schema().as_ref(), &schema);
        let with_dt = session.open_options().with_dtype(dtype.clone());
        assert_eq!(with_dt.open_buffer(bytes.clone())?.schema(), &schema);
        let alt = Schema::try_new(dtype, Some(kv("override", b"yes")))?;
        let with_alt = session.open_options().with_schema(alt.clone());
        assert_eq!(with_alt.open_buffer(bytes)?.schema(), &alt);

        let opts = session.write_options().disable_editions().exclude_dtype();
        let opts = opts.with_schema(schema.clone());
        opts.write(&mut excl, empty.to_array_stream()).await?;
        assert!(read_postscript(&excl)?.schema.is_none());
        let with_s = session.open_options().with_schema(schema.clone());
        assert_eq!(with_s.open_buffer(excl)?.schema(), &schema);

        Ok(())
    }

    #[tokio::test]
    async fn corrupt_or_mismatched_schema_segment_fails_file_open() -> VortexResult<()> {
        let dt = DType::struct_([("a", i32_dt())], Nullability::NonNullable);
        let root_meta = FieldMeta::try_new_dense(HashMap::new(), vec![Some(kv("k", b"v"))])?;
        let schema = Schema::try_new(dt, Some(root_meta))?;
        let bytes = write_sample(&test_session(), Some(schema)).await?;

        open_patched_schema_err(&bytes, &[0xffu8; 8], Alignment::none())?;
        let oob = build_schema_meta_fb(&[], &[], &[1]);
        let err = open_patched_schema_err(&bytes, &oob, FlatBuffer::alignment())?;
        assert!(err.to_string().contains("less than 1, got 1"), "{err}");

        Ok(())
    }

    #[tokio::test]
    async fn writer_and_data_source_schema_invariants() -> VortexResult<()> {
        let (session, nn, mut bytes) = (test_session(), Nullability::NonNullable, Vec::new());
        let col = vortex_buffer::buffer![1i32].into_array();
        let arr = StructArray::from_fields(&[("a", col)])?.into_array();
        let wrong = Schema::from_dtype(DType::struct_([("b", i32_dt())], nn));
        let opts = session.write_options().with_schema(wrong);
        let res = opts.write(&mut bytes, arr.clone().to_array_stream()).await;
        assert_err(res, "must match stream dtype");
        assert!(bytes.is_empty());

        let too_many: HashMap<String, ByteBuffer> = (0..=MAX_SCHEMA_META_KEYS)
            .map(|ix| (format!("k{ix}"), ByteBuffer::empty()))
            .collect();
        let big = Schema::try_new(arr.dtype().clone(), Some(FieldMeta::new(too_many)))?;
        let opts = session.write_options().with_schema(big);
        let res = opts.write(&mut bytes, arr.to_array_stream()).await;
        assert_err(res, "at most 65536");
        assert!(bytes.is_empty());

        let ctx = ReadContext::new(Arc::from([]));
        let layout = FlatLayout::new(1, i32_dt(), SegmentId::from(0), ctx).into_layout();
        let segs = Arc::new(TestSegments::default());
        let reader = layout.new_reader("root".into(), segs, &session, &Default::default())?;
        let bad = Schema::from_dtype(DType::Bool(nn));
        let ds = LayoutReaderDataSource::new(Arc::clone(&reader), session.clone());
        assert!(ds.with_schema(bad.clone()).is_err());
        let multi = MultiLayoutDataSource::new_with_first(reader, Vec::new(), Vec::new(), &session);
        assert!(multi.with_schema(bad).is_err());

        Ok(())
    }

    #[cfg(all(feature = "multi", feature = "object_store"))]
    #[tokio::test]
    async fn multi_file_data_source_preserves_schema() -> VortexResult<()> {
        let (session, dir) = (test_session(), tempfile::tempdir()?);
        let path = dir.path().join("part0.vortex");
        let dt = DType::struct_([("a", i32_dt())], Nullability::NonNullable);
        let schema = Schema::try_new(dt, Some(kv("source", b"multi")))?;
        std::fs::write(&path, write_sample(&session, Some(schema.clone())).await?)?;

        let glob = path.to_string_lossy().into_owned();
        let src = crate::multi::MultiFileDataSource::new(session).with_glob(glob, None);
        assert_eq!(src.build().await?.schema().as_ref(), &schema);

        Ok(())
    }
}
