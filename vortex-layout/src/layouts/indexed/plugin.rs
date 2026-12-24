// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Indexed`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use prost::Message;
use vortex_array::dtype::DType;
use vortex_array::dtype::proto::dtype as pb;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::IndexId;
use super::IndexPartitioning;
use super::IndexSpec;
use super::Indexed;
use super::IndexedData;
use super::session::IndexSessionExt;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

/// Leading byte of the serialized metadata, so the protobuf can be re-shaped later.
const INDEXED_METADATA_VERSION: u8 = 1;

/// Serialized indexed-layout metadata: one entry per index child, in child order.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexedMetadata {
    indexes: Arc<[IndexSpecProto]>,
}

#[derive(Clone, PartialEq, Message)]
struct IndexedMetadataProto {
    #[prost(message, repeated, tag = "1")]
    indexes: Vec<IndexSpecProto>,
}

#[derive(Clone, PartialEq, Message)]
struct IndexSpecProto {
    /// Registry id of the index kind, e.g. `vortex.idx.reverse_index`.
    #[prost(string, tag = "1")]
    id: String,
    /// Kind-defined, self-versioned options.
    #[prost(bytes = "vec", tag = "2")]
    options: Vec<u8>,
    /// The dtype of the index child. Layout nodes carry no dtype of their own — it flows top-down
    /// during deserialization — so an auxiliary child's dtype has to be recorded here.
    #[prost(message, optional, tag = "3")]
    index_dtype: Option<pb::DType>,
    /// Data rows per partition; absent for a single partition over the whole data child.
    #[prost(uint64, optional, tag = "4")]
    partition_len: Option<u64>,
    /// Each partition's exclusive end row in the index child.
    #[prost(uint64, repeated, tag = "5")]
    partition_index_ends: Vec<u64>,
    /// Partitions whose builder declined.
    #[prost(uint32, repeated, tag = "6")]
    declined_partitions: Vec<u32>,
}

impl IndexedMetadata {
    /// Encodes the metadata of a layout node.
    pub(super) fn serialize(self) -> Vec<u8> {
        let proto = IndexedMetadataProto {
            indexes: self.indexes.to_vec(),
        };
        let mut metadata = vec![INDEXED_METADATA_VERSION];
        metadata.extend(proto.encode_to_vec());
        metadata
    }
}

impl IndexedMetadata {
    /// Decodes the metadata of a layout node.
    pub(super) fn deserialize(metadata: &[u8]) -> VortexResult<Self> {
        let Some((&version, proto_bytes)) = metadata.split_first() else {
            vortex_bail!("Indexed metadata missing protobuf version");
        };
        vortex_ensure!(
            version == INDEXED_METADATA_VERSION,
            "Unsupported indexed metadata version: {}",
            version
        );

        let proto = IndexedMetadataProto::decode(proto_bytes)
            .map_err(|err| vortex_err!("Failed to decode indexed metadata: {err}"))?;
        Ok(Self {
            indexes: proto.indexes.into(),
        })
    }
}

impl LayoutPlugin for Indexed {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        let metadata = IndexedMetadata {
            indexes: layout
                .indexes
                .iter()
                .map(|spec| IndexSpecProto {
                    id: spec.id.to_string(),
                    options: spec.options.to_vec(),
                    index_dtype: Some(
                        pb::DType::try_from(&spec.index_dtype)
                            .vortex_expect("index child dtype should be serializable"),
                    ),
                    partition_len: spec.partitioning.as_ref().map(|p| p.partition_len),
                    partition_index_ends: spec
                        .partitioning
                        .as_ref()
                        .map(|p| p.index_ends.to_vec())
                        .unwrap_or_default(),
                    declined_partitions: spec
                        .partitioning
                        .as_ref()
                        .map(|p| p.declined.iter().collect())
                        .unwrap_or_default(),
                })
                .collect::<Vec<_>>()
                .into(),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = IndexedMetadata::deserialize(parts.metadata)?;
        vortex_ensure!(
            parts.children.nchildren() == 1 + metadata.indexes.len(),
            "IndexedLayout expects {} children (data + {} indexes), got {}",
            1 + metadata.indexes.len(),
            metadata.indexes.len(),
            parts.children.nchildren()
        );
        vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);

        let registry = ctx.session.indexes();
        let indexes = metadata
            .indexes
            .iter()
            .enumerate()
            .map(|(idx, spec)| {
                let index_dtype = spec
                    .index_dtype
                    .as_ref()
                    .map(|dtype| DType::from_proto(dtype, ctx.session))
                    .transpose()?
                    .ok_or_else(|| vortex_err!("Index spec {} is missing its dtype", spec.id))?;
                let id = IndexId::from(spec.id.as_str());

                let partitioning = spec
                    .partition_len
                    .map(|partition_len| {
                        let partitioning = IndexPartitioning::new(
                            partition_len,
                            spec.partition_index_ends.clone(),
                            spec.declined_partitions.iter().copied().collect(),
                        );
                        partitioning.validate(
                            id,
                            parts.row_count,
                            parts.children.child_row_count(idx + 1),
                        )?;
                        Ok::<_, vortex_error::VortexError>(partitioning)
                    })
                    .transpose()?;

                // An unknown kind degrades to an inert spec rather than failing the read: the
                // child stays addressable so child counts and dtypes still line up, but nothing
                // ever probes it.
                Ok(IndexSpec {
                    id,
                    options: spec.options.as_slice().into(),
                    index_dtype,
                    partitioning,
                    vtable: registry.find(&id),
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;

        parts.children.child(0, parts.dtype)?;
        for (idx, spec) in indexes.iter().enumerate() {
            parts.children.child(idx + 1, &spec.index_dtype)?;
        }

        let data = IndexedData {
            indexes: indexes.into(),
        };
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::flat::FlatLayout;
    use crate::segments::SegmentId;
    use crate::test::new_session;

    #[test]
    fn test_deserialize_rejects_mismatched_data_row_count() {
        let session = new_session();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let read_ctx = ReadContext::new([]);
        let children = OwnedLayoutChildren::layout_children(vec![
            FlatLayout::new(4, dtype.clone(), SegmentId::from(0), read_ctx).into_layout(),
        ]);
        let metadata = IndexedMetadata {
            indexes: Arc::new([]),
        }
        .serialize();
        let build_read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &session,
            array_read_ctx: &build_read_ctx,
        };

        let result = LayoutPlugin::deserialize(
            &Indexed,
            LayoutDeserialization {
                serialized_id: LayoutPlugin::id(&Indexed),
                dtype: &dtype,
                row_count: 5,
                metadata: &metadata,
                segment_ids: vec![],
                children: children.as_ref(),
            },
            &build_ctx,
        );

        assert!(
            result
                .as_ref()
                .is_err_and(|err| err.to_string().contains("child_row_count(0)")),
            "expected data child row count mismatch error, got {result:?}"
        );
    }
}
