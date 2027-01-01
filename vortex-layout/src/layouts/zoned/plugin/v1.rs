// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Serde for `vortex.zoned`, which holds one zone map.

use std::sync::Arc;

use prost::Message;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_scan::execution::zone_map::ZoneMapSpec;
use vortex_session::VortexSession;

use super::zoned_v1_id;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::ZonedLayout;

/// Serialized metadata of a `vortex.zoned` layout, which has one zone map.
///
/// `zone_len` is the logical row length of each zone. `aggregate_specs` is the ordered list of
/// aggregate functions stored in the auxiliary stats-table child.
///
/// `logical_stats` is true when the zone statistics describe the logical column. A field of a
/// nullable struct stores a value even in the rows where the struct is null. With
/// `logical_stats`, the statistics count those rows as null and exclude their stored values:
///
/// ```text
/// struct validity:  [true, false, true]
/// stored field:     [1,    99,    3   ]
/// logical field:    [1,    null,  3   ]
///
/// logical_stats = true:   min 1, max 3,  null_count 1
/// logical_stats = false:  min 1, max 99, null_count 0, or no zone map
/// ```
///
/// In the same way, the statistics of a list's elements leave out the elements of null lists.
///
/// Files written before this field existed decode it as false. Their zone maps under a nullable
/// struct either describe the stored values or are absent, so a reader must not use them to prune
/// such a field. The flag does not change the statistics of a column without a nullable ancestor,
/// which are the same with both semantics.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ZonedMetadata {
    pub(crate) zone_len: u32,
    pub(crate) aggregate_specs: Arc<[pb::AggregateFn]>,
    pub(crate) logical_stats: bool,
}

pub(super) const ZONED_METADATA_PROTO_VERSION: u8 = 1;

#[derive(Clone, PartialEq, Message)]
struct ZonedMetadataProto {
    #[prost(uint32, tag = "1")]
    zone_len: u32,
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<pb::AggregateFn>,
    #[prost(bool, tag = "3")]
    logical_stats: bool,
}

impl ZonedMetadata {
    /// Decodes the metadata of a layout node.
    pub(crate) fn deserialize(metadata: &[u8]) -> VortexResult<Self> {
        let Some((&version, proto_bytes)) = metadata.split_first() else {
            vortex_bail!("Zoned metadata missing protobuf version");
        };

        vortex_ensure_eq!(
            version,
            ZONED_METADATA_PROTO_VERSION,
            "Unsupported zoned metadata version"
        );
        vortex_ensure!(!proto_bytes.is_empty(), "Zoned metadata missing protobuf");

        let proto = ZonedMetadataProto::decode(proto_bytes)?;
        Ok(Self {
            zone_len: proto.zone_len,
            aggregate_specs: proto.aggregate_specs.into(),
            logical_stats: proto.logical_stats,
        })
    }
}

impl ZonedMetadata {
    /// Encodes the metadata of a layout node.
    pub(crate) fn serialize(self) -> Vec<u8> {
        let proto = ZonedMetadataProto {
            zone_len: self.zone_len,
            aggregate_specs: self.aggregate_specs.to_vec(),
            logical_stats: self.logical_stats,
        };
        let mut metadata = vec![ZONED_METADATA_PROTO_VERSION];
        metadata.extend(proto.encode_to_vec());
        metadata
    }
}

/// Writes a layout whose only zone map is `zone_map`.
pub(super) fn serialize(
    layout: &ZonedLayout,
    zone_map: &ZoneMapSpec,
) -> VortexResult<LayoutSerialization> {
    let metadata = ZonedMetadata {
        zone_len: u32::try_from(zone_map.zone_len())?,
        aggregate_specs: layout.aggregate_specs(0)?,
        logical_stats: layout.logical_stats,
    };
    Ok(LayoutSerialization {
        serialized_id: zoned_v1_id(),
        metadata: metadata.serialize(),
    })
}

/// Reads a `vortex.zoned` layout, whose children are exactly `[data, zones]`.
pub(super) fn deserialize(
    parts: LayoutDeserialization<'_>,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    let metadata = ZonedMetadata::deserialize(parts.metadata)?;
    vortex_ensure_eq!(
        parts.children.nchildren(),
        2,
        "ZonedLayout expects exactly 2 children (data, zones)"
    );
    vortex_ensure!(
        metadata.zone_len > 0,
        "ZonedLayout has a zone length of zero"
    );
    let zone_len = u64::from(metadata.zone_len);
    let data = ZonedData::from_stored(
        parts.dtype,
        [(metadata.zone_len as usize, metadata.aggregate_specs)],
        metadata.logical_stats,
        session,
    )?;
    vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
    vortex_ensure_eq!(
        parts.children.child_row_count(1),
        parts.row_count.div_ceil(zone_len),
        "Zone map does not have one row for each zone of {zone_len} rows"
    );
    parts.children.child(0, parts.dtype)?;
    // The dtype of a table that stores an unknown aggregate is unknown too.
    if data.has_known_aggregates(0) {
        parts.children.child(1, data.zone_maps[0].table_dtype())?;
    }
    Ok(parts.into_layout(&Zoned, data))
}
