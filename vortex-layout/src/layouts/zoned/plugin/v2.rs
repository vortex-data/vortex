// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Serde for `vortex.zoned.v2`, which holds several zone maps.

use std::sync::Arc;

use prost::Message;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::zoned_v2_id;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::ZonedLayout;

/// Serialized metadata of a `vortex.zoned.v2` layout: its zone maps in child order.
///
/// The table of zone map `i` is child `i + 1`. There is at least one zone map.
///
/// `logical_stats` is true when the statistics of every zone map describe the logical column, as
/// it is for a [`ZonedMetadata`](super::v1::ZonedMetadata).
#[derive(Clone, PartialEq, Message)]
pub(crate) struct ZonedV2Metadata {
    #[prost(message, repeated, tag = "1")]
    pub(crate) zone_maps: Vec<ZoneMapMetadata>,
    #[prost(bool, tag = "2")]
    pub(crate) logical_stats: bool,
}

/// One zone map of a [`ZonedV2Metadata`].
///
/// `zone_len` is the logical row length of each zone, which is not zero. `aggregate_specs` is the
/// ordered list of aggregate functions stored in the table of the zone map.
#[derive(Clone, PartialEq, Message)]
pub(crate) struct ZoneMapMetadata {
    #[prost(uint32, tag = "1")]
    pub(crate) zone_len: u32,
    #[prost(message, repeated, tag = "2")]
    pub(crate) aggregate_specs: Vec<pb::AggregateFn>,
}

/// Writes a layout with its zone maps in child order.
pub(super) fn serialize(layout: &ZonedLayout) -> VortexResult<LayoutSerialization> {
    let zone_maps = layout
        .zone_maps()
        .iter()
        .enumerate()
        .map(|(idx, zone_map)| {
            Ok(ZoneMapMetadata {
                zone_len: u32::try_from(zone_map.zone_len())?,
                aggregate_specs: layout.aggregate_specs(idx)?.to_vec(),
            })
        })
        .collect::<VortexResult<_>>()?;
    let metadata = ZonedV2Metadata {
        zone_maps,
        logical_stats: layout.logical_stats,
    };
    Ok(LayoutSerialization {
        serialized_id: zoned_v2_id(),
        metadata: metadata.encode_to_vec(),
    })
}

/// Reads a `vortex.zoned.v2` layout, whose children are `[data, zones_0, zones_1, ...]`.
///
/// Children after the tables of the zone maps are ignored. The table of a zone map whose
/// aggregates the session does not know is ignored too.
pub(super) fn deserialize(
    parts: LayoutDeserialization<'_>,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    let metadata = ZonedV2Metadata::decode(parts.metadata)?;
    vortex_ensure!(
        parts.children.nchildren() > metadata.zone_maps.len(),
        "Zoned layout with {} zone maps needs a data child and their tables, got {} children",
        metadata.zone_maps.len(),
        parts.children.nchildren()
    );
    let zone_maps = metadata
        .zone_maps
        .into_iter()
        .enumerate()
        .map(|(idx, zone_map)| {
            vortex_ensure!(
                zone_map.zone_len > 0,
                "Zone map {idx} has a zone length of zero"
            );
            Ok((
                zone_map.zone_len as usize,
                Arc::from(zone_map.aggregate_specs),
            ))
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let data = ZonedData::from_stored(parts.dtype, zone_maps, metadata.logical_stats, session)?;
    vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
    parts.children.validate_materialized_child(0, parts.dtype)?;
    for (idx, zone_map) in data.zone_maps.iter().enumerate() {
        let zone_len = zone_map.zone_len() as u64;
        vortex_ensure_eq!(
            parts.children.child_row_count(idx + 1),
            parts.row_count.div_ceil(zone_len),
            "Zone map {idx} does not have one row for each zone of {zone_len} rows"
        );
        // The dtype of a table that stores an unknown aggregate is unknown too.
        if data.has_known_aggregates(idx) {
            parts
                .children
                .validate_materialized_child(idx + 1, zone_map.table_dtype())?;
        }
    }
    Ok(parts.into_layout(&Zoned, data))
}
