// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] for zoned layouts, and their `vortex.zoned.v2` wire format.
//!
//! A zoned layout has two wire IDs. A layout with one zone map is written as `vortex.zoned`,
//! unchanged. Readers of `vortex.zoned` accept exactly two children, so a layout with several
//! zone maps is written as `vortex.zoned.v2`, whose metadata lists the zone length and the
//! aggregates of every zone map:
//!
//! ```text
//! vortex.zoned.v2
//! ├── child 0: data          Transparent("data")
//! ├── child 1: zone map #0   Auxiliary("zones")
//! └── child n: zone map #n-1 Auxiliary("zones.<n-1>")
//! ```
//!
//! [`ZonedPlugin`] reads both IDs into the same [`ZonedLayout`] and chooses between them when it
//! writes.
//!
//! `vortex.zoned.v2` is a member of the `unstable` edition: its wire contract can still change.

use std::any::Any;

use prost::Message;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layouts::zoned::ZoneMapSchema;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::layouts::zoned::spec::ZoneMapSpec;

/// Leading byte of the `vortex.zoned.v2` metadata, so that the protobuf can change shape later.
const ZONED_V2_METADATA_VERSION: u8 = 1;

/// The wire ID of a zoned layout with several zone maps.
pub fn zoned_v2_id() -> LayoutId {
    static ID: CachedId = CachedId::new("vortex.zoned.v2");
    *ID
}

/// Reads and writes zoned layouts under both of their wire IDs.
///
/// A layout with one zone map is written as `vortex.zoned`, and a layout with several as
/// `vortex.zoned.v2`, which the write must permit.
#[derive(Clone, Debug)]
pub struct ZonedPlugin;

impl LayoutPlugin for ZonedPlugin {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(&Zoned)
    }

    fn serialized_ids(&self) -> Vec<LayoutId> {
        vec![VTable::id(&Zoned), zoned_v2_id()]
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(zoned) = layout.as_any().downcast_ref::<ZonedLayout>() else {
            vortex_bail!("ZonedPlugin cannot serialize a layout that is not zoned");
        };
        if zoned.zone_maps().len() == 1 {
            return Ok(LayoutSerialization::from_layout(layout));
        }

        let zone_maps = zoned
            .zone_maps()
            .iter()
            .map(|zone_map| {
                Ok(ZoneMapProto {
                    zone_len: zone_map.zone_len() as u64,
                    aggregate_specs: zone_map.aggregate_specs()?.to_vec(),
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let mut metadata = vec![ZONED_V2_METADATA_VERSION];
        metadata.extend(ZonedV2MetadataProto { zone_maps }.encode_to_vec());
        Ok(LayoutSerialization {
            serialized_id: zoned_v2_id(),
            metadata,
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        if parts.serialized_id != zoned_v2_id() {
            return LayoutPlugin::deserialize(&Zoned, parts, ctx);
        }

        let Some((&version, proto_bytes)) = parts.metadata.split_first() else {
            vortex_bail!("vortex.zoned.v2 metadata is missing its version");
        };
        vortex_ensure_eq!(
            version,
            ZONED_V2_METADATA_VERSION,
            "Unsupported vortex.zoned.v2 metadata version"
        );
        let metadata = ZonedV2MetadataProto::decode(proto_bytes)?;

        // The zone maps are the children after the data. Children after them are ignored, so a
        // later writer can append one.
        vortex_ensure!(
            parts.children.nchildren() > metadata.zone_maps.len(),
            "vortex.zoned.v2 has {} children, fewer than its data and {} zone maps",
            parts.children.nchildren(),
            metadata.zone_maps.len()
        );
        vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
        parts.children.child(0, parts.dtype)?;

        let specs = metadata
            .zone_maps
            .into_iter()
            .enumerate()
            .map(|(index, zone_map)| {
                vortex_ensure!(zone_map.zone_len > 0, "zone map {index} has zero-row zones");
                let zone_len = usize::try_from(zone_map.zone_len)?;
                let Some(aggregate_fns) =
                    try_aggregate_fns_from_specs(&zone_map.aggregate_specs, ctx.session)?
                else {
                    // The child keeps its place so that the other children line up.
                    return Ok(ZoneMapSpec::unknown(
                        parts.dtype,
                        zone_len,
                        zone_map.aggregate_specs.into(),
                    ));
                };
                let spec = ZoneMapSpec {
                    zone_len,
                    table_dtype: aggregate_stats_table_dtype(parts.dtype, &aggregate_fns),
                    schema: ZoneMapSchema::AggregateFns(aggregate_fns),
                };
                spec.validate(parts.row_count, parts.children.child_row_count(index + 1))?;
                parts.children.child(index + 1, &spec.table_dtype)?;
                Ok(spec)
            })
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(LayoutParts::new(
            Zoned,
            parts.dtype.clone(),
            parts.row_count,
            parts.segment_ids,
            parts.children.to_arc(),
            ZonedData::try_new(specs)?,
        )
        .into_layout())
    }
}

/// The metadata of `vortex.zoned.v2`: one entry per zone map, in child order.
#[derive(Clone, PartialEq, Message)]
struct ZonedV2MetadataProto {
    #[prost(message, repeated, tag = "1")]
    zone_maps: Vec<ZoneMapProto>,
}

/// The zone length of a zone map and the aggregates its table stores, in field order.
#[derive(Clone, PartialEq, Message)]
struct ZoneMapProto {
    #[prost(uint64, tag = "1")]
    zone_len: u64,
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<pb::AggregateFn>,
}

#[cfg(test)]
mod tests;
