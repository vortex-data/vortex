// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementations for [`Zoned`] and [`LegacyStats`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use vortex_array::DeserializeMetadata;
use vortex_array::SerializeMetadata;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;

use super::LegacyStats;
use super::LegacyStatsMetadata;
use super::ZoneMapSchema;
use super::Zoned;
use super::ZonedData;
use super::ZonedMetadata;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;

impl LayoutPlugin for Zoned {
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
        let metadata: ZonedMetadata = ZonedMetadata {
            zone_len: u32::try_from(layout.zone_len).vortex_expect("Invalid zone length"),
            aggregate_specs: match &layout.zone_map_schema {
                ZoneMapSchema::AggregateFns(aggregate_fns) => {
                    aggregate_specs_from_fns(aggregate_fns).vortex_expect(
                        "aggregate functions should be validated as serializable during build",
                    )
                }
                ZoneMapSchema::LegacyStats(_) => {
                    vortex_panic!("Cannot serialize legacy stats schema as vortex.zoned")
                }
            },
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
        let metadata = &<ZonedMetadata as DeserializeMetadata>::deserialize(parts.metadata)?;
        let layout = parts.build(self, ctx, |args| {
            vortex_ensure_eq!(
                args.children.nchildren(),
                2,
                "ZonedLayout expects exactly 2 children (data, zones)"
            );
            vortex_ensure_eq!(args.children.child_row_count(0), args.row_count);
            let Some(aggregate_fns) =
                try_aggregate_fns_from_specs(&metadata.aggregate_specs, args.session)?
            else {
                args.children.child(0, args.dtype)?;
                return Ok(ZonedData {
                    zone_len: 0,
                    zone_map_schema: ZoneMapSchema::AggregateFns(Arc::new([])),
                    stats_table_dtype: aggregate_stats_table_dtype(args.dtype, &[]),
                });
            };
            aggregate_specs_from_fns(&aggregate_fns)?;
            let stats_table_dtype = aggregate_stats_table_dtype(args.dtype, &aggregate_fns);
            args.children.child(0, args.dtype)?;
            args.children.child(1, &stats_table_dtype)?;
            Ok(ZonedData {
                zone_len: metadata.zone_len as usize,
                zone_map_schema: ZoneMapSchema::AggregateFns(aggregate_fns),
                stats_table_dtype,
            })
        })?;
        Ok(layout.into_layout())
    }
}

impl LayoutPlugin for LegacyStats {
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
        let metadata: LegacyStatsMetadata = LegacyStatsMetadata {
            zone_len: u32::try_from(layout.zone_len).vortex_expect("Invalid zone length"),
            zone_map_schema: layout.zone_map_schema.clone(),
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
        let metadata = &<LegacyStatsMetadata as DeserializeMetadata>::deserialize(parts.metadata)?;
        let layout = parts.build(self, ctx, |args| {
            vortex_ensure_eq!(
                args.children.nchildren(),
                2,
                "LegacyStatsLayout expects exactly 2 children (data, zones)"
            );
            let stats_table_dtype = match &metadata.zone_map_schema {
                ZoneMapSchema::LegacyStats(stats) => legacy_stats_table_dtype(args.dtype, stats),
                ZoneMapSchema::AggregateFns(aggregate_fns) => {
                    aggregate_stats_table_dtype(args.dtype, aggregate_fns)
                }
            };
            args.children.child(0, args.dtype)?;
            args.children.child(1, &stats_table_dtype)?;
            Ok(ZonedData {
                zone_len: metadata.zone_len as usize,
                zone_map_schema: metadata.zone_map_schema.clone(),
                stats_table_dtype,
            })
        })?;
        Ok(layout.into_layout())
    }
}
