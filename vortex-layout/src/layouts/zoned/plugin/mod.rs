// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Zoned`]: the wire formats of the layout.
//!
//! A layout with one zone map is written as `vortex.zoned`, whose metadata is a [`ZonedMetadata`].
//! A layout with several is written as `vortex.zoned.v2`, whose metadata is a
//! [`v2::ZonedV2Metadata`]. It needs its own ID because readers of `vortex.zoned` accept exactly
//! two children.
//!
//! Each wire format has its own module, which holds its metadata and reads and writes it.

use std::any::Any;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

pub use self::v1::ZonedMetadata;
use super::Zoned;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

#[cfg(test)]
mod tests;
mod v1;
pub(super) mod v2;

/// The wire ID of a zoned layout with several zone maps.
pub(crate) fn zoned_v2_id() -> LayoutId {
    static ID: CachedId = CachedId::new("vortex.zoned.v2");
    *ID
}

impl LayoutPlugin for Zoned {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialized_ids(&self) -> Vec<LayoutId> {
        vec![LayoutPlugin::id(self), zoned_v2_id()]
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
        // Readers of `vortex.zoned` read a layout with one zone map, so it keeps that ID.
        match layout.zone_maps() {
            [zone_map] => v1::serialize(layout, zone_map),
            _ => v2::serialize(layout),
        }
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        let data = if parts.serialized_id == LayoutPlugin::id(self) {
            v1::deserialize(&parts, ctx.session)?
        } else if parts.serialized_id == zoned_v2_id() {
            v2::deserialize(&parts, ctx.session)?
        } else {
            vortex_bail!(
                "{} plugin does not recognize the serialized ID {}",
                LayoutPlugin::id(self),
                parts.serialized_id
            );
        };
        vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
        parts.children.child(0, parts.dtype)?;
        for (idx, zone_map) in data.zone_maps.iter().enumerate() {
            // The dtype of a table that stores an unknown aggregate is unknown too.
            if data.has_known_aggregates(idx) {
                parts.children.child(idx + 1, zone_map.table_dtype())?;
            }
        }
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
