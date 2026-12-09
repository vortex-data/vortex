// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Struct`]: the wire format of the layout.

use std::any::Any;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Struct;
use crate::DynLayout;
use crate::EmptyLayoutData;
use crate::Layout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

impl LayoutPlugin for Struct {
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
        let Some(_layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: Vec::new(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        vortex_ensure!(
            parts.metadata.is_empty(),
            "{} layout has no metadata, got {} bytes",
            LayoutPlugin::id(self),
            parts.metadata.len()
        );
        Layout::<Struct>::validate_children(parts.dtype, parts.children.nchildren())?;

        for idx in 0..parts.children.nchildren() {
            let child_row_count = parts.children.child_row_count(idx);
            vortex_ensure_eq!(
                child_row_count,
                parts.row_count,
                "Struct child {idx} row count does not match parent"
            );
        }
        Ok(parts.into_layout(self, EmptyLayoutData))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
