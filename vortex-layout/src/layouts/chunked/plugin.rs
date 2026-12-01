// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Chunked`]: the wire format of the layout.

use std::any::Any;

use vortex_array::DeserializeMetadata;
use vortex_array::EmptyMetadata;
use vortex_array::SerializeMetadata;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Chunked;
use super::ChunkedData;
use super::chunk_offsets;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

impl LayoutPlugin for Chunked {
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
        let metadata: EmptyMetadata = { EmptyMetadata };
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
        let _metadata = &<EmptyMetadata as DeserializeMetadata>::deserialize(parts.metadata)?;
        let layout = parts.build(self, ctx, |args| {
            let chunk_offsets = chunk_offsets(args.children)?;
            if chunk_offsets.last().copied() != Some(args.row_count) {
                vortex_bail!("Chunked child row counts do not add up to parent row count");
            }
            Ok(ChunkedData { chunk_offsets })
        })?;
        Ok(layout.into_layout())
    }
}
