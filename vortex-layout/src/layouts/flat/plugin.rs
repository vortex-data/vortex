// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Flat`]: the wire format of the layout.

use std::any::Any;

use prost::Message;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Flat;
use super::FlatData;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

/// Serialized metadata for the `vortex.flat` layout.
#[derive(prost::Message)]
pub struct FlatLayoutMetadata {
    #[prost(optional, bytes, tag = "1")]
    pub(crate) array_encoding_tree: Option<Vec<u8>>,
}

impl LayoutPlugin for Flat {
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
        let metadata = FlatLayoutMetadata {
            array_encoding_tree: layout.array_tree.as_ref().map(|bytes| bytes.to_vec()),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.encode_to_vec(),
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
        let metadata = FlatLayoutMetadata::decode(parts.metadata)?;
        if parts.segment_ids.len() != 1 {
            vortex_bail!("Flat layout must have exactly one segment ID");
        }
        if parts.children.nchildren() != 0 {
            vortex_bail!("Flat layout must not have children");
        }
        let data = FlatData {
            segment_id: parts.segment_ids[0],
            ctx: ctx.array_read_ctx.clone(),
            array_tree: metadata.array_encoding_tree.map(ByteBuffer::from),
        };
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

impl FlatLayoutMetadata {
    /// Returns the retained bytes copied into flat layout state.
    pub(crate) fn projected_array_tree_bytes(metadata: &[u8]) -> usize {
        Self::decode(metadata)
            .ok()
            .and_then(|metadata| metadata.array_encoding_tree)
            .map_or(0, |tree| tree.len())
    }
}
