// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`CudaFlat`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use prost::Message;
use vortex::buffer::ByteBuffer;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure_eq;
use vortex::layout::DynLayout;
use vortex::layout::LayoutBuildContext;
use vortex::layout::LayoutDeserialization;
use vortex::layout::LayoutId;
use vortex::layout::LayoutPlugin;
use vortex::layout::LayoutRef;
use vortex::layout::LayoutSerialization;
use vortex::layout::VTable;
use vortex::session::VortexSession;

use super::CudaFlat;
use super::CudaFlatData;

/// A buffer inlined into layout metadata for host-side access.
#[derive(Clone, prost::Message)]
pub struct InlinedBuffer {
    #[prost(uint32, tag = "1")]
    pub(crate) buffer_index: u32,
    #[prost(bytes, tag = "2")]
    pub(crate) data: Vec<u8>,
}

/// Protobuf metadata for [`CudaFlatLayout`](super::CudaFlatLayout).
#[derive(prost::Message)]
pub struct CudaFlatLayoutMetadata {
    #[prost(bytes, tag = "1")]
    pub(crate) array_encoding_tree: Vec<u8>,
    #[prost(message, repeated, tag = "2")]
    pub(crate) host_buffers: Vec<InlinedBuffer>,
}

/// The metadata of a [`CudaFlat`] layout inlines the array tree and the host buffers.
impl LayoutPlugin for CudaFlat {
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
        let metadata = CudaFlatLayoutMetadata {
            array_encoding_tree: layout.array_tree.to_vec(),
            host_buffers: layout
                .host_buffers
                .iter()
                .map(|(&idx, buf)| InlinedBuffer {
                    buffer_index: idx,
                    data: buf.to_vec(),
                })
                .collect(),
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
        let metadata = CudaFlatLayoutMetadata::decode(parts.metadata)?;
        if parts.segment_ids.len() != 1 {
            vortex_bail!("CudaFlatLayout must have exactly one segment ID");
        }
        if parts.children.nchildren() != 0 {
            vortex_bail!("CudaFlatLayout must not have children");
        }
        let host_buffers = metadata
            .host_buffers
            .into_iter()
            .map(|hb| (hb.buffer_index, ByteBuffer::from(hb.data)))
            .collect();
        let data = CudaFlatData {
            segment_id: parts.segment_ids[0],
            ctx: ctx.array_read_ctx.clone(),
            array_tree: ByteBuffer::from(metadata.array_encoding_tree),
            host_buffers: Arc::new(host_buffers),
        };
        Ok(parts.into_layout(self, data))
    }

    fn supports_segment_hints(&self) -> bool {
        VTable::supports_segment_hints(self)
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
