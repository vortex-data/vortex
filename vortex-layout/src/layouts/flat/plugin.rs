// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Flat`]: the wire format of the layout.

use std::any::Any;

use vortex_array::DeserializeMetadata;
use vortex_array::ProstMetadata;
use vortex_array::SerializeMetadata;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Flat;
use super::FlatData;
use super::FlatLayoutMetadata;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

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
        let metadata: ProstMetadata<FlatLayoutMetadata> = ProstMetadata(FlatLayoutMetadata {
            array_encoding_tree: layout.array_tree.as_ref().map(|bytes| bytes.to_vec()),
        });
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
        let metadata = &<ProstMetadata<FlatLayoutMetadata> as DeserializeMetadata>::deserialize(
            parts.metadata,
        )?;
        let layout = parts.build(self, ctx, |args| {
            if args.segment_ids.len() != 1 {
                vortex_bail!("Flat layout must have exactly one segment ID");
            }
            if args.children.nchildren() != 0 {
                vortex_bail!("Flat layout must not have children");
            }
            Ok(FlatData {
                segment_id: args.segment_ids[0],
                ctx: args.array_read_ctx.clone(),
                array_tree: metadata
                    .array_encoding_tree
                    .as_ref()
                    .map(|bytes| ByteBuffer::from(bytes.clone())),
            })
        })?;
        Ok(layout.into_layout())
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
