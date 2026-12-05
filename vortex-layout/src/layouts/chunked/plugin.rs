// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Chunked`]: the wire format of the layout.

use std::any::Any;

use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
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
        let chunk_offsets = chunk_offsets(parts.children)?;
        if chunk_offsets.last().copied() != Some(parts.row_count) {
            vortex_bail!("Chunked child row counts do not add up to parent row count");
        }
        Ok(parts.into_layout(self, ChunkedData { chunk_offsets }))
    }

    fn child_dtypes_from_serialized(
        &self,
        serialized_id: LayoutId,
        dtype: &DType,
        metadata: &[u8],
        child_count: usize,
        _session: &VortexSession,
    ) -> Option<Vec<DType>> {
        (serialized_id == LayoutPlugin::id(self) && metadata.is_empty())
            .then(|| vec![dtype.clone(); child_count])
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
