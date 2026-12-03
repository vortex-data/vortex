// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutChildType;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutPluginRef;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::layout::ARC_HEADER_BYTES;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Placeholder layout encoding used when deserializing an unknown layout encoding ID.
#[derive(Clone, Debug)]
pub(crate) struct ForeignLayoutEncoding {
    id: LayoutId,
}

impl ForeignLayoutEncoding {
    pub(crate) fn new(id: LayoutId) -> Self {
        Self { id }
    }
}

impl LayoutPlugin for ForeignLayoutEncoding {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        self.id
    }

    /// Writes a foreign layout back as the node it was read from.
    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(serialization) = foreign_serialization(layout) else {
            vortex_bail!("foreign layout plugin cannot serialize a layout it did not read");
        };
        Ok(serialization)
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        let child_layouts = (0..parts.children.nchildren())
            .map(|idx| parts.children.child(idx, parts.dtype))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(new_foreign_layout(
            self.id,
            parts.dtype.clone(),
            parts.row_count,
            parts.metadata.to_vec(),
            parts.segment_ids,
            child_layouts,
        ))
    }

    fn is_indivisible(&self) -> bool {
        false
    }
}

/// The node that a foreign layout was read from, or `None` if `layout` is not a foreign layout.
pub(crate) fn foreign_serialization(layout: &dyn DynLayout) -> Option<LayoutSerialization> {
    let layout = layout.as_any().downcast_ref::<ForeignLayout>()?;
    Some(LayoutSerialization {
        serialized_id: layout.encoding.id(),
        metadata: layout.metadata.clone(),
    })
}

/// Placeholder layout used when deserializing an unknown layout encoding ID.
#[derive(Clone, Debug)]
pub(crate) struct ForeignLayout {
    encoding: LayoutPluginRef,
    dtype: DType,
    row_count: u64,
    metadata: Vec<u8>,
    segment_ids: Vec<SegmentId>,
    children: Vec<LayoutRef>,
}

impl ForeignLayout {
    pub(crate) fn new(
        encoding_id: LayoutId,
        dtype: DType,
        row_count: u64,
        metadata: Vec<u8>,
        segment_ids: Vec<SegmentId>,
        children: Vec<LayoutRef>,
    ) -> Self {
        let encoding = LayoutPluginRef::new_arc(Arc::new(ForeignLayoutEncoding::new(encoding_id)));

        Self {
            encoding,
            dtype,
            row_count,
            metadata,
            segment_ids,
            children,
        }
    }
}

pub(crate) fn new_foreign_layout(
    encoding_id: LayoutId,
    dtype: DType,
    row_count: u64,
    metadata: Vec<u8>,
    segment_ids: Vec<SegmentId>,
    children: Vec<LayoutRef>,
) -> LayoutRef {
    Arc::new(ForeignLayout::new(
        encoding_id,
        dtype,
        row_count,
        metadata,
        segment_ids,
        children,
    ))
}

impl DynLayout for ForeignLayout {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dyn_to_layout(&self) -> LayoutRef {
        Arc::new(self.clone())
    }

    fn dyn_encoding_id(&self) -> LayoutId {
        self.encoding.id()
    }

    fn dyn_row_count(&self) -> u64 {
        self.row_count
    }

    fn dyn_dtype(&self) -> &DType {
        &self.dtype
    }

    fn dyn_nchildren(&self) -> usize {
        self.children.len()
    }

    fn dyn_nslots(&self) -> usize {
        // A foreign layout is opaque: its children are dense, so each slot is always present.
        self.children.len()
    }

    fn dyn_slot(&self, slot: usize) -> VortexResult<Option<LayoutRef>> {
        Ok(self.children.get(slot).cloned())
    }

    fn dyn_slot_type(&self, slot: usize) -> Option<LayoutChildType> {
        (slot < self.children.len()).then(|| LayoutChildType::Auxiliary(format!("[{slot}]").into()))
    }

    fn dyn_segment_ids(&self) -> Vec<SegmentId> {
        self.segment_ids.clone()
    }

    /// A foreign layout cannot interpret its metadata, so it shows only the size.
    fn dyn_metadata_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.metadata.is_empty() {
            return Ok(());
        }
        write!(f, "{} bytes", self.metadata.len())
    }

    fn dyn_projected_retained_bytes<'a>(
        &'a self,
        pending: &mut Vec<&'a dyn DynLayout>,
        _footprint: &mut crate::layout::LayoutFootprint<'a>,
    ) -> usize {
        pending.extend(self.children.iter().map(Arc::as_ref));

        // The layout and its encoding each live in their own `Arc`.
        size_of::<Self>()
            .saturating_add(size_of::<ForeignLayoutEncoding>())
            .saturating_add(2 * ARC_HEADER_BYTES)
            .saturating_add(self.metadata.capacity())
            .saturating_add(
                self.segment_ids
                    .capacity()
                    .saturating_mul(size_of::<SegmentId>()),
            )
            .saturating_add(
                self.children
                    .capacity()
                    .saturating_mul(size_of::<LayoutRef>()),
            )
    }
    fn dyn_new_reader(
        &self,
        _name: Arc<str>,
        _segment_source: Arc<dyn SegmentSource>,
        _session: &VortexSession,
        _ctx: &crate::LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        vortex_bail!(
            "Cannot read unknown layout encoding '{}'",
            self.encoding.id()
        )
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::DType;
    use vortex_session::registry::ReadContext;

    use super::new_foreign_layout;
    use crate::LayoutId;
    use crate::layout::LayoutFootprint;
    use crate::layouts::file_stats::StatisticsFootprint;
    use crate::layouts::flat::FlatLayout;
    use crate::segments::SegmentId;

    /// A tree built in memory around a foreign layout counts the foreign layout's children and
    /// metadata.
    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn test_projected_retained_bytes_counts_foreign_children() {
        const CHILDREN: u64 = 64;
        const METADATA_BYTES: usize = 4096;

        let children = (0..CHILDREN)
            .map(|_| {
                FlatLayout::new(1, DType::Null, SegmentId::from(0), ReadContext::new([]))
                    .into_layout()
            })
            .collect::<Vec<_>>();
        let children_bytes = children
            .iter()
            .map(|child| {
                child.projected_retained_bytes(
                    &mut StatisticsFootprint::default(),
                    &mut LayoutFootprint::default(),
                )
            })
            .sum::<usize>();
        let foreign = new_foreign_layout(
            LayoutId::new("vortex.test.foreign"),
            DType::Null,
            CHILDREN,
            vec![0; METADATA_BYTES],
            Vec::new(),
            children,
        );

        assert!(
            foreign.projected_retained_bytes(
                &mut StatisticsFootprint::default(),
                &mut LayoutFootprint::default(),
            ) > children_bytes + METADATA_BYTES
        );
    }
}
