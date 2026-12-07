// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;

use arcref::ArcRef;
use vortex_array::dtype::DType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::DynLayout;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutRef;
use crate::VTable;
use crate::children::LayoutChildren;
use crate::segments::SegmentId;

/// Shared reference to a registered layout plugin.
pub type LayoutPluginRef = ArcRef<dyn LayoutPlugin>;

/// Context shared while recursively deserializing layouts.
pub struct LayoutBuildContext<'a> {
    /// Session used to resolve plugin-owned metadata.
    pub session: &'a VortexSession,
    /// Array read context referenced by serialized array metadata.
    pub array_read_ctx: &'a ReadContext,
}

/// The wire representation of a layout node, chosen by its plugin.
#[derive(Clone, Debug)]
pub struct LayoutSerialization {
    /// The concrete layout ID to write on the wire.
    pub serialized_id: LayoutId,
    /// Layout-specific metadata written into the layout node.
    pub metadata: Vec<u8>,
}

/// The wire components of a layout node passed to a layout deserializer.
pub struct LayoutDeserialization<'a> {
    /// The exact layout ID found on the wire.
    pub serialized_id: LayoutId,
    /// Logical dtype of this layout.
    pub dtype: &'a DType,
    /// Number of rows in this layout.
    pub row_count: u64,
    /// Layout-specific metadata from the layout node.
    pub metadata: &'a [u8],
    /// Directly referenced segments.
    pub segment_ids: Vec<SegmentId>,
    /// Lazy child access.
    pub children: &'a dyn LayoutChildren,
}

impl LayoutDeserialization<'_> {
    /// Assembles the layout of `vtable` from these wire components and its layout-specific
    /// `data`, which the plugin has validated the components for.
    pub fn into_layout<V: VTable>(self, vtable: &V, data: V::LayoutData) -> LayoutRef {
        LayoutParts::new(
            vtable.clone(),
            self.dtype.clone(),
            self.row_count,
            self.segment_ids,
            self.children.to_arc(),
            data,
        )
        .into_layout()
    }
}

/// Builds the typed layout of `vtable` from `metadata` and the other wire components, through the
/// plugin of `vtable`, as reading a file does.
#[cfg(test)]
pub(crate) fn build_from_metadata<V: VTable + LayoutPlugin>(
    vtable: &V,
    dtype: &DType,
    row_count: u64,
    metadata: &[u8],
    segment_ids: Vec<SegmentId>,
    children: &dyn LayoutChildren,
    ctx: &LayoutBuildContext<'_>,
) -> VortexResult<crate::Layout<V>> {
    let layout = LayoutPlugin::deserialize(
        vtable,
        LayoutDeserialization {
            serialized_id: VTable::id(vtable),
            dtype,
            row_count,
            metadata,
            segment_ids,
            children,
        },
        ctx,
    )?;
    Ok(layout.as_::<V>().clone())
}

/// Registry trait for serializing and deserializing an in-memory layout.
///
/// A plugin writes one in-memory layout, identified by [`id`](Self::id), under one or more
/// [`serialized_ids`](Self::serialized_ids), and it owns the metadata of each: a layout's
/// [`VTable`] knows nothing about how the layout is stored. Its serializer chooses the wire
/// representation, and the layout context validates that the chosen ID is permitted before it is
/// written.
///
/// Every serialized ID is also registered for deserialization, so a plugin may read several
/// historical IDs into the same in-memory layout. A reader that predates a newer ID has no
/// registration for it and reports it as unknown.
pub trait LayoutPlugin: 'static + Send + Sync + Debug {
    /// Returns this plugin as [`Any`].
    fn as_any(&self) -> &dyn Any;

    /// Returns the ID of the in-memory layout that this plugin writes.
    fn id(&self) -> LayoutId;

    /// Returns the serialized layout IDs understood by this plugin, ordered oldest to newest.
    ///
    /// The default uses the in-memory ID as the sole wire ID.
    fn serialized_ids(&self) -> Vec<LayoutId> {
        vec![self.id()]
    }

    /// Serialize `layout` to its wire representation.
    ///
    /// The session calls this only for layouts whose in-memory ID matches [`id`](Self::id).
    /// Implementations in this crate check that as well, so a direct caller gets an error rather
    /// than a panic from the downcast. The returned ID must be declared by
    /// [`serialized_ids`](Self::serialized_ids).
    fn serialize(
        &self,
        layout: &dyn DynLayout,
        session: &VortexSession,
    ) -> VortexResult<LayoutSerialization>;

    /// Deserialize one layout node from its wire representation.
    ///
    /// `parts.serialized_id` identifies the exact representation found on the wire. The session
    /// only routes IDs from [`serialized_ids`](Self::serialized_ids) here. Implementations must
    /// validate the contract of that ID rather than accepting every form the in-memory layout
    /// understands.
    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef>;

    /// Derives child dtypes from a serialized node without materializing its children.
    fn child_dtypes_from_serialized(
        &self,
        _serialized_id: LayoutId,
        _dtype: &DType,
        _metadata: &[u8],
        _child_count: usize,
        _session: &VortexSession,
    ) -> Option<Vec<DType>> {
        None
    }

    /// Returns `true` if this layout is indivisible: its readers never register natural split
    /// boundaries strictly inside their row range (see [`VTable::is_indivisible`]).
    ///
    /// A parent asks the plugin, which it finds by wire ID, before it has deserialized the child.
    /// The answer must agree with [`VTable::is_indivisible`] of the layout that this plugin
    /// reads, so a plugin for a typed layout forwards to its vtable.
    fn is_indivisible(&self) -> bool;
}

impl Display for dyn LayoutPlugin + '_ {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.id())
    }
}

impl PartialEq for dyn LayoutPlugin + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for dyn LayoutPlugin + '_ {}

impl dyn LayoutPlugin + '_ {
    /// Returns whether this plugin is vtable `V`.
    pub fn is<V: VTable>(&self) -> bool {
        self.as_opt::<V>().is_some()
    }

    /// Downcasts this plugin to vtable `V`.
    pub fn as_<V: VTable>(&self) -> &V {
        self.as_opt::<V>()
            .vortex_expect("layout encoding type mismatch")
    }

    /// Attempts to downcast this plugin to vtable `V`.
    pub fn as_opt<V: VTable>(&self) -> Option<&V> {
        self.as_any().downcast_ref()
    }
}
