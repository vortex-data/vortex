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
use crate::Layout;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutRef;
use crate::VTable;
use crate::children::LayoutChildren;
use crate::segments::SegmentId;

/// Shared reference to a registered layout plugin.
pub type LayoutPluginRef = ArcRef<dyn LayoutPlugin>;

/// Common fields available while deserializing layout-specific data.
pub struct LayoutDeserializeArgs<'a> {
    /// Session used to resolve plugin-owned metadata.
    pub session: &'a VortexSession,
    /// Array read context referenced by serialized array metadata.
    pub array_read_ctx: &'a ReadContext,
    /// Logical dtype of this layout.
    pub dtype: &'a DType,
    /// Number of rows in this layout.
    pub row_count: u64,
    /// Directly referenced segments.
    pub segment_ids: Vec<SegmentId>,
    /// Lazy child access.
    pub children: &'a dyn LayoutChildren,
}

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

impl<'a> LayoutDeserialization<'a> {
    /// Builds the typed layout of `vtable` from these wire components.
    ///
    /// `layout_data` validates the components and returns the layout-specific data. It runs
    /// before the layout is assembled, so a layout is only built from components that it accepts.
    pub fn build<V: VTable>(
        self,
        vtable: &V,
        ctx: &LayoutBuildContext<'_>,
        layout_data: impl FnOnce(&LayoutDeserializeArgs<'_>) -> VortexResult<V::LayoutData>,
    ) -> VortexResult<Layout<V>> {
        let args = LayoutDeserializeArgs {
            session: ctx.session,
            array_read_ctx: ctx.array_read_ctx,
            dtype: self.dtype,
            row_count: self.row_count,
            segment_ids: self.segment_ids,
            children: self.children,
        };
        let data = layout_data(&args)?;
        Ok(LayoutParts::new(
            vtable.clone(),
            args.dtype.clone(),
            args.row_count,
            args.segment_ids,
            args.children.to_arc(),
            data,
        )
        .into_typed())
    }
}

/// Builds the typed layout of `vtable` from `metadata` and the other wire components, through the
/// plugin of `vtable`, as reading a file does.
#[cfg(test)]
pub(crate) fn build_from_metadata<V, M>(
    vtable: &V,
    dtype: &DType,
    row_count: u64,
    metadata: &M,
    segment_ids: Vec<SegmentId>,
    children: &dyn LayoutChildren,
    ctx: &LayoutBuildContext<'_>,
) -> VortexResult<Layout<V>>
where
    V: VTable + LayoutPlugin,
    M: vortex_array::SerializeMetadata + Clone,
{
    let metadata = metadata.clone().serialize();
    let layout = LayoutPlugin::deserialize(
        vtable,
        LayoutDeserialization {
            serialized_id: VTable::id(vtable),
            dtype,
            row_count,
            metadata: &metadata,
            segment_ids,
            children,
        },
        ctx,
    )?;
    Ok(layout.as_::<V>().clone())
}

/// Registry trait for serializing and deserializing an in-memory layout.
///
/// A plugin writes one in-memory layout, identified by [`id`](Self::id). It declares the wire IDs
/// that it reads and writes separately, and it owns the metadata of each: a layout's
/// [`VTable`] knows nothing about how the layout is stored. The layout context validates that
/// the chosen wire ID is permitted before it is written.
///
/// A plugin can retain historical read IDs after it stops writing them. A reader that predates a
/// newer ID has no registration for it and reports it as unknown.
pub trait LayoutPlugin: 'static + Send + Sync + Debug {
    /// Returns this plugin as [`Any`].
    fn as_any(&self) -> &dyn Any;

    /// Returns the ID of the in-memory layout that this plugin writes.
    fn id(&self) -> LayoutId;

    /// Returns the wire IDs that [`deserialize`](Self::deserialize) accepts, oldest to newest.
    ///
    /// [`LayoutSession::register`](crate::session::LayoutSession::register) makes this plugin the
    /// reader of each ID. An ID can stay in this list after the plugin stops writing it, so that
    /// old files stay readable.
    ///
    /// By default, a plugin reads only its in-memory [`id`](Self::id).
    fn read_ids(&self) -> Vec<LayoutId> {
        vec![self.id()]
    }

    /// Returns the wire IDs that [`serialize`](Self::serialize) may return.
    ///
    /// By default, a plugin writes only its in-memory [`id`](Self::id).
    fn write_ids(&self) -> Vec<LayoutId> {
        vec![self.id()]
    }

    /// Serialize `layout` to its wire representation.
    ///
    /// The session calls this only for layouts whose in-memory ID matches [`id`](Self::id).
    /// Implementations in this crate check that as well, so a direct caller gets an error rather
    /// than a panic from the downcast. The returned ID must be declared by
    /// [`write_ids`](Self::write_ids).
    fn serialize(
        &self,
        layout: &dyn DynLayout,
        session: &VortexSession,
    ) -> VortexResult<LayoutSerialization>;

    /// Deserialize one layout node from its wire representation.
    ///
    /// `parts.serialized_id` identifies the exact representation found on the wire. The session
    /// only routes IDs from [`read_ids`](Self::read_ids) here. Implementations must validate the
    /// contract of that ID rather than accepting every form the in-memory layout understands.
    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef>;

    /// Returns `true` if this layout is indivisible: its readers never register natural split
    /// boundaries strictly inside their row range (see [`VTable::is_indivisible`]).
    fn is_indivisible(&self) -> bool {
        false
    }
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
