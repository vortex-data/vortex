// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::mem::size_of;
use std::sync::LazyLock;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::Follow;
use flatbuffers::VerifierOptions;
use flatbuffers::WIPOffset;
use flatbuffers::root_with_opts;
use vortex_array::dtype::DType;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_array::flatbuffers::FlatBufferRoot;
use vortex_array::flatbuffers::WriteFlatBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::retained_size::RetainedSize;

use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutContext;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::VTable;
use crate::children::ViewedLayoutChildren;
use crate::flatbuffers::layout;
use crate::layout::core_layout_allocation_bytes;
use crate::layouts::chunked::Chunked;
use crate::layouts::flat::Flat;
use crate::layouts::flat::FlatLayoutMetadata;
use crate::layouts::foreign::ForeignLayout;
use crate::layouts::foreign::ForeignLayoutEncoding;
use crate::layouts::foreign::new_foreign_layout;
use crate::layouts::indexed::Indexed;
use crate::layouts::indexed::IndexedMetadata;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::LegacyStatsMetadata;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedMetadata;
use crate::segments::SegmentId;
use crate::session::LayoutRegistry;
use crate::session::LayoutSessionExt;

static LAYOUT_VERIFIER: LazyLock<VerifierOptions> = LazyLock::new(|| {
    VerifierOptions {
        // Overridden
        max_tables: env::var("VORTEX_MAX_LAYOUT_TABLES")
            .ok()
            .and_then(|lmt| lmt.parse::<usize>().ok())
            .unwrap_or(1000000),
        max_depth: env::var("VORTEX_MAX_LAYOUT_DEPTH")
            .ok()
            .and_then(|lmt| lmt.parse::<usize>().ok())
            .unwrap_or(64),
        // Defaults from flatbuffers
        max_apparent_size: 1 << 31,
        ignore_missing_null_terminator: false,
    }
});

/// A serialized layout node borrowed from its parent adapter.
/// Unmaterialized custom leaves omit plugin-owned state.
pub struct SerializedLayoutView<'a> {
    flatbuffer: &'a FlatBuffer,
    flatbuffer_loc: usize,
    layout_ctx: &'a ReadContext,
    layouts: &'a LayoutRegistry,
    session: &'a VortexSession,
    dtype: DType,
}

impl<'a> SerializedLayoutView<'a> {
    /// Creates a view for a verified node at `flatbuffer_loc`.
    pub(crate) fn new(
        flatbuffer: &'a FlatBuffer,
        flatbuffer_loc: usize,
        layout_ctx: &'a ReadContext,
        layouts: &'a LayoutRegistry,
        session: &'a VortexSession,
        dtype: DType,
    ) -> Self {
        Self {
            flatbuffer,
            flatbuffer_loc,
            layout_ctx,
            layouts,
            session,
            dtype,
        }
    }

    fn layout(&self) -> layout::Layout<'_> {
        // SAFETY: the location comes from a validated table in this immutable buffer.
        unsafe { layout::Layout::follow(self.flatbuffer.as_ref(), self.flatbuffer_loc) }
    }

    pub(crate) fn segment_ids(&self) -> Vec<SegmentId> {
        self.layout()
            .segments()
            .unwrap_or_default()
            .iter()
            .map(SegmentId::from)
            .collect()
    }

    pub(crate) fn projects_builtin_or_foreign(&self) -> bool {
        self.layout_ctx
            .resolve(self.layout().encoding())
            .is_none_or(|id| {
                self.layouts.get(&id).is_none() || core_layout_allocation_bytes(id).is_some()
            })
    }

    pub(crate) fn projected_bytes(&self) -> usize {
        let mut local = RetainedSize::new();
        projected_layout_node_bytes(
            self.layout(),
            self.layout_ctx,
            self.layouts,
            self.session,
            &self.dtype,
            &mut local,
        );
        local.total_bytes()
    }

    pub(crate) fn visit_retained<'size>(&self, size: &mut RetainedSize<'size>)
    where
        'a: 'size,
    {
        size.visit_buffer(self.flatbuffer.as_ref());
        size.add_bytes(self.projected_bytes());
    }
}

/// Parse a [`LayoutRef`] from a layout flatbuffer.
pub fn layout_from_flatbuffer(
    flatbuffer: FlatBuffer,
    dtype: &DType,
    layout_ctx: &ReadContext,
    ctx: &ReadContext,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    layout_from_flatbuffer_with_options(flatbuffer, dtype, layout_ctx, ctx, session, false)
}

fn projected_layout_node_bytes(
    node: layout::Layout<'_>,
    layout_ctx: &ReadContext,
    layouts: &LayoutRegistry,
    session: &VortexSession,
    dtype: &DType,
    size: &mut RetainedSize<'_>,
) {
    let chunked_id = Chunked.id();
    let indexed_id = Indexed.id();
    let zoned_id = Zoned.id();
    let legacy_stats_id = LegacyStats.id();
    let children = node.children().unwrap_or_default();
    let child_count = children.len();
    let segments = node.segments().unwrap_or_default();
    let metadata = node.metadata().map_or(&[][..], |metadata| metadata.bytes());
    let encoding_id = layout_ctx.resolve(node.encoding());
    let is_foreign = encoding_id
        .as_ref()
        .is_none_or(|id| layouts.get(id).is_none());

    if is_foreign {
        size.add_bytes(size_of::<ForeignLayout>());
        size.add_bytes(size_of::<ForeignLayoutEncoding>());
        size.add_bytes(metadata.len());
        size.add_bytes(segments.len().saturating_mul(size_of::<SegmentId>()));
        size.add_bytes(child_count.saturating_mul(size_of::<LayoutRef>()));
        return;
    }

    let Some(encoding_id) = encoding_id else {
        return;
    };
    if let Some(layout_bytes) = core_layout_allocation_bytes(encoding_id) {
        size.add_bytes(layout_bytes);
    }
    size.add_bytes(ViewedLayoutChildren::projected_bytes(child_count));
    size.add_bytes(segments.len().saturating_mul(size_of::<SegmentId>()));

    if encoding_id == indexed_id {
        IndexedMetadata::visit_projected_state(metadata, size);
    } else if encoding_id == zoned_id {
        size.add_bytes(ZonedMetadata::projected_state_bytes(
            metadata, dtype, session,
        ));
    } else if encoding_id == legacy_stats_id {
        size.add_bytes(LegacyStatsMetadata::projected_state_bytes(metadata, dtype));
    } else if encoding_id == Flat.id() {
        size.add_bytes(FlatLayoutMetadata::projected_array_tree_bytes(metadata));
    } else if encoding_id == chunked_id {
        size.add_bytes(
            child_count
                .saturating_add(1)
                .saturating_mul(size_of::<u64>()),
        );
    }
}

/// Parse a [`LayoutRef`] from a layout flatbuffer with unknown-encoding behavior control.
pub fn layout_from_flatbuffer_with_options(
    flatbuffer: FlatBuffer,
    dtype: &DType,
    layout_ctx: &ReadContext,
    ctx: &ReadContext,
    session: &VortexSession,
    allow_unknown: bool,
) -> VortexResult<LayoutRef> {
    VerifiedLayout::try_new(flatbuffer, layout_ctx.clone())?.deserialize(
        dtype,
        ctx,
        session,
        allow_unknown,
    )
}

/// A verified [`FlatBuffer`] and the [`ReadContext`] used to resolve its encoding IDs.
#[derive(Clone, Debug)]
pub struct VerifiedLayout {
    flatbuffer: FlatBuffer,
    layout_ctx: ReadContext,
}

impl VerifiedLayout {
    /// Verifies the root layout before it can be used for deserialization.
    pub fn try_new(flatbuffer: FlatBuffer, layout_ctx: ReadContext) -> VortexResult<Self> {
        root_with_opts::<layout::Layout>(&LAYOUT_VERIFIER, &flatbuffer)?;

        Ok(Self {
            flatbuffer,
            layout_ctx,
        })
    }

    fn root(&self) -> layout::Layout<'_> {
        // SAFETY: `try_new` verified this immutable buffer.
        unsafe { flatbuffers::root_unchecked::<layout::Layout>(&self.flatbuffer) }
    }

    /// Deserializes the root layout, leaving children lazy where the encoding permits it.
    pub fn deserialize(
        &self,
        dtype: &DType,
        ctx: &ReadContext,
        session: &VortexSession,
        allow_unknown: bool,
    ) -> VortexResult<LayoutRef> {
        let layout_session = session.layouts();
        let layouts = layout_session.registry();
        let fb_layout = self.root();
        let encoding_id = self
            .layout_ctx
            .resolve(fb_layout.encoding())
            .ok_or_else(|| vortex_err!("Invalid encoding ID: {}", fb_layout.encoding()))?;
        let encoding = layouts.get(&encoding_id);

        if encoding.is_none() && allow_unknown {
            return foreign_layout_from_fb(fb_layout, dtype, &self.layout_ctx);
        }
        let encoding =
            encoding.ok_or_else(|| vortex_err!("Invalid encoding ID: {}", fb_layout.encoding()))?;

        // SAFETY: `try_new` verified the immutable buffer that `fb_layout` points into.
        let viewed_children = unsafe {
            ViewedLayoutChildren::new_unchecked(
                self.flatbuffer.clone(),
                fb_layout._tab.loc(),
                ctx.clone(),
                self.layout_ctx.clone(),
                layouts.clone(),
                allow_unknown,
                session.clone(),
            )
        };

        let build_ctx = LayoutBuildContext {
            session,
            array_read_ctx: ctx,
        };
        encoding.deserialize(
            LayoutDeserialization {
                serialized_id: encoding_id,
                dtype,
                row_count: fb_layout.row_count(),
                metadata: fb_layout
                    .metadata()
                    .map(|m| m.bytes())
                    .unwrap_or_else(|| &[]),
                segment_ids: fb_layout
                    .segments()
                    .unwrap_or_default()
                    .iter()
                    .map(SegmentId::from)
                    .collect(),
                children: &viewed_children,
            },
            &build_ctx,
        )
    }
}

fn foreign_layout_from_fb(
    fb_layout: layout::Layout<'_>,
    dtype: &DType,
    layout_ctx: &ReadContext,
) -> VortexResult<LayoutRef> {
    let encoding_id = layout_ctx
        .resolve(fb_layout.encoding())
        .ok_or_else(|| vortex_err!("Invalid encoding ID: {}", fb_layout.encoding()))?;

    let children = fb_layout
        .children()
        .unwrap_or_default()
        .iter()
        .map(|child| foreign_layout_from_fb(child, dtype, layout_ctx))
        .collect::<VortexResult<Vec<_>>>()?;

    Ok(new_foreign_layout(
        encoding_id,
        dtype.clone(),
        fb_layout.row_count(),
        fb_layout
            .metadata()
            .map(|m| m.bytes().to_vec())
            .unwrap_or_default(),
        fb_layout
            .segments()
            .unwrap_or_default()
            .iter()
            .map(SegmentId::from)
            .collect(),
        children,
    ))
}

impl dyn DynLayout + '_ {
    /// Serialize the layout into a [`FlatBufferBuilder`].
    ///
    /// Each layout is written by the plugin `session` registers for its in-memory ID, which chooses
    /// the wire ID and metadata.
    pub fn flatbuffer_writer<'a>(
        &'a self,
        ctx: &'a LayoutContext,
        session: &'a VortexSession,
    ) -> impl WriteFlatBuffer<Target<'a> = layout::Layout<'a>> + FlatBufferRoot + 'a {
        LayoutFlatBufferWriter {
            layout: self,
            ctx,
            session,
        }
    }
}

/// An adapter struct for writing a layout to a FlatBuffer.
struct LayoutFlatBufferWriter<'a> {
    layout: &'a dyn DynLayout,
    ctx: &'a LayoutContext,
    session: &'a VortexSession,
}

impl FlatBufferRoot for LayoutFlatBufferWriter<'_> {}

impl WriteFlatBuffer for LayoutFlatBufferWriter<'_> {
    type Target<'fb> = layout::Layout<'fb>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        // First we recurse into the children and write them out
        let child_layouts = self.layout.children()?;
        let children = child_layouts
            .iter()
            .map(|layout| {
                LayoutFlatBufferWriter {
                    layout: layout.as_ref(),
                    ctx: self.ctx,
                    session: self.session,
                }
                .write_flatbuffer(fbb)
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let children = (!children.is_empty()).then(|| fbb.create_vector(&children));

        let serialization = self.session.layout_serialize(self.layout)?;

        // Next we write out the metadata if it's non-empty.
        let metadata = &serialization.metadata;
        let metadata = (!metadata.is_empty()).then(|| fbb.create_vector(metadata));

        let segments = self
            .layout
            .segment_ids()
            .into_iter()
            .map(|s| *s)
            .collect::<Vec<_>>();
        let segments = (!segments.is_empty()).then(|| fbb.create_vector(&segments));

        // Dictionary-encode the layout ID
        let encoding = self
            .ctx
            .intern(&serialization.serialized_id)
            .ok_or_else(|| {
                vortex_err!(
                    "Layout encoding {} not permitted by ctx",
                    serialization.serialized_id
                )
            })?;

        Ok(layout::Layout::create(
            fbb,
            &layout::LayoutArgs {
                encoding,
                row_count: self.layout.row_count(),
                metadata,
                children,
                segments,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use flatbuffers::FlatBufferBuilder;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_session::registry::ReadContext;
    use vortex_utils::RetainedSize;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::layout_from_flatbuffer;
    use super::layout_from_flatbuffer_with_options;
    use crate::DynLayout;
    use crate::LayoutBuildContext;
    use crate::LayoutContext;
    use crate::LayoutDeserialization;
    use crate::LayoutId;
    use crate::LayoutPlugin;
    use crate::LayoutPluginRef;
    use crate::LayoutRef;
    use crate::LayoutSerialization;
    use crate::VTable;
    use crate::flatbuffers::layout as fbl;
    use crate::layouts::chunked::Chunked;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::foreign::foreign_serialization;
    use crate::layouts::foreign::new_foreign_layout;
    use crate::segments::SegmentId;
    use crate::session::LayoutSession;
    use crate::session::LayoutSessionExt;

    fn flat_v0_id() -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.test.flat_v0");
        *ID
    }

    /// Reads flat layouts under both IDs and writes them under the older `vortex.test.flat_v0`,
    /// which it declares only when `declare_v0` is set.
    #[derive(Debug)]
    struct FlatV0 {
        declare_v0: bool,
    }

    impl LayoutPlugin for FlatV0 {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn id(&self) -> LayoutId {
            VTable::id(&Flat)
        }

        fn serialized_ids(&self) -> Vec<LayoutId> {
            let mut ids = vec![VTable::id(&Flat)];
            if self.declare_v0 {
                ids.push(flat_v0_id());
            }
            ids
        }

        fn serialize(
            &self,
            layout: &dyn DynLayout,
            session: &VortexSession,
        ) -> VortexResult<LayoutSerialization> {
            // Both IDs share the flat wire format.
            Ok(LayoutSerialization {
                serialized_id: flat_v0_id(),
                ..LayoutPlugin::serialize(&Flat, layout, session)?
            })
        }

        fn deserialize(
            &self,
            parts: LayoutDeserialization<'_>,
            ctx: &LayoutBuildContext<'_>,
        ) -> VortexResult<LayoutRef> {
            // Both IDs share the flat wire format.
            LayoutPlugin::deserialize(
                &Flat,
                LayoutDeserialization {
                    serialized_id: VTable::id(&Flat),
                    ..parts
                },
                ctx,
            )
        }

        fn is_indivisible(&self) -> bool {
            LayoutPlugin::is_indivisible(&Flat)
        }
    }

    /// The metadata that a foreign layout was read with.
    fn foreign_metadata(layout: &LayoutRef) -> Vec<u8> {
        foreign_serialization(layout.as_ref())
            .map(|serialization| serialization.metadata)
            .unwrap_or_default()
    }

    /// Writes a flat layout through `layout_ctx` with `plugin` registered for flat layouts, then
    /// reads it back.
    fn round_trip(plugin: FlatV0, layout_ctx: &LayoutContext) -> VortexResult<LayoutRef> {
        let session = VortexSession::empty().with::<LayoutSession>();
        let plugin: Arc<dyn LayoutPlugin> = Arc::new(plugin);
        session.layouts().register(LayoutPluginRef::new_arc(plugin));
        let layout = FlatLayout::new(
            10,
            DType::Primitive(PType::I32, Nullability::NonNullable),
            SegmentId::from(0),
            ReadContext::new([]),
        )
        .into_layout();
        let flatbuffer = layout
            .flatbuffer_writer(layout_ctx, &session)
            .write_flatbuffer_bytes()?;
        layout_from_flatbuffer(
            flatbuffer,
            layout.dtype(),
            &ReadContext::new(layout_ctx.to_ids()),
            &ReadContext::new([]),
            &session,
        )
    }

    /// A foreign node keeps its wire ID, so a session that has a plugin for that ID must still
    /// write the node back as it was read rather than hand it to the plugin.
    #[test]
    fn foreign_layout_is_written_back_despite_a_registered_plugin() -> VortexResult<()> {
        let session = VortexSession::empty().with::<LayoutSession>();
        let foreign = new_foreign_layout(
            VTable::id(&Flat),
            DType::Primitive(PType::I32, Nullability::NonNullable),
            10,
            vec![1, 2, 3],
            vec![SegmentId::from(0)],
            vec![],
        );

        let serialization = session.layout_serialize(foreign.as_ref())?;
        assert_eq!(serialization.serialized_id, VTable::id(&Flat));
        assert_eq!(serialization.metadata, vec![1, 2, 3]);
        Ok(())
    }

    #[test]
    fn plugin_chooses_the_wire_id() -> VortexResult<()> {
        let layout_ctx = LayoutContext::default();
        let layout = round_trip(FlatV0 { declare_v0: true }, &layout_ctx)?;
        assert_eq!(layout_ctx.to_ids(), [flat_v0_id()]);
        assert!(layout.is::<Flat>());
        assert_eq!(layout.row_count(), 10);
        Ok(())
    }

    #[test]
    fn layout_context_checks_the_wire_id() {
        let layout_ctx =
            LayoutContext::default().with_allowed_ids(HashSet::from_iter([VTable::id(&Flat)]));
        let Err(error) = round_trip(FlatV0 { declare_v0: true }, &layout_ctx) else {
            panic!("the context does not permit the wire ID");
        };
        assert!(
            error
                .to_string()
                .contains("vortex.test.flat_v0 not permitted by ctx"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn undeclared_wire_id_fails_the_write() {
        let Err(error) = round_trip(FlatV0 { declare_v0: false }, &LayoutContext::default()) else {
            panic!("the plugin does not declare its wire ID");
        };
        assert!(
            error.to_string().contains("undeclared serialized ID"),
            "unexpected error: {error}"
        );
    }

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<LayoutSession>());

    #[test]
    fn lazy_children_project_even_when_buffer_is_shared() -> VortexResult<()> {
        let mut fbb = FlatBufferBuilder::new();
        let first_segments = fbb.create_vector(&[0u32]);
        let first = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 1,
                row_count: 3,
                metadata: None,
                children: None,
                segments: Some(first_segments),
            },
        );
        let second_segments = fbb.create_vector(&[1u32]);
        let second = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 1,
                row_count: 3,
                metadata: None,
                children: None,
                segments: Some(second_segments),
            },
        );
        let children = fbb.create_vector(&[first, second]);
        let root = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 0,
                row_count: 6,
                metadata: None,
                children: Some(children),
                segments: None,
            },
        );
        fbb.finish_minimal(root);
        let (bytes, start) = fbb.collapse();
        let layout_buffer = vortex_array::flatbuffers::FlatBuffer::align_from(
            vortex_buffer::ByteBuffer::from(bytes).slice(start..),
        );
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let layout_ctx = ReadContext::new([VTable::id(&Chunked), VTable::id(&Flat)]);
        let root = layout_from_flatbuffer(
            layout_buffer.clone(),
            &dtype,
            &layout_ctx,
            &ReadContext::new([]),
            &SESSION,
        )?;

        let mut size = RetainedSize::new();
        size.visit_buffer(layout_buffer.as_ref());
        let mut child_count = 0;
        root.visit_layouts(|layout| {
            if layout.view().is_serialized() {
                let before = size.total_bytes();
                size.visit_buffer(layout_buffer.as_ref());
                layout.view().visit_retained(&mut size);
                assert!(size.total_bytes() > before);
                child_count += 1;
            }
            Ok(())
        })?;
        assert_eq!(child_count, 2);
        Ok(())
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn unknown_layout_encoding_allow_unknown() {
        let mut fbb = FlatBufferBuilder::new();

        let child_metadata = fbb.create_vector(&[9u8]);
        let child = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 1,
                row_count: 3,
                metadata: Some(child_metadata),
                children: None,
                segments: None,
            },
        );

        let children = fbb.create_vector(&[child]);
        let metadata = fbb.create_vector(&[1u8, 2, 3]);
        let segments = fbb.create_vector(&[7u32]);
        let root = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 0,
                row_count: 10,
                metadata: Some(metadata),
                children: Some(children),
                segments: Some(segments),
            },
        );
        fbb.finish_minimal(root);
        let (buf, start) = fbb.collapse();
        let layout_buffer = vortex_array::flatbuffers::FlatBuffer::align_from(
            vortex_buffer::ByteBuffer::from(buf).slice(start..),
        );

        let layout_ctx = ReadContext::new([
            LayoutId::new("vortex.test.foreign_layout"),
            LayoutId::new("vortex.test.foreign_child_layout"),
        ]);
        let array_ctx = ReadContext::new([]);

        let layout = layout_from_flatbuffer_with_options(
            layout_buffer,
            &DType::Variant(Nullability::Nullable),
            &layout_ctx,
            &array_ctx,
            &SESSION,
            true,
        )
        .unwrap();

        assert_eq!(layout.encoding_id().as_ref(), "vortex.test.foreign_layout");
        assert_eq!(layout.row_count(), 10);
        assert_eq!(foreign_metadata(&layout), vec![1, 2, 3]);
        assert_eq!(layout.segment_ids().len(), 1);
        assert_eq!(*layout.segment_ids()[0], 7);
        assert_eq!(layout.nchildren(), 1);

        let child = layout.slot(0).unwrap().unwrap();
        assert_eq!(
            child.encoding_id().as_ref(),
            "vortex.test.foreign_child_layout"
        );
        assert_eq!(foreign_metadata(&child), vec![9]);
    }
}
