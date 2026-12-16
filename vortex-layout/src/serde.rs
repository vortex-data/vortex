// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::sync::LazyLock;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::UOffsetT;
use flatbuffers::VerifierOptions;
use flatbuffers::WIPOffset;
use flatbuffers::root_with_opts;
use vortex_array::dtype::DType;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_array::flatbuffers::FlatBufferInterner;
use vortex_array::flatbuffers::FlatBufferRoot;
use vortex_array::flatbuffers::WriteFlatBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_map::HashMap;

use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutContext;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::children::ViewedLayoutChildren;
use crate::flatbuffers::layout;
use crate::layouts::foreign::new_foreign_layout;
use crate::segments::SegmentId;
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
                session.downgrade(),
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

/// A `fb::Layout` table, identified by its scalar fields and the offsets of its already interned
/// vectors, so that identical subtrees (for example repeated all-null columns in wide sparse
/// structs) are written once and shared as a FlatBuffer DAG.
#[derive(Hash, PartialEq, Eq)]
struct LayoutKey {
    encoding: u16,
    row_count: u64,
    metadata: Option<UOffsetT>,
    segments: Option<UOffsetT>,
    children: Option<UOffsetT>,
}

/// An adapter struct for writing a layout to a FlatBuffer.
struct LayoutFlatBufferWriter<'a> {
    layout: &'a dyn DynLayout,
    ctx: &'a LayoutContext,
    session: &'a VortexSession,
}

impl FlatBufferRoot for LayoutFlatBufferWriter<'_> {}

/// Writes every distinct `fb::Layout` table once per builder.
///
/// Children are interned before their parent, so equal subtrees have equal offsets and each key
/// hashes in time proportional to its own fan-out. Metadata, segment and child vectors are shared
/// through a [`FlatBufferInterner`] even between tables that differ.
#[derive(Default)]
struct LayoutInterner {
    layouts: HashMap<LayoutKey, UOffsetT>,
    shared: FlatBufferInterner,
}

impl LayoutFlatBufferWriter<'_> {
    fn write_node<'fb>(
        &self,
        layout: &dyn DynLayout,
        fbb: &mut FlatBufferBuilder<'fb>,
        interner: &mut LayoutInterner,
    ) -> VortexResult<WIPOffset<layout::Layout<'fb>>> {
        let child_offsets = layout
            .children()?
            .iter()
            .map(|child| Ok(self.write_node(child.as_ref(), fbb, interner)?.value()))
            .collect::<VortexResult<Vec<_>>>()?;

        let serialization = self.session.layout_serialize(layout)?;
        let segments: Vec<u32> = layout.segment_ids().into_iter().map(|s| *s).collect();

        // Dictionary-encode the layout ID.
        let encoding = self
            .ctx
            .intern(&serialization.serialized_id)
            .ok_or_else(|| {
                vortex_err!(
                    "Layout encoding {} not permitted by ctx",
                    serialization.serialized_id
                )
            })?;

        let shared = &mut interner.shared;
        let key = LayoutKey {
            encoding,
            row_count: layout.row_count(),
            metadata: (!serialization.metadata.is_empty())
                .then(|| shared.write_bytes(fbb, &serialization.metadata)),
            segments: (!segments.is_empty()).then(|| shared.write_u32s(fbb, &segments)),
            children: (!child_offsets.is_empty())
                .then(|| shared.write_offsets(fbb, &child_offsets)),
        };

        if let Some(&offset) = interner.layouts.get(&key) {
            return Ok(WIPOffset::new(offset));
        }
        let offset = layout::Layout::create(
            fbb,
            &layout::LayoutArgs {
                encoding: key.encoding,
                row_count: key.row_count,
                metadata: key.metadata.map(WIPOffset::new),
                children: key.children.map(WIPOffset::new),
                segments: key.segments.map(WIPOffset::new),
            },
        );
        interner.layouts.insert(key, offset.value());
        Ok(offset)
    }
}

impl WriteFlatBuffer for LayoutFlatBufferWriter<'_> {
    type Target<'fb> = layout::Layout<'fb>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        self.write_node(self.layout, fbb, &mut LayoutInterner::default())
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use flatbuffers::FlatBufferBuilder;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::flatbuffers::FlatBuffer;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::SessionVar;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_session::registry::ReadContext;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::layout_from_flatbuffer;
    use super::layout_from_flatbuffer_with_options;
    use crate::DynLayout;
    use crate::LayoutBuildContext;
    use crate::LayoutChildType;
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
    use crate::layouts::struct_::StructLayout;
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
        let layout_buffer = FlatBuffer::align_from(ByteBuffer::from(buf).slice(start..));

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

    fn unknown_leaf_id() -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.test.unknown_leaf");
        *ID
    }

    /// The index of `vortex.test.unknown_leaf` in the layout context of `chunked_layout`.
    const UNKNOWN_LEAF: u16 = 1;
    /// An index past the end of the layout context of `chunked_layout`.
    const OUT_OF_RANGE: u16 = 2;

    /// Reads a chunked layout with one leaf chunk for each index in `leaf_encodings`. An index
    /// refers to the layout context `[vortex.chunked, vortex.test.unknown_leaf]`. Chunk `i` has
    /// one row and references segment `i`.
    fn chunked_layout(leaf_encodings: &[u16], allow_unknown: bool) -> VortexResult<LayoutRef> {
        let mut fbb = FlatBufferBuilder::new();
        let leaves = leaf_encodings
            .iter()
            .zip(0u32..)
            .map(|(&encoding, segment)| {
                let segments = fbb.create_vector(&[segment]);
                fbl::Layout::create(
                    &mut fbb,
                    &fbl::LayoutArgs {
                        encoding,
                        row_count: 1,
                        metadata: None,
                        children: None,
                        segments: Some(segments),
                    },
                )
            })
            .collect::<Vec<_>>();
        let children = fbb.create_vector(&leaves);
        let root = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 0,
                row_count: u64::try_from(leaves.len())?,
                metadata: None,
                children: Some(children),
                segments: None,
            },
        );
        fbb.finish_minimal(root);
        let (buf, start) = fbb.collapse();
        layout_from_flatbuffer_with_options(
            FlatBuffer::align_from(ByteBuffer::from(buf).slice(start..)),
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            &ReadContext::new([VTable::id(&Chunked), unknown_leaf_id()]),
            &ReadContext::new([]),
            &SESSION,
            allow_unknown,
        )
    }

    #[test]
    fn visit_layouts_reads_an_allowed_unknown_leaf_as_slot_does() -> VortexResult<()> {
        let layout = chunked_layout(&[UNKNOWN_LEAF], true)?;
        let mut visits = Vec::new();
        layout.visit_layouts(|visited| {
            visits.push((visited.path().to_vec(), visited.segment_ids().to_vec()));
            Ok(())
        })?;

        let leaf = layout.slot(0)?.expect("the chunk is present");
        assert_eq!(leaf.encoding_id().as_ref(), "vortex.test.unknown_leaf");
        assert_eq!(
            visits,
            [
                (vec![], vec![]),
                (vec![LayoutChildType::Chunk((0, 0))], leaf.segment_ids()),
            ]
        );
        Ok(())
    }

    // `allow_unknown` admits an encoding that the session does not know, but not an index that
    // names no encoding.
    #[rstest]
    #[case::unknown_leaf(
        UNKNOWN_LEAF,
        false,
        "Unknown layout encoding: vortex.test.unknown_leaf"
    )]
    #[case::out_of_range_leaf(OUT_OF_RANGE, true, "Unknown layout encoding index: 2")]
    fn visit_layouts_rejects_a_leaf_that_slot_rejects(
        #[case] leaf_encoding: u16,
        #[case] allow_unknown: bool,
        #[case] message: &str,
    ) -> VortexResult<()> {
        let layout = chunked_layout(&[leaf_encoding], allow_unknown)?;
        let Err(walk_error) = layout.visit_layouts(|_| Ok(())) else {
            panic!("the walk accepts the leaf");
        };
        let Err(slot_error) = layout.slot(0) else {
            panic!("`slot` accepts the leaf");
        };
        for error in [walk_error, slot_error] {
            assert!(
                error.to_string().contains(message),
                "unexpected error: {error}"
            );
        }
        Ok(())
    }

    #[test]
    fn visit_layouts_stops_at_the_first_error_from_the_visitor() -> VortexResult<()> {
        let layout = chunked_layout(&[UNKNOWN_LEAF, UNKNOWN_LEAF], true)?;
        let mut paths = Vec::new();
        let Err(error) = layout.visit_layouts(|visited| {
            paths.push(visited.path().to_vec());
            if visited.path().is_empty() {
                Ok(())
            } else {
                Err(vortex_err!("stop at the first chunk"))
            }
        }) else {
            panic!("the walk ignores the error from the visitor");
        };
        assert!(
            error.to_string().contains("stop at the first chunk"),
            "unexpected error: {error}"
        );
        // The walk visits the root and the first chunk, but not the second chunk.
        assert_eq!(paths, [vec![], vec![LayoutChildType::Chunk((0, 0))]]);
        Ok(())
    }

    #[test]
    fn deduplicates_identical_layout_subtrees_in_flatbuffer() -> VortexResult<()> {
        let cols = 500;
        let col_dtype = DType::Utf8(Nullability::Nullable);
        let names: FieldNames = (0..cols).map(|i| format!("c{i:03}")).collect();
        let struct_dtype = DType::Struct(
            StructFields::new(names, vec![col_dtype.clone(); cols]),
            Nullability::NonNullable,
        );
        let array_ctx = ReadContext::new(ArrayContext::empty().to_ids());
        let shared_seg = SegmentId::from(0u32);
        let unique_seg = SegmentId::from(1u32);

        let children: Vec<LayoutRef> = (0..cols)
            .map(|i| {
                let seg = if i == 0 { unique_seg } else { shared_seg };
                FlatLayout::new(131_072, col_dtype.clone(), seg, array_ctx.clone()).into_layout()
            })
            .collect();
        let root = StructLayout::new(131_072, struct_dtype.clone(), children).into_layout();

        let layout_ctx = LayoutContext::empty();
        let fb = root
            .flatbuffer_writer(&layout_ctx, &SESSION)
            .write_flatbuffer_bytes()?;

        // Without DAG deduplication, 500 FlatLayout tables take ~20 KiB; with deduplication,
        // 499 identical leaves share one table, leaving only the children offset vector (~2.2 KiB).
        assert!(
            fb.len() < 4096,
            "expected deduplicated layout flatbuffer < 4 KiB, got {} bytes",
            fb.len()
        );

        let roundtripped = layout_from_flatbuffer(
            fb,
            &struct_dtype,
            &ReadContext::new(layout_ctx.to_ids()),
            &array_ctx,
            &SESSION,
        )?;
        let rt_children = roundtripped.children()?;
        assert_eq!(rt_children.len(), cols);
        assert_eq!(rt_children[0].segment_ids(), vec![unique_seg]);
        for child in &rt_children[1..] {
            assert_eq!(child.row_count(), 131_072);
            assert_eq!(child.segment_ids(), vec![shared_seg]);
        }
        Ok(())
    }

    #[test]
    fn viewed_layout_cached_in_session_var_breaks_cycle_and_errors_after_session_drop()
    -> VortexResult<()> {
        #[derive(Debug)]
        struct CachedLayoutVar {
            _layout: LayoutRef,
            alive: Arc<AtomicUsize>,
        }

        impl Drop for CachedLayoutVar {
            fn drop(&mut self) {
                self.alive.fetch_sub(1, Ordering::SeqCst);
            }
        }

        impl SessionVar for CachedLayoutVar {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        let col_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let struct_dtype = DType::Struct(
            StructFields::from_iter([("a", col_dtype.clone())]),
            Nullability::NonNullable,
        );
        let array_ctx = ReadContext::new(ArrayContext::empty().to_ids());
        let child = FlatLayout::new(4, col_dtype, SegmentId::from(0), array_ctx.clone());
        let root =
            StructLayout::new(4, struct_dtype.clone(), vec![child.into_layout()]).into_layout();

        let layout_ctx = LayoutContext::empty();
        let fb = root
            .flatbuffer_writer(&layout_ctx, &SESSION)
            .write_flatbuffer_bytes()?;

        let alive = Arc::new(AtomicUsize::new(1));
        let lazy_layout = {
            let session = VortexSession::empty().with::<LayoutSession>();
            let deserialized = layout_from_flatbuffer(
                fb,
                &struct_dtype,
                &ReadContext::new(layout_ctx.to_ids()),
                &array_ctx,
                &session,
            )?;
            session.register(CachedLayoutVar {
                _layout: Arc::clone(&deserialized),
                alive: Arc::clone(&alive),
            });
            deserialized
        };

        assert_eq!(
            alive.load(Ordering::SeqCst),
            0,
            "session holding a viewed LayoutRef must drop immediately"
        );

        let Err(err) = lazy_layout.slot(StructLayout::field_slot(0)) else {
            panic!("materializing a lazy child after session drop must fail");
        };
        assert!(
            err.to_string().starts_with(
                "Cannot deserialize child layout 'vortex.flat': the VortexSession that parsed this layout has been dropped"
            ),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
