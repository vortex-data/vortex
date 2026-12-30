// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `vortex.encrypted` layout: one child whose data segments are encrypted with one key.
//!
//! The file writer inserts these layouts. They are not a strategy that users compose, so that the
//! protection of a column never depends on where a strategy places them. Readers decrypt the data
//! segments of the child's subtree as an explicit step of the read: the layout's reader reads the
//! child through a segment source that decrypts with the layout's key.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use futures::FutureExt;
use prost::Message;
use vortex_array::dtype::DType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_layout::DynLayout;
use vortex_layout::Layout;
use vortex_layout::LayoutBuildContext;
use vortex_layout::LayoutChildType;
use vortex_layout::LayoutDeserialization;
use vortex_layout::LayoutId;
use vortex_layout::LayoutParts;
use vortex_layout::LayoutPlugin;
use vortex_layout::LayoutReaderContext;
use vortex_layout::LayoutReaderRef;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutSerialization;
use vortex_layout::VTable;
use vortex_layout::layout_children;
use vortex_layout::plan::physical::PlanRef;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentCacheSourceAdapter;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Footer;
use crate::encryption::CipherResolver;
use crate::encryption::EncryptionSpec;
use crate::segments::DecryptingSegmentSource;

/// The ID of the `vortex.encrypted` layout.
pub(crate) const ENCRYPTED_LAYOUT_ID: &str = "vortex.encrypted";

/// The layout of a subtree whose data segments are encrypted with one key.
#[derive(Clone, Debug)]
pub(crate) struct Encrypted;

/// The data of a `vortex.encrypted` layout.
#[derive(Clone, Debug)]
pub(crate) struct EncryptedData {
    /// The index of the key's spec in the footer's
    /// [encryption specs](crate::Footer::encryption_specs).
    pub(super) spec: u16,
}

impl fmt::Display for EncryptedData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec: {}", self.spec)
    }
}

/// The serialized metadata of a `vortex.encrypted` layout.
#[derive(prost::Message)]
pub(crate) struct EncryptedMetadata {
    /// The index of the key's spec in the footer's encryption specs. The default, 0, is the
    /// footer key.
    #[prost(uint32, tag = "1")]
    spec: u32,
}

impl Encrypted {
    /// Wrap `child`, whose data segments are encrypted with the key of the footer's encryption
    /// spec `spec`.
    pub(crate) fn wrap(child: LayoutRef, spec: u16) -> LayoutRef {
        let dtype = child.dtype().clone();
        let row_count = child.row_count();
        LayoutParts::new(
            Encrypted,
            dtype,
            row_count,
            Vec::new(),
            layout_children(vec![child]),
            EncryptedData { spec },
        )
        .into_typed()
        .into_layout()
    }
}

impl VTable for Encrypted {
    type LayoutData = EncryptedData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new(ENCRYPTED_LAYOUT_ID);
        *ID
    }

    fn nslots(_layout: &Layout<Self>) -> usize {
        1
    }

    fn child_dtype(layout: &Layout<Self>, slot: usize) -> VortexResult<DType> {
        match slot {
            0 => Ok(layout.dtype().clone()),
            _ => vortex_bail!("Encrypted layout child index out of bounds: {slot}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, slot: usize) -> LayoutChildType {
        match slot {
            0 => LayoutChildType::Transparent("data".into()),
            _ => vortex_panic!("Encrypted layout child index out of bounds: {slot}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        _segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        let decryption = DecryptionContext::get(ctx)?;
        let source = decryption.source(layout.spec)?;
        layout
            .slot(0)?
            .vortex_expect("Encrypted layout has its data child")
            .new_reader(name, source, session, ctx)
    }

    fn new_plan(_layout: &Layout<Self>) -> VortexResult<PlanRef> {
        vortex_bail!("Scans with the planner-driven executor do not support encrypted layouts yet")
    }
}

/// The metadata of a `vortex.encrypted` layout names the encryption spec of its key.
impl LayoutPlugin for Encrypted {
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
        let metadata = EncryptedMetadata {
            spec: u32::from(layout.spec),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.encode_to_vec(),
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
        let metadata = EncryptedMetadata::decode(parts.metadata)?;
        let spec = u16::try_from(metadata.spec).map_err(|_| {
            vortex_err!(
                "Encrypted layout refers to encryption spec {}, beyond the u16 range",
                metadata.spec
            )
        })?;
        vortex_ensure!(
            parts.segment_ids.is_empty(),
            "Encrypted layout must not own segments, but owns {}",
            parts.segment_ids.len()
        );
        // Readers ignore trailing children, so that a later writer can append auxiliary ones.
        vortex_ensure!(
            parts.children.nchildren() >= 1,
            "Encrypted layout requires its data child"
        );
        let child = parts.children.child(0, parts.dtype)?;
        vortex_ensure_eq!(
            child.row_count(),
            parts.row_count,
            "Encrypted layout's child row count does not match the layout"
        );
        Ok(parts.into_layout(self, EncryptedData { spec }))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

/// How a file decrypts the data segments of its `vortex.encrypted` layouts.
#[derive(Clone)]
pub(crate) struct LayoutDecryption {
    resolver: Arc<CipherResolver>,
    /// The cache that holds decrypted segments, if the reader asked for one.
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
}

impl LayoutDecryption {
    pub(crate) fn new(
        resolver: Arc<CipherResolver>,
        plaintext_cache: Option<Arc<dyn SegmentCache>>,
    ) -> Self {
        Self {
            resolver,
            plaintext_cache,
        }
    }

    /// The segment source and the context of a reader tree of `footer` that reads `source`.
    ///
    /// The encrypted layouts of the tree decrypt the segments of `source`, so that every wrapper
    /// of the file's segment source, such as usage tracking, sees their reads. With a plaintext
    /// cache, the tree's other reads, which are not encrypted, are cached too.
    pub(crate) fn reader_tree(
        &self,
        footer: &Footer,
        source: Arc<dyn SegmentSource>,
    ) -> (Arc<dyn SegmentSource>, LayoutReaderContext) {
        let context = Arc::new(DecryptionContext {
            footer: footer.clone(),
            source: Arc::clone(&source),
            resolver: Arc::clone(&self.resolver),
            plaintext_cache: self.plaintext_cache.clone(),
        });
        let ctx = LayoutReaderContext::new().with(*DECRYPTION_CONTEXT_ID, Arc::clone(&context));
        (context.cached(source), ctx)
    }
}

/// What the readers of `vortex.encrypted` layouts need from the file they read.
struct DecryptionContext {
    footer: Footer,
    /// The file's segment source, which returns data segments as they are stored.
    source: Arc<dyn SegmentSource>,
    resolver: Arc<CipherResolver>,
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
}

static DECRYPTION_CONTEXT_ID: CachedId = CachedId::new("vortex.file.decryption_context");

impl DecryptionContext {
    fn get(ctx: &LayoutReaderContext) -> VortexResult<Arc<Self>> {
        ctx.get::<Self>(*DECRYPTION_CONTEXT_ID).ok_or_else(|| {
            vortex_err!(
                "Encrypted layouts can only be read through a VortexFile opened with \
                 VortexOpenOptions"
            )
        })
    }

    /// The segment source that the child of a layout encrypted with spec `spec` reads.
    ///
    /// It decrypts the file's segment source, not the source the layout was given, which a
    /// parent encrypted layout already decrypts with its own key.
    fn source(&self, spec: u16) -> VortexResult<Arc<dyn SegmentSource>> {
        let encryption = self
            .footer
            .encryption_specs()
            .get(usize::from(spec))
            .ok_or_else(|| {
                vortex_err!(
                    "Encrypted layout refers to encryption spec {spec}, but the footer has only {}",
                    self.footer.encryption_specs().len()
                )
            })?
            .clone();
        let decrypting: Arc<dyn SegmentSource> = Arc::new(DecryptingSegmentSource::data(
            Arc::clone(&self.source),
            &self.footer,
            encryption.clone(),
            &self.resolver,
        ));
        if self.plaintext_cache.is_none() {
            return Ok(decrypting);
        }

        // The plaintext cache can outlive the file, and readers with other keys can share it.
        // Retrieve the key before a cached segment is returned, so that a reader without the key
        // cannot read its segments from the cache.
        Ok(Arc::new(KeyGatedSegmentSource {
            inner: self.cached(decrypting),
            spec: encryption,
            resolver: Arc::clone(&self.resolver),
        }))
    }

    /// Cache the segments that `source` returns in the plaintext cache, if there is one.
    fn cached(&self, source: Arc<dyn SegmentSource>) -> Arc<dyn SegmentSource> {
        match &self.plaintext_cache {
            Some(cache) => Arc::new(SegmentCacheSourceAdapter::new(Arc::clone(cache), source)),
            None => source,
        }
    }
}

/// A [`SegmentSource`] that returns a segment only after it retrieved the key of `spec`.
struct KeyGatedSegmentSource {
    inner: Arc<dyn SegmentSource>,
    spec: EncryptionSpec,
    resolver: Arc<CipherResolver>,
}

impl SegmentSource for KeyGatedSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let spec = self.spec.clone();
        let resolver = Arc::clone(&self.resolver);
        let read = self.inner.request(id);
        async move {
            resolver
                .cipher(&spec)
                .await
                .map_err(|err| vortex_err!("Cannot decrypt segment {}: {err}", *id))?;
            read.await
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use rstest::rstest;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::test_harness::check_metadata;
    use vortex_error::VortexResult;
    use vortex_layout::Layout;
    use vortex_layout::LayoutBuildContext;
    use vortex_layout::LayoutDeserialization;
    use vortex_layout::LayoutPlugin;
    use vortex_layout::LayoutRef;
    use vortex_layout::layout_children;
    use vortex_layout::layouts::flat::Flat;
    use vortex_layout::segments::SegmentId;
    use vortex_session::VortexSession;
    use vortex_session::registry::Id;
    use vortex_session::registry::ReadContext;

    use super::Encrypted;
    use super::EncryptedMetadata;

    const ROWS: u64 = 4;

    fn dtype() -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    fn flat(row_count: u64) -> LayoutRef {
        Layout::<Flat>::new(
            row_count,
            dtype(),
            SegmentId::from(0),
            ReadContext::new(Vec::<Id>::new()),
        )
        .into_layout()
    }

    fn deserialize(
        children: Vec<LayoutRef>,
        segment_ids: Vec<SegmentId>,
        spec: u32,
    ) -> VortexResult<u16> {
        let session = VortexSession::empty();
        let array_read_ctx = ReadContext::new(Vec::<Id>::new());
        let dtype = dtype();
        let children = layout_children(children);
        let metadata = EncryptedMetadata { spec }.encode_to_vec();
        let layout = Encrypted.deserialize(
            LayoutDeserialization {
                serialized_id: LayoutPlugin::id(&Encrypted),
                dtype: &dtype,
                row_count: ROWS,
                metadata: &metadata,
                segment_ids,
                children: children.as_ref(),
            },
            &LayoutBuildContext {
                session: &session,
                array_read_ctx: &array_read_ctx,
            },
        )?;
        Ok(layout.as_::<Encrypted>().spec)
    }

    #[test]
    fn metadata() -> VortexResult<()> {
        let serialized = LayoutPlugin::serialize(
            &Encrypted,
            Encrypted::wrap(flat(ROWS), 7).as_ref(),
            &VortexSession::empty(),
        )?;
        check_metadata("encrypted.metadata", &serialized.metadata);
        Ok(())
    }

    #[test]
    fn ignores_trailing_children() -> VortexResult<()> {
        assert_eq!(deserialize(vec![flat(ROWS), flat(ROWS)], Vec::new(), 3)?, 3);
        Ok(())
    }

    #[rstest]
    #[case::no_child(Vec::new(), Vec::new(), 0, "requires its data child")]
    #[case::owns_segments(vec![flat(ROWS)], vec![SegmentId::from(1)], 0, "must not own segments")]
    #[case::row_count(vec![flat(ROWS - 1)], Vec::new(), 0, "row count does not match")]
    #[case::spec_range(
        vec![flat(ROWS)],
        Vec::new(),
        u32::from(u16::MAX) + 1,
        "beyond the u16 range"
    )]
    fn rejects(
        #[case] children: Vec<LayoutRef>,
        #[case] segment_ids: Vec<SegmentId>,
        #[case] spec: u32,
        #[case] expected: &str,
    ) {
        let err = deserialize(children, segment_ids, spec)
            .err()
            .unwrap_or_else(|| panic!("expected an error containing {expected:?}"));
        assert!(err.to_string().contains(expected), "{err}");
    }
}
