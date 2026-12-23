// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::executor::block_on;
use vortex_array::dtype::DType;
use vortex_array::memory::MemorySessionExt;
use vortex_array::session::ArraySessionExt;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::VortexReadAt;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::segments::InstrumentedSegmentCache;
use vortex_layout::segments::NoOpSegmentCache;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentCacheSourceAdapter;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::session::LayoutSessionExt;
use vortex_metrics::DefaultMetricsRegistry;
use vortex_metrics::Label;
use vortex_metrics::MetricsRegistry;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::DeserializeStep;
use crate::EOF_SIZE;
use crate::FIELD_IDS_METADATA_KEY;
use crate::FieldIds;
use crate::FileFieldIds;
use crate::MAX_POSTSCRIPT_SIZE;
use crate::VortexFile;
use crate::footer::Footer;
use crate::segments::BufferSegmentSource;
use crate::segments::FileSegmentSource;
use crate::segments::InitialReadSegmentCache;
use crate::segments::RequestMetrics;

const INITIAL_READ_SIZE: usize = MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE;

struct FooterRead {
    footer: Footer,
    initial_segments: HashMap<SegmentId, ByteBuffer>,
}

/// Open options for a Vortex file reader.
///
/// Options are session-bound because opening a file may need array, layout, dtype, runtime, and
/// memory registries. Construct with [`OpenOptionsSessionExt::open_options`] for the common path.
///
/// The opener first resolves a [`Footer`], then creates a segment source for later scans. Known
/// file metadata can be supplied up front to avoid IO during footer discovery.
#[derive(Clone)]
pub struct VortexOpenOptions {
    /// The session to use for opening the file.
    session: VortexSession,
    /// Cache to use for file segments.
    segment_cache: Option<Arc<dyn SegmentCache>>,
    /// The number of bytes to read when parsing the footer.
    initial_read_size: usize,
    /// An optional, externally provided, file size.
    file_size: Option<u64>,
    /// An optional, externally provided, DType.
    dtype: Option<DType>,
    /// An optional, externally provided, file layout.
    footer: Option<Footer>,
    /// An optional, externally provided, [`FieldIds`] mapping.
    field_ids: Option<FileFieldIds>,
    /// Whether to include user-defined metadata segments when opening the file.
    include_metadata: bool,
    /// A metrics registry for the file.
    metrics_registry: Option<Arc<dyn MetricsRegistry>>,
    /// Default labels applied to all the file's metrics
    labels: Vec<Label>,
    /// Whether to cache file's LayoutReader between scans
    cache_layout_reader: bool,
}

/// Extension trait for constructing [`VortexOpenOptions`] from a session.
pub trait OpenOptionsSessionExt:
    ArraySessionExt + LayoutSessionExt + RuntimeSessionExt + MemorySessionExt
{
    /// Create a new [`VortexOpenOptions`] using the provided session to open a file.
    fn open_options(&self) -> VortexOpenOptions {
        VortexOpenOptions {
            session: self.session(),
            segment_cache: None,
            initial_read_size: INITIAL_READ_SIZE,
            file_size: None,
            dtype: None,
            footer: None,
            field_ids: None,
            include_metadata: false,
            metrics_registry: None,
            labels: Vec::default(),
            cache_layout_reader: false,
        }
    }
}
impl<S: ArraySessionExt + LayoutSessionExt + RuntimeSessionExt + MemorySessionExt>
    OpenOptionsSessionExt for S
{
}

impl VortexOpenOptions {
    /// Return the session this opener is bound to.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Configure how many bytes to read from the end of the file before parsing the footer.
    ///
    /// The actual read is at least large enough to contain the maximum postscript and EOF marker,
    /// and no larger than the file. Increase this when you expect footer segments to be near the
    /// end and want to avoid a second footer read.
    pub fn with_initial_read_size(mut self, initial_read_size: usize) -> Self {
        self.initial_read_size = initial_read_size;
        self
    }

    /// Cache the file's [`LayoutReader`](vortex_layout::LayoutReader) and V2
    /// [`ScanCache`](vortex_scan::prepare::ScanCache) between scans.
    ///
    /// This avoids rebuilding the reader tree or lowered scan plan, and re-reading dictionary
    /// values, for repeated scans of the same [`VortexFile`], at the cost of keeping that state
    /// alive for the lifetime of the file handle.
    pub fn with_layout_reader_cache(mut self) -> Self {
        self.cache_layout_reader = true;
        self
    }

    /// Configure a custom [`SegmentCache`].
    ///
    /// The cache is checked before the underlying file segment source. Segments covered by the
    /// initial footer read are also inserted into an internal first-read cache.
    pub fn with_segment_cache(mut self, segment_cache: Arc<dyn SegmentCache>) -> Self {
        self.segment_cache = Some(segment_cache);
        self
    }

    /// Disable the configured segment cache.
    ///
    /// This is useful when deriving an opener for a source whose buffers have different memory
    /// placement requirements from the configured host cache.
    pub fn without_segment_cache(mut self) -> Self {
        self.segment_cache = None;
        self
    }

    /// Configure a known file size.
    ///
    /// This helps to prevent an I/O request to discover the size of the file.
    /// Of course, all bets are off if you pass an incorrect value.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Configure a known file size.
    ///
    /// This helps to prevent an I/O request to discover the size of the file.
    /// Of course, all bets are off if you pass an incorrect value.
    pub fn with_some_file_size(mut self, file_size: Option<u64>) -> Self {
        self.file_size = file_size;
        self
    }

    /// Configure a known DType.
    ///
    /// If this is provided, then the Vortex file may be opened with fewer I/O requests.
    ///
    /// For Vortex files that do not contain a `DType`, this is required.
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = Some(dtype);
        self
    }

    /// Configure a known file footer.
    ///
    /// If this is provided, then the Vortex file can be opened without performing any I/O.
    /// Once open, the [`Footer`] can be accessed via [`crate::VortexFile::footer`].
    pub fn with_footer(mut self, footer: Footer) -> Self {
        self.dtype = Some(footer.layout().dtype().clone());
        self.footer = Some(footer);
        self
    }

    /// Configure a known [`FieldIds`] mapping.
    ///
    /// When opening a file with a cached [`Footer`], supplying known field IDs avoids reading
    /// the [`FIELD_IDS_METADATA_KEY`] segment again.
    pub fn with_field_ids(mut self, field_ids: impl Into<Arc<FieldIds>>) -> Self {
        self.field_ids = Some(FileFieldIds::Present(field_ids.into()));
        self
    }

    pub(crate) fn has_supplied_field_ids(&self) -> bool {
        self.field_ids.is_some()
    }

    pub(crate) fn with_cached_field_ids(mut self, field_ids: FileFieldIds) -> Self {
        self.field_ids = Some(field_ids);
        self
    }

    /// Include user-defined metadata segments when opening the file.
    ///
    /// By default, opening a file reads only the metadata required to interpret the layout.
    /// Enabling this option loads all metadata segments named by the postscript, which may require
    /// additional reads before the footer is returned.
    pub fn include_metadata(mut self) -> Self {
        self.include_metadata = true;
        self
    }

    /// Configure whether user-defined metadata segments are included when opening the file.
    ///
    /// Enabling this option loads all metadata segments named by the postscript, which may require
    /// additional reads before the footer is returned.
    pub fn with_include_metadata(mut self, include_metadata: bool) -> Self {
        self.include_metadata = include_metadata;
        self
    }

    /// Whether opening the file loads its user-defined metadata segments.
    #[cfg(feature = "multi")]
    pub(crate) fn includes_metadata(&self) -> bool {
        self.include_metadata
    }

    /// Configure a custom [`MetricsRegistry`] implementation.
    pub fn with_metrics_registry(mut self, metrics: Arc<dyn MetricsRegistry>) -> Self {
        self.metrics_registry = Some(metrics);
        self
    }

    /// Adds labels to all the file's metrics.
    pub fn with_labels(mut self, labels: Vec<Label>) -> Self {
        self.labels.extend(labels);
        self
    }

    /// Open a Vortex file using the provided I/O source.
    ///
    /// This is the most common way to open a [`VortexFile`] and tends to provide the best
    /// out-of-the-box performance. The underlying I/O system will continue to be optimised for
    /// different file systems and object stores so we encourage users to use this method
    /// whenever possible and file issues if they encounter problems.
    pub async fn open(self, source: Arc<dyn VortexReadAt>) -> VortexResult<VortexFile> {
        self.open_read(source).await
    }

    /// Open a Vortex file from a filesystem path.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn open_path(self, path: impl AsRef<std::path::Path>) -> VortexResult<VortexFile> {
        use vortex_io::std_file::FileReadAt;
        let handle = self.session.handle();
        let allocator = self.session.allocator();
        let source = Arc::new(FileReadAt::open_with_allocator(path, handle, allocator)?);
        self.open(source).await
    }

    /// Open a Vortex file from an in-memory buffer.
    ///
    /// This uses a `BufferSegmentSource` that resolves segments synchronously
    /// by slicing the buffer directly, bypassing the async I/O pipeline.
    ///
    /// Segment cache and metrics registry settings are ignored for this path.
    pub fn open_buffer<B: Into<ByteBuffer>>(self, buffer: B) -> VortexResult<VortexFile> {
        let buffer: ByteBuffer = buffer.into();

        if self.segment_cache.is_some() {
            tracing::warn!("segment cache is ignored for in-memory `open_buffer`");
        }
        if self.metrics_registry.is_some() {
            tracing::warn!("metrics registry is ignored for in-memory `open_buffer`");
        }

        let cache_layout_reader = self.cache_layout_reader;
        let include_metadata = self.include_metadata;
        let provided_field_ids = self.field_ids.clone();
        let mut opts = self.with_initial_read_size(0);

        let footer = match opts.footer.take() {
            Some(footer) => footer,
            None => block_on(opts.read_footer(&buffer))?.footer,
        };
        footer.validate_file_size(buffer.len() as u64)?;

        let segment_source: Arc<dyn SegmentSource> =
            Arc::new(BufferSegmentSource::new(buffer, footer.segment_locations()));
        let (metadata, field_ids) = block_on(resolve_metadata_and_field_ids(
            &footer,
            Arc::clone(&segment_source),
            include_metadata,
            provided_field_ids,
        ))?;
        let file = VortexFile::new(footer, segment_source, opts.session)
            .with_metadata(metadata)
            .with_field_ids(field_ids);
        Ok(if cache_layout_reader {
            file.with_caching()
        } else {
            file
        })
    }

    /// Open a [`VortexFile`] using any [`VortexReadAt`] implementation.
    ///
    /// This is the common path for files, object stores, and custom random-access sources.
    pub async fn open_read<R: VortexReadAt + Clone>(self, reader: R) -> VortexResult<VortexFile> {
        let segment_cache = self
            .segment_cache
            .clone()
            .unwrap_or_else(|| Arc::new(NoOpSegmentCache));

        let metrics_registry = self
            .metrics_registry
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultMetricsRegistry::default()));

        let FooterRead {
            footer,
            initial_segments,
        } = if let Some(footer) = self.footer {
            if let Some(file_size) = self.file_size {
                footer.validate_file_size(file_size)?;
            }
            FooterRead {
                footer,
                initial_segments: HashMap::default(),
            }
        } else {
            self.read_footer(&reader).await?
        };

        // With a segment cache, also store the segments that the footer read covered, so that a
        // later open given this footer finds them there, instead of reading them again. Keep them
        // in the initial map too: the cache can evict them, or not admit them at all, and the
        // buffers are shared, not copied.
        if self.segment_cache.is_some() {
            for (id, buffer) in &initial_segments {
                segment_cache.put(*id, buffer.clone()).await?;
            }
        }

        let segment_cache = Arc::new(InstrumentedSegmentCache::new(
            InitialReadSegmentCache {
                initial: initial_segments,
                fallback: segment_cache,
            },
            metrics_registry.as_ref(),
            self.labels.clone(),
        ));

        let metrics = RequestMetrics::new(metrics_registry.as_ref(), self.labels);

        // Create a segment source backed by the VortexRead implementation.
        let segment_source = Arc::new(FileSegmentSource::open(
            footer.segment_locations(),
            reader,
            self.session.handle(),
            metrics,
        ));

        // Wrap up the segment source to first resolve segments from the initial read cache.
        let segment_source: Arc<dyn SegmentSource> = Arc::new(SegmentCacheSourceAdapter::new(
            segment_cache,
            segment_source,
        ));

        let (metadata, field_ids) = resolve_metadata_and_field_ids(
            &footer,
            Arc::clone(&segment_source),
            self.include_metadata,
            self.field_ids,
        )
        .await?;
        let file = VortexFile::new(footer, segment_source, self.session.clone())
            .with_metadata(metadata)
            .with_field_ids(field_ids);
        Ok(if self.cache_layout_reader {
            file.with_caching()
        } else {
            file
        })
    }

    async fn read_footer(&self, read: &dyn VortexReadAt) -> VortexResult<FooterRead> {
        // Fetch the file size and perform the initial read.
        let file_size = match self.file_size {
            None => read.size().await?,
            Some(file_size) => file_size,
        };
        let mut initial_read_size = self
            .initial_read_size
            // Make sure we read enough to cover the postscript
            .max(MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE);
        if let Ok(file_size) = usize::try_from(file_size) {
            initial_read_size = initial_read_size.min(file_size);
        }

        let initial_offset = file_size - initial_read_size as u64;
        let initial_read: ByteBuffer = read
            .read_at(initial_offset, initial_read_size, Alignment::none())
            .await?
            .try_into_host()?
            .await?;

        let mut deserializer = Footer::deserializer(initial_read, self.session.clone())
            .with_size(file_size)
            .with_some_dtype(self.dtype.clone());

        let footer = loop {
            match deserializer.deserialize()? {
                DeserializeStep::NeedMoreData { offset, len } => {
                    let more_data = read
                        .read_at(offset, len, Alignment::none())
                        .await?
                        .try_into_host()?
                        .await?;
                    deserializer.prefix_data(more_data);
                }
                DeserializeStep::NeedFileSize => unreachable!("We passed file_size above"),
                DeserializeStep::Done(footer) => break Ok::<_, VortexError>(footer),
            }
        }?;

        // Segment specs describe the data file, not necessarily the byte stream used to
        // deserialize a standalone cached footer. Validate them here, where we know this is the
        // size of the actual data source (see issue #8819).
        footer.validate_file_size(file_size)?;

        // If the initial read happened to cover any segments, then we can populate the
        // segment cache
        let initial_offset = file_size - (deserializer.buffer().len() as u64);
        let initial_segments =
            Self::collect_initial_segments(initial_offset, deserializer.buffer(), &footer)?;

        Ok(FooterRead {
            footer,
            initial_segments,
        })
    }

    /// Collect segments that were covered by the initial read.
    fn collect_initial_segments(
        initial_offset: u64,
        initial_read: &ByteBuffer,
        footer: &Footer,
    ) -> VortexResult<HashMap<SegmentId, ByteBuffer>> {
        let mut initial_read_segments = HashMap::default();

        // Iterate `segment_specs_with_metadata` (not just the segment map) so metadata segments
        // covered by the initial read are cached too. Metadata segments are appended and not
        // offset-sorted, so we skip per-segment rather than partition on offset.
        for (idx, segment) in footer.segment_specs_with_metadata().iter().enumerate() {
            if segment.offset < initial_offset {
                continue;
            }
            let segment_id =
                SegmentId::from(u32::try_from(idx).vortex_expect("Invalid segment ID"));
            let offset =
                usize::try_from(segment.offset - initial_offset).vortex_expect("Invalid offset");
            // The segment map is validated against the file size before this method is called, but
            // still bounds-check here so slicing never depends on that distant validation for panic
            // safety (see issue #8819).
            let end = offset
                .checked_add(segment.length as usize)
                .filter(|end| *end <= initial_read.len())
                .ok_or_else(|| {
                    vortex_err!(
                        "Segment at offset {} with length {} is out of bounds of the \
                         {}-byte initial read",
                        segment.offset,
                        segment.length,
                        initial_read.len(),
                    )
                })?;
            let buffer = initial_read.slice(offset..end).aligned(segment.alignment);
            initial_read_segments.insert(segment_id, buffer);
        }

        Ok(initial_read_segments)
    }
}

async fn resolve_metadata_and_field_ids(
    footer: &Footer,
    segment_source: Arc<dyn SegmentSource>,
    include_metadata: bool,
    provided_field_ids: Option<FileFieldIds>,
) -> VortexResult<(Arc<HashMap<String, ByteBuffer>>, FileFieldIds)> {
    if let Some(FileFieldIds::Present(ids)) = &provided_field_ids {
        ids.validate_for_dtype(footer.dtype())?;
    }

    let decode_field_ids = |bytes: &[u8]| match FieldIds::from_bytes(bytes, footer.dtype()) {
        Ok(ids) => FileFieldIds::Present(Arc::new(ids)),
        Err(err) => FileFieldIds::Unsupported(Arc::from(err.to_string())),
    };

    if include_metadata {
        let mut metadata =
            resolve_metadata(footer, segment_source, provided_field_ids.is_some()).await?;
        let field_ids = match (provided_field_ids, metadata.remove(FIELD_IDS_METADATA_KEY)) {
            (Some(ids), _) => ids,
            (None, Some(bytes)) => decode_field_ids(bytes.as_slice()),
            (None, None) => FileFieldIds::Absent,
        };
        return Ok((Arc::new(metadata), field_ids));
    }

    if let Some(ids) = provided_field_ids {
        return Ok((Arc::new(HashMap::new()), ids));
    }

    let first_metadata_id = footer.segment_map().len();
    let Some((index, _)) = footer
        .metadata_segments()
        .enumerate()
        .find(|(_, (key, _))| *key == FIELD_IDS_METADATA_KEY)
    else {
        return Ok((Arc::new(HashMap::new()), FileFieldIds::Absent));
    };

    let id = u32::try_from(first_metadata_id + index).map(SegmentId::from)?;
    let handle = segment_source.request(id).await?;
    let buffer = handle.try_into_host()?.await?;
    Ok((
        Arc::new(HashMap::new()),
        decode_field_ids(buffer.as_slice()),
    ))
}

async fn resolve_metadata(
    footer: &Footer,
    segment_source: Arc<dyn SegmentSource>,
    skip_field_ids: bool,
) -> VortexResult<HashMap<String, ByteBuffer>> {
    let first_metadata_id = footer.segment_map().len();
    let requests = footer
        .metadata_segments()
        .enumerate()
        // Enumerate first so skipping the cached segment never shifts the remaining IDs.
        .filter(|(_, (key, _))| !skip_field_ids || *key != FIELD_IDS_METADATA_KEY)
        .map(|(index, (key, locator))| {
            let id = u32::try_from(first_metadata_id + index).map(SegmentId::from);
            let key = key.to_string();
            let alignment = locator.alignment;
            let segment_source = Arc::clone(&segment_source);
            async move {
                let handle = segment_source.request(id?).await?;
                let buffer = handle.try_into_host()?.await?;
                Ok::<_, VortexError>((
                    key,
                    ByteBuffer::copy_from_aligned(buffer.as_slice(), alignment),
                ))
            }
        });
    let metadata = futures::future::try_join_all(requests)
        .await?
        .into_iter()
        .collect::<HashMap<_, _>>();

    Ok(metadata)
}

#[cfg(feature = "object_store")]
impl VortexOpenOptions {
    /// Open a Vortex file from an `object_store` backend and path.
    ///
    /// `path` is the object's *literal* key, exactly as the store holds it.
    pub async fn open_object_store(
        self,
        object_store: &Arc<dyn object_store::ObjectStore>,
        path: object_store::path::Path,
    ) -> VortexResult<VortexFile> {
        use vortex_io::object_store::ObjectStoreReadAt;

        let handle = self.session.handle();
        let allocator = self.session.allocator();
        let source = Arc::new(ObjectStoreReadAt::new_with_allocator(
            Arc::clone(object_store),
            path,
            handle,
            allocator,
        ));
        self.open(source).await
    }
}

#[cfg(test)]
mod tests {
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use allocator_api2::alloc::AllocError;
    use allocator_api2::alloc::Allocator;
    use allocator_api2::alloc::Global;
    use futures::future::BoxFuture;
    #[cfg(feature = "object_store")]
    use object_store::ObjectStore;
    #[cfg(feature = "object_store")]
    use object_store::ObjectStoreExt;
    #[cfg(feature = "object_store")]
    use object_store::PutPayload;
    #[cfg(feature = "object_store")]
    use object_store::memory::InMemory;
    #[cfg(feature = "object_store")]
    use object_store::path::Path as ObjectPath;
    use parking_lot::Mutex;
    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::memory::BufferAllocatorRef;
    use vortex_array::memory::MemorySessionExt;
    use vortex_buffer::Alignment;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::vortex_bail;
    #[cfg(feature = "object_store")]
    use vortex_io::object_store::ObjectStoreReadAt;
    #[cfg(feature = "object_store")]
    use vortex_io::runtime::tokio::TokioRuntime;
    #[cfg(feature = "object_store")]
    use vortex_io::segments::SegmentLocation;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::segments::CountingSegmentSource;
    #[cfg(feature = "object_store")]
    use vortex_layout::segments::MokaSegmentCache;
    #[cfg(feature = "object_store")]
    use vortex_layout::segments::SegmentEviction;
    use vortex_layout::session::LayoutSession;
    use vortex_session::registry::Id;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::FieldId;
    use crate::WriteOptionsSessionExt;
    use crate::footer::SegmentSpec;

    fn test_session() -> VortexSession {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        session
    }

    #[derive(Clone)]
    // Define CountingRead struct
    struct CountingRead<R> {
        inner: R,
        total_read: Arc<AtomicUsize>,
        first_read_len: Arc<AtomicUsize>,
        reads: Arc<Mutex<Vec<(u64, usize)>>>,
    }

    impl<R: VortexReadAt + Clone> VortexReadAt for CountingRead<R> {
        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.inner.size()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.total_read.fetch_add(length, Ordering::Relaxed);
            self.reads.lock().push((offset, length));
            let _ = self.first_read_len.compare_exchange(
                0,
                length,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            self.inner.read_at(offset, length, alignment)
        }

        fn concurrency(&self) -> usize {
            self.inner.concurrency()
        }
    }

    #[derive(Debug)]
    struct CountingAllocator {
        allocations: Arc<AtomicUsize>,
    }

    // SAFETY: this forwards memory operations to Global and only counts allocations.
    unsafe impl Allocator for CountingAllocator {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            self.allocations.fetch_add(1, Ordering::Relaxed);
            Global.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            // SAFETY: ptr and layout came from Global.
            unsafe { Global.deallocate(ptr, layout) }
        }
    }

    #[tokio::test]
    async fn test_initial_read_size() {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();

        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        // Create a large file (> 1MB)
        let mut buf = ByteBufferMut::empty();

        // 1.5M integers -> ~6MB. We use high-entropy (pseudo-random) values so the data does not
        // compress well under any encoding (Sequence, RunEnd, Delta, ...), keeping the written
        // file comfortably above 1MB.
        let mut state = 0x9E37_79B9u32;
        let array = Buffer::from(
            (0i32..1_500_000)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    state as i32
                })
                .collect::<Vec<i32>>(),
        )
        .into_array();

        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await
            .unwrap();

        let buffer = ByteBuffer::from(buf);
        assert!(
            buffer.len() > 1024 * 1024,
            "Buffer length is only {} bytes",
            buffer.len()
        );

        let total_read = Arc::new(AtomicUsize::new(0));
        let first_read_len = Arc::new(AtomicUsize::new(0));
        let reader = CountingRead {
            inner: buffer,
            total_read: Arc::clone(&total_read),
            first_read_len: Arc::clone(&first_read_len),
            reads: Arc::new(Mutex::new(Vec::new())),
        };

        // Open the file
        let _file = session.open_options().open_read(reader).await.unwrap();

        // Assert that we read approximately the postscript size, not 1MB
        let first = first_read_len.load(Ordering::Relaxed);
        assert_eq!(
            first,
            MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE,
            "Read exactly the postscript size"
        );
        let read = total_read.load(Ordering::Relaxed);
        assert!(read < 1024 * 1024, "Read {} bytes, expected < 1MB", read);
    }

    #[tokio::test]
    async fn test_metadata_outside_initial_read_uses_targeted_read() -> VortexResult<()> {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        let array = StructArray::try_from_iter([("x", Buffer::from(vec![1u32]).into_array())])?
            .into_array();
        let ids = FieldIds::from_pre_order(array.dtype(), [Some(FieldId::new(7))])?;
        let metadata = ByteBuffer::copy_from(vec![0x5a; INITIAL_READ_SIZE * 2]);
        let mut output = ByteBufferMut::empty();
        let summary = session
            .write_options()
            .with_metadata_segment("outside", metadata.clone())
            .with_field_ids(ids.clone())
            .write(&mut output, array.to_array_stream())
            .await?;
        let locator = *summary
            .footer()
            .metadata_segment("outside")
            .vortex_expect("metadata locator");
        let bytes = ByteBuffer::from(output);
        assert!(locator.offset < bytes.len() as u64 - INITIAL_READ_SIZE as u64);

        let default_total = Arc::new(AtomicUsize::new(0));
        let default_reads = Arc::new(Mutex::new(Vec::new()));
        let default_reader = CountingRead {
            inner: bytes.clone(),
            total_read: Arc::clone(&default_total),
            first_read_len: Arc::new(AtomicUsize::new(0)),
            reads: Arc::clone(&default_reads),
        };
        let default_file = session.open_options().open_read(default_reader).await?;
        assert_eq!(default_file.field_ids()?, Some(&ids));
        assert!(default_file.metadata_segment("outside").is_none());
        assert!(
            !default_reads
                .lock()
                .contains(&(locator.offset, locator.length as usize))
        );
        // A default open must not amplify into the metadata: total bytes read stay
        // below the metadata segment's size (itself 2x the initial read).
        assert!(
            default_total.load(Ordering::Relaxed) < metadata.len(),
            "default open read {} bytes; metadata segment is {}",
            default_total.load(Ordering::Relaxed),
            metadata.len()
        );

        let metadata_reads = Arc::new(Mutex::new(Vec::new()));
        let metadata_reader = CountingRead {
            inner: bytes,
            total_read: Arc::new(AtomicUsize::new(0)),
            first_read_len: Arc::new(AtomicUsize::new(0)),
            reads: Arc::clone(&metadata_reads),
        };
        let file = session
            .open_options()
            .include_metadata()
            .open_read(metadata_reader)
            .await?;
        assert_eq!(
            file.metadata_segment("outside").map(ByteBuffer::as_slice),
            Some(metadata.as_slice())
        );
        assert!(
            metadata_reads
                .lock()
                .contains(&(locator.offset, locator.length as usize))
        );

        Ok(())
    }

    #[tokio::test]
    async fn cached_field_ids_skip_only_the_reserved_segment() -> VortexResult<()> {
        let session = test_session();
        let array = StructArray::try_from_iter([("x", Buffer::from(vec![1u32]).into_array())])?
            .into_array();
        let ids = FieldIds::from_pre_order(array.dtype(), [Some(FieldId::new(7))])?;
        let mut output = ByteBufferMut::empty();
        session
            .write_options()
            .with_field_ids(ids.clone())
            .with_metadata_segment("key", ByteBuffer::copy_from(b"value"))
            .write(&mut output, array.to_array_stream())
            .await?;
        let file = session.open_options().open_buffer(output.freeze())?;
        let source = CountingSegmentSource::new(file.segment_source());
        let (metadata, cached) = resolve_metadata_and_field_ids(
            file.footer(),
            Arc::new(source.clone()),
            true,
            Some(FileFieldIds::Present(Arc::new(ids.clone()))),
        )
        .await?;
        assert_eq!(source.requests(), 1);
        assert_eq!(metadata["key"].as_slice(), b"value");
        assert_eq!(cached.as_result()?, Some(&ids));
        Ok(())
    }

    #[tokio::test]
    async fn test_with_footer_include_metadata_open_buffer_resolves() -> VortexResult<()> {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        let value = ByteBuffer::copy_from(b"supplied-footer metadata");
        let mut output = ByteBufferMut::empty();
        let summary = session
            .write_options()
            .with_metadata_segment("key", value.clone())
            .write(
                &mut output,
                Buffer::from(vec![1u32]).into_array().to_array_stream(),
            )
            .await?;
        let footer = summary.footer().clone();
        let bytes = ByteBuffer::from(output);

        let file = session
            .open_options()
            .with_footer(footer.clone())
            .include_metadata()
            .open_buffer(bytes.clone())?;
        assert_eq!(
            file.metadata_segment("key").map(ByteBuffer::as_slice),
            Some(value.as_slice())
        );

        let default = session
            .open_options()
            .with_footer(footer)
            .open_buffer(bytes)?;
        assert!(default.metadata_segment("key").is_none());

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn test_open_path_uses_memory_session_allocator() {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();

        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        let mut buf = ByteBufferMut::empty();
        let array = Buffer::from((0i32..16_384).collect::<Vec<i32>>()).into_array();
        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await
            .unwrap();

        let file_path = std::env::temp_dir().join(format!(
            "vortex-open-memory-session-{}.vx",
            std::process::id()
        ));
        std::fs::write(&file_path, ByteBuffer::from(buf).as_slice()).unwrap();

        let allocations = Arc::new(AtomicUsize::new(0));
        let session = session.with_allocator(BufferAllocatorRef::new(CountingAllocator {
            allocations: Arc::clone(&allocations),
        }));

        let _file = session.open_options().open_path(&file_path).await.unwrap();
        std::fs::remove_file(&file_path).unwrap();

        assert!(
            allocations.load(Ordering::Relaxed) > 0,
            "expected at least one host allocation from MemorySession"
        );
    }

    /// `collect_initial_segments` must bounds-check the segment map against the initial read rather
    /// than slicing unchecked, so a segment larger than the read returns an error (see issue #8819).
    #[tokio::test]
    async fn collect_initial_segments_rejects_out_of_bounds_segment() -> VortexResult<()> {
        let session = test_session();

        // A valid root layout is obtained by writing and parsing a small file.
        // `collect_initial_segments` only consults the segment map, so the layout is irrelevant.
        let mut buf = ByteBufferMut::empty();
        let array = Buffer::from((0i32..16).collect::<Vec<i32>>()).into_array();
        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await?;
        let footer = session
            .open_options()
            .read_footer(&ByteBuffer::from(buf))
            .await?
            .footer;

        // Build a footer whose sole segment is far larger than the initial read below.
        let bad_segments: Arc<[SegmentSpec]> = Arc::from([SegmentSpec {
            offset: 0,
            length: 1024,
            alignment: Alignment::none(),
        }]);
        let bad_footer = Footer::new(
            Arc::clone(footer.layout()),
            bad_segments,
            None,
            ReadContext::new(Vec::<Id>::new()),
        );

        let initial_read = ByteBuffer::zeroed(16);
        let Err(err) = VortexOpenOptions::collect_initial_segments(0, &initial_read, &bad_footer)
        else {
            vortex_bail!("collecting an out-of-bounds segment must return an error");
        };
        assert!(
            err.to_string().contains("out of bounds"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn standalone_footer_round_trip() -> VortexResult<()> {
        let session = test_session();

        let mut file_bytes = ByteBufferMut::empty();
        let values = (0i32..65_536)
            .map(|value| value.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
            .collect::<Vec<_>>();
        let array = Buffer::from(values).into_array();
        session
            .write_options()
            .write(&mut file_bytes, array.to_array_stream())
            .await?;
        let file_bytes = ByteBuffer::from(file_bytes);

        let footer = session
            .open_options()
            .open_buffer(file_bytes.clone())?
            .footer()
            .clone();
        let last_segment_end = footer
            .segment_map()
            .iter()
            .map(|segment| segment.offset + u64::from(segment.length))
            .max()
            .unwrap_or_default();
        let serialized_footer = footer.into_serializer(&session).serialize()?;
        let serialized_footer_size = serialized_footer.iter().map(ByteBuffer::len).sum();
        assert!(last_segment_end > serialized_footer_size as u64);
        let mut footer_bytes = ByteBufferMut::with_capacity(serialized_footer_size);
        for buffer in serialized_footer {
            footer_bytes.extend_from_slice(&buffer);
        }

        let mut deserializer = Footer::deserializer(footer_bytes.freeze(), session.clone())
            .with_size(serialized_footer_size as u64);
        let DeserializeStep::Done(cached_footer) = deserializer.deserialize()? else {
            vortex_bail!("standalone footer bytes must be sufficient for deserialization");
        };

        session
            .open_options()
            .with_footer(cached_footer)
            .open_buffer(file_bytes)?;

        Ok(())
    }

    #[cfg(feature = "object_store")]
    #[tokio::test]
    async fn coalesced_object_store_segments_cache_zero_copy() -> VortexResult<()> {
        let data: Vec<u8> = (0..128 * 1024usize)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let path = ObjectPath::from("coalesced.vortex");
        store
            .put(
                &path,
                PutPayload::from_bytes(bytes::Bytes::from(data.clone())),
            )
            .await?;

        let reader = Arc::new(ObjectStoreReadAt::new(store, path, TokioRuntime::current()));
        let locations: Arc<[SegmentLocation]> = Arc::from([
            SegmentLocation {
                offset: 64,
                length: 256,
                alignment: Alignment::new(64),
            },
            SegmentLocation {
                offset: 64 * 1024,
                length: 512,
                alignment: Alignment::new(64),
            },
        ]);
        let metrics = DefaultMetricsRegistry::default();
        let req_metrics = RequestMetrics::new(&metrics, vec![]);
        let file_source = Arc::new(FileSegmentSource::open(
            locations,
            reader,
            TokioRuntime::current(),
            req_metrics.clone(),
        ));
        let cache = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file");
        let source = SegmentCacheSourceAdapter::new(Arc::new(cache.clone()), file_source);

        let fut0 = source.request(SegmentId::from(0));
        let fut1 = source.request(SegmentId::from(1));
        let (buf0, buf1) = futures::future::try_join(fut0, fut1).await?;
        let buf0 = buf0.unwrap_host();
        let buf1 = buf1.unwrap_host();

        assert_eq!(req_metrics.coalesced_requests.value(), 1);
        assert_eq!(buf0.as_slice(), &data[64..64 + 256]);
        assert_eq!(buf1.as_slice(), &data[64 * 1024..64 * 1024 + 512]);

        let cached0 = cache
            .get(SegmentId::from(0))
            .await?
            .vortex_expect("segment 0 cached");
        let cached1 = cache
            .get(SegmentId::from(1))
            .await?
            .vortex_expect("segment 1 cached");
        assert_eq!(cached0.as_ptr(), buf0.as_ptr());
        assert_eq!(cached1.as_ptr(), buf1.as_ptr());
        let default_align = Alignment::DEFAULT_ALIGNMENT.as_usize();
        assert!(cached0.backing_capacity() <= cached0.len() + default_align);
        assert!(cached1.backing_capacity() <= cached1.len() + default_align);
        Ok(())
    }
}
