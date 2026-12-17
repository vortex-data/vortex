// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Builder for constructing a [`MultiLayoutDataSource`] from multiple Vortex files.

mod session;
mod uri;

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use session::CachedFile;
pub use session::MultiFileSession;
use session::MultiFileSessionExt;
use tracing::debug;
pub use uri::parse_uri_or_path;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::VortexReadAt;
use vortex_io::filesystem::FileListing;
use vortex_io::filesystem::FileSystemRef;
use vortex_layout::LayoutReaderRef;
use vortex_layout::LayoutRef;
use vortex_layout::scan::multi::LayoutReaderFactory;
use vortex_layout::scan::multi::MultiLayoutDataSource;
use vortex_layout::scan::planning_metrics::PlanningEvent;
use vortex_layout::scan::planning_metrics::PlanningMetrics;
use vortex_layout::scan::planning_metrics::PlanningScope;
use vortex_layout::scan::planning_metrics::PlanningStage;
use vortex_scan::DataSource;
use vortex_session::VortexSession;

use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::VortexOpenOptions;

/// A builder that discovers multiple Vortex files from glob patterns and constructs a
/// [`MultiLayoutDataSource`] to scan them as a single data source.
///
/// The primary interface is [`Self::with_glob`], which accepts a glob pattern and an optional
/// filesystem. For non-local filesystems (S3, GCS, etc.), callers must provide a [`FileSystemRef`].
/// For local files, pass `None` and a local filesystem will be created automatically.
///
/// # Examples
///
/// ```ignore
/// // Local files — filesystem is auto-created:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("/data/warehouse/*.vortex", None)
///     .build()
///     .await?;
///
/// // S3 — caller provides the filesystem:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("prefix/*.vortex", Some(s3_fs))
///     .build()
///     .await?;
///
/// // Mixed filesystems — multiple globs with different filesystems:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("bucket-a/*.vortex", Some(s3_fs.clone()))
///     .with_glob("bucket-b/*.vortex", Some(s3_fs))
///     .with_glob("gcs-bucket/*.vortex", Some(gcs_fs))
///     .build()
///     .await?;
/// ```
pub struct MultiFileDataSource {
    session: VortexSession,
    /// List of (glob, optional filesystem) pairs to resolve.
    /// When the filesystem is None, a local filesystem will be created in build().
    glob_sources: Vec<(String, Option<FileSystemRef>)>,
    open_options_fn: Arc<dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync>,
}

/// In-flight glob resolutions in [`MultiFileDataSource::build`]. Callers like the JNI data
/// source add one exact path per glob source, where each resolution is a single remote
/// metadata lookup; resolving them concurrently avoids one round trip of latency per file.
const GLOB_RESOLUTION_CONCURRENCY: usize = 16;

impl MultiFileDataSource {
    /// Create a new [`MultiFileDataSource`] builder.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            glob_sources: Vec::new(),
            open_options_fn: Arc::new(|opts| opts),
        }
    }

    /// Add a path glob for file discovery.
    ///
    /// The glob path should be relative to the filesystem's base URL. Pass `None` for the
    /// filesystem to use the local filesystem (auto-created in [`Self::build`]).
    ///
    /// Relative paths are resolved against the process working directory.
    pub fn with_glob(mut self, glob: impl Into<String>, fs: Option<FileSystemRef>) -> Self {
        let glob = glob.into();
        let glob = if fs.is_none() && std::path::Path::new(&glob).is_relative() {
            std::env::current_dir()
                .map(|cwd| cwd.join(&glob).to_string_lossy().into_owned())
                .unwrap_or(glob)
                .trim_start_matches('/')
                .to_string()
        } else {
            glob.trim_start_matches('/').to_string()
        };
        self.glob_sources.push((glob, fs));
        self
    }

    /// Customize [`VortexOpenOptions`] applied to each file.
    ///
    /// Use this to configure segment caches, metrics registries, or other per-file options.
    pub fn with_open_options(
        mut self,
        f: impl Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync + 'static,
    ) -> Self {
        self.open_options_fn = Arc::new(f);
        self
    }

    /// Build the [`DataSource`].
    ///
    /// Discovers files via glob, opens the first file eagerly to determine the schema,
    /// and creates lazy factories for the remaining files.
    pub async fn build(self) -> VortexResult<MultiLayoutDataSource> {
        Ok(self.build_with_single_file_metadata().await?.0)
    }

    /// Build a data source and retain the metadata of its eagerly opened file.
    ///
    /// Metadata is returned only when exactly one file is matched. Multi-file sources return
    /// `None`, since the first file's statistics and layout do not describe the others.
    pub async fn build_with_single_file_metadata(
        self,
    ) -> VortexResult<(MultiLayoutDataSource, Option<SingleFileMetadata>)> {
        let source_scope = PlanningScope::new(&self.session, PlanningStage::Source);
        let result = async {
            if self.glob_sources.is_empty() {
                vortex_bail!("MultiFileDataSource requires at least one glob pattern");
            }

            // Create local filesystem lazily if needed (only if any glob lacks a filesystem).
            let local_fs: Option<FileSystemRef> = self
                .glob_sources
                .iter()
                .any(|(_, fs)| fs.is_none())
                .then(|| create_local_filesystem(&self.session))
                .transpose()?;

            let globs: Vec<String> = self.glob_sources.iter().map(|(g, _)| g.clone()).collect();

            // Resolve glob sources concurrently while preserving their order, since the order
            // determines partition indices and which file is opened eagerly for the schema.
            let discovery_scope = PlanningScope::new(&self.session, PlanningStage::Discovery);
            let resolved: Vec<Vec<(FileListing, FileSystemRef)>> = discovery_scope.finish(
                stream::iter(self.glob_sources.into_iter().map(|(glob, maybe_fs)| {
                    // Use the provided filesystem, or fall back to the local filesystem.
                    // We know local_fs is Some when maybe_fs is None (by construction above).
                    let fs = maybe_fs
                        .or_else(|| local_fs.as_ref().map(Arc::clone))
                        .unwrap_or_else(|| {
                            unreachable!("local_fs is set when any glob lacks a filesystem")
                        });
                    async move {
                        let files: Vec<FileListing> = fs.glob(&glob)?.try_collect().await?;
                        Ok::<_, VortexError>(
                            files
                                .into_iter()
                                .map(|file| (file, Arc::clone(&fs)))
                                .collect(),
                        )
                    }
                }))
                .buffered(GLOB_RESOLUTION_CONCURRENCY)
                .try_collect()
                .await,
            )?;
            let all_files: Vec<(FileListing, FileSystemRef)> =
                resolved.into_iter().flatten().collect();

            if all_files.is_empty() {
                vortex_bail!("No files matched the glob pattern(s): {:?}", globs);
            }

            let file_count = all_files.len();
            debug!(file_count, glob = ?globs, "discovered files");

            // Open first file eagerly for dtype.
            let (first_file_listing, first_fs) = &all_files[0];
            let open_fn = self.open_options_fn.as_ref();
            let first_file =
                open_file(first_fs, first_file_listing, &self.session, open_fn).await?;
            let metadata = (file_count == 1).then(|| SingleFileMetadata {
                statistics: first_file.file_stats().cloned(),
                layout: Arc::clone(first_file.footer().layout()),
            });
            let first_reader = PlanningScope::new(&self.session, PlanningStage::Reader)
                .finish(first_file.layout_reader())?;

            let byte_sizes: Vec<Option<u64>> =
                all_files.iter().map(|(file, _)| file.size).collect();

            let factories: Vec<Arc<dyn LayoutReaderFactory>> = all_files[1..]
                .iter()
                .map(|(file, fs)| {
                    Arc::new(VortexFileReaderFactory {
                        fs: Arc::clone(fs),
                        file: file.clone(),
                        session: self.session.clone(),
                        open_options_fn: Arc::clone(&self.open_options_fn),
                    }) as Arc<dyn LayoutReaderFactory>
                })
                .collect();

            let inner = MultiLayoutDataSource::new_with_first(
                first_reader,
                factories,
                byte_sizes,
                &self.session,
            );

            debug!(file_count, dtype = %inner.dtype(), "built MultiFileDataSource");

            Ok((inner, metadata))
        }
        .await;
        source_scope.finish(result)
    }
}

/// Metadata of the only file a [`MultiFileDataSource`] builder matched.
pub struct SingleFileMetadata {
    /// The file's footer statistics, if it has any.
    pub statistics: Option<crate::FileStatistics>,
    /// The file's root layout, for metadata-only queries such as split discovery.
    pub layout: LayoutRef,
}

/// Creates a local filesystem backed by `object_store::local::LocalFileSystem`.
// TODO(ngates): create a native file system without an object_store dependency.
//  Turns out it's not a trivial change because we have always used object_store with its own
//  coalescing and concurrency configs, so we need to re-tune for local disk.
#[cfg(feature = "object_store")]
fn create_local_filesystem(session: &VortexSession) -> VortexResult<FileSystemRef> {
    use vortex_io::object_store::ObjectStoreFileSystem;
    use vortex_io::session::RuntimeSessionExt;

    let store = Arc::new(object_store::local::LocalFileSystem::default());
    let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(store, session.handle()));
    Ok(fs)
}

#[cfg(not(feature = "object_store"))]
fn create_local_filesystem(_session: &VortexSession) -> VortexResult<FileSystemRef> {
    vortex_bail!(
        "The 'object_store' feature is required for automatic local filesystem creation. \
             Either enable the feature or provide a filesystem via .with_filesystem()."
    );
}

/// Open a single Vortex file, checking the session's footer cache.
async fn open_file(
    fs: &FileSystemRef,
    file: &FileListing,
    session: &VortexSession,
    open_options_fn: &(dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync),
) -> VortexResult<VortexFile> {
    tracing::trace!(path = %file.path, "opening vortex file");

    let source = PlanningScope::new(session, PlanningStage::PhysicalOpen)
        .finish(fs.open_read(&file.path).await)?;
    let key = source.uri().is_none().then_some(file.path.as_str());
    open_cached(session, key, source, file.size, open_options_fn).await
}

/// Open a Vortex file and cache its footer on the session.
/// Subsequent calls to this function will reuse the footer from cache. When the options include
/// user-defined metadata, the metadata is cached too, and later opens that include it do not
/// read it again.
///
/// "key" is the optional cache key provided by user. If it's not found,
/// source.uri() is probed. If there's no uri(), open_cached errors.
pub async fn open_cached(
    session: &VortexSession,
    key: Option<&str>,
    source: Arc<dyn VortexReadAt>,
    file_size: Option<u64>,
    open_options_fn: &(dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync),
) -> VortexResult<VortexFile> {
    let scope = PlanningScope::new(session, PlanningStage::FooterOpen);
    let result = async {
        let uri = source.uri().cloned();
        let Some(key) = key.or(uri.as_deref()) else {
            vortex_bail!("Missing cache key");
        };

        let mut options = open_options_fn(session.open_options());
        if let Some(size) = file_size {
            options = options.with_file_size(size);
        }

        let wants_metadata = options.includes_metadata();
        let cached = session.multi_file().get_file(key);
        let Some(cached) = cached else {
            PlanningMetrics::record(session, PlanningEvent::FooterMiss, 1);
            let file = options.open(source).await?;
            session.multi_file().put_file(
                key,
                CachedFile {
                    footer: file.footer().clone(),
                    metadata: wants_metadata.then(|| Arc::clone(file.metadata())),
                },
            );
            return Ok(file);
        };

        PlanningMetrics::record(session, PlanningEvent::FooterHit, 1);
        options = options.with_footer(cached.footer.clone());
        if !wants_metadata {
            return options.open(source).await;
        }

        if let Some(metadata) = cached.metadata {
            let file = options.with_include_metadata(false).open(source).await?;
            return Ok(file.with_metadata(metadata));
        }

        let file = options.open(source).await?;
        session.multi_file().put_file(
            key,
            CachedFile {
                footer: cached.footer,
                metadata: Some(Arc::clone(file.metadata())),
            },
        );
        Ok(file)
    }
    .await;
    scope.finish(result)
}

/// A [`LayoutReaderFactory`] that lazily opens a single Vortex file and returns its layout reader.
struct VortexFileReaderFactory {
    fs: FileSystemRef,
    file: FileListing,
    session: VortexSession,
    open_options_fn: Arc<dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync>,
}

#[async_trait]
impl LayoutReaderFactory for VortexFileReaderFactory {
    async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
        let file = open_file(
            &self.fs,
            &self.file,
            &self.session,
            self.open_options_fn.as_ref(),
        )
        .await?;

        PlanningScope::new(&self.session, PlanningStage::Reader)
            .finish(file.layout_reader())
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::ops::Range;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::Nullability;
    use vortex_array::stats::Precision;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_expr::Expression;
    use vortex_expr::pack;
    use vortex_io::VortexReadAt;
    use vortex_io::filesystem::FileSystem;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_layout::scan::scan_builder::ScanBuilder;
    use vortex_layout::session::LayoutSession;
    use vortex_metrics::DefaultMetricsRegistry;
    use vortex_metrics::MetricValue;
    use vortex_metrics::MetricsRegistry;
    use vortex_scan::ScanRequest;
    use vortex_session::VortexSession;

    use super::*;
    use crate::WriteOptionsSessionExt;

    fn metadata_session() -> VortexSession {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with::<MultiFileSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        session
    }

    async fn write_metadata_file(
        session: &VortexSession,
        metadata: ByteBuffer,
    ) -> VortexResult<ByteBuffer> {
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_metadata_segment("key", metadata)
            .write(&mut bytes, buffer![1u32].into_array().to_array_stream())
            .await?;
        Ok(bytes.freeze())
    }

    async fn open_cached_file(
        session: &VortexSession,
        bytes: ByteBuffer,
        include_metadata: bool,
    ) -> VortexResult<VortexFile> {
        open_cached(session, Some("file"), Arc::new(bytes), None, &|opts| {
            opts.with_include_metadata(include_metadata)
        })
        .await
    }

    #[rstest]
    #[tokio::test]
    async fn cached_metadata_respects_open_options(
        #[values(false, true)] metadata_first: bool,
    ) -> VortexResult<()> {
        let session = metadata_session();
        let expected = ByteBuffer::copy_from(b"cached metadata");
        let bytes = write_metadata_file(&session, expected.clone()).await?;

        for include in [metadata_first, !metadata_first] {
            let file = open_cached_file(&session, bytes.clone(), include).await?;
            assert_eq!(file.metadata_segment("key"), include.then_some(&expected));
        }

        // An empty source makes any attempt to reread the footer or metadata fail.
        let cached = open_cached_file(&session, ByteBuffer::empty(), true).await?;
        assert_eq!(cached.metadata_segment("key"), Some(&expected));
        Ok(())
    }

    #[tokio::test]
    async fn footer_only_insert_keeps_cached_metadata() -> VortexResult<()> {
        let session = metadata_session();
        let expected = ByteBuffer::copy_from(b"cached metadata");
        let bytes = write_metadata_file(&session, expected.clone()).await?;
        let file = open_cached_file(&session, bytes, true).await?;

        // A concurrent footer-only open can finish after the metadata open.
        session.multi_file().put_file(
            "file",
            CachedFile {
                footer: file.footer().clone(),
                metadata: None,
            },
        );
        let cached = open_cached_file(&session, ByteBuffer::empty(), true).await?;
        assert_eq!(cached.metadata_segment("key"), Some(&expected));
        Ok(())
    }

    #[tokio::test]
    async fn large_metadata_only_caches_the_footer() -> VortexResult<()> {
        let session = metadata_session();
        let expected = ByteBuffer::zeroed(2 * 1024 * 1024);
        let bytes = write_metadata_file(&session, expected.clone()).await?;
        let file = open_cached_file(&session, bytes, true).await?;
        assert_eq!(file.metadata_segment("key"), Some(&expected));
        let cached = session.multi_file().get_file("file");
        assert!(cached.is_some_and(|file| file.metadata.is_none()));
        Ok(())
    }

    struct TwoFileSystem {
        a: ByteBuffer,
        b: ByteBuffer,
    }

    impl fmt::Debug for TwoFileSystem {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("TwoFileSystem").finish()
        }
    }

    #[async_trait]
    impl FileSystem for TwoFileSystem {
        fn list(&self, _prefix: &str) -> stream::BoxStream<'_, VortexResult<FileListing>> {
            stream::empty().boxed()
        }

        async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
            let size = match path {
                "a.vortex" => self.a.len(),
                "b.vortex" => self.b.len(),
                _ => return Ok(None),
            };
            Ok(Some(FileListing {
                path: path.to_string(),
                size: Some(size as u64),
            }))
        }

        async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
            let bytes = match path {
                "b.vortex" => self.b.clone(),
                _ => self.a.clone(),
            };
            Ok(Arc::new(bytes))
        }

        async fn delete(&self, _path: &str) -> VortexResult<()> {
            Ok(())
        }
    }

    // Distinct files carry distinct metadata; opening both through the multi-file
    // cache must not let one file's metadata leak into another (URI isolation).
    #[tokio::test]
    async fn test_multi_file_metadata_isolated_per_uri() -> VortexResult<()> {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with::<MultiFileSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        let mut out_a = ByteBufferMut::empty();
        session
            .write_options()
            .with_metadata_segment("k", ByteBuffer::copy_from(b"file-a"))
            .write(&mut out_a, buffer![1u32].into_array().to_array_stream())
            .await?;
        let mut out_b = ByteBufferMut::empty();
        session
            .write_options()
            .with_metadata_segment("k", ByteBuffer::copy_from(b"file-b"))
            .write(&mut out_b, buffer![2u32].into_array().to_array_stream())
            .await?;

        let fs: FileSystemRef = Arc::new(TwoFileSystem {
            a: ByteBuffer::from(out_a),
            b: ByteBuffer::from(out_b),
        });
        let include = |options: VortexOpenOptions| options.include_metadata();

        let a_listing = FileListing {
            path: "a.vortex".to_string(),
            size: None,
        };
        let b_listing = FileListing {
            path: "b.vortex".to_string(),
            size: None,
        };
        let fa = open_file(&fs, &a_listing, &session, &include).await?;
        let fb = open_file(&fs, &b_listing, &session, &include).await?;

        assert_eq!(
            fa.metadata_segment("k").map(ByteBuffer::as_slice),
            Some(b"file-a".as_slice())
        );
        assert_eq!(
            fb.metadata_segment("k").map(ByteBuffer::as_slice),
            Some(b"file-b".as_slice())
        );
        Ok(())
    }

    #[rstest]
    #[case::within_bounds(2..3, 1)]
    #[case::past_end(2..5, 1)]
    #[case::entirely_past_end(7..9, 0)]
    #[tokio::test]
    async fn multi_layout_row_range_clamps_to_file_bounds(
        #[case] row_range: Range<u64>,
        #[case] expected_rows: u64,
        #[values(false, true)] empty_projection: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with::<MultiFileSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .write(
                &mut bytes,
                buffer![7u32, 8, 9].into_array().to_array_stream(),
            )
            .await?;
        let file = session
            .open_options()
            .open(Arc::new(ByteBuffer::from(bytes)))
            .await?;

        let source =
            MultiLayoutDataSource::new_with_first(file.layout_reader()?, vec![], vec![], &session);
        let mut request = ScanRequest {
            row_range: Some(row_range),
            ..Default::default()
        };
        if empty_projection {
            request.projection = pack(
                std::iter::empty::<(&str, Expression)>(),
                Nullability::NonNullable,
            );
        }

        let scan = source.scan(request).await?;
        let mut partitions = scan.partitions().try_collect::<Vec<_>>().await?;
        assert_eq!(partitions.len(), 1);
        let partition = partitions.pop().expect("one partition");
        assert_eq!(partition.row_count(), Precision::exact(expected_rows));

        let actual_rows = partition
            .execute()?
            .try_fold(
                0u64,
                |sum, chunk| async move { Ok(sum + chunk.len() as u64) },
            )
            .await?;
        assert_eq!(actual_rows, expected_rows);
        Ok(())
    }

    #[derive(Debug)]
    struct AttributedFileSystem {
        bytes: ByteBuffer,
        opens: AtomicUsize,
        fail: AtomicBool,
        pending: AtomicBool,
    }

    #[async_trait]
    impl FileSystem for AttributedFileSystem {
        fn list(&self, _: &str) -> stream::BoxStream<'_, VortexResult<FileListing>> {
            stream::empty().boxed()
        }
        async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
            Ok(Some(FileListing {
                path: path.into(),
                size: Some(self.bytes.len() as u64),
            }))
        }
        async fn open_read(&self, _: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
            self.opens.fetch_add(1, Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                vortex_bail!("injected physical open failure");
            }
            if self.pending.load(Ordering::Relaxed) {
                futures::future::pending::<()>().await;
            }
            Ok(Arc::new(self.bytes.clone()))
        }
        async fn delete(&self, _: &str) -> VortexResult<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn planning_attribution_source_open_retry_cache_and_cancellation() -> VortexResult<()> {
        let registry = DefaultMetricsRegistry::default();
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with::<MultiFileSession>()
            .with_tokio()
            .with_some(PlanningMetrics::new(&registry));
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        let mut output = ByteBufferMut::empty();
        session
            .write_options()
            .write(
                &mut output,
                buffer![10i32, 20, 30].into_array().to_array_stream(),
            )
            .await?;
        let fs = Arc::new(AttributedFileSystem {
            bytes: output.into(),
            opens: AtomicUsize::new(0),
            fail: AtomicBool::new(true),
            pending: AtomicBool::new(false),
        });
        let make = || {
            MultiFileDataSource::new(session.clone())
                .with_glob("measured.vortex", Some(Arc::clone(&fs) as FileSystemRef))
        };
        let err = make().build().await.err().expect("injected failure");
        assert!(err.to_string().contains("injected physical open failure"));
        fs.fail.store(false, Ordering::Relaxed);
        fs.pending.store(true, Ordering::Relaxed);
        assert!(make().build().now_or_never().is_none());
        fs.pending.store(false, Ordering::Relaxed);
        for _ in 0..3 {
            drop(make().build().await?);
        }
        // Open the same cached-footer path again and execute a real native scan.
        let listing = FileListing {
            path: "measured.vortex".into(),
            size: None,
        };
        let file = open_file(
            &(Arc::clone(&fs) as FileSystemRef),
            &listing,
            &session,
            &|opts| opts,
        )
        .await?;
        let reader = file.layout_reader()?;
        let chunks = ScanBuilder::new(session.clone(), reader)
            .with_split_boundary_budget(64)
            .into_stream()?
            .try_collect::<Vec<_>>()
            .await?;
        let mut ctx = session.create_execution_ctx();
        let mut values = Vec::new();
        for chunk in chunks {
            values.extend_from_slice(chunk.execute::<PrimitiveArray>(&mut ctx)?.as_slice::<i32>());
        }
        assert_eq!(values, [10, 20, 30]);
        assert_eq!(fs.opens.load(Ordering::Relaxed), 6);
        let snapshot = registry.snapshot();
        assert_eq!(snapshot.len(), 43);
        for (name, expected) in [
            ("planning.source.attempts", 5),
            ("planning.source.failure", 1),
            ("planning.source.cancelled", 1),
            ("planning.source.success", 3),
            ("planning.physical_open.attempts", 6),
            ("planning.physical_open.cancelled", 1),
            ("planning.footer_hit", 3),
            ("planning.footer_miss", 1),
            ("planning.reader.success", 3),
            ("planning.native_splits.success", 1),
        ] {
            let metric = snapshot.iter().find(|m| m.name().as_ref() == name).unwrap();
            let MetricValue::Counter(counter) = metric.value() else {
                panic!("counter")
            };
            assert_eq!(counter.value(), expected, "{name}");
        }
        Ok(())
    }
}
