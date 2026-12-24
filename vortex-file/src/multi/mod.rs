// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Builder for constructing a [`MultiLayoutDataSource`] from multiple Vortex files.

mod session;
#[cfg(feature = "object_store")]
mod uri;

use std::sync::Arc;
#[cfg(feature = "object_store")]
use std::sync::LazyLock;

use async_trait::async_trait;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
#[cfg(feature = "object_store")]
use object_store::ObjectStore;
use session::CachedFile;
use session::FooterCacheKey;
pub use session::MultiFileSession;
use session::MultiFileSessionExt;
use tracing::debug;
#[cfg(feature = "object_store")]
pub use uri::parse_uri_or_path;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::VortexReadAt;
use vortex_io::filesystem::FileGeneration;
use vortex_io::filesystem::FileListing;
use vortex_io::filesystem::FileSystemRef;
#[cfg(feature = "object_store")]
use vortex_io::object_store::ObjectStoreFileSystem;
#[cfg(feature = "object_store")]
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutReaderRef;
use vortex_layout::scan::multi::LayoutReaderFactory;
use vortex_layout::scan::multi::MultiLayoutDataSource;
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
    /// `data/*.vortex` matches files directly under `data/`. Use `data/**/*.vortex` to include
    /// files in subdirectories.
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
        let resolved: Vec<Vec<(FileListing, FileSystemRef)>> =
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
            .await?;
        let all_files: Vec<(FileListing, FileSystemRef)> = resolved.into_iter().flatten().collect();

        if all_files.is_empty() {
            vortex_bail!("No files matched the glob pattern(s): {:?}", globs);
        }

        let file_count = all_files.len();
        debug!(file_count, glob = ?globs, "discovered files");

        // Open first file eagerly for dtype.
        let (first_file_listing, first_fs) = &all_files[0];
        let open_fn = self.open_options_fn.as_ref();
        let first_file = open_file(first_fs, first_file_listing, &self.session, open_fn).await?;
        let first_reader = first_file.layout_reader()?;

        let byte_sizes: Vec<Option<u64>> = all_files.iter().map(|(file, _)| file.size).collect();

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

        Ok(inner)
    }
}

/// Creates a local filesystem backed by `object_store::local::LocalFileSystem`.
// TODO(ngates): create a native file system without an object_store dependency.
//  Turns out it's not a trivial change because we have always used object_store with its own
//  coalescing and concurrency configs, so we need to re-tune for local disk.
#[cfg(feature = "object_store")]
fn create_local_filesystem(session: &VortexSession) -> VortexResult<FileSystemRef> {
    static LOCAL_STORE: LazyLock<Arc<dyn ObjectStore>> =
        LazyLock::new(|| Arc::new(object_store::local::LocalFileSystem::default()));

    let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(
        Arc::clone(&LOCAL_STORE),
        session.handle(),
    ));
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

    let source = fs.open_read(&file.path).await?;
    let key = source.uri().is_none().then_some(file.path.as_str());
    let generation = file
        .generation
        .clone()
        .or_else(|| file.size.map(FileGeneration::from_size));
    open_cached(session, key, source, generation, open_options_fn).await
}

/// Open a Vortex file and cache its footer on the session.
///
/// Subsequent calls for the same storage scope, path, and [`FileGeneration`] reuse the cached
/// footer. When the options include user-defined metadata, the metadata is cached too, and later
/// opens of the same generation that include it do not read it again.
///
/// `key` is the optional cache key provided by the caller. If `None`, `source.uri()` is used; if
/// neither is present, `open_cached` returns an error.
///
/// `generation` is the generation the caller already knows, for example from a listing. If
/// `None`, it is read from [`VortexReadAt::generation`], and its size then replaces the separate
/// size request of the open.
pub async fn open_cached(
    session: &VortexSession,
    mut key: Option<&str>,
    source: Arc<dyn VortexReadAt>,
    generation: Option<FileGeneration>,
    open_options_fn: &(dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync),
) -> VortexResult<VortexFile> {
    let uri = source.uri().cloned();
    if key.is_none() {
        key = uri.as_deref();
    }
    let Some(key) = key else {
        vortex_bail!("Missing cache key");
    };

    let cache_key = FooterCacheKey {
        scope: source.cache_scope(),
        path: key.to_string(),
    };

    let generation = match generation {
        Some(generation) => Some(generation),
        None => source.generation().await?,
    };

    let mut options = open_options_fn(session.open_options());
    if let Some(size) = generation.as_ref().and_then(|g| g.size) {
        options = options.with_file_size(size);
    }

    let wants_metadata = options.includes_metadata();
    let cached = session
        .multi_file()
        .get_file(&cache_key, generation.as_ref());
    let Some(cached) = cached else {
        let file = options.open(source).await?;
        session.multi_file().put_file(
            cache_key,
            CachedFile {
                generation,
                footer: file.footer().clone(),
                metadata: wants_metadata.then(|| Arc::clone(file.metadata())),
            },
        );
        return Ok(file);
    };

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
        cache_key,
        CachedFile {
            generation,
            footer: cached.footer,
            metadata: Some(Arc::clone(file.metadata())),
        },
    );
    Ok(file)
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

        Ok(Some(file.layout_reader()?))
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::ops::Range;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::future::BoxFuture;
    #[cfg(feature = "object_store")]
    use object_store::ObjectStoreExt;
    #[cfg(feature = "object_store")]
    use object_store::PutPayload;
    #[cfg(feature = "object_store")]
    use object_store::memory::InMemory;
    #[cfg(feature = "object_store")]
    use object_store::path::Path as ObjectPath;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::dtype::Nullability;
    use vortex_array::stats::Precision;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_expr::Expression;
    use vortex_expr::pack;
    use vortex_io::CacheScope;
    use vortex_io::VortexReadAt;
    use vortex_io::filesystem::FileSystem;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::session::LayoutSession;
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
            FooterCacheKey {
                scope: CacheScope::Named,
                path: "file".to_string(),
            },
            CachedFile {
                generation: None,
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
        let cached = session.multi_file().get_file(
            &FooterCacheKey {
                scope: CacheScope::Named,
                path: "file".to_string(),
            },
            None,
        );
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
            Ok(Some(FileListing::new(path, Some(size as u64))))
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

        let a_listing = FileListing::new("a.vortex", None);
        let b_listing = FileListing::new("b.vortex", None);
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

    #[tokio::test]
    async fn generation_change_invalidates_cached_footer_and_metadata() -> VortexResult<()> {
        let session = metadata_session();
        let meta_v1 = ByteBuffer::copy_from(b"meta-v1");
        let meta_v2 = ByteBuffer::copy_from(b"meta-v2");
        let bytes_v1 = write_metadata_file(&session, meta_v1.clone()).await?;
        let bytes_v2 = write_metadata_file(&session, meta_v2.clone()).await?;
        assert_eq!(bytes_v1.len(), bytes_v2.len());

        let gen_v1 = FileGeneration {
            size: Some(bytes_v1.len() as u64),
            last_modified: Some((1_700_000_000, 0)),
            e_tag: Some("\"1\"".to_string()),
            version: None,
        };
        let gen_v2 = FileGeneration {
            e_tag: Some("\"2\"".to_string()),
            ..gen_v1.clone()
        };

        let first = open_cached(
            &session,
            Some("same.vortex"),
            Arc::new(bytes_v1),
            Some(gen_v1.clone()),
            &|opts| opts.with_include_metadata(true),
        )
        .await?;
        assert_eq!(first.metadata_segment("key"), Some(&meta_v1));

        // Unchanged generation hits cache even when the source is empty.
        let cached = open_cached(
            &session,
            Some("same.vortex"),
            Arc::new(ByteBuffer::empty()),
            Some(gen_v1),
            &|opts| opts.with_include_metadata(true),
        )
        .await?;
        assert_eq!(cached.metadata_segment("key"), Some(&meta_v1));

        // Same size and timestamp but different ETag invalidates both footer and metadata.
        let second_footer_only = open_cached(
            &session,
            Some("same.vortex"),
            Arc::new(bytes_v2.clone()),
            Some(gen_v2.clone()),
            &|opts| opts.with_include_metadata(false),
        )
        .await?;
        assert_eq!(second_footer_only.metadata_segment("key"), None);

        // A footer-only insert for the new generation must not retain v1's cached metadata.
        let second_with_meta = open_cached(
            &session,
            Some("same.vortex"),
            Arc::new(bytes_v2),
            Some(gen_v2),
            &|opts| opts.with_include_metadata(true),
        )
        .await?;
        assert_eq!(second_with_meta.metadata_segment("key"), Some(&meta_v2));
        Ok(())
    }

    /// Reads from a buffer and counts the metadata requests that an open sends.
    struct MetadataCountingRead {
        bytes: ByteBuffer,
        generation: FileGeneration,
        size_calls: Arc<AtomicUsize>,
        generation_calls: Arc<AtomicUsize>,
    }

    impl VortexReadAt for MetadataCountingRead {
        fn concurrency(&self) -> usize {
            1
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.size_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes.size()
        }

        fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
            self.generation_calls.fetch_add(1, Ordering::Relaxed);
            let generation = self.generation.clone();
            async move { Ok(Some(generation)) }.boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.bytes.read_at(offset, length, alignment)
        }
    }

    #[tokio::test]
    async fn source_generation_replaces_size_request() -> VortexResult<()> {
        let session = metadata_session();
        let bytes = write_metadata_file(&session, ByteBuffer::copy_from(b"meta")).await?;
        let size_calls = Arc::new(AtomicUsize::new(0));
        let generation_calls = Arc::new(AtomicUsize::new(0));

        let open = || {
            let source = MetadataCountingRead {
                generation: FileGeneration {
                    e_tag: Some("\"1\"".to_string()),
                    ..FileGeneration::from_size(bytes.len() as u64)
                },
                bytes: bytes.clone(),
                size_calls: Arc::clone(&size_calls),
                generation_calls: Arc::clone(&generation_calls),
            };
            open_cached(&session, Some("counted"), Arc::new(source), None, &|opts| {
                opts
            })
        };

        // A miss and then a hit each send one generation request and no size request.
        open().await?;
        open().await?;

        assert_eq!(generation_calls.load(Ordering::Relaxed), 2);
        assert_eq!(size_calls.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[cfg(feature = "object_store")]
    #[tokio::test]
    async fn object_store_replacement_invalidates_open_without_listing() -> VortexResult<()> {
        let session = metadata_session();
        let meta_v1 = ByteBuffer::copy_from(b"rev-1");
        let meta_v2 = ByteBuffer::copy_from(b"rev-2");
        let bytes_v1 = write_metadata_file(&session, meta_v1.clone()).await?;
        let bytes_v2 = write_metadata_file(&session, meta_v2.clone()).await?;
        assert_eq!(bytes_v1.len(), bytes_v2.len());

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let fs = ObjectStoreFileSystem::new(Arc::clone(&store), session.handle());
        let path = ObjectPath::from("replaced.vortex");

        // Opens without a generation, as DuckDB, Python and JNI do, read it from the source.
        let open = || async {
            let source = fs.open_read("replaced.vortex").await?;
            open_cached(&session, None, source, None, &|opts| {
                opts.with_include_metadata(true)
            })
            .await
        };

        store
            .put(&path, PutPayload::from_bytes(bytes_v1.into_bytes()))
            .await?;
        assert_eq!(open().await?.metadata_segment("key"), Some(&meta_v1));

        store
            .put(&path, PutPayload::from_bytes(bytes_v2.into_bytes()))
            .await?;
        assert_eq!(open().await?.metadata_segment("key"), Some(&meta_v2));
        Ok(())
    }

    #[cfg(feature = "object_store")]
    #[tokio::test]
    async fn object_store_scope_isolates_identical_relative_paths() -> VortexResult<()> {
        let session = metadata_session();
        let meta_a = ByteBuffer::copy_from(b"store-a");
        let meta_b = ByteBuffer::copy_from(b"store-b");
        let bytes_a = write_metadata_file(&session, meta_a.clone()).await?;
        let bytes_b = write_metadata_file(&session, meta_b.clone()).await?;
        assert_eq!(bytes_a.len(), bytes_b.len());
        let size = bytes_a.len() as u64;

        let store_a: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store_b: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        store_a
            .put(
                &ObjectPath::from("part.vortex"),
                PutPayload::from_bytes(bytes_a.into_bytes()),
            )
            .await?;
        store_b
            .put(
                &ObjectPath::from("part.vortex"),
                PutPayload::from_bytes(bytes_b.into_bytes()),
            )
            .await?;

        let fs_a: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(
            Arc::clone(&store_a),
            session.handle(),
        ));
        let fs_b: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(
            Arc::clone(&store_b),
            session.handle(),
        ));

        // Use identical size-only listings so only the backing store distinguishes the two files.
        let listing = FileListing::new("part.vortex", Some(size));
        let include = |opts: VortexOpenOptions| opts.include_metadata();

        let file_a = open_file(&fs_a, &listing, &session, &include).await?;
        let file_b = open_file(&fs_b, &listing, &session, &include).await?;

        assert_eq!(file_a.metadata_segment("key"), Some(&meta_a));
        assert_eq!(file_b.metadata_segment("key"), Some(&meta_b));
        assert!(
            session
                .multi_file()
                .get_footer(
                    &CacheScope::object_store(&store_a),
                    "part.vortex",
                    listing.generation.as_ref(),
                )
                .is_some()
        );
        assert!(
            session
                .multi_file()
                .get_footer(
                    &CacheScope::object_store(&store_b),
                    "part.vortex",
                    listing.generation.as_ref(),
                )
                .is_some()
        );
        Ok(())
    }

    #[cfg(feature = "object_store")]
    #[tokio::test]
    async fn object_store_replacement_invalidates_multi_file_cache() -> VortexResult<()> {
        let session = metadata_session();
        let meta_v1 = ByteBuffer::copy_from(b"rev-1");
        let meta_v2 = ByteBuffer::copy_from(b"rev-2");
        let bytes_v1 = write_metadata_file(&session, meta_v1.clone()).await?;
        let bytes_v2 = write_metadata_file(&session, meta_v2.clone()).await?;
        assert_eq!(bytes_v1.len(), bytes_v2.len());

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(
            Arc::clone(&store),
            session.handle(),
        ));
        let include = |opts: VortexOpenOptions| opts.include_metadata();

        store
            .put(
                &ObjectPath::from("replaced.vortex"),
                PutPayload::from_bytes(bytes_v1.into_bytes()),
            )
            .await?;
        let listing_v1 = fs.head("replaced.vortex").await?.expect("v1 exists");
        let file_v1 = open_file(&fs, &listing_v1, &session, &include).await?;
        assert_eq!(file_v1.metadata_segment("key"), Some(&meta_v1));

        store
            .put(
                &ObjectPath::from("replaced.vortex"),
                PutPayload::from_bytes(bytes_v2.into_bytes()),
            )
            .await?;
        let listing_v2 = fs.head("replaced.vortex").await?.expect("v2 exists");
        let file_v2 = open_file(&fs, &listing_v2, &session, &include).await?;
        assert_eq!(file_v2.metadata_segment("key"), Some(&meta_v2));
        Ok(())
    }
}
