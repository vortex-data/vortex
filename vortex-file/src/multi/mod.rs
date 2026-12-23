// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Builder for constructing a [`MultiLayoutDataSource`] from multiple Vortex files.

mod session;
#[cfg(feature = "object_store")]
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
#[cfg(feature = "object_store")]
pub use uri::parse_uri_or_path;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::VortexReadAt;
use vortex_io::filesystem::FileListing;
use vortex_io::filesystem::FileSystemRef;
use vortex_layout::LayoutReaderRef;
use vortex_layout::scan::multi::LayoutReaderFactory;
use vortex_layout::scan::multi::MultiLayoutDataSource;
use vortex_scan::DataSource;
use vortex_session::VortexSession;

use crate::FileFieldIds;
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
        self.build_with_field_ids().await.map(|(ds, _)| ds)
    }

    /// Build the [`DataSource`] and return the [`FileFieldIds`] state of the first discovered file.
    pub async fn build_with_field_ids(self) -> VortexResult<(MultiLayoutDataSource, FileFieldIds)> {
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
        let first_field_ids = first_file.file_field_ids();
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

        Ok((inner, first_field_ids))
    }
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

    let source = fs.open_read(&file.path).await?;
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
    mut key: Option<&str>,
    source: Arc<dyn VortexReadAt>,
    file_size: Option<u64>,
    open_options_fn: &(dyn Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync),
) -> VortexResult<VortexFile> {
    let uri = source.uri().cloned();
    if key.is_none() {
        key = uri.as_deref();
    }
    let Some(key) = key else {
        vortex_bail!("Missing cache key");
    };

    let mut options = open_options_fn(session.open_options());
    if let Some(size) = file_size {
        options = options.with_file_size(size);
    }

    let wants_metadata = options.includes_metadata();
    let cached = session.multi_file().get_file(key);
    // A caller's mapping is local to this open. Reuse file-derived footer and user metadata
    // when available, but never publish the override or replace it with cached field IDs.
    if options.has_supplied_field_ids() {
        if let Some(cached) = cached {
            options = options.with_footer(cached.footer);
            if wants_metadata && let Some(metadata) = cached.metadata {
                let file = options.with_include_metadata(false).open(source).await?;
                return Ok(file.with_metadata(metadata));
            }
        }
        return options.open(source).await;
    }

    let Some(cached) = cached else {
        let file = options.open(source).await?;
        session.multi_file().put_file(
            key,
            CachedFile {
                footer: file.footer().clone(),
                metadata: wants_metadata.then(|| Arc::clone(file.metadata())),
                field_ids: file.file_field_ids(),
            },
        );
        return Ok(file);
    };

    options = options
        .with_footer(cached.footer.clone())
        .with_cached_field_ids(cached.field_ids.clone());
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
            field_ids: file.file_field_ids(),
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

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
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
    use vortex_layout::session::LayoutSession;
    use vortex_scan::ScanRequest;
    use vortex_session::VortexSession;

    use super::*;
    use crate::FieldId;
    use crate::FieldIds;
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
    async fn supplied_field_ids_are_local_to_one_open(
        #[values(false, true)] override_first: bool,
    ) -> VortexResult<()> {
        let session = metadata_session();
        let array = StructArray::from_fields(&[("x", buffer![1u32].into_array())])?.into_array();
        let ids = FieldIds::from_pre_order(array.dtype(), [Some(FieldId::new(42))])?;
        let mut output = ByteBufferMut::empty();
        session
            .write_options()
            .with_metadata_segment("key", ByteBuffer::copy_from(b"value"))
            .write(&mut output, array.to_array_stream())
            .await?;
        let bytes = output.freeze();
        for supplied in [override_first, !override_first, false] {
            let file = open_cached(
                &session,
                Some("file"),
                Arc::new(bytes.clone()),
                None,
                &|opts| {
                    let opts = opts.include_metadata();
                    if supplied {
                        opts.with_field_ids(ids.clone())
                    } else {
                        opts
                    }
                },
            )
            .await?;
            assert_eq!(file.field_ids()?, supplied.then_some(&ids));
            assert_eq!(
                file.metadata_segment("key"),
                Some(&ByteBuffer::copy_from(b"value"))
            );
        }
        Ok(())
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
                field_ids: file.file_field_ids(),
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
}
