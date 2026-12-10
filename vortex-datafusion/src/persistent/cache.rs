// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Weak;

use datafusion_common::HashMap;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_execution::cache::cache_manager::FileMetadata;
use object_store::ObjectMeta;
use object_store::ObjectStore;
use object_store::path::Path;
use vortex::file::Footer;
use vortex::file::VortexFile;
use vortex_utils::aliases::dash_map::DashMap;

use super::reader::FooterSource;
use super::reader::VortexReaderFactory;

/// Identifies the backing reader source for cached per-file metadata and source caches.
///
/// Uses weak handles so dropped stores or factories cannot alias newly allocated ones.
#[derive(Clone)]
pub(crate) enum CacheScope {
    ObjectStore(Weak<dyn ObjectStore>, Option<Arc<Path>>),
    ReaderFactory(Weak<dyn VortexReaderFactory>),
}

impl CacheScope {
    pub(crate) fn object_store(store: &Arc<dyn ObjectStore>) -> Self {
        Self::ObjectStore(Arc::downgrade(store), None)
    }

    pub(crate) fn prefixed_store(store: &Arc<dyn ObjectStore>, prefix: Arc<Path>) -> Self {
        Self::ObjectStore(Arc::downgrade(store), (!prefix.is_root()).then_some(prefix))
    }

    pub(crate) fn reader_factory(factory: &Arc<dyn VortexReaderFactory>) -> Self {
        Self::ReaderFactory(Arc::downgrade(factory))
    }

    pub(crate) fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ObjectStore(store, prefix), Self::ObjectStore(other_store, other_prefix)) => {
                prefix == other_prefix
                    && store
                        .upgrade()
                        .zip(other_store.upgrade())
                        .is_some_and(|(store, other_store)| Arc::ptr_eq(&store, &other_store))
            }
            (Self::ReaderFactory(a), Self::ReaderFactory(b)) => a
                .upgrade()
                .zip(b.upgrade())
                .is_some_and(|(a, b)| Arc::ptr_eq(&a, &b)),
            _ => false,
        }
    }
}

/// Per-file cache bounded to one entry per path, invalidated when [`ObjectGeneration`] changes.
pub(crate) type FileCache<V> = DashMap<Path, (ObjectGeneration, V)>;

pub(crate) type FooterSlice<'a> = (Cow<'a, Path>, Range<u64>);

impl<'a> FooterSource<'a> {
    pub(crate) fn into_scope(self) -> (CacheScope, Option<FooterSlice<'a>>) {
        match self {
            Self::WholeObject(store) => (CacheScope::object_store(&store), None),
            Self::PrefixedObject { store, prefix } => {
                (CacheScope::prefixed_store(&store, prefix), None)
            }
            Self::Slice { store, path, range } => {
                (CacheScope::object_store(&store), Some((path, range)))
            }
        }
    }
}

/// Identifies a specific object generation for per-file caches on [`super::source::VortexSource`].
///
/// Built from the non-path identity fields of [`ObjectMeta`]: `size`, `last_modified`, `e_tag`,
/// and `version`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ObjectGeneration {
    size: u64,
    last_modified_secs: i64,
    last_modified_nanos: u32,
    e_tag: Option<String>,
    version: Option<String>,
}

impl ObjectGeneration {
    /// Extracts the non-path identity fields from `meta`.
    pub(crate) fn from_meta(meta: &ObjectMeta) -> Self {
        Self {
            size: meta.size,
            last_modified_secs: meta.last_modified.timestamp(),
            last_modified_nanos: meta.last_modified.timestamp_subsec_nanos(),
            e_tag: meta.e_tag.clone(),
            version: meta.version.clone(),
        }
    }

    /// Returns whether this cached generation matches `meta` without allocating.
    pub(crate) fn matches_meta(&self, meta: &ObjectMeta) -> bool {
        self.size == meta.size
            && self.last_modified_secs == meta.last_modified.timestamp()
            && self.last_modified_nanos == meta.last_modified.timestamp_subsec_nanos()
            && self.e_tag == meta.e_tag
            && self.version == meta.version
    }
}

/// Returns whether a cached [`CachedFileMetadataEntry`] is still valid for `meta`.
///
/// Extends DataFusion's size and `last_modified` check with `e_tag` and `version` equality so
/// same-size replacements within the same timestamp tick invalidate cached footers when the store
/// supplies `e_tag` or `version`.
pub(crate) fn is_cached_metadata_valid(entry: &CachedFileMetadataEntry, meta: &ObjectMeta) -> bool {
    entry.is_valid_for(meta) && entry.meta.e_tag == meta.e_tag && entry.meta.version == meta.version
}

/// Cached Vortex file metadata for use with DataFusion's [`FileMetadataCache`].
///
/// [`FileMetadataCache`]: datafusion_execution::cache::cache_manager::FileMetadataCache
pub struct CachedVortexMetadata {
    footer: Footer,
    scope: CacheScope,
    slice: Option<Box<(String, Range<u64>)>>,
}

impl CachedVortexMetadata {
    /// Create a new cached metadata entry scoped to `scope`.
    pub(crate) fn new(
        vortex_file: &VortexFile,
        scope: CacheScope,
        slice: Option<FooterSlice<'_>>,
    ) -> Self {
        let footer = vortex_file.footer();
        Self {
            footer: footer.clone(),
            scope,
            slice: slice.map(|(path, range)| Box::new((path.into_owned().into(), range))),
        }
    }

    /// Returns whether this cached entry belongs to `scope`.
    pub(crate) fn matches_scope(
        &self,
        scope: &CacheScope,
        slice: Option<&FooterSlice<'_>>,
    ) -> bool {
        self.scope.matches(scope)
            && match (self.slice.as_deref(), slice) {
                (None, None) => true,
                (Some((cached, bounds)), Some((path, range))) => {
                    cached == path.as_ref().as_ref() && bounds == range
                }
                _ => false,
            }
    }

    /// Get the cached footer.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }
}

impl FileMetadata for CachedVortexMetadata {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.footer
            .approx_byte_size()
            // 64KB is not an insane estimate...
            // We just want to avoid returning zero and _never_ being evicted from the cache.
            .unwrap_or(1024 * 64)
            .saturating_add(match &self.scope {
                CacheScope::ObjectStore(_, Some(prefix)) => {
                    size_of::<Path>() + prefix.as_ref().as_ref().len()
                }
                _ => 0,
            })
            .saturating_add(
                self.slice
                    .as_deref()
                    .map_or(0, |slice| size_of_val(slice) + slice.0.capacity()),
            )
    }

    fn extra_info(&self) -> HashMap<String, String> {
        Default::default()
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::time::Duration;
    use std::time::SystemTime;

    use arrow_array::record_batch;
    use datafusion_common::HashMap;
    use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
    use datafusion_execution::cache::cache_manager::FileMetadata;
    use object_store::ObjectMeta;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use vortex::VortexSessionDefault;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::session::VortexSession;

    use super::*;
    use crate::common_tests::TestSessionContext;

    struct DummyFileMetadata;

    impl FileMetadata for DummyFileMetadata {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn memory_size(&self) -> usize {
            1
        }

        fn extra_info(&self) -> HashMap<String, String> {
            Default::default()
        }
    }

    fn meta(
        path: &str,
        size: u64,
        secs: u64,
        e_tag: Option<&str>,
        version: Option<&str>,
    ) -> ObjectMeta {
        ObjectMeta {
            location: Path::from(path),
            last_modified: (SystemTime::UNIX_EPOCH + Duration::from_secs(secs)).into(),
            size,
            e_tag: e_tag.map(str::to_owned),
            version: version.map(str::to_owned),
        }
    }

    #[tokio::test]
    async fn test_footer_slice_identity() -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();
        let batch = record_batch!(("a", Int32, vec![1]))?;
        ctx.write_arrow_batch("file", &batch).await?;
        let file = VortexSession::default()
            .open_options()
            .open_object_store(&ctx.store, Path::from("file"))
            .await?;
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let other: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("a".repeat(512));
        let slice = |store: &Arc<dyn ObjectStore>, path, range| {
            FooterSource::Slice {
                store: Arc::clone(store),
                path,
                range,
            }
            .into_scope()
        };
        let (scope, bounds) = slice(&store, Cow::Borrowed(&path), 100..180);
        let cached = CachedVortexMetadata::new(&file, scope.clone(), bounds.clone());
        let whole = CachedVortexMetadata::new(&file, scope.clone(), None);
        assert!(cached.memory_size() >= whole.memory_size() + path.as_ref().len());
        assert!(cached.matches_scope(&scope, bounds.as_ref()));
        assert!(!whole.matches_scope(&scope, bounds.as_ref()));
        for (scope, bounds) in [
            slice(&other, Cow::Borrowed(&path), 100..180),
            slice(&store, Cow::Owned(Path::from("another")), 100..180),
            slice(&store, Cow::Borrowed(&path), 99..180),
            slice(&store, Cow::Borrowed(&path), 100..181),
            (CacheScope::object_store(&store), None),
        ] {
            assert!(!cached.matches_scope(&scope, bounds.as_ref()));
        }
        drop(store);
        assert!(!cached.matches_scope(&scope, bounds.as_ref()));
        Ok(())
    }

    #[test]
    fn test_object_generation_distinguishes_all_identity_fields() {
        let base = meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v1"));
        let base_gen = ObjectGeneration::from_meta(&base);
        assert!(base_gen.matches_meta(&base));

        let variants = [
            meta("a.vortex", 256, 1_700_000_000, Some("\"1\""), Some("v1")),
            meta("a.vortex", 128, 1_700_000_001, Some("\"1\""), Some("v1")),
            meta("a.vortex", 128, 1_700_000_000, Some("\"2\""), Some("v1")),
            meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v2")),
            meta("a.vortex", 128, 1_700_000_000, None, Some("v1")),
            meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), None),
        ];

        for variant in variants {
            let variant_gen = ObjectGeneration::from_meta(&variant);
            assert_ne!(base_gen, variant_gen);
            assert!(!base_gen.matches_meta(&variant));
        }
    }

    #[test]
    fn test_is_cached_metadata_valid() {
        let base = meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v1"));
        let entry = CachedFileMetadataEntry::new(base.clone(), Arc::new(DummyFileMetadata));

        assert!(is_cached_metadata_valid(&entry, &base));
        assert!(!is_cached_metadata_valid(
            &entry,
            &meta("a.vortex", 128, 1_700_000_000, Some("\"2\""), Some("v1"))
        ));
        assert!(!is_cached_metadata_valid(
            &entry,
            &meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v2"))
        ));
        assert!(!is_cached_metadata_valid(
            &entry,
            &meta("a.vortex", 256, 1_700_000_000, Some("\"1\""), Some("v1"))
        ));
        assert!(!is_cached_metadata_valid(
            &entry,
            &meta("a.vortex", 128, 1_700_000_001, Some("\"1\""), Some("v1"))
        ));

        let no_tokens = meta("a.vortex", 128, 0, None, None);
        let no_tokens_entry =
            CachedFileMetadataEntry::new(no_tokens.clone(), Arc::new(DummyFileMetadata));
        assert!(is_cached_metadata_valid(&no_tokens_entry, &no_tokens));
        assert!(!is_cached_metadata_valid(
            &no_tokens_entry,
            &meta("a.vortex", 256, 0, None, None)
        ));
    }
}
