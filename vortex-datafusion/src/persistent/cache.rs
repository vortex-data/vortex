// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::fmt::Debug;
use std::fmt::Formatter;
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
    ObjectStore(Weak<dyn ObjectStore>),
    ReaderFactory(Weak<dyn VortexReaderFactory>),
}

impl CacheScope {
    pub(crate) fn object_store(store: &Arc<dyn ObjectStore>) -> Self {
        Self::ObjectStore(Arc::downgrade(store))
    }

    pub(crate) fn reader_factory(factory: &Arc<dyn VortexReaderFactory>) -> Self {
        Self::ReaderFactory(Arc::downgrade(factory))
    }

    pub(crate) fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ObjectStore(store), Self::ObjectStore(other_store)) => store
                .upgrade()
                .zip(other_store.upgrade())
                .is_some_and(|(store, other_store)| Arc::ptr_eq(&store, &other_store)),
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

/// Joins an optional store prefix with a logical object path using the same segment joining as
/// `object_store::prefix::PrefixStore`.
pub(crate) fn join_prefix<'a>(prefix: Option<&Path>, path: &'a Path) -> Cow<'a, Path> {
    match prefix {
        Some(prefix) if !prefix.is_root() => {
            Cow::Owned(prefix.parts().chain(path.parts()).collect())
        }
        _ => Cow::Borrowed(path),
    }
}

/// Maps a prefix-wrapper [`ObjectStore`] view to its backing store and prefix for footer caching.
#[derive(Clone)]
pub(crate) struct FooterPrefix {
    view: Weak<dyn ObjectStore>,
    store: Weak<dyn ObjectStore>,
    prefix: Option<Arc<Path>>,
}

impl Debug for FooterPrefix {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FooterPrefix")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl FooterPrefix {
    pub(crate) fn new(
        view: &Arc<dyn ObjectStore>,
        store: &Arc<dyn ObjectStore>,
        prefix: Arc<Path>,
    ) -> Self {
        Self {
            view: Arc::downgrade(view),
            store: Arc::downgrade(store),
            prefix: (!prefix.is_root()).then_some(prefix),
        }
    }

    pub(crate) fn matches_view(&self, store: &Arc<dyn ObjectStore>) -> bool {
        self.view
            .upgrade()
            .is_some_and(|view| Arc::ptr_eq(&view, store))
    }

    pub(crate) fn resolve(&self, store: &Arc<dyn ObjectStore>) -> (CacheScope, Option<Arc<Path>>) {
        if self.matches_view(store)
            && let Some(backing) = self.store.upgrade()
        {
            return (CacheScope::object_store(&backing), self.prefix.clone());
        }
        (CacheScope::object_store(store), None)
    }

    pub(crate) fn footer_source(&self) -> Option<FooterSource> {
        let store = self.store.upgrade()?;
        Some(match &self.prefix {
            Some(prefix) => FooterSource::PrefixedObject {
                store,
                prefix: Arc::clone(prefix),
            },
            None => FooterSource::WholeObject(store),
        })
    }
}

impl FooterSource {
    pub(crate) fn into_scope_and_key(self, logical_path: &Path) -> (CacheScope, Cow<'_, Path>) {
        match self {
            Self::WholeObject(store) => (
                CacheScope::object_store(&store),
                Cow::Borrowed(logical_path),
            ),
            Self::PrefixedObject { store, prefix } => (
                CacheScope::object_store(&store),
                join_prefix(Some(prefix.as_ref()), logical_path),
            ),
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
}

impl CachedVortexMetadata {
    /// Create a new cached metadata entry scoped to `scope`.
    pub(crate) fn new(vortex_file: &VortexFile, scope: CacheScope) -> Self {
        let footer = vortex_file.footer();
        Self {
            footer: footer.clone(),
            scope,
        }
    }

    /// Returns whether this cached entry belongs to `scope`.
    pub(crate) fn matches_scope(&self, scope: &CacheScope) -> bool {
        self.scope.matches(scope)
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

    use datafusion_common::HashMap;
    use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
    use datafusion_execution::cache::cache_manager::FileMetadata;
    use object_store::ObjectMeta;
    use object_store::memory::InMemory;
    use object_store::path::Path;

    use super::*;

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

    #[test]
    fn test_footer_source_scope_and_physical_key() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let other: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let logical = Path::from("dir/events.vortex");

        let (whole_scope, whole_key) =
            FooterSource::WholeObject(Arc::clone(&store)).into_scope_and_key(&logical);
        assert!(matches!(whole_key, Cow::Borrowed(_)));
        assert_eq!(whole_key.as_ref(), &logical);

        let (prefixed_scope, prefixed_key) = FooterSource::PrefixedObject {
            store: Arc::clone(&store),
            prefix: Arc::new(Path::from("tenant/a")),
        }
        .into_scope_and_key(&logical);
        assert!(prefixed_scope.matches(&whole_scope));
        assert_eq!(prefixed_key.as_ref(), &Path::from("tenant/a/dir/events.vortex"));

        let (root_prefixed_scope, root_prefixed_key) = FooterSource::PrefixedObject {
            store: Arc::clone(&store),
            prefix: Arc::new(Path::from("")),
        }
        .into_scope_and_key(&logical);
        assert!(root_prefixed_scope.matches(&whole_scope));
        assert!(matches!(root_prefixed_key, Cow::Borrowed(_)));
        assert_eq!(root_prefixed_key.as_ref(), &logical);

        let (other_scope, _) =
            FooterSource::WholeObject(Arc::clone(&other)).into_scope_and_key(&logical);
        assert!(!prefixed_scope.matches(&other_scope));

        drop(store);
        assert!(!prefixed_scope.matches(&whole_scope));
    }

    #[test]
    fn test_footer_prefix_resolution() {
        let root: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let view: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let other_view: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let prefix = Arc::new(Path::from("tenant/a"));

        let mapping = FooterPrefix::new(&view, &root, Arc::clone(&prefix));
        let (resolved_scope, resolved_prefix) = mapping.resolve(&view);
        assert!(resolved_scope.matches(&CacheScope::object_store(&root)));
        assert_eq!(resolved_prefix, Some(prefix));

        let (fallback_scope, fallback_prefix) = mapping.resolve(&other_view);
        assert!(fallback_scope.matches(&CacheScope::object_store(&other_view)));
        assert_eq!(fallback_prefix, None);

        drop(root);
        let (dropped_scope, dropped_prefix) = mapping.resolve(&view);
        assert!(dropped_scope.matches(&CacheScope::object_store(&view)));
        assert_eq!(dropped_prefix, None);
        assert!(mapping.footer_source().is_none());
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
