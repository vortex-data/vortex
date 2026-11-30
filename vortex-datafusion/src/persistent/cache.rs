// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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

/// Per-file cache bounded to one entry per path, invalidated when [`ObjectGeneration`] changes.
pub(crate) type FileCache<V> = DashMap<Path, (ObjectGeneration, V)>;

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
    store: Weak<dyn ObjectStore>,
}

impl CachedVortexMetadata {
    /// Create a new cached metadata entry scoped to `store`.
    pub fn new(vortex_file: &VortexFile, store: &Arc<dyn ObjectStore>) -> Self {
        let footer = vortex_file.footer();
        Self {
            footer: footer.clone(),
            store: Arc::downgrade(store),
        }
    }

    /// Returns whether this cached entry belongs to `store`.
    pub(crate) fn matches_store(&self, store: &Arc<dyn ObjectStore>) -> bool {
        self.store
            .upgrade()
            .is_some_and(|cached| Arc::ptr_eq(&cached, store))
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
