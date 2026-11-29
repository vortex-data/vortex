// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use datafusion_common::HashMap;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_execution::cache::cache_manager::FileMetadata;
use object_store::ObjectMeta;
use object_store::path::Path;
use vortex::file::Footer;
use vortex::file::VortexFile;
use vortex_utils::aliases::dash_map::DashMap;

/// Per-file cache bounded to one entry per path, invalidated when [`ObjectGeneration`] changes.
pub(crate) type FileCache<V> = DashMap<Path, (ObjectGeneration, V)>;

/// Per-file weak cache bounded to one entry per path, invalidated when [`ObjectGeneration`]
/// changes. Entries with `None` generation are shared only among concurrent partitions of the same
/// scan while a strong reference is alive.
pub(crate) type WeakFileCache<W> = DashMap<Path, (Option<ObjectGeneration>, W)>;

/// Identifies a specific object generation for per-file caches on [`super::source::VortexSource`].
///
/// Built from the non-path identity fields of [`ObjectMeta`]. Returns `None` when the metadata
/// lacks a reliable generation token so callers recompute instead of risking stale cache hits
/// after same-path replacement.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ObjectGeneration {
    size: u64,
    last_modified_secs: i64,
    last_modified_nanos: u32,
    e_tag: Option<String>,
    version: Option<String>,
}

impl ObjectGeneration {
    /// Returns whether `meta` carries a reliable generation token (a non-empty `e_tag` or
    /// `version`).
    pub(crate) fn has_reliable_metadata(meta: &ObjectMeta) -> bool {
        let has_etag = meta.e_tag.as_deref().is_some_and(|tag| !tag.is_empty());
        let has_version = meta
            .version
            .as_deref()
            .is_some_and(|version| !version.is_empty());

        has_etag || has_version
    }

    /// Extracts a cacheable generation key from `meta`, or `None` if `meta` has no reliable
    /// generation.
    pub(crate) fn from_object_meta(meta: &ObjectMeta) -> Option<Self> {
        if !Self::has_reliable_metadata(meta) {
            return None;
        }

        Some(Self {
            size: meta.size,
            last_modified_secs: meta.last_modified.timestamp(),
            last_modified_nanos: meta.last_modified.timestamp_subsec_nanos(),
            e_tag: meta.e_tag.clone(),
            version: meta.version.clone(),
        })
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
/// Requires a reliable generation on `meta` and extends DataFusion's size and `last_modified`
/// check with `e_tag` and `version` equality so same-size replacements within the same timestamp
/// tick or without reliable metadata never reuse stale footers.
pub(crate) fn is_cached_metadata_valid(entry: &CachedFileMetadataEntry, meta: &ObjectMeta) -> bool {
    ObjectGeneration::has_reliable_metadata(meta)
        && entry.is_valid_for(meta)
        && entry.meta.e_tag == meta.e_tag
        && entry.meta.version == meta.version
}

/// Cached Vortex file metadata for use with DataFusion's [`FileMetadataCache`].
///
/// [`FileMetadataCache`]: datafusion_execution::cache::cache_manager::FileMetadataCache
pub struct CachedVortexMetadata {
    footer: Footer,
}

impl CachedVortexMetadata {
    /// Create a new cached metadata entry from a VortexFile.
    pub fn new(vortex_file: &VortexFile) -> Self {
        let footer = vortex_file.footer();
        Self {
            footer: footer.clone(),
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
    use rstest::rstest;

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

    #[rstest]
    #[case::etag_only(meta("a.vortex", 0, 0, Some("\"1\""), None), true)]
    #[case::version_only(meta("a.vortex", 0, 0, None, Some("v1")), true)]
    #[case::timestamp_and_size_without_token(
        meta("a.vortex", 128, 1_700_000_000, None, None),
        false
    )]
    #[case::full_metadata(meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v1")), true)]
    #[case::sentinel_zero_size(meta("a.vortex", 0, 0, None, None), false)]
    #[case::sentinel_epoch_with_size(meta("a.vortex", 128, 0, None, None), false)]
    #[case::sentinel_zero_size_with_timestamp(
        meta("a.vortex", 0, 1_700_000_000, None, None),
        false
    )]
    #[case::empty_etag_and_version_at_epoch(meta("a.vortex", 128, 0, Some(""), Some("")), false)]
    #[case::empty_etag_and_version_with_timestamp(
        meta("a.vortex", 128, 1_700_000_000, Some(""), Some("")),
        false
    )]
    fn test_object_generation_reliability(#[case] object: ObjectMeta, #[case] expected_some: bool) {
        assert_eq!(
            ObjectGeneration::has_reliable_metadata(&object),
            expected_some
        );
        assert_eq!(
            ObjectGeneration::from_object_meta(&object).is_some(),
            expected_some
        );
    }

    #[test]
    fn test_object_generation_distinguishes_all_identity_fields() {
        let base = meta("a.vortex", 128, 1_700_000_000, Some("\"1\""), Some("v1"));
        let base_gen = ObjectGeneration::from_object_meta(&base).expect("reliable generation");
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
            let variant_gen =
                ObjectGeneration::from_object_meta(&variant).expect("reliable generation");
            assert_ne!(base_gen, variant_gen);
            assert!(!base_gen.matches_meta(&variant));
        }
    }

    #[test]
    fn test_is_cached_metadata_valid_checks_generation_reliability_etag_and_version() {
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

        let unreliable = meta("a.vortex", 128, 0, None, None);
        let unreliable_entry =
            CachedFileMetadataEntry::new(unreliable.clone(), Arc::new(DummyFileMetadata));
        assert!(!is_cached_metadata_valid(&unreliable_entry, &unreliable));

        let mtime_only = meta("a.vortex", 128, 1_700_000_000, None, None);
        let mtime_only_entry =
            CachedFileMetadataEntry::new(mtime_only.clone(), Arc::new(DummyFileMetadata));
        assert!(!is_cached_metadata_valid(&mtime_only_entry, &mtime_only));
    }
}
