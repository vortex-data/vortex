// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session extension for multi-file scanning, providing a shared footer cache.

use std::any::Any;
use std::fmt;
use std::fmt::Debug;
use std::sync::Arc;

use vortex_buffer::ByteBuffer;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_utils::aliases::hash_map::HashMap;

use crate::footer::Footer;

/// The largest user-defined metadata, in bytes, that the cache keeps for one file.
///
/// Larger metadata would take the room of many footers, so it is read again on each open.
const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;

/// Session state for multi-file scanning.
///
/// Provides a shared, in-memory footer cache so that repeated scans over the same files
/// avoid redundant footer I/O. A file opened with its user-defined metadata also keeps that
/// metadata in the cache, up to 1 MiB per file, so later opens that include metadata do not
/// read it again. The cache is bounded by size and lives as long as the
/// [`VortexSession`](vortex_session::VortexSession).
///
/// # Future Work
///
/// Consider generalizing this cache into [`VortexOpenOptions`](crate::VortexOpenOptions) so
/// that single-file opens also benefit from session-level footer caching.
#[derive(Clone)]
pub struct MultiFileSession {
    footer_cache: moka::sync::Cache<String, CachedFile>,
}

/// The cached parts of an opened file.
#[derive(Clone)]
pub(crate) struct CachedFile {
    pub(crate) footer: Footer,
    /// The user-defined metadata segments, when an open has loaded them.
    pub(crate) metadata: Option<Arc<HashMap<String, ByteBuffer>>>,
}

impl CachedFile {
    /// Returns the retained size rounded up to whole KiB.
    fn weight(&self) -> u32 {
        let footer_bytes = self.footer.projected_retained_bytes();
        let metadata_bytes = self.metadata.as_deref().map_or(0, metadata_size);

        u32::try_from(footer_bytes.saturating_add(metadata_bytes).div_ceil(1024))
            .unwrap_or(u32::MAX)
    }
}

fn metadata_size(metadata: &HashMap<String, ByteBuffer>) -> usize {
    metadata.iter().fold(0, |bytes, (key, value)| {
        bytes.saturating_add(key.len()).saturating_add(value.len())
    })
}

impl Default for MultiFileSession {
    fn default() -> Self {
        Self {
            footer_cache: moka::sync::Cache::builder()
                .max_capacity(100 * 1024) // 100 MiB in KiB.
                .weigher(|_k, file: &CachedFile| file.weight())
                .build(),
        }
    }
}

impl Debug for MultiFileSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiFileSession")
            .field("footer_cache_entry_count", &self.footer_cache.entry_count())
            .finish()
    }
}

impl MultiFileSession {
    /// Retrieve a cached footer for the given file path.
    pub fn get_footer(&self, path: &str) -> Option<Footer> {
        self.footer_cache.get(path).map(|file| file.footer)
    }

    /// Retrieve the cached footer and metadata for the given file path.
    pub(crate) fn get_file(&self, path: &str) -> Option<CachedFile> {
        self.footer_cache.get(path)
    }

    /// Store a footer, and the metadata when it was loaded, under the given file path.
    ///
    /// An entry without metadata keeps the metadata that a concurrent open has already cached.
    pub(crate) fn put_file(&self, path: &str, mut file: CachedFile) {
        if file
            .metadata
            .as_deref()
            .is_some_and(|metadata| metadata_size(metadata) > MAX_CACHED_METADATA_BYTES)
        {
            file.metadata = None;
        }

        // Compute the footer weight before Moka takes its per-key lock.
        file.footer.projected_retained_bytes();
        self.footer_cache
            .entry(path.to_string())
            .and_upsert_with(|existing| match existing {
                Some(existing) if file.metadata.is_none() => CachedFile {
                    footer: file.footer,
                    metadata: existing.into_value().metadata,
                },
                _ => file,
            });
    }
}

impl SessionVar for MultiFileSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing the [`MultiFileSession`] from a session.
pub(super) trait MultiFileSessionExt: SessionExt {
    /// Returns a reference to the [`MultiFileSession`] state.
    fn multi_file(&self) -> SessionGuard<'_, MultiFileSession> {
        self.get::<MultiFileSession>()
    }
}

impl<S: SessionExt> MultiFileSessionExt for S {}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_array::dtype::DType;
    use vortex_buffer::ByteBuffer;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::segments::SegmentId;
    use vortex_session::registry::ReadContext;
    use vortex_utils::aliases::hash_map::HashMap;

    use super::CachedFile;
    use super::Footer;

    #[test]
    fn cache_weight_rounds_up_after_adding_metadata() {
        let layout =
            FlatLayout::new(0, DType::Null, SegmentId::from(0), ReadContext::new([])).into_layout();
        let footer = Footer::new(layout, Arc::from([]), None, ReadContext::new([]));
        let footer_bytes = footer.projected_retained_bytes();
        assert!(footer_bytes < 1024);

        let mut file = CachedFile {
            footer,
            metadata: None,
        };
        assert_eq!(file.weight(), 1);

        // The key and value bring the total to one byte over 1 KiB.
        file.metadata = Some(Arc::new(HashMap::from_iter([(
            "a".to_string(),
            ByteBuffer::zeroed(1024 - footer_bytes),
        )])));
        assert_eq!(file.weight(), 2);
    }
}
