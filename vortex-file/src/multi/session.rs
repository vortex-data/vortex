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

/// The total weight that the footer cache holds, in bytes.
///
/// An entry heavier than this capacity is never cached.
const FOOTER_CACHE_CAPACITY_BYTES: u64 = 100 << 20;

/// The largest user-defined metadata, in bytes, that the cache keeps for one file.
///
/// Larger metadata would take the room of many footers, so it is read again on each open.
const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;

/// Session state for multi-file scanning.
///
/// Provides a shared, in-memory footer cache so that repeated scans over the same files
/// avoid redundant footer I/O. A file opened with its user-defined metadata also keeps that
/// metadata in the cache, up to 1 MiB per file, so later opens that include metadata do not
/// read it again. The cache is bounded by approximate byte weight and lives as long as the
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
    /// The approximate retained size of the entry in bytes.
    ///
    /// A size above `u32::MAX` saturates, which still exceeds [`FOOTER_CACHE_CAPACITY_BYTES`].
    fn weight(&self) -> u32 {
        let footer_bytes = self.footer.projected_retained_bytes();
        let metadata_bytes = self.metadata.as_deref().map_or(0, metadata_size);

        u32::try_from(footer_bytes.saturating_add(metadata_bytes)).unwrap_or(u32::MAX)
    }
}

fn metadata_size(metadata: &HashMap<String, ByteBuffer>) -> usize {
    metadata
        .iter()
        .map(|(key, value)| key.len() + value.len())
        .sum()
}

impl Default for MultiFileSession {
    fn default() -> Self {
        Self::with_capacity(FOOTER_CACHE_CAPACITY_BYTES)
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
    fn with_capacity(capacity: u64) -> Self {
        Self {
            footer_cache: moka::sync::Cache::builder()
                .max_capacity(capacity)
                .weigher(|_k, file: &CachedFile| file.weight())
                .build(),
        }
    }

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
    use vortex_array::dtype::DType;
    use vortex_error::VortexResult;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::segments::SegmentId;
    use vortex_session::registry::ReadContext;

    use super::*;

    #[test]
    fn test_footer_cache_charges_for_user_metadata() -> VortexResult<()> {
        let layout =
            FlatLayout::new(0, DType::Null, SegmentId::from(0), ReadContext::new([])).into_layout();
        let footer = Footer::new(layout, Arc::from([]), None, ReadContext::new([]));
        let footer_bytes = footer.projected_retained_bytes();
        let metadata = HashMap::from_iter([(String::from("key"), ByteBuffer::copy_from(b"value"))]);

        let session = MultiFileSession::default();
        session.put_file(
            "file",
            CachedFile {
                footer,
                metadata: Some(Arc::new(metadata)),
            },
        );
        session.footer_cache.run_pending_tasks();

        assert_eq!(
            session.footer_cache.weighted_size(),
            u64::try_from(footer_bytes + "key".len() + "value".len())?
        );

        Ok(())
    }

    #[test]
    fn test_footer_cache_evicts_by_byte_capacity() -> VortexResult<()> {
        const METADATA_BYTES: usize = 4096;

        let layout =
            FlatLayout::new(0, DType::Null, SegmentId::from(0), ReadContext::new([])).into_layout();
        let footer = Footer::new(layout, Arc::from([]), None, ReadContext::new([]));
        let metadata = || {
            Arc::new(HashMap::from_iter([(
                String::from("key"),
                ByteBuffer::copy_from([0u8; METADATA_BYTES]),
            )]))
        };
        let first = CachedFile {
            footer: footer.clone(),
            metadata: Some(metadata()),
        };
        let second = CachedFile {
            footer,
            metadata: Some(metadata()),
        };
        let entry_weight = first.weight();
        let capacity = u64::from(entry_weight).saturating_mul(2).saturating_sub(1);
        let session = MultiFileSession::with_capacity(capacity);

        session.put_file("first", first);
        session.put_file("second", second);
        session.footer_cache.run_pending_tasks();

        assert_eq!(session.footer_cache.entry_count(), 1);
        assert!(session.footer_cache.weighted_size() <= capacity);
        assert_ne!(
            session.get_file("first").is_some(),
            session.get_file("second").is_some()
        );

        Ok(())
    }
}
