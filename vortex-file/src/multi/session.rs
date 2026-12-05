// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session extension for multi-file scanning, providing a shared footer cache.

use std::any::Any;
use std::fmt;
use std::fmt::Debug;
use std::sync::Arc;

use vortex_buffer::ByteBuffer;
use vortex_io::CacheScope;
use vortex_io::filesystem::FileGeneration;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_utils::aliases::hash_map::HashMap;

use crate::footer::Footer;

/// The largest user-defined metadata, in bytes, that the cache keeps for one file.
///
/// Larger metadata would take the room of many footers, so it is read again on each open.
const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;

/// Cache key scoping a file path to its backing storage system.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FooterCacheKey {
    pub(crate) scope: CacheScope,
    pub(crate) path: String,
}

/// Session state for multi-file scanning.
///
/// Provides a shared, in-memory footer cache so that repeated scans over the same files
/// avoid redundant footer I/O. A file opened with its user-defined metadata also keeps that
/// metadata in the cache, up to 1 MiB per file, so later opens that include metadata do not
/// read it again. Entries are scoped by [`CacheScope`] and validated by [`FileGeneration`], and
/// the cache is bounded by size and lives as long as the
/// [`VortexSession`](vortex_session::VortexSession).
///
/// # Future Work
///
/// Consider generalizing this cache into [`VortexOpenOptions`](crate::VortexOpenOptions) so
/// that single-file opens also benefit from session-level footer caching.
#[derive(Clone)]
pub struct MultiFileSession {
    footer_cache: moka::sync::Cache<FooterCacheKey, CachedFile>,
}

/// The cached parts of an opened file.
#[derive(Clone)]
pub(crate) struct CachedFile {
    /// Non-path identity metadata of the cached file generation.
    pub(crate) generation: Option<FileGeneration>,
    pub(crate) footer: Footer,
    /// The user-defined metadata segments, when an open has loaded them.
    pub(crate) metadata: Option<Arc<HashMap<String, ByteBuffer>>>,
}

impl CachedFile {
    /// The approximate size of the entry in KiB, as the cache weigher expects.
    fn weight(&self) -> u32 {
        let footer_bytes = self.footer.approx_byte_size().unwrap_or(10 * 1024);
        let metadata_bytes = self.metadata.as_deref().map_or(0, metadata_size);

        u32::try_from((footer_bytes + metadata_bytes) / 1024).unwrap_or(u32::MAX)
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
        Self {
            footer_cache: moka::sync::Cache::builder()
                // Capacity and weigher are in KB
                .max_capacity(100 * 1024) // 100MB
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
    /// Retrieve a cached footer matching `scope`, `path`, and `generation`.
    pub fn get_footer(
        &self,
        scope: &CacheScope,
        path: &str,
        generation: Option<&FileGeneration>,
    ) -> Option<Footer> {
        let key = FooterCacheKey {
            scope: scope.clone(),
            path: path.to_string(),
        };
        self.get_file(&key, generation).map(|file| file.footer)
    }

    /// Returns whether a footer of any generation is cached for `scope` and `path`.
    ///
    /// This needs no generation, so callers can check it before they read one.
    pub fn has_footer(&self, scope: &CacheScope, path: &str) -> bool {
        let key = FooterCacheKey {
            scope: scope.clone(),
            path: path.to_string(),
        };
        self.footer_cache.contains_key(&key)
    }

    /// Retrieve the cached footer and metadata matching `key` and `generation`.
    pub(crate) fn get_file(
        &self,
        key: &FooterCacheKey,
        generation: Option<&FileGeneration>,
    ) -> Option<CachedFile> {
        self.footer_cache
            .get(key)
            .filter(|file| file.generation.as_ref() == generation)
    }

    /// Store a footer, and the metadata when it was loaded, under `key`.
    ///
    /// An entry without metadata keeps the metadata that a concurrent open of the same generation
    /// has already cached; a new generation replaces stale metadata instead of merging it.
    pub(crate) fn put_file(&self, key: FooterCacheKey, mut file: CachedFile) {
        if file
            .metadata
            .as_deref()
            .is_some_and(|metadata| metadata_size(metadata) > MAX_CACHED_METADATA_BYTES)
        {
            file.metadata = None;
        }

        self.footer_cache
            .entry(key)
            .and_upsert_with(|existing| match existing {
                Some(existing) if file.metadata.is_none() => {
                    let existing = existing.into_value();
                    if existing.generation == file.generation {
                        CachedFile {
                            generation: file.generation,
                            footer: file.footer,
                            metadata: existing.metadata,
                        }
                    } else {
                        file
                    }
                }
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
