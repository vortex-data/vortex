// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Host-owned footer and user-defined metadata caching for multi-file scanning.

use std::fmt;
use std::fmt::Debug;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::VortexReadAt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::cache::EvictionPolicy;
use vortex_utils::cache::WeightedCache;

use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::VortexOpenOptions;
use crate::footer::Footer;

/// The largest user-defined metadata, in bytes, that [`InMemoryFooterCache`] keeps for one file.
///
/// Larger metadata would displace many footers, so it is read again on each open.
const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;

/// The cached parts of an opened Vortex file.
#[derive(Clone)]
pub struct CachedFile {
    /// The parsed file footer.
    pub footer: Footer,
    /// User-defined metadata segments, when an open loaded them.
    pub metadata: Option<Arc<HashMap<String, ByteBuffer>>>,
}

impl CachedFile {
    /// Total byte size of the cached user-defined metadata segments, or `0` when absent.
    pub fn metadata_byte_size(&self) -> usize {
        self.metadata.as_deref().map_or(0, |metadata| {
            metadata
                .iter()
                .map(|(key, value)| key.len() + value.len())
                .sum()
        })
    }

    /// Approximate total byte size of the cached footer and any cached metadata segments.
    pub fn approx_byte_size(&self) -> usize {
        let footer_bytes = self.footer.approx_byte_size().unwrap_or(10 * 1024);
        footer_bytes.saturating_add(self.metadata_byte_size())
    }
}

/// Host-provided cache for parsed Vortex file footers and user-defined metadata.
///
/// Implementations control capacity, eviction policy, and lifetime. Pass an implementation to
/// [`MultiFileDataSource::with_footer_cache`](super::MultiFileDataSource::with_footer_cache) or
/// [`open_cached`].
pub trait FooterCache: Send + Sync {
    /// Retrieve the cached footer and optional metadata for `key`.
    fn get(&self, key: &str) -> Option<CachedFile>;

    /// Store a footer and optional metadata under `key`.
    fn put(&self, key: &str, file: CachedFile);
}

/// An in-memory, byte-weighted LRU [`FooterCache`] owned by the host.
///
/// Metadata segments larger than 1 MiB are dropped on insert so a single large metadata payload
/// cannot displace many cached footers. A footer-only insert preserves metadata already cached for
/// the same key.
#[derive(Clone)]
pub struct InMemoryFooterCache {
    inner: Arc<Mutex<WeightedCache<String, CachedFile>>>,
}

impl InMemoryFooterCache {
    /// Construct an in-memory footer cache capped at `max_capacity_bytes`.
    pub fn new(max_capacity_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(WeightedCache::new(
                max_capacity_bytes,
                EvictionPolicy::Lru,
            ))),
        }
    }

    /// Retrieve only the cached [`Footer`] for `key`, if present.
    pub fn get_footer(&self, key: &str) -> Option<Footer> {
        self.inner.lock().get(key).map(|file| file.footer.clone())
    }
}

impl Debug for InMemoryFooterCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cache = self.inner.lock();
        f.debug_struct("InMemoryFooterCache")
            .field("entry_count", &cache.len())
            .field("weighted_size", &cache.weighted_size())
            .finish()
    }
}

impl FooterCache for InMemoryFooterCache {
    fn get(&self, key: &str) -> Option<CachedFile> {
        self.inner.lock().get(key).cloned()
    }

    fn put(&self, key: &str, mut file: CachedFile) {
        if file.metadata_byte_size() > MAX_CACHED_METADATA_BYTES {
            file.metadata = None;
        }

        let displaced = {
            let mut cache = self.inner.lock();
            if file.metadata.is_none()
                && let Some(existing) = cache.get(key)
                && existing.metadata.is_some()
            {
                file.metadata = existing.metadata.clone();
            }
            let weight = file.approx_byte_size() as u64;
            cache.insert(key.to_owned(), file, weight)
        };
        drop(displaced);
    }
}

/// Open a Vortex file and cache its footer (and optional user-defined metadata) in `cache`.
///
/// Subsequent calls with the same cache key reuse the cached footer. When `open_options_fn`
/// includes user-defined metadata, the metadata is cached and reused on later opens as well.
///
/// `key` is the optional cache key provided by the caller. If `None`, `source.uri()` is probed.
/// Returns an error if neither is available.
pub async fn open_cached(
    session: &VortexSession,
    cache: &dyn FooterCache,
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
    let Some(cached) = cache.get(key) else {
        let file = options.open(source).await?;
        cache.put(
            key,
            CachedFile {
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
    cache.put(
        key,
        CachedFile {
            footer: cached.footer,
            metadata: Some(Arc::clone(file.metadata())),
        },
    );
    Ok(file)
}
