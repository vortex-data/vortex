// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Factory for creating [`VortexReadAt`] instances for [`PartitionedFile`]s.

use std::fmt::Debug;
use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_datasource::PartitionedFile;
use object_store::ObjectStore;
use object_store::path::Path;
use vortex::array::memory::MemorySessionExt;
use vortex::file::Footer;
use vortex::io::VortexReadAt;
use vortex::io::object_store::ObjectStoreReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

use super::cache::FooterPrefix;

/// Identifies the backing object whose bytes a custom reader exposes for one Vortex file.
///
/// The footer cache validates the planned file generation separately. Stores match by live [`Arc`]
/// allocation, not by URL or bucket name, and the cache retains only a weak reference to the store.
#[derive(Debug)]
#[non_exhaustive]
pub enum FooterSource {
    /// The reader exposes the entire object at the partitioned file's path in this store.
    /// Its footer can be shared with direct reads from this store, including schema inference.
    WholeObject(Arc<dyn ObjectStore>),
    /// The reader exposes the entire object at `prefix` followed by the partitioned file's path
    /// in `store`. The footer is cached under the joined path in `store`, so prefixed readers
    /// share footers with each other and with direct reads of that path in `store` without
    /// colliding across prefixes.
    PrefixedObject {
        /// The backing store, before the prefix is applied.
        store: Arc<dyn ObjectStore>,
        /// The exact prefix applied to logical file paths.
        prefix: Arc<Path>,
    },
}

/// Result of [`VortexReaderFactory::lookup_footer`].
#[derive(Debug)]
pub enum FooterLookup {
    /// Delegate footer caching to DataFusion's `FileMetadataCache` using
    /// [`VortexReaderFactory::footer_source`].
    UseMetadataCache,
    /// Reuse this cached [`Footer`] directly without consulting or updating DataFusion's
    /// `FileMetadataCache`.
    Hit(Footer),
    /// The footer was not in the factory's cache; parse it, pass it to
    /// [`VortexReaderFactory::cache_footer`], and bypass DataFusion's `FileMetadataCache`.
    Miss,
}

/// Factory to create [`VortexReadAt`] instances for a `PartitionedFile`.
///
/// Plug a custom implementation into [`VortexSource::with_vortex_reader_factory`]
/// when the default object-store reader is not sufficient, for example to:
///
/// - reuse an application-level metadata cache,
/// - wrap reads with custom authentication or routing,
/// - coalesce I/O in a remote storage layer.
///
/// [`VortexSource::with_vortex_reader_factory`]: crate::VortexSource::with_vortex_reader_factory
pub trait VortexReaderFactory: Debug + Send + Sync + 'static {
    /// Create a reader for a target object.
    fn create_reader(
        &self,
        file: &PartitionedFile,
        session: &VortexSession,
    ) -> DFResult<Arc<dyn VortexReadAt>>;

    /// Returns the backing object whose parsed footer this file may share in DataFusion's
    /// `FileMetadataCache`. The default, `None`, limits reuse to this factory instance. This
    /// choice does not change how readers are created and is ignored when [`Self::lookup_footer`]
    /// returns [`FooterLookup::Hit`] or [`FooterLookup::Miss`].
    ///
    /// Return `Some` only if [`Self::create_reader`] exposes exactly the indicated bytes and
    /// permits the same metadata access as other readers of that source. A reader that batches
    /// requests without changing the bytes can report [`FooterSource::WholeObject`]; a prefix
    /// wrapper over a shared store can report [`FooterSource::PrefixedObject`]. If the reader
    /// transforms or redacts those bytes, leave the default.
    fn footer_source(&self, _file: &PartitionedFile) -> Option<FooterSource> {
        None
    }

    /// Checks a factory-managed footer cache for `file`.
    ///
    /// Override this together with [`Self::cache_footer`] when the reader owns its own footer
    /// cache — for example, for embedded Vortex byte ranges inside a larger container object or
    /// for non-[`ObjectStore`] backends. Returning [`FooterLookup::Hit`] or [`FooterLookup::Miss`]
    /// bypasses DataFusion's `FileMetadataCache` so distinct virtual files sharing a logical path
    /// cannot collide.
    fn lookup_footer(&self, _file: &PartitionedFile) -> FooterLookup {
        FooterLookup::UseMetadataCache
    }

    /// Stores a newly parsed [`Footer`] in a factory-managed cache after [`Self::lookup_footer`]
    /// returned [`FooterLookup::Miss`].
    fn cache_footer(&self, _file: &PartitionedFile, _footer: &Footer) {}
}

/// Default [`VortexReaderFactory`] backed by DataFusion's [`ObjectStore`].
///
/// This is the reader used by [`crate::VortexSource`] and
/// [`crate::VortexFormat`] unless a
/// custom factory is supplied. It works with any object store that DataFusion
/// has registered for the scan.
#[derive(Debug)]
pub struct DefaultVortexReaderFactory {
    object_store: Arc<dyn ObjectStore>,
    footer_prefix: Option<FooterPrefix>,
}

impl DefaultVortexReaderFactory {
    /// Creates a new factory from an [`ObjectStore`].
    ///
    /// # Example
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use object_store::memory::InMemory;
    /// use vortex_datafusion::reader::DefaultVortexReaderFactory;
    ///
    /// let factory = DefaultVortexReaderFactory::new(Arc::new(InMemory::new()));
    /// # let _ = factory;
    /// ```
    pub fn new(object_store: Arc<dyn ObjectStore>) -> Self {
        Self {
            object_store,
            footer_prefix: None,
        }
    }

    pub(crate) fn new_with_footer_prefix(
        object_store: Arc<dyn ObjectStore>,
        footer_prefix: FooterPrefix,
    ) -> Self {
        Self {
            object_store,
            footer_prefix: Some(footer_prefix),
        }
    }
}

impl VortexReaderFactory for DefaultVortexReaderFactory {
    fn create_reader(
        &self,
        file: &PartitionedFile,
        session: &VortexSession,
    ) -> DFResult<Arc<dyn VortexReadAt>> {
        Ok(Arc::new(ObjectStoreReadAt::new_with_allocator(
            Arc::clone(&self.object_store),
            file.path().clone(),
            session.handle(),
            session.allocator(),
        )) as _)
    }

    fn footer_source(&self, _file: &PartitionedFile) -> Option<FooterSource> {
        if let Some(footer_prefix) = &self.footer_prefix {
            return footer_prefix.footer_source();
        }
        Some(FooterSource::WholeObject(Arc::clone(&self.object_store)))
    }
}
