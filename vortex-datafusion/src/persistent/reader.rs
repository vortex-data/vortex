// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Factory for creating [`VortexReadAt`] instances for [`PartitionedFile`]s.

use std::borrow::Cow;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_datasource::PartitionedFile;
use object_store::ObjectStore;
use object_store::path::Path;
use vortex::array::memory::MemorySessionExt;
use vortex::io::VortexReadAt;
use vortex::io::object_store::ObjectStoreReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

/// Identifies the bytes a custom reader exposes for one logical Vortex file.
///
/// The footer cache looks up the logical file path and checks the planned file generation
/// separately. This identity tells it whether two readers interpret that path the same way.
/// Stores match by live [`Arc`] allocation, not by URL or bucket name. The cache keeps only a
/// weak reference to the store.
#[derive(Debug)]
#[non_exhaustive]
pub enum FooterSource<'a> {
    /// The reader exposes the entire object at the partitioned file's path. Its footer can be
    /// shared with direct reads from this store, including schema inference.
    WholeObject(Arc<dyn ObjectStore>),
    /// The reader exposes the entire object at `prefix` followed by the logical file path
    /// in `store`. Use this for transparent prefix wrappers over the same live store.
    PrefixedObject {
        /// The backing store, before the prefix is applied.
        store: Arc<dyn ObjectStore>,
        /// The exact prefix applied to logical file paths.
        prefix: Arc<Path>,
    },
    /// The Vortex file occupies a byte range inside a larger binary object. Two slices match
    /// only when their store, physical path, and both range bounds match. A slice never matches
    /// a whole object, even if the range spans the entire object.
    /// The partitioned file's metadata must distinguish replacements of the containing object
    /// that change the slice, for example by carrying the object's ETag or version.
    Slice {
        /// Store serving the containing object.
        store: Arc<dyn ObjectStore>,
        /// Path of the containing binary in `store`, which may differ from the logical file path.
        /// A borrowed path is copied only when inserting a footer into the cache.
        path: Cow<'a, Path>,
        /// Half-open range in the containing object. For example, `100..180` exposes an 80-byte
        /// Vortex file whose first byte is byte 100 of the containing object.
        range: Range<u64>,
    },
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

    /// Returns the source whose parsed footer this file may share. The default, `None`, limits
    /// reuse to this factory instance. This choice does not change how readers are created.
    ///
    /// Return `Some` only if [`Self::create_reader`] exposes exactly the indicated bytes and
    /// permits the same metadata access as other readers of that source. A reader that batches
    /// requests without changing the bytes can report [`FooterSource::WholeObject`]; a reader
    /// that translates offsets into a containing object can report [`FooterSource::Slice`].
    /// If the reader transforms or redacts those bytes, leave the default.
    fn footer_source<'a>(&'a self, _file: &'a PartitionedFile) -> Option<FooterSource<'a>> {
        None
    }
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
        Self { object_store }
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

    fn footer_source<'a>(&'a self, _file: &'a PartitionedFile) -> Option<FooterSource<'a>> {
        Some(FooterSource::WholeObject(Arc::clone(&self.object_store)))
    }
}
