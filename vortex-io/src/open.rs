// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Opening objects for positional reads.
//!
//! A scan asks for an [`Openable`] for each object it reads and awaits the opens together. Opening
//! is async because the stores that need it most, object stores and completion-based local IO
//! such as io_uring, are async. A source that is open already is ready at once, through
//! [`ReadAtOpenable`].

use std::fmt;
use std::sync::Arc;

use futures::FutureExt;
use futures::future;
use futures::future::BoxFuture;
use vortex_error::VortexResult;

use crate::CoalesceConfig;
use crate::VortexReadAt;
use crate::filesystem::FileSystemRef;

/// A byte source that can be opened for positional reads, such as one file of a table.
pub trait Openable: Send + Sync + fmt::Debug + 'static {
    /// What identifies the source, such as its URI. Opens with the same key open the same
    /// source.
    fn key(&self) -> &Arc<str>;

    /// Opens the source for positional reads.
    fn open(&self) -> BoxFuture<'static, VortexResult<Arc<dyn VortexReadAt>>>;

    /// How many reads of the opened source may be in flight at once, known before it is opened.
    /// Defaults to [`DEFAULT_OPEN_CONCURRENCY`].
    fn concurrency(&self) -> usize {
        DEFAULT_OPEN_CONCURRENCY
    }

    /// How nearby reads of the opened source coalesce, known before it is opened. Defaults to
    /// object storage's, the cautious choice for a source of unknown kind.
    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        Some(CoalesceConfig::object_storage())
    }
}

/// Reads of a source, opened from an [`Openable`] that does not say otherwise, that may be in
/// flight at once.
pub const DEFAULT_OPEN_CONCURRENCY: usize = 64;

/// A source that is open already, such as an in-memory buffer.
#[derive(Clone)]
pub struct ReadAtOpenable {
    key: Arc<str>,
    read: Arc<dyn VortexReadAt>,
}

impl ReadAtOpenable {
    /// Opens to `read`, identified by `key`.
    pub fn new(key: impl Into<Arc<str>>, read: Arc<dyn VortexReadAt>) -> Self {
        Self {
            key: key.into(),
            read,
        }
    }
}

impl fmt::Debug for ReadAtOpenable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ReadAtOpenable").field(&self.key).finish()
    }
}

impl Openable for ReadAtOpenable {
    fn key(&self) -> &Arc<str> {
        &self.key
    }

    fn open(&self) -> BoxFuture<'static, VortexResult<Arc<dyn VortexReadAt>>> {
        future::ready(Ok(Arc::clone(&self.read))).boxed()
    }

    fn concurrency(&self) -> usize {
        self.read.concurrency()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.read.coalesce_config()
    }
}

/// A path on a [`FileSystem`](crate::filesystem::FileSystem), local or an object store.
#[derive(Clone)]
pub struct FileSystemOpenable {
    fs: FileSystemRef,
    path: Arc<str>,
}

impl FileSystemOpenable {
    /// Opens `path` on `fs`. The path is the key.
    pub fn new(fs: FileSystemRef, path: impl Into<Arc<str>>) -> Self {
        Self {
            fs,
            path: path.into(),
        }
    }
}

impl fmt::Debug for FileSystemOpenable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileSystemOpenable")
            .field("fs", &self.fs)
            .field("path", &self.path)
            .finish()
    }
}

impl Openable for FileSystemOpenable {
    fn key(&self) -> &Arc<str> {
        &self.path
    }

    fn open(&self) -> BoxFuture<'static, VortexResult<Arc<dyn VortexReadAt>>> {
        let fs = Arc::clone(&self.fs);
        let path = Arc::clone(&self.path);
        async move { fs.open_read(&path).await }.boxed()
    }
}
