// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A filesystem abstraction for discovering and opening Vortex files.
//!
//! [`FileSystem`] provides a storage-agnostic interface for listing files under a prefix
//! and opening them for reading. Implementations can target local filesystems, object stores,
//! or any other storage backend.

mod glob;
mod prefix;

use std::fmt::Debug;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::Metadata;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::SystemTime;
#[cfg(not(target_arch = "wasm32"))]
use std::time::UNIX_EPOCH;

use async_trait::async_trait;
use futures::stream::BoxStream;
use vortex_error::VortexResult;

use crate::VortexReadAt;

/// Non-path identity metadata of a file, used to detect in-place replacements in caches.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileGeneration {
    /// File size in bytes, if known.
    pub size: Option<u64>,
    /// Last modification time as `(seconds, subsec_nanos)` relative to the Unix epoch, if known.
    pub last_modified: Option<(i64, u32)>,
    /// Backend entity tag (for example an object-store ETag, or local `dev-ino` on Unix), if known.
    pub e_tag: Option<String>,
    /// Backend object version ID, if known.
    pub version: Option<String>,
}

impl FileGeneration {
    /// Creates a generation that records only the file size.
    pub fn from_size(size: u64) -> Self {
        Self {
            size: Some(size),
            ..Self::default()
        }
    }

    /// Extracts generation metadata from local filesystem [`Metadata`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_std_metadata(meta: &Metadata) -> Self {
        let last_modified = meta.modified().ok().and_then(system_time_to_unix_parts);
        #[cfg(unix)]
        let e_tag = Some(format!("{:x}-{:x}", meta.dev(), meta.ino()));
        #[cfg(not(unix))]
        let e_tag = None;
        Self {
            size: Some(meta.len()),
            last_modified,
            e_tag,
            version: None,
        }
    }

    /// Extracts generation metadata from [`object_store::ObjectMeta`].
    #[cfg(feature = "object_store")]
    pub fn from_object_meta(meta: &object_store::ObjectMeta) -> Self {
        Self {
            size: Some(meta.size),
            last_modified: Some((
                meta.last_modified.timestamp(),
                meta.last_modified.timestamp_subsec_nanos(),
            )),
            e_tag: meta.e_tag.clone(),
            version: meta.version.clone(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn system_time_to_unix_parts(time: SystemTime) -> Option<(i64, u32)> {
    match time.duration_since(UNIX_EPOCH) {
        Ok(duration) => Some((
            i64::try_from(duration.as_secs()).ok()?,
            duration.subsec_nanos(),
        )),
        Err(err) => {
            let before = err.duration();
            let secs = i64::try_from(before.as_secs()).ok()?;
            let nanos = before.subsec_nanos();
            if nanos == 0 {
                Some((secs.checked_neg()?, 0))
            } else {
                Some((secs.checked_neg()?.checked_sub(1)?, 1_000_000_000 - nanos))
            }
        }
    }
}

/// A file discovered during listing, with its path and optional size and generation metadata.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FileListing {
    /// The file path (relative to the filesystem root).
    pub path: String,
    /// The file size in bytes, if known from the listing metadata.
    pub size: Option<u64>,
    /// Non-path identity metadata for cache validation, if provided by the filesystem.
    pub generation: Option<FileGeneration>,
}

impl FileListing {
    /// Creates a [`FileListing`] with a path and optional size, deriving size-only generation
    /// metadata when `size` is present.
    pub fn new(path: impl Into<String>, size: Option<u64>) -> Self {
        Self {
            path: path.into(),
            size,
            generation: size.map(FileGeneration::from_size),
        }
    }
}

/// A reference-counted handle to a file system.
pub type FileSystemRef = Arc<dyn FileSystem>;

/// A storage-agnostic filesystem interface for discovering and reading Vortex files.
///
/// Implementations handle the details of a particular storage backend (local disk, S3, GCS, etc.)
/// while consumers work through this uniform interface.
///
/// # Paths
///
/// Path strings are *literal* object keys / file paths: the characters are used verbatim, with no
/// shell-style `~` expansion (`~` is a literal tilde, not the home directory) and no
/// percent-encoding or -decoding applied by this layer (`%20` is the three characters `%`, `2`,
/// `0`, not a space). A path produced by [`list`](FileSystem::list) or [`head`](FileSystem::head)
/// is the object's actual key, so it can be passed straight back to
/// [`open_read`](FileSystem::open_read) — including when it contains characters such as `~`, `%`,
/// `[`, `]`, or `#`.
///
/// # Future Work
///
/// An `open_write` method will be added once [`VortexWrite`](crate::VortexWrite) is
/// object-safe (it currently uses `impl Future` return types which prevent trait-object usage).
#[async_trait]
pub trait FileSystem: Debug + Send + Sync {
    /// Recursively list files whose paths start with `prefix`.
    ///
    /// When `prefix` is empty, all files are listed. Implementations must recurse into
    /// subdirectories so that the returned stream contains every file reachable under the prefix.
    ///
    /// Returns a stream of [`FileListing`] entries. The stream may yield entries in any order;
    /// callers should sort if deterministic ordering is required.
    fn list(&self, prefix: &str) -> BoxStream<'_, VortexResult<FileListing>>;

    /// Fetch metadata for the file at the exact `path`, if it exists.
    ///
    /// Unlike [`list`](FileSystem::list), which enumerates files *under* a prefix on a
    /// path-segment basis and never yields the prefix itself, `head` looks up the object at
    /// exactly `path`. It is the correct primitive for confirming that a single known file
    /// exists and reading its size.
    ///
    /// Returns `Ok(Some(_))` with the file's [`FileListing`] when it exists, `Ok(None)` when no
    /// file exists at `path`, and `Err(_)` for any other failure (I/O or permission errors, etc.).
    async fn head(&self, path: &str) -> VortexResult<Option<FileListing>>;

    /// Open a file for reading at the given path.
    async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>>;

    async fn delete(&self, path: &str) -> VortexResult<()>;
}
