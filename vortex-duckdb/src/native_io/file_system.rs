// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reading objects through a DuckDB client context's file system.

use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::io::request::ByteRead;
use vortex::io::request::ReadResult;
use vortex_utils::aliases::hash_map::HashMap;

use super::ObjectReader;
use super::read_with;
use crate::cpp;
use crate::duckdb::check_vx_error;

/// Reads objects through the file system of one query's client context, which outlives every
/// read of the query.
///
/// Each read takes an idle handle of its object, or opens one, so no handle serves two reads at
/// once. Handles are kept, for later reads of their object, until the query ends.
pub(crate) struct DuckDbFileSystem {
    client_context: ClientContextPtr,
    idle: Mutex<HashMap<Arc<str>, Vec<FsFile>>>,
}

impl DuckDbFileSystem {
    /// Reads through the file system of `client_context`.
    ///
    /// # Safety
    ///
    /// `client_context` must point to a DuckDB `ClientContext` that outlives this value.
    pub(crate) unsafe fn new(client_context: cpp::duckdb_client_context) -> Self {
        Self {
            client_context: ClientContextPtr(client_context),
            idle: Mutex::default(),
        }
    }

    fn take(&self, location: &str) -> VortexResult<FsFile> {
        if let Some(file) = self
            .idle
            .lock()
            .get_mut(location)
            .and_then(|idle| idle.pop())
        {
            return Ok(file);
        }
        FsFile::open(self.client_context.0, location)
    }

    fn give_back(&self, location: &str, file: FsFile) {
        self.idle
            .lock()
            .entry(Arc::from(location))
            .or_default()
            .push(file);
    }
}

impl ObjectReader for DuckDbFileSystem {
    fn read(&self, location: &str, read: ByteRead) -> VortexResult<ReadResult> {
        let file = self.take(location)?;
        let result = read_with(
            read,
            || file.size(),
            |buffer, offset| file.read(buffer, offset),
        );
        if result.is_ok() {
            self.give_back(location, file);
        }
        result
    }
}

struct ClientContextPtr(cpp::duckdb_client_context);

// SAFETY: a DuckDB `ClientContext` is shared by the threads of its queries, and its file system
// is safe to open files from on any of them.
unsafe impl Send for ClientContextPtr {}
// SAFETY: see `Send`.
unsafe impl Sync for ClientContextPtr {}

/// A file open through DuckDB's file system. Closed on drop.
struct FsFile(cpp::duckdb_vx_fs_file);

// SAFETY: a DuckDB file handle may move between threads; it is used by one thread at a time.
unsafe impl Send for FsFile {}

impl FsFile {
    fn open(client_context: cpp::duckdb_client_context, location: &str) -> VortexResult<Self> {
        let mut error: cpp::duckdb_vx_error = ptr::null_mut();
        let file = unsafe {
            cpp::duckdb_vx_fs_open(
                client_context,
                location.as_ptr().cast(),
                location.len(),
                &raw mut error,
            )
        };
        unsafe { check_vx_error(error) }?;
        if file.is_null() {
            vortex_bail!("DuckDB could not open {location}");
        }
        Ok(Self(file))
    }

    fn size(&self) -> VortexResult<u64> {
        let mut error: cpp::duckdb_vx_error = ptr::null_mut();
        let mut size: cpp::idx_t = 0;
        let _state = unsafe { cpp::duckdb_vx_fs_size(self.0, &raw mut size, &raw mut error) };
        unsafe { check_vx_error(error) }?;
        Ok(size)
    }

    fn read(&self, buffer: &mut [u8], offset: u64) -> VortexResult<()> {
        let mut error: cpp::duckdb_vx_error = ptr::null_mut();
        let _state = unsafe {
            cpp::duckdb_vx_fs_read(
                self.0,
                buffer.as_mut_ptr().cast(),
                buffer.len() as cpp::idx_t,
                offset,
                &raw mut error,
            )
        };
        unsafe { check_vx_error(error) }
    }
}

impl Drop for FsFile {
    fn drop(&mut self) {
        unsafe { cpp::duckdb_vx_fs_close(self.0) };
    }
}
