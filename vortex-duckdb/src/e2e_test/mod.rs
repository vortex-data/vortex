// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! End-to-end tests for DuckDB scans and pushdown.
//!
//! These tests exercise the registered extension through scans, spatial pushdown, and S3 reads.

#[cfg(test)]
mod spatial_loader {
    use std::env;
    use std::fs;
    use std::fs::OpenOptions;
    use std::path::PathBuf;

    use vortex::error::VortexResult;

    use crate::duckdb::Connection;

    fn spatial_extension_dir() -> VortexResult<PathBuf> {
        let dir = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(|home| {
                PathBuf::from(home)
                    .join(".duckdb")
                    .join("vortex-test-extensions")
            })
            .unwrap_or_else(|| env::temp_dir().join("vortex-duckdb-test-extensions"));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Loads DuckDB's `spatial` extension, synchronizing one-time installation across threads and
    /// processes with a file lock.
    pub(crate) fn load_spatial(conn: &Connection) -> VortexResult<()> {
        if conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        let ext_dir = spatial_extension_dir()?;
        let escaped_dir = ext_dir.to_string_lossy().replace('\'', "''");
        conn.query(&format!("SET extension_directory = '{escaped_dir}';"))?;

        if conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        let lock_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(ext_dir.join(".spatial.lock"))?;
        lock_file.lock()?;

        if conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        conn.query("INSTALL spatial; LOAD spatial;")?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) use spatial_loader::load_spatial;

#[cfg(test)]
mod native_io_test;
/// Serializes the tests that switch the process-wide scan mode, so one test's mode never leaks
/// into another's queries.
#[cfg(test)]
pub(crate) fn lock_scan_mode() -> parking_lot::MutexGuard<'static, ()> {
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    LOCK.lock()
}

#[cfg(test)]
mod s3_test;
#[cfg(all(test, duckdb_release))]
mod spatial_pushdown_test;
#[cfg(test)]
mod table_scan_test;
#[cfg(test)]
mod vortex_scan_test;
