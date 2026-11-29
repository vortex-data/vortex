// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! End-to-end tests for DuckDB scans and pushdown.
//!
//! These tests exercise the registered extension through scans, spatial pushdown, and S3 reads.

#[cfg(test)]
mod spatial_loader {
    use std::env;
    use std::ffi::CStr;
    use std::fs;
    use std::fs::OpenOptions;
    use std::path::PathBuf;

    use parking_lot::Mutex;
    use vortex::error::VortexResult;

    use crate::duckdb::Connection;

    static INSTALL_LOCK: Mutex<()> = Mutex::new(());

    fn duckdb_version_dir_name() -> String {
        // SAFETY: `duckdb_library_version` returns a static NUL-terminated C string.
        let version = unsafe { CStr::from_ptr(crate::duckdb_library_version()) }.to_string_lossy();
        version
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                    ch
                } else {
                    '_'
                }
            })
            .collect()
    }

    fn spatial_extension_dir() -> VortexResult<PathBuf> {
        let base = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(|home| {
                PathBuf::from(home)
                    .join(".duckdb")
                    .join("vortex-test-extensions")
            })
            .unwrap_or_else(|| env::temp_dir().join("vortex-duckdb-test-extensions"));
        let dir = base.join(duckdb_version_dir_name());
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Loads DuckDB's `spatial` extension, synchronizing one-time installation across threads and
    /// processes in a versioned cache directory.
    pub(crate) fn load_spatial(conn: &Connection) -> VortexResult<()> {
        if conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        let ext_dir = spatial_extension_dir()?;
        let escaped_dir = ext_dir.to_string_lossy().replace('\'', "''");
        conn.query(&format!("SET extension_directory = '{escaped_dir}';"))?;

        let marker = ext_dir.join(".spatial-installed");
        if marker.exists() && conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        let _in_proc = INSTALL_LOCK.lock();
        let lock_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(ext_dir.join(".spatial.lock"))?;
        lock_file.lock()?;

        if marker.exists() && conn.query("LOAD spatial;").is_ok() {
            return Ok(());
        }

        conn.query("INSTALL spatial; LOAD spatial;")?;
        fs::write(&marker, b"installed")?;
        drop(lock_file);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) use spatial_loader::load_spatial;

#[cfg(test)]
mod s3_test;
#[cfg(all(test, duckdb_release))]
mod spatial_pushdown_test;
#[cfg(test)]
mod vortex_scan_test;
