// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::CString;
use std::path::Path;
use std::ptr;

use cpp::duckdb_database;
use vortex::error::VortexResult;
use vortex::error::vortex_err;

use crate::cpp;
use crate::duckdb::connection::Connection;
use crate::duckdb_try;
use crate::lifetime_wrapper;

lifetime_wrapper!(
    /// A DuckDB database instance.
    Database,
    duckdb_database,
    cpp::duckdb_close
);

#[cfg(feature = "_test-harness")]
lifetime_wrapper!(Config, cpp::duckdb_config, cpp::duckdb_destroy_config);

/// Static duckdb lib for Windows doesn't register builtin extensions. This
/// means you can't use INSTALL which we require in vortex-sqllogictest.
#[cfg(all(windows, feature = "static-extensions"))]
fn register_windows_builtin_extensions() {
    use std::ffi::c_void;
    use std::sync::Once;
    type Describe = unsafe extern "C" fn(*mut c_void) -> i32;
    unsafe extern "C" {
        fn duckdb_register_static_extension(describe: Describe) -> i32;
        fn duckdb_extension_core_functions_describe(descriptor: *mut c_void) -> i32;
        fn duckdb_extension_icu_describe(descriptor: *mut c_void) -> i32;
        fn duckdb_extension_httplib_describe(descriptor: *mut c_void) -> i32;
        fn duckdb_extension_loadable_extensions_describe(descriptor: *mut c_void) -> i32;
    }

    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let describes: [Describe; 4] = [
            duckdb_extension_core_functions_describe,
            duckdb_extension_icu_describe,
            duckdb_extension_httplib_describe,
            duckdb_extension_loadable_extensions_describe,
        ];
        for describe in describes {
            unsafe {
                duckdb_register_static_extension(describe);
            }
        }
    });
}

impl Database {
    /// Creates a new DuckDB database instance in memory.
    pub fn open_in_memory() -> VortexResult<Self> {
        #[cfg(all(windows, feature = "static-extensions"))]
        register_windows_builtin_extensions();
        let mut ptr: duckdb_database = ptr::null_mut();
        duckdb_try!(
            unsafe { cpp::duckdb_open(ptr::null(), &raw mut ptr) },
            "Failed to open in-memory DuckDB database"
        );
        Ok(unsafe { Self::own(ptr) })
    }

    #[cfg(feature = "_test-harness")]
    pub fn open_in_memory_with_config(options: &[(&str, &str)]) -> VortexResult<Self> {
        #[cfg(all(windows, feature = "static-extensions"))]
        register_windows_builtin_extensions();
        let mut config: cpp::duckdb_config = ptr::null_mut();
        duckdb_try!(
            unsafe { cpp::duckdb_create_config(&raw mut config) },
            "Failed to create DuckDB config"
        );
        let config = unsafe { Config::own(config) };
        for (name, value) in options {
            let name_cstr =
                CString::new(*name).map_err(|_| vortex_err!("Invalid option name: {name}"))?;
            let value_cstr =
                CString::new(*value).map_err(|_| vortex_err!("Invalid option value: {value}"))?;
            duckdb_try!(
                unsafe {
                    cpp::duckdb_set_config(config.as_ptr(), name_cstr.as_ptr(), value_cstr.as_ptr())
                },
                "Failed to set DuckDB option {} to {}",
                name,
                value
            );
        }
        let mut ptr: duckdb_database = ptr::null_mut();
        duckdb_try!(
            unsafe {
                cpp::duckdb_open_ext(ptr::null(), &raw mut ptr, config.as_ptr(), ptr::null_mut())
            },
            "Failed to open in-memory DuckDB database"
        );
        Ok(unsafe { Self::own(ptr) })
    }

    /// Opens a DuckDB database from a file path.
    ///
    /// Creates a new file in case the path does not exist.
    pub fn open<P: AsRef<Path>>(path: P) -> VortexResult<Self> {
        let path_str = path
            .as_ref()
            .to_str()
            .ok_or_else(|| vortex_err!("Invalid path: path contains non-UTF8 characters"))?;
        let path_cstr = CString::new(path_str)
            .map_err(|_| vortex_err!("Invalid path: path contains null bytes"))?;

        #[cfg(all(windows, feature = "static-extensions"))]
        register_windows_builtin_extensions();
        let mut ptr: duckdb_database = ptr::null_mut();
        duckdb_try!(
            unsafe { cpp::duckdb_open(path_cstr.as_ptr(), &raw mut ptr) },
            "Failed to open DuckDB database at path: {}",
            path_str
        );
        Ok(unsafe { Self::own(ptr) })
    }
}

impl DatabaseRef {
    pub fn register_table_functions(&self) -> VortexResult<()> {
        duckdb_try!(
            unsafe { cpp::duckdb_vx_register_table_functions(self.as_ptr()) },
            "Failed to register table functions"
        );
        Ok(())
    }

    pub fn register_version_function(&self, version: &str) -> VortexResult<()> {
        let version = CString::new(version)
            .map_err(|_| vortex_err!("Invalid version: string contains null bytes"))?;
        duckdb_try!(
            unsafe { cpp::duckdb_vx_register_version_function(self.as_ptr(), version.as_ptr()) },
            "Failed to register vortex_version function"
        );
        Ok(())
    }

    pub fn register_optimizer_extension(&self) -> VortexResult<()> {
        duckdb_try!(
            unsafe { cpp::duckdb_vx_optimizer_extension_register(self.as_ptr()) },
            "Failed to register optimizer extension"
        );
        Ok(())
    }

    pub fn register_copy_function(&self) -> VortexResult<()> {
        duckdb_try!(
            unsafe { cpp::duckdb_vx_register_copy_function(self.as_ptr()) },
            "Failed to register copy function"
        );
        Ok(())
    }

    /// Connects to the DuckDB database.
    pub fn connect(&self) -> VortexResult<Connection> {
        Connection::connect(self)
    }

    pub fn register_vortex_scan_replacement(&self) -> VortexResult<()> {
        duckdb_try!(
            unsafe { cpp::duckdb_vx_register_scan_replacement(self.as_ptr()) },
            "Failed to register vortex scan replacement"
        );
        Ok(())
    }

    /// Shadow the spatial functions that block filter pushdown with pushable copies; see
    /// cpp/spatial_overrides.cpp for the list. Call after `LOAD spatial`; does nothing when
    /// spatial is not loaded.
    pub fn register_spatial_overrides(&self) -> VortexResult<()> {
        duckdb_try!(
            unsafe { cpp::duckdb_vx_register_spatial_overrides(self.as_ptr()) },
            "Failed to register the spatial function overrides"
        );
        Ok(())
    }
}
