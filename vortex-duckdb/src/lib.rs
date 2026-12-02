// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::missing_safety_doc)]

use std::ffi::c_char;
use std::ffi::c_void;
use std::sync::LazyLock;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use vortex::VortexSessionDefault;
use vortex::cloud::Registry;
use vortex::editions::CORE_2026_08_3;
use vortex::editions::EditionSessionExt;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

use crate::duckdb::Database;
use crate::duckdb::DatabaseRef;

mod column_statistics;
mod convert;
pub mod duckdb;
mod exporter;
mod ffi;
mod file_reader;
mod native_io;
mod projection;
mod table_function;
mod table_scan;

#[rustfmt::skip]
#[allow(rustdoc::all)]
#[path = "./cpp.rs"]
/// This module provides the FFI interface to our C++ code exposing additional functionality
/// for DuckDB, such as custom data types and functions.
/// cbindgen:ignore
mod cpp;
mod copy;
#[cfg(test)]
mod e2e_test;

/// The exporter internals that the benchmarks in `benches/` build on. This is not a stable API.
#[doc(hidden)]
pub mod _benchmarking {
    pub use crate::exporter::ArrayExporter;
    pub use crate::exporter::ConversionCache;
}

// A global runtime for Vortex operations within DuckDB.
static RUNTIME: LazyLock<CurrentThreadRuntime> = LazyLock::new(CurrentThreadRuntime::new);
/// Process-wide registry, so repeated scans against the same bucket share one client.
static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::new);
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    session
        .enable_edition(CORE_2026_08_3)
        .vortex_expect("DuckDB-supported draft core edition is registered");
    vortex_spatial::initialize(&session);
    session
});

/// Whether scans run on the planner-driven V2 executor. Set `VORTEX_SCAN_V2=1` to enable it.
static SCAN_V2: LazyLock<AtomicBool> =
    LazyLock::new(|| AtomicBool::new(std::env::var("VORTEX_SCAN_V2").is_ok_and(|v| v == "1")));

/// Selects the planner-driven V2 scan executor for scans initialized from now on.
pub fn set_scan_v2(enabled: bool) {
    SCAN_V2.store(enabled, Ordering::Relaxed);
}

/// Whether scans initialized now use the planner-driven V2 scan executor.
pub fn scan_v2() -> bool {
    SCAN_V2.load(Ordering::Relaxed)
}

/// Whether V2 scans perform their reads as DuckDB async tasks through DuckDB's file system, rather
/// than on Vortex's runtime through `IoStream`. On by default; set `VORTEX_DUCKDB_IO=stream` to
/// read through `IoStream` instead.
static NATIVE_IO: LazyLock<AtomicBool> = LazyLock::new(|| {
    AtomicBool::new(std::env::var("VORTEX_DUCKDB_IO").map_or(true, |io| io != "stream"))
});

/// Selects how V2 scans initialized from now on read: as DuckDB async tasks when `enabled`, else
/// through `IoStream`.
pub fn set_native_io(enabled: bool) {
    NATIVE_IO.store(enabled, Ordering::Relaxed);
}

/// Whether V2 scans initialized now read as DuckDB async tasks.
pub fn native_io() -> bool {
    NATIVE_IO.load(Ordering::Relaxed)
}

// Duckdb's logger requires a *Context as first argument which
// would be hard to integrate with tracing::. We use logging for
// debugging only anyway, so that's good enough.
fn init_tracing() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        drop(
            tracing_subscriber::fmt()
                .with_writer(std::io::stdout)
                .try_init(),
        );
    });
}

/// Initialize the Vortex extension by registering the extension functions.
/// Note: This also registers extension options. If you want to register options
/// separately (e.g., before creating connections), call `register_extension_options` first.
pub fn initialize(db: &DatabaseRef) -> VortexResult<()> {
    db.register_table_functions()?;
    db.register_version_function(env!("VORTEX_VERSION"))?;
    db.register_optimizer_extension()?;
    db.register_copy_function()
}

/// Initialize the DuckDB extension from a raw DuckDB database pointer.
pub unsafe fn initialize_extension_from_raw(db: *mut c_void) {
    init_tracing();
    let database = unsafe { Database::borrow(db.cast()) };

    database
        .register_vortex_scan_replacement()
        .vortex_expect("failed to register vortex scan replacement");
    initialize(database).vortex_expect("Failed to initialize Vortex extension");
}

/// Returns the version of the DuckDB library the extension is built against.
pub fn duckdb_library_version() -> *const c_char {
    unsafe { cpp::duckdb_library_version() }
}

/// Returns the version of the Vortex DuckDB extension.
pub fn extension_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}
