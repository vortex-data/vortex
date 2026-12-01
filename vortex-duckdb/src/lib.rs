// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::missing_safety_doc)]

use std::cell::Cell;
use std::ffi::c_char;
use std::ffi::c_void;
use std::marker::PhantomData;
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
mod projection;
mod scan_v2;
mod table_function;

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

thread_local! {
    static SCAN_V2_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Restores the previous thread-local Scan V2 override when dropped.
pub struct ScanV2Guard(Option<bool>, PhantomData<*const ()>);

impl Drop for ScanV2Guard {
    fn drop(&mut self) {
        SCAN_V2_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Overrides the Scan V2 executor choice on the current thread until the returned guard drops.
pub fn with_scan_v2_override(enabled: bool) -> ScanV2Guard {
    let previous = SCAN_V2_OVERRIDE.with(|cell| cell.replace(Some(enabled)));
    ScanV2Guard(previous, PhantomData)
}

/// Selects the planner-driven V2 scan executor for scans bound from now on.
pub fn set_scan_v2(enabled: bool) {
    SCAN_V2.store(enabled, Ordering::Relaxed);
}

/// Whether scans bound now use the planner-driven V2 scan executor.
pub fn scan_v2() -> bool {
    SCAN_V2_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(|| SCAN_V2.load(Ordering::Relaxed))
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
