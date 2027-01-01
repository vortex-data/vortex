// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared harness, session setup, and input generators for Vortex fuzz targets.

use std::str::FromStr;
use std::sync::LazyLock;

use tracing::level_filters::LevelFilter;
use vortex::VortexSessionDefault;
use vortex::editions::EditionId;
use vortex::editions::EditionSessionExt;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use vortex_cuda::CudaSessionExt;
use vortex_error::VortexExpect;
#[cfg(not(target_arch = "wasm32"))]
use vortex_io::runtime::BlockingRuntime;
#[cfg(not(target_arch = "wasm32"))]
use vortex_io::runtime::current::CurrentThreadRuntime;
#[cfg(not(target_arch = "wasm32"))]
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

pub mod array;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod corruption;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub(crate) mod file;
mod registry;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod scan_expr;
mod tree;
#[cfg(feature = "native")]
pub mod variant;

const EDITIONS: [EditionId; 3] = [
    vortex::editions::DEFAULT_CORE_EDITION,
    vortex::editions::PREVIEW,
    vortex::editions::UNSTABLE,
];

/// Initializes compact tracing output configured from `RUST_LOG`, defaulting to `ERROR`.
pub fn init_tracing() {
    let fmt = tracing_subscriber::fmt::format()
        .with_ansi(false)
        .without_time()
        .compact();

    #[expect(clippy::unwrap_used)]
    let level = std::env::var("RUST_LOG")
        .map(|v| LevelFilter::from_str(v.as_str()).unwrap())
        .unwrap_or(LevelFilter::ERROR);

    tracing_subscriber::fmt()
        .event_format(fmt)
        .with_max_level(level)
        .init();
}

fn enable_fuzz_editions(session: &VortexSession) {
    for edition in EDITIONS {
        session
            .enable_edition(edition)
            .vortex_expect("fuzz edition is registered");
    }
}

/// Shared single-threaded I/O runtime for native fuzz targets.
#[cfg(not(target_arch = "wasm32"))]
pub static RUNTIME: LazyLock<CurrentThreadRuntime> = LazyLock::new(CurrentThreadRuntime::new);

/// Shared [`VortexSession`] configured with all fuzzing editions and the native runtime.
#[cfg(not(target_arch = "wasm32"))]
pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    enable_fuzz_editions(&session);

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if vortex_cuda::cuda_available() {
        let session = session.with::<vortex_cuda::CudaSession>();
        vortex_cuda::initialize_cuda(&session.cuda_session());
        return session;
    }

    session
});

/// Shared [`VortexSession`] configured for synchronous WASM fuzz targets.
#[cfg(target_arch = "wasm32")]
pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default();
    vortex_parquet_variant::initialize(&session);
    enable_fuzz_editions(&session);

    session
});
