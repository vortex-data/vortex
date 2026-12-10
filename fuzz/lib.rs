// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzz drivers for Vortex arrays, compression, storage, and Arrow transport.
//!
//! Each binary in `fuzz_targets` owns its input generation and checks, while this crate shares
//! session and runtime initialization and the code that several targets use.

#![expect(clippy::use_debug)]
// init_tracing()
#![expect(clippy::unwrap_used)]

use std::str::FromStr;

use tracing::level_filters::LevelFilter;
use vortex_session::VortexSession;

pub mod array;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod corruption;
pub mod error;
mod registry;
mod tree;
// File module only available for native builds (requires vortex-file which uses tokio)
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod file;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod scan_expr;
#[cfg(feature = "native")]
pub mod variant;

pub const FUZZ_FILE_ARRAY_MAX_LEN: usize = 16_384;

/// Editions the fuzz session enables, so the fuzzers also cover preview and unstable components.
const FUZZ_EDITIONS: [vortex::editions::EditionId; 3] = [
    vortex::editions::DEFAULT_CORE_EDITION,
    vortex::editions::DEFAULT_PREVIEW_EDITION,
    vortex::editions::UNSTABLE,
];

pub fn init_tracing() {
    let fmt = tracing_subscriber::fmt::format()
        .with_ansi(false)
        .without_time()
        .compact();
    let level = std::env::var("RUST_LOG")
        .map(|v| LevelFilter::from_str(v.as_str()).unwrap())
        .unwrap_or(LevelFilter::INFO);
    tracing_subscriber::fmt()
        .event_format(fmt)
        .with_max_level(level)
        .init();
}

pub fn enable_fuzz_editions(session: &VortexSession) {
    use vortex::editions::EditionSessionExt;
    use vortex_error::VortexExpect;

    for edition in FUZZ_EDITIONS {
        session
            .enable_edition(edition)
            .vortex_expect("fuzz edition is registered");
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_runtime {
    use std::sync::LazyLock;

    use vortex::VortexSessionDefault;
    use vortex_io::runtime::BlockingRuntime;
    use vortex_io::runtime::current::CurrentThreadRuntime;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    pub static RUNTIME: LazyLock<CurrentThreadRuntime> = LazyLock::new(CurrentThreadRuntime::new);
    pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        #[allow(unused_mut)]
        let mut session = VortexSession::default().with_handle(RUNTIME.handle());
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        // Even if the CUDA feature is enabled we need to check at
        // runtime whether CUDA is available in the current environment.
        if vortex_cuda::cuda_available() {
            use vortex_cuda::CudaSessionExt;
            session = session.with::<vortex_cuda::CudaSession>();
            vortex_cuda::initialize_cuda(&session.cuda_session());
        }
        super::enable_fuzz_editions(&session);
        session
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_runtime::RUNTIME;
#[cfg(not(target_arch = "wasm32"))]
pub use native_runtime::SESSION;

// target_os = "unknown" matches wasm32-unknown-unknown (browser), excluding WASI targets
// where wasm-bindgen's JS interop is not available.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod wasm_runtime {
    use std::sync::LazyLock;

    use vortex::VortexSessionDefault;
    use vortex_io::runtime::wasm::WasmRuntime;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::default().with_handle(WasmRuntime::handle());
        super::enable_fuzz_editions(&session);
        session
    });
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use wasm_runtime::SESSION;

/// WASI targets get a session without an async runtime handle since wasm-bindgen
/// is not available. The fuzz workloads are synchronous, so this is sufficient.
#[cfg(all(target_arch = "wasm32", not(target_os = "unknown")))]
mod wasi_runtime {
    use std::sync::LazyLock;

    use vortex::VortexSessionDefault;
    use vortex_session::VortexSession;

    pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::default();
        super::enable_fuzz_editions(&session);
        session
    });
}

#[cfg(all(target_arch = "wasm32", not(target_os = "unknown")))]
pub use wasi_runtime::SESSION;
