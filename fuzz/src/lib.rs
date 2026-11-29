// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzz drivers for Vortex arrays, compression, storage, and Arrow transport.
//!
//! Each target owns its input generation and checks, while this crate shares session and runtime
//! initialization across generated cases. Binaries in `fuzz_targets` connect the drivers to their
//! platform-specific fuzzing engines.

#![expect(clippy::use_debug)]

#[cfg(feature = "native")]
use std::sync::LazyLock;

use vortex_session::VortexSession;

/// Session for the Arrow round-trip target, including every covered extension and Variant plugin.
///
/// Separate registration keeps these plugins from changing other fuzz drivers' sessions.
#[cfg(feature = "native")]
pub(crate) static ARROW_ROUND_TRIP_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_uuid::initialize(&session);
    vortex_json::initialize(&session);
    vortex_parquet_variant::initialize(&session);
    vortex_tensor::initialize(&session);
    vortex_spatial::initialize(&session);
    session
});

mod array;
/// Exact Arrow transport of owned logical types.
#[cfg(feature = "native")]
pub mod arrow_roundtrip;
pub mod compress;
pub mod error;
pub mod fsst_like;
#[cfg(test)]
mod hegel_smoke;
mod row;
#[cfg(feature = "native")]
mod variant;
/// Untrusted wire-input fuzzing for IPC and protobuf boundaries.
#[cfg(feature = "native")]
pub mod wire;

// File module only available for native builds (requires vortex-file which uses tokio)
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod file;

// GPU fuzzer module (generator compiles on native hosts; CUDA execution requires `cuda` feature)
#[cfg(any(feature = "native", feature = "cuda"))]
pub mod gpu;
pub use array::Action;
pub use array::CompressorStrategy;
pub use array::ExpectedValue;
pub use array::FuzzArrayAction;
pub use array::run_fuzz_action;
pub use array::sort_canonical_array;
pub use compress::FuzzCompressRoundtrip;
pub use compress::run_compress_roundtrip;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::FuzzFileAction;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::FuzzFileCorruption;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::FuzzFileSession;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::FuzzVariantFile;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::WriteSettings;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::has_duplicate_field_names;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::has_nullable_struct;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::run_file_corruption;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::run_file_session;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use file::run_variant_file_roundtrip;
pub use fsst_like::FuzzFsstLike;
pub use fsst_like::run_fsst_like_fuzz;
#[cfg(any(feature = "native", feature = "cuda"))]
pub use gpu::FuzzCompressGpu;
#[cfg(feature = "cuda")]
pub use gpu::run_compress_gpu;
pub use row::FuzzRowEncode;
pub use row::run_row_encode;
#[cfg(feature = "native")]
pub use wire::FuzzWireSafety;
#[cfg(feature = "native")]
pub use wire::run_wire_safety;

pub const FUZZ_ARRAY_MAX_LEN: usize = 2048;
pub const FUZZ_FILE_ARRAY_MAX_LEN: usize = 16_384;

/// Editions the fuzz session enables, so the fuzzers also cover preview and unstable components.
const FUZZ_EDITIONS: [vortex::editions::EditionId; 3] = [
    vortex::editions::DEFAULT_CORE_EDITION,
    vortex::editions::DEFAULT_PREVIEW_EDITION,
    vortex::editions::UNSTABLE,
];

fn enable_fuzz_editions(session: &VortexSession) {
    use vortex::editions::EditionSessionExt;
    use vortex_error::VortexExpect;

    for edition in FUZZ_EDITIONS {
        session
            .enable_edition(edition)
            .vortex_expect("fuzz edition is registered");
    }
}

// Runtime initialization - platform-specific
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

#[cfg(test)]
mod tests {
    use vortex::editions::EditionSessionExt;

    use super::FUZZ_EDITIONS;
    use super::SESSION;

    #[test]
    fn fuzz_session_enables_fuzz_editions() {
        let enabled = SESSION.enabled_editions().editions();

        for edition in FUZZ_EDITIONS {
            assert!(enabled.contains(&edition), "{edition:?} is not enabled");
        }
    }
}
