// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::str::FromStr;
use std::sync::LazyLock;

use tracing::level_filters::LevelFilter;
use vortex::VortexSessionDefault;
use vortex::editions::EditionSessionExt;
use vortex_error::VortexExpect;
#[cfg(not(target_arch = "wasm32"))]
use vortex_io::runtime::current::CurrentThreadRuntime;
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

const EDITIONS: [vortex::editions::EditionId; 3] = [
    vortex::editions::DEFAULT_CORE_EDITION,
    vortex::editions::PREVIEW,
    vortex::editions::UNSTABLE,
];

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

#[cfg(not(target_arch = "wasm32"))]
pub static RUNTIME: LazyLock<CurrentThreadRuntime> = LazyLock::new(CurrentThreadRuntime::new);

#[cfg(not(target_arch = "wasm32"))]
pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    use vortex_io::runtime::BlockingRuntime;
    use vortex_io::session::RuntimeSessionExt;

    let session = VortexSession::default().with_handle(RUNTIME.handle());
    for edition in EDITIONS {
        session.enable_edition(edition).vortex_expect("edition");
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if vortex_cuda::cuda_available() {
        use vortex_cuda::CudaSessionExt;
        let session = session.with::<vortex_cuda::CudaSession>();
        vortex_cuda::initialize_cuda(&session.cuda_session());
        return session;
    }

    session
});

#[cfg(target_arch = "wasm32")]
pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default();
    vortex_parquet_variant::initialize(&session);
    for edition in EDITIONS {
        session.enable_edition(edition).vortex_expect("edition");
    }
    session
});
