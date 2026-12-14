// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
#![warn(clippy::missing_errors_doc)]
#![warn(clippy::missing_panics_doc)]
#![warn(clippy::missing_safety_doc)]

//! JSON documents stored as UTF-8 text.
//!
//! Use [`utf8_to_json()`] to validate text as [`Json`], [`json_to_utf8()`] to return its
//! original UTF-8 text, and [`json_to_variant()`] to decode it as a Variant. Call [`initialize`]
//! to register JSON support with a session.

mod arrow;

mod dtype;
pub use dtype::Json;

mod json_to_variant;
pub use json_to_variant::JsonToVariant;
pub use json_to_variant::JsonToVariantOptions;
pub use json_to_variant::ShreddingSpec;
pub use json_to_variant::json_to_variant;

mod utf8;
pub use utf8::JsonToUtf8;
pub use utf8::Utf8ToJson;
pub use utf8::json_to_utf8;
pub use utf8::utf8_to_json;

pub mod editions;

#[cfg(test)]
use std::sync::LazyLock;

use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::scalar_fn::session::ScalarFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_arrow::ArrowSessionExt;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexExpect;
use vortex_functions::ext_storage::ExtStorage;
use vortex_session::VortexSession;

/// Register JSON extension support with a session.
pub fn initialize(session: &VortexSession) {
    session.dtypes().register(Json);
    session.arrow().register_extension(Json);
    session.register_scalar_fn(JsonToVariant);
    session.register_scalar_fn(JsonToUtf8);
    session.register_scalar_fn(Utf8ToJson);
    // The round-trip rewrites of the UTF-8 conversions emit `ext_storage`, so decoding an
    // optimized JSON expression needs it even without `vortex_functions::initialize`, which
    // registers its execution.
    session.scalar_fns().register(ExtStorage);

    // JSON is an opt-in durable dtype, so it belongs to an independently enabled edition family.
    // `initialize` is idempotent, hence the guard around declaration registration.
    if session.editions().find(&editions::JSON_2026_08).is_none() {
        session
            .editions()
            .declare_family(&editions::FAMILY)
            .vortex_expect("JSON edition family is valid");
        session
            .register_edition(&editions::DECLARATION)
            .vortex_expect("JSON edition declaration is valid");
    }
    session
        .enable_edition(editions::JSON_2026_08)
        .vortex_expect("JSON edition is registered");
}

/// A session with JSON support registered for tests.
#[cfg(test)]
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    initialize(&session);
    session
});

#[cfg(test)]
mod arrow_properties;
