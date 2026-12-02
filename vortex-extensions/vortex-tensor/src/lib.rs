// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tensor extension types and scalar functions.
//!
//! This crate owns tensor and vector dtypes, their Arrow integration, and mathematical operations
//! over their logical coordinates. Normalization is an explicit scalar function rather than a
//! logical refinement or physical encoding.

#![cfg_attr(
    test,
    allow(clippy::unwrap_used, clippy::expect_used, clippy::unwrap_in_result)
)]

use vortex_array::arrays::scalar_fn::plugin::ScalarFnArrayPlugin;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::session::ScalarFnSessionExt;
use vortex_array::session::ArraySessionExt;
use vortex_arrow::ArrowSessionExt;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

use crate::scalar_fns::cosine_similarity::CosineSimilarity;
use crate::scalar_fns::inner_product::InnerProduct;
use crate::scalar_fns::l2_norm::L2Norm;
use crate::scalar_fns::l2_normalize::L2Normalize;
use crate::types::fixed_shape_tensor::FixedShapeTensor;
use crate::types::vector::Vector;

pub mod editions;
pub mod matcher;
pub mod scalar_fns;

mod types;

pub use types::fixed_shape_tensor;
pub use types::vector;

pub mod vector_search;

mod utils;

/// Environment variable that gates registration of the tensor scalar-fn array plugins (the array
/// encodings that let [`CosineSimilarity`], [`InnerProduct`], [`L2Norm`], and [`L2Normalize`]
/// persist in a Vortex file). When unset, only the scalar functions themselves are registered;
/// readers of files containing serialized tensor scalar-fn arrays will fail to deserialize. Opt in
/// by setting the variable to any non-empty value.
pub const SCALAR_FN_ARRAY_TENSOR_PLUGIN_ENV: &str = "VX_SCALAR_FN_ARRAY_TENSOR_PLUGIN";

/// Initialize the Vortex tensor library with a Vortex session.
pub fn initialize(session: &VortexSession) {
    session.dtypes().register(Vector);
    session.dtypes().register(FixedShapeTensor);

    let arrow_session = session.arrow();
    arrow_session.register_extension(Vector);
    arrow_session.register_extension(FixedShapeTensor);

    let session_fns = session.scalar_fns();

    session_fns.register(CosineSimilarity);
    session
        .kernels()
        .register_scalar_fn_supports(CosineSimilarity);
    session_fns.register(InnerProduct);
    session.kernels().register_scalar_fn_supports(InnerProduct);
    session_fns.register(L2Norm);
    session.kernels().register_scalar_fn_supports(L2Norm);
    session_fns.register(L2Normalize);
    session.kernels().register_scalar_fn_supports(L2Normalize);

    // Registering the scalar-fn array plugins lets the tensor scalar fns be serialized as array
    // encodings inside Vortex files. Gate this on an env var so applications that do not intend
    // to persist these encodings do not pay the registry cost or widen their stable-encoding
    // surface unintentionally.
    if std::env::var_os(SCALAR_FN_ARRAY_TENSOR_PLUGIN_ENV).is_some_and(|v| !v.is_empty()) {
        let session_arrays = session.arrays();

        session_arrays.register(ScalarFnArrayPlugin::new(CosineSimilarity));
        session_arrays.register(ScalarFnArrayPlugin::new(InnerProduct));
        session_arrays.register(ScalarFnArrayPlugin::new(L2Norm));
        session_arrays.register(ScalarFnArrayPlugin::new(L2Normalize));
    }

    if session.editions().find(&editions::TENSOR_2026_04).is_none() {
        session
            .editions()
            .declare_family(&editions::FAMILY)
            .vortex_expect("tensor edition family is valid");
        session
            .register_edition(&editions::DECLARATION)
            .vortex_expect("tensor edition declaration is valid");
    }
    session
        .enable_edition(editions::TENSOR_2026_04)
        .vortex_expect("tensor edition is registered");
}

#[cfg(test)]
mod arrow_properties;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_session::VortexSession;

    pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });
}
