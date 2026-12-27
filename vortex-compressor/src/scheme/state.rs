// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! State that a scheme learns from one chunk of a column and reuses on later chunks.

use std::any::Any;
use std::any::type_name;
use std::sync::Arc;

use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::scheme::CompressorContext;
use crate::scheme::Encoded;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;

/// What a [`Scheme`] learned in [`Scheme::train`], such as a symbol table or a dictionary.
///
/// Clones share the same value.
#[derive(Debug, Clone)]
pub struct SchemeState(Arc<dyn Any + Send + Sync>);

impl SchemeState {
    /// Wraps a trained value.
    pub fn new<T: Send + Sync + 'static>(value: T) -> Self {
        Self(Arc::new(value))
    }

    /// Borrows the trained value.
    ///
    /// # Errors
    ///
    /// Returns an error if the value is not a `T`.
    pub fn get<T: Send + Sync + 'static>(&self) -> VortexResult<&T> {
        self.0
            .downcast_ref::<T>()
            .ok_or_else(|| vortex_err!("scheme state is not a {}", type_name::<T>()))
    }

    /// Whether both hold the same trained value, not only an equal one.
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Trains `scheme` on `data` and encodes `data` with the result, or returns `None` if the scheme
/// has no state.
pub(crate) fn train_and_encode<S: Scheme + ?Sized>(
    scheme: &S,
    data: &ArrayAndStats,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(Encoded, SchemeState)>> {
    let Some(state) = scheme.train(data, compress_ctx, exec_ctx)? else {
        return Ok(None);
    };

    let encoded = scheme
        .encode_with(data, &state, compress_ctx, exec_ctx)?
        .ok_or_else(|| {
            vortex_err!(
                "scheme {} cannot encode the data it was trained on",
                scheme.id()
            )
        })?;
    Ok(Some((encoded, state)))
}
