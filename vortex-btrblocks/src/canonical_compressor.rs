// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! BtrBlocks-specific compressor wrapping the generic [`CascadingCompressor`].

use std::ops::Deref;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BtrBlocksCompressorBuilder;
use crate::CascadingCompressor;
use crate::Compressor;

/// The BtrBlocks-style compressor with all built-in schemes pre-registered.
///
/// This is a thin wrapper around [`CascadingCompressor`]. [`from_session`](Self::from_session)
/// uses the schemes registered in the session's [`CompressionSession`](crate::CompressionSession)
/// whose produced encodings the session registers and its enabled editions permit.
///
/// # Examples
///
/// ```rust
/// use vortex_btrblocks::{
///     BtrBlocksCompressor, BtrBlocksCompressorBuilder, CompressionSession, Scheme, SchemeExt,
/// };
/// use vortex_btrblocks::schemes::integer::IntDictScheme;
/// use vortex_session::VortexSession;
///
/// let session = VortexSession::empty().with::<CompressionSession>();
///
/// // Compressor with the session's schemes, restricted to the encodings it allows. This session
/// // enables no editions, so every scheme is dropped.
/// let compressor = BtrBlocksCompressor::from_session(&session);
///
/// // Remove specific schemes using the builder.
/// let compressor = BtrBlocksCompressorBuilder::from_session(&session)
///     .exclude_schemes([IntDictScheme.id()])
///     .build();
/// ```
#[derive(Debug, Clone)]
pub struct BtrBlocksCompressor(
    /// The underlying cascading compressor.
    pub CascadingCompressor,
);

impl BtrBlocksCompressor {
    /// Creates a compressor with the schemes registered in the session's
    /// [`CompressionSession`](crate::CompressionSession), keeping only those whose produced
    /// encodings the session registers and its enabled editions permit.
    pub fn from_session(session: &VortexSession) -> Self {
        BtrBlocksCompressorBuilder::from_session(session).build()
    }

    /// Creates an independent column [`BtrBlocksCompressor`] sharing this instance's write-scoped
    /// global state while starting with empty per-column node state.
    pub fn fork_column(&self) -> Self {
        Self(self.0.fork_column())
    }

    /// Creates a fresh [`BtrBlocksCompressor`] for a new independent write with empty write-scoped
    /// global state and empty per-column node state.
    pub fn fork_fresh(&self) -> Self {
        Self(self.0.fork_fresh())
    }

    /// Compresses an array using BtrBlocks-inspired compression.
    #[expect(
        clippy::same_name_method,
        reason = "inherent method so callers do not need Compressor in scope"
    )]
    pub fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.0.compress(array, ctx)
    }
}

impl Compressor for BtrBlocksCompressor {
    fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.0.compress(array, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn Compressor>> {
        Compressor::fork(&self.0)
    }

    fn fork_write(&self) -> Option<Arc<dyn Compressor>> {
        Compressor::fork_write(&self.0)
    }
}

impl Deref for BtrBlocksCompressor {
    type Target = CascadingCompressor;

    fn deref(&self) -> &CascadingCompressor {
        &self.0
    }
}
