// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![deny(missing_docs)]

//! Vortex's [BtrBlocks]-inspired adaptive compression framework.
//!
//! This crate provides a sophisticated multi-level compression system that adaptively selects
//! optimal compression schemes based on data characteristics. The compressor analyzes arrays
//! to determine the best encoding strategy, supporting cascaded compression with multiple
//! encoding layers for maximum efficiency.
//!
//! # Key Features
//!
//! - **Adaptive Compression**: Automatically selects the best compression scheme based on data
//!   patterns.
//! - **Unified Scheme Trait**: A single [`Scheme`] trait covers all data types (integers, floats,
//!   strings, etc.) with a [`SchemeId`] for identity.
//! - **Cascaded Encoding**: Multiple compression layers can be applied for optimal results.
//! - **Statistical Analysis**: Uses data sampling and statistics to predict compression ratios.
//! - **Recursive Structure Handling**: Compresses nested structures like structs and lists.
//!
//! # How It Works
//!
//! [`BtrBlocksCompressor::compress()`] takes an `&ArrayRef` plus a mutable execution context and
//! returns an `ArrayRef` that may use a different encoding. It first canonicalizes the input, then dispatches by type.
//! Primitives and strings go through `choose_and_compress`, which evaluates every enabled
//! [`Scheme`] and picks the one with the best compression ratio. Compound types like structs
//! and lists recurse into their fields and elements.
//!
//! Each `Scheme` implementation declares whether it [`matches`](Scheme::matches) a given
//! canonical form and, if so, estimates the compression ratio (often by compressing a ~1%
//! sample). The available schemes are registered on the session's [`CompressionSession`], and
//! [`BtrBlocksCompressorBuilder::from_session`] builds a compressor from them.
//!
//! Schemes can produce arrays that are themselves further compressed (e.g. FoR then BitPacking),
//! up to [`MAX_CASCADE`] (3) layers deep. Descendant exclusion rules for of [`SchemeId`] prevents
//! the same scheme from being applied twice in a chain.
//!
//! # Example
//!
//! ```rust
//! use vortex_array::{IntoArray, VortexSessionExecute};
//! use vortex_session::VortexSession;
//! use vortex_array::arrays::PrimitiveArray;
//! use vortex_array::validity::Validity;
//! use vortex_btrblocks::{BtrBlocksCompressor, BtrBlocksCompressorBuilder, Scheme, SchemeExt};
//! use vortex_btrblocks::schemes::integer::IntDictScheme;
//! use vortex_buffer::buffer;
//!
//! # fn example() -> vortex_error::VortexResult<()> {
//! let session = VortexSession::empty();
//! let array = PrimitiveArray::new(buffer![42u64; 1024], Validity::NonNullable).into_array();
//!
//! // Only schemes producing encodings the session registers and its enabled editions permit
//! // are kept, so a session with no enabled editions leaves the array uncompressed.
//! let compressor = BtrBlocksCompressor::from_session(&session);
//! let compressed = compressor.compress(&array, &mut session.create_execution_ctx())?;
//! assert_eq!(compressed.dtype(), array.dtype());
//!
//! // Remove specific schemes using the builder.
//! let compressor = BtrBlocksCompressorBuilder::from_session(&session)
//!     .exclude_schemes([IntDictScheme.id()])
//!     .build();
//! # let _ = compressor;
//! # Ok(())
//! # }
//! ```
//!
//! [BtrBlocks]: https://www.cs.cit.tum.de/fileadmin/w00cfj/dis/papers/btrblocks.pdf

mod allowed_ids;
mod builder;
mod canonical_compressor;
/// Compression scheme implementations.
pub mod schemes;
mod session;

// Re-export framework types from vortex-compressor for backwards compatibility.
// Btrblocks-specific exports.
pub use builder::BtrBlocksCompressorBuilder;
pub use canonical_compressor::BtrBlocksCompressor;
pub use schemes::patches::compress_patches;
pub use session::CompressionSession;
pub use session::CompressionSessionExt;
pub use vortex_compressor::Candidate;
pub use vortex_compressor::CascadingCompressor;
pub use vortex_compressor::CompressionUpdate;
pub use vortex_compressor::CompressorSnapshot;
pub use vortex_compressor::FreshSelectionPolicy;
pub use vortex_compressor::NodeHistory;
pub use vortex_compressor::OrderedPolicy;
pub use vortex_compressor::PlanReuseOptions;
pub use vortex_compressor::PlanReusePolicy;
pub use vortex_compressor::SchemeSelector;
pub use vortex_compressor::Selected;
pub use vortex_compressor::SelectionPolicy;
pub use vortex_compressor::StatefulCompressor;
pub use vortex_compressor::StreamHistory;
pub use vortex_compressor::scheme::Child;
pub use vortex_compressor::scheme::ChildDecision;
pub use vortex_compressor::scheme::ChildKind;
pub use vortex_compressor::scheme::ChildPolicy;
pub use vortex_compressor::scheme::ChildRequest;
pub use vortex_compressor::scheme::CompressionEstimate;
pub use vortex_compressor::scheme::CompressorContext;
pub use vortex_compressor::scheme::Encoded;
pub use vortex_compressor::scheme::EncodedChildren;
pub use vortex_compressor::scheme::EstimateVerdict;
pub use vortex_compressor::scheme::MAX_CASCADE;
pub use vortex_compressor::scheme::Scheme;
pub use vortex_compressor::scheme::SchemeExt;
pub use vortex_compressor::scheme::SchemeId;
pub use vortex_compressor::scheme::SchemeReusePolicy;
pub use vortex_compressor::stats::ArrayAndStats;
pub use vortex_compressor::stats::BoolStats;
pub use vortex_compressor::stats::FloatStats;
pub use vortex_compressor::stats::GenerateStatsOptions;
pub use vortex_compressor::stats::IntegerStats;
pub use vortex_compressor::stats::StringStats;

#[cfg(test)]
static SESSION: std::sync::LazyLock<vortex_session::VortexSession> =
    std::sync::LazyLock::new(|| {
        let session = vortex_session::VortexSession::empty();
        vortex_aggregates::initialize(&session);
        session
    });

#[cfg(test)]
mod tests;
