// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex string array backed by the [OnPair][onpair] short-string
//! compression library, with pushdown for common string operations.
//!
//! See [`onpair_compress`] for the compression entry point and [`OnPairArray`]
//! for the encoded representation of non-null inputs.
//!
//! [onpair]: https://arxiv.org/abs/2508.02280

mod array;
mod canonical;
mod compress;
mod compute;
mod decode;
mod kernel;
mod ops;
mod rules;
#[cfg(test)]
mod tests;

pub use array::*;
pub use canonical::onpair_decode_bytes;
pub use compress::*;
pub use onpair::CompactDictionaryView;
pub use onpair::Config;
pub use onpair::DEFAULT_CONFIG;
pub use onpair::DictionaryView;
pub use onpair::Error as OnPairError;
pub use onpair::MAX_TOKEN_SIZE;
pub use onpair::MaxDictBits;
pub use onpair::Threshold;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Initialize OnPair encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(OnPair, OnPair);
    kernel::initialize(session);
    session.aggregate_fns().register_aggregate_kernel(
        OnPair.id(),
        Some(UncompressedSizeInBytes.id()),
        &compute::uncompressed_size_in_bytes::OnPairUncompressedSizeKernel,
    );
    rules::register_parent_rules(session);
}
