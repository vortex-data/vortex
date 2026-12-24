// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! An array that uses the [Fast Static Symbol Table][fsst] compression scheme
//! to compress string arrays.
//!
//! FSST arrays can generally compress string data up to 2x through the use of
//! string tables. The string table is static for an entire array, and occupies
//! up to 2048 bytes of buffer space. Thus, FSST is only worth reaching for when
//! dealing with larger arrays of potentially hundreds of kilobytes or more.
//!
//! [fsst]: https://www.vldb.org/pvldb/vol13/p2649-boncz.pdf

mod array;
mod canonical;
mod compress;
mod compute;
mod dfa;
mod kernel;
mod ops;
mod rules;
mod slice;
#[cfg(feature = "_test-harness")]
pub mod test_utils;
#[cfg(test)]
mod tests;

pub use array::*;
pub use compress::*;
pub use fsst::Compressor as FsstCompressor;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Initialize FSST encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(FSST, FSST);
    kernel::initialize(session);
    session.aggregate_fns().register_aggregate_kernel(
        FSST.id(),
        Some(UncompressedSizeInBytes.id()),
        &compute::uncompressed_size_in_bytes::FsstUncompressedSizeKernel,
    );
    rules::register_parent_rules(session);
}
