// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman wavelet-tree byte encoding for `u8` columns (`vortex.pivco_bytes`).
//!
//! [`PivcoBytesArray`] codes a `u8` column with the 256-symbol PIVCO-Huffman byte codec from the
//! [`pivco`] crate: length-limited Huffman wavelet trees with SIMD bottom-up decode (`PH`), plus
//! adaptive coding of skewed node bitmaps (`PHA`) that goes below one bit per value on skewed
//! columns. An optional order-preserving tree (`OP-PHA`) answers `<`, `<=`, `>` and `>=` on the
//! encoded bitmaps.
//!
//! The array stores the tree in its metadata and two buffers: per-block `u32` offsets and the
//! concatenated block payloads. Every read goes through a zero-copy [`pivco::BytesView`] over
//! those buffers:
//!
//! | Operation | Strategy |
//! | --- | --- |
//! | Decode | Whole blocks straight into the output buffer |
//! | Slice | Metadata only: slices the block offsets |
//! | Scalar access | `O(depth)` walk of one block |
//! | Filter, take | Grouped by block at up to 1/8 selectivity, else decode and gather |
//! | `==`, `!=` against a constant | Spine walk, without decoding |
//! | `<`, `<=`, `>`, `>=` against a constant | Spine walk on order-preserving trees |
//!
//! The encoding is a member of the `unstable` edition: its wire format may change. Register it
//! with [`initialize`]:
//!
//! ```rust
//! use vortex_session::VortexSession;
//!
//! let session = VortexSession::empty();
//! vortex_pivco_bytes::initialize(&session);
//! ```
//!
//! # Attribution
//!
//! The codec is based on Marcin Żukowski's Apache-2.0 licensed [`pivco-huffman`] implementation
//! and accompanying paper, Marcin Żukowski, *"PivCo-Huffman"* (`arXiv:2606.05765`).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

mod array;
mod compute;
mod plugin;

pub use array::DEFAULT_BLOCK_SIZE;
pub use array::PivcoBytes;
pub use array::PivcoBytesArray;
pub use array::PivcoBytesArrayExt;
pub use array::PivcoBytesData;
pub use array::PivcoBytesMetadata;
pub use array::PivcoBytesSlots;
pub use array::pivco_bytes_id;
pub use pivco::ByteOptions;
pub use pivco::PivcoTreeMode;
pub use pivco::estimate_byte_compressed_bits;
use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Registers the `vortex.pivco_bytes` encoding, its slice rule and its filter, take and compare
/// kernels with the session.
pub fn initialize(session: &VortexSession) {
    session.register_array(PivcoBytes, PivcoBytes);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Slice,
        PivcoBytes,
        const { &SliceReduceAdaptor(PivcoBytes) },
    );
    kernels.register_execute_parent_kernel(
        Filter.id(),
        PivcoBytes,
        FilterExecuteAdaptor(PivcoBytes),
    );
    kernels.register_execute_parent_kernel(Dict.id(), PivcoBytes, TakeExecuteAdaptor(PivcoBytes));
    kernels.register_execute_parent_kernel(
        Compare.id(),
        PivcoBytes,
        CompareExecuteAdaptor(PivcoBytes),
    );
}

#[cfg(test)]
mod tests;
