// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman wavelet-tree byte encoding for `u8` columns (`vortex.pivco`).
//!
//! [`PivcoArray`] codes a `u8` column with the 256-symbol PIVCO-Huffman byte codec from the
//! [`pivco`] crate: length-limited Huffman wavelet trees with SIMD bottom-up decode (`PH`), plus
//! adaptive coding of skewed node bitmaps (`PHA`) that goes below one bit per value on skewed
//! columns. An optional order-preserving tree (`OP-PHA`) answers `<`, `<=`, `>` and `>=` on the
//! encoded bitmaps.
//!
//! The array stores the tree in metadata and three independent buffers for the directory,
//! node headers and block bodies. Each pair of little-endian `u32` offsets indexes the two
//! streams. Reads borrow the buffers through [`pivco::BytesView`].
//!
//! | Operation | Strategy |
//! | --- | --- |
//! | Decode | Whole blocks straight into the output buffer |
//! | Slice | Metadata only: slices the block offsets |
//! | Scalar access | `O(depth)` walk of one block |
//! | Filter, take | Grouped by block at up to 1/8 selectivity, else decode and gather |
//! | `==`, `!=` against a constant | Spine walk, without decoding |
//! | `<`, `<=`, `>`, `>=`, `between` against constants | Spine walk on order-preserving trees |
//! | Widening `cast` | Decodes directly into the target primitive type |
//!
//! The buffers and tree use `pivco` wire format version [`PIVCO_FORMAT_VERSION`]. The encoding is
//! a member of the `unstable` edition: its wire format may change. Register it with
//! [`initialize`]:
//!
//! ```rust
//! use vortex_session::VortexSession;
//!
//! let session = VortexSession::empty();
//! vortex_pivco::initialize(&session);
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
pub use array::PIVCO_FORMAT_VERSION;
pub use array::Pivco;
pub use array::PivcoArray;
pub use array::PivcoArrayExt;
pub use array::PivcoData;
pub use array::PivcoMetadata;
pub use array::PivcoSlots;
pub use array::pivco_id;
pub use pivco::ByteOptions;
pub use pivco::BytePredicate;
pub use pivco::FormatVersion;
pub use pivco::MAX_BYTE_BLOCK_SIZE;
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
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::SessionRegisterExt;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenExecuteAdaptor;
use vortex_session::VortexSession;

/// Registers the `vortex.pivco` encoding, its slice rule and its filter, take and compare
/// kernels with the session.
pub fn initialize(session: &VortexSession) {
    session.register_array(Pivco, Pivco);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Pivco, const { &SliceReduceAdaptor(Pivco) });
    kernels.register_reduce_parent_rule(Cast, Pivco, const { &CastReduceAdaptor(Pivco) });
    kernels.register_execute_parent_kernel(Cast.id(), Pivco, CastExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(Filter.id(), Pivco, FilterExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(Dict.id(), Pivco, TakeExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(Compare.id(), Pivco, CompareExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(Between.id(), Pivco, BetweenExecuteAdaptor(Pivco));
}

#[cfg(test)]
mod tests;
