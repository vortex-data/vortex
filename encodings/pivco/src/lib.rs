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
pub mod binned;
mod compute;
mod plugin;
mod pow2bin;

pub use array::DEFAULT_BLOCK_SIZE;
pub use array::Pivco;
pub use array::PivcoArray;
pub use array::PivcoArrayExt;
pub use array::PivcoData;
pub use array::PivcoMetadata;
pub use array::PivcoSlots;
pub use array::pivco_id;
pub use binned::Binned;
pub use binned::BinnedArray;
pub use binned::BinnedArraySlotsExt;
pub use binned::BinnedData;
pub use binned::BinnedMetadata;
pub use binned::BinnedSlots;
pub use binned::DEFAULT_BINNED_BLOCK_SIZE;
pub use binned::binned_id;
pub use binned::estimate_learned_f32_bpv;
pub use binned::estimate_learned_f64_bpv;
pub use pivco::ByteOptions;
pub use pivco::PivcoTreeMode;
pub use pivco::estimate_byte_compressed_bits;
pub use pow2bin::DEFAULT_BLOCK_SHIFT;
pub use pow2bin::EBITS_TABLE;
pub use pow2bin::MAX_BLOCK_SHIFT;
pub use pow2bin::MAX_BLOCK_VALUES;
pub use pow2bin::MAX_SYMS;
pub use pow2bin::MIN_BLOCK_SHIFT;
pub use pow2bin::PivcoOptions;
pub use pow2bin::Pow2Bin;
pub use pow2bin::Pow2BinAlpKernel;
pub use pow2bin::Pow2BinArray;
pub use pow2bin::Pow2BinArrayExt;
pub use pow2bin::Pow2BinData;
pub use pow2bin::Pow2BinFoRKernel;
pub use pow2bin::Pow2BinMetadata;
pub use pow2bin::Pow2BinPlugin;
pub use pow2bin::Pow2BinSlots;
pub use pow2bin::Pow2BinZigZagKernel;
pub use pow2bin::block_header_stride;
pub use pow2bin::estimate_compressed_bits;
pub use pow2bin::pow2_sym_and_ebits;
pub use pow2bin::pow2bin_id;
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
    pow2bin::initialize(session);
    binned::initialize(session);
}

#[cfg(test)]
mod tests;
