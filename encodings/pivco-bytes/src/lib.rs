// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman wavelet-tree byte encodings for `u8` columns (`vortex.pivco_bytes`) and for the
//! bytes of `Utf8` and `Binary` columns (`vortex.pivco_string`).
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
//! [`PivcoStringArray`] stores the bytes of `Utf8` and `Binary` rows back to back in a
//! [`PivcoBytesArray`] child and the row boundaries in an integer `offsets` child. Point reads and
//! sparse filters and takes decode only the blocks their rows span, `==` and `!=` against a
//! constant decode only the rows of its length, and byte length reads the offsets alone.
//!
//! [`PivcoTokens`] codes `u16` columns with more than 256 distinct values, such as substring
//! dictionary token codes: the high bytes and the low bytes are each one [`PivcoBytesArray`]
//! child in row order, so slices, filters, takes and comparisons move to the children.
//!
//! [`PivcoFsst`] keeps FSST's symbol table and codes FSST's one-byte codes with a
//! [`PivcoBytesArray`] child, which removes most of the order-0 redundancy FSST leaves.
//!
//! All four encodings are members of the `unstable` edition: their wire formats may change. Register
//! them with [`initialize`]:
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
mod fsst;
mod plugin;
mod string;
mod tokens;

pub use array::DEFAULT_BLOCK_SIZE;
pub use array::PivcoBytes;
pub use array::PivcoBytesArray;
pub use array::PivcoBytesArrayExt;
pub use array::PivcoBytesData;
pub use array::PivcoBytesMetadata;
pub use array::PivcoBytesSlots;
pub use array::pivco_bytes_id;
pub use fsst::PivcoFsst;
pub use fsst::PivcoFsstArray;
pub use fsst::PivcoFsstArrayExt;
pub use fsst::PivcoFsstData;
pub use fsst::PivcoFsstMetadata;
pub use fsst::PivcoFsstParts;
pub use fsst::pivco_fsst_id;
pub use pivco::ByteOptions;
pub use pivco::PivcoTreeMode;
pub use pivco::estimate_byte_compressed_bits;
pub use string::PivcoString;
pub use string::PivcoStringArray;
pub use string::PivcoStringArrayExt;
pub use string::PivcoStringArraySlotsExt;
pub use string::PivcoStringData;
pub use string::PivcoStringMetadata;
pub use string::PivcoStringSlots;
pub use string::pivco_string_id;
pub use tokens::PivcoTokens;
pub use tokens::PivcoTokensArray;
pub use tokens::PivcoTokensArrayExt;
pub use tokens::PivcoTokensData;
pub use tokens::PivcoTokensMetadata;
pub use tokens::PivcoTokensParts;
pub use tokens::pivco_tokens_id;
use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::dict::TakeReduceAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::filter::FilterReduceAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::SessionRegisterExt;
use vortex_functions::byte_length::ByteLength;
use vortex_functions::byte_length::ByteLengthExecuteAdaptor;
use vortex_functions::like::Like;
use vortex_functions::like::LikeExecuteAdaptor;
use vortex_session::VortexSession;

/// Registers the `vortex.pivco_bytes`, `vortex.pivco_string`, `vortex.pivco_tokens` and
/// `vortex.pivco_fsst` encodings, their slice, cast, filter and take rules and their filter,
/// take, compare, `LIKE` and byte length kernels with the session.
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

    session.register_array(PivcoString, PivcoString);
    kernels.register_reduce_parent_rule(
        Slice,
        PivcoString,
        const { &SliceReduceAdaptor(PivcoString) },
    );
    kernels.register_reduce_parent_rule(
        Cast,
        PivcoString,
        const { &CastReduceAdaptor(PivcoString) },
    );
    kernels.register_execute_parent_kernel(
        Filter.id(),
        PivcoString,
        FilterExecuteAdaptor(PivcoString),
    );
    kernels.register_execute_parent_kernel(Dict.id(), PivcoString, TakeExecuteAdaptor(PivcoString));
    kernels.register_execute_parent_kernel(
        Compare.id(),
        PivcoString,
        CompareExecuteAdaptor(PivcoString),
    );
    kernels.register_execute_parent_kernel(
        ByteLength.id(),
        PivcoString,
        ByteLengthExecuteAdaptor(PivcoString),
    );

    session.register_array(PivcoTokens, PivcoTokens);
    kernels.register_reduce_parent_rule(
        Slice,
        PivcoTokens,
        const { &SliceReduceAdaptor(PivcoTokens) },
    );
    kernels.register_reduce_parent_rule(
        Filter,
        PivcoTokens,
        const { &FilterReduceAdaptor(PivcoTokens) },
    );
    kernels.register_reduce_parent_rule(
        Dict,
        PivcoTokens,
        const { &TakeReduceAdaptor(PivcoTokens) },
    );
    kernels.register_execute_parent_kernel(
        Compare.id(),
        PivcoTokens,
        CompareExecuteAdaptor(PivcoTokens),
    );

    session.register_array(PivcoFsst, PivcoFsst);
    kernels.register_reduce_parent_rule(Slice, PivcoFsst, const { &SliceReduceAdaptor(PivcoFsst) });
    kernels.register_reduce_parent_rule(Cast, PivcoFsst, const { &CastReduceAdaptor(PivcoFsst) });
    kernels.register_execute_parent_kernel(Dict.id(), PivcoFsst, TakeExecuteAdaptor(PivcoFsst));
    kernels.register_execute_parent_kernel(Filter.id(), PivcoFsst, FilterExecuteAdaptor(PivcoFsst));
    kernels.register_execute_parent_kernel(
        Compare.id(),
        PivcoFsst,
        CompareExecuteAdaptor(PivcoFsst),
    );
    kernels.register_execute_parent_kernel(Like.id(), PivcoFsst, LikeExecuteAdaptor(PivcoFsst));
}

#[cfg(test)]
mod tests;
