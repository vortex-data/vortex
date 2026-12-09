// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Element-aligned LZ77 encoding (`vortex.elem_lz`) with homomorphic predicate pushdown.
//!
//! Operates in element units over any fixed-width primitive `DType` (`u8..u64`, `i8..i64`,
//! `f16`/`f32`/`f64`, plus `Validity`), producing:
//! - A non-nullable `literals: ArrayRef` child that can be recursively compressed by Vortex
//!   BtrBlocks into `PivcoArray`, `PivcoBytesArray`, `FoRArray`, `BitPackedArray`, etc.
//! - Compact sequence buffers (`tokens`, `extra_ll`, `extra_ml`, 2-bit `off_kinds`, `off_bytes`).
//!
//! Because element-aligned LZ77 matches raw element bits, any scalar predicate (`==`, `!=`, `<`,
//! `<=`, `>`, `>=`) can be pushed down to the `literals` child, short-circuited in `O(1)` when
//! all-true or all-false, or replayed directly onto the `0/1` `BoolArray` bitmap.

mod array;
mod codec;
mod compute;
mod plugin;

pub use array::ElemLZ;
pub use array::ElemLZArray;
pub use array::ElemLZArrayExt;
pub use array::ElemLZArraySlotsExt;
pub use array::ElemLZData;
pub use array::ElemLZMetadata;
pub use array::ElemLZSlots;
pub use array::elem_lz_id;
pub use codec::CompressedSequences;
pub use codec::MAX_OFFSET;
pub use codec::MIN_MATCH;
pub use codec::ProbeStats;
pub use codec::SequenceBuffers;
pub use codec::compress_elem_lz;
pub use codec::decompress_elem_lz_into;
pub use codec::probe_elem_lz_fast;
pub use codec::replay_elem_lz_bits;
pub use plugin::ElemLZPlugin;
use vortex_array::arrays::Slice;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable as _;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::ArraySessionExt;
use vortex_session::VortexSession;

/// Registers the `vortex.elem_lz` encoding plugin, slice reducer, and homomorphic compare kernel.
pub fn initialize(session: &VortexSession) {
    session.arrays().register(ElemLZPlugin);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, ElemLZ, const { &SliceReduceAdaptor(ElemLZ) });
    kernels.register_execute_parent_kernel(Compare.id(), ElemLZ, CompareExecuteAdaptor(ElemLZ));
}

#[cfg(test)]
mod tests;
