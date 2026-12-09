// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Block-reset `Pow2-Bin + PIVCO` wavelet-tree integer encoding (`vortex.pivco`).
//!
//! Combines `Pow2-Bin + Raw-Bits` outer value decomposition (`150` bounded symbols + parallel `u64`
//! `raw_bits` stream) with Marcin Żukowski's bottom-up SIMD wavelet-tree symbol codec (`PH` raw
//! bitmaps + `PHA` skewed-bitmap compression + equal-depth flat-subtree SIMD unpack) and optional
//! `OrderPreserving` alphabet trees for direct `<` / `<=` / `>` / `>=` bitmap predicate pushdown.
//!
//! # Attribution
//!
//! The bottom-up SIMD wavelet-tree codec, `SABD` two-table merge, and equal-depth flat-subtree
//! design are based on Marcin Żukowski's Apache-2.0 licensed [`pivco-huffman`] implementation
//! (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright Marcin Żukowski) and accompanying
//! paper, Marcin Żukowski, *"PivCo-Huffman"* (`arXiv:2606.05765`, v1.0, 2026-06-04).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

mod array;
mod compute;
mod plugin;

pub use array::Pivco;
pub use array::PivcoArray;
pub use array::PivcoArrayExt;
pub use array::PivcoArraySlotsExt;
pub use array::PivcoData;
pub use array::PivcoMetadata;
pub use array::PivcoSlots;
pub use array::pivco_id;
pub use pivco::DEFAULT_BLOCK_SHIFT;
pub use pivco::EBITS_TABLE;
pub use pivco::MAX_BLOCK_SHIFT;
pub use pivco::MAX_BLOCK_VALUES;
pub use pivco::MAX_SYMS;
pub use pivco::MIN_BLOCK_SHIFT;
pub use pivco::PivcoOptions;
pub use pivco::PivcoTreeMode;
pub use pivco::block_header_stride;
pub use pivco::pow2_sym_and_ebits;
pub use plugin::PivcoPlugin;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

/// Estimates total compressed payload bits for `total_valid` elements with `Pow2-Bin` symbol
/// histogram `counts` encoded at `block_len`.
pub fn estimate_compressed_bits(
    counts: &[u64; MAX_SYMS],
    total_valid: usize,
    block_len: usize,
    opts: PivcoOptions,
) -> VortexResult<(usize, bool)> {
    pivco::estimate_compressed_bits(counts, total_valid, block_len, opts)
        .map_err(|e| vortex_err!("{e}"))
}
use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable as _;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::ArraySessionExt;
use vortex_fastlanes::FoR;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;

use crate::compute::PivcoFoRKernel;
use crate::compute::PivcoZigZagKernel;

/// Register the `vortex.pivco` encoding plugin, parent-reduce rules, and parent-execute kernels.
pub fn initialize(session: &VortexSession) {
    session.arrays().register(PivcoPlugin);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Pivco, const { &SliceReduceAdaptor(Pivco) });
    kernels.register_execute_parent_kernel(Filter.id(), Pivco, FilterExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(Dict.id(), Pivco, TakeExecuteAdaptor(Pivco));
    kernels.register_execute_parent_kernel(ZigZag.id(), Pivco, PivcoZigZagKernel);
    kernels.register_execute_parent_kernel(FoR.id(), Pivco, PivcoFoRKernel);
    kernels.register_execute_parent_kernel(Compare.id(), Pivco, CompareExecuteAdaptor(Pivco));
}

#[cfg(test)]
mod tests;
