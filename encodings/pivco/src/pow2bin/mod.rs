// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pow2-Bin + PIVCO wavelet-tree integer encoding (`vortex.pow2bin`) for wide integer columns.

mod array;
mod compute;
mod plugin;
#[cfg(test)]
mod tests;

pub use array::Pow2Bin;
pub use array::Pow2BinArray;
pub use array::Pow2BinArrayExt;
pub use array::Pow2BinData;
pub use array::Pow2BinMetadata;
pub use array::Pow2BinSlots;
pub use array::pow2bin_id;
pub use compute::Pow2BinAlpKernel;
pub use compute::Pow2BinFoRKernel;
pub use compute::Pow2BinZigZagKernel;
pub use pivco::DEFAULT_BLOCK_SHIFT;
pub use pivco::EBITS_TABLE;
pub use pivco::MAX_BLOCK_SHIFT;
pub use pivco::MAX_BLOCK_VALUES;
pub use pivco::MAX_SYMS;
pub use pivco::MIN_BLOCK_SHIFT;
pub use pivco::PivcoOptions;
pub use pivco::block_header_stride;
pub use pivco::pow2_sym_and_ebits;
pub use plugin::Pow2BinPlugin;
use vortex_alp::ALP;
use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable as _;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::ArraySessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_fastlanes::FoR;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenExecuteAdaptor;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;

/// Estimates total compressed payload bits for `counts` under `opts`.
pub fn estimate_compressed_bits(
    counts: &[u64; MAX_SYMS],
    total_valid: usize,
    block_len: usize,
    opts: PivcoOptions,
) -> VortexResult<(usize, bool)> {
    pivco::estimate_compressed_bits(counts, total_valid, block_len, opts)
        .map_err(|e| vortex_err!("{e}"))
}

/// Register the `vortex.pow2bin` encoding plugin, parent-reduce rules, and parent-execute kernels.
pub(crate) fn initialize(session: &VortexSession) {
    session.arrays().register(Pow2BinPlugin);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Pow2Bin, const { &SliceReduceAdaptor(Pow2Bin) });
    kernels.register_reduce_parent_rule(Cast, Pow2Bin, const { &CastReduceAdaptor(Pow2Bin) });
    kernels.register_execute_parent_kernel(Cast.id(), Pow2Bin, CastExecuteAdaptor(Pow2Bin));
    kernels.register_execute_parent_kernel(Filter.id(), Pow2Bin, FilterExecuteAdaptor(Pow2Bin));
    kernels.register_execute_parent_kernel(Dict.id(), Pow2Bin, TakeExecuteAdaptor(Pow2Bin));
    kernels.register_execute_parent_kernel(ZigZag.id(), Pow2Bin, Pow2BinZigZagKernel);
    kernels.register_execute_parent_kernel(FoR.id(), Pow2Bin, Pow2BinFoRKernel);
    kernels.register_execute_parent_kernel(ALP.id(), Pow2Bin, Pow2BinAlpKernel);
    kernels.register_execute_parent_kernel(Compare.id(), Pow2Bin, CompareExecuteAdaptor(Pow2Bin));
    kernels.register_execute_parent_kernel(Between.id(), Pow2Bin, BetweenExecuteAdaptor(Pow2Bin));
}
