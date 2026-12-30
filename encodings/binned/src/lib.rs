// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Numeric encoding with a non-nullable byte child for bin IDs and four interleaved
//! streams of residual bits. Integers can use implicit power-of-two bins or learned
//! bins. Floats use learned bins over an order-preserving integer representation.

mod array;
mod block;
mod compress;
mod compute;
mod decompress;
mod estimate;
mod ops;

pub use array::BinTable;
pub use array::Binned;
pub use array::BinnedArray;
pub use array::BinnedArraySlotsExt;
pub use array::BinnedData;
pub use array::BinnedMetadata;
pub use array::BinnedSlots;
pub use array::binned_id;
pub use binned::BinnedIntStrategy;
pub use estimate::IntBinnedEstimate;
pub use estimate::estimate_int_binned_bpv;
pub use estimate::estimate_learned_f32_bpv;
pub use estimate::estimate_learned_f64_bpv;
use vortex_array::ArrayVTable as _;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt as _;
use vortex_array::scalar_fn::ScalarFnVTable as _;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::session::SessionRegisterExt as _;

/// Default rows per block for new Binned arrays. Readers use the stored size.
/// Align the residuals with the Pivco ID blocks for streaming decode.
pub const DEFAULT_BINNED_BLOCK_SIZE: usize = vortex_pivco::DEFAULT_BLOCK_SIZE;

/// Registers the `vortex.binned` encoding plugin, slice rule, and filter/take/compare kernels.
/// Register the Pivco child encoding separately with `vortex_pivco::initialize`.
pub fn initialize(session: &vortex_session::VortexSession) {
    session.register_array(Binned, Binned);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Binned, const { &SliceReduceAdaptor(Binned) });
    kernels.register_execute_parent_kernel(Filter.id(), Binned, FilterExecuteAdaptor(Binned));
    kernels.register_execute_parent_kernel(Dict.id(), Binned, TakeExecuteAdaptor(Binned));
    kernels.register_execute_parent_kernel(Compare.id(), Binned, CompareExecuteAdaptor(Binned));
}

#[cfg(test)]
fn test_session() -> vortex_session::VortexSession {
    let session = vortex_session::VortexSession::empty();
    vortex_pivco::initialize(&session);
    initialize(&session);
    session
}
