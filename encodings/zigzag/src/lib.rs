// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub use array::*;
pub use compress::*;
use vortex_aggregates::sum::Sum;
use vortex_array::VTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

mod array;
mod compress;
mod compute;
mod kernel;
mod rules;
mod slice;

/// Initialize zigzag encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(ZigZag, ZigZag);
    session.aggregate_fns().register_aggregate_kernel(
        ZigZag.id(),
        Some(Sum.id()),
        &compute::sum::ZigZagSumKernel,
    );
    kernel::initialize(session);
    rules::register_parent_rules(session);
}
