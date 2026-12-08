// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The built-in aggregate functions, built on the `vortex_array::aggregate_fn` framework.

use vortex_array::VTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::fns::is_constant;
use vortex_array::aggregate_fn::fns::is_sorted;
use vortex_array::aggregate_fn::fns::max;
use vortex_array::aggregate_fn::fns::min;
use vortex_array::aggregate_fn::fns::min_max;
use vortex_array::aggregate_fn::fns::sum;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::Widen;
use vortex_session::VortexSession;

pub mod all_nan;
pub mod all_non_nan;
pub mod all_non_null;
pub mod all_null;
pub mod combined;
pub mod count;
pub mod first;
pub mod last;
pub mod mean;
mod widen;

#[cfg(test)]
mod tests;

/// Register this crate's aggregate functions and kernels with the given session.
pub fn initialize(session: &VortexSession) {
    let aggregate_fns = session.aggregate_fns();

    aggregate_fns.register(all_non_nan::AllNonNan);
    aggregate_fns.register(all_non_null::AllNonNull);
    aggregate_fns.register(all_nan::AllNan);
    aggregate_fns.register(all_null::AllNull);
    aggregate_fns.register(count::Count);
    aggregate_fns.register(first::First);
    aggregate_fns.register(last::Last);
    aggregate_fns.register(mean::Mean::combined());

    for aggregate_fn in [
        min_max::MinMax.id(),
        min::Min.id(),
        max::Max.id(),
        is_constant::IsConstant.id(),
        is_sorted::IsSorted.id(),
        sum::Sum.id(),
    ] {
        aggregate_fns.register_aggregate_kernel(
            Widen.id(),
            Some(aggregate_fn),
            &widen::WidenArrayAggregate,
        );
    }

    aggregate_fns.register_grouped_kernel(count::Count.id(), &count::CountGroupedKernel);
}
