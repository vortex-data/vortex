// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Temporal extension types and operations for Vortex.
//!
//! This crate owns the temporal dtype metadata and the explicit operations that interpret or
//! convert temporal values. Call [`initialize`] on sessions that use temporal dtypes or functions.
//! Temporal conversions use named operations rather than generic `cast`. Previously serialized
//! expression protobufs containing generic temporal casts can deserialize but fail when bound;
//! frozen file-format compatibility does not extend to expression blobs.

pub mod arrays;
pub mod change_time_unit;
pub mod convert_time_zone;
pub mod date_at_time;
pub mod datetime;
pub mod expr;
pub mod replace_time_zone;
pub mod timestamp_to_date;
pub mod timestamp_to_time;

use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::Extension;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::session::SessionRegisterExt;
use vortex_expr::stats::StatsSessionExt;
use vortex_session::VortexSession;

use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::Time;
use crate::datetime::Timestamp;

/// Register temporal dtypes, functions, and storage-ordered aggregates with a session.
pub fn initialize(session: &VortexSession) {
    let dtypes = session.dtypes();
    dtypes.register(Date);
    dtypes.register(Duration);
    dtypes.register(Time);
    dtypes.register(Timestamp);

    let aggregates = session.aggregate_fns();
    aggregates.register_storage_ordered(Date);
    aggregates.register_storage_ordered(Duration);
    aggregates.register_storage_ordered(Time);
    aggregates.register_storage_ordered(Timestamp);

    session.register_scalar_fn(change_time_unit::ChangeTimeUnit);
    session.register_scalar_fn(convert_time_zone::ConvertTimeZone);
    session.register_scalar_fn(date_at_time::DateAtTime);
    session.register_scalar_fn(replace_time_zone::ReplaceTimeZone);
    session.register_scalar_fn(timestamp_to_date::TimestampToDate);
    session.register_scalar_fn(timestamp_to_time::TimestampToTime);

    session.kernels().register_reduce_parent_rule(
        convert_time_zone::ConvertTimeZone,
        Extension,
        const { &convert_time_zone::ExtensionConvertTimeZoneRule },
    );

    session
        .stats()
        .register_stat_derivation(convert_time_zone::ConvertTimeZoneStatDerivation);
}

#[cfg(any(test, feature = "_test-harness-hegel"))]
pub mod hegel;
#[cfg(test)]
mod tests;
