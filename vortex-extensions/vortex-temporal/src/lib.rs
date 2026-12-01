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
pub mod date_to_timestamp;
pub mod datetime;
pub mod expr;
pub mod replace_time_zone;
pub mod timestamp_to_date;
pub mod timestamp_to_time;

use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::session::ScalarFnSessionExt;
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

    let scalar_fns = session.scalar_fns();
    scalar_fns.register(change_time_unit::ChangeTimeUnit);
    scalar_fns.register(convert_time_zone::ConvertTimeZone);
    scalar_fns.register(date_to_timestamp::DateToTimestamp);
    scalar_fns.register(replace_time_zone::ReplaceTimeZone);
    scalar_fns.register(timestamp_to_date::TimestampToDate);
    scalar_fns.register(timestamp_to_time::TimestampToTime);

    session
        .kernels()
        .register_scalar_fn_supports(change_time_unit::ChangeTimeUnit);
    session
        .kernels()
        .register_scalar_fn_supports(date_to_timestamp::DateToTimestamp);
    session
        .kernels()
        .register_scalar_fn_supports(timestamp_to_time::TimestampToTime);
    session
        .kernels()
        .register_scalar_fn_supports(replace_time_zone::ReplaceTimeZone);
    session
        .kernels()
        .register_scalar_fn_supports(timestamp_to_date::TimestampToDate);
    session
        .kernels()
        .register_scalar_fn_supports(convert_time_zone::ConvertTimeZone);
}

#[cfg(test)]
mod scalar_display_tests;

#[cfg(test)]
mod aggregate_tests;

#[cfg(test)]
mod compare_tests;
