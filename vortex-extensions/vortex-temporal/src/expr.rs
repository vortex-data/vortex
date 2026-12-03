// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Expression constructors for temporal functions.
//!
//! These constructors make temporal unit rescaling, type conversions, and time-zone operations
//! explicit in expression trees instead of routing them through generic `cast`.

use std::sync::Arc;

use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_error::VortexExpect;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;

use crate::change_time_unit::ChangeTimeUnit;
use crate::change_time_unit::ChangeTimeUnitOptions;
use crate::convert_time_zone::ConvertTimeZone;
use crate::convert_time_zone::ConvertTimeZoneOptions;
use crate::date_to_timestamp::DateToTimestamp;
use crate::date_to_timestamp::DateToTimestampOptions;
use crate::datetime::TemporalRounding;
use crate::datetime::TimeUnit;
use crate::replace_time_zone::ReplaceTimeZone;
use crate::replace_time_zone::ReplaceTimeZoneOptions;
use crate::timestamp_to_date::TimestampToDate;
use crate::timestamp_to_time::TimestampToTime;

/// Rescale a temporal value to a different unit while keeping its temporal type.
///
/// A finer unit scales counts with checked multiplication. A coarser unit applies the requested
/// [`TemporalRounding`]. For example, `change_time_unit(ts, TimeUnit::Milliseconds,
/// TemporalRounding::Floor)` converts a `Timestamp(Nanoseconds)` into a
/// `Timestamp(Milliseconds)` in the same time zone. A [`Time`] fails if rounding reaches midnight;
/// use [`date_to_timestamp`] to change a [`Date`] into a [`Timestamp`].
///
/// [`Date`]: crate::datetime::Date
/// [`Time`]: crate::datetime::Time
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn change_time_unit(
    input: Expression,
    unit: TimeUnit,
    rounding: TemporalRounding,
) -> Expression {
    ChangeTimeUnit.new_expr(ChangeTimeUnitOptions { unit, rounding }, [input])
}

/// Convert a [`Date`] to an unzoned [`Timestamp`] at midnight in the requested unit.
///
/// Unlike [`change_time_unit`], this changes the logical type from [`Date`] to [`Timestamp`]. For
/// example, `date_to_timestamp(date, TimeUnit::Milliseconds)` maps `Date(Days)` value `1` to
/// `Timestamp(Milliseconds)` value `86_400_000`. Date values in milliseconds **must** represent
/// whole days, and counts that overflow `i64` fail at execution.
///
/// [`Date`]: crate::datetime::Date
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn date_to_timestamp(input: Expression, unit: TimeUnit) -> Expression {
    DateToTimestamp.new_expr(DateToTimestampOptions { unit }, [input])
}

/// Change the time zone of a zoned [`Timestamp`] while keeping its instant unchanged.
///
/// For example, `convert_time_zone(ts, "America/New_York")` re-tags a `UTC` timestamp to New York
/// without changing its stored count. The input **must** have a time zone; use
/// [`replace_time_zone`] to keep local wall-clock time instead.
///
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn convert_time_zone(input: Expression, time_zone: impl Into<Arc<str>>) -> Expression {
    ConvertTimeZone.new_expr(
        ConvertTimeZoneOptions {
            time_zone: time_zone.into(),
        },
        [input],
    )
}

/// Extract a [`Timestamp`]'s local calendar date as a [`Date`] in days.
///
/// For example, `timestamp_to_date(ts)` maps `1970-01-01T00:00:00Z` in `America/New_York` to
/// `1969-12-31` (`-1` day). A date outside the `i32` range fails at execution.
///
/// [`Date`]: crate::datetime::Date
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn timestamp_to_date(input: Expression) -> Expression {
    TimestampToDate.new_expr(EmptyOptions, [input])
}

/// Extract a [`Timestamp`]'s local time of day as a [`Time`] in the same unit.
///
/// For example, `timestamp_to_time(ts)` maps `1970-01-01T00:00:00Z` in `America/New_York` to
/// `19:00:00` (`68_400` seconds).
///
/// [`Time`]: crate::datetime::Time
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn timestamp_to_time(input: Expression) -> Expression {
    TimestampToTime.new_expr(EmptyOptions, [input])
}

/// Reinterpret a [`Timestamp`]'s local wall-clock time in `options.time_zone`, keeping its unit.
///
/// `ambiguous` is a UTF-8 expression containing `raise`, `earliest`, `latest`, or `null`. For
/// example, `replace_time_zone(naive_ts, lit("raise"), opts)` attaches a zone so `09:00` stays
/// `09:00` in the target zone; passing `time_zone: None` strips the zone while keeping wall time.
///
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn replace_time_zone(
    input: Expression,
    ambiguous: Expression,
    options: ReplaceTimeZoneOptions,
) -> Expression {
    ReplaceTimeZone.new_expr(options, [input, ambiguous])
}

/// Create a bound [`replace_time_zone`] expression.
///
/// # Panics
///
/// Panics if `input` is not a timestamp or `ambiguous` is not UTF-8.
pub fn bound_replace_time_zone(
    input: BoundExpression,
    ambiguous: BoundExpression,
    options: ReplaceTimeZoneOptions,
) -> BoundExpression {
    ReplaceTimeZone
        .try_new_bound_expr(options, [input, ambiguous])
        .vortex_expect("timezone replacement requires a timestamp and a UTF-8 ambiguity policy")
}
