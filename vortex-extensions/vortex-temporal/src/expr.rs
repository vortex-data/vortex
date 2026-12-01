// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Expression constructors for temporal functions.
//!
//! These constructors make temporal conversions explicit in expression trees.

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

/// Convert a temporal value to another unit.
///
/// A finer unit scales counts with checked multiplication. A coarser unit applies the requested
/// [`TemporalRounding`]. The input type and unit must support the conversion. A [`Time`] fails if
/// the rounded value reaches midnight; a [`Timestamp`] keeps its time zone; nulls stay null.
///
/// [`Time`]: crate::datetime::Time
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn change_time_unit(
    input: Expression,
    unit: TimeUnit,
    rounding: TemporalRounding,
) -> Expression {
    ChangeTimeUnit.new_expr(ChangeTimeUnitOptions { unit, rounding }, [input])
}

/// Convert a [`Date`] to an unzoned [`Timestamp`] at the start of that day.
///
/// The target unit is explicit. Date values in milliseconds must represent whole days, and a
/// result that does not fit the timestamp storage fails at execution.
///
/// [`Date`]: crate::datetime::Date
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn date_to_timestamp(input: Expression, unit: TimeUnit) -> Expression {
    DateToTimestamp.new_expr(DateToTimestampOptions { unit }, [input])
}

/// Change the time zone of a [`Timestamp`] while keeping its instant.
///
/// The input must have a time zone. Use [`replace_time_zone`] to preserve local clock time instead.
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
/// A date outside the `i32` range fails at execution.
///
/// [`Date`]: crate::datetime::Date
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn timestamp_to_date(input: Expression) -> Expression {
    TimestampToDate.new_expr(EmptyOptions, [input])
}

/// Extract a [`Timestamp`]'s local time of day as a [`Time`] in the same unit.
///
/// [`Time`]: crate::datetime::Time
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn timestamp_to_time(input: Expression) -> Expression {
    TimestampToTime.new_expr(EmptyOptions, [input])
}

/// Reinterpret timestamp wall times in `options.time_zone`, preserving the time unit.
///
/// `ambiguous` is a UTF-8 expression containing `raise`, `earliest`, `latest`, or `null`.
/// Removing the timezone preserves wall time in a timezone-naive timestamp.
pub fn replace_time_zone(
    input: Expression,
    ambiguous: Expression,
    options: ReplaceTimeZoneOptions,
) -> Expression {
    ReplaceTimeZone.new_expr(options, [input, ambiguous])
}

/// Create a bound timezone replacement expression.
///
/// # Panics
///
/// Panics if the input is not a timestamp or the ambiguity expression is not UTF-8.
pub fn bound_replace_time_zone(
    input: BoundExpression,
    ambiguous: BoundExpression,
    options: ReplaceTimeZoneOptions,
) -> BoundExpression {
    ReplaceTimeZone
        .try_new_bound_expr(options, [input, ambiguous])
        .vortex_expect("timezone replacement requires a timestamp and a UTF-8 ambiguity policy")
}
