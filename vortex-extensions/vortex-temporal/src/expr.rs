// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Expression constructors for temporal functions.
//!
//! These constructors make temporal conversions explicit in expression trees.

use std::sync::Arc;

use vortex_array::scalar_fn::EmptyOptions;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::lit;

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

/// Change the time zone of a [`Timestamp`] while preserving its local clock time.
///
/// [`Timestamp`]: crate::datetime::Timestamp
pub fn replace_time_zone(input: Expression, time_zone: Option<impl Into<Arc<str>>>) -> Expression {
    ReplaceTimeZone.new_expr(
        ReplaceTimeZoneOptions {
            time_zone: time_zone.map(Into::into),
            null_on_non_existent: false,
        },
        [input, lit("raise")],
    )
}
