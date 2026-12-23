// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;

use jiff::Span;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

/// Time units for temporal data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum TimeUnit {
    /// Nanoseconds
    Nanoseconds = 0,
    /// Microseconds
    Microseconds = 1,
    /// Milliseconds
    Milliseconds = 2,
    /// Seconds
    Seconds = 3,
    /// Days
    Days = 4,
}

impl From<TimeUnit> for u8 {
    fn from(unit: TimeUnit) -> Self {
        unit as u8
    }
}

impl TryFrom<u8> for TimeUnit {
    type Error = VortexError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(TimeUnit::Nanoseconds),
            1 => Ok(TimeUnit::Microseconds),
            2 => Ok(TimeUnit::Milliseconds),
            3 => Ok(TimeUnit::Seconds),
            4 => Ok(TimeUnit::Days),
            _ => vortex_bail!("invalid time unit: {value}u8"),
        }
    }
}

impl TimeUnit {
    /// Convert to a Jiff span.
    pub fn to_jiff_span(&self, v: i64) -> VortexResult<Span> {
        Ok(match self {
            TimeUnit::Nanoseconds => Span::new().try_nanoseconds(v)?,
            TimeUnit::Microseconds => Span::new().try_microseconds(v)?,
            TimeUnit::Milliseconds => Span::new().try_milliseconds(v)?,
            TimeUnit::Seconds => Span::new().try_seconds(v)?,
            TimeUnit::Days => Span::new().try_days(v)?,
        })
    }

    /// Return the length of one unit in nanoseconds.
    ///
    /// A day is always 86,400 seconds, as in Arrow, so no unit accounts for leap seconds.
    pub const fn nanos_per_unit(self) -> i64 {
        match self {
            TimeUnit::Nanoseconds => 1,
            TimeUnit::Microseconds => 1_000,
            TimeUnit::Milliseconds => 1_000_000,
            TimeUnit::Seconds => 1_000_000_000,
            TimeUnit::Days => 86_400_000_000_000,
        }
    }

    /// Return the number of units in one day.
    pub const fn units_per_day(self) -> i64 {
        TimeUnit::Days.nanos_per_unit() / self.nanos_per_unit()
    }
}

impl Display for TimeUnit {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Nanoseconds => write!(f, "ns"),
            Self::Microseconds => write!(f, "µs"),
            Self::Milliseconds => write!(f, "ms"),
            Self::Seconds => write!(f, "s"),
            Self::Days => write!(f, "days"),
        }
    }
}
