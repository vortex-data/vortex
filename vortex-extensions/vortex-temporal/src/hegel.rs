// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reusable Hegel property-test generators for temporal dtypes and values.
//!
//! Downstream crates can enable `vortex-temporal`'s `_test-harness-hegel` feature in
//! `[dev-dependencies]` to draw temporal dtypes, time zones, and nullable value vectors.

use std::fmt::Debug;
use std::sync::Arc;

use hegel::Generator;
use hegel::PrintableGenerator;
use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;

use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;

const SUB_DAY_UNITS: [TimeUnit; 4] = [
    TimeUnit::Nanoseconds,
    TimeUnit::Microseconds,
    TimeUnit::Milliseconds,
    TimeUnit::Seconds,
];

const DATE_UNITS: [TimeUnit; 2] = [TimeUnit::Days, TimeUnit::Milliseconds];

const TIME_ZONES: [&str; 3] = ["UTC", "America/New_York", "Asia/Tokyo"];

/// Generates a supported IANA time zone name for temporal property tests.
#[hegel::composite]
pub fn time_zones(tc: &TestCase) -> &'static str {
    tc.draw(gs::sampled_from(TIME_ZONES.as_slice()))
}

/// Generates a sub-day [`TimeUnit`] (`ns`, `us`, `ms`, or `s`).
#[hegel::composite]
pub fn sub_day_time_units(tc: &TestCase) -> TimeUnit {
    tc.draw(gs::sampled_from(SUB_DAY_UNITS.as_slice()))
}

/// Generates a [`Date`] extension dtype.
#[hegel::composite]
pub fn date_dtypes(tc: &TestCase) -> ExtDType<Date> {
    let unit = tc.draw(gs::sampled_from(DATE_UNITS.as_slice()));
    let nullability = tc.draw(gs::default::<Nullability>());
    Date::new(unit, nullability)
}

/// Generates a [`Duration`] extension dtype.
#[hegel::composite]
pub fn duration_dtypes(tc: &TestCase) -> ExtDType<Duration> {
    let unit = tc.draw(sub_day_time_units());
    let nullability = tc.draw(gs::default::<Nullability>());
    Duration::new(unit, nullability)
}

/// Generates a [`Time`] extension dtype.
#[hegel::composite]
pub fn time_dtypes(tc: &TestCase) -> ExtDType<Time> {
    let unit = tc.draw(sub_day_time_units());
    let nullability = tc.draw(gs::default::<Nullability>());
    Time::new(unit, nullability)
}

/// Generates a [`Timestamp`] extension dtype, with or without a time zone.
#[hegel::composite]
pub fn timestamp_dtypes(tc: &TestCase) -> ExtDType<Timestamp> {
    let unit = tc.draw(sub_day_time_units());
    let time_zone = tc.draw(gs::optional(time_zones())).map(Arc::from);
    let nullability = tc.draw(gs::default::<Nullability>());
    Timestamp::new_with_tz(unit, time_zone, nullability)
}

/// Generates any registered temporal [`DType`] from the individual extension dtype generators.
#[hegel::composite]
pub fn temporal_dtypes(tc: &TestCase) -> DType {
    tc.draw(gs::one_of([
        date_dtypes().map(|d| DType::Extension(d.erased())).boxed(),
        duration_dtypes()
            .map(|d| DType::Extension(d.erased()))
            .boxed(),
        time_dtypes().map(|d| DType::Extension(d.erased())).boxed(),
        timestamp_dtypes()
            .map(|d| DType::Extension(d.erased()))
            .boxed(),
    ]))
}

/// Generates a `(values, nullability)` pair where `None` elements appear only when nullable.
#[hegel::composite]
pub fn nullable_values<T, G, F>(
    tc: &TestCase,
    element: F,
    max_size: usize,
) -> (Vec<Option<T>>, Nullability)
where
    T: Debug + Send + Sync + 'static,
    G: PrintableGenerator<T> + Send + Sync + 'static,
    F: Fn() -> G + Send + Sync + 'static,
{
    let nullability = tc.draw(gs::default::<Nullability>());
    let values = match nullability {
        Nullability::NonNullable => tc
            .draw(gs::vecs(element()).max_size(max_size))
            .into_iter()
            .map(Some)
            .collect(),
        Nullability::Nullable => tc.draw(gs::vecs(gs::optional(element())).max_size(max_size)),
    };
    (values, nullability)
}
