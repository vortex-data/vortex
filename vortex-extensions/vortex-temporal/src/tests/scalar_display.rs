// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Display formatting tests for temporal extension scalars.
//!
//! These checks cover null formatting and calendar or zoned rendering through `Scalar`.

use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;

use crate::datetime::Date;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;

const MINUTES: i32 = 60;
const HOURS: i32 = 60 * MINUTES;
const DAYS: i32 = 24 * HOURS;

#[test]
fn display_time() {
    let dtype = DType::Extension(Time::new(TimeUnit::Seconds, Nullable).erased());
    assert_eq!(format!("{}", Scalar::null(dtype.clone())), "null");
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(
                dtype,
                Some(ScalarValue::Primitive(PValue::I32(3 * MINUTES + 25)))
            )
            .unwrap()
        ),
        "00:03:25"
    );
}

#[test]
fn display_date() {
    let dtype = DType::Extension(Date::new(TimeUnit::Days, Nullable).erased());
    assert_eq!(format!("{}", Scalar::null(dtype.clone())), "null");
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(dtype.clone(), Some(ScalarValue::Primitive(PValue::I32(25)))).unwrap()
        ),
        "1970-01-26"
    );
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(
                dtype.clone(),
                Some(ScalarValue::Primitive(PValue::I32(365)))
            )
            .unwrap()
        ),
        "1971-01-01"
    );
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(dtype, Some(ScalarValue::Primitive(PValue::I32(365 * 4)))).unwrap()
        ),
        "1973-12-31"
    );
}

#[test]
fn display_local_timestamp() {
    let dtype = DType::Extension(Timestamp::new(TimeUnit::Seconds, Nullable).erased());
    assert_eq!(format!("{}", Scalar::null(dtype.clone())), "null");
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(
                dtype,
                Some(ScalarValue::Primitive(PValue::I64(
                    (3 * DAYS + 2 * HOURS + 5 * MINUTES + 10) as i64
                )))
            )
            .unwrap()
        ),
        "1970-01-04T02:05:10Z"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn display_zoned_timestamp() {
    let dtype = DType::Extension(
        Timestamp::new_with_tz(TimeUnit::Seconds, Some("Pacific/Guam".into()), Nullable).erased(),
    );
    assert_eq!(format!("{}", Scalar::null(dtype.clone())), "null");
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(dtype.clone(), Some(ScalarValue::Primitive(PValue::I64(0)))).unwrap()
        ),
        "1970-01-01T10:00:00+10:00[Pacific/Guam]"
    );
    assert_eq!(
        format!(
            "{}",
            Scalar::try_new(
                dtype,
                Some(ScalarValue::Primitive(PValue::I64(
                    (3 * DAYS + 2 * HOURS + 5 * MINUTES + 10) as i64
                )))
            )
            .unwrap()
        ),
        "1970-01-04T12:05:10+10:00[Pacific/Guam]"
    );
}
