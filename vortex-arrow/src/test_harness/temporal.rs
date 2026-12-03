// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Temporal transport against independently mapped Arrow types.
//!
//! Source values stay inside native date and time ranges because logical array equality decodes
//! temporal scalars. Numeric storage generation remains free to exercise the full primitive range.

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Int32Array;
    use arrow_array::Int64Array;
    use arrow_buffer::NullBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::TimeUnit as ArrowTimeUnit;
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::generate::validities;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_temporal::datetime::Date;
    use vortex_temporal::datetime::Duration;
    use vortex_temporal::datetime::Time;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;

    use crate::ArrowSessionExt;
    use crate::test_harness::StorageCase;
    use crate::test_harness::check_arrow;
    use crate::test_harness::check_generated;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session
    });

    #[derive(Clone, Copy, Debug)]
    enum TemporalKind {
        Date,
        Duration,
        Time,
        Timestamp,
    }

    #[track_caller]
    fn check_temporal_round_trip(tc: &TestCase) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let len = tc.draw(gs::integers::<usize>().max_value(32));
        let nullability = tc.draw(gs::booleans()).into();
        let date_unit = tc.draw(gs::sampled_from(&[TimeUnit::Days, TimeUnit::Milliseconds]));
        let time_unit = tc.draw(gs::sampled_from(&[
            TimeUnit::Seconds,
            TimeUnit::Milliseconds,
            TimeUnit::Microseconds,
            TimeUnit::Nanoseconds,
        ]));
        let timezone = tc.draw(gs::sampled_from(&[
            None,
            Some("UTC"),
            Some("America/New_York"),
            Some("+05:30"),
        ]));
        let kind = tc.draw(gs::sampled_from(&[
            TemporalKind::Date,
            TemporalKind::Duration,
            TemporalKind::Time,
            TemporalKind::Timestamp,
        ]));
        let dtype = match kind {
            TemporalKind::Date => Date::try_new(date_unit, nullability)?.erased(),
            TemporalKind::Duration => Duration::try_new(time_unit, nullability)?.erased(),
            TemporalKind::Time => Time::try_new(time_unit, nullability)?.erased(),
            TemporalKind::Timestamp => {
                Timestamp::try_new_with_tz(time_unit, timezone.map(Into::into), nullability)?
                    .erased()
            }
        };
        let (unit, units_per_second) = match time_unit {
            TimeUnit::Seconds => (ArrowTimeUnit::Second, 1i64),
            TimeUnit::Milliseconds => (ArrowTimeUnit::Millisecond, 1_000),
            TimeUnit::Microseconds => (ArrowTimeUnit::Microsecond, 1_000_000),
            TimeUnit::Nanoseconds => (ArrowTimeUnit::Nanosecond, 1_000_000_000),
            TimeUnit::Days => unreachable!("time units exclude days"),
        };
        let arrow_dtype = match kind {
            TemporalKind::Date => {
                if date_unit == TimeUnit::Days {
                    DataType::Date32
                } else {
                    DataType::Date64
                }
            }
            TemporalKind::Duration => DataType::Duration(unit),
            TemporalKind::Time => {
                if matches!(time_unit, TimeUnit::Seconds | TimeUnit::Milliseconds) {
                    DataType::Time32(unit)
                } else {
                    DataType::Time64(unit)
                }
            }
            TemporalKind::Timestamp => DataType::Timestamp(unit, timezone.map(Into::into)),
        };

        // Dates stay within the native calendar's supported years around the Unix epoch.
        // Fifty years of timestamps fit i64 even in nanoseconds; time values cover one day.
        let (min, max) = match kind {
            TemporalKind::Date => {
                let day = if date_unit == TimeUnit::Days {
                    1
                } else {
                    86_400_000i64
                };
                (-365 * 7_000 * day, 365 * 7_000 * day)
            }
            TemporalKind::Duration => (i64::MIN, i64::MAX),
            TemporalKind::Time => (0, 86_400 * units_per_second - 1),
            TemporalKind::Timestamp => (
                -365 * 50 * 86_400 * units_per_second,
                365 * 50 * 86_400 * units_per_second,
            ),
        };
        let validity = tc.draw(validities(dtype.nullability(), len));
        let mask = validity.execute_mask(len, &mut ctx)?;
        let nulls = dtype
            .is_nullable()
            .then(|| NullBuffer::from((0..len).map(|i| mask.value(i)).collect::<Vec<_>>()));
        let storage = if dtype.storage_dtype().as_ptype() == PType::I32 {
            let min = i32::try_from(min).vortex_expect("date-day and time32 bounds fit i32");
            let max = i32::try_from(max).vortex_expect("date-day and time32 bounds fit i32");
            let values = (0..len)
                .map(|_| tc.draw(gs::integers::<i32>().min_value(min).max_value(max)))
                .collect::<Vec<_>>();
            StorageCase {
                array: PrimitiveArray::new(Buffer::from(values.clone()), validity).into_array(),
                arrow: Arc::new(Int32Array::new(values.into(), nulls)),
            }
        } else {
            let values = (0..len)
                .map(|_| tc.draw(gs::integers::<i64>().min_value(min).max_value(max)))
                .collect::<Vec<_>>();
            StorageCase {
                array: PrimitiveArray::new(Buffer::from(values.clone()), validity).into_array(),
                arrow: Arc::new(Int64Array::new(values.into(), nulls)),
            }
        };
        let expected = arrow_array::make_array(
            storage
                .arrow
                .to_data()
                .into_builder()
                .data_type(arrow_dtype.clone())
                .build()?,
        );
        let field = Field::new("value", arrow_dtype, dtype.is_nullable());
        let array = ExtensionArray::try_new(dtype, storage.array)?.into_array();
        check_generated(tc, array, &field, expected, &mut ctx)
    }

    #[vortex_hegel::test(test_cases = 25, print_blob = true)]
    fn temporal_arrow_transport(tc: TestCase) {
        check_temporal_round_trip(&tc)
            .vortex_expect("temporal Arrow transport must preserve dtype and stored values");
    }

    /// Deterministic sweep over every temporal kind and time unit so every Arrow temporal
    /// execution branch runs regardless of Hegel sampling.
    #[test]
    fn all_temporal_units_round_trip() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let all_time_units = [
            (TimeUnit::Seconds, ArrowTimeUnit::Second),
            (TimeUnit::Milliseconds, ArrowTimeUnit::Millisecond),
            (TimeUnit::Microseconds, ArrowTimeUnit::Microsecond),
            (TimeUnit::Nanoseconds, ArrowTimeUnit::Nanosecond),
        ];
        let mut cases = vec![
            (
                Date::try_new(TimeUnit::Days, Nullability::Nullable)?.erased(),
                DataType::Date32,
            ),
            (
                Date::try_new(TimeUnit::Milliseconds, Nullability::Nullable)?.erased(),
                DataType::Date64,
            ),
        ];
        for (unit, arrow_unit) in all_time_units {
            cases.push((
                Duration::try_new(unit, Nullability::Nullable)?.erased(),
                DataType::Duration(arrow_unit),
            ));
            cases.push((
                Time::try_new(unit, Nullability::Nullable)?.erased(),
                if matches!(unit, TimeUnit::Seconds | TimeUnit::Milliseconds) {
                    DataType::Time32(arrow_unit)
                } else {
                    DataType::Time64(arrow_unit)
                },
            ));
            for tz in [None, Some("UTC")] {
                cases.push((
                    Timestamp::try_new_with_tz(unit, tz.map(Into::into), Nullability::Nullable)?
                        .erased(),
                    DataType::Timestamp(arrow_unit, tz.map(Into::into)),
                ));
            }
        }

        let validity = Validity::from_iter([true, false]);
        let nulls = Some(NullBuffer::from(vec![true, false]));
        for (dtype, arrow_dtype) in cases {
            let storage = if dtype.storage_dtype().as_ptype() == PType::I32 {
                StorageCase {
                    array: PrimitiveArray::new(Buffer::from(vec![1i32, 0]), validity.clone())
                        .into_array(),
                    arrow: Arc::new(Int32Array::new(vec![1i32, 0].into(), nulls.clone())),
                }
            } else {
                StorageCase {
                    array: PrimitiveArray::new(Buffer::from(vec![1i64, 0]), validity.clone())
                        .into_array(),
                    arrow: Arc::new(Int64Array::new(vec![1i64, 0].into(), nulls.clone())),
                }
            };
            let expected = arrow_array::make_array(
                storage
                    .arrow
                    .to_data()
                    .into_builder()
                    .data_type(arrow_dtype.clone())
                    .build()?,
            );
            let field = Field::new("value", arrow_dtype, true);
            let array = ExtensionArray::try_new(dtype, storage.array)?.into_array();
            assert_eq!(
                SESSION.arrow().to_arrow_field("value", array.dtype())?,
                field
            );
            check_arrow(array, &field, expected, &mut ctx)?;
        }

        Ok(())
    }
}
