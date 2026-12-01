// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Convert a temporal value to a finer or coarser unit.
//!
//! A finer unit scales counts with checked multiplication. A coarser unit can drop part of a
//! count, so this function makes the caller choose a [`TemporalRounding`].

use std::fmt;

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::proto::expr as pb;
use vortex_array::proto::expr::change_time_unit_opts::Rounding as PbRounding;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::AnyTemporal;
use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::TemporalMetadata;
use crate::datetime::TemporalRounding;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::check_time_of_day;
use crate::datetime::map_counts;

/// Options for [`ChangeTimeUnit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChangeTimeUnitOptions {
    /// The target unit, which must differ from the input unit.
    pub unit: TimeUnit,
    /// How to round a count when the target unit is coarser.
    pub rounding: TemporalRounding,
}

impl fmt::Display for ChangeTimeUnitOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unit={}, rounding={}", self.unit, self.rounding)
    }
}

/// Convert a [`Date`], [`Time`], [`Timestamp`], or [`Duration`] to another unit.
///
/// See [`change_time_unit`](crate::expr::change_time_unit) for the contract.
#[derive(Clone)]
pub struct ChangeTimeUnit;

impl ScalarFnVTable for ChangeTimeUnit {
    type Options = ChangeTimeUnitOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.change_time_unit");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        let rounding = match options.rounding {
            TemporalRounding::Exact => PbRounding::Exact,
            TemporalRounding::TowardZero => PbRounding::TowardZero,
            TemporalRounding::Floor => PbRounding::Floor,
            TemporalRounding::NearestTiesAwayFromZero => PbRounding::NearestTiesAwayFromZero,
        };

        Ok(Some(
            pb::ChangeTimeUnitOpts {
                unit: u32::from(u8::from(options.unit)),
                rounding: rounding.into(),
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let options = pb::ChangeTimeUnitOpts::decode(metadata)?;
        let rounding = match PbRounding::try_from(options.rounding) {
            Ok(PbRounding::Exact) => TemporalRounding::Exact,
            Ok(PbRounding::TowardZero) => TemporalRounding::TowardZero,
            Ok(PbRounding::Floor) => TemporalRounding::Floor,
            Ok(PbRounding::NearestTiesAwayFromZero) => TemporalRounding::NearestTiesAwayFromZero,
            Err(_) => vortex_bail!(
                "Expected a known temporal rounding mode, got {}",
                options.rounding
            ),
        };

        Ok(ChangeTimeUnitOptions {
            unit: TimeUnit::try_from(u8::try_from(options.unit)?)?,
            rounding,
        })
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, _child_idx: usize) -> ChildName {
        ChildName::from("input")
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input = &arg_dtypes[0];
        let metadata = input
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<AnyTemporal>())
            .ok_or_else(|| vortex_err!("Expected a temporal dtype, got {input}"))?;
        let source_unit = metadata.time_unit();
        let unit = options.unit;
        vortex_ensure!(
            unit != source_unit,
            "Expected a different unit than {source_unit}"
        );

        let nullability = input.nullability();
        let target = match metadata {
            TemporalMetadata::Timestamp(_, zone) => {
                Timestamp::try_new_with_tz(unit, zone.clone(), nullability)?.erased()
            }
            TemporalMetadata::Time(_) => Time::try_new(unit, nullability)?.erased(),
            TemporalMetadata::Date(_) => Date::try_new(unit, nullability)?.erased(),
            TemporalMetadata::Duration(_) => Duration::try_new(unit, nullability)?.erased(),
        };
        Ok(DType::Extension(target))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [_] => self.return_dtype(options, args).is_ok(),
            _ => false,
        }
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let target = self.return_dtype(options, std::slice::from_ref(input.dtype()))?;
        let metadata = input
            .dtype()
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<AnyTemporal>())
            .vortex_expect("`return_dtype` above accepts only temporal inputs");
        let is_time = matches!(metadata, TemporalMetadata::Time(_));
        let source_unit = metadata.time_unit();
        let ChangeTimeUnitOptions { unit, rounding } = *options;
        let source_nanos = source_unit.nanos_per_unit();
        let target_nanos = unit.nanos_per_unit();
        let finer = target_nanos < source_nanos;
        let factor = if finer {
            source_nanos / target_nanos
        } else {
            target_nanos / source_nanos
        };
        let convert = |value: i64| {
            if finer {
                value.checked_mul(factor).ok_or_else(|| {
                    vortex_err!(
                        "Expected a {source_unit} count that fits in i64 as {unit}, got {value}"
                    )
                })
            } else {
                rounding.divide(value, factor)
            }
        };

        // A time must stay within one day, and rounding up the last fraction of a day reaches
        // midnight, which is outside that range.
        if is_time {
            return map_counts(input, &target, ctx, |value| {
                check_time_of_day(value, source_unit)?;
                let result = convert(value)?;
                check_time_of_day(result, unit)?;
                Ok(result)
            });
        }

        map_counts(input, &target, ctx, convert)
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use super::ChangeTimeUnit;
    use super::ChangeTimeUnitOptions;
    use crate::datetime::Date;
    use crate::datetime::Duration;
    use crate::datetime::TemporalRounding;
    use crate::datetime::Time;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::change_time_unit;
    use crate::tests::common::SESSION;
    use crate::tests::common::primitive_array;

    const NON_NULLABLE: Nullability = Nullability::NonNullable;
    const NANOS_PER_DAY: i128 = 86_400_000_000_000;

    #[derive(Clone, Copy)]
    enum TemporalKind {
        Date,
        Duration,
        Time,
        Timestamp,
    }

    fn reference_nanos_per_unit(unit: TimeUnit) -> i128 {
        match unit {
            TimeUnit::Days => NANOS_PER_DAY,
            TimeUnit::Nanoseconds => 1,
            TimeUnit::Microseconds => 1_000,
            TimeUnit::Milliseconds => 1_000_000,
            TimeUnit::Seconds => 1_000_000_000,
        }
    }

    fn reference_units_per_day(unit: TimeUnit) -> i64 {
        i64::try_from(NANOS_PER_DAY / reference_nanos_per_unit(unit))
            .expect("supported units per day fit in i64")
    }

    fn reference_conversion(
        value: i64,
        source_unit: TimeUnit,
        target_unit: TimeUnit,
        rounding: TemporalRounding,
    ) -> Option<i64> {
        let numerator = i128::from(value) * reference_nanos_per_unit(source_unit);
        let divisor = reference_nanos_per_unit(target_unit);
        let quotient = numerator / divisor;
        let remainder = numerator % divisor;
        let converted = match rounding {
            TemporalRounding::Exact if remainder != 0 => return None,
            TemporalRounding::Exact | TemporalRounding::TowardZero => quotient,
            TemporalRounding::Floor => numerator.div_euclid(divisor),
            TemporalRounding::NearestTiesAwayFromZero if remainder.abs() * 2 >= divisor => {
                quotient + numerator.signum()
            }
            TemporalRounding::NearestTiesAwayFromZero => quotient,
        };
        i64::try_from(converted).ok()
    }

    fn temporal_dtype(
        kind: TemporalKind,
        unit: TimeUnit,
        timezone: Option<&str>,
        nullability: Nullability,
    ) -> ExtDTypeRef {
        match kind {
            TemporalKind::Date => Date::new(unit, nullability).erased(),
            TemporalKind::Duration => Duration::new(unit, nullability).erased(),
            TemporalKind::Time => Time::new(unit, nullability).erased(),
            TemporalKind::Timestamp => {
                Timestamp::new_with_tz(unit, timezone.map(Arc::<str>::from), nullability).erased()
            }
        }
    }

    fn temporal_array(
        kind: TemporalKind,
        unit: TimeUnit,
        timezone: Option<&str>,
        counts: &[Option<i64>],
        nullability: Nullability,
    ) -> VortexResult<ArrayRef> {
        let storage = match (kind, unit) {
            (TemporalKind::Date, TimeUnit::Days)
            | (TemporalKind::Time, TimeUnit::Milliseconds | TimeUnit::Seconds) => {
                let values = counts
                    .iter()
                    .copied()
                    .map(|value| {
                        value.map(|value| {
                            i32::try_from(value)
                                .vortex_expect("generated temporal count fits in i32")
                        })
                    })
                    .collect::<Vec<_>>();
                primitive_array(&values, nullability)
            }
            _ => primitive_array(counts, nullability),
        };

        Ok(
            ExtensionArray::try_new(temporal_dtype(kind, unit, timezone, nullability), storage)?
                .into_array(),
        )
    }

    fn check_supported_unit_changes_roundtrip(tc: &TestCase) -> VortexResult<()> {
        const DATE_UNITS: [TimeUnit; 2] = [TimeUnit::Days, TimeUnit::Milliseconds];
        const TIME_UNITS: [TimeUnit; 4] = [
            TimeUnit::Nanoseconds,
            TimeUnit::Microseconds,
            TimeUnit::Milliseconds,
            TimeUnit::Seconds,
        ];

        let kind = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => TemporalKind::Date,
            1 => TemporalKind::Duration,
            2 => TemporalKind::Time,
            _ => TemporalKind::Timestamp,
        };
        let units = match kind {
            TemporalKind::Date => &DATE_UNITS[..],
            _ => &TIME_UNITS[..],
        };
        let source_index = tc.draw(gs::integers::<usize>().max_value(units.len() - 1));
        let target_offset = tc.draw(gs::integers::<usize>().max_value(units.len() - 2)) + 1;
        let target_index = (source_index + target_offset) % units.len();
        let source_unit = units[source_index];
        let target_unit = units[target_index];
        let target_is_coarser =
            reference_nanos_per_unit(target_unit) > reference_nanos_per_unit(source_unit);
        let factor = if target_is_coarser {
            reference_nanos_per_unit(target_unit) / reference_nanos_per_unit(source_unit)
        } else {
            reference_nanos_per_unit(source_unit) / reference_nanos_per_unit(target_unit)
        };
        let coarser_unit = if target_is_coarser {
            target_unit
        } else {
            source_unit
        };
        let nullable = tc.draw(gs::booleans());
        let has_nulls = nullable && tc.draw(gs::booleans());
        let nullability = if nullable {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let len = tc.draw(gs::integers::<usize>().max_value(4));
        let timezone = match kind {
            TemporalKind::Timestamp => match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => None,
                1 => Some("UTC"),
                _ => Some("America/New_York"),
            },
            _ => None,
        };
        let mut source_counts = Vec::with_capacity(len);
        for _ in 0..len {
            if has_nulls && tc.draw(gs::booleans()) {
                source_counts.push(None);
                continue;
            }
            let base = match kind {
                TemporalKind::Date => tc.draw(
                    gs::integers::<i64>()
                        .min_value(i64::from(i32::MIN))
                        .max_value(i64::from(i32::MAX)),
                ),
                TemporalKind::Time => tc.draw(
                    gs::integers::<i64>()
                        .min_value(0)
                        .max_value(reference_units_per_day(coarser_unit) - 1),
                ),
                TemporalKind::Duration | TemporalKind::Timestamp => {
                    let limit = i64::try_from(i128::from(i64::MAX) / factor)
                        .expect("generated conversion limit fits in i64");
                    tc.draw(gs::integers::<i64>().min_value(-limit).max_value(limit))
                }
            };
            let source_count = if target_is_coarser {
                i64::try_from(i128::from(base) * factor)
                    .vortex_expect("aligned temporal count must fit in i64")
            } else {
                base
            };
            source_counts.push(Some(source_count));
        }
        if has_nulls && !source_counts.is_empty() && !source_counts.iter().any(Option::is_none) {
            *source_counts.last_mut().expect("nonempty generated array") = None;
        }
        let target_counts = source_counts
            .iter()
            .map(|value| {
                value.map(|value| {
                    reference_conversion(value, source_unit, target_unit, TemporalRounding::Exact)
                        .expect("generated values are exactly representable")
                })
            })
            .collect::<Vec<_>>();
        let input = temporal_array(kind, source_unit, timezone, &source_counts, nullability)?;
        let intermediate =
            temporal_array(kind, target_unit, timezone, &target_counts, nullability)?;
        let expected = temporal_array(kind, source_unit, timezone, &source_counts, nullability)?;
        let to_target = change_time_unit(root(), target_unit, TemporalRounding::Exact);
        let to_source = change_time_unit(root(), source_unit, TemporalRounding::Exact);
        let mut ctx = SESSION.create_execution_ctx();
        let to_target = Expression::from_proto(&to_target.serialize_proto()?, &SESSION)?;
        let to_source = Expression::from_proto(&to_source.serialize_proto()?, &SESSION)?;

        assert_execution_paths(
            &[input.clone()],
            |inputs| inputs[0].clone().apply(&to_target),
            ExpectedOutcome::Array(intermediate),
            &mut ctx,
        );
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&to_target)?.apply(&to_source),
            ExpectedOutcome::Array(expected),
            &mut ctx,
        );

        Ok(())
    }

    #[hegel::test(test_cases = 100, print_blob = true)]
    fn test_change_time_unit_roundtrips_supported_values(tc: TestCase) {
        check_supported_unit_changes_roundtrip(&tc)
            .vortex_expect("exact temporal unit changes must roundtrip representable counts");
    }

    fn check_rounding_matches_reference(tc: &TestCase) -> VortexResult<()> {
        const UNITS: [TimeUnit; 4] = [
            TimeUnit::Nanoseconds,
            TimeUnit::Microseconds,
            TimeUnit::Milliseconds,
            TimeUnit::Seconds,
        ];
        let source_index = tc.draw(gs::integers::<usize>().max_value(2));
        let target_index = tc.draw(
            gs::integers::<usize>()
                .min_value(source_index + 1)
                .max_value(3),
        );
        let source_unit = UNITS[source_index];
        let target_unit = UNITS[target_index];
        let factor = reference_nanos_per_unit(target_unit) / reference_nanos_per_unit(source_unit);
        let quotient = i128::from(tc.draw(gs::integers::<i64>().min_value(0).max_value(1_000_000)));
        let remainder = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => 0,
            1 => 1,
            2 => factor / 2,
            _ => factor / 2 + 1,
        };
        let magnitude = quotient * factor + remainder;
        let negative = tc.draw(gs::booleans());
        let value = i64::try_from(if negative { -magnitude } else { magnitude })?;
        let rounding = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => TemporalRounding::Exact,
            1 => TemporalRounding::TowardZero,
            2 => TemporalRounding::Floor,
            _ => TemporalRounding::NearestTiesAwayFromZero,
        };
        let timezone = match tc.draw(gs::integers::<u8>().max_value(2)) {
            0 => None,
            1 => Some("UTC"),
            _ => Some("America/New_York"),
        };
        let input = temporal_array(
            TemporalKind::Timestamp,
            source_unit,
            timezone,
            &[Some(value)],
            Nullability::NonNullable,
        )?;
        let expected = match reference_conversion(value, source_unit, target_unit, rounding) {
            Some(value) => ExpectedOutcome::Array(temporal_array(
                TemporalKind::Timestamp,
                target_unit,
                timezone,
                &[Some(value)],
                Nullability::NonNullable,
            )?),
            None => ExpectedOutcome::Error,
        };
        let operation = change_time_unit(root(), target_unit, rounding);
        let session = VortexSession::empty();
        crate::initialize(&session);
        let operation = Expression::from_proto(&operation.serialize_proto()?, &session)?;
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            expected,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[hegel::test(test_cases = 100, print_blob = true)]
    fn test_change_time_unit_matches_rounding_reference(tc: TestCase) {
        check_rounding_matches_reference(&tc)
            .vortex_expect("temporal rounding must match wide-integer reference arithmetic");
    }

    #[rstest]
    #[case::timestamp_coarser(
        vec![DType::Extension(Timestamp::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased())],
        TimeUnit::Milliseconds,
        true
    )]
    #[case::timestamp_finer(
        vec![DType::Extension(Timestamp::new(TimeUnit::Milliseconds, NON_NULLABLE).erased())],
        TimeUnit::Nanoseconds,
        true
    )]
    #[case::date_days_to_milliseconds(
        vec![DType::Extension(Date::new(TimeUnit::Days, NON_NULLABLE).erased())],
        TimeUnit::Milliseconds,
        true
    )]
    #[case::date_milliseconds_to_seconds(
        vec![DType::Extension(Date::new(TimeUnit::Milliseconds, NON_NULLABLE).erased())],
        TimeUnit::Seconds,
        false
    )]
    #[case::time_milliseconds_to_days(
        vec![DType::Extension(Time::new(TimeUnit::Milliseconds, NON_NULLABLE).erased())],
        TimeUnit::Days,
        false
    )]
    #[case::same_unit(
        vec![DType::Extension(Timestamp::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased())],
        TimeUnit::Nanoseconds,
        false
    )]
    #[case::non_temporal(
        vec![DType::Primitive(PType::I64, NON_NULLABLE)],
        TimeUnit::Milliseconds,
        false
    )]
    #[case::no_args(vec![], TimeUnit::Milliseconds, false)]
    #[case::two_args(
        vec![
            DType::Extension(Timestamp::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased()),
            DType::Extension(Timestamp::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased()),
        ],
        TimeUnit::Milliseconds,
        false
    )]
    fn test_change_time_unit_supports_temporal_dtypes(
        #[case] args: Vec<DType>,
        #[case] unit: TimeUnit,
        #[case] supported: bool,
    ) {
        let options = ChangeTimeUnitOptions {
            unit,
            rounding: TemporalRounding::Floor,
        };
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        assert_eq!(
            session
                .kernels()
                .supports(&ChangeTimeUnit.bind(options), &args),
            supported
        );
    }

    #[test]
    fn test_change_time_unit_finer_overflow_errors() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let source = Timestamp::new(TimeUnit::Seconds, NON_NULLABLE).erased();
        let input = ExtensionArray::try_new(source, buffer![i64::MAX].into_array())?.into_array();
        let operation = change_time_unit(root(), TimeUnit::Milliseconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Error,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[rstest]
    #[case::minimum(i64::MIN)]
    #[case::maximum(i64::MAX)]
    fn test_change_time_unit_duration_extremes_overflow_when_scaled(
        #[case] value: i64,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Duration::new(TimeUnit::Seconds, NON_NULLABLE).erased(),
            buffer![value].into_array(),
        )?
        .into_array();
        let operation = change_time_unit(root(), TimeUnit::Milliseconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Error,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn test_change_time_unit_ignores_overflowing_null_payload() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
            PrimitiveArray::new(buffer![1i64, i64::MAX], Validity::from_iter([true, false]))
                .into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Nanoseconds, Nullability::Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(1_000_000i64), None]).into_array(),
        )?;
        let operation = change_time_unit(root(), TimeUnit::Nanoseconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Array(expected.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn test_change_time_unit_rejects_rounding_time_to_midnight() -> VortexResult<()> {
        let input = ExtensionArray::try_new(
            Time::new(TimeUnit::Milliseconds, NON_NULLABLE).erased(),
            buffer![86_399_500i32].into_array(),
        )?;
        let operation = change_time_unit(
            root(),
            TimeUnit::Seconds,
            TemporalRounding::NearestTiesAwayFromZero,
        );
        let session = VortexSession::empty();
        crate::initialize(&session);
        assert_execution_paths(
            &[input.into_array()],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Error,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }
}
