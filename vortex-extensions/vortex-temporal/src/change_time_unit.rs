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

    const NON_NULLABLE: Nullability = Nullability::NonNullable;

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
    fn supports_temporal_unit_changes(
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

    #[rstest]
    #[case::toward_zero(TemporalRounding::TowardZero, [Some(0), Some(0), None])]
    #[case::floor(TemporalRounding::Floor, [Some(-1), Some(0), None])]
    #[case::nearest(TemporalRounding::NearestTiesAwayFromZero, [Some(-1), Some(1), None])]
    fn test_change_timestamp_unit_rounding(
        #[case] mode: TemporalRounding,
        #[case] values: [Option<i64>; 3],
    ) -> VortexResult<()> {
        let source = Timestamp::new(TimeUnit::Nanoseconds, Nullability::Nullable).erased();
        let target = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
        let input = ExtensionArray::try_new(
            source,
            PrimitiveArray::from_option_iter([Some(-750_000i64), Some(500_000), None]).into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            target,
            PrimitiveArray::from_option_iter(values).into_array(),
        )?;
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let operation = change_time_unit(root(), TimeUnit::Milliseconds, mode);
        let restored = Expression::from_proto(&operation.serialize_proto()?, &session)?;
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&restored),
            ExpectedOutcome::Array(expected.into_array()),
            &mut ctx,
        );
        Ok(())
    }

    #[test]
    fn finer_unit_uses_checked_multiplication_and_preserves_nulls() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let source = Timestamp::new(TimeUnit::Seconds, Nullability::Nullable).erased();
        let target = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
        let input = ExtensionArray::try_new(
            source,
            PrimitiveArray::from_option_iter([Some(2i64), None, Some(-3)]).into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            target,
            PrimitiveArray::from_option_iter([Some(2_000i64), None, Some(-3_000)]).into_array(),
        )?;
        let operation = change_time_unit(root(), TimeUnit::Milliseconds, TemporalRounding::Exact);
        let restored = Expression::from_proto(&operation.serialize_proto()?, &session)?;
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&restored),
            ExpectedOutcome::Array(expected.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn finer_unit_overflow_errors() -> VortexResult<()> {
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

    #[test]
    fn time_unit_change_preserves_storage_widths() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);

        let seconds = ExtensionArray::try_new(
            Time::new(TimeUnit::Seconds, NON_NULLABLE).erased(),
            buffer![0i32, 86_399].into_array(),
        )?
        .into_array();
        let nanoseconds = ExtensionArray::try_new(
            Time::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased(),
            buffer![0i64, 86_399_000_000_000].into_array(),
        )?;
        let widen = change_time_unit(root(), TimeUnit::Nanoseconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[seconds],
            |inputs| inputs[0].clone().apply(&widen),
            ExpectedOutcome::Array(nanoseconds.into_array()),
            &mut session.create_execution_ctx(),
        );

        let nanoseconds = ExtensionArray::try_new(
            Time::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased(),
            buffer![0i64, 86_399_000_000_000].into_array(),
        )?
        .into_array();
        let seconds = ExtensionArray::try_new(
            Time::new(TimeUnit::Seconds, NON_NULLABLE).erased(),
            buffer![0i32, 86_399].into_array(),
        )?;
        let narrow = change_time_unit(root(), TimeUnit::Seconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[nanoseconds],
            |inputs| inputs[0].clone().apply(&narrow),
            ExpectedOutcome::Array(seconds.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn change_time_unit_rejects_rounding_time_to_midnight() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Time::new(TimeUnit::Milliseconds, NON_NULLABLE).erased(),
            buffer![86_399_999i32].into_array(),
        )?
        .into_array();
        let operation = change_time_unit(
            root(),
            TimeUnit::Seconds,
            TemporalRounding::NearestTiesAwayFromZero,
        );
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
    fn duration_extremes_overflow_when_scaled(#[case] value: i64) -> VortexResult<()> {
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
    fn finer_unit_ignores_overflowing_null_payload() -> VortexResult<()> {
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
    fn date_unit_change_converts_storage_width() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, NON_NULLABLE).erased(),
            buffer![-1i32, 2].into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            Date::new(TimeUnit::Milliseconds, NON_NULLABLE).erased(),
            buffer![-86_400_000i64, 172_800_000].into_array(),
        )?;
        let operation = change_time_unit(root(), TimeUnit::Milliseconds, TemporalRounding::Exact);
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Array(expected.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[rstest]
    #[case::time_rounds_up_to_midnight(
        Time::new(TimeUnit::Milliseconds, NON_NULLABLE).erased(),
        buffer![86_399_500i32].into_array(),
        TimeUnit::Seconds,
        TemporalRounding::NearestTiesAwayFromZero,
    )]
    #[case::exact_with_remainder(
        Timestamp::new(TimeUnit::Nanoseconds, NON_NULLABLE).erased(),
        buffer![1_500_000i64].into_array(),
        TimeUnit::Milliseconds,
        TemporalRounding::Exact,
    )]
    fn test_change_time_unit_errors(
        #[case] source: ExtDTypeRef,
        #[case] storage: ArrayRef,
        #[case] unit: TimeUnit,
        #[case] rounding: TemporalRounding,
    ) -> VortexResult<()> {
        let input = ExtensionArray::try_new(source, storage)?;
        let operation = change_time_unit(root(), unit, rounding);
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
