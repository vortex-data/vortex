// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Convert dates to unzoned timestamps at the start of each day.

use std::fmt;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::AnyTemporal;
use crate::datetime::TemporalMetadata;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::map_counts;

/// Options for [`DateToTimestamp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DateToTimestampOptions {
    /// The unit of the target timestamp.
    pub unit: TimeUnit,
}

impl fmt::Display for DateToTimestampOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unit={}", self.unit)
    }
}

/// Convert a [`Date`](crate::datetime::Date) to an unzoned [`Timestamp`] at the start of the day.
#[derive(Clone)]
pub struct DateToTimestamp;

impl ScalarFnVTable for DateToTimestamp {
    type Options = DateToTimestampOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.date_to_timestamp");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![u8::from(options.unit)]))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        vortex_ensure_eq!(metadata.len(), 1, "Expected one target-unit byte");
        Ok(DateToTimestampOptions {
            unit: TimeUnit::try_from(metadata[0])?,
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
            .ok_or_else(|| vortex_err!("Expected a date dtype, got {input}"))?;
        vortex_ensure!(
            matches!(metadata, TemporalMetadata::Date(_)),
            "Expected a date dtype, got {input}"
        );

        Ok(DType::Extension(
            Timestamp::try_new_with_tz(options.unit, None, input.nullability())?.erased(),
        ))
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
        let metadata = input
            .dtype()
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<AnyTemporal>())
            .ok_or_else(|| vortex_err!("Expected a date dtype, got {}", input.dtype()))?;
        let TemporalMetadata::Date(source_unit) = metadata else {
            vortex_bail!("Expected a date dtype, got {}", input.dtype());
        };
        let source_unit = *source_unit;

        let target = DType::Extension(
            Timestamp::try_new_with_tz(options.unit, None, input.dtype().nullability())?.erased(),
        );
        let units_per_day = options.unit.units_per_day();
        map_counts(input, &target, ctx, |value| {
            let days = match source_unit {
                TimeUnit::Days => value,
                TimeUnit::Milliseconds => {
                    let units_per_day = TimeUnit::Milliseconds.units_per_day();
                    vortex_ensure_eq!(
                        value % units_per_day,
                        0,
                        "Expected a date of whole days in milliseconds, got {value}"
                    );
                    value / units_per_day
                }
                _ => vortex_bail!("Date type does not support time unit {source_unit}"),
            };
            days.checked_mul(units_per_day).ok_or_else(|| {
                vortex_err!(
                    "Expected a date count that fits in i64 as {}, got {value}",
                    options.unit
                )
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use super::DateToTimestamp;
    use super::DateToTimestampOptions;
    use crate::datetime::Date;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::date_to_timestamp;

    #[rstest]
    #[case::date(
        vec![DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased())],
        TimeUnit::Milliseconds,
        true
    )]
    #[case::timestamp(
        vec![DType::Extension(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased()
        )],
        TimeUnit::Milliseconds,
        false
    )]
    #[case::non_temporal(
        vec![DType::Primitive(PType::I64, Nullability::NonNullable)],
        TimeUnit::Milliseconds,
        false
    )]
    #[case::timestamp_days(
        vec![DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased())],
        TimeUnit::Days,
        false
    )]
    #[case::wrong_arity(vec![], TimeUnit::Milliseconds, false)]
    fn date_to_timestamp_supports(
        #[case] args: Vec<DType>,
        #[case] unit: TimeUnit,
        #[case] supported: bool,
    ) {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);

        assert_eq!(
            session.kernels().supports(
                &DateToTimestamp.bind(DateToTimestampOptions { unit }),
                &args,
            ),
            supported
        );
    }

    #[test]
    fn date_to_timestamp_serializes_target_unit_and_preserves_nulls() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, Nullability::Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(0i32), Some(1), None, Some(-2)]).into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Seconds, Nullability::Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(0i64), Some(86_400), None, Some(-172_800)])
                .into_array(),
        )?;
        let operation = date_to_timestamp(root(), TimeUnit::Seconds);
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
    fn date_to_timestamp_converts_date_units_and_storage_widths() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);

        let days = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
            buffer![-1i32, 2].into_array(),
        )?
        .into_array();
        let milliseconds = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
            buffer![-86_400_000i64, 172_800_000].into_array(),
        )?;
        let operation = date_to_timestamp(root(), TimeUnit::Milliseconds);
        assert_execution_paths(
            &[days],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Array(milliseconds.into_array()),
            &mut session.create_execution_ctx(),
        );

        let milliseconds = ExtensionArray::try_new(
            Date::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
            buffer![-86_400_000i64, 172_800_000].into_array(),
        )?
        .into_array();
        let seconds = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased(),
            buffer![-86_400i64, 172_800].into_array(),
        )?;
        let operation = date_to_timestamp(root(), TimeUnit::Seconds);
        assert_execution_paths(
            &[milliseconds],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Array(seconds.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn date_to_timestamp_scales_directly_to_target_unit() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
            buffer![i32::MAX].into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased(),
            buffer![i64::from(i32::MAX) * 86_400].into_array(),
        )?;
        let operation = date_to_timestamp(root(), TimeUnit::Seconds);

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Array(expected.into_array()),
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn date_to_timestamp_rejects_fractional_millisecond_days() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Date::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
            buffer![1i64].into_array(),
        )?
        .into_array();
        let operation = date_to_timestamp(root(), TimeUnit::Seconds);

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Error,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn date_to_timestamp_rejects_target_unit_overflow() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let input = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
            buffer![i32::MAX].into_array(),
        )?
        .into_array();
        let operation = date_to_timestamp(root(), TimeUnit::Nanoseconds);

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&operation),
            ExpectedOutcome::Error,
            &mut session.create_execution_ctx(),
        );
        Ok(())
    }
}
