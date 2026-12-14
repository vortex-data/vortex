// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Extract the local calendar date of a timestamp.
//!
//! A timestamp with a time zone uses the offset of that zone at its instant, and a timestamp
//! without a time zone already counts local time.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::Date;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::local_count;
use crate::datetime::map_counts;
use crate::datetime::resolve_time_zone;

/// Extract the local calendar date of a [`Timestamp`] as a [`Date`] in days.
///
/// See [`timestamp_to_date`](crate::expr::timestamp_to_date) for the contract.
#[derive(Clone)]
pub struct TimestampToDate;

impl ScalarFnVTable for TimestampToDate {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.timestamp_to_date");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![]))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, _child_idx: usize) -> ChildName {
        ChildName::from("input")
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input = &arg_dtypes[0];
        vortex_ensure!(
            input
                .as_extension_opt()
                .is_some_and(|ext| ext.is::<Timestamp>()),
            "Expected a timestamp, got {input}"
        );

        Ok(DType::Extension(
            Date::new(TimeUnit::Days, input.nullability()).erased(),
        ))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        match args {
            [input] => input
                .as_extension_opt()
                .is_some_and(|ext| ext.is::<Timestamp>()),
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
        let timestamp = input
            .dtype()
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<Timestamp>())
            .vortex_expect("`return_dtype` above accepts only timestamps");
        let unit = timestamp.unit;
        let zone = timestamp
            .tz
            .as_deref()
            .map(|zone| resolve_time_zone(Some(zone)))
            .transpose()?;
        let units_per_day = i128::from(unit.units_per_day());

        map_counts(input, &target, ctx, |value| {
            let local = local_count(value, unit, zone.as_ref())?;
            Ok(i64::try_from(local.div_euclid(units_per_day))?)
        })
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar_fn::EmptyOptions;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::is_not_null;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;

    use super::TimestampToDate;
    use crate::datetime::Date;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::timestamp_to_date;
    use crate::tests::common::SESSION;

    fn timestamp(tz: Option<&str>) -> DType {
        DType::Extension(
            Timestamp::new_with_tz(
                TimeUnit::Seconds,
                tz.map(Into::into),
                Nullability::NonNullable,
            )
            .erased(),
        )
    }

    fn date() -> DType {
        DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased())
    }

    #[rstest]
    #[case::zoned(vec![timestamp(Some("America/New_York"))], true)]
    #[case::naive(vec![timestamp(None)], true)]
    #[case::date(vec![date()], false)]
    #[case::i64(vec![DType::Primitive(PType::I64, Nullability::NonNullable)], false)]
    #[case::no_args(vec![], false)]
    #[case::two_args(vec![timestamp(None), timestamp(None)], false)]
    fn supports_timestamps(#[case] args: Vec<DType>, #[case] supported: bool) {
        assert_eq!(
            SESSION
                .kernels()
                .supports(&TimestampToDate.bind(EmptyOptions), &args),
            supported
        );
    }

    #[rstest]
    #[case(Nullability::NonNullable)]
    #[case(Nullability::Nullable)]
    fn is_not_null_preserves_date_overflow(#[case] nullability: Nullability) -> VortexResult<()> {
        let input = ExtensionArray::try_new(
            Timestamp::new(TimeUnit::Seconds, nullability).erased(),
            PrimitiveArray::new(buffer![i64::MAX], nullability.into()).into_array(),
        )?
        .into_array();
        let check = is_not_null(timestamp_to_date(root())).bind(input.dtype())?;
        assert_eq!(check.optimize()?, check);

        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply_bound(&check),
            ExpectedOutcome::Error,
            &mut SESSION.create_execution_ctx(),
        );
        Ok(())
    }

    #[test]
    fn is_not_null_preserves_date_overflow_after_chunk_pushdown() -> VortexResult<()> {
        let dtype = Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased();
        let first = ExtensionArray::try_new(dtype.clone(), buffer![0i64].into_array())?;
        let second = ExtensionArray::try_new(dtype.clone(), buffer![i64::MAX].into_array())?;
        let input = ChunkedArray::try_new(
            [first.into_array(), second.into_array()],
            DType::Extension(dtype),
        )?
        .into_array();
        let check = is_not_null(timestamp_to_date(root())).bind(input.dtype())?;
        let result = input.apply_bound(&check)?;
        let ctx = &mut SESSION.create_execution_ctx();
        assert!(result.execute::<BoolArray>(ctx).is_err());
        Ok(())
    }

    #[test]
    fn test_timestamp_to_date_uses_zone_offset() -> VortexResult<()> {
        let input = ExtensionArray::try_new(
            Timestamp::new_with_tz(
                TimeUnit::Seconds,
                Some("America/New_York".into()),
                Nullability::NonNullable,
            )
            .erased(),
            buffer![
                0i64,          // The epoch, which is 1969-12-31 19:00:00 EST in New York.
                1_710_053_999, // 2024-03-10 01:59:59 EST, the last second before DST starts.
                1_710_054_000, // 2024-03-10 03:00:00 EDT, after the offset moves from -5h to -4h.
            ]
            .into_array(),
        )?;
        let expected = ExtensionArray::try_new(
            Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
            buffer![-1i32, 19_792, 19_792].into_array(),
        )?;
        let operation = timestamp_to_date(root());
        let restored = Expression::from_proto(&operation.serialize_proto()?, &SESSION)?;

        assert_execution_paths(
            &[input.into_array()],
            |inputs| inputs[0].clone().apply(&restored),
            ExpectedOutcome::Array(expected.into_array()),
            &mut SESSION.create_execution_ctx(),
        );
        Ok(())
    }
}
