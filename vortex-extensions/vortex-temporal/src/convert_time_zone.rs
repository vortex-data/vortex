// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Change the time zone of a timestamp and keep its instant.
//!
//! A timestamp with a time zone stores an instant, so the stored count stays the same and only the
//! zone in the dtype changes. [`replace_time_zone`](crate::expr::replace_time_zone) keeps the
//! local clock time instead, which changes the stored count.

use std::fmt;
use std::sync::Arc;

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
use vortex_array::aggregate_fn::fns::count::Count;
use vortex_array::aggregate_fn::fns::first::First;
use vortex_array::aggregate_fn::fns::is_constant::IsConstant;
use vortex_array::aggregate_fn::fns::is_sorted::IsSorted;
use vortex_array::aggregate_fn::fns::last::Last;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::stats::derive::StatDerivation;
use vortex_expr::stats::derive::stat_expr;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::Timestamp;
use crate::datetime::TimestampOptions;

/// Options for [`ConvertTimeZone`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConvertTimeZoneOptions {
    /// The target time zone, as an IANA name or a fixed UTC offset.
    pub time_zone: Arc<str>,
}

impl fmt::Display for ConvertTimeZoneOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tz={}", self.time_zone)
    }
}

/// Change the time zone of a [`Timestamp`] and keep its instant.
///
/// See [`convert_time_zone`](crate::expr::convert_time_zone) for the contract.
#[derive(Clone)]
pub struct ConvertTimeZone;

impl ScalarFnVTable for ConvertTimeZone {
    type Options = ConvertTimeZoneOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.convert_time_zone");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::ConvertTimeZoneOpts {
                time_zone: options.time_zone.to_string(),
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let options = pb::ConvertTimeZoneOpts::decode(metadata)?;
        Ok(ConvertTimeZoneOptions {
            time_zone: Arc::from(options.time_zone),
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
        let Some(TimestampOptions { unit, tz: Some(_) }) = input
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<Timestamp>())
        else {
            vortex_bail!("Expected a timestamp with a time zone, got {input}");
        };

        let target = Timestamp::try_new_with_tz(
            *unit,
            Some(Arc::clone(&options.time_zone)),
            input.nullability(),
        )?;
        Ok(DType::Extension(target.erased()))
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
        let DType::Extension(target) =
            self.return_dtype(options, std::slice::from_ref(input.dtype()))?
        else {
            vortex_panic!("`return_dtype` returns a timestamp dtype");
        };

        // A constant keeps its one stored instant, so the result stays constant.
        if let Some(scalar) = input.as_constant() {
            let output =
                Scalar::try_extension_ref(target, scalar.as_extension().to_storage_scalar())?;
            return Ok(ConstantArray::new(output, input.len()).into_array());
        }

        let input = input.execute::<ExtensionArray>(ctx)?;
        Ok(ExtensionArray::try_new(target, input.storage_array().clone())?.into_array())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        // Changing the zone keeps every stored instant, so no value can fail.
        true
    }
}

/// Re-tags an [`ExtensionArray`] in place when converting its time zone.
///
/// Converting a timestamp's time zone keeps every stored UTC instant unchanged, so only the
/// extension dtype changes. Without this rule, [`ConvertTimeZone`] stays wrapped around the
/// [`ExtensionArray`] until execution and blocks downstream [`Extension`] parent rules.
#[derive(Debug)]
pub(crate) struct ExtensionConvertTimeZoneRule;

impl ArrayParentReduceRule<Extension> for ExtensionConvertTimeZoneRule {
    type Parent = ExactScalarFn<ConvertTimeZone>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Extension>,
        parent: ScalarFnArrayView<'_, ConvertTimeZone>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0);

        let DType::Extension(target) = parent.dtype() else {
            vortex_panic!("`ConvertTimeZone::return_dtype` returns a timestamp dtype");
        };

        ExtensionArray::try_new(target.clone(), child.storage_array().clone())
            .map(|array| Some(array.into_array()))
    }
}

/// Derives statistics of `convert_time_zone(input, tz)` from the statistics of `input` so zone-map
/// pruning still applies when a filter wraps a non-UTC timestamp column in [`ConvertTimeZone`].
///
/// Re-tagging the time zone is infallible, strict, and preserves every stored UTC instant and its
/// order. Value-returning aggregates (`Min`, `Max`, `BoundedMin`, `BoundedMax`, `First`, `Last`)
/// convert directly, and null, count, ordering, constancy, and size statistics pass through
/// unchanged.
#[derive(Debug)]
pub(crate) struct ConvertTimeZoneStatDerivation;

impl StatDerivation for ConvertTimeZoneStatDerivation {
    fn scalar_fn_id(&self) -> ScalarFnId {
        ConvertTimeZone.id()
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression> {
        let scalar_fn = expr.as_scalar()?;
        let input = expr.child(0);

        if !session
            .kernels()
            .supports(scalar_fn, std::slice::from_ref(input.dtype()))
        {
            return None;
        }

        if aggregate_fn.is::<Min>()
            || aggregate_fn.is::<Max>()
            || aggregate_fn.is::<BoundedMin>()
            || aggregate_fn.is::<BoundedMax>()
            || aggregate_fn.is::<First>()
            || aggregate_fn.is::<Last>()
        {
            let stat = stat_expr(input, aggregate_fn, session)?;
            let options = expr.as_::<ConvertTimeZone>().clone();

            return ConvertTimeZone.try_new_bound_expr(options, [stat]).ok();
        }

        if aggregate_fn.is::<NullCount>()
            || aggregate_fn.is::<AllNull>()
            || aggregate_fn.is::<AllNonNull>()
            || aggregate_fn.is::<Count>()
            || aggregate_fn.is::<IsConstant>()
            || aggregate_fn.is::<IsSorted>()
            || aggregate_fn.is::<AllNonDistinct>()
            || aggregate_fn.is::<UncompressedSizeInBytes>()
        {
            return stat_expr(input, aggregate_fn, session);
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use hegel::Generator;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions as AggEmpty;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
    use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
    use vortex_array::aggregate_fn::fns::all_null::AllNull;
    use vortex_array::aggregate_fn::fns::count::Count;
    use vortex_array::aggregate_fn::fns::first::First;
    use vortex_array::aggregate_fn::fns::is_constant::IsConstant;
    use vortex_array::aggregate_fn::fns::is_sorted::IsSorted;
    use vortex_array::aggregate_fn::fns::is_sorted::IsSortedOptions;
    use vortex_array::aggregate_fn::fns::last::Last;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::min::Min;
    use vortex_array::aggregate_fn::fns::null_count::NullCount;
    use vortex_array::aggregate_fn::fns::sum::Sum;
    use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::Extension;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::ScalarFnArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::gt_eq;
    use vortex_expr::lit;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;
    use vortex_expr::stats::derive::stat_expr;
    use vortex_expr::stats::rewrite::BoundExpressionPruneExt;

    use super::ConvertTimeZone;
    use super::ConvertTimeZoneOptions;
    use crate::datetime::Date;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::datetime::TimestampOptions;
    use crate::expr::convert_time_zone;
    use crate::hegel::nullable_values;
    use crate::hegel::sub_day_time_units;
    use crate::hegel::time_zones;
    use crate::tests::common::SESSION;
    use crate::tests::common::timestamp_array;

    fn zoned(zone: &str, nullability: Nullability) -> ExtDTypeRef {
        Timestamp::new_with_tz(TimeUnit::Seconds, Some(zone.into()), nullability).erased()
    }

    #[rstest]
    #[case::zoned(
        vec![DType::Extension(zoned("America/New_York", Nullability::NonNullable))],
        "UTC",
        true
    )]
    #[case::naive(
        vec![DType::Extension(
            Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased()
        )],
        "UTC",
        false
    )]
    #[case::invalid_zone(
        vec![DType::Extension(zoned("America/New_York", Nullability::NonNullable))],
        "Not/A/Timezone",
        false
    )]
    #[case::date(
        vec![DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased())],
        "UTC",
        false
    )]
    #[case::no_args(vec![], "UTC", false)]
    fn supports_zoned_timestamps(
        #[case] args: Vec<DType>,
        #[case] time_zone: &str,
        #[case] supported: bool,
    ) {
        let options = ConvertTimeZoneOptions {
            time_zone: time_zone.into(),
        };
        assert_eq!(
            SESSION
                .kernels()
                .supports(&ConvertTimeZone.bind(options), &args),
            supported
        );
    }

    fn check_convert_time_zone_roundtrip(tc: &TestCase) -> VortexResult<()> {
        let source_zone = tc.draw(time_zones());
        let target_zone = tc.draw(time_zones().filter(|&zone| zone != source_zone));
        let unit = tc.draw(sub_day_time_units());
        let (counts, nullability) = tc.draw(nullable_values(gs::integers::<i64>, 4));

        let input = timestamp_array(source_zone, unit, &counts, nullability)?;
        let expected_target = timestamp_array(target_zone, unit, &counts, nullability)?;
        let expected_source = timestamp_array(source_zone, unit, &counts, nullability)?;
        let to_target = Expression::from_proto(
            &convert_time_zone(root(), target_zone).serialize_proto()?,
            &SESSION,
        )?;
        let to_source = Expression::from_proto(
            &convert_time_zone(root(), source_zone).serialize_proto()?,
            &SESSION,
        )?;
        let mut ctx = SESSION.create_execution_ctx();

        assert_execution_paths(
            std::slice::from_ref(&input),
            |inputs| inputs[0].clone().apply(&to_target),
            ExpectedOutcome::Array(expected_target),
            &mut ctx,
        );
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&to_target)?.apply(&to_source),
            ExpectedOutcome::Array(expected_source),
            &mut ctx,
        );

        Ok(())
    }

    #[vortex_hegel::test(print_blob = true)]
    fn test_convert_time_zone_roundtrips_preserved_instants(tc: TestCase) {
        check_convert_time_zone_roundtrip(&tc)
            .vortex_expect("converting timestamp zones must preserve stored instants");
    }

    #[test]
    fn test_convert_time_zone_folds_into_extension_array() -> VortexResult<()> {
        let storage = buffer![0i64, 1, 2].into_array();
        let input = ExtensionArray::try_new(
            zoned("America/New_York", Nullability::NonNullable),
            storage.clone(),
        )?
        .into_array();
        let wrapped = ScalarFnArray::try_new(
            ConvertTimeZone.bind(ConvertTimeZoneOptions {
                time_zone: "UTC".into(),
            }),
            [input],
        )?
        .into_array();

        let optimized = wrapped.optimize_ctx(&SESSION)?;
        assert!(optimized.is::<Extension>());

        let expected =
            ExtensionArray::try_new(zoned("UTC", Nullability::NonNullable), storage)?.into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(optimized, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_convert_time_zone_pushes_into_dictionary_values() -> VortexResult<()> {
        // The null code needs a strict function, and the unused value `1` needs an infallible one.
        let input = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(0)]).into_array(),
            ExtensionArray::try_new(
                zoned("America/New_York", Nullability::NonNullable),
                buffer![0i64, 1].into_array(),
            )?
            .into_array(),
        )?;
        let mut ctx = SESSION.create_execution_ctx();

        let result = input
            .into_array()
            .apply(&convert_time_zone(root(), "UTC"))?
            .execute_until::<Dict>(&mut ctx)?;

        assert!(result.is::<Dict>());
        let expected = ExtensionArray::try_new(
            zoned("UTC", Nullability::Nullable),
            PrimitiveArray::from_option_iter([Some(0i64), None, Some(0)]).into_array(),
        )?;
        assert_arrays_eq!(result, expected.into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_convert_time_zone_derives_stats_for_pruning() -> VortexResult<()> {
        let scope = DType::Extension(zoned("America/New_York", Nullability::Nullable));
        let utc = DType::Extension(zoned("UTC", Nullability::Nullable));
        let bound_root = root().bind(&scope)?;
        let converted = convert_time_zone(root(), "UTC").bind(&scope)?;

        for agg in [
            Min.bind(NumericalAggregateOpts::skip_nans()),
            Max.bind(NumericalAggregateOpts::skip_nans()),
            First.bind(AggEmpty),
            Last.bind(AggEmpty),
        ] {
            let derived = stat_expr(&converted, &agg, &SESSION)
                .vortex_expect("convert_time_zone must derive value-typed stats");
            assert_eq!(derived.dtype(), &utc);
        }

        for agg in [
            NullCount.bind(AggEmpty),
            AllNull.bind(AggEmpty),
            AllNonNull.bind(AggEmpty),
            Count.bind(NumericalAggregateOpts::skip_nans()),
            IsConstant.bind(AggEmpty),
            IsSorted.bind(IsSortedOptions { strict: false }),
            AllNonDistinct.bind(AggEmpty),
            UncompressedSizeInBytes.bind(AggEmpty),
        ] {
            assert_eq!(
                stat_expr(&converted, &agg, &SESSION),
                stat_expr(&bound_root, &agg, &SESSION),
            );
        }

        assert!(
            stat_expr(
                &converted,
                &Sum.bind(NumericalAggregateOpts::skip_nans()),
                &SESSION
            )
            .is_none()
        );

        let target = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Seconds,
                tz: Some("UTC".into()),
            },
            Scalar::try_new(
                DType::Primitive(PType::I64, Nullability::Nullable),
                Some(ScalarValue::from(100i64)),
            )?,
        );
        let cmp_falsifier = gt_eq(convert_time_zone(root(), "UTC"), lit(target))
            .bind(&scope)?
            .falsify(&SESSION)?;
        assert!(cmp_falsifier.is_some());

        Ok(())
    }
}
