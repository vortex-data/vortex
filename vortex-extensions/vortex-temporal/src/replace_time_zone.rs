// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reinterpret timestamp wall times in a different timezone.

use std::fmt;
use std::sync::Arc;

use jiff::Timestamp as JiffTimestamp;
use jiff::tz::AmbiguousOffset;
use jiff::tz::TimeZone;
use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::kernel::SupportsFn;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferMut;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::TimestampOptions;
use crate::datetime::resolve_time_zone as resolve_zone;

/// Timezone replacement options. The ambiguity policy is a UTF-8 expression child.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReplaceTimeZoneOptions {
    /// Destination timezone, or `None` to remove the timezone while preserving wall time.
    pub time_zone: Option<Arc<str>>,
    /// Return null for nonexistent wall times instead of raising an error.
    pub null_on_non_existent: bool,
}

impl fmt::Display for ReplaceTimeZoneOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.time_zone {
            Some(tz) => write!(f, "tz={tz}")?,
            None => write!(f, "tz=none")?,
        }
        write!(f, ", null_on_non_existent={}", self.null_on_non_existent)
    }
}

/// Replace a timestamp's timezone, preserving its local wall time.
///
/// The second child selects `raise`, `earliest`, `latest`, or `null` for ambiguous times.
#[derive(Clone)]
pub struct ReplaceTimeZone;

impl ScalarFnVTable for ReplaceTimeZone {
    type Options = ReplaceTimeZoneOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.replace_time_zone");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::ReplaceTimeZoneOpts {
                time_zone: options.time_zone.as_ref().map(ToString::to_string),
                null_on_non_existent: options.null_on_non_existent,
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let options = pb::ReplaceTimeZoneOpts::decode(metadata)?;
        Ok(ReplaceTimeZoneOptions {
            time_zone: options.time_zone.map(Arc::from),
            null_on_non_existent: options.null_on_non_existent,
        })
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            1 => ChildName::from("ambiguous"),
            _ => unreachable!("Invalid child index {child_idx} for replace_time_zone()"),
        }
    }

    fn reduce<T: ReduceNode>(&self, options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let (value, policy) = (node.child(0), node.child(1));
        let (Some(value), Some(policy)) = (value.as_constant(), policy.as_constant()) else {
            return Ok(None);
        };
        // Fold to a constant so stats pruning sees a bare literal operand. A failing replacement
        // (e.g. a raised ambiguity) is left in place so the error surfaces at execution time.
        Ok(replace_scalar(options, value, policy)
            .ok()
            .map(|scalar| node.new_constant(scalar)))
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input = timestamp_options(&arg_dtypes[0])?;
        if input.unit == TimeUnit::Days {
            vortex_bail!("Timestamp cannot use day units");
        }
        if !matches!(arg_dtypes[1], DType::Utf8(_) | DType::Null) {
            vortex_bail!(
                "replace_time_zone() requires a UTF-8 ambiguity policy, got {}",
                arg_dtypes[1]
            );
        }
        resolve_zone(options.time_zone.as_deref())?;
        // A row's ambiguity policy can request null even for non-nullable children.
        Ok(DType::Extension(
            Timestamp::new_with_tz(input.unit, options.time_zone.clone(), Nullability::Nullable)
                .erased(),
        ))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [_, _] => self.return_dtype(options, args).is_ok(),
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
        let ambiguous = args.get(1)?;
        let dtype =
            self.return_dtype(options, &[input.dtype().clone(), ambiguous.dtype().clone()])?;
        let metadata = timestamp_options(input.dtype())?.clone();
        let source = resolve_zone(metadata.tz.as_deref())?;
        let target = resolve_zone(options.time_zone.as_deref())?;
        let convert = |value, policy: &str| {
            replace(
                value,
                metadata.unit,
                &source,
                &target,
                policy,
                options.null_on_non_existent,
            )
        };

        // Policies are validated per row, so the constant path must not raise without rows.
        if args.row_count() == 0 {
            return Ok(Canonical::empty(&dtype).into_array());
        }
        if let (Some(value), Some(policy)) = (input.as_constant(), ambiguous.as_constant()) {
            let scalar = replace_scalar(options, value, policy)?;
            return Ok(ConstantArray::new(scalar, args.row_count()).into_array());
        }

        if matches!(ambiguous.dtype(), DType::Null) {
            return Ok(ConstantArray::new(Scalar::null(dtype), args.row_count()).into_array());
        }
        let input = input.execute::<ExtensionArray>(ctx)?;
        let storage = input
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let values = storage.to_buffer::<i64>();
        let valid = storage.validity()?.execute_mask(values.len(), ctx)?;
        let policies = ambiguous.execute::<VarBinViewArray>(ctx)?;
        let policies_valid = policies.validity()?.execute_mask(values.len(), ctx)?;
        let mut output = BufferMut::<i64>::with_capacity(values.len());
        let mut output_valid = BitBufferMut::with_capacity(values.len());
        for (i, ((value, valid), policy_valid)) in values
            .iter()
            .zip(valid.iter())
            .zip(policies_valid.iter())
            .enumerate()
        {
            let replaced = if valid && policy_valid {
                let bytes = policies.bytes_at(i);
                // SAFETY: policies has Utf8 dtype and this row is valid.
                let policy = unsafe { std::str::from_utf8_unchecked(&bytes) };
                convert(*value, policy)?
            } else {
                None
            };
            output.push(replaced.unwrap_or_default());
            output_valid.append(replaced.is_some());
        }
        let DType::Extension(ext) = dtype else {
            unreachable!()
        };
        let storage = PrimitiveArray::new(
            output.freeze(),
            Validity::from_bit_buffer(output_valid.freeze(), Nullability::Nullable),
        )
        .into_array();
        Ok(ExtensionArray::new(ext, storage).into_array())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// Replace the timezone of a single timestamp scalar using a scalar ambiguity policy.
fn replace_scalar(
    options: &ReplaceTimeZoneOptions,
    value: &Scalar,
    policy: &Scalar,
) -> VortexResult<Scalar> {
    let DType::Extension(ext) =
        ReplaceTimeZone.return_dtype(options, &[value.dtype().clone(), policy.dtype().clone()])?
    else {
        unreachable!("replace_time_zone() returns a timestamp")
    };
    let metadata = timestamp_options(value.dtype())?;
    let result = if value.is_null() || policy.is_null() {
        None
    } else {
        let storage = value.as_extension().to_storage_scalar();
        let policy = policy
            .as_utf8()
            .value()
            .ok_or_else(|| vortex_err!("Missing ambiguity policy"))?;
        replace(
            i64::try_from(&storage)?,
            metadata.unit,
            &resolve_zone(metadata.tz.as_deref())?,
            &resolve_zone(options.time_zone.as_deref())?,
            policy.as_str(),
            options.null_on_non_existent,
        )?
    };
    let storage = result.map_or_else(
        || Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
        |v| Scalar::primitive(v, Nullability::Nullable),
    );
    Scalar::try_extension_ref(ext, storage)
}

fn timestamp_options(dtype: &DType) -> VortexResult<&TimestampOptions> {
    if let DType::Extension(ext) = dtype
        && let Some(options) = ext.metadata_opt::<Timestamp>()
    {
        return Ok(options);
    }
    vortex_bail!("replace_time_zone() requires Timestamp, got {dtype}")
}

fn replace(
    value: i64,
    unit: TimeUnit,
    source: &TimeZone,
    target: &TimeZone,
    policy: &str,
    null_on_non_existent: bool,
) -> VortexResult<Option<i64>> {
    if !matches!(policy, "raise" | "earliest" | "latest" | "null") {
        vortex_bail!(
            "Invalid ambiguity policy {policy:?}: expected raise, earliest, latest, or null"
        );
    }
    // Convert first so the same-timezone shortcut cannot pass values outside jiff's range through.
    let timestamp = match unit {
        TimeUnit::Seconds => JiffTimestamp::from_second(value),
        TimeUnit::Milliseconds => JiffTimestamp::from_millisecond(value),
        TimeUnit::Microseconds => JiffTimestamp::from_microsecond(value),
        TimeUnit::Nanoseconds => JiffTimestamp::from_nanosecond(i128::from(value)),
        TimeUnit::Days => vortex_bail!("Timestamp cannot use day units"),
    }
    .map_err(|error| {
        VortexError::from(error)
            .with_context(format!("replace_time_zone() cannot convert {value}{unit}"))
    })?;
    // Keeping the same timezone does not introduce a new ambiguity to reject.
    if source == target && policy == "raise" {
        return Ok(Some(value));
    }
    let wall_time = source.to_datetime(timestamp);
    let ambiguous = target.to_ambiguous_timestamp(wall_time);
    let timestamp = match ambiguous.offset() {
        AmbiguousOffset::Unambiguous { .. } => ambiguous.unambiguous()?,
        AmbiguousOffset::Gap { .. } if null_on_non_existent => return Ok(None),
        AmbiguousOffset::Gap { .. } => ambiguous.unambiguous()?,
        AmbiguousOffset::Fold { .. } => match policy {
            "earliest" => ambiguous.earlier()?,
            "latest" => ambiguous.later()?,
            "null" => return Ok(None),
            _ => ambiguous.unambiguous()?,
        },
    };
    Ok(Some(match unit {
        TimeUnit::Seconds => timestamp.as_second(),
        TimeUnit::Milliseconds => timestamp.as_millisecond(),
        TimeUnit::Microseconds => timestamp.as_microsecond(),
        TimeUnit::Nanoseconds => i64::try_from(timestamp.as_nanosecond())
            .map_err(|e| vortex_err!("Timestamp overflow: {e}"))?,
        TimeUnit::Days => unreachable!(),
    }))
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use hegel::Generator;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_aggregates::null_count::null_count;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTable;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::scalar_fn::builtin::literal::Literal;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::get_item;
    use vortex_expr::lit;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;

    use super::ReplaceTimeZone;
    use super::ReplaceTimeZoneOptions;
    use super::replace;
    use super::resolve_zone;
    use crate::datetime::Date;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::replace_time_zone;
    use crate::hegel::nullable_values;
    use crate::hegel::sub_day_time_units;
    use crate::hegel::time_zones;
    use crate::tests::common::SESSION;
    use crate::tests::common::timestamp_array;

    fn timestamp() -> DType {
        DType::Extension(Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased())
    }

    fn utf8() -> DType {
        DType::Utf8(Nullability::NonNullable)
    }

    #[rstest]
    #[case::utf8_policy(vec![timestamp(), utf8()], Some("America/New_York"), true)]
    #[case::null_policy(vec![timestamp(), DType::Null], None, true)]
    #[case::invalid_zone(vec![timestamp(), utf8()], Some("Not/A/Timezone"), false)]
    #[case::i32_policy(
        vec![timestamp(), DType::Primitive(PType::I32, Nullability::NonNullable)],
        None,
        false
    )]
    #[case::date(
        vec![
            DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased()),
            utf8(),
        ],
        None,
        false
    )]
    #[case::one_arg(vec![timestamp()], None, false)]
    fn supports_timestamp_and_policy(
        #[case] args: Vec<DType>,
        #[case] time_zone: Option<&str>,
        #[case] supported: bool,
    ) {
        let options = ReplaceTimeZoneOptions {
            time_zone: time_zone.map(Into::into),
            null_on_non_existent: false,
        };
        assert_eq!(
            SESSION
                .kernels()
                .supports(&ReplaceTimeZone.bind(options), &args),
            supported
        );
    }

    fn winter_offset_seconds(zone: &str) -> i64 {
        match zone {
            "UTC" => 0,
            "America/New_York" => -18_000,
            "Asia/Tokyo" => 32_400,
            _ => unreachable!("generated timezone must have a known winter offset"),
        }
    }

    fn check_replace_time_zone_roundtrip(tc: &TestCase) -> VortexResult<()> {
        let source_zone = tc.draw(time_zones());
        let target_zone = tc.draw(time_zones().filter(|&zone| zone != source_zone));
        let unit = tc.draw(sub_day_time_units());
        let units_per_second = 1_000_000_000 / unit.nanos_per_unit();
        // The mid-January window stays away from DST transitions in all generated zones.
        let winter_instant = move || {
            gs::integers::<i64>()
                .min_value(-3_600 * units_per_second)
                .max_value(3_600 * units_per_second - 1)
                .map(move |delta| 1_705_320_000 * units_per_second + delta)
        };
        let (values, nullability) = tc.draw(nullable_values(winter_instant, 4));

        let input = timestamp_array(source_zone, unit, &values, nullability)?;
        let adjustment = (winter_offset_seconds(source_zone) - winter_offset_seconds(target_zone))
            * units_per_second;
        let target_values = values
            .iter()
            .map(|value| value.map(|value| value + adjustment))
            .collect::<Vec<_>>();
        let expected_target =
            timestamp_array(target_zone, unit, &target_values, Nullability::Nullable)?;
        let expected = timestamp_array(source_zone, unit, &values, Nullability::Nullable)?;
        let target_dtype = DType::Extension(
            Timestamp::new_with_tz(unit, Some(target_zone.into()), Nullability::Nullable).erased(),
        );
        let options = |time_zone: &str| ReplaceTimeZoneOptions {
            time_zone: Some(time_zone.into()),
            null_on_non_existent: false,
        };
        let to_target = Expression::from_proto(
            &replace_time_zone(root(), lit("raise"), options(target_zone)).serialize_proto()?,
            &SESSION,
        )?;
        let to_source = Expression::from_proto(
            &replace_time_zone(root(), lit("raise"), options(source_zone)).serialize_proto()?,
            &SESSION,
        )?;
        let mut ctx = SESSION.create_execution_ctx();

        assert_execution_paths(
            std::slice::from_ref(&input),
            |inputs| {
                let changed = inputs[0].clone().apply(&to_target)?;
                assert_eq!(changed.dtype(), &target_dtype);
                Ok(changed)
            },
            ExpectedOutcome::Array(expected_target),
            &mut ctx,
        );
        assert_execution_paths(
            &[input],
            |inputs| {
                let changed = inputs[0].clone().apply(&to_target)?;
                assert_eq!(changed.dtype(), &target_dtype);
                changed.apply(&to_source)
            },
            ExpectedOutcome::Array(expected),
            &mut ctx,
        );

        Ok(())
    }

    #[vortex_hegel::test(print_blob = true)]
    fn test_replace_time_zone_roundtrips_unambiguous_wall_times(tc: TestCase) {
        check_replace_time_zone_roundtrip(&tc)
            .vortex_expect("unambiguous wall-time replacement must roundtrip across zones");
    }

    #[test]
    fn resolves_folds_and_gaps_separately() -> VortexResult<()> {
        let utc = resolve_zone(None)?;
        let new_york = resolve_zone(Some("America/New_York"))?;
        let fold = "2024-11-03T01:30:00Z"
            .parse::<jiff::Timestamp>()?
            .as_second();
        let gap = "2024-03-10T02:30:00Z"
            .parse::<jiff::Timestamp>()?
            .as_second();
        let convert = |value, policy, null_on_non_existent| {
            replace(
                value,
                TimeUnit::Seconds,
                &utc,
                &new_york,
                policy,
                null_on_non_existent,
            )
        };
        assert_eq!(convert(fold, "earliest", false)?, Some(fold + 14_400));
        assert_eq!(convert(fold, "latest", false)?, Some(fold + 18_000));
        assert_eq!(convert(fold, "null", false)?, None);
        assert!(convert(fold, "raise", false).is_err());
        assert_eq!(convert(gap, "raise", true)?, None);
        // Ambiguity policies must not resolve nonexistent wall times.
        assert!(convert(gap, "earliest", false).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_policy_and_timestamp_overflow() -> VortexResult<()> {
        let utc = resolve_zone(None)?;
        assert!(replace(0, TimeUnit::Seconds, &utc, &utc, "invalid", false).is_err());
        let new_york = resolve_zone(Some("America/New_York"))?;
        assert!(
            replace(
                i64::MAX,
                TimeUnit::Nanoseconds,
                &utc,
                &new_york,
                "raise",
                false
            )
            .is_err()
        );
        assert!(resolve_zone(Some("Not/A/Timezone")).is_err());
        assert!(resolve_zone(Some("+99:00")).is_err());
        assert!(resolve_zone(Some("-05:60")).is_err());
        Ok(())
    }

    #[rstest]
    #[case(None, false)]
    #[case(Some("America/New_York"), true)]
    fn options_round_trip(
        #[case] time_zone: Option<&str>,
        #[case] null_on_non_existent: bool,
    ) -> VortexResult<()> {
        let options = ReplaceTimeZoneOptions {
            time_zone: time_zone.map(Into::into),
            null_on_non_existent,
        };
        let metadata = ReplaceTimeZone.serialize(&options)?.unwrap();
        assert_eq!(ReplaceTimeZone.deserialize(&metadata, &SESSION)?, options);
        Ok(())
    }

    #[rstest]
    #[case(None, Some("UTC"), 0)]
    #[case(Some("+01:00"), None, 3_600)]
    #[case(Some("-05:30"), None, -19_800)]
    #[case(None, Some("+05:30"), -19_800)]
    #[case(Some("+01:00"), Some("-05:30"), 23_400)]
    fn simplify_folds_literal_input(
        #[case] source: Option<&str>,
        #[case] target: Option<&str>,
        #[case] offset_seconds: i64,
    ) -> VortexResult<()> {
        let timestamp = |tz: Option<&str>| {
            Timestamp::new_with_tz(
                TimeUnit::Microseconds,
                tz.map(Into::into),
                Nullability::Nullable,
            )
            .erased()
        };
        let micros = Scalar::primitive(1_704_153_600_000_000i64, Nullability::Nullable);
        let expr = replace_time_zone(
            lit(Scalar::extension_ref(timestamp(source), micros)),
            lit("raise"),
            ReplaceTimeZoneOptions {
                time_zone: target.map(Into::into),
                null_on_non_existent: false,
            },
        );
        let scope = DType::Struct(StructFields::empty(), Nullability::NonNullable);
        let optimized = expr.bind(&scope)?.optimize()?;

        // Stats pruning only matches bare literal operands, so the replacement must fold.
        let scalar = optimized
            .as_opt::<Literal>()
            .ok_or_else(|| vortex_err!("expected a bare literal, got {optimized}"))?;
        assert_eq!(
            scalar,
            &Scalar::extension_ref(
                timestamp(target),
                Scalar::primitive(
                    1_704_153_600_000_000i64 + offset_seconds * 1_000_000,
                    Nullability::Nullable,
                ),
            )
        );
        assert_eq!(scalar.dtype(), &DType::Extension(timestamp(target)));
        Ok(())
    }

    #[test]
    fn applies_per_row_policies_and_nulls() -> VortexResult<()> {
        let timestamp = |tz: Option<&str>| {
            Timestamp::new_with_tz(
                TimeUnit::Microseconds,
                tz.map(Into::into),
                Nullability::Nullable,
            )
            .erased()
        };
        // 2024-11-03 01:30 occurs twice in New York.
        let fold = 1_730_597_400_000_000i64;
        let hour = 3_600_000_000i64;
        let input = ExtensionArray::new(
            timestamp(None),
            PrimitiveArray::from_option_iter([
                Some(fold),
                Some(fold),
                Some(fold),
                Some(fold),
                None,
            ])
            .into_array(),
        );
        let policies = VarBinViewArray::from_iter_nullable_str([
            Some("earliest"),
            Some("latest"),
            Some("null"),
            None,
            Some("raise"),
        ]);
        let array =
            StructArray::from_fields(&[("t", input.into_array()), ("p", policies.into_array())])?
                .into_array();
        let result = array.apply(&replace_time_zone(
            get_item("t", root()),
            get_item("p", root()),
            ReplaceTimeZoneOptions {
                time_zone: Some("America/New_York".into()),
                null_on_non_existent: false,
            },
        ))?;

        let expected = ExtensionArray::new(
            timestamp(Some("America/New_York")),
            PrimitiveArray::from_option_iter([
                Some(fold + 4 * hour),
                Some(fold + 5 * hour),
                None,
                None,
                None,
            ])
            .into_array(),
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    /// Array execution folds a literal replacement like the expression optimizer does, so a
    /// comparison against the resulting null skips its fallible operand on both paths.
    #[test]
    fn array_execution_folds_literal_input_before_null_comparison() -> VortexResult<()> {
        let naive = Timestamp::new(TimeUnit::Microseconds, Nullability::Nullable).erased();
        let options = ReplaceTimeZoneOptions {
            time_zone: Some("America/New_York".into()),
            null_on_non_existent: false,
        };
        // 2024-03-10 02:30 does not exist in New York, so replacing its timezone raises.
        let input = ExtensionArray::new(
            naive.clone(),
            PrimitiveArray::from_option_iter([Some(1_710_037_800_000_000i64)]).into_array(),
        )
        .into_array();
        let fallible = replace_time_zone(root(), lit("raise"), options.clone());
        let mut ctx = SESSION.create_execution_ctx();
        assert!(
            input
                .clone()
                .apply(&fallible)?
                .execute::<Canonical>(&mut ctx)
                .is_err()
        );

        let null = replace_time_zone(
            lit(Scalar::null(DType::Extension(naive))),
            lit("raise"),
            options,
        );
        let expr = vortex_expr::gt(fallible, null);
        let expected = ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), 1);
        let optimized = expr.bind(input.dtype())?.optimize_recursive()?;
        assert_arrays_eq!(input.clone().apply_bound(&optimized)?, expected, &mut ctx);
        assert_arrays_eq!(input.apply(&expr)?, expected, &mut ctx);
        Ok(())
    }

    /// Strict null reduction folds `replace_time_zone` when the policy is a null constant without
    /// evaluating a fallible input expression.
    #[test]
    fn null_policy_skips_fallible_input() -> VortexResult<()> {
        let naive = Timestamp::new(TimeUnit::Microseconds, Nullability::Nullable).erased();
        let options = ReplaceTimeZoneOptions {
            time_zone: Some("America/New_York".into()),
            null_on_non_existent: false,
        };
        let input = ExtensionArray::new(
            naive,
            PrimitiveArray::from_option_iter([Some(1_710_037_800_000_000i64)]).into_array(),
        )
        .into_array();
        let fallible = replace_time_zone(root(), lit("raise"), options.clone());
        let expr = replace_time_zone(
            fallible,
            lit(Scalar::null(DType::Utf8(Nullability::Nullable))),
            options,
        );
        let expected = ConstantArray::new(
            Scalar::null(DType::Extension(
                Timestamp::new_with_tz(
                    TimeUnit::Microseconds,
                    Some("America/New_York".into()),
                    Nullability::Nullable,
                )
                .erased(),
            )),
            1,
        );
        let mut ctx = SESSION.create_execution_ctx();
        let optimized = expr.bind(input.dtype())?.optimize_recursive()?;
        assert_arrays_eq!(input.clone().apply_bound(&optimized)?, expected, &mut ctx);
        assert_arrays_eq!(input.apply(&expr)?, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn constant_arguments_over_no_rows_do_not_evaluate_policy() -> VortexResult<()> {
        let value = Scalar::extension_ref(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
            Scalar::primitive(0i64, Nullability::NonNullable),
        );
        let expr = replace_time_zone(
            lit(value),
            lit("invalid"),
            ReplaceTimeZoneOptions {
                time_zone: Some("America/New_York".into()),
                null_on_non_existent: false,
            },
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = PrimitiveArray::from_iter(Vec::<i64>::new())
            .into_array()
            .apply(&expr)?;

        // With no rows, no row can carry the invalid policy, matching the per-row path.
        assert_eq!(null_count(&result, &mut ctx)?, 0);
        let expected = ExtensionArray::new(
            Timestamp::new_with_tz(
                TimeUnit::Milliseconds,
                Some("America/New_York".into()),
                Nullability::Nullable,
            )
            .erased(),
            PrimitiveArray::from_option_iter(Vec::<Option<i64>>::new()).into_array(),
        );
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::end_of_9999(TimeUnit::Microseconds, 253_402_214_400_000_000)]
    #[case::storage_min(TimeUnit::Seconds, i64::MIN)]
    fn rejects_timestamps_beyond_jiff_range(
        #[case] unit: TimeUnit,
        #[case] value: i64,
        #[values(None, Some("America/New_York"))] target: Option<&str>,
    ) -> VortexResult<()> {
        let input = ExtensionArray::new(
            Timestamp::new(unit, Nullability::Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(0i64), Some(value)]).into_array(),
        );
        let expr = replace_time_zone(
            root(),
            lit("raise"),
            ReplaceTimeZoneOptions {
                time_zone: target.map(Into::into),
                null_on_non_existent: false,
            },
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = input
            .into_array()
            .apply(&expr)
            .and_then(|array| array.execute::<Canonical>(&mut ctx));
        let error = result.unwrap_err();
        assert!(error.to_string().contains("cannot convert"), "{error}");
        assert!(
            error
                .source()
                .is_some_and(|source| source.is::<jiff::Error>())
        );

        let control = ExtensionArray::new(
            Timestamp::new(unit, Nullability::Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(0i64)]).into_array(),
        );
        control
            .into_array()
            .apply(&expr)?
            .execute::<Canonical>(&mut ctx)?;

        Ok(())
    }
}
