// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Filter;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::filter::FilterReduceAdaptor;
use vortex_array::arrays::scalar_fn::AnyScalarFn;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::dtype::DType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::mask::MaskReduceAdaptor;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_functions::between::Between;
use vortex_session::VortexSession;
use vortex_temporal::convert_time_zone::ConvertTimeZone;
use vortex_temporal::datetime::Timestamp;

use crate::DateTimeParts;
use crate::array::DateTimePartsArraySlotsExt;
use crate::timestamp;
pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Filter, DateTimeParts, const { &DTPFilterPushDownRule });
    kernels.register_reduce_parent_rule(
        AnyScalarFn,
        DateTimeParts,
        const { &DTPComparisonPushDownRule },
    );
    kernels.register_reduce_parent_rule(
        Cast,
        DateTimeParts,
        const { &CastReduceAdaptor(DateTimeParts) },
    );
    kernels.register_reduce_parent_rule(
        ConvertTimeZone,
        DateTimeParts,
        const { &DTPConvertTimeZoneRule },
    );
    kernels.register_reduce_parent_rule(
        Filter,
        DateTimeParts,
        const { &FilterReduceAdaptor(DateTimeParts) },
    );
    kernels.register_reduce_parent_rule(
        MaskFn,
        DateTimeParts,
        const { &MaskReduceAdaptor(DateTimeParts) },
    );
    kernels.register_reduce_parent_rule(
        Slice,
        DateTimeParts,
        const { &SliceReduceAdaptor(DateTimeParts) },
    );
}

/// Push the filter into the days column of a date time parts, we could extend this to other fields
/// but its less clear if that is beneficial.
#[derive(Debug)]
struct DTPFilterPushDownRule;

impl ArrayParentReduceRule<DateTimeParts> for DTPFilterPushDownRule {
    type Parent = Filter;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, DateTimeParts>,
        parent: ArrayView<'_, Filter>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0);

        if !child.seconds().is::<Constant>() || !child.subseconds().is::<Constant>() {
            return Ok(None);
        }

        DateTimeParts::try_new(
            child.dtype().clone(),
            child.days().clone().filter(parent.filter_mask().clone())?,
            ConstantArray::new(
                child
                    .seconds()
                    .as_constant()
                    .vortex_expect("constant")
                    .clone(),
                parent.filter_mask().true_count(),
            )
            .into_array(),
            ConstantArray::new(
                child
                    .subseconds()
                    .as_constant()
                    .vortex_expect("constant")
                    .clone(),
                parent.filter_mask().true_count(),
            )
            .into_array(),
        )
        .map(|x| Some(x.into_array()))
    }
}

/// Re-tags a [`DateTimeParts`] array in place when converting its time zone.
///
/// The stored parts split the UTC instant rather than the local clock time, so changing the time
/// zone leaves every part unchanged and updates only the dtype. Without this rule,
/// [`ConvertTimeZone`] decodes the array to a canonical extension array and prevents downstream
/// comparisons from using [`DateTimeParts`] kernels and [`DTPComparisonPushDownRule`].
#[derive(Debug)]
struct DTPConvertTimeZoneRule;

impl ArrayParentReduceRule<DateTimeParts> for DTPConvertTimeZoneRule {
    type Parent = ExactScalarFn<ConvertTimeZone>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, DateTimeParts>,
        parent: ScalarFnArrayView<'_, ConvertTimeZone>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0);

        DateTimeParts::try_new(
            parent.dtype().clone(),
            child.days().clone(),
            child.seconds().clone(),
            child.subseconds().clone(),
        )
        .map(|array| Some(array.into_array()))
    }
}

/// Push down comparison operators (Compare and Between) to the days column when both seconds
/// and subseconds are constant zero on both sides of the comparison.
///
/// When a DateTimeParts array has constant zero for seconds and subseconds, and is being
/// compared against a constant timestamp that also has zero seconds and subseconds,
/// we can push the comparison down to just compare the days.
///
/// For example: `dtp <= 2013-07-31` where dtp has seconds=0 and subseconds=0,
/// and the RHS timestamp is exactly at midnight (no time component),
/// becomes: `dtp.days <= 15917` (the day number for 2013-07-31).
#[derive(Debug)]
struct DTPComparisonPushDownRule;

impl ArrayParentReduceRule<DateTimeParts> for DTPComparisonPushDownRule {
    type Parent = AnyScalarFn;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, DateTimeParts>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only handle comparison operations (Compare or Between)
        if !parent.scalar_fn().is::<Compare>() && !parent.scalar_fn().is::<Between>() {
            return Ok(None);
        }

        // Check that DTP's seconds and subseconds are constant zero
        if !is_constant_zero(child.seconds()) || !is_constant_zero(child.subseconds()) {
            return Ok(None);
        }

        let days = child.days();

        // Build new children: replace DTP with days, replace constant timestamps with days constants
        let mut new_children = Vec::with_capacity(parent.nchildren());
        for (idx, c) in parent.iter_children().enumerate() {
            if idx == child_idx {
                // This is the DTP child - replace with days
                new_children.push(days.clone());
            } else {
                // Must be a constant timestamp at midnight
                let Some(days_value) = try_extract_days_constant(c) else {
                    return Ok(None);
                };
                let len = days.len();

                // Keep the nullability of the replaced constant, so the rewritten comparison has
                // the same result dtype as the original.
                let target_dtype = days.dtype().with_nullability(c.dtype().nullability());

                // A valid timestamp literal's days can fall outside the compressed child's range.
                // Decline the rewrite so the comparison kernel can handle that bound.
                let Ok(days_scalar) = Scalar::from(days_value).cast(&target_dtype) else {
                    return Ok(None);
                };
                new_children.push(ConstantArray::new(days_scalar, len).into_array());
            }
        }

        let result = ScalarFnArray::try_new(parent.scalar_fn().clone(), new_children)?.into_array();

        Ok(Some(result))
    }
}

/// Try to extract the days value from a constant timestamp.
/// Returns None if the constant is not a timestamp or has non-zero seconds/subseconds.
fn try_extract_days_constant(array: &ArrayRef) -> Option<i64> {
    let constant = array.as_constant()?;

    // Extract the timestamp value
    let timestamp = constant
        .as_extension()
        .to_storage_scalar()
        .as_primitive()
        .as_::<i64>()?;

    // Get the time unit from the dtype
    let DType::Extension(ext_dtype) = constant.dtype() else {
        return None;
    };

    let options = ext_dtype.metadata::<Timestamp>();
    let ts_parts = timestamp::split(timestamp, options.unit).ok()?;

    // Only allow pushdown if seconds and subseconds are zero
    if ts_parts.seconds != 0 || ts_parts.subseconds != 0 {
        return None;
    }

    Some(ts_parts.days)
}

/// Check if an array is a constant with value zero.
fn is_constant_zero(array: &ArrayRef) -> bool {
    array
        .as_opt::<Constant>()
        .is_some_and(|c| c.scalar().is_zero() == Some(true))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::FilterArray;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_temporal::arrays::TemporalArray;
    use vortex_temporal::convert_time_zone::ConvertTimeZoneOptions;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::TimestampOptions;

    use super::*;
    use crate::DateTimeParts;
    use crate::DateTimePartsArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    const SECONDS_PER_DAY: i64 = 86400;

    /// Create a DTP array with the given day values (all at midnight).
    fn dtp_at_midnight(days: &[i64], time_unit: TimeUnit) -> DateTimePartsArray {
        let multiplier = match time_unit {
            TimeUnit::Seconds => 1,
            TimeUnit::Milliseconds => 1_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Days => panic!("Days not supported"),
        };
        let timestamps: Vec<i64> = days
            .iter()
            .map(|d| d * SECONDS_PER_DAY * multiplier)
            .collect();
        let buffer: Buffer<i64> = timestamps.into();
        let temporal = TemporalArray::new_timestamp(
            PrimitiveArray::new(buffer, Validity::NonNullable).into_array(),
            time_unit,
            None,
        );
        DateTimeParts::try_from_temporal(temporal, &mut SESSION.create_execution_ctx())
            .vortex_expect("TemporalArray must produce valid DateTimeParts")
    }

    /// Create a constant timestamp scalar at midnight for the given day.
    fn midnight_constant(day: i64, time_unit: TimeUnit, len: usize) -> ArrayRef {
        let multiplier = match time_unit {
            TimeUnit::Seconds => 1,
            TimeUnit::Milliseconds => 1_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Days => panic!("Days not supported"),
        };
        let timestamp = day * SECONDS_PER_DAY * multiplier;
        let scalar = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: time_unit,
                tz: None,
            },
            timestamp.into(),
        );
        ConstantArray::new(scalar, len).into_array()
    }

    /// Create a constant timestamp scalar with non-midnight time.
    fn non_midnight_constant(day: i64, seconds: i64, time_unit: TimeUnit, len: usize) -> ArrayRef {
        let multiplier = match time_unit {
            TimeUnit::Seconds => 1,
            TimeUnit::Milliseconds => 1_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Days => panic!("Days not supported"),
        };
        let timestamp = (day * SECONDS_PER_DAY + seconds) * multiplier;
        let scalar = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: time_unit,
                tz: None,
            },
            timestamp.into(),
        );
        ConstantArray::new(scalar, len).into_array()
    }

    #[test]
    fn test_convert_time_zone_keeps_days_comparison() -> VortexResult<()> {
        let zoned = |tz: &str| {
            DType::Extension(
                Timestamp::new_with_tz(
                    TimeUnit::Microseconds,
                    Some(tz.into()),
                    Nullability::NonNullable,
                )
                .erased(),
            )
        };

        let new_york = DateTimeParts::try_new(
            zoned("America/New_York"),
            PrimitiveArray::from_iter([19_000i64, 19_001, 19_002]).into_array(),
            ConstantArray::new(0i64, 3).into_array(),
            ConstantArray::new(0i64, 3).into_array(),
        )?;
        let utc = ScalarFnArray::try_new(
            ConvertTimeZone.bind(ConvertTimeZoneOptions {
                time_zone: "UTC".into(),
            }),
            [new_york.into_array()],
        )?
        .into_array();
        let midnight = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Microseconds,
                tz: Some("UTC".into()),
            },
            (19_001 * SECONDS_PER_DAY * 1_000_000).into(),
        );
        let comparison = Compare::try_new(
            utc,
            ConstantArray::new(midnight, 3).into_array(),
            CompareOperator::Gte,
            CompareMode::TOTAL_ORDER,
        )?
        .into_array();

        // The time zone conversion folds into the DTP dtype, so the comparison reaches `days`.
        let optimized = comparison.optimize_ctx(&SESSION)?;
        assert!(
            optimized
                .nth_child(0)
                .is_some_and(|child| child.is::<Primitive>())
        );

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([false, true, true]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_days_constant_outside_i32_days() {
        let days = i64::from(i32::MAX) + 1;
        let constant = midnight_constant(days, TimeUnit::Seconds, 1);
        assert_eq!(try_extract_days_constant(&constant), Some(days));
    }

    #[rstest]
    #[case::lt(CompareOperator::Lt, true)]
    #[case::lte(CompareOperator::Lte, true)]
    #[case::eq(CompareOperator::Eq, false)]
    #[case::not_eq(CompareOperator::NotEq, true)]
    #[case::gt(CompareOperator::Gt, false)]
    #[case::gte(CompareOperator::Gte, false)]
    fn test_midnight_comparison_beyond_narrowed_days(
        #[case] op: CompareOperator,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let narrowed = DateTimeParts::try_new(
            DType::Extension(
                Timestamp::new(TimeUnit::Microseconds, Nullability::NonNullable).erased(),
            ),
            PrimitiveArray::from_iter([20_000u16, 20_001]).into_array(),
            ConstantArray::new(0u8, 2).into_array(),
            ConstantArray::new(0u8, 2).into_array(),
        )?;

        // Midnight on 9999-12-31 UTC, beyond the narrowed days child's range.
        let constant = midnight_constant(2_932_896, TimeUnit::Microseconds, 2);
        let comparison = Compare::try_new(
            narrowed.into_array(),
            constant,
            op,
            CompareMode::TOTAL_ORDER,
        )?
        .into_array();

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            comparison.optimize_ctx(&SESSION)?,
            BoolArray::from_iter([expected, expected]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_midnight_binary_comparison() {
        // DTP with days [0, 1, 2] at midnight
        let dtp = dtp_at_midnight(&[0, 1, 2], TimeUnit::Seconds);
        let len = dtp.len();

        // Compare: dtp <= day 1 (midnight)
        let constant = midnight_constant(1, TimeUnit::Seconds, len);
        let comparison = Compare::try_new(
            dtp.into_array(),
            constant,
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap()
        .into_array();

        // Optimize should push down to days
        let optimized = comparison.optimize_ctx(&SESSION).unwrap();

        // Verify correctness: days [0, 1, 2] <= 1 should give [true, true, false]
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([true, true, false]),
            &mut ctx
        );
    }

    #[test]
    fn test_midnight_between() {
        // DTP with days [0, 1, 2, 3, 4] at midnight
        let dtp = dtp_at_midnight(&[0, 1, 2, 3, 4], TimeUnit::Seconds);
        let len = dtp.len();

        // Between: 1 <= dtp <= 3
        let lower = midnight_constant(1, TimeUnit::Seconds, len);
        let upper = midnight_constant(3, TimeUnit::Seconds, len);

        let between = Between::try_new(
            dtp.into_array(),
            lower,
            upper,
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
        )
        .unwrap()
        .into_array();

        // Optimize should push down to days
        let optimized = between.optimize_ctx(&SESSION).unwrap();

        // Verify correctness: days [0, 1, 2, 3, 4] between 1 and 3 should give [false, true, true, true, false]
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([false, true, true, true, false]),
            &mut ctx
        );
    }

    /// Create a non-nullable DTP array at midnight with constant-zero seconds and subseconds.
    fn dtp_constant_zero_parts(days: &[i32]) -> VortexResult<ArrayRef> {
        let dtype = midnight_constant(0, TimeUnit::Seconds, 1)
            .dtype()
            .as_nonnullable();
        let len = days.len();

        Ok(DateTimeParts::try_new(
            dtype,
            PrimitiveArray::new(Buffer::copy_from(days), Validity::NonNullable).into_array(),
            ConstantArray::new(0u8, len).into_array(),
            ConstantArray::new(0u8, len).into_array(),
        )?
        .into_array())
    }

    #[test]
    fn test_binary_comparison_pushdown_nullable_constant() -> VortexResult<()> {
        let dtp = dtp_constant_zero_parts(&[0, 1, 2])?;
        let scalar = midnight_constant(1, TimeUnit::Seconds, 1)
            .as_constant()
            .vortex_expect("midnight_constant must be constant")
            .clone()
            .into_nullable();
        let constant = ConstantArray::new(scalar, dtp.len()).into_array();
        let comparison = Compare::try_new(
            dtp,
            constant,
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
        )?
        .into_array();

        let optimized = comparison.optimize_ctx(&SESSION)?;
        assert_eq!(optimized.dtype(), comparison.dtype());

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([Some(true), Some(true), Some(false)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_comparison_with_non_midnight_constant() {
        // DTP with days [0, 1, 2] at midnight
        let dtp = dtp_at_midnight(&[0, 1, 2], TimeUnit::Seconds);
        let len = dtp.len();

        // Compare against non-midnight constant (day 1 at noon)
        let constant = non_midnight_constant(1, 43200, TimeUnit::Seconds, len);
        let comparison = Compare::try_new(
            dtp.into_array(),
            constant,
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap()
        .into_array();

        // Optimize should NOT push down (constant has non-zero seconds)
        let optimized = comparison.optimize_ctx(&SESSION).unwrap();

        // days [0, 1, 2] at midnight <= day 1 at noon: [true, true, false]
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([true, true, false]),
            &mut ctx
        );
    }

    #[test]
    fn test_comparison_with_non_zero_dtp_seconds() {
        // Create a DTP with non-zero seconds (not at midnight)
        let timestamps: Buffer<i64> = vec![
            3600,                       // day 0 + 1 hour
            SECONDS_PER_DAY + 3600,     // day 1 + 1 hour
            2 * SECONDS_PER_DAY + 3600, // day 2 + 1 hour
        ]
        .into();
        let temporal = TemporalArray::new_timestamp(
            PrimitiveArray::new(timestamps, Validity::NonNullable).into_array(),
            TimeUnit::Seconds,
            None,
        );
        let mut ctx = SESSION.create_execution_ctx();
        let dtp = DateTimeParts::try_from_temporal(temporal, &mut ctx).unwrap();
        let len = dtp.len();

        // Compare against midnight constant
        let constant = midnight_constant(1, TimeUnit::Seconds, len);
        let comparison = Compare::try_new(
            dtp.into_array(),
            constant,
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap()
        .into_array();

        // Should still compute correctly (just not optimized via pushdown)
        let optimized = comparison.optimize_ctx(&SESSION).unwrap();
        // timestamps at 1am on days [0, 1, 2] <= day 1 midnight: [true, false, false]
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([true, false, false]),
            &mut ctx
        );
    }

    #[rstest]
    #[case::partial(Mask::from_iter([true, false, true, false, true]), &[0i32, 2, 4])]
    #[case::all_true(Mask::new_true(5), &[0i32, 1, 2, 3, 4])]
    #[case::all_false(Mask::new_false(5), &[])]
    fn test_filter_pushdown_rule_constant_seconds_and_subseconds(
        #[case] mask: Mask,
        #[case] expected_days: &[i32],
    ) -> VortexResult<()> {
        let dtype = DType::Extension(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
        );
        let dtp = DateTimeParts::try_new(
            dtype.clone(),
            PrimitiveArray::from_iter([0i32, 1, 2, 3, 4]).into_array(),
            ConstantArray::new(3600i32, 5).into_array(),
            ConstantArray::new(250i32, 5).into_array(),
        )?;
        let filter = FilterArray::try_new(dtp.clone().into_array(), mask.clone())?;

        let reduced = DTPFilterPushDownRule
            .reduce_parent(dtp.as_view(), filter.as_view(), 0)?
            .vortex_expect(
                "DTPFilterPushDownRule must fire when seconds and subseconds are constant",
            );

        let reduced_dtp = reduced.as_::<DateTimeParts>();
        assert_eq!(reduced_dtp.len(), mask.true_count());
        assert_eq!(reduced_dtp.dtype(), &dtype);
        assert!(reduced_dtp.seconds().is::<Constant>());
        assert!(reduced_dtp.subseconds().is::<Constant>());
        assert_eq!(reduced_dtp.seconds().len(), mask.true_count());
        assert_eq!(reduced_dtp.subseconds().len(), mask.true_count());

        let expected = DateTimeParts::try_new(
            dtype,
            PrimitiveArray::new(Buffer::copy_from(expected_days), Validity::NonNullable)
                .into_array(),
            ConstantArray::new(3600i32, expected_days.len()).into_array(),
            ConstantArray::new(250i32, expected_days.len()).into_array(),
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(reduced, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_filter_pushdown_rule_preserves_nullable_days() -> VortexResult<()> {
        let dtype =
            DType::Extension(Timestamp::new(TimeUnit::Seconds, Nullability::Nullable).erased());
        let dtp = DateTimeParts::try_new(
            dtype.clone(),
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), None, Some(30)])
                .into_array(),
            ConstantArray::new(0i32, 5).into_array(),
            ConstantArray::new(0i32, 5).into_array(),
        )?;
        let mask = Mask::from_iter([false, true, true, false, true]);
        let filter = FilterArray::try_new(dtp.clone().into_array(), mask)?;

        let reduced = DTPFilterPushDownRule
            .reduce_parent(dtp.as_view(), filter.as_view(), 0)?
            .vortex_expect("DTPFilterPushDownRule must fire for nullable days with constant parts");

        let expected = DateTimeParts::try_new(
            dtype,
            PrimitiveArray::from_option_iter([None, Some(20i32), Some(30)]).into_array(),
            ConstantArray::new(0i32, 3).into_array(),
            ConstantArray::new(0i32, 3).into_array(),
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(reduced, expected, &mut ctx);

        // Also verify optimization through the session hits the rule and preserves constant parts.
        let optimized = filter.into_array().optimize_ctx(&SESSION)?;
        let optimized_dtp = optimized.as_::<DateTimeParts>();
        assert!(optimized_dtp.seconds().is::<Constant>());
        assert!(optimized_dtp.subseconds().is::<Constant>());
        assert_arrays_eq!(optimized, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::non_constant_seconds(false, true)]
    #[case::non_constant_subseconds(true, false)]
    fn test_filter_pushdown_rule_declines_non_constant_parts(
        #[case] seconds_constant: bool,
        #[case] subseconds_constant: bool,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
        );
        let seconds = if seconds_constant {
            ConstantArray::new(0i32, 4).into_array()
        } else {
            PrimitiveArray::from_iter([0i32, 10, 20, 30]).into_array()
        };
        let subseconds = if subseconds_constant {
            ConstantArray::new(0i32, 4).into_array()
        } else {
            PrimitiveArray::from_iter([0i32, 1, 2, 3]).into_array()
        };
        let dtp = DateTimeParts::try_new(
            dtype,
            PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array(),
            seconds,
            subseconds,
        )?;
        let filter = FilterArray::try_new(
            dtp.clone().into_array(),
            Mask::from_iter([true, false, true, false]),
        )?;

        assert!(
            DTPFilterPushDownRule
                .reduce_parent(dtp.as_view(), filter.as_view(), 0)?
                .is_none()
        );
        Ok(())
    }
}
