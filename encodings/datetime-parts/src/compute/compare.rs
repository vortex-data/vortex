// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compares encoded timestamp parts with timestamp constants.
//!
//! The kernel splits a timestamp constant into days, seconds, and subseconds, then compares the
//! encoded children without decoding the column. The result retains the timestamp array's validity.

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::AllOr;

use crate::array::DateTimeParts;
use crate::array::DateTimePartsArraySlotsExt;
use crate::timestamp;
use crate::timestamp::temporal_kind;

impl CompareKernel for DateTimeParts {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        vortex_ensure!(
            lhs.dtype().eq_ignore_nullability(rhs.dtype()),
            "Comparison requires equal dtypes ignoring nullability, got {} and {}",
            lhs.dtype(),
            rhs.dtype()
        );

        let Some(rhs_const) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(timestamp) = rhs_const
            .as_extension()
            .to_storage_scalar()
            .as_primitive()
            .as_::<i64>()
        else {
            return Ok(None);
        };

        let Ok(kind) = temporal_kind(rhs_const.dtype()) else {
            return Ok(None);
        };

        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();

        let ts_parts = timestamp::split(timestamp, kind.unit())?;
        let divisor = i64::from(lhs.subseconds_divisor());
        let rhs_sub = i64::from(ts_parts.subseconds);
        let sub_q = rhs_sub.div_euclid(divisor);
        let sub_r = rhs_sub.rem_euclid(divisor);

        // When `sub_r != 0`, `rhs` falls strictly between `sub_q * divisor` and
        // `(sub_q + 1) * divisor`. Because every value encoded in `lhs` has subseconds that are
        // an exact multiple of `divisor`, `lhs` can never equal `rhs`:
        // - `Eq` is false on every valid row, `NotEq` is true on every valid row.
        // - `s * divisor < sub_q * divisor + sub_r`  <=> `s <= sub_q` (same for `<=`).
        // - `s * divisor > sub_q * divisor + sub_r`  <=> `s > sub_q`  (same for `>=`).
        let result = match operator {
            CompareOperator::Eq if sub_r != 0 => {
                ConstantArray::new(Scalar::bool(false, nullability), lhs.len()).into_array()
            }
            CompareOperator::NotEq if sub_r != 0 => {
                ConstantArray::new(Scalar::bool(true, nullability), lhs.len()).into_array()
            }
            CompareOperator::Eq => compare_eq(
                lhs,
                ts_parts.days,
                i64::from(ts_parts.seconds),
                sub_q,
                nullability,
                ctx,
            )?,
            CompareOperator::NotEq => compare_ne(
                lhs,
                ts_parts.days,
                i64::from(ts_parts.seconds),
                sub_q,
                nullability,
                ctx,
            )?,
            CompareOperator::Lt
            | CompareOperator::Lte
            | CompareOperator::Gt
            | CompareOperator::Gte => {
                let sub_op = if sub_r == 0 {
                    operator
                } else {
                    match operator {
                        CompareOperator::Lt | CompareOperator::Lte => CompareOperator::Lte,
                        CompareOperator::Gt | CompareOperator::Gte => CompareOperator::Gt,
                        CompareOperator::Eq | CompareOperator::NotEq => unreachable!(),
                    }
                };
                compare_ordered(
                    lhs,
                    ts_parts.days,
                    i64::from(ts_parts.seconds),
                    sub_q,
                    operator,
                    sub_op,
                    nullability,
                    ctx,
                )?
            }
        };
        with_validity(lhs, result, nullability).map(Some)
    }
}

/// Restores the array's validity on a result combined from its parts.
///
/// The seconds and subseconds are non-nullable, so combining their comparisons with the nullable
/// days comparison under Kleene logic can turn a null row into `false` or `true`.
fn with_validity(
    lhs: ArrayView<DateTimeParts>,
    result: ArrayRef,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    Ok(match lhs.validity()?.union_nullability(nullability) {
        Validity::NonNullable | Validity::AllValid => result,
        Validity::AllInvalid => {
            ConstantArray::new(Scalar::null(DType::Bool(nullability)), lhs.len()).into_array()
        }
        Validity::Array(validity) => result.mask(validity)?,
    })
}

fn compare_eq(
    lhs: ArrayView<DateTimeParts>,
    rhs_days: i64,
    rhs_seconds: i64,
    rhs_subseconds: i64,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut comparison = compare_dtp(lhs.days(), rhs_days, CompareOperator::Eq, nullability)?
        .execute::<BoolArray>(ctx)?;
    if valid_rows_all(&comparison, false, ctx)? {
        return Ok(comparison.into_array());
    }

    comparison = compare_dtp(lhs.seconds(), rhs_seconds, CompareOperator::Eq, nullability)?
        .boolean(comparison.into_array(), BooleanOperator::And)?
        .execute::<BoolArray>(ctx)?;

    if valid_rows_all(&comparison, false, ctx)? {
        return Ok(comparison.into_array());
    }

    compare_dtp(
        lhs.subseconds(),
        rhs_subseconds,
        CompareOperator::Eq,
        nullability,
    )?
    .boolean(comparison.into_array(), BooleanOperator::And)
}

fn compare_ne(
    lhs: ArrayView<DateTimeParts>,
    rhs_days: i64,
    rhs_seconds: i64,
    rhs_subseconds: i64,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut comparison = compare_dtp(lhs.days(), rhs_days, CompareOperator::NotEq, nullability)?
        .execute::<BoolArray>(ctx)?;
    if valid_rows_all(&comparison, true, ctx)? {
        return Ok(comparison.into_array());
    }

    comparison = compare_dtp(
        lhs.seconds(),
        rhs_seconds,
        CompareOperator::NotEq,
        nullability,
    )?
    .boolean(comparison.into_array(), BooleanOperator::Or)?
    .execute::<BoolArray>(ctx)?;

    if valid_rows_all(&comparison, true, ctx)? {
        return Ok(comparison.into_array());
    }

    compare_dtp(
        lhs.subseconds(),
        rhs_subseconds,
        CompareOperator::NotEq,
        nullability,
    )?
    .boolean(comparison.into_array(), BooleanOperator::Or)
}

/// Orders timestamps by their parts.
///
/// `split` gives every timestamp a unique `(days, seconds, subseconds)` triple whose remainders
/// share the timestamp's sign, so the parts compare lexicographically: the first part that
/// differs decides, and the last part carries `sub_op` (which accounts for any rounding from
/// `subseconds_divisor`).
#[expect(clippy::too_many_arguments)]
fn compare_ordered(
    lhs: ArrayView<DateTimeParts>,
    rhs_days: i64,
    rhs_seconds: i64,
    rhs_subseconds: i64,
    operator: CompareOperator,
    sub_op: CompareOperator,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let strict = match operator {
        CompareOperator::Lt | CompareOperator::Lte => CompareOperator::Lt,
        CompareOperator::Gt | CompareOperator::Gte => CompareOperator::Gt,
        CompareOperator::Eq | CompareOperator::NotEq => {
            unreachable!("equality is answered by compare_eq and compare_ne")
        }
    };

    let days_strict =
        compare_dtp(lhs.days(), rhs_days, strict, nullability)?.execute::<BoolArray>(ctx)?;
    if valid_rows_all(&days_strict, true, ctx)? {
        return Ok(days_strict.into_array());
    }
    let days_eq = compare_dtp(lhs.days(), rhs_days, CompareOperator::Eq, nullability)?
        .execute::<BoolArray>(ctx)?;
    if valid_rows_all(&days_eq, false, ctx)? {
        return Ok(days_strict.into_array());
    }
    let (days_strict, days_eq) = (days_strict.into_array(), days_eq.into_array());

    let seconds_strict = compare_dtp(lhs.seconds(), rhs_seconds, strict, nullability)?;
    let seconds_eq = compare_dtp(lhs.seconds(), rhs_seconds, CompareOperator::Eq, nullability)?;
    let subseconds = compare_dtp(lhs.subseconds(), rhs_subseconds, sub_op, nullability)?;

    let within_day = seconds_strict.boolean(
        seconds_eq.boolean(subseconds, BooleanOperator::And)?,
        BooleanOperator::Or,
    )?;
    days_strict.boolean(
        days_eq.boolean(within_day, BooleanOperator::And)?,
        BooleanOperator::Or,
    )
}

/// Whether every valid row of `comparison` is `value`. This is `false` when no row is valid, as the
/// min and max statistics of such an array are unknown.
///
/// The comparison is already evaluated, so a population count answers this, where the min and max
/// statistics of a lazy comparison would evaluate it again.
fn valid_rows_all(
    comparison: &BoolArray,
    value: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let bits = comparison.to_bit_buffer();
    let valid = comparison.validity()?.execute_mask(comparison.len(), ctx)?;
    let (valid_count, true_count) = match valid.bit_buffer() {
        AllOr::All => (bits.len(), bits.true_count()),
        AllOr::None => return Ok(false),
        AllOr::Some(valid_bits) => (valid.true_count(), (&bits & valid_bits).true_count()),
    };

    if valid_count == 0 {
        return Ok(false);
    }

    Ok(if value {
        true_count == valid_count
    } else {
        true_count == 0
    })
}

fn compare_dtp(
    lhs: &ArrayRef,
    rhs: i64,
    operator: CompareOperator,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    // Since nullability is stripped from RHS and carried forward through nullability argument we want to incorporate it into lhs.dtype() that we cast rhs into
    match Scalar::from(rhs).cast(&lhs.dtype().with_nullability(nullability)) {
        Ok(casted) => lhs.compare(
            ConstantArray::new(casted, lhs.len()).into_array(),
            operator,
            CompareMode::TOTAL_ORDER,
        ),
        // The narrowing cast failed, so rhs is either > or < every value in lhs.
        // rhs positive => > all lhs
        // rhs negative => < all lhs
        _ => {
            let all_lhs_smaller = rhs > 0;
            let constant_value = match operator {
                CompareOperator::Eq => false,
                CompareOperator::NotEq => true,
                CompareOperator::Lt | CompareOperator::Lte => all_lhs_smaller,
                CompareOperator::Gt | CompareOperator::Gte => !all_lhs_smaller,
            };
            // If there are nulls in lhs, we need to propagate them
            let validity = match nullability {
                Nullability::NonNullable => Validity::NonNullable,
                // lhs may be non-nullable while rhs contributes the nullability.
                Nullability::Nullable => match lhs.validity()? {
                    Validity::NonNullable => Validity::AllValid,
                    validity => validity,
                },
            };
            Ok(match validity {
                Validity::NonNullable | Validity::AllValid => {
                    ConstantArray::new(Scalar::bool(constant_value, nullability), lhs.len())
                        .into_array()
                }
                Validity::AllInvalid => {
                    ConstantArray::new(Scalar::null(DType::Bool(nullability)), lhs.len())
                        .into_array()
                }
                Validity::Array(validity_array) => {
                    ConstantArray::new(Scalar::bool(constant_value, nullability), lhs.len())
                        .into_array()
                        .mask(validity_array)?
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::fns::sum::sum;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::TemporalArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::IntegerPType;
    use vortex_array::extension::datetime::Time;
    use vortex_array::extension::datetime::TimeUnit;
    use vortex_array::extension::datetime::Timestamp;
    use vortex_array::extension::datetime::TimestampOptions;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::compare::CompareKernel;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::*;
    use crate::DateTimeParts;
    use crate::DateTimePartsArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn dtp_array_from_timestamp<T: IntegerPType>(
        value: T,
        validity: Validity,
    ) -> DateTimePartsArray {
        DateTimeParts::try_from_temporal(
            TemporalArray::new_timestamp(
                PrimitiveArray::new(buffer![value], validity).into_array(),
                TimeUnit::Seconds,
                Some("UTC".into()),
            ),
            &mut SESSION.create_execution_ctx(),
        )
        .expect("Failed to construct DateTimePartsArray from TemporalArray")
    }

    /// Count the true values in a boolean array using the provided execution context.
    fn true_count(array: &ArrayRef, ctx: &mut ExecutionCtx) -> usize {
        sum(array, ctx)
            .unwrap()
            .as_primitive()
            .as_::<usize>()
            .unwrap()
    }

    #[rstest]
    #[case(Validity::NonNullable, Validity::NonNullable)]
    #[case(Validity::NonNullable, Validity::AllValid)]
    #[case(Validity::AllValid, Validity::NonNullable)]
    #[case(Validity::AllValid, Validity::AllValid)]
    fn compare_date_time_parts_eq(#[case] lhs_validity: Validity, #[case] rhs_validity: Validity) {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = dtp_array_from_timestamp(86400i64, lhs_validity); // January 2, 1970, 00:00:00 UTC
        let rhs = dtp_array_from_timestamp(86400i64, rhs_validity.clone()); // January 2, 1970, 00:00:00 UTC
        let comparison = lhs
            .clone()
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);

        let rhs = dtp_array_from_timestamp(0i64, rhs_validity); // January 1, 1970, 00:00:00 UTC
        let comparison = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 0);
    }

    #[rstest]
    #[case(Validity::NonNullable, Validity::NonNullable)]
    #[case(Validity::NonNullable, Validity::AllValid)]
    #[case(Validity::AllValid, Validity::NonNullable)]
    #[case(Validity::AllValid, Validity::AllValid)]
    fn compare_date_time_parts_ne(#[case] lhs_validity: Validity, #[case] rhs_validity: Validity) {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = dtp_array_from_timestamp(86400i64, lhs_validity); // January 2, 1970, 00:00:00 UTC
        let rhs = dtp_array_from_timestamp(86401i64, rhs_validity.clone()); // January 2, 1970, 00:00:01 UTC
        let comparison = lhs
            .clone()
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::NotEq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);

        let rhs = dtp_array_from_timestamp(86400i64, rhs_validity); // January 2, 1970, 00:00:00 UTC
        let comparison = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::NotEq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 0);
    }

    #[rstest]
    #[case(Validity::NonNullable, Validity::NonNullable)]
    #[case(Validity::NonNullable, Validity::AllValid)]
    #[case(Validity::AllValid, Validity::NonNullable)]
    #[case(Validity::AllValid, Validity::AllValid)]
    fn compare_date_time_parts_lt(#[case] lhs_validity: Validity, #[case] rhs_validity: Validity) {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = dtp_array_from_timestamp(0i64, lhs_validity); // January 1, 1970, 01:00:00 UTC
        let rhs = dtp_array_from_timestamp(86400i64, rhs_validity); // January 2, 1970, 00:00:00 UTC

        let comparison = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Lt,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);
    }

    #[rstest]
    #[case(Validity::NonNullable, Validity::NonNullable)]
    #[case(Validity::NonNullable, Validity::AllValid)]
    #[case(Validity::AllValid, Validity::NonNullable)]
    #[case(Validity::AllValid, Validity::AllValid)]
    fn compare_date_time_parts_gt(#[case] lhs_validity: Validity, #[case] rhs_validity: Validity) {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = dtp_array_from_timestamp(86400i64, lhs_validity); // January 2, 1970, 02:00:00 UTC
        let rhs = dtp_array_from_timestamp(0i64, rhs_validity); // January 1, 1970, 01:00:00 UTC

        let comparison = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Gt,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);
    }

    #[rstest]
    #[case(Validity::NonNullable, Validity::NonNullable)]
    #[case(Validity::NonNullable, Validity::AllValid)]
    #[case(Validity::AllValid, Validity::NonNullable)]
    #[case(Validity::AllValid, Validity::AllValid)]
    fn compare_date_time_parts_narrowing(
        #[case] lhs_validity: Validity,
        #[case] rhs_validity: Validity,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let temporal_array = TemporalArray::new_timestamp(
            PrimitiveArray::new(buffer![0i64], lhs_validity.clone()).into_array(),
            TimeUnit::Seconds,
            Some("UTC".into()),
        );

        let lhs = DateTimeParts::try_new(
            DType::Extension(temporal_array.ext_dtype()),
            PrimitiveArray::new(buffer![0i32], lhs_validity).into_array(),
            PrimitiveArray::new(buffer![0u32], Validity::NonNullable).into_array(),
            PrimitiveArray::new(buffer![0i64], Validity::NonNullable).into_array(),
        )
        .unwrap();

        // Timestamp with a value larger than i32::MAX.
        let rhs = dtp_array_from_timestamp(i64::MAX, rhs_validity);

        let comparison = lhs
            .clone()
            .into_array()
            .compare(
                rhs.clone().into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 0);

        let comparison = lhs
            .clone()
            .into_array()
            .compare(
                rhs.clone().into_array(),
                CompareOperator::NotEq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);

        let comparison = lhs
            .clone()
            .into_array()
            .compare(
                rhs.clone().into_array(),
                CompareOperator::Lt,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);

        let comparison = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Lte,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert_eq!(true_count(&comparison, &mut ctx), 1);

        // `CompareOperator::Gt` and `CompareOperator::Gte` only cover the case of all lhs values
        // being larger. Therefore, these cases are not covered by unit tests.
    }

    #[rstest]
    #[case::eq(CompareOperator::Eq, false)]
    #[case::not_eq(CompareOperator::NotEq, true)]
    #[case::lt(CompareOperator::Lt, true)]
    #[case::lte(CompareOperator::Lte, true)]
    #[case::gt(CompareOperator::Gt, false)]
    #[case::gte(CompareOperator::Gte, false)]
    fn compare_date_time_parts_extreme_days_constant(
        #[case] operator: CompareOperator,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let timestamp = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Seconds,
                tz: Some("UTC".into()),
            },
            i64::MAX.into(),
        );
        let rhs = ConstantArray::new(timestamp, 1).into_array();
        let lhs = DateTimeParts::try_new(
            rhs.dtype().clone(),
            buffer![0i32].into_array(),
            buffer![0u32].into_array(),
            buffer![0i64].into_array(),
        )?;

        let comparison = DateTimeParts::compare(lhs.as_view(), &rhs, operator, &mut ctx)?
            .expect("constant timestamps use the DateTimeParts comparison kernel");
        assert_arrays_eq!(comparison, BoolArray::from_iter([expected]), &mut ctx);

        Ok(())
    }

    #[test]
    fn compare_date_time_parts_eq_out_of_range_seconds_constant() -> VortexResult<()> {
        const QUERY_TIMESTAMP_MS: i64 = 1_786_576_785_621;

        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let timestamp = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Milliseconds,
                tz: None,
            },
            QUERY_TIMESTAMP_MS.into(),
        );
        let rhs = ConstantArray::new(timestamp, 1).into_array();
        let lhs = DateTimeParts::try_new(
            rhs.dtype().clone(),
            buffer![20_677i32].into_array(),
            buffer![0u16].into_array(),
            buffer![0u16].into_array(),
        )?;

        let comparison =
            lhs.into_array()
                .compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;

        assert_eq!(true_count(&comparison, &mut ctx), 0);
        Ok(())
    }

    /// A days constant below the range of the narrowed storage type must compare as smaller than
    /// every stored value, not larger.
    #[test]
    fn compare_date_time_parts_below_range_days_constant() -> VortexResult<()> {
        // 1969-12-31, which splits to a day of `-1`: below the minimum of an unsigned days array.
        const BEFORE_EPOCH_MS: i64 = -86_400_000;

        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let timestamp = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Milliseconds,
                tz: None,
            },
            BEFORE_EPOCH_MS.into(),
        );
        let rhs = ConstantArray::new(timestamp, 1).into_array();
        // 2026-08-08. Days narrow to `u16` because the column holds no pre-epoch value.
        let lhs = DateTimeParts::try_new(
            rhs.dtype().clone(),
            buffer![20_677u16].into_array(),
            buffer![0u16].into_array(),
            buffer![0u16].into_array(),
        )?
        .into_array();

        let lt = lhs.compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
        assert_eq!(true_count(&lt, &mut ctx), 0);

        let gt = lhs.compare(rhs, CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
        assert_eq!(true_count(&gt, &mut ctx), 1);
        Ok(())
    }

    /// A null lhs value stays null, even when the constant is outside the range of the narrowed
    /// days storage type.
    #[rstest]
    #[case(Validity::AllInvalid, [None, None])]
    #[case(Validity::from_iter([false, true]), [None, Some(true)])]
    fn compare_date_time_parts_null_out_of_range_days_constant(
        #[case] days_validity: Validity,
        #[case] expected: [Option<bool>; 2],
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        // 1969-12-31, a day of `-1`: below the minimum of an unsigned days array.
        let timestamp = Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Milliseconds,
                tz: None,
            },
            (-86_400_000i64).into(),
        );
        let rhs = ConstantArray::new(timestamp, 2).into_array();
        let lhs = DateTimeParts::try_new(
            rhs.dtype().with_nullability(Nullability::Nullable),
            PrimitiveArray::new(buffer![20_677u16, 20_678u16], days_validity).into_array(),
            buffer![0u16, 0u16].into_array(),
            buffer![0u16, 0u16].into_array(),
        )?
        .into_array();

        let gt = lhs.compare(rhs, CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(gt, BoolArray::from_iter(expected), &mut ctx);
        Ok(())
    }

    const ALL_OPERATORS: [CompareOperator; 6] = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];

    fn timestamp_constant(array: &DateTimePartsArray, timestamp: i64, len: usize) -> ArrayRef {
        let options = array
            .dtype()
            .as_extension()
            .metadata_opt::<Timestamp>()
            .expect("timestamp metadata")
            .clone();
        ConstantArray::new(
            Scalar::extension::<Timestamp>(
                options,
                Scalar::primitive(timestamp, Nullability::NonNullable),
            ),
            len,
        )
        .into_array()
    }

    /// Asserts the kernel engages for every operator and matches the comparison over the
    /// timestamps it was built from.
    fn assert_matches_temporal(
        timestamps: PrimitiveArray,
        unit: TimeUnit,
        constants: impl IntoIterator<Item = i64>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let temporal =
            TemporalArray::new_timestamp(timestamps.into_array(), unit, Some("UTC".into()));
        let array = DateTimeParts::try_from_temporal(temporal.clone(), &mut ctx)?;
        for constant in constants {
            let rhs = timestamp_constant(&array, constant, array.len());
            for operator in ALL_OPERATORS {
                let actual = <DateTimeParts as CompareKernel>::compare(
                    array.as_view(),
                    &rhs,
                    operator,
                    &mut ctx,
                )?
                .unwrap_or_else(|| panic!("datetime-parts compare must engage for {operator:?}"));
                let expected = temporal.clone().into_array().compare(
                    rhs.clone(),
                    operator,
                    CompareMode::TOTAL_ORDER,
                )?;
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
        }
        Ok(())
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds)]
    #[case::milliseconds(TimeUnit::Milliseconds)]
    #[case::nanoseconds(TimeUnit::Nanoseconds)]
    fn ordering_matches_temporal(#[case] unit: TimeUnit) -> VortexResult<()> {
        let divisor: i64 = match unit {
            TimeUnit::Seconds => 1,
            TimeUnit::Milliseconds => 1_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Days => unreachable!(),
        };
        let day = 86_400 * divisor;
        // Both signs, rows sharing a day or a second, and rows differing only in subseconds.
        let values: Vec<i64> = vec![
            -2 * day - 1,
            -day - divisor,
            -day,
            -day + 1,
            -divisor - 1,
            -1,
            0,
            1,
            divisor - 1,
            divisor,
            day - 1,
            day,
            day + divisor,
            day + divisor + 1,
            3 * day + 17 * divisor + 5,
        ];
        let mut constants = Vec::new();
        for value in &values {
            constants.extend([value - 1, *value, value + 1]);
        }
        constants.extend([-20_000 * day, 20_000 * day]);

        assert_matches_temporal(
            PrimitiveArray::from_iter(values.clone()),
            unit,
            constants.clone(),
        )?;

        let nullable = PrimitiveArray::from_option_iter(
            values
                .iter()
                .enumerate()
                .map(|(i, value)| (i % 3 != 1).then_some(*value)),
        );
        assert_matches_temporal(nullable, unit, constants)
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds)]
    #[case::milliseconds(TimeUnit::Milliseconds)]
    #[case::microseconds(TimeUnit::Microseconds)]
    #[case::nanoseconds(TimeUnit::Nanoseconds)]
    fn test_storage_extremes_match_temporal(#[case] unit: TimeUnit) -> VortexResult<()> {
        let values = [
            i64::MIN,     // Smallest storage value.
            i64::MIN + 1, // Same day as the minimum.
            -1,           // Before the epoch.
            0,            // Unix epoch.
            1,            // After the epoch.
            i64::MAX - 1, // Same day as the maximum.
            i64::MAX,     // Largest storage value.
        ];
        assert_matches_temporal(PrimitiveArray::from_iter(values), unit, values)?;
        let nullable = PrimitiveArray::from_option_iter(
            values
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i != 3).then_some(value)),
        );
        assert_matches_temporal(nullable, unit, values)
    }

    #[rstest]
    #[case::storage(Scalar::from(1500i64))]
    #[case::different_unit(Scalar::extension::<Timestamp>(
        TimestampOptions { unit: TimeUnit::Nanoseconds, tz: None },
        Scalar::from(1_500_000_000i64),
    ))]
    fn test_comparison_rejects_mismatched_constant_dtype(
        #[case] scalar: Scalar,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let temporal = TemporalArray::new_timestamp(
            buffer![1600i64, 1400].into_array(),
            TimeUnit::Milliseconds,
            None,
        );
        let array = DateTimeParts::try_from_temporal(temporal, &mut ctx)?;
        let rhs = ConstantArray::new(scalar, array.len()).into_array();

        assert!(
            <DateTimeParts as CompareKernel>::compare(
                array.as_view(),
                &rhs,
                CompareOperator::Lt,
                &mut ctx,
            )
            .is_err()
        );

        Ok(())
    }

    #[test]
    fn null_rows_stay_null_when_parts_differ() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Row 1 is null and its stored seconds differ from the constant's.
        let values = PrimitiveArray::new(
            buffer![86_400i64 + 5, 86_400i64 + 7, 86_400i64 + 5],
            Validity::from_iter([true, false, true]),
        );
        let array = DateTimeParts::try_from_temporal(
            TemporalArray::new_timestamp(
                values.into_array(),
                TimeUnit::Seconds,
                Some("UTC".into()),
            ),
            &mut ctx,
        )?;
        let rhs = timestamp_constant(&array, 86_400 + 5, array.len());

        for (operator, valid) in [
            (CompareOperator::Eq, true),
            (CompareOperator::NotEq, false),
            (CompareOperator::Lt, false),
            (CompareOperator::Lte, true),
            (CompareOperator::Gt, false),
            (CompareOperator::Gte, true),
        ] {
            let actual = <DateTimeParts as CompareKernel>::compare(
                array.as_view(),
                &rhs,
                operator,
                &mut ctx,
            )?
            .expect("kernel engages");
            let expected = BoolArray::from_iter([Some(valid), None, Some(valid)]);
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn scaled_timestamp_compare_in_between_constants() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validities = [
            Validity::NonNullable,
            Validity::from_iter([true, false, true, true, false, true, true, true, true, true]),
            Validity::AllInvalid,
        ];
        for (unit, expected_divisor) in [
            (TimeUnit::Microseconds, 1_000u32),
            (TimeUnit::Nanoseconds, 1_000),
            (TimeUnit::Nanoseconds, 1_000_000),
        ] {
            let tps = timestamp::ticks_per_second(unit)?;
            let day = 86_400 * tps;
            let step = i64::from(expected_divisor);

            // Positive, zero, and pre-epoch negative timestamps, all multiples of `step`.
            let values = vec![
                -day - tps - 2 * step,
                -day,
                -tps - step,
                -step,
                0,
                step,
                2 * step,
                tps - step,
                tps,
                day + tps + 3 * step,
            ];
            let half = step / 2;
            let mut constants = Vec::new();
            for &v in &values {
                constants.extend([v - half, v - 1, v, v + 1, v + half]);
            }
            constants.extend([-tps + 1, -tps + half, -1, 1, tps - 1]);

            for validity in &validities {
                let temporal = TemporalArray::new_timestamp(
                    PrimitiveArray::new(Buffer::from(values.clone()), validity.clone())
                        .into_array(),
                    unit,
                    Some("UTC".into()),
                );
                let dtp = DateTimeParts::try_from_temporal_v2(temporal.clone(), &mut ctx)?;
                if !matches!(validity, Validity::AllInvalid) {
                    assert_eq!(dtp.subseconds_divisor(), expected_divisor);
                }

                for &constant in &constants {
                    let rhs = timestamp_constant(&dtp, constant, dtp.len());
                    for operator in ALL_OPERATORS {
                        let actual = <DateTimeParts as CompareKernel>::compare(
                            dtp.as_view(),
                            &rhs,
                            operator,
                            &mut ctx,
                        )?
                        .unwrap_or_else(|| {
                            panic!(
                                "datetime-parts compare must engage for {operator:?} on constant {constant}"
                            )
                        });
                        let expected = temporal.clone().into_array().compare(
                            rhs.clone(),
                            operator,
                            CompareMode::TOTAL_ORDER,
                        )?;
                        assert_arrays_eq!(actual, expected, &mut ctx);
                    }
                }
            }
        }
        Ok(())
    }

    fn time_constant(unit: TimeUnit, value: i64, len: usize) -> ArrayRef {
        let storage = match unit {
            TimeUnit::Seconds | TimeUnit::Milliseconds => {
                Scalar::primitive(i32::try_from(value).unwrap(), Nullability::NonNullable)
            }
            TimeUnit::Microseconds | TimeUnit::Nanoseconds => {
                Scalar::primitive(value, Nullability::NonNullable)
            }
            TimeUnit::Days => unreachable!(),
        };
        ConstantArray::new(Scalar::extension::<Time>(unit, storage), len).into_array()
    }

    #[test]
    fn time_compare_matches_temporal() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for (unit, expected_divisor) in [
            (TimeUnit::Seconds, 1u32),
            (TimeUnit::Milliseconds, 1),
            (TimeUnit::Microseconds, 1),
            (TimeUnit::Microseconds, 1_000),
            (TimeUnit::Nanoseconds, 1_000),
            (TimeUnit::Nanoseconds, 1_000_000),
        ] {
            let tps = timestamp::ticks_per_second(unit)?;
            let step = i64::from(expected_divisor);
            let raw_values = vec![
                0,
                step,
                tps,
                3_600 * tps + 2 * step,
                43_200 * tps + 5 * step,
                86_399 * tps,
            ];
            let max_time = 86_400 * tps - 1;
            let half = (step / 2).max(1);
            let mut constants = Vec::new();
            for &v in &raw_values {
                for candidate in [v - half, v - 1, v, v + 1, v + half] {
                    if (0..=max_time).contains(&candidate) {
                        constants.push(candidate);
                    }
                }
            }

            for nullable in [false, true] {
                let validity = if nullable {
                    Validity::from_iter([true, false, true, true, false, true])
                } else {
                    Validity::NonNullable
                };
                let storage = match unit {
                    TimeUnit::Seconds | TimeUnit::Milliseconds => PrimitiveArray::new(
                        Buffer::from_iter(raw_values.iter().map(|&v| i32::try_from(v).unwrap())),
                        validity,
                    )
                    .into_array(),
                    TimeUnit::Microseconds | TimeUnit::Nanoseconds => {
                        PrimitiveArray::new(Buffer::from(raw_values.clone()), validity).into_array()
                    }
                    TimeUnit::Days => unreachable!(),
                };
                let temporal = TemporalArray::new_time(storage, unit);
                let dtp = DateTimeParts::try_from_temporal_v2(temporal.clone(), &mut ctx)?;
                assert_eq!(dtp.subseconds_divisor(), expected_divisor);

                for &constant in &constants {
                    let rhs = time_constant(unit, constant, dtp.len());
                    for operator in ALL_OPERATORS {
                        let actual = <DateTimeParts as CompareKernel>::compare(
                            dtp.as_view(),
                            &rhs,
                            operator,
                            &mut ctx,
                        )?
                        .unwrap_or_else(|| {
                            panic!("compare must engage for Time {unit} {operator:?}")
                        });
                        let expected = temporal.clone().into_array().compare(
                            rhs.clone(),
                            operator,
                            CompareMode::TOTAL_ORDER,
                        )?;
                        assert_arrays_eq!(actual, expected, &mut ctx);
                    }
                }
            }
        }
        Ok(())
    }
}
