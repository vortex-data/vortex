// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::Cell;
use std::mem::MaybeUninit;

use num_traits::AsPrimitive;
use num_traits::Bounded;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::BufferMut;
use vortex_compute::lane_kernels::IndexedSource;
use vortex_compute::lane_kernels::IndexedSourceExt;
use vortex_compute::lane_kernels::LaneZip;
use vortex_compute::lane_kernels::Repeat;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_temporal::arrays::TemporalArray;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;

use crate::array::DateTimePartsParts;
use crate::timestamp::SECONDS_PER_DAY;

/// Decode a [`DateTimePartsParts`] back into a [`TemporalArray`].
///
/// The three components are combined in a single pass over the rows. Constant seconds or
/// subseconds, which `split_temporal` produces for second-precision data, are folded into the
/// kernel instead of materialized.
pub fn decode_to_temporal(
    parts: DateTimePartsParts,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<TemporalArray> {
    let DType::Extension(ext) = dtype else {
        vortex_panic!("expected dtype to be DType::Extension variant")
    };

    let Some(options) = ext.metadata_opt::<Timestamp>() else {
        vortex_panic!("must decode TemporalMetadata from extension metadata");
    };

    let divisor = match options.unit {
        TimeUnit::Nanoseconds => 1_000_000_000,
        TimeUnit::Microseconds => 1_000_000,
        TimeUnit::Milliseconds => 1_000,
        TimeUnit::Seconds => 1,
        TimeUnit::Days => vortex_panic!("cannot decode into TimeUnit::D"),
    };

    let days = parts.days.as_::<Primitive>();
    let validity = days.validity()?;
    let len = days.len();

    let seconds = TimePart::try_new(&parts.seconds, ctx)?;
    let subseconds = TimePart::try_new(&parts.subseconds, ctx)?;

    let mut values = BufferMut::<i64>::with_capacity_in(len, ctx.allocator().clone());
    let out = &mut values.spare_capacity_mut()[..len];

    let mut mask_cache: Option<Mask> = None;
    let is_valid = |idx: usize| -> VortexResult<bool> {
        let mask = match &mask_cache {
            Some(mask) => mask,
            None => mask_cache.insert(validity.execute_mask(len, ctx)?),
        };
        Ok(mask.value(idx))
    };

    match_each_integer_ptype!(days.ptype(), |D| {
        let bounds_check =
            DayBoundsCheck::for_parts::<D>(divisor, seconds.bounds(), subseconds.bounds());
        let days = days.as_slice::<D>();
        match (&seconds, &subseconds) {
            (TimePart::Constant(seconds), TimePart::Constant(subseconds)) => combine_parts(
                days,
                Repeat::new(*seconds, len),
                Repeat::new(*subseconds, len),
                divisor,
                bounds_check,
                out,
                is_valid,
            ),
            (TimePart::Constant(seconds), TimePart::Values(subseconds)) => combine_parts(
                days,
                Repeat::new(*seconds, len),
                subseconds.as_slice::<i32>(),
                divisor,
                bounds_check,
                out,
                is_valid,
            ),
            (TimePart::Values(seconds), TimePart::Constant(subseconds)) => combine_parts(
                days,
                seconds.as_slice::<i32>(),
                Repeat::new(*subseconds, len),
                divisor,
                bounds_check,
                out,
                is_valid,
            ),
            (TimePart::Values(seconds), TimePart::Values(subseconds)) => combine_parts(
                days,
                seconds.as_slice::<i32>(),
                subseconds.as_slice::<i32>(),
                divisor,
                bounds_check,
                out,
                is_valid,
            ),
        }
    })?;
    // SAFETY: `combine_parts` initializes every lane of `out` even on error, and returned Ok.
    unsafe { values.set_len(len) };

    Ok(TemporalArray::new_timestamp(
        PrimitiveArray::new(values.freeze(), validity).into_array(),
        options.unit,
        options.tz.clone(),
    ))
}

/// A non-nullable integer component of every timestamp.
enum TimePart {
    /// One value shared by every row.
    Constant(i64),
    /// A materialized `i32` column.
    Values(PrimitiveArray),
}

impl TimePart {
    fn try_new(part: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        if let Some(constant) = part.as_constant() {
            let value = constant
                .as_primitive()
                .as_opt::<i64>()
                .flatten()
                .ok_or_else(|| vortex_err!("DateTimeParts constant time part out of i64 range"))?;
            return Ok(Self::Constant(value));
        }

        // `split_temporal` produces `i32` seconds and subseconds, so this cast is normally a no-op.
        // Other widths are cast up front rather than instantiating the fused kernel for every width
        // combination.
        let values = part
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))?
            .execute::<PrimitiveArray>(ctx)?;
        Ok(Self::Values(values))
    }

    #[inline]
    fn bounds(&self) -> (i64, i64) {
        match self {
            Self::Constant(v) => (*v, *v),
            Self::Values(_) => (i64::from(i32::MIN), i64::from(i32::MAX)),
        }
    }
}

#[inline]
fn combine_timestamp_value<D: Copy + TryInto<i64>>(
    day: D,
    second: i64,
    subsecond: i64,
    day_scale: i64,
    divisor: i64,
) -> Option<i64> {
    let day: i64 = day.try_into().ok()?;
    day.checked_mul(day_scale)?
        .checked_add(second.checked_mul(divisor)?)?
        .checked_add(subsecond)
}

/// Precomputed overflow check strategy for [`combine_parts`].
#[derive(Clone, Copy)]
pub(crate) enum DayBoundsCheck {
    /// Day integer type `D` fits unconditionally; no per-row bounds check needed.
    AlwaysSafe,
    /// Bitwise OR-reduction fast path: every day with `(day.as_() as u64 & oob_mask) == 0` is safe.
    BitMask { oob_mask: u64 },
    /// Fall back directly to element-wise checked validation.
    Checked,
}

#[inline]
fn div_ceil_pos_i64(num: i64, denom: i64) -> i64 {
    let (quot, rem) = (num / denom, num % denom);
    if rem > 0 { quot + 1 } else { quot }
}

#[inline]
fn div_floor_pos_i64(num: i64, denom: i64) -> i64 {
    let (quot, rem) = (num / denom, num % denom);
    if rem < 0 { quot - 1 } else { quot }
}

fn safe_day_bounds(
    day_scale: i64,
    divisor: i64,
    (s_min, s_max): (i64, i64),
    (u_min, u_max): (i64, i64),
) -> Option<(i64, i64)> {
    let min_i64 = i128::from(i64::MIN);
    let max_i64 = i128::from(i64::MAX);
    let div = i128::from(divisor);
    let s_lo_mul = i128::from(s_min) * div;
    let s_hi_mul = i128::from(s_max) * div;
    if s_lo_mul < min_i64 || s_hi_mul > max_i64 {
        return None;
    }
    let lo_base = i64::try_from(
        min_i64
            .max(min_i64 - s_lo_mul)
            .max(min_i64 - s_lo_mul - i128::from(u_min)),
    )
    .ok()?;
    let hi_base = i64::try_from(
        max_i64
            .min(max_i64 - s_hi_mul)
            .min(max_i64 - s_hi_mul - i128::from(u_max)),
    )
    .ok()?;
    if lo_base > hi_base {
        return None;
    }
    let day_lo = div_ceil_pos_i64(lo_base, day_scale);
    let day_hi = div_floor_pos_i64(hi_base, day_scale);
    (day_lo <= day_hi).then_some((day_lo, day_hi))
}

fn type_always_in_bounds<D>(day_lo: i64, day_hi: i64) -> bool
where
    D: Bounded + TryInto<i64>,
{
    matches!(
        (D::min_value().try_into(), D::max_value().try_into()),
        (Ok(type_min), Ok(type_max)) if type_min >= day_lo && type_max <= day_hi
    )
}

impl DayBoundsCheck {
    pub(crate) fn for_parts<D>(
        divisor: i64,
        seconds_bounds: (i64, i64),
        subseconds_bounds: (i64, i64),
    ) -> Self
    where
        D: Bounded + TryInto<i64>,
    {
        let day_scale = SECONDS_PER_DAY * divisor;
        let Some((day_lo, day_hi)) =
            safe_day_bounds(day_scale, divisor, seconds_bounds, subseconds_bounds)
        else {
            return Self::Checked;
        };
        if type_always_in_bounds::<D>(day_lo, day_hi) {
            return Self::AlwaysSafe;
        }
        if day_lo <= 0 && day_hi >= 0 {
            let hi = day_hi as u64;
            let k = u64::BITS - (hi + 1).leading_zeros() - 1;
            return Self::BitMask {
                oob_mask: !((1u64 << k) - 1),
            };
        }
        Self::Checked
    }
}

fn combine_with_oob_mask<D, S, U>(
    days: &[D],
    seconds: S,
    subseconds: U,
    oob_mask: u64,
    (day_scale, divisor): (i64, i64),
    out: &mut [MaybeUninit<i64>],
) -> bool
where
    D: Copy + AsPrimitive<i64>,
    S: IndexedSource,
    S::Item: AsPrimitive<i64>,
    U: IndexedSource,
    U::Item: AsPrimitive<i64>,
{
    let len = days.len();
    assert_eq!(out.len(), len);
    assert_eq!(seconds.len(), len);
    assert_eq!(subseconds.len(), len);

    let mut or_acc = 0u64;
    for (idx, (&day, slot)) in days.iter().zip(out.iter_mut()).enumerate() {
        let day_i64 = day.as_();
        or_acc |= day_i64 as u64;
        // SAFETY: `seconds.len() == days.len()` and `subseconds.len() == days.len()` asserted above.
        let second = unsafe { seconds.get_unchecked(idx) }.as_();
        // SAFETY: same length invariant asserted above.
        let subsecond = unsafe { subseconds.get_unchecked(idx) }.as_();
        let ts = day_i64
            .wrapping_mul(day_scale)
            .wrapping_add(second.wrapping_mul(divisor))
            .wrapping_add(subsecond);
        slot.write(ts);
    }
    (or_acc & oob_mask) == 0
}

#[cold]
#[inline(never)]
fn combine_parts_checked<D, S, U>(
    days: &[D],
    seconds: S,
    subseconds: U,
    (day_scale, divisor): (i64, i64),
    out: &mut [MaybeUninit<i64>],
    mut is_valid: impl FnMut(usize) -> VortexResult<bool>,
) -> VortexResult<()>
where
    D: Copy + TryInto<i64>,
    S: IndexedSource + Copy,
    S::Item: AsPrimitive<i64>,
    U: IndexedSource + Copy,
    U::Item: AsPrimitive<i64>,
{
    let overflow = Cell::new(false);
    LaneZip::new(LaneZip::new(days, seconds), subseconds).map_into(
        out,
        |((day, second), subsecond)| match combine_timestamp_value(
            day,
            second.as_(),
            subsecond.as_(),
            day_scale,
            divisor,
        ) {
            Some(ts) => ts,
            None => {
                overflow.set(true);
                0
            }
        },
    );
    if overflow.get() {
        for (idx, &day) in days.iter().enumerate() {
            if is_valid(idx)? {
                // SAFETY: `LaneZip::new` checked that `seconds` and `subseconds` have length
                // `days.len()`, and `idx < days.len()`.
                let second = unsafe { seconds.get_unchecked(idx) }.as_();
                // SAFETY: same length invariant checked by `LaneZip::new`.
                let subsecond = unsafe { subseconds.get_unchecked(idx) }.as_();
                if combine_timestamp_value(day, second, subsecond, day_scale, divisor).is_none() {
                    vortex_bail!("Timestamp overflow when combining DateTimeParts");
                }
            }
        }
    }
    Ok(())
}

/// Writes `days * 86_400 * divisor + seconds * divisor + subseconds` for every lane of `out`.
///
/// Every element of `out` is always initialized (with `0` on overflow) so callers backed by
/// uninitialized buffers remain sound even when an overflow error is returned.
pub(crate) fn combine_parts<D, S, U>(
    days: &[D],
    seconds: S,
    subseconds: U,
    divisor: i64,
    bounds_check: DayBoundsCheck,
    out: &mut [MaybeUninit<i64>],
    is_valid: impl FnMut(usize) -> VortexResult<bool>,
) -> VortexResult<()>
where
    D: Copy + AsPrimitive<i64> + TryInto<i64>,
    S: IndexedSource + Copy,
    S::Item: AsPrimitive<i64>,
    U: IndexedSource + Copy,
    U::Item: AsPrimitive<i64>,
{
    let day_scale = SECONDS_PER_DAY * divisor;
    match bounds_check {
        DayBoundsCheck::AlwaysSafe => {
            LaneZip::new(LaneZip::new(days, seconds), subseconds).map_into(
                out,
                |((day, second), subsecond)| {
                    day.as_() * day_scale + second.as_() * divisor + subsecond.as_()
                },
            );
            return Ok(());
        }
        DayBoundsCheck::BitMask { oob_mask } => {
            if combine_with_oob_mask(
                days,
                seconds,
                subseconds,
                oob_mask,
                (day_scale, divisor),
                out,
            ) {
                return Ok(());
            }
        }
        DayBoundsCheck::Checked => {}
    }

    combine_parts_checked(
        days,
        seconds,
        subseconds,
        (day_scale, divisor),
        out,
        is_valid,
    )
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::extension::ExtensionArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_temporal::arrays::TemporalArray;
    use vortex_temporal::datetime::TimeUnit;

    use crate::DateTimeParts;
    use crate::array::DateTimePartsArraySlotsExt;
    use crate::array::DateTimePartsParts;
    use crate::canonical::decode_to_temporal;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    /// Executes a datetime-parts array and returns its timestamp storage values.
    fn execute_storage(
        array: vortex_array::ArrayRef,
        ctx: &mut vortex_array::ExecutionCtx,
    ) -> VortexResult<PrimitiveArray> {
        array
            .execute::<Canonical>(ctx)?
            .into_extension()
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(ctx)
    }

    #[rstest]
    #[case(Validity::NonNullable)]
    #[case(Validity::AllValid)]
    #[case(Validity::AllInvalid)]
    #[case(Validity::from_iter([true, true, false, false, true, true]))]
    fn test_decode_to_temporal(#[case] validity: Validity) -> VortexResult<()> {
        let milliseconds = PrimitiveArray::new(
            buffer![
                86_400i64, // element with only day component
                -86_400i64,
                86_400i64 + 1000, // element with day + second components
                -86_400i64 - 1000,
                86_400i64 + 1000 + 1, // element with day + second + sub-second components
                -86_400i64 - 1000 - 1
            ],
            validity.clone(),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let date_times = DateTimeParts::try_from_temporal(
            TemporalArray::new_timestamp(
                milliseconds.clone().into_array(),
                TimeUnit::Milliseconds,
                Some("UTC".into()),
            ),
            &mut ctx,
        )?;

        assert!(date_times.as_array().validity()?.mask_eq(
            &validity,
            milliseconds.len(),
            &mut ctx
        )?);

        let dtype = date_times.dtype().clone();
        let parts = DateTimePartsParts {
            days: date_times.days().clone(),
            seconds: date_times.seconds().clone(),
            subseconds: date_times.subseconds().clone(),
        };

        let primitive_values = decode_to_temporal(parts, &dtype, &mut ctx)?
            .temporal_values()
            .clone();

        assert_arrays_eq!(primitive_values, milliseconds, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds)]
    #[case::milliseconds(TimeUnit::Milliseconds)]
    #[case::microseconds(TimeUnit::Microseconds)]
    #[case::nanoseconds(TimeUnit::Nanoseconds)]
    fn decode_round_trips_many_rows(#[case] unit: TimeUnit) -> VortexResult<()> {
        let divisor: i64 = match unit {
            TimeUnit::Seconds => 1,
            TimeUnit::Milliseconds => 1_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Days => unreachable!(),
        };
        // Cover several days, both signs, and lengths that leave a partial chunk.
        let timestamps = PrimitiveArray::from_iter(
            (-1_500i64..1_500).map(|i| i * 7_919 * divisor + (i.rem_euclid(97)) * (divisor / 97)),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let date_times = DateTimeParts::try_from_temporal(
            TemporalArray::new_timestamp(timestamps.clone().into_array(), unit, None),
            &mut ctx,
        )?;

        let decoded = execute_storage(date_times.into_array(), &mut ctx)?;
        assert_arrays_eq!(decoded, timestamps, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::constant_seconds(true, false)]
    #[case::constant_subseconds(false, true)]
    #[case::both_constant(true, true)]
    fn decode_folds_constant_parts(
        #[case] constant_seconds: bool,
        #[case] constant_subseconds: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        const LEN: i32 = 200;
        let len = LEN as usize;
        let days = PrimitiveArray::from_iter((0..LEN).map(|i| i - 100));
        let seconds = if constant_seconds {
            ConstantArray::new(3_600i32, len).into_array()
        } else {
            PrimitiveArray::from_iter((0..LEN).map(|i| i * 400)).into_array()
        };
        let subseconds = if constant_subseconds {
            ConstantArray::new(250i32, len).into_array()
        } else {
            PrimitiveArray::from_iter((0..LEN).map(|i| i * 3)).into_array()
        };

        let expected = PrimitiveArray::from_iter((0..i64::from(LEN)).map(|i| {
            let seconds = if constant_seconds { 3_600 } else { i * 400 };
            let subseconds = if constant_subseconds { 250 } else { i * 3 };
            (i - 100) * 86_400_000 + seconds * 1_000 + subseconds
        }));
        let dtype = TemporalArray::new_timestamp(
            expected.clone().into_array(),
            TimeUnit::Milliseconds,
            None,
        )
        .dtype()
        .clone();

        let decoded = execute_storage(
            DateTimeParts::try_new(dtype, days.into_array(), seconds, subseconds)?.into_array(),
            &mut ctx,
        )?;
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::direct(false)]
    #[case::dictionary(true)]
    fn decode_sliced_second_runs(#[case] dictionary: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = if dictionary {
            buffer![1u8, 0, 1].into_array()
        } else {
            buffer![7u16, 13, 7].into_array()
        };
        let runs = RunEnd::try_new(buffer![4u32, 7, 11].into_array(), values, &mut ctx)?;
        let seconds = runs.into_array().slice(2..9)?;
        let seconds = if dictionary {
            DictArray::try_new(seconds, buffer![13u16, 7].into_array())?.into_array()
        } else {
            seconds
        };
        let expected = PrimitiveArray::from_iter(
            [7i64, 7, 13, 13, 13, 7, 7].map(|s| (86_400 + s) * 1_000_000 + 123),
        );
        let timestamp = TemporalArray::new_timestamp(
            expected.clone().into_array(),
            TimeUnit::Microseconds,
            Some("UTC".into()),
        );
        let parts = DateTimeParts::try_new(
            timestamp.dtype().clone(),
            ConstantArray::new(1u16, 7).into_array(),
            seconds,
            ConstantArray::new(123u32, 7).into_array(),
        )?;
        let actual = execute_storage(parts.into_array(), &mut ctx)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn decode_casts_narrow_parts() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let days = PrimitiveArray::from_iter([0i16, 1, -1]);
        let seconds = PrimitiveArray::from_iter([5u8, 6, 7]);
        let subseconds = PrimitiveArray::from_iter([1i64, 2, 3]);

        let expected =
            PrimitiveArray::from_iter([5_001i64, 86_400_000 + 6_002, -86_400_000 + 7_003]);
        let dtype = TemporalArray::new_timestamp(
            expected.clone().into_array(),
            TimeUnit::Milliseconds,
            None,
        )
        .dtype()
        .clone();

        let decoded = execute_storage(
            DateTimeParts::try_new(
                dtype,
                days.into_array(),
                seconds.into_array(),
                subseconds.into_array(),
            )?
            .into_array(),
            &mut ctx,
        )?;
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds, i64::MAX)]
    #[case::milliseconds(TimeUnit::Milliseconds, i64::MAX / 86_400_000 + 1)]
    #[case::microseconds(TimeUnit::Microseconds, i64::MAX / 86_400_000_000 + 1)]
    #[case::nanoseconds(TimeUnit::Nanoseconds, i32::MAX as i64)]
    fn decode_overflow_days_returns_error(
        #[case] unit: TimeUnit,
        #[case] days: i64,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = vortex_array::dtype::DType::Extension(
            vortex_temporal::datetime::Timestamp::new(
                unit,
                vortex_array::dtype::Nullability::NonNullable,
            )
            .erased(),
        );
        let array = DateTimeParts::try_new(
            dtype,
            buffer![days].into_array(),
            ConstantArray::new(0i32, 1).into_array(),
            ConstantArray::new(0i32, 1).into_array(),
        )?
        .into_array();

        let err = execute_storage(array, &mut ctx).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
        Ok(())
    }

    #[test]
    fn decode_overflow_constant_seconds_returns_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = vortex_array::dtype::DType::Extension(
            vortex_temporal::datetime::Timestamp::new(
                TimeUnit::Milliseconds,
                vortex_array::dtype::Nullability::NonNullable,
            )
            .erased(),
        );
        let array = DateTimeParts::try_new(
            dtype,
            buffer![0i32, 0i32].into_array(),
            ConstantArray::new(i64::MAX, 2).into_array(),
            ConstantArray::new(0i32, 2).into_array(),
        )?
        .into_array();

        let err = execute_storage(array, &mut ctx).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
        Ok(())
    }

    #[test]
    fn decode_overflow_u64_days_out_of_range_returns_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = vortex_array::dtype::DType::Extension(
            vortex_temporal::datetime::Timestamp::new(
                TimeUnit::Seconds,
                vortex_array::dtype::Nullability::NonNullable,
            )
            .erased(),
        );
        let array = DateTimeParts::try_new(
            dtype,
            buffer![0u64, u64::MAX].into_array(),
            ConstantArray::new(0i32, 2).into_array(),
            ConstantArray::new(0i32, 2).into_array(),
        )?
        .into_array();

        let err = execute_storage(array, &mut ctx).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
        Ok(())
    }

    #[test]
    fn decode_ignores_overflow_in_null_days() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = Validity::from_iter([true, false]);
        let dtype = vortex_array::dtype::DType::Extension(
            vortex_temporal::datetime::Timestamp::new(
                TimeUnit::Nanoseconds,
                vortex_array::dtype::Nullability::Nullable,
            )
            .erased(),
        );
        let array = DateTimeParts::try_new(
            dtype,
            PrimitiveArray::new(buffer![1i64, i64::MAX], validity.clone()).into_array(),
            ConstantArray::new(0i32, 2).into_array(),
            ConstantArray::new(0i32, 2).into_array(),
        )?
        .into_array();

        let decoded = execute_storage(array, &mut ctx)?;
        let expected = PrimitiveArray::new(buffer![86_400_000_000_000i64, 0], validity);
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn decode_valid_u64_days_succeeds() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = vortex_array::dtype::DType::Extension(
            vortex_temporal::datetime::Timestamp::new(
                TimeUnit::Nanoseconds,
                vortex_array::dtype::Nullability::NonNullable,
            )
            .erased(),
        );
        let array = DateTimeParts::try_new(
            dtype,
            buffer![0u64, 1u64, 20_000u64].into_array(),
            buffer![0i32, 1i32, 2i32].into_array(),
            ConstantArray::new(5i32, 3).into_array(),
        )?
        .into_array();

        let decoded = execute_storage(array, &mut ctx)?;
        let expected = PrimitiveArray::new(
            buffer![
                5i64,
                86_400_000_000_000i64 + 1_000_000_000 + 5,
                20_000i64 * 86_400_000_000_000 + 2_000_000_000 + 5,
            ],
            Validity::NonNullable,
        );
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }
}
