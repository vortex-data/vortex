// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hint::black_box;
use std::mem::MaybeUninit;

use num_traits::AsPrimitive;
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
use vortex_error::VortexExpect as _;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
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

    match_each_integer_ptype!(days.ptype(), |D| {
        let days = days.as_slice::<D>();
        let (sec_slice, const_sec) = match &seconds {
            TimePart::Constant(s) => (None, *s),
            TimePart::Values(s) => (Some(s.as_slice::<i32>()), 0),
        };
        let (sub_slice, const_sub) = match &subseconds {
            TimePart::Constant(u) => (None, *u),
            TimePart::Values(u) => (Some(u.as_slice::<i32>()), 0),
        };
        let base_offset = const_sec.wrapping_mul(divisor).wrapping_add(const_sub);
        combine_parts_opt(days, sec_slice, sub_slice, base_offset, divisor, out);
    });
    // SAFETY: `combine_parts` writes every lane of `out`, which spans exactly `len` items.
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
            return Ok(Self::Constant(
                constant
                    .as_primitive()
                    .as_::<i64>()
                    .vortex_expect("non-nullable"),
            ));
        }

        // `split_temporal` produces `i32` seconds and subseconds, so this cast is normally a no-op.
        // Other widths are cast up front rather than instantiating the fused kernel for every width
        // combination.
        let values = part
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))?
            .execute::<PrimitiveArray>(ctx)?;
        Ok(Self::Values(values))
    }
}

/// Combines `days` with optional `i32` `seconds` and `subseconds` columns and a pre-folded
/// `base_offset = const_seconds * divisor + const_subseconds`.
pub(crate) trait DayScale: Copy + AsPrimitive<i64> {
    fn combine_into(
        days: &[Self],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
        out: &mut [MaybeUninit<i64>],
    );

    fn combine_in_place(
        _values: &mut [i64],
        _seconds: Option<&[i32]>,
        _subseconds: Option<&[i32]>,
        _base_offset: i64,
        _divisor: i64,
    ) -> bool {
        false
    }
}

macro_rules! dispatch_bools {
    (($b0:expr, $b1:expr, $b2:expr), | $c0:ident, $c1:ident, $c2:ident | $body:expr) => {
        match ($b0, $b1, $b2) {
            (true, true, true) => {
                const $c0: bool = true;
                const $c1: bool = true;
                const $c2: bool = true;
                $body
            }
            (true, true, false) => {
                const $c0: bool = true;
                const $c1: bool = true;
                const $c2: bool = false;
                $body
            }
            (true, false, true) => {
                const $c0: bool = true;
                const $c1: bool = false;
                const $c2: bool = true;
                $body
            }
            (true, false, false) => {
                const $c0: bool = true;
                const $c1: bool = false;
                const $c2: bool = false;
                $body
            }
            (false, true, true) => {
                const $c0: bool = false;
                const $c1: bool = true;
                const $c2: bool = true;
                $body
            }
            (false, true, false) => {
                const $c0: bool = false;
                const $c1: bool = true;
                const $c2: bool = false;
                $body
            }
            (false, false, true) => {
                const $c0: bool = false;
                const $c1: bool = false;
                const $c2: bool = true;
                $body
            }
            (false, false, false) => {
                const $c0: bool = false;
                const $c1: bool = false;
                const $c2: bool = false;
                $body
            }
        }
    };
}

/// Decomposes `day * day_scale` into 32-bit limbs (`i32 x i32 -> i64` low + `u32 x u32 -> u32 << 32`
/// high) and keeps the invariant limb scalars opaque outside the loop so LLVM does not re-fold them
/// into a 64-bit multiply, allowing clean 4-wide NEON (`smlal`/`mul` + widening shift) and AVX2
/// (`vpmuldq`) auto-vectorization without target-specific intrinsics.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn combine_signed32_loop<
    D: Copy + Into<i32>,
    const S_HI_ZERO: bool,
    const HAS_SEC: bool,
    const HAS_SUB: bool,
>(
    days: &[D],
    secs: &[i32],
    subs: &[i32],
    base_offset: i64,
    s_lo: i32,
    s_hi: u32,
    div32: i32,
    out: &mut [MaybeUninit<i64>],
) {
    let n = days.len();
    assert_eq!(out.len(), n);
    if HAS_SEC {
        assert_eq!(secs.len(), n);
    }
    if HAS_SUB {
        assert_eq!(subs.len(), n);
    }
    for i in 0..n {
        let day: i32 = days[i].into();
        let mut acc = base_offset.wrapping_add(i64::from(day) * i64::from(s_lo));
        if !S_HI_ZERO {
            let hi = (u64::from(day.cast_unsigned().wrapping_mul(s_hi)) << 32).cast_signed();
            acc = acc.wrapping_add(hi);
        }
        if HAS_SEC {
            acc = acc.wrapping_add(i64::from(secs[i]) * i64::from(div32));
        }
        if HAS_SUB {
            acc = acc.wrapping_add(i64::from(subs[i]));
        }
        out[i].write(acc);
    }
}

#[allow(clippy::cast_possible_truncation)]
fn combine_signed32<D: Copy + Into<i32>>(
    days: &[D],
    seconds: Option<&[i32]>,
    subseconds: Option<&[i32]>,
    base_offset: i64,
    divisor: i64,
    out: &mut [MaybeUninit<i64>],
) {
    let day_scale = SECONDS_PER_DAY * divisor;
    let raw_lo = day_scale as i32;
    let raw_hi = (day_scale.wrapping_sub(i64::from(raw_lo)) >> 32) as u32;
    let s_lo = black_box(raw_lo);
    let s_hi = black_box(raw_hi);
    let div32 = black_box(divisor as i32);
    let secs = seconds.unwrap_or(&[]);
    let subs = subseconds.unwrap_or(&[]);
    dispatch_bools!(
        (raw_hi == 0, seconds.is_some(), subseconds.is_some()),
        |S_HI_ZERO, HAS_SEC, HAS_SUB| {
            combine_signed32_loop::<D, S_HI_ZERO, HAS_SEC, HAS_SUB>(
                days,
                secs,
                subs,
                base_offset,
                s_lo,
                s_hi,
                div32,
                out,
            );
        }
    );
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn combine_u32_loop<const S_HI_ZERO: bool, const HAS_SEC: bool, const HAS_SUB: bool>(
    days: &[u32],
    secs: &[i32],
    subs: &[i32],
    base_offset: i64,
    s_lo: u32,
    s_hi: u32,
    div32: i32,
    out: &mut [MaybeUninit<i64>],
) {
    let n = days.len();
    assert_eq!(out.len(), n);
    if HAS_SEC {
        assert_eq!(secs.len(), n);
    }
    if HAS_SUB {
        assert_eq!(subs.len(), n);
    }
    let base_u = base_offset.cast_unsigned();
    for i in 0..n {
        let day = days[i];
        let mut acc_u = base_u.wrapping_add(u64::from(day) * u64::from(s_lo));
        if !S_HI_ZERO {
            acc_u = acc_u.wrapping_add(u64::from(day.wrapping_mul(s_hi)) << 32);
        }
        let mut acc = acc_u.cast_signed();
        if HAS_SEC {
            acc = acc.wrapping_add(i64::from(secs[i]) * i64::from(div32));
        }
        if HAS_SUB {
            acc = acc.wrapping_add(i64::from(subs[i]));
        }
        out[i].write(acc);
    }
}

/// Decomposes 64-bit `day * day_scale` (mod `2^64`) into 32-bit limbs (`u32 x u32 -> u64` low plus
/// `u32 x u32 -> u32 << 32` cross terms) so LLVM auto-vectorizes 4 `i64`/`u64` lanes per iteration
/// using `uzp1`/`uzp2` + `mul`/`mla` + `umlal` + `smlal` without scalarizing 64-bit multiplies.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn combine_wide64_loop<
    D: Copy + AsPrimitive<u64>,
    const S_HI_ZERO: bool,
    const HAS_SEC: bool,
    const HAS_SUB: bool,
>(
    days: &[D],
    secs: &[i32],
    subs: &[i32],
    base_offset: i64,
    s_lo: u32,
    s_hi: u32,
    div32: i32,
    out: &mut [MaybeUninit<i64>],
) {
    let n = days.len();
    assert_eq!(out.len(), n);
    if HAS_SEC {
        assert_eq!(secs.len(), n);
    }
    if HAS_SUB {
        assert_eq!(subs.len(), n);
    }
    let base_u = base_offset.cast_unsigned();
    for i in 0..n {
        let day: u64 = days[i].as_();
        let d_lo = day as u32;
        let d_hi = (day >> 32) as u32;
        let cross = if S_HI_ZERO {
            d_hi.wrapping_mul(s_lo)
        } else {
            d_hi.wrapping_mul(s_lo)
                .wrapping_add(d_lo.wrapping_mul(s_hi))
        };
        let lo_prod = u64::from(d_lo) * u64::from(s_lo);
        let mut acc = base_u
            .wrapping_add(lo_prod)
            .wrapping_add(u64::from(cross) << 32)
            .cast_signed();
        if HAS_SEC {
            acc = acc.wrapping_add(i64::from(secs[i]) * i64::from(div32));
        }
        if HAS_SUB {
            acc = acc.wrapping_add(i64::from(subs[i]));
        }
        out[i].write(acc);
    }
}

#[allow(clippy::cast_possible_truncation)]
fn combine_wide64<D: Copy + AsPrimitive<u64>>(
    days: &[D],
    seconds: Option<&[i32]>,
    subseconds: Option<&[i32]>,
    base_offset: i64,
    divisor: i64,
    out: &mut [MaybeUninit<i64>],
) {
    let day_scale = (SECONDS_PER_DAY * divisor).cast_unsigned();
    let raw_lo = day_scale as u32;
    let raw_hi = (day_scale >> 32) as u32;
    let s_lo = black_box(raw_lo);
    let s_hi = black_box(raw_hi);
    let div32 = black_box(divisor as i32);
    let secs = seconds.unwrap_or(&[]);
    let subs = subseconds.unwrap_or(&[]);
    dispatch_bools!(
        (raw_hi == 0, seconds.is_some(), subseconds.is_some()),
        |S_HI_ZERO, HAS_SEC, HAS_SUB| {
            combine_wide64_loop::<D, S_HI_ZERO, HAS_SEC, HAS_SUB>(
                days,
                secs,
                subs,
                base_offset,
                s_lo,
                s_hi,
                div32,
                out,
            );
        }
    );
}

#[allow(clippy::cast_possible_truncation)]
fn combine_i64_in_place_loop<const S_HI_ZERO: bool, const HAS_SEC: bool, const HAS_SUB: bool>(
    values: &mut [i64],
    secs: &[i32],
    subs: &[i32],
    base_offset: i64,
    s_lo: u32,
    s_hi: u32,
    div32: i32,
) {
    let n = values.len();
    if HAS_SEC {
        assert_eq!(secs.len(), n);
    }
    if HAS_SUB {
        assert_eq!(subs.len(), n);
    }
    let base_u = base_offset.cast_unsigned();
    for i in 0..n {
        let day = values[i].cast_unsigned();
        let d_lo = day as u32;
        let d_hi = (day >> 32) as u32;
        let cross = if S_HI_ZERO {
            d_hi.wrapping_mul(s_lo)
        } else {
            d_hi.wrapping_mul(s_lo)
                .wrapping_add(d_lo.wrapping_mul(s_hi))
        };
        let lo_prod = u64::from(d_lo) * u64::from(s_lo);
        let mut acc = base_u
            .wrapping_add(lo_prod)
            .wrapping_add(u64::from(cross) << 32)
            .cast_signed();
        if HAS_SEC {
            acc = acc.wrapping_add(i64::from(secs[i]) * i64::from(div32));
        }
        if HAS_SUB {
            acc = acc.wrapping_add(i64::from(subs[i]));
        }
        values[i] = acc;
    }
}

#[allow(clippy::cast_possible_truncation)]
fn combine_i64_in_place(
    values: &mut [i64],
    seconds: Option<&[i32]>,
    subseconds: Option<&[i32]>,
    base_offset: i64,
    divisor: i64,
) {
    let day_scale = (SECONDS_PER_DAY * divisor).cast_unsigned();
    let raw_lo = day_scale as u32;
    let raw_hi = (day_scale >> 32) as u32;
    let s_lo = black_box(raw_lo);
    let s_hi = black_box(raw_hi);
    let div32 = black_box(divisor as i32);
    let secs = seconds.unwrap_or(&[]);
    let subs = subseconds.unwrap_or(&[]);
    dispatch_bools!(
        (raw_hi == 0, seconds.is_some(), subseconds.is_some()),
        |S_HI_ZERO, HAS_SEC, HAS_SUB| {
            combine_i64_in_place_loop::<S_HI_ZERO, HAS_SEC, HAS_SUB>(
                values,
                secs,
                subs,
                base_offset,
                s_lo,
                s_hi,
                div32,
            );
        }
    );
}

macro_rules! impl_signed32_day_scale {
    ($($t:ty),+ $(,)?) => {
        $(
            impl DayScale for $t {
                fn combine_into(
                    days: &[Self],
                    seconds: Option<&[i32]>,
                    subseconds: Option<&[i32]>,
                    base_offset: i64,
                    divisor: i64,
                    out: &mut [MaybeUninit<i64>],
                ) {
                    combine_signed32(days, seconds, subseconds, base_offset, divisor, out);
                }
            }
        )+
    };
}

impl_signed32_day_scale!(i8, u8, i16, u16, i32);

impl DayScale for u32 {
    #[allow(clippy::cast_possible_truncation)]
    fn combine_into(
        days: &[Self],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
        out: &mut [MaybeUninit<i64>],
    ) {
        let day_scale = (SECONDS_PER_DAY * divisor).cast_unsigned();
        let raw_lo = day_scale as u32;
        let raw_hi = (day_scale >> 32) as u32;
        let s_lo = black_box(raw_lo);
        let s_hi = black_box(raw_hi);
        let div32 = black_box(divisor as i32);
        let secs = seconds.unwrap_or(&[]);
        let subs = subseconds.unwrap_or(&[]);
        dispatch_bools!(
            (raw_hi == 0, seconds.is_some(), subseconds.is_some()),
            |S_HI_ZERO, HAS_SEC, HAS_SUB| {
                combine_u32_loop::<S_HI_ZERO, HAS_SEC, HAS_SUB>(
                    days,
                    secs,
                    subs,
                    base_offset,
                    s_lo,
                    s_hi,
                    div32,
                    out,
                );
            }
        );
    }
}

impl DayScale for i64 {
    fn combine_into(
        days: &[Self],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
        out: &mut [MaybeUninit<i64>],
    ) {
        combine_wide64(days, seconds, subseconds, base_offset, divisor, out);
    }

    fn combine_in_place(
        values: &mut [i64],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
    ) -> bool {
        combine_i64_in_place(values, seconds, subseconds, base_offset, divisor);
        true
    }
}

impl DayScale for u64 {
    fn combine_into(
        days: &[Self],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
        out: &mut [MaybeUninit<i64>],
    ) {
        combine_wide64(days, seconds, subseconds, base_offset, divisor, out);
    }

    fn combine_in_place(
        values: &mut [i64],
        seconds: Option<&[i32]>,
        subseconds: Option<&[i32]>,
        base_offset: i64,
        divisor: i64,
    ) -> bool {
        combine_i64_in_place(values, seconds, subseconds, base_offset, divisor);
        true
    }
}

/// Writes `days * 86_400 * divisor + seconds * divisor + subseconds + base_offset` into `out`.
#[inline]
pub(crate) fn combine_parts_opt<D: DayScale>(
    days: &[D],
    seconds: Option<&[i32]>,
    subseconds: Option<&[i32]>,
    base_offset: i64,
    divisor: i64,
    out: &mut [MaybeUninit<i64>],
) {
    D::combine_into(days, seconds, subseconds, base_offset, divisor, out);
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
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
}
