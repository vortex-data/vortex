// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integer bounds and sortedness for array validation and integer narrowing.
//!
//! These read the array's `Min`, `Max`, `IsSorted` and `IsStrictSorted` statistics, which are
//! cached and computed by the function the session registers for statistics, using any kernel the
//! encoding provides. Both extrema are computed in one pass. When a statistic has no answer,
//! because the session registers no function for statistics, the array is executed to a
//! [`PrimitiveArray`] and scanned once instead, and the scanned `Min`, `Max` and `NullCount` are
//! cached. Validation therefore works in every session.

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::arrays::PrimitiveArray;
use crate::arrays::primitive::PrimitiveArrayExt;
use crate::match_each_integer_ptype;
use crate::scalar::Scalar;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;

/// The minimum and maximum of the valid values of an integer array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerBounds {
    /// The smallest valid value.
    pub min: i128,
    /// The largest valid value.
    pub max: i128,
}

/// Returns the [`IntegerBounds`] of the valid values of `array`, or `None` if it has no valid
/// values.
///
/// # Errors
///
/// Fails if `array` is not an integer array, or if computing its statistics or executing it to a
/// [`PrimitiveArray`] fails.
pub fn integer_bounds(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<IntegerBounds>> {
    ensure_int(array)?;
    let stats = array.statistics();
    if !ctx.ignore_stats()
        && let Some(min) = stats.get(Stat::Min).as_exact()
        && let Some(max) = stats.get(Stat::Max).as_exact()
        && let Some(bounds) = bounds_from(array, &min, &max)
    {
        return Ok(Some(bounds));
    }

    // Compute both extrema in one pass with the session.
    match session_min_max(array, ctx)? {
        SessionMinMax::Empty => return Ok(None),
        SessionMinMax::Bounds(min, max) => {
            if let Some(bounds) = bounds_from(array, &min, &max) {
                if !ctx.ignore_stats() {
                    if let (Some(min), Some(max)) = (min.value(), max.value()) {
                        stats.set(Stat::Min, Precision::Exact(min.clone()));
                        stats.set(Stat::Max, Precision::Exact(max.clone()));
                    }
                    // Cache the null count too, as computing the `Min` and `Max` statistics does.
                    if stats.get(Stat::NullCount).as_exact().is_none() {
                        stats.set(Stat::NullCount, Precision::exact(array.invalid_count(ctx)?));
                    }
                }
                return Ok(Some(bounds));
            }
        }
        SessionMinMax::Unsupported => {}
    }

    Ok(scan_array(array, ctx)?.bounds)
}

/// Returns whether `array` is in non-decreasing order, with nulls sorting before all valid values.
///
/// # Errors
///
/// Fails if `array` is not an integer array, or if computing its statistics or executing it to a
/// [`PrimitiveArray`] fails.
pub fn integer_is_sorted(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    sortedness(array, Stat::IsSorted, ctx)
}

/// Returns whether `array` is in strictly increasing order, with at most one leading null.
///
/// # Errors
///
/// Fails if `array` is not an integer array, or if computing its statistics or executing it to a
/// [`PrimitiveArray`] fails.
pub fn integer_is_strict_sorted(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    sortedness(array, Stat::IsStrictSorted, ctx)
}

fn sortedness(array: &ArrayRef, stat: Stat, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    ensure_int(array)?;
    if let Some(sorted) = array
        .statistics()
        .compute_stat(stat, ctx)?
        .and_then(|s| s.as_bool().value())
    {
        return Ok(sorted);
    }
    let scanned = scan_array(array, ctx)?;
    Ok(match stat {
        Stat::IsStrictSorted => scanned.is_strict_sorted,
        _ => scanned.is_sorted,
    })
}

fn ensure_int(array: &ArrayRef) -> VortexResult<()> {
    vortex_ensure!(
        array.dtype().is_int(),
        "integer bounds require an integer array, got {}",
        array.dtype()
    );
    Ok(())
}

/// Outcome of computing the `Min` and `Max` statistics of an array with the session.
pub(crate) enum SessionMinMax {
    /// The session cannot compute statistics, or the array is not on the host.
    Unsupported,
    /// The array has no valid values.
    Empty,
    /// The `(min, max)` scalars of the valid values.
    Bounds(Scalar, Scalar),
}

/// Computes the `Min` and `Max` statistics of an integer or boolean `array` with the function the
/// session registers for statistics, which uses any kernel the encoding provides.
pub(crate) fn session_min_max(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<SessionMinMax> {
    if !array.is_host() || ctx.session().aggregate_fns().compute_stat_fn().is_none() {
        return Ok(SessionMinMax::Unsupported);
    }

    // Both extrema are computed in one pass and cached, so the second call reads the cache.
    let stats = array.statistics();
    let min = stats.compute_stat(Stat::Min, ctx)?;
    let max = stats.compute_stat(Stat::Max, ctx)?;

    Ok(match min.zip(max) {
        Some((min, max)) => SessionMinMax::Bounds(min, max),
        None => SessionMinMax::Empty,
    })
}

fn bounds_from(array: &ArrayRef, min: &Scalar, max: &Scalar) -> Option<IntegerBounds> {
    Some(IntegerBounds {
        min: as_i128(array, min)?,
        max: as_i128(array, max)?,
    })
}

fn as_i128(array: &ArrayRef, scalar: &Scalar) -> Option<i128> {
    match_each_integer_ptype!(array.dtype().as_ptype(), |P| {
        scalar.as_primitive().as_::<P>().map(i128::from)
    })
}

/// The bounds and sortedness of an integer array, widened to `i128`.
struct ScannedBounds {
    bounds: Option<IntegerBounds>,
    is_sorted: bool,
    is_strict_sorted: bool,
}

/// Executes `array` to a [`PrimitiveArray`] and scans its elements once, caching `Min`, `Max`,
/// `NullCount`, `IsSorted` and `IsStrictSorted`.
fn scan_array(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ScannedBounds> {
    let primitive = array.clone().execute::<PrimitiveArray>(ctx)?;
    let mask = PrimitiveArrayExt::validity(&primitive).execute_mask(primitive.len(), ctx)?;

    let cache_stats = !ctx.ignore_stats();
    let stats = array.statistics();
    if cache_stats {
        stats.set(
            Stat::NullCount,
            Precision::exact(primitive.len() - mask.true_count()),
        );
    }

    match_each_integer_ptype!(array.dtype().as_ptype(), |P| {
        let scanned = scan(primitive.as_slice::<P>(), &mask);
        if cache_stats {
            stats.set(Stat::IsSorted, Precision::exact(scanned.is_sorted));
            stats.set(
                Stat::IsStrictSorted,
                Precision::exact(scanned.is_strict_sorted),
            );
        }

        let bounds = scanned.bounds.map(|(min, max)| {
            if cache_stats {
                stats.set(Stat::Min, Precision::exact(min));
                stats.set(Stat::Max, Precision::exact(max));
            }
            IntegerBounds {
                min: i128::from(min),
                max: i128::from(max),
            }
        });
        Ok(ScannedBounds {
            bounds,
            is_sorted: scanned.is_sorted,
            is_strict_sorted: scanned.is_strict_sorted,
        })
    })
}

/// The bounds and sortedness of an array's elements, in the values' own type.
struct Scanned<P> {
    bounds: Option<(P, P)>,
    is_sorted: bool,
    is_strict_sorted: bool,
}

/// Returns whether `slice` is in non-decreasing order (`slice[i] <= slice[i + 1]`).
#[inline]
pub(crate) fn is_sorted_slice<P: Ord + Copy>(slice: &[P]) -> bool {
    const CHUNK: usize = 256;
    let mut pos = 0;
    while pos + CHUNK < slice.len() {
        let prev = &slice[pos..pos + CHUNK];
        let next = &slice[pos + 1..pos + 1 + CHUNK];
        let mut ok = true;
        for idx in 0..CHUNK {
            ok &= prev[idx] <= next[idx];
        }
        if !ok {
            return false;
        }
        pos += CHUNK;
    }
    slice[pos..].windows(2).all(|window| window[0] <= window[1])
}

/// Returns whether `slice` is in strictly increasing order (`slice[i] < slice[i + 1]`).
#[inline]
pub(crate) fn is_strict_sorted_slice<P: Ord + Copy>(slice: &[P]) -> bool {
    const CHUNK: usize = 256;
    let mut pos = 0;
    while pos + CHUNK < slice.len() {
        let prev = &slice[pos..pos + CHUNK];
        let next = &slice[pos + 1..pos + 1 + CHUNK];
        let mut ok = true;
        for idx in 0..CHUNK {
            ok &= prev[idx] < next[idx];
        }
        if !ok {
            return false;
        }
        pos += CHUNK;
    }
    slice[pos..].windows(2).all(|window| window[0] < window[1])
}

/// Returns the minimum and maximum of valid values and the sortedness of all elements,
/// ordering nulls before all valid values to match the `IsSorted` and `IsStrictSorted` aggregates.
fn scan<P: Copy + Ord>(values: &[P], mask: &Mask) -> Scanned<P> {
    if let Mask::AllTrue(_) = mask {
        let Some(&first) = values.first() else {
            return Scanned {
                bounds: None,
                is_sorted: true,
                is_strict_sorted: true,
            };
        };
        let mut min = first;
        let mut max = first;
        let mut is_sorted = true;
        let mut is_strict_sorted = true;
        let mut prev = first;
        for &value in &values[1..] {
            min = min.min(value);
            max = max.max(value);
            is_sorted &= prev <= value;
            is_strict_sorted &= prev < value;
            prev = value;
        }
        return Scanned {
            bounds: Some((min, max)),
            is_sorted,
            is_strict_sorted,
        };
    }

    let mut elements = values.iter().enumerate().map(|(idx, &value)| {
        let valid = match mask {
            Mask::AllTrue(_) => true,
            Mask::AllFalse(_) => false,
            Mask::Values(bits) => bits.value(idx),
        };
        valid.then_some(value)
    });

    let Some(first) = elements.next() else {
        return Scanned {
            bounds: None,
            is_sorted: true,
            is_strict_sorted: true,
        };
    };

    let mut bounds = first.map(|value| (value, value));
    let mut is_sorted = true;
    let mut is_strict_sorted = true;
    let mut prev = first;
    for current in elements {
        if let Some(value) = current {
            bounds = match bounds {
                Some((min, max)) => Some((
                    if value < min { value } else { min },
                    if value > max { value } else { max },
                )),
                None => Some((value, value)),
            };
        }
        is_sorted &= prev <= current;
        is_strict_sorted &= prev < current;
        prev = current;
    }
    Scanned {
        bounds,
        is_sorted,
        is_strict_sorted,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::IntegerBounds;
    use super::integer_bounds;
    use super::integer_is_sorted;
    use super::integer_is_strict_sorted;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::PrimitiveArray;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::stats::StatsProviderExt;

    /// A session registering no aggregate functions, so statistics fall back to scanning.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn scans_sorted_values() -> VortexResult<()> {
        let array = PrimitiveArray::from_iter([0u32, 2, 2, 7]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            integer_bounds(&array, &mut ctx)?,
            Some(IntegerBounds { min: 0, max: 7 })
        );
        assert!(integer_is_sorted(&array, &mut ctx)?);
        assert!(!integer_is_strict_sorted(&array, &mut ctx)?);
        assert_eq!(
            array.statistics().get_as::<u32>(Stat::Max),
            Precision::exact(7u32)
        );
        assert_eq!(
            array.statistics().get_as::<bool>(Stat::IsSorted),
            Precision::exact(true)
        );
        assert_eq!(
            array.statistics().get_as::<bool>(Stat::IsStrictSorted),
            Precision::exact(false)
        );
        Ok(())
    }

    #[test]
    fn scan_orders_nulls_first() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let interleaved =
            PrimitiveArray::from_option_iter([Some(5i64), None, Some(6)]).into_array();
        assert_eq!(
            integer_bounds(&interleaved, &mut ctx)?,
            Some(IntegerBounds { min: 5, max: 6 })
        );
        assert!(!integer_is_sorted(&interleaved, &mut ctx)?);
        assert!(!integer_is_strict_sorted(&interleaved, &mut ctx)?);
        assert_eq!(
            interleaved.statistics().get_as::<usize>(Stat::NullCount),
            Precision::exact(1usize)
        );

        let single_leading_null =
            PrimitiveArray::from_option_iter([None, Some(5i64), Some(6)]).into_array();
        assert!(integer_is_sorted(&single_leading_null, &mut ctx)?);
        assert!(integer_is_strict_sorted(&single_leading_null, &mut ctx)?);

        let two_leading_nulls =
            PrimitiveArray::from_option_iter([None, None, Some(5i64)]).into_array();
        assert!(integer_is_sorted(&two_leading_nulls, &mut ctx)?);
        assert!(!integer_is_strict_sorted(&two_leading_nulls, &mut ctx)?);

        Ok(())
    }

    #[test]
    fn all_null_array_has_no_bounds_and_is_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let single_null = PrimitiveArray::from_option_iter([None::<u8>]).into_array();
        assert_eq!(integer_bounds(&single_null, &mut ctx)?, None);
        assert!(integer_is_sorted(&single_null, &mut ctx)?);
        assert!(integer_is_strict_sorted(&single_null, &mut ctx)?);

        let two_nulls = PrimitiveArray::from_option_iter([None::<u8>, None]).into_array();
        assert_eq!(integer_bounds(&two_nulls, &mut ctx)?, None);
        assert!(integer_is_sorted(&two_nulls, &mut ctx)?);
        assert!(!integer_is_strict_sorted(&two_nulls, &mut ctx)?);

        Ok(())
    }

    /// Exact statistics are read instead of scanning. They deliberately disagree with the values,
    /// which a scan would report.
    #[test]
    fn reads_exact_statistics() -> VortexResult<()> {
        let array = PrimitiveArray::from_iter([3i32, 1, 2]).into_array();
        let stats = array.statistics();
        stats.set(Stat::Min, Precision::exact(-10i32));
        stats.set(Stat::Max, Precision::exact(10i32));
        stats.set(Stat::IsSorted, Precision::exact(true));
        stats.set(Stat::IsStrictSorted, Precision::exact(true));
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            integer_bounds(&array, &mut ctx)?,
            Some(IntegerBounds { min: -10, max: 10 })
        );
        assert!(integer_is_sorted(&array, &mut ctx)?);
        assert!(integer_is_strict_sorted(&array, &mut ctx)?);

        assert!(!ctx.without_stats(|ctx| integer_is_sorted(&array, ctx))?);
        assert!(!ctx.without_stats(|ctx| integer_is_strict_sorted(&array, ctx))?);
        assert_eq!(
            ctx.without_stats(|ctx| integer_bounds(&array, ctx))?,
            Some(IntegerBounds { min: 1, max: 3 })
        );
        Ok(())
    }
}
