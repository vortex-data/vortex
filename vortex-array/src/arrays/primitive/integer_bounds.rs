// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integer bounds and sortedness for array validation and integer narrowing.
//!
//! These read the array's `Min`, `Max`, `IsSorted` and `IsStrictSorted` statistics, which are
//! cached and computed by the aggregate functions the session registers, using any kernel the
//! encoding provides. Bounds are computed with the `min_max` aggregate, so both extrema take one
//! pass. When a statistic has no answer, because the session registers no aggregate
//! for it, the array is executed to a [`PrimitiveArray`] and scanned once instead, and the scanned
//! `Min`, `Max` and `NullCount` are cached. Validation therefore works in every session.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::NumericalAggregateOpts;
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
    if let Some(min) = stats.get(Stat::Min).as_exact()
        && let Some(max) = stats.get(Stat::Max).as_exact()
        && let Some(bounds) = bounds_from(array, &min, &max)
    {
        return Ok(Some(bounds));
    }

    // Compute both extrema in one pass with the session's `min_max` aggregate.
    match session_min_max(array, ctx)? {
        SessionMinMax::Empty => return Ok(None),
        SessionMinMax::Bounds(min, max) => {
            if let Some(bounds) = bounds_from(array, &min, &max) {
                if let (Some(min), Some(max)) = (min.value(), max.value()) {
                    stats.set(Stat::Min, Precision::Exact(min.clone()));
                    stats.set(Stat::Max, Precision::Exact(max.clone()));
                }
                // Cache the null count too, as computing the `Min` and `Max` statistics does.
                if stats.get(Stat::NullCount).as_exact().is_none() {
                    stats.set(Stat::NullCount, Precision::exact(array.invalid_count(ctx)?));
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

/// Outcome of running the session's `vortex.min_max` aggregate on an array.
pub(crate) enum SessionMinMax {
    /// The session has no `vortex.min_max` aggregate registered, or it does not support the dtype.
    Unsupported,
    /// The aggregate ran and reported no valid values.
    Empty,
    /// The aggregate ran and returned `(min, max)` scalars.
    Bounds(Scalar, Scalar),
}

/// Evaluates the session's `vortex.min_max` aggregate (skipping NaNs) if registered and supported
/// for `array`'s dtype.
pub(crate) fn session_min_max(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<SessionMinMax> {
    static MIN_MAX_ID: CachedId = CachedId::new("vortex.min_max");
    let session = ctx.session();
    let Some(min_max) = session.aggregate_fns().resolve_bound(
        *MIN_MAX_ID,
        NumericalAggregateOpts::skip_nans_bytes(),
        session,
    )?
    else {
        return Ok(SessionMinMax::Unsupported);
    };
    let Some(result) = min_max.try_aggregate(array, ctx)? else {
        return Ok(SessionMinMax::Unsupported);
    };
    if result.is_null() {
        return Ok(SessionMinMax::Empty);
    }
    let min = result
        .as_struct()
        .field_by_idx(0)
        .vortex_expect("min_max has a min field");
    let max = result
        .as_struct()
        .field_by_idx(1)
        .vortex_expect("min_max has a max field");
    Ok(SessionMinMax::Bounds(min, max))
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

/// Executes `array` to a [`PrimitiveArray`] and scans its elements once, caching `Min`, `Max`
/// and `NullCount`.
fn scan_array(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ScannedBounds> {
    let primitive = array.clone().execute::<PrimitiveArray>(ctx)?;
    let mask = PrimitiveArrayExt::validity(&primitive).execute_mask(primitive.len(), ctx)?;

    let stats = array.statistics();
    stats.set(
        Stat::NullCount,
        Precision::exact(primitive.len() - mask.true_count()),
    );

    match_each_integer_ptype!(array.dtype().as_ptype(), |P| {
        let scanned = scan(primitive.as_slice::<P>(), &mask);
        let bounds = scanned.bounds.map(|(min, max)| {
            stats.set(Stat::Min, Precision::exact(min));
            stats.set(Stat::Max, Precision::exact(max));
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

/// Returns the minimum and maximum of valid values and the sortedness of all elements,
/// ordering nulls before all valid values to match the `IsSorted` and `IsStrictSorted` aggregates.
fn scan<P: Copy + PartialOrd>(values: &[P], mask: &Mask) -> Scanned<P> {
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
            Precision::Absent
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
        Ok(())
    }
}
