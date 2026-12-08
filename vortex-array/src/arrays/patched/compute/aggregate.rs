// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregate kernels for [`Patched`] arrays.
//!
//! Patches replace both the value and the validity of their rows, so every kernel removes the
//! contribution of the replaced base rows. A `Patched(Constant)` base, which replaces the Sparse
//! encoding, is computed exactly from the fill value and the patch values. Other bases are only
//! handled where the replaced rows can be removed exactly, by taking the base at the patched
//! positions; everything else falls back to decoding.

use vortex_buffer::BufferMut;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::aggregate_fn::Accumulator;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::AggregateFnVTable as _;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::EmptyOptions;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::is_constant::IsConstant;
use crate::aggregate_fn::fns::is_constant::is_constant;
use crate::aggregate_fn::fns::min_max::MinMax;
use crate::aggregate_fn::fns::min_max::MinMaxResult;
use crate::aggregate_fn::fns::min_max::make_minmax_dtype;
use crate::aggregate_fn::fns::min_max::min_max;
use crate::aggregate_fn::fns::nan_count::NanCount;
use crate::aggregate_fn::fns::nan_count::nan_count;
use crate::aggregate_fn::fns::null_count::NullCount;
use crate::aggregate_fn::fns::null_count::null_count;
use crate::aggregate_fn::fns::sum::Sum;
use crate::aggregate_fn::fns::sum::sum;
use crate::aggregate_fn::fns::sum_v2::SumV2;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::arrays::ConstantArray;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::indices::visit_array_chunks;
use crate::dtype::DType;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::Nullability::Nullable;
use crate::dtype::PType;
use crate::scalar::Scalar;

/// Number of rows that keep their base value.
fn unpatched_len(array: ArrayView<'_, Patched>) -> usize {
    array.len() - array.patch_values().len()
}

/// The base rows that the patches replace, in patch order.
fn replaced_rows(array: ArrayView<'_, Patched>, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let offset = array.offset;
    let mut rows = BufferMut::<u64>::with_capacity(array.patch_values().len());
    visit_array_chunks(array, ctx, |base, local| {
        rows.extend(
            local
                .iter()
                .map(|&i| (base + usize::from(i) - offset) as u64),
        )
    })?;
    array.inner().take(rows.freeze().into_array())
}

/// Count the rows of `array` that `count` matches: the base's count, less that of the replaced
/// base rows from [`replaced_rows`], plus that of the patches.
fn replaced_count(
    array: ArrayView<'_, Patched>,
    replaced: &ArrayRef,
    count: fn(&ArrayRef, &mut ExecutionCtx) -> VortexResult<usize>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    let base = count(array.inner(), ctx)?;
    let replaced = count(replaced, ctx)?;
    Ok(base - replaced + count(array.patch_values(), ctx)?)
}

fn patched_null_count(
    array: ArrayView<'_, Patched>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    if !array.dtype().is_nullable() {
        return Ok(0);
    }
    if let Some(fill) = array.inner().as_constant() {
        let fill_nulls = if fill.is_null() {
            unpatched_len(array)
        } else {
            0
        };
        return Ok(fill_nulls + null_count(array.patch_values(), ctx)?);
    }
    replaced_count(array, &replaced_rows(array, ctx)?, null_count, ctx)
}

/// `null_count` of a [`Patched`] array, from the base and patch null counts.
#[derive(Debug)]
pub(crate) struct PatchedNullCountKernel;

impl DynAggregateKernel for PatchedNullCountKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<NullCount>() {
            return Ok(None);
        }
        let Some(array) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };
        let nulls = patched_null_count(array, ctx)? as u64;
        Ok(Some(Scalar::primitive(nulls, NonNullable)))
    }
}

/// `nan_count` of a floating-point [`Patched`] array, from the base and patch NaN counts.
#[derive(Debug)]
pub(crate) struct PatchedNanCountKernel;

impl DynAggregateKernel for PatchedNanCountKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<NanCount>() {
            return Ok(None);
        }
        let Some(array) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };
        if NanCount
            .return_dtype(&EmptyOptions, batch.dtype())
            .is_none()
        {
            return Ok(None);
        }
        let nans = match array.inner().as_constant() {
            Some(fill) => {
                let fill_nans = if fill.as_primitive_opt().is_some_and(|p| p.is_nan()) {
                    unpatched_len(array)
                } else {
                    0
                };
                fill_nans + nan_count(array.patch_values(), ctx)?
            }
            None => replaced_count(array, &replaced_rows(array, ctx)?, nan_count, ctx)?,
        };
        Ok(Some(Scalar::primitive(nans as u64, NonNullable)))
    }
}

/// `sum` and `sum_v2` of a [`Patched`] array.
///
/// A constant base contributes `fill * (len - patches)`. Over another integer base, the sum of the
/// replaced base rows is subtracted from the base's sum. Both are declined when the order of
/// summation could change whether a signed sum overflows, and floats over a non-constant base are
/// declined because subtraction would not round like the decoded sum.
#[derive(Debug)]
pub(crate) struct PatchedSumKernel;

impl DynAggregateKernel for PatchedSumKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<Sum>() && !aggregate_fn.is::<SumV2>() {
            return Ok(None);
        }
        let Some(array) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };
        match array.inner().as_constant() {
            Some(fill) => constant_sum(array, fill, aggregate_fn, ctx),
            None => replaced_integer_sum(array, aggregate_fn, ctx),
        }
    }
}

fn constant_sum(
    array: ArrayView<'_, Patched>,
    fill: &Scalar,
    aggregate_fn: &AggregateFnRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    let n_fill = unpatched_len(array);
    if array.dtype().is_signed_int() {
        // Bound every partial sum of the decoded rows, whatever their order.
        let patch_magnitude =
            match min_max(array.patch_values(), ctx, NumericalAggregateOpts::default())? {
                Some(MinMaxResult { min, max }) => magnitude(&min)?.max(magnitude(&max)?),
                None => 0,
            };
        let bound = magnitude(fill)? * n_fill as u128
            + patch_magnitude * array.patch_values().len() as u128;
        if bound > i64::MAX as u128 {
            return Ok(None);
        }
    }

    let mut acc = aggregate_fn.accumulator(array.dtype())?;
    if n_fill > 0 {
        acc.accumulate(&ConstantArray::new(fill.clone(), n_fill).into_array(), ctx)?;
    }
    if !array.patch_values().is_empty() {
        acc.accumulate(array.patch_values(), ctx)?;
    }
    Ok(Some(acc.partial_scalar()?))
}

fn replaced_integer_sum(
    array: ArrayView<'_, Patched>,
    aggregate_fn: &AggregateFnRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    let signed = match array.dtype() {
        DType::Bool(_) => false,
        DType::Primitive(ptype, _) if ptype.is_unsigned_int() => false,
        DType::Primitive(ptype, _) if ptype.is_signed_int() => {
            // Without value bounds, only narrow types are known not to overflow in any order.
            let type_magnitude = 1u128 << (ptype.bit_width() - 1);
            if type_magnitude * array.len() as u128 > i64::MAX as u128 {
                return Ok(None);
            }
            true
        }
        _ => return Ok(None),
    };

    // An unsigned sum only grows, so it overflows exactly when the total does, in any order.
    let Some(base) = integer_value(&sum(array.inner(), ctx)?)? else {
        return Ok(None);
    };
    let replaced_rows = replaced_rows(array, ctx)?;
    let Some(replaced) = integer_value(&sum(&replaced_rows, ctx)?)? else {
        return Ok(None);
    };
    let Some(patches) = integer_value(&sum(array.patch_values(), ctx)?)? else {
        return Ok(None);
    };
    let total = base - replaced + patches;
    let total = if signed {
        i64::try_from(total)
            .ok()
            .map(|v| Scalar::primitive(v, Nullable))
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::I64, Nullable)))
    } else {
        u64::try_from(total)
            .ok()
            .map(|v| Scalar::primitive(v, Nullable))
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::U64, Nullable)))
    };

    if aggregate_fn.is::<SumV2>() {
        // The base is not constant here, so count nulls from the replaced rows already taken.
        let nulls = if array.dtype().is_nullable() {
            replaced_count(array, &replaced_rows, null_count, ctx)?
        } else {
            0
        };
        let is_empty = nulls == array.len();
        return Ok(Some(SumV2::partial_from_sum(total, is_empty)?));
    }
    Ok(Some(total))
}

/// The value of an integer scalar, or `None` if it is null.
///
/// A null sum is one that overflowed.
fn integer_value(scalar: &Scalar) -> VortexResult<Option<i128>> {
    let Some(value) = scalar.as_primitive().pvalue() else {
        return Ok(None);
    };
    Ok(Some(if scalar.dtype().is_unsigned_int() {
        i128::from(value.cast::<u64>()?)
    } else {
        i128::from(value.cast::<i64>()?)
    }))
}

/// The absolute value of an integer scalar, zero when null.
fn magnitude(scalar: &Scalar) -> VortexResult<u128> {
    Ok(integer_value(scalar)?.map_or(0, i128::unsigned_abs))
}

/// `min_max` of a [`Patched`] array.
///
/// A constant base contributes its fill when any row is unpatched. Over an integer base, the
/// base's extremum is kept when no replaced row attains it, and is dominated when the patches
/// reach past it; otherwise the kernel declines.
#[derive(Debug)]
pub(crate) struct PatchedMinMaxKernel;

impl DynAggregateKernel for PatchedMinMaxKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(options) = aggregate_fn.as_opt::<MinMax>() else {
            return Ok(None);
        };
        let Some(array) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };

        if let Some(fill) = array.inner().as_constant() {
            let mut acc = Accumulator::try_new(MinMax, *options, batch.dtype().clone())?;
            if !array.patch_values().is_empty() {
                acc.accumulate(array.patch_values(), ctx)?;
            }
            if unpatched_len(array) > 0 && fill.is_valid() {
                acc.accumulate(&ConstantArray::new(fill.clone(), 1).into_array(), ctx)?;
            }
            return Ok(Some(acc.partial_scalar()?));
        }

        if !batch.dtype().is_int() {
            return Ok(None);
        }
        let patches = min_max(array.patch_values(), ctx, *options)?;
        let Some(base) = min_max(array.inner(), ctx, *options)? else {
            // Every base row is null, so only the patches can hold values.
            return Ok(Some(minmax_partial(batch.dtype(), patches)));
        };
        let replaced = min_max(&replaced_rows(array, ctx)?, ctx, *options)?;

        let min = bound_extremum(
            base.min,
            replaced.as_ref().map(|r| &r.min),
            patches.as_ref().map(|p| &p.min),
            |a, b| a < b,
        );
        let max = bound_extremum(
            base.max,
            replaced.as_ref().map(|r| &r.max),
            patches.as_ref().map(|p| &p.max),
            |a, b| a > b,
        );
        Ok(min
            .zip(max)
            .map(|(min, max)| minmax_partial(batch.dtype(), Some(MinMaxResult { min, max }))))
    }
}

/// The extremum of the patched array, where `beyond(a, b)` holds when `a` is strictly more
/// extreme than `b`, or `None` when the unpatched base rows cannot be ruled in or out.
fn bound_extremum(
    base: Scalar,
    replaced: Option<&Scalar>,
    patches: Option<&Scalar>,
    beyond: impl Fn(&Scalar, &Scalar) -> bool,
) -> Option<Scalar> {
    if replaced.is_none_or(|r| beyond(&base, r)) {
        // No replaced row attains the base extremum, so an unpatched row does.
        return Some(match patches {
            Some(p) if beyond(p, &base) => p.clone(),
            _ => base,
        });
    }
    // The unpatched rows are no more extreme than the base, so patches reaching it dominate.
    patches.filter(|p| !beyond(&base, p)).cloned()
}

fn minmax_partial(dtype: &DType, result: Option<MinMaxResult>) -> Scalar {
    let struct_dtype = make_minmax_dtype(dtype);
    match result {
        Some(MinMaxResult { min, max }) => Scalar::struct_(struct_dtype, vec![min, max]),
        None => Scalar::null(struct_dtype),
    }
}

/// `is_constant` of a [`Patched`] array.
///
/// Patches that differ make the array non-constant. Otherwise a constant base is compared with
/// the common patch value, and other bases decline.
#[derive(Debug)]
pub(crate) struct PatchedIsConstantKernel;

impl DynAggregateKernel for PatchedIsConstantKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<IsConstant>() {
            return Ok(None);
        }
        let Some(array) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };
        let patches = array.patch_values();
        let result = if patches.is_empty() {
            return Ok(None);
        } else if !is_constant(patches, ctx)? {
            false
        } else if unpatched_len(array) == 0 {
            true
        } else if let Some(fill) = array.inner().as_constant() {
            &patches.execute_scalar(0, ctx)? == fill
        } else {
            return Ok(None);
        };
        Ok(Some(IsConstant::make_partial(batch, result, ctx)?))
    }
}
