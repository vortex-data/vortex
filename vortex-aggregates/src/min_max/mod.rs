// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Extrema aggregates that ignore null values.
//!
//! Each batch contributes its extrema to the aggregate using the order defined by its dtype.

mod bool;
mod decimal;
pub use vortex_array::arrays::decimal::valid_range;
mod fixed_size_binary;
mod fixed_size_list;
mod primitive;
mod varbinview;

use std::ops::Range;
use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateDTypes;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::arrays::Extension;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::dtype::half::f16;
use vortex_array::partial_ord::partial_max;
use vortex_array::partial_ord::partial_min;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_array::stats::StatsProviderExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

use self::bool::accumulate_bool;
use self::decimal::accumulate_decimal;
use self::fixed_size_binary::accumulate_fixed_size_binary;
use self::fixed_size_list::accumulate_fixed_size_list;
use self::primitive::accumulate_primitive;
use self::varbinview::accumulate_varbinview;
use crate::extension::claimed_storage_dtype;
use crate::extension::into_storage_scalar;
use crate::extension::wrap_storage_scalar;
use crate::fixed_size_bytes::is_fixed_size_bytes;

static NAMES: LazyLock<FieldNames> = LazyLock::new(|| FieldNames::from(["min", "max"]));

/// The minimum and maximum non-null values of an array, or `None` if there are no non-null values.
///
/// NaN handling for float inputs is controlled by [`NumericalAggregateOpts`]: with `skip_nans` (the
/// default) NaN values are ignored and the cached `Stat::Min`/`Stat::Max` statistics are consulted
/// and updated. With `skip_nans=false`, any NaN value in a float array poisons both extrema to
/// NaN; an exact `Stat::NaNCount` statistic shortcircuits the NaN scan in either direction. The
/// same applies to extension arrays stored as floats.
///
/// Fixed-size binary values are compared lexicographically by unsigned byte.
///
/// The result scalars use the non-nullable form of the array dtype when one exists.
/// This will update the stats set of the array as a side effect.
pub fn min_max(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
    options: NumericalAggregateOpts,
) -> VortexResult<Option<MinMaxResult>> {
    if !array.dtype().holds(Claim::Ord)
        || (array.dtype().is_extension() && !minmax_compute_supported_dtype(array.dtype()))
    {
        return Ok(None);
    }

    if !options.skip_nans && has_nan_values(array.dtype()) {
        match array.statistics().get_as::<u64>(Stat::NaNCount) {
            // NaN-free: identical to the NaN-skipping path below, including its stat caching.
            Precision::Exact(0) => {}
            // At least one NaN value poisons both extrema.
            Precision::Exact(_) => return Ok(Some(nan_minmax_result(array.dtype())?)),
            _ => {
                if array.is_empty() || array.valid_count(ctx)? == 0 {
                    return Ok(None);
                }
                // Compute with NaN-including options; the NaN-skipping `Stat::Min`/`Stat::Max`
                // caches are neither read nor written.
                let mut acc = Accumulator::try_new(MinMax, options, array.dtype().clone())?;
                acc.accumulate(array, ctx)?;
                return MinMaxResult::from_scalar(&acc.finish()?);
            }
        }
    }

    // NaN-skipping path. Also reached for NaN-free not-skipping float arrays and all non-float
    // arrays, where `skip_nans` has no effect.

    // Short-circuit using cached array statistics.
    let cached_min = array.statistics().get(Stat::Min).as_exact();
    let cached_max = array.statistics().get(Stat::Max).as_exact();
    if let Some((min, max)) = cached_min.zip(cached_max) {
        let value_dtype = minmax_value_dtype(array.dtype());
        return Ok(Some(MinMaxResult {
            min: min.cast(&value_dtype)?,
            max: max.cast(&value_dtype)?,
        }));
    }

    // Short-circuit for empty arrays or all-null arrays.
    if array.is_empty() || array.valid_count(ctx)? == 0 {
        return Ok(None);
    }

    // Short-circuit for dtypes this helper cannot currently compute.
    if !minmax_compute_supported_dtype(array.dtype()) {
        return Ok(None);
    }

    // Compute using Accumulator<MinMax>.
    let mut acc = Accumulator::try_new(
        MinMax,
        NumericalAggregateOpts::default(),
        array.dtype().clone(),
    )?;
    acc.accumulate(array, ctx)?;
    let result_scalar = acc.finish()?;
    let result = MinMaxResult::from_scalar(&result_scalar)?;

    // Cache the computed min/max as statistics.
    if let Some(r) = &result {
        if let Some(min_value) = r.min.value() {
            array
                .statistics()
                .set(Stat::Min, Precision::Exact(min_value.clone()));
        }
        if let Some(max_value) = r.max.value() {
            array
                .statistics()
                .set(Stat::Max, Precision::Exact(max_value.clone()));
        }
    }

    Ok(result)
}

/// Compute the min and max of an already-executed batch without touching any statistics.
///
/// Aggregates that delegate to [`MinMax`] use this on the columnar form of their input, so that
/// results are only ever cached on the array the aggregate was requested for, never on a
/// temporary canonical array.
pub fn columnar_min_max(
    batch: &Columnar,
    options: NumericalAggregateOpts,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<MinMaxResult>> {
    if !minmax_compute_supported_dtype(batch.dtype()) {
        return Ok(None);
    }

    let dtypes = AggregateDTypes::try_new(&MinMax, &options, batch.dtype().clone())?;
    let args = dtypes.args(&options);
    let mut partial = MinMax.empty_partial(args)?;
    MinMax.accumulate(args, &mut partial, batch, ctx)?;
    MinMaxResult::from_scalar(&MinMax.to_scalar(args, &partial)?)
}

/// A `{min: NaN, max: NaN}` result for a poisoned NaN-including min/max over `dtype`.
fn nan_minmax_result(dtype: &DType) -> VortexResult<MinMaxResult> {
    let nan = nan_scalar(dtype)?;

    Ok(MinMaxResult {
        min: nan.clone(),
        max: nan,
    })
}

/// Whether `dtype` can hold NaN values: floats, and extension types stored as floats.
pub(crate) fn has_nan_values(dtype: &DType) -> bool {
    match dtype {
        DType::Extension(ext_dtype) => has_nan_values(ext_dtype.storage_dtype()),
        _ => dtype.is_float(),
    }
}

/// A NaN scalar of `dtype`, a float or an extension type stored as a float.
///
/// Returns an error if an extension dtype rejects NaN.
pub(crate) fn nan_scalar(dtype: &DType) -> VortexResult<Scalar> {
    if let DType::Extension(ext_dtype) = dtype {
        let storage_nan = nan_scalar(ext_dtype.storage_dtype())?;
        return Scalar::try_new(minmax_value_dtype(dtype), storage_nan.into_value());
    }

    Ok(match dtype.as_ptype() {
        PType::F16 => Scalar::primitive(f16::NAN, Nullability::NonNullable),
        PType::F32 => Scalar::primitive(f32::NAN, Nullability::NonNullable),
        PType::F64 => Scalar::primitive(f64::NAN, Nullability::NonNullable),
        _ => vortex_panic!("NaN scalar requested for non-float dtype {dtype}"),
    })
}

/// Whether a scalar holds a float NaN value, directly or as the storage of an extension scalar.
pub(crate) fn scalar_is_nan(scalar: &Scalar) -> bool {
    if let Some(ext) = scalar.as_extension_opt() {
        return scalar_is_nan(&ext.to_storage_scalar());
    }
    if !scalar.dtype().is_float() {
        return false;
    }

    scalar.as_primitive_opt().is_some_and(|p| p.is_nan())
}

/// The minimum and maximum non-null values of an array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinMaxResult {
    pub min: Scalar,
    pub max: Scalar,
}

impl MinMaxResult {
    /// Extract a `MinMaxResult` from a struct scalar with `{min, max}` fields.
    pub fn from_scalar(scalar: &Scalar) -> VortexResult<Option<Self>> {
        if scalar.is_null() {
            Ok(None)
        } else {
            let min = scalar
                .as_struct()
                .field_by_idx(0)
                .vortex_expect("missing min field");
            let max = scalar
                .as_struct()
                .field_by_idx(1)
                .vortex_expect("missing max field");
            Ok(Some(MinMaxResult { min, max }))
        }
    }
}

/// Compute the min and max of an array.
///
/// Returns a nullable struct scalar `{min: T, max: T}`, where `T` is the non-nullable form of the
/// input dtype when one exists.
/// The struct is null when the array is empty or all-null.
///
/// NaN handling for float inputs is controlled by [`NumericalAggregateOpts`]: with `skip_nans` (the
/// default) NaN values are ignored, otherwise any NaN value poisons both extrema to NaN.
#[derive(Clone, Debug)]
pub struct MinMax;

/// Partial accumulator state for min/max.
pub struct MinMaxPartial {
    min: Option<Scalar>,
    max: Option<Scalar>,
}

impl MinMaxPartial {
    /// Merge a local `MinMaxResult` into this partial state.
    fn merge(
        &mut self,
        args: AggregateArgs<'_, NumericalAggregateOpts>,
        local: Option<MinMaxResult>,
    ) -> VortexResult<()> {
        let Some(MinMaxResult { min, max }) = local else {
            return Ok(());
        };

        // NaN scalars are incomparable under `partial_min`/`partial_max`, so they are handled
        // explicitly: a NaN extremum poisons the partial state when NaNs participate, and is
        // dropped when they are skipped.
        if scalar_is_nan(&min) || scalar_is_nan(&max) || self.is_poisoned() {
            if !args.options.skip_nans {
                self.poison(args)?;
            }
            return Ok(());
        }

        self.min = Some(match self.min.take() {
            Some(current) => partial_min(min, current).vortex_expect("incomparable min scalars"),
            None => min,
        });

        self.max = Some(match self.max.take() {
            Some(current) => partial_max(max, current).vortex_expect("incomparable max scalars"),
            None => max,
        });

        Ok(())
    }

    /// Poison the partial state to `{min: NaN, max: NaN}`.
    fn poison(&mut self, args: AggregateArgs<'_, NumericalAggregateOpts>) -> VortexResult<()> {
        let nan = into_storage_scalar(nan_scalar(args.dtype)?);
        self.min = Some(nan.clone());
        self.max = Some(nan);

        Ok(())
    }

    /// Whether the partial state is poisoned to NaN.
    fn is_poisoned(&self) -> bool {
        self.min.as_ref().is_some_and(scalar_is_nan)
    }
}

/// Creates the nullable struct dtype `{min: T, max: T}` used for min/max aggregate results.
pub fn make_minmax_dtype(element_dtype: &DType) -> DType {
    let value_dtype = minmax_value_dtype(element_dtype);

    DType::Struct(
        StructFields::new(NAMES.clone(), vec![value_dtype.clone(), value_dtype]),
        Nullability::Nullable,
    )
}

fn minmax_value_dtype(dtype: &DType) -> DType {
    dtype.try_as_nonnullable().unwrap_or_else(|| dtype.clone())
}

fn minmax_supported_dtype(input_dtype: &DType) -> bool {
    match input_dtype {
        DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(..)
        | DType::Binary(..)
        | DType::FixedSizeBinary(..) => true,
        DType::Extension(..) => minmax_compute_supported_dtype(input_dtype),
        DType::List(element_dtype, _) => minmax_supported_dtype(element_dtype),
        DType::FixedSizeList(element_dtype, ..) => minmax_supported_dtype(element_dtype),
        _ => false,
    }
}

/// Returns whether [`min_max`] can currently compute extrema for this logical dtype.
///
/// This is intentionally narrower than [`minmax_supported_dtype`]. List and fixed-size-list
/// extrema have a defined output dtype for aggregate expression lowering, but the accumulator does
/// not yet implement lexicographic list comparison. Fixed-size lists of non-nullable `u8` are the
/// exception: they compare by byte.
pub(crate) fn minmax_compute_supported_dtype(input_dtype: &DType) -> bool {
    if input_dtype.is_extension() {
        return claimed_storage_dtype(input_dtype, Claim::Ord)
            .is_some_and(minmax_compute_supported_dtype);
    }

    matches!(
        input_dtype,
        DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(..)
            | DType::Binary(..)
            | DType::FixedSizeBinary(..)
    ) || is_fixed_size_bytes(input_dtype)
}

impl AggregateFnVTable for MinMax {
    type Options = NumericalAggregateOpts;
    type Partial = MinMaxPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.min_max");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(None)
    }

    fn return_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        minmax_supported_dtype(input_dtype).then(|| make_minmax_dtype(input_dtype))
    }

    fn partial_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        self.return_dtype(options, input_dtype)
    }

    fn empty_partial(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
    ) -> VortexResult<Self::Partial> {
        Ok(MinMaxPartial {
            min: None,
            max: None,
        })
    }

    fn partial_from_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        args.dtype.require_claim(Claim::Ord, "min_max")?;

        let mut partial = MinMaxPartial {
            min: None,
            max: None,
        };
        // `merge` normalizes the parsed extrema: nulls stay empty and NaNs poison or drop.
        let result =
            MinMaxResult::from_scalar(scalar)?.map(|MinMaxResult { min, max }| MinMaxResult {
                min: into_storage_scalar(min),
                max: into_storage_scalar(max),
            });
        partial.merge(args, result)?;
        Ok(partial)
    }

    fn merge_partials(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        mut first: Self::Partial,
        second: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        if let (Some(min), Some(max)) = (second.min, second.max) {
            first.merge(args, Some(MinMaxResult { min, max }))?;
        }
        Ok(first)
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let dtype = args.partial_dtype.clone();
        Ok(match (&partial.min, &partial.max) {
            (Some(min), Some(max)) => {
                let element = minmax_value_dtype(args.dtype);
                Scalar::struct_(
                    dtype,
                    vec![
                        wrap_storage_scalar(min, &element)?,
                        wrap_storage_scalar(max, &element)?,
                    ],
                )
            }
            _ => Scalar::null(dtype),
        })
    }

    #[inline]
    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> bool {
        // A poisoned NaN-including min/max is fully determined.
        partial.is_poisoned()
    }

    fn try_accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if !batch.dtype().holds(Claim::Ord) {
            return Ok(false);
        }

        if let Some(array) = batch.as_opt::<Extension>() {
            accumulate_extension(args, partial, &array, ctx)?;
            return Ok(true);
        }

        // NaN-aware shortcircuits only apply to NaN-including float min/max; everything else
        // takes the default dispatch path.
        if args.options.skip_nans || !args.dtype.is_float() {
            return Ok(false);
        }
        match batch.statistics().get_as::<u64>(Stat::NaNCount) {
            Precision::Exact(0) => {
                // NaN-free batch: the cached NaN-skipping extrema (if any) are valid.
                let cached_min = batch.statistics().get(Stat::Min).as_exact();
                let cached_max = batch.statistics().get(Stat::Max).as_exact();
                if let Some((min, max)) = cached_min.zip(cached_max) {
                    // Cached float stats carry the (possibly nullable) array dtype; `to_scalar`
                    // builds a struct with non-nullable fields, so normalise here.
                    let non_nullable_dtype = args.dtype.as_nonnullable();
                    partial.merge(
                        args,
                        Some(MinMaxResult {
                            min: min.cast(&non_nullable_dtype)?,
                            max: max.cast(&non_nullable_dtype)?,
                        }),
                    )?;
                    return Ok(true);
                }
                Ok(false)
            }
            Precision::Exact(_) => {
                // At least one NaN value poisons both extrema without scanning the batch.
                partial.poison(args)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn try_accumulate_defined(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        state: &mut Self::Partial,
        batch: &DefinedBatch<'_>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        crate::extension::try_accumulate_defined(self, args, state, batch, Claim::Ord, ctx)
    }

    fn accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        batch.dtype().require_claim(Claim::Ord, "min_max")?;

        match batch {
            Columnar::Constant(c) => {
                if c.is_empty() {
                    return Ok(());
                }

                let scalar = c.scalar();
                if scalar.is_null() {
                    return Ok(());
                }
                // NaN float constants are skipped or poison the extrema, per the options.
                if scalar_is_nan(scalar) {
                    if !args.options.skip_nans {
                        partial.poison(args)?;
                    }
                    return Ok(());
                }
                let scalar = into_storage_scalar(scalar.clone());
                let cast = scalar.cast(&minmax_value_dtype(scalar.dtype()))?;
                partial.merge(
                    args,
                    Some(MinMaxResult {
                        min: cast.clone(),
                        max: cast,
                    }),
                )
            }
            Columnar::Canonical(c) => match c {
                Canonical::Primitive(p) => accumulate_primitive(args, partial, p, ctx),
                Canonical::Bool(b) => accumulate_bool(args, partial, b, ctx),
                Canonical::VarBinView(v) => accumulate_varbinview(args, partial, v, ctx),
                Canonical::Decimal(d) => accumulate_decimal(args, partial, d, ctx),
                Canonical::Extension(e) => accumulate_extension(args, partial, e, ctx),
                Canonical::FixedSizeBinary(f) => {
                    accumulate_fixed_size_binary(args, partial, f, ctx)
                }
                Canonical::FixedSizeList(f) if is_fixed_size_bytes(f.dtype()) => {
                    accumulate_fixed_size_list(args, partial, f, ctx)
                }
                Canonical::Null(_) => Ok(()),
                Canonical::Union(_) => {
                    vortex_bail!("TODO(connor)[Union]: implement min_max for Union arrays")
                }
                Canonical::Struct(_)
                | Canonical::List(_)
                | Canonical::Map(_)
                | Canonical::FixedSizeList(_)
                | Canonical::Variant(_) => {
                    vortex_bail!("Unsupported canonical type for min_max: {}", batch.dtype())
                }
            },
        }
    }

    fn finalize(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partials: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        Ok(partials)
    }

    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        self.to_scalar(args, partial)
    }
}

fn byte_extrema<'a, I: Iterator<Item = &'a [u8]>>(
    rows: impl Fn(Range<usize>) -> I,
    validity: &Mask,
) -> Option<(&'a [u8], &'a [u8])> {
    match validity {
        Mask::AllTrue(len) => scan_byte_extrema(rows(0..*len)),
        Mask::AllFalse(_) => None,
        Mask::Values(values) => scan_byte_extrema(
            values
                .slices()
                .iter()
                .flat_map(|&(start, end)| rows(start..end)),
        ),
    }
}

fn scan_byte_extrema<'a>(mut rows: impl Iterator<Item = &'a [u8]>) -> Option<(&'a [u8], &'a [u8])> {
    let first = rows.next()?;
    let mut min = first;
    let mut max = first;

    for value in rows {
        if value < min {
            min = value;
        } else if value > max {
            max = value;
        }
    }

    Some((min, max))
}

fn accumulate_extension(
    args: AggregateArgs<'_, NumericalAggregateOpts>,
    partial: &mut MinMaxPartial,
    array: &impl ExtensionArrayExt,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    // The storage encoding still gets to dispatch its own kernels and use its cached extrema.
    let Some(MinMaxResult { min, max }) = min_max(array.storage_array(), ctx, *args.options)?
    else {
        return Ok(());
    };
    let min = into_storage_scalar(min);
    let max = into_storage_scalar(max);

    // The array constructor checks the storage dtype. Validate the selected values here so
    // accumulation reports malformed extension values before merging them.
    let dtype = minmax_value_dtype(args.dtype);
    wrap_storage_scalar(&min, &dtype)?;
    wrap_storage_scalar(&max, &dtype)?;

    partial.merge(args, Some(MinMaxResult { min, max }))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::EmptyMetadata;
    use vortex_array::IntoArray as _;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::dtype::BigCast;
    use vortex_array::dtype::Claim;
    use vortex_array::dtype::Claims;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::dtype::extension::ExtId;
    use vortex_array::dtype::extension::ExtVTable;
    use vortex_array::match_each_decimal_value_type;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::stats::StatsProvider;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_json::Json;
    use vortex_session::VortexSession;
    use vortex_temporal::arrays::TemporalArray;
    use vortex_temporal::datetime::TimeUnit;

    use crate::bounded_max::BoundedMax;
    use crate::bounded_max::BoundedMaxOptions;
    use crate::bounded_min::BoundedMin;
    use crate::bounded_min::BoundedMinOptions;
    use crate::is_constant::IsConstant;
    use crate::is_sorted::IsSorted;
    use crate::is_sorted::IsSortedOptions;
    use crate::is_sorted::is_sorted;
    use crate::max::Max;
    use crate::min::Min;
    use crate::min_max::MinMax;
    use crate::min_max::MinMaxPartial;
    use crate::min_max::MinMaxResult;
    use crate::min_max::make_minmax_dtype;
    use crate::min_max::min_max;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_prim_min_max() -> VortexResult<()> {
        let p = PrimitiveArray::new(buffer![1, 2, 3], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(&p, &mut ctx, NumericalAggregateOpts::default())?,
            Some(MinMaxResult {
                min: 1.into(),
                max: 3.into()
            })
        );
        Ok(())
    }

    enum TimestampEncoding {
        Canonical,
        Chunked,
        Constant,
    }

    #[rstest]
    #[case::canonical(TimestampEncoding::Canonical, 1, 3)]
    #[case::chunked(TimestampEncoding::Chunked, 1, 3)]
    #[case::constant(TimestampEncoding::Constant, 2, 2)]
    fn min_max_returns_input_dtype(
        #[case] encoding: TimestampEncoding,
        #[case] expected_min: i64,
        #[case] expected_max: i64,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let timestamps = |values: &[i64]| {
            TemporalArray::new_timestamp(
                PrimitiveArray::from_iter(values.iter().copied()).into_array(),
                TimeUnit::Milliseconds,
                Some("UTC".into()),
            )
            .into_array()
        };
        let input = match encoding {
            TimestampEncoding::Canonical => timestamps(&[2, 1, 3]),
            TimestampEncoding::Chunked => {
                ChunkedArray::from_iter([timestamps(&[2, 1]), timestamps(&[3])]).into_array()
            }
            TimestampEncoding::Constant => {
                ConstantArray::new(timestamps(&[2]).execute_scalar(0, &mut ctx)?, 3).into_array()
            }
        };

        let dtype = input.dtype();
        let expected =
            |value| Scalar::extension_ref(dtype.as_extension().clone(), Scalar::from(value));
        let options = NumericalAggregateOpts::default();
        let max_bytes = NonZeroUsize::MIN;
        for (aggregate, value) in [
            (Min.bind(options), expected_min),
            (Max.bind(options), expected_max),
            (
                BoundedMin.bind(BoundedMinOptions { max_bytes }),
                expected_min,
            ),
            (
                BoundedMax.bind(BoundedMaxOptions { max_bytes }),
                expected_max,
            ),
        ] {
            let mut acc = aggregate.accumulator(dtype)?;
            acc.accumulate(&input, &mut ctx)?;
            let result = acc.finish()?;
            assert_eq!(result.dtype(), &dtype.as_nullable());
            assert_eq!(result, expected(value));
        }

        let mut acc = Accumulator::try_new(MinMax, options, dtype.clone())?;
        acc.accumulate(&input, &mut ctx)?;
        let MinMaxResult { min, max } =
            MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("timestamp input has extrema");
        assert_eq!(min.dtype(), dtype);
        assert_eq!(max.dtype(), dtype);
        assert_eq!(min, expected(expected_min));
        assert_eq!(max, expected(expected_max));
        Ok(())
    }

    #[test]
    fn partial_state_has_input_dtype() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = TemporalArray::new_timestamp(
            PrimitiveArray::from_iter([3i64, 1, 2]).into_array(),
            TimeUnit::Milliseconds,
            None,
        )
        .into_array();
        let options = NumericalAggregateOpts::default();
        let mut producer = Accumulator::try_new(Min, options, array.dtype().clone())?;
        let mut consumer = Accumulator::try_new(Min, options, array.dtype().clone())?;
        producer.accumulate(&array.slice(1..3)?, &mut ctx)?;
        consumer.accumulate(&array.slice(0..1)?, &mut ctx)?;

        let partial = producer.flush()?;
        assert_eq!(partial.dtype(), &array.dtype().as_nullable());
        consumer.combine_partials(&partial)?;
        assert_eq!(
            consumer.finish()?,
            array.execute_scalar(1, &mut ctx)?.into_nullable()
        );
        Ok(())
    }

    #[test]
    fn aggregates_reject_opaque_values() -> VortexResult<()> {
        let dtype = DType::Extension(
            ExtDType::<Json>::try_new(EmptyMetadata, Nullability::NonNullable)?.erased(),
        );
        let numerical = NumericalAggregateOpts::default();
        let max_bytes = NonZeroUsize::MIN;
        let pair = DType::struct_(
            [("lhs", dtype.clone()), ("rhs", dtype.clone())],
            Nullability::NonNullable,
        );
        fn rejects<A: AggregateFnVTable>(aggregate: A, options: A::Options, dtype: &DType) {
            assert!(
                aggregate.return_dtype(&options, dtype).is_none(),
                "{}",
                aggregate.id()
            );
            assert!(Accumulator::try_new(aggregate, options, dtype.clone()).is_err());
        }
        rejects(MinMax, numerical, &dtype);
        rejects(Min, numerical, &dtype);
        rejects(Max, numerical, &dtype);
        rejects(BoundedMin, BoundedMinOptions { max_bytes }, &dtype);
        rejects(BoundedMax, BoundedMaxOptions { max_bytes }, &dtype);
        rejects(IsSorted, IsSortedOptions { strict: false }, &dtype);
        rejects(IsConstant, EmptyOptions, &dtype);
        rejects(AllNonDistinct, EmptyOptions, &pair);
        Ok(())
    }

    #[rstest]
    #[case::sorted([1i64, 2, 3], true)]
    #[case::unsorted([1i64, 3, 2], false)]
    fn is_sorted_works_for_ordered_extension_types(
        #[case] values: [i64; 3],
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = TemporalArray::new_timestamp(
            PrimitiveArray::from_iter(values).into_array(),
            TimeUnit::Milliseconds,
            None,
        )
        .into_array();
        assert_eq!(is_sorted(&array, &mut ctx)?, expected);
        assert_eq!(
            array.statistics().get_as::<bool>(Stat::IsSorted),
            Precision::Exact(expected)
        );
        Ok(())
    }

    #[test]
    fn test_prim_min_max_multiple_null_runs() -> VortexResult<()> {
        // Several disjoint valid runs separated by nulls exercise the per-run fold; the extrema
        // (min 1, max 9) fall in different runs.
        let p = PrimitiveArray::from_option_iter([
            Some(5i32),
            Some(3),
            None,
            None,
            Some(9),
            None,
            Some(1),
            Some(7),
        ])
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(&p, &mut ctx, NumericalAggregateOpts::default())?,
            Some(MinMaxResult {
                min: 1.into(),
                max: 9.into()
            })
        );
        Ok(())
    }

    #[test]
    fn test_bool_min_max() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let all_true = BoolArray::new(
            BitBuffer::from([true, true, true].as_slice()),
            Validity::NonNullable,
        )
        .into_array();
        assert_eq!(
            min_max(&all_true, &mut ctx, NumericalAggregateOpts::default())?,
            Some(MinMaxResult {
                min: true.into(),
                max: true.into()
            })
        );

        let all_false = BoolArray::new(
            BitBuffer::from([false, false, false].as_slice()),
            Validity::NonNullable,
        )
        .into_array();
        assert_eq!(
            min_max(&all_false, &mut ctx, NumericalAggregateOpts::default())?,
            Some(MinMaxResult {
                min: false.into(),
                max: false.into()
            })
        );

        let mixed = BoolArray::new(
            BitBuffer::from([false, true, false].as_slice()),
            Validity::NonNullable,
        )
        .into_array();
        assert_eq!(
            min_max(&mixed, &mut ctx, NumericalAggregateOpts::default())?,
            Some(MinMaxResult {
                min: false.into(),
                max: true.into()
            })
        );
        Ok(())
    }

    #[test]
    fn test_null_array() -> VortexResult<()> {
        let p = NullArray::new(1).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(&p, &mut ctx, NumericalAggregateOpts::default())?,
            None
        );
        Ok(())
    }

    /// The null rows hold the type's extremes, which the masked integer kernel must not read,
    /// in a full 64-row word and in the partial word after it.
    #[test]
    fn integer_min_max_ignores_values_under_nulls() -> VortexResult<()> {
        let values: Buffer<i16> = (0..100)
            .map(|i| match i % 6 {
                0 => i16::MIN,
                3 => i16::MAX,
                _ => i,
            })
            .collect();
        let array = PrimitiveArray::new(values, Validity::from_iter((0..100).map(|i| i % 3 != 0)));
        let result = min_max(
            &array.into_array(),
            &mut SESSION.create_execution_ctx(),
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("has valid rows");
        assert_eq!(i16::try_from(&result.min)?, 1);
        assert_eq!(i16::try_from(&result.max)?, 98);
        Ok(())
    }

    /// The null rows hold infinities and NaNs, which the masked float kernel must not read, in a
    /// full 64-row word and in the partial word after it. Valid NaNs are skipped by default.
    #[test]
    fn float_min_max_ignores_values_under_nulls() -> VortexResult<()> {
        let values: Buffer<f64> = (0..100)
            .map(|i| match i % 6 {
                0 => f64::NEG_INFINITY,
                3 => f64::INFINITY,
                4 if i == 4 => f64::NAN,
                _ => f64::from(i) - 50.5,
            })
            .collect();
        let validity = Validity::from_iter((0..100).map(|i| i % 3 != 0));
        let array = PrimitiveArray::new(values, validity).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let result = min_max(&array, &mut ctx, NumericalAggregateOpts::default())?
            .vortex_expect("has valid rows");
        assert_eq!(f64::try_from(&result.min)?, -49.5);
        assert_eq!(f64::try_from(&result.max)?, 47.5);

        // Including NaNs, the valid NaN poisons both extrema.
        let mut acc = Accumulator::try_new(
            MinMax,
            NumericalAggregateOpts::include_nans(),
            array.dtype().clone(),
        )?;
        acc.accumulate(&array, &mut ctx)?;
        let result = MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("has valid rows");
        assert!(f64::try_from(&result.min)?.is_nan());
        assert!(f64::try_from(&result.max)?.is_nan());
        Ok(())
    }

    #[test]
    fn test_prim_nan() -> VortexResult<()> {
        let array = PrimitiveArray::new(
            buffer![f32::NAN, -f32::NAN, -1.0, 1.0],
            Validity::NonNullable,
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(
            &array.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");
        assert_eq!(f32::try_from(&result.min)?, -1.0);
        assert_eq!(f32::try_from(&result.max)?, 1.0);
        Ok(())
    }

    #[test]
    fn test_prim_inf() -> VortexResult<()> {
        let array = PrimitiveArray::new(
            buffer![f32::INFINITY, f32::NEG_INFINITY, -1.0, 1.0],
            Validity::NonNullable,
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(
            &array.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");
        assert_eq!(f32::try_from(&result.min)?, f32::NEG_INFINITY);
        assert_eq!(f32::try_from(&result.max)?, f32::INFINITY);
        Ok(())
    }

    #[test]
    fn test_multi_batch() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(MinMax, NumericalAggregateOpts::default(), dtype)?;

        let batch1 = PrimitiveArray::new(buffer![10i32, 20, 5], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;

        let batch2 = PrimitiveArray::new(buffer![3i32, 25], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;

        let result = MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("should have result");
        assert_eq!(result.min, Scalar::from(3i32));
        assert_eq!(result.max, Scalar::from(25i32));
        Ok(())
    }

    #[test]
    fn test_finish_resets_state() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(MinMax, NumericalAggregateOpts::default(), dtype)?;

        let batch1 = PrimitiveArray::new(buffer![10i32, 20], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;
        let result1 =
            MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("should have result");
        assert_eq!(result1.min, Scalar::from(10i32));
        assert_eq!(result1.max, Scalar::from(20i32));

        let batch2 = PrimitiveArray::new(buffer![3i32, 6, 9], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        let result2 =
            MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("should have result");
        assert_eq!(result2.min, Scalar::from(3i32));
        assert_eq!(result2.max, Scalar::from(9i32));
        Ok(())
    }

    #[test]
    fn test_state_merge() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let options = NumericalAggregateOpts::default();
        let owned = AggregateDTypes::try_new(&MinMax, &options, dtype)?;
        let args = owned.args(&options);
        let partial_of = |min: i32, max: i32| MinMaxPartial {
            min: Some(Scalar::from(min)),
            max: Some(Scalar::from(max)),
        };

        let state = MinMax.merge_partials(args, partial_of(5, 15), partial_of(2, 10))?;

        let result = MinMaxResult::from_scalar(&MinMax.to_scalar(args, &state)?)?
            .vortex_expect("should have result");
        assert_eq!(result.min, Scalar::from(2i32));
        assert_eq!(result.max, Scalar::from(15i32));
        Ok(())
    }

    #[test]
    fn test_constant_nan() -> VortexResult<()> {
        let scalar = Scalar::primitive(f16::NAN, Nullability::NonNullable);
        let array = ConstantArray::new(scalar, 2).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(&array, &mut ctx, NumericalAggregateOpts::default())?,
            None
        );
        Ok(())
    }

    const KEEP_NANS: NumericalAggregateOpts = NumericalAggregateOpts::include_nans();

    fn assert_poisoned(result: Option<MinMaxResult>) -> VortexResult<()> {
        let result = result.vortex_expect("should have result");
        assert!(f64::try_from(&result.min.cast(&result.min.dtype().as_nullable())?)?.is_nan());
        assert!(f64::try_from(&result.max.cast(&result.max.dtype().as_nullable())?)?.is_nan());
        Ok(())
    }

    /// The null rows hold NaNs and extremes, which the masked float kernel must not read, in a
    /// full 64-row word and in the partial word after it, whether NaNs are skipped or not.
    #[test]
    fn float_min_max_ignores_nans_under_nulls() -> VortexResult<()> {
        let values: Buffer<f64> = (0..100)
            .map(|i| match i % 6 {
                0 => f64::NEG_INFINITY,
                3 => f64::NAN,
                _ => f64::from(i),
            })
            .collect();
        let array = PrimitiveArray::new(values, Validity::from_iter((0..100).map(|i| i % 3 != 0)));
        let mut ctx = SESSION.create_execution_ctx();
        for options in [NumericalAggregateOpts::default(), KEEP_NANS] {
            let result =
                min_max(&array.clone().into_array(), &mut ctx, options)?.vortex_expect("valid");
            assert_eq!(f64::try_from(&result.min)?, 1.0);
            assert_eq!(f64::try_from(&result.max)?, 98.0);
        }
        Ok(())
    }

    /// The total order puts `-0.0` below `0.0`, although they compare equal as floats.
    #[rstest]
    #[case::negative_zero_is_the_min(&[0.0, 1.0, -0.0, 0.0], -0.0, 1.0)]
    #[case::positive_zero_is_the_max(&[-1.0, -0.0, 0.0, -0.0], -1.0, 0.0)]
    #[case::negative_zero_alone(&[-0.0, -0.0], -0.0, -0.0)]
    #[case::positive_zero_alone(&[0.0, 0.0], 0.0, 0.0)]
    fn float_min_max_orders_signed_zeros(
        #[case] values: &[f32],
        #[case] min: f32,
        #[case] max: f32,
    ) -> VortexResult<()> {
        let array = PrimitiveArray::from_iter(values.iter().copied()).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result =
            min_max(&array, &mut ctx, NumericalAggregateOpts::default())?.vortex_expect("valid");
        assert_eq!(f32::try_from(&result.min)?.to_bits(), min.to_bits());
        assert_eq!(f32::try_from(&result.max)?.to_bits(), max.to_bits());
        Ok(())
    }

    /// Infinities are values, not NaNs, so they never poison the result.
    #[test]
    fn float_min_max_of_infinities_is_not_poisoned() -> VortexResult<()> {
        let array = PrimitiveArray::new(
            buffer![1.0f64, f64::INFINITY, -2.0, f64::NEG_INFINITY],
            Validity::from_iter([true, true, true, false]),
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, KEEP_NANS)?.vortex_expect("valid");
        assert_eq!(f64::try_from(&result.min)?, -2.0);
        assert_eq!(f64::try_from(&result.max)?, f64::INFINITY);
        Ok(())
    }

    /// A valid NaN after the first valid value still poisons, and only NaN values is no result
    /// when they are skipped.
    #[test]
    fn float_min_max_masked_nans() -> VortexResult<()> {
        let validity = || Validity::from_iter((0..70).map(|i| i % 2 == 0));
        let late_nan: Buffer<f64> = (0..70)
            .map(|i| if i == 66 { f64::NAN } else { f64::from(i) })
            .collect();
        let only_nans: Buffer<f64> = (0..70)
            .map(|i| if i % 2 == 0 { f64::NAN } else { f64::from(i) })
            .collect();
        let mut ctx = SESSION.create_execution_ctx();

        let late_nan = PrimitiveArray::new(late_nan, validity()).into_array();
        assert_poisoned(min_max(&late_nan, &mut ctx, KEEP_NANS)?)?;
        let skipped =
            min_max(&late_nan, &mut ctx, NumericalAggregateOpts::default())?.vortex_expect("valid");
        assert_eq!(f64::try_from(&skipped.max)?, 68.0);

        let only_nans = PrimitiveArray::new(only_nans, validity()).into_array();
        assert!(min_max(&only_nans, &mut ctx, NumericalAggregateOpts::default())?.is_none());
        Ok(())
    }

    #[test]
    fn test_prim_nan_not_skipping() -> VortexResult<()> {
        let array = PrimitiveArray::new(
            buffer![f32::NAN, -f32::NAN, -1.0, 1.0],
            Validity::NonNullable,
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_poisoned(min_max(&array, &mut ctx, KEEP_NANS)?)
    }

    #[test]
    fn test_prim_no_nan_not_skipping() -> VortexResult<()> {
        let array =
            PrimitiveArray::new(buffer![3.0f32, -1.0, 1.0], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, KEEP_NANS)?.vortex_expect("should have result");
        assert_eq!(f32::try_from(&result.min)?, -1.0);
        assert_eq!(f32::try_from(&result.max)?, 3.0);
        Ok(())
    }

    #[test]
    fn test_constant_nan_not_skipping() -> VortexResult<()> {
        let scalar = Scalar::primitive(f64::NAN, Nullability::NonNullable);
        let array = ConstantArray::new(scalar, 2).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_poisoned(min_max(&array, &mut ctx, KEEP_NANS)?)
    }

    #[test]
    fn test_not_skipping_with_exact_nan_count_stat() -> VortexResult<()> {
        // The exact NaN count agrees with the batch; including NaNs must poison both extrema.
        let array = PrimitiveArray::new(
            buffer![1.0f64, 2.0, 3.0, f64::NAN, f64::NAN],
            Validity::NonNullable,
        )
        .into_array();
        array
            .statistics()
            .set(Stat::NaNCount, Precision::Exact(ScalarValue::from(2u64)));
        let mut ctx = SESSION.create_execution_ctx();
        assert_poisoned(min_max(&array, &mut ctx, KEEP_NANS)?)
    }

    #[test]
    fn test_not_skipping_with_exact_stats_when_nan_free() -> VortexResult<()> {
        // With an exact NaNCount of zero, the exact Min/Max stats are usable as-is.
        let array =
            PrimitiveArray::new(buffer![1.0f64, 2.0, 3.0], Validity::NonNullable).into_array();
        array
            .statistics()
            .set(Stat::NaNCount, Precision::Exact(ScalarValue::from(0u64)));
        array
            .statistics()
            .set(Stat::Min, Precision::Exact(ScalarValue::from(1.0f64)));
        array
            .statistics()
            .set(Stat::Max, Precision::Exact(ScalarValue::from(3.0f64)));
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, KEEP_NANS)?.vortex_expect("should have result");
        assert_eq!(f64::try_from(&result.min)?, 1.0);
        assert_eq!(f64::try_from(&result.max)?, 3.0);
        Ok(())
    }

    #[test]
    fn test_accumulator_nan_including_nullable_cached_stats() -> VortexResult<()> {
        // A nullable float array's cached Min/Max stats are reconstructed as nullable scalars.
        // The NaN-including accumulator shortcircuit must normalise them to the non-nullable
        // struct field dtype before building the result scalar.
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            PrimitiveArray::from_option_iter([Some(1.0f64), Some(2.0), Some(3.0)]).into_array();
        array
            .statistics()
            .set(Stat::NaNCount, Precision::Exact(ScalarValue::from(0u64)));
        array
            .statistics()
            .set(Stat::Min, Precision::Exact(ScalarValue::from(1.0f64)));
        array
            .statistics()
            .set(Stat::Max, Precision::Exact(ScalarValue::from(3.0f64)));

        let mut acc = Accumulator::try_new(MinMax, KEEP_NANS, array.dtype().clone())?;
        acc.accumulate(&array, &mut ctx)?;
        let result = MinMaxResult::from_scalar(&acc.finish()?)?.vortex_expect("should have result");
        assert_eq!(f64::try_from(&result.min)?, 1.0);
        assert_eq!(f64::try_from(&result.max)?, 3.0);
        Ok(())
    }

    #[test]
    fn test_multi_batch_nan_poisoning() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(MinMax, KEEP_NANS, dtype)?;

        let batch1 = PrimitiveArray::new(buffer![1.0f64, 2.0], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;
        assert!(!acc.is_saturated());

        let batch2 = PrimitiveArray::new(buffer![f64::NAN], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        assert!(acc.is_saturated());

        assert_poisoned(MinMaxResult::from_scalar(&acc.finish()?)?)
    }

    #[test]
    fn test_chunked() -> VortexResult<()> {
        let chunk1 = PrimitiveArray::from_option_iter([Some(5i32), None, Some(1)]);
        let chunk2 = PrimitiveArray::from_option_iter([Some(10i32), Some(3), None]);
        let dtype = chunk1.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk1.into_array(), chunk2.into_array()], dtype)?;
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(
            &chunked.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");
        assert_eq!(result.min, Scalar::from(1i32));
        assert_eq!(result.max, Scalar::from(10i32));
        Ok(())
    }

    #[test]
    fn test_all_null() -> VortexResult<()> {
        let p = PrimitiveArray::from_option_iter::<i32, _>([None, None, None]);
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(&p.into_array(), &mut ctx, NumericalAggregateOpts::default())?,
            None
        );
        Ok(())
    }

    #[test]
    fn test_varbin() -> VortexResult<()> {
        let array = VarBinArray::from_iter(
            vec![
                Some("hello world"),
                None,
                Some("hello world this is a long string"),
                None,
            ],
            DType::Utf8(Nullability::Nullable),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(
            &array.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");
        assert_eq!(
            result.min,
            Scalar::utf8("hello world", Nullability::NonNullable)
        );
        assert_eq!(
            result.max,
            Scalar::utf8(
                "hello world this is a long string",
                Nullability::NonNullable
            )
        );
        Ok(())
    }

    #[test]
    fn test_decimal() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal = DecimalArray::new(
            buffer![100i16, 2000, 200],
            DecimalDType::new(4, 2),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        );
        let result = min_max(
            &decimal.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");

        let non_nullable_dtype = DType::Decimal(DecimalDType::new(4, 2), Nullability::NonNullable);
        let expected_min = Scalar::try_new(
            non_nullable_dtype.clone(),
            Some(ScalarValue::from(DecimalValue::from(100i32))),
        )?;
        let expected_max = Scalar::try_new(
            non_nullable_dtype,
            Some(ScalarValue::from(DecimalValue::from(200i32))),
        )?;
        assert_eq!(result.min, expected_min);
        assert_eq!(result.max, expected_max);
        Ok(())
    }

    #[rstest]
    #[case::non_nullable(vec![Some(-3), Some(7), Some(5)], false, Some((-3, 7)))]
    #[case::all_valid(vec![Some(-3), Some(7), Some(5)], true, Some((-3, 7)))]
    #[case::null_extremes(vec![None, Some(-3), Some(7), None], true, Some((-3, 7)))]
    #[case::single_valid(vec![None, Some(5), None], true, Some((5, 5)))]
    #[case::single_row(vec![Some(5)], false, Some((5, 5)))]
    #[case::equal_values(vec![Some(5), Some(5)], true, Some((5, 5)))]
    #[case::all_null(vec![None, None], true, None)]
    #[case::empty_non_nullable(vec![], false, None)]
    #[case::empty_nullable(vec![], true, None)]
    fn test_decimal_valid_range(
        #[case] values: Vec<Option<i8>>,
        #[case] nullable: bool,
        #[case] expected: Option<(i8, i8)>,
        #[values(2, 4, 9, 18, 38, 76)] precision: u8,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal_dtype = DecimalDType::new(precision, 2);
        let validity = if nullable {
            Validity::from_iter(values.iter().map(Option::is_some))
        } else {
            Validity::NonNullable
        };
        let expected = expected.map(|(min, max)| MinMaxResult {
            min: Scalar::decimal(min.into(), decimal_dtype, Nullability::NonNullable),
            max: Scalar::decimal(max.into(), decimal_dtype, Nullability::NonNullable),
        });

        match_each_decimal_value_type!(decimal_dtype.canonical_values_type(), |T| {
            let buffer: Buffer<T> = values
                .iter()
                .enumerate()
                .map(|(row, value)| match value {
                    Some(value) => <T as BigCast>::from(*value)
                        .vortex_expect("i8 fixture values fit every decimal storage type"),
                    None if row % 2 == 0 => T::MIN,
                    None => T::MAX,
                })
                .collect();
            let array = DecimalArray::new(buffer, decimal_dtype, validity, &mut ctx).into_array();
            let actual = min_max(&array, &mut ctx, NumericalAggregateOpts::default())?;
            assert_eq!(actual, expected);
            if let Some(actual) = actual {
                let dtype = DType::Decimal(decimal_dtype, Nullability::NonNullable);
                assert_eq!(actual.min.dtype(), &dtype);
                assert_eq!(actual.max.dtype(), &dtype);
            }

            Ok(())
        })
    }

    #[test]
    fn test_decimal_value_outside_precision_in_null_slot() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // The out-of-range value sits in a null slot, so it must be ignored.
        let decimal = DecimalArray::new(
            buffer![5i8, 100i8],
            DecimalDType::new(2, 0),
            Validity::from_iter([true, false]),
            &mut ctx,
        );
        let result = min_max(
            &decimal.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?
        .vortex_expect("should have result");

        let expected = Scalar::decimal(
            DecimalValue::I8(5),
            DecimalDType::new(2, 0),
            Nullability::NonNullable,
        );
        assert_eq!(result.min, expected);
        assert_eq!(result.max, expected);
        Ok(())
    }

    #[test]
    fn list_and_fixed_size_list_return_dtype() {
        let element_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let list_dtype = DType::List(Arc::new(element_dtype.clone()), Nullability::Nullable);
        let fixed_size_list_dtype =
            DType::FixedSizeList(Arc::new(element_dtype), 1, Nullability::Nullable);

        assert_eq!(
            MinMax.return_dtype(&NumericalAggregateOpts::default(), &list_dtype),
            Some(make_minmax_dtype(&list_dtype))
        );
        assert_eq!(
            MinMax.return_dtype(&NumericalAggregateOpts::default(), &fixed_size_list_dtype),
            Some(make_minmax_dtype(&fixed_size_list_dtype))
        );
    }

    #[test]
    fn list_and_fixed_size_list_min_max_returns_none() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let list_array = ListArray::try_new(
            buffer![1i32, 2, 3].into_array(),
            buffer![0u32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        assert_eq!(
            min_max(&list_array, &mut ctx, NumericalAggregateOpts::default())?,
            None
        );

        let fixed_size_list_array = FixedSizeListArray::try_new(
            buffer![1i32, 2, 3, 4].into_array(),
            2,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        assert_eq!(
            min_max(
                &fixed_size_list_array,
                &mut ctx,
                NumericalAggregateOpts::default()
            )?,
            None
        );

        Ok(())
    }

    use vortex_array::dtype::half::f16;

    #[test]
    fn test_bool_with_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let result = min_max(
            &BoolArray::from_iter(vec![Some(true), Some(true), None, None]).into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(
            result,
            Some(MinMaxResult {
                min: Scalar::bool(true, Nullability::NonNullable),
                max: Scalar::bool(true, Nullability::NonNullable),
            })
        );

        let result = min_max(
            &BoolArray::from_iter(vec![None, Some(true), Some(true)]).into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(
            result,
            Some(MinMaxResult {
                min: Scalar::bool(true, Nullability::NonNullable),
                max: Scalar::bool(true, Nullability::NonNullable),
            })
        );

        let result = min_max(
            &BoolArray::from_iter(vec![None, Some(true), Some(true), None]).into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(
            result,
            Some(MinMaxResult {
                min: Scalar::bool(true, Nullability::NonNullable),
                max: Scalar::bool(true, Nullability::NonNullable),
            })
        );

        let result = min_max(
            &BoolArray::from_iter(vec![Some(false), Some(false), None, None]).into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(
            result,
            Some(MinMaxResult {
                min: Scalar::bool(false, Nullability::NonNullable),
                max: Scalar::bool(false, Nullability::NonNullable),
            })
        );
        Ok(())
    }

    /// Regression test for <https://github.com/vortex-data/vortex/issues/7074>.
    ///
    /// A chunked all-true bool array with an empty first chunk returned min=false because
    /// `accumulate_bool` on the empty chunk incorrectly merged min=false,max=false into the
    /// partial state.
    #[test]
    fn test_bool_chunked_with_empty_chunk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let empty = BoolArray::new(BitBuffer::from([].as_slice()), Validity::NonNullable);
        let chunk1 = BoolArray::new(
            BitBuffer::from([true, true].as_slice()),
            Validity::NonNullable,
        );
        let chunk2 = BoolArray::new(
            BitBuffer::from([true, true, true].as_slice()),
            Validity::NonNullable,
        );
        let chunked = ChunkedArray::try_new(
            vec![empty.into_array(), chunk1.into_array(), chunk2.into_array()],
            DType::Bool(Nullability::NonNullable),
        )?;

        let result = min_max(
            &chunked.into_array(),
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(
            result,
            Some(MinMaxResult {
                min: Scalar::bool(true, Nullability::NonNullable),
                max: Scalar::bool(true, Nullability::NonNullable),
            })
        );
        Ok(())
    }

    #[test]
    fn empty_constant_leaves_partial_empty() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ConstantArray::new(Scalar::from(99i32), 0).into_array();
        let options = NumericalAggregateOpts::default();
        let mut acc = Accumulator::try_new(MinMax, options, array.dtype().clone())?;

        acc.accumulate(&array, &mut ctx)?;

        assert!(acc.partial_scalar()?.is_null());
        Ok(())
    }

    /// Regression test for <https://github.com/vortex-data/vortex/issues/8145>.
    ///
    /// A chunked array whose first chunk is an *empty* constant array — as produced by
    /// `fill_null` on an empty all-null chunk — returned `max = u32::MAX` because
    /// `ChunkedArrayAggregate` accumulated the empty chunk, folding its fill scalar into the
    /// running min/max. Empty chunks are now skipped during chunked aggregation.
    #[test]
    fn test_chunked_with_empty_constant_chunk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let empty = ConstantArray::new(Scalar::primitive(u32::MAX, Nullability::NonNullable), 0)
            .into_array();
        let chunk1 = PrimitiveArray::new(buffer![7631471u32], Validity::NonNullable).into_array();
        let chunk2 = PrimitiveArray::new(buffer![0u32], Validity::NonNullable).into_array();
        let chunked = ChunkedArray::try_new(
            vec![empty, chunk1, chunk2],
            DType::Primitive(PType::U32, Nullability::NonNullable),
        )?;

        assert_eq!(
            min_max(
                &chunked.into_array(),
                &mut ctx,
                NumericalAggregateOpts::default()
            )?,
            Some(MinMaxResult {
                min: Scalar::primitive(0u32, Nullability::NonNullable),
                max: Scalar::primitive(7631471u32, Nullability::NonNullable),
            })
        );
        Ok(())
    }

    #[test]
    fn test_varbin_all_nulls() -> VortexResult<()> {
        let array = VarBinArray::from_iter(
            vec![Option::<&str>::None, None, None],
            DType::Utf8(Nullability::Nullable),
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            min_max(
                &array.into_array(),
                &mut ctx,
                NumericalAggregateOpts::default()
            )?,
            None
        );
        Ok(())
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct F64Ext;

    impl ExtVTable for F64Ext {
        type Metadata = EmptyMetadata;
        type StoredMetadata = Self::Metadata;
        type NativeValue<'a> = &'a ScalarValue;

        #[expect(clippy::disallowed_methods, reason = "test-only id")]
        fn id(&self) -> ExtId {
            ExtId::new("test.f64_ext")
        }

        fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
            Ok(vec![])
        }

        fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
            Ok(EmptyMetadata)
        }

        fn metadata_from_storage(
            &self,
            stored_metadata: Self::StoredMetadata,
            _storage_dtype: &DType,
        ) -> VortexResult<Self::Metadata> {
            Ok(stored_metadata)
        }

        fn storage_dtype(_metadata: &Self::Metadata) -> DType {
            DType::Primitive(PType::F64, Nullability::NonNullable)
        }

        fn claims(_metadata: &Self::Metadata) -> Claims {
            Claims::none().with(Claim::Ord)
        }

        fn unpack_native<'a>(
            _extension_dtype: &'a ExtDType<Self>,
            storage_value: &'a ScalarValue,
        ) -> VortexResult<Self::NativeValue<'a>> {
            Ok(storage_value)
        }
    }

    fn f64_ext_array(values: Buffer<f64>) -> VortexResult<ArrayRef> {
        let ext_dtype =
            ExtDType::<F64Ext>::try_new(EmptyMetadata, Nullability::NonNullable)?.erased();
        Ok(ExtensionArray::new(ext_dtype, values.into_array()).into_array())
    }

    fn ext_storage_f64(scalar: &Scalar) -> VortexResult<f64> {
        f64::try_from(&scalar.as_extension().to_storage_scalar())
    }

    #[test]
    fn test_extension_nan_not_skipping() -> VortexResult<()> {
        let array = f64_ext_array(buffer![1.0f64, f64::NAN, 3.0])?;
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, KEEP_NANS)?.vortex_expect("should have result");
        assert_eq!(result.min.dtype(), &array.dtype().as_nonnullable());
        assert!(ext_storage_f64(&result.min)?.is_nan());
        assert!(ext_storage_f64(&result.max)?.is_nan());
        // A NaN-including result is not a NaN-skipping statistic.
        assert!(array.statistics().get(Stat::Min).as_exact().is_none());
        Ok(())
    }

    #[test]
    fn test_extension_nan_skipping() -> VortexResult<()> {
        let array = f64_ext_array(buffer![1.0f64, f64::NAN, 3.0])?;
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, NumericalAggregateOpts::default())?
            .vortex_expect("should have result");
        assert_eq!(ext_storage_f64(&result.min)?, 1.0);
        assert_eq!(ext_storage_f64(&result.max)?, 3.0);
        Ok(())
    }

    #[test]
    fn test_extension_nan_free_not_skipping() -> VortexResult<()> {
        let array = f64_ext_array(buffer![2.0f64, 1.0, 3.0])?;
        let mut ctx = SESSION.create_execution_ctx();
        let result = min_max(&array, &mut ctx, KEEP_NANS)?.vortex_expect("should have result");
        assert_eq!(ext_storage_f64(&result.min)?, 1.0);
        assert_eq!(ext_storage_f64(&result.max)?, 3.0);
        Ok(())
    }
}
