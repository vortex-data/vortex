// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scalar function implementation for aggregate-backed stat expressions.

use std::fmt::Display;
use std::fmt::Formatter;

use vortex_aggregates::all_nan::AllNan;
use vortex_aggregates::all_non_nan::AllNonNan;
use vortex_aggregates::all_non_null::AllNonNull;
use vortex_aggregates::all_null::AllNull;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_array::stats::StatsProviderExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::registry::CachedId;

/// Options for the `stat` scalar function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StatOptions {
    aggregate_fn: AggregateFnRef,
}

impl StatOptions {
    /// Creates options for the provided aggregate statistic.
    pub fn new(aggregate_fn: AggregateFnRef) -> Self {
        Self { aggregate_fn }
    }

    /// Returns the aggregate function backing this statistic lookup.
    pub fn aggregate_fn(&self) -> &AggregateFnRef {
        &self.aggregate_fn
    }
}

impl Display for StatOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.aggregate_fn, f)
    }
}

/// Scalar function that broadcasts a stored aggregate partial over the input rows.
///
/// The only current consumer is **row-wise pruning**: substituting `stat(col, agg)` into a
/// predicate produces a cheap, row-aligned approximation whose constant runs let downstream
/// filters drop entire stretches at once. For example, `value < 10` is prunable as
/// `stat(value, max) < 10` (rows where the bound is false are guaranteed false) or
/// `stat(value, min) >= 10` (rows where it is true are guaranteed true) — the zone-map /
/// min-max-index pattern, expressed as an ordinary expression so the existing scalar
/// machinery can rewrite, fold, and execute it.
///
/// The result is row-aligned with the input, at whatever granularity the input carries the
/// stat at: e.g. a flat array yields a single broadcast `ConstantArray`; a chunked array
/// yields a constant per chunk; a zone-mapped array would yield a run-end-encoded array,
/// one run per zone. If the requested stat is not available, the result is a null constant.
///
/// Pruning only makes sense for aggregates that can prove something about every row in the scope
/// — `min`, `max`, `all_null`, `all_non_null`, bloom filters, etc. Non-idempotent aggregates like
/// `sum`, `count`, `mean`, `null_count`, and `nan_count` still produce a meaningful per-chunk
/// value but do **not** bound any single row.
#[derive(Clone)]
pub struct StatFn;

impl ScalarFnVTable for StatFn {
    type Options = StatOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.stat");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            _ => unreachable!("Invalid child index {} for Stat expression", child_idx),
        }
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "stat(")?;
        Display::fmt(expr.display_child(0), f)?;
        write!(f, ", {})", options.aggregate_fn())
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        stat_dtype(options.aggregate_fn(), &arg_dtypes[0])
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [input] => options.aggregate_fn().state_dtype(input).is_some(),
            _ => false,
        }
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let dtype = stat_dtype(options.aggregate_fn(), input.dtype())?;
        stat_array(&input, options.aggregate_fn(), dtype, args.row_count())
    }

    fn is_infallible(&self, _: &Self::Options) -> bool {
        // A missing statistic yields a null, not a conversion error.
        true
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        false
    }
}

fn stat_dtype(aggregate_fn: &AggregateFnRef, input_dtype: &DType) -> VortexResult<DType> {
    let Some(dtype) = aggregate_fn.state_dtype(input_dtype) else {
        vortex_bail!(
            "Aggregate function {} does not support input dtype {}",
            aggregate_fn,
            input_dtype
        );
    };
    Ok(dtype.as_nullable())
}

fn stat_array(
    array: &ArrayRef,
    aggregate_fn: &AggregateFnRef,
    dtype: DType,
    len: usize,
) -> VortexResult<ArrayRef> {
    let value = if aggregate_fn.is::<AllNull>() {
        let len = u64::try_from(len)?;
        match array.statistics().get_as::<u64>(Stat::NullCount) {
            Precision::Exact(count) => Some(count == len),
            Precision::Inexact(count) => (count < len).then_some(false),
            Precision::Absent => None,
        }
        .map(ScalarValue::Bool)
    } else if aggregate_fn.is::<AllNonNull>() {
        match array.statistics().get_as::<u64>(Stat::NullCount) {
            Precision::Exact(count) => Some(count == 0),
            Precision::Inexact(0) => Some(true),
            Precision::Inexact(_) | Precision::Absent => None,
        }
        .map(ScalarValue::Bool)
    } else if aggregate_fn.is::<AllNan>() {
        let len = u64::try_from(len)?;
        match array.statistics().get_as::<u64>(Stat::NaNCount) {
            Precision::Exact(count) => Some(count == len),
            Precision::Inexact(count) => (count < len).then_some(false),
            Precision::Absent => None,
        }
        .map(ScalarValue::Bool)
    } else if aggregate_fn.is::<AllNonNan>() {
        match array.statistics().get_as::<u64>(Stat::NaNCount) {
            Precision::Exact(count) => Some(count == 0),
            Precision::Inexact(0) => Some(true),
            Precision::Inexact(_) | Precision::Absent => None,
        }
        .map(ScalarValue::Bool)
    } else if let Some(stat) = Stat::from_aggregate_fn(aggregate_fn) {
        array
            .statistics()
            .with_typed_stats_set(|stats| stats.get(stat))
            // We don't mind whether the stat is approxed or not, since these are row-wise bounds.
            .into_inner()
            .and_then(Scalar::into_value)
    } else {
        tracing::trace!(
            "No legacy Stat slot for aggregate {}; stat expression will resolve to null",
            aggregate_fn
        );
        None
    };

    let scalar = Scalar::try_new(dtype, value)?;
    Ok(ConstantArray::new(scalar, len).into_array())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_aggregates::null_count::NullCount;
    use vortex_aggregates::sum::Sum;
    use vortex_array::aggregate_fn::AggregateFnRef;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_session::VortexSession;

    use super::StatFn;
    use super::StatOptions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn sum() -> AggregateFnRef {
        Sum.bind(NumericalAggregateOpts::skip_nans())
    }

    fn int() -> DType {
        DType::Primitive(PType::I32, NonNullable)
    }

    /// `stat` executes any input its aggregate function has a state dtype for.
    #[rstest]
    #[case::sum_int(sum(), vec![int()], true)]
    #[case::sum_utf8(sum(), vec![DType::Utf8(NonNullable)], false)]
    #[case::null_count_utf8(NullCount.bind(EmptyOptions), vec![DType::Utf8(NonNullable)], true)]
    #[case::no_input(sum(), vec![], false)]
    #[case::two_inputs(sum(), vec![int(), int()], false)]
    fn stat_supports(
        #[case] aggregate_fn: AggregateFnRef,
        #[case] args: Vec<DType>,
        #[case] supported: bool,
    ) {
        assert_eq!(
            SESSION
                .kernels()
                .supports(&StatFn.bind(StatOptions::new(aggregate_fn)), &args),
            supported
        );
    }
}
