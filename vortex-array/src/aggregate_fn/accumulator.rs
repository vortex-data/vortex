// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::ArrayRef;
use crate::Columnar;
use crate::ExecutionCtx;
use crate::aggregate_fn::AggregateArgs;
use crate::aggregate_fn::AggregateDTypes;
use crate::aggregate_fn::AggregateFn;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::AggregateFnVTable;
use crate::aggregate_fn::definedness::DefinedBatch;
use crate::columnar::AnyColumnar;
use crate::dtype::DType;
use crate::scalar::Scalar;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;

/// Reference-counted type-erased accumulator.
pub type AccumulatorRef = Box<dyn DynAccumulator>;

/// An accumulator used for computing aggregates over an entire stream of arrays.
pub struct Accumulator<V: AggregateFnVTable> {
    /// The vtable of the aggregate function.
    vtable: V,
    /// The options of the aggregate function.
    options: V::Options,
    /// Type-erased aggregate function used for kernel dispatch.
    aggregate_fn: AggregateFnRef,
    /// The input, partial, and result dtypes lent to every vtable call.
    dtypes: AggregateDTypes,
    /// The partial state of the accumulator, with `None` as the empty group.
    partial: Option<V::Partial>,
}

impl<V: AggregateFnVTable> Accumulator<V> {
    pub fn try_new(vtable: V, options: V::Options, dtype: DType) -> VortexResult<Self> {
        let dtypes = AggregateDTypes::try_new(&vtable, &options, dtype)?;

        Ok(Self::from_dtypes(vtable, options, dtypes))
    }

    /// Build an accumulator over dtypes that are already resolved.
    ///
    /// A nested accumulator takes the dtypes its parent already derived, instead of resolving
    /// them again for every batch.
    pub fn from_dtypes(vtable: V, options: V::Options, dtypes: AggregateDTypes) -> Self {
        let aggregate_fn = AggregateFn::new(vtable.clone(), options.clone()).erased();
        Self::from_bound(vtable, options, aggregate_fn, dtypes)
    }

    /// Build an accumulator reusing an already-bound [`AggregateFnRef`].
    pub(super) fn from_bound(
        vtable: V,
        options: V::Options,
        aggregate_fn: AggregateFnRef,
        dtypes: AggregateDTypes,
    ) -> Self {
        Self {
            vtable,
            options,
            aggregate_fn,
            dtypes,
            partial: None,
        }
    }

    /// The input, partial, and result dtypes this accumulator was resolved with.
    pub fn dtypes(&self) -> &AggregateDTypes {
        &self.dtypes
    }

    /// The bound options and resolved dtypes for this aggregate.
    pub fn args(&self) -> AggregateArgs<'_, V::Options> {
        self.dtypes.args(&self.options)
    }

    /// The state of a group with no accumulated values.
    pub fn empty_partial(&self) -> VortexResult<V::Partial> {
        self.vtable.empty_partial(self.dtypes.args(&self.options))
    }

    /// Take the accumulated partial state, leaving the accumulator empty.
    ///
    /// Returns `None` if nothing was accumulated.
    pub fn take_partial(&mut self) -> Option<V::Partial> {
        self.partial.take()
    }

    fn ensure_partial(&mut self) -> VortexResult<()> {
        if self.partial.is_none() {
            self.partial = Some(self.empty_partial()?);
        }
        Ok(())
    }

    /// Merge a typed partial state into this accumulator.
    pub fn fold_partial(&mut self, other: V::Partial) -> VortexResult<()> {
        self.partial = Some(match self.partial.take() {
            // The empty state is the identity of the merge.
            None => other,
            Some(current) => {
                self.vtable
                    .merge_partials(self.dtypes.args(&self.options), current, other)?
            }
        });
        Ok(())
    }

    fn fold_partial_scalar(&mut self, scalar: &Scalar) -> VortexResult<()> {
        let other = self
            .vtable
            .partial_from_scalar(self.dtypes.args(&self.options), scalar)?;
        self.fold_partial(other)
    }

    fn try_kernel(&mut self, batch: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        let Some(kernel) = ctx
            .aggregate_kernels()
            .find_aggregate_kernel(batch.encoding_id(), self.aggregate_fn.id())
        else {
            return Ok(false);
        };

        kernel.try_accumulate(self, batch, ctx)
    }

    /// Accumulate `batch` into the partial state through kernel dispatch, the vtable's
    /// short-circuit, or execution to a columnar array, without consulting cached statistics.
    fn accumulate_batch(&mut self, batch: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        // 1. Kernel registry first: a registered `(encoding, aggregate_fn)` kernel is strictly
        //    more specific than the vtable's `try_accumulate` short-circuit. Checking the
        //    registry first gives kernels for `Combined<V>` aggregates a chance to fire —
        //    `Combined::try_accumulate` always returns true, so a later kernel check would be
        //    unreachable.
        if self.try_kernel(batch, ctx)? {
            return Ok(());
        }

        // 2. Allow the vtable to short-circuit on the raw array before decompression.
        self.ensure_partial()?;
        let partial = self.partial.as_mut().vortex_expect("partial materialized");
        if self
            .vtable
            .try_accumulate(self.dtypes.args(&self.options), partial, batch, ctx)?
        {
            return Ok(());
        }

        // 3. Iteratively check the registry against each intermediate encoding, executing one
        //    step between checks. Mirrors the loop in `GroupedAccumulator::accumulate_list_view`.
        //    Iteration 0 re-checks the initial encoding — a redundant HashMap miss, the price of
        //    keeping the loop body uniform. Terminates on `AnyColumnar` (Canonical or Constant)
        //    since the vtable's `accumulate(&Columnar)` handles both cases directly.
        let mut batch = batch.clone();
        for _ in 0..ctx.max_iterations() {
            if batch.is::<AnyColumnar>() {
                break;
            }

            if self.try_kernel(&batch, ctx)? {
                return Ok(());
            }

            batch = batch.execute(ctx)?;
        }

        // 4. Otherwise, execute the batch until it is columnar and accumulate it into the state.
        let columnar = batch.execute::<Columnar>(ctx)?;

        self.ensure_partial()?;
        let partial = self.partial.as_mut().vortex_expect("partial materialized");
        self.vtable
            .accumulate(self.dtypes.args(&self.options), partial, &columnar, ctx)
    }
}

/// A trait object for type-erased accumulators, used for dynamic dispatch when the aggregate
/// function is not known at compile time.
pub trait DynAccumulator: 'static + Send {
    /// The aggregate function and options bound to this accumulator.
    fn aggregate_fn(&self) -> &AggregateFnRef;

    /// The accumulator's input dtype, which may be nullable even for a non-nullable batch.
    fn input_dtype(&self) -> &DType;

    /// Accumulate a new array into the accumulator's state.
    ///
    /// A nullable accumulator also accepts batches with the corresponding non-nullable dtype.
    fn accumulate(&mut self, batch: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()>;

    /// Accumulate the logical column of the batch under its
    /// [definedness](crate::aggregate_fn::definedness). Aggregates over the same rows can share a
    /// [`DefinedBatch`] and the statistics computed on its logical column.
    fn accumulate_defined(
        &mut self,
        batch: &DefinedBatch<'_>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        self.accumulate(batch.logical()?, ctx)
    }

    /// Drain another accumulator's state into this one, resetting `other`.
    ///
    /// The other accumulator must have been constructed for the same aggregate function,
    /// options, and input dtype as this one.
    fn merge_from(&mut self, other: &mut dyn DynAccumulator) -> VortexResult<()>;

    /// Parse a partial scalar and merge it into this accumulator's state.
    ///
    /// The scalar must have the dtype reported by the vtable's `partial_dtype`, and represents
    /// input following the input already accumulated.
    fn combine_partials(&mut self, partial: &Scalar) -> VortexResult<()>;

    /// Whether the accumulator's result is fully determined.
    fn is_saturated(&self) -> bool;

    /// Estimate bytes in the active partial, including inline state and owned heap capacity.
    ///
    /// `None` means unknown. An accumulator with no active partial can report `Some(0)`.
    /// Use this for feedback between batches. It excludes accumulator overhead and can
    /// charge just the visible span of a shared buffer. Inline state already occupies
    /// space in the accumulator, so adding the two sizes can double count it.
    ///
    /// The estimate neither bounds retained memory nor measures the exported scalar.
    /// Implementations should make this cheap to query after each batch.
    fn estimated_state_bytes(&self) -> Option<usize> {
        None
    }

    /// Reset the accumulator's state to the empty group.
    fn reset(&mut self);

    /// Read the current partial state as a scalar without resetting it.
    ///
    /// The returned scalar has the dtype reported by the vtable's `partial_dtype`.
    fn partial_scalar(&self) -> VortexResult<Scalar>;

    /// Compute the final aggregate result as a scalar without resetting state.
    fn final_scalar(&self) -> VortexResult<Scalar>;

    /// Flush the accumulation state and return the partial aggregate result as a scalar.
    ///
    /// Resets the accumulator state back to the initial state.
    fn flush(&mut self) -> VortexResult<Scalar>;

    /// Finish the accumulation and return the final aggregate result as a scalar.
    ///
    /// Resets the accumulator state back to the initial state.
    fn finish(&mut self) -> VortexResult<Scalar>;

    /// Access the accumulator as [`Any`], so it can be downcast to a typed [`Accumulator`].
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl dyn DynAccumulator {
    /// Downcast to the typed [`Accumulator`] of the aggregate vtable `V`.
    pub fn downcast_mut<V: AggregateFnVTable>(&mut self) -> Option<&mut Accumulator<V>> {
        self.as_any_mut().downcast_mut()
    }
}

/// Ensures an accumulator configured for `expected` may accept a batch of `actual`.
///
/// Nullable accumulators accept both nullable and non-nullable batches of the same top-level type
/// (with identical nested nullability), allowing callers over columns beneath a nullable ancestor
/// to construct a nullable accumulator once and feed both unmasked non-nullable chunks and masked
/// nullable chunks into it.
fn ensure_batch_dtype_compatible(expected: &DType, actual: &DType) -> VortexResult<()> {
    vortex_ensure!(
        actual == expected || (expected.is_nullable() && actual.as_nullable() == *expected),
        "Input DType mismatch: expected {expected}, got {actual}",
    );
    Ok(())
}

impl<V: AggregateFnVTable> DynAccumulator for Accumulator<V> {
    fn aggregate_fn(&self) -> &AggregateFnRef {
        &self.aggregate_fn
    }

    fn input_dtype(&self) -> &DType {
        &self.dtypes.dtype
    }

    fn accumulate(&mut self, batch: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        if self.is_saturated() {
            return Ok(());
        }

        ensure_batch_dtype_compatible(&self.dtypes.dtype, batch.dtype())?;

        // Legacy stats bridge: an aggregate still cached under a legacy `Stat` slot consumes that
        // exact stat before kernel dispatch or decode, and otherwise caches its result there.
        let Some(stat) = Stat::from_aggregate_fn(&self.aggregate_fn) else {
            return self.accumulate_batch(batch, ctx);
        };

        if let Precision::Exact(partial) = batch.statistics().get(stat) {
            let partial = if partial.dtype() == &self.dtypes.partial_dtype {
                partial
            } else {
                vortex_ensure!(
                    partial
                        .dtype()
                        .eq_ignore_nullability(&self.dtypes.partial_dtype),
                    "Aggregate {} read legacy stat {} with dtype {}, expected {}",
                    self.aggregate_fn,
                    stat,
                    partial.dtype(),
                    self.dtypes.partial_dtype,
                );
                partial.cast(&self.dtypes.partial_dtype)?
            };
            self.fold_partial_scalar(&partial)?;
            return Ok(());
        }

        // Accumulate the batch into an empty state of its own, so that its result is cached on
        // the requested batch rather than on whatever array the batch executes into.
        let running = self.partial.take();
        let accumulated = self.accumulate_batch(batch, ctx);
        let batch_partial = std::mem::replace(&mut self.partial, running);
        accumulated?;

        // A kernel can handle an empty batch without writing any state. Cache the aggregate's
        // empty result just as we would for a batch that produced an explicit empty partial.
        let batch_partial = match batch_partial {
            Some(partial) => partial,
            None => self.empty_partial()?,
        };
        let batch_result = self
            .vtable
            .to_scalar(self.dtypes.args(&self.options), &batch_partial)?;
        // A null partial, e.g. an overflowed sum or the minimum of an all-null batch, has no exact
        // stat value.
        if let Some(value) = batch_result.into_value() {
            batch.statistics().set(stat, Precision::Exact(value));
        }
        self.fold_partial(batch_partial)
    }

    fn accumulate_defined(
        &mut self,
        batch: &DefinedBatch<'_>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if batch.definedness().all_true() {
            return self.accumulate(batch.stored(), ctx);
        }
        if self.is_saturated() {
            return Ok(());
        }
        ensure_batch_dtype_compatible(&self.dtypes.dtype, batch.stored().dtype())?;

        let was_empty = self.partial.is_none();
        self.ensure_partial()?;
        let partial = self.partial.as_mut().vortex_expect("partial materialized");
        match self.vtable.try_accumulate_defined(
            self.dtypes.args(&self.options),
            partial,
            batch,
            ctx,
        ) {
            Ok(true) => return Ok(()),
            Ok(false) => {
                if was_empty {
                    self.partial = None;
                }
            }
            Err(err) => {
                if was_empty {
                    self.partial = None;
                }
                return Err(err);
            }
        }

        // Accumulate the logical column (present rows, null where undefined). Because `all_true()`
        // returned above, `logical` is always a fresh wrapper distinct from `batch.stored()`, so
        // only it caches the logical statistics. `self.accumulate` also validates that the logical
        // dtype (which becomes nullable when rows are undefined) is compatible with this
        // accumulator.
        let logical = batch.logical()?;
        self.accumulate(logical, ctx)
    }

    fn merge_from(&mut self, other: &mut dyn DynAccumulator) -> VortexResult<()> {
        let Some(other) = other.downcast_mut::<V>() else {
            vortex_bail!(
                "Cannot merge into a {} accumulator from an accumulator of a different aggregate",
                self.aggregate_fn,
            );
        };
        vortex_ensure!(
            other.options == self.options && other.dtypes.dtype == self.dtypes.dtype,
            "Cannot merge {} accumulators with different options or input dtypes",
            self.aggregate_fn,
        );
        match other.partial.take() {
            Some(partial) => self.fold_partial(partial),
            None => Ok(()),
        }
    }

    fn combine_partials(&mut self, partial: &Scalar) -> VortexResult<()> {
        vortex_ensure_eq!(
            partial.dtype(),
            &self.dtypes.partial_dtype,
            "Partial DType mismatch for {}",
            self.aggregate_fn,
        );
        self.fold_partial_scalar(partial)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn is_saturated(&self) -> bool {
        self.partial.as_ref().is_some_and(|partial| {
            self.vtable
                .is_saturated(self.dtypes.args(&self.options), partial)
        })
    }

    fn estimated_state_bytes(&self) -> Option<usize> {
        match &self.partial {
            Some(partial) => self.vtable.estimated_partial_bytes(partial),
            None => Some(0),
        }
    }

    fn reset(&mut self) {
        self.partial = None;
    }

    fn partial_scalar(&self) -> VortexResult<Scalar> {
        let args = self.dtypes.args(&self.options);
        let partial = match &self.partial {
            Some(partial) => self.vtable.to_scalar(args, partial)?,
            None => self.vtable.to_scalar(args, &self.empty_partial()?)?,
        };

        #[cfg(debug_assertions)]
        {
            vortex_ensure_eq!(
                partial.dtype(),
                args.partial_dtype,
                "Aggregate returned incorrect DType on partial_scalar",
            );
        }

        Ok(partial)
    }

    fn final_scalar(&self) -> VortexResult<Scalar> {
        let args = self.dtypes.args(&self.options);
        let result = match &self.partial {
            Some(partial) => self.vtable.finalize_scalar(args, partial)?,
            None => self.vtable.finalize_scalar(args, &self.empty_partial()?)?,
        };

        vortex_ensure_eq!(
            result.dtype(),
            args.return_dtype,
            "Aggregate returned incorrect DType on final_scalar",
        );

        Ok(result)
    }

    fn flush(&mut self) -> VortexResult<Scalar> {
        let partial = self.partial_scalar()?;
        self.reset();
        Ok(partial)
    }

    fn finish(&mut self) -> VortexResult<Scalar> {
        let result = self.final_scalar()?;
        self.reset();
        Ok(result)
    }
}
