// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed and inner representations of aggregate functions.
//!
//! - [`AggregateFn<V>`]: The public typed wrapper, parameterized by a concrete
//!   [`AggregateFnVTable`].
//! - [`AggregateFnInner<V>`]: The private inner struct that holds the vtable + options.
//! - [`DynAggregateFn`]: The private sealed trait for type-erased dispatch (bound, options in
//!   self).

use std::any::Any;
use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::OnceLock;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::Accumulator;
use crate::aggregate_fn::AccumulatorRef;
use crate::aggregate_fn::AggregateDTypes;
use crate::aggregate_fn::AggregateFnId;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::AggregateFnSatisfaction;
use crate::aggregate_fn::AggregateFnVTable;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::GroupedAccumulator;
use crate::aggregate_fn::GroupedAccumulatorRef;
use crate::dtype::DType;
use crate::scalar::Scalar;

/// An object-safe, sealed trait for bound aggregate function dispatch.
///
/// Options are stored inside the implementing [`AggregateFnInner<V>`], not passed externally.
/// This is the sole trait behind [`AggregateFnRef`]'s `Arc<dyn DynAggregateFn>`.
pub(super) trait DynAggregateFn: 'static + Send + Sync + super::sealed::Sealed {
    fn as_any(&self) -> &dyn Any;
    fn id(&self) -> AggregateFnId;
    fn options_any(&self) -> &dyn Any;

    fn can_satisfy(&self, requested: &AggregateFnRef) -> AggregateFnSatisfaction;
    fn return_dtype(&self, input_dtype: &DType) -> Option<DType>;
    fn state_dtype(&self, input_dtype: &DType) -> Option<DType>;
    fn accumulator(
        &self,
        self_ref: &AggregateFnRef,
        input_dtype: &DType,
    ) -> VortexResult<AccumulatorRef>;
    fn aggregate(
        &self,
        self_ref: &AggregateFnRef,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar>;
    fn try_aggregate(
        &self,
        self_ref: &AggregateFnRef,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>>;
    fn accumulator_grouped(&self, input_dtype: &DType) -> VortexResult<GroupedAccumulatorRef>;

    fn options_serialize(&self) -> VortexResult<Option<Vec<u8>>>;
    fn options_eq(&self, other_options: &dyn Any) -> bool;
    fn options_hash(&self, hasher: &mut dyn Hasher);
    fn options_display(&self, f: &mut Formatter<'_>) -> fmt::Result;
    fn options_debug(&self, f: &mut Formatter<'_>) -> fmt::Result;
}

/// The private inner representation of a bound aggregate function, pairing a vtable with its
/// options.
///
/// This is the sole implementor of [`DynAggregateFn`], enabling [`AggregateFnRef`] to safely
/// downcast back to the concrete vtable type via [`Any`].
pub(super) struct AggregateFnInner<V: AggregateFnVTable> {
    pub(super) vtable: V,
    pub(super) options: V::Options,
    /// The dtypes resolved for the first accumulator, reused for every later accumulator over the
    /// same input dtype.
    ///
    /// Accumulators made from one bound aggregate function then share their dtypes, so comparing
    /// the partial dtypes of two of them is a pointer comparison instead of a field-by-field one.
    /// A bound aggregate function is almost always used for one input dtype, so one entry is
    /// enough, and reading it takes no lock.
    resolved: OnceLock<AggregateDTypes>,
}

impl<V: AggregateFnVTable> AggregateFnInner<V> {
    fn try_resolve_dtypes(&self, input_dtype: &DType) -> Option<AggregateDTypes> {
        if let Some(dtypes) = self.resolved.get() {
            if dtypes.dtype == *input_dtype {
                return Some(dtypes.clone());
            }
            return AggregateDTypes::try_new(&self.vtable, &self.options, input_dtype.clone()).ok();
        }

        let dtypes =
            AggregateDTypes::try_new(&self.vtable, &self.options, input_dtype.clone()).ok()?;

        // Another thread may have filled the cache first, possibly for another input dtype.
        let cached = self.resolved.get_or_init(|| dtypes.clone());
        if cached.dtype == *input_dtype {
            return Some(cached.clone());
        }

        Some(dtypes)
    }

    /// The dtypes of this aggregate over `input_dtype`, reusing the cached dtypes if they match.
    fn resolve_dtypes(&self, input_dtype: &DType) -> VortexResult<AggregateDTypes> {
        if let Some(dtypes) = self.resolved.get() {
            if dtypes.dtype == *input_dtype {
                return Ok(dtypes.clone());
            }
            return AggregateDTypes::try_new(&self.vtable, &self.options, input_dtype.clone());
        }

        let dtypes = AggregateDTypes::try_new(&self.vtable, &self.options, input_dtype.clone())?;

        // Another thread may have filled the cache first, possibly for another input dtype.
        let cached = self.resolved.get_or_init(|| dtypes.clone());
        if cached.dtype == *input_dtype {
            return Ok(cached.clone());
        }

        Ok(dtypes)
    }
}

impl<V: AggregateFnVTable> DynAggregateFn for AggregateFnInner<V> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn id(&self) -> AggregateFnId {
        V::id(&self.vtable)
    }

    fn options_any(&self) -> &dyn Any {
        &self.options
    }

    fn can_satisfy(&self, requested: &AggregateFnRef) -> AggregateFnSatisfaction {
        V::can_satisfy(&self.vtable, &self.options, requested)
    }

    fn return_dtype(&self, input_dtype: &DType) -> Option<DType> {
        V::return_dtype(&self.vtable, &self.options, input_dtype)
    }

    fn state_dtype(&self, input_dtype: &DType) -> Option<DType> {
        V::partial_dtype(&self.vtable, &self.options, input_dtype)
    }

    fn accumulator(
        &self,
        self_ref: &AggregateFnRef,
        input_dtype: &DType,
    ) -> VortexResult<AccumulatorRef> {
        Ok(Box::new(Accumulator::from_bound(
            self.vtable.clone(),
            self.options.clone(),
            self_ref.clone(),
            self.resolve_dtypes(input_dtype)?,
        )))
    }

    fn aggregate(
        &self,
        self_ref: &AggregateFnRef,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let mut accumulator = Accumulator::from_bound(
            self.vtable.clone(),
            self.options.clone(),
            self_ref.clone(),
            self.resolve_dtypes(array.dtype())?,
        );
        accumulator.accumulate(array, ctx)?;
        accumulator.finish()
    }

    fn try_aggregate(
        &self,
        self_ref: &AggregateFnRef,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(dtypes) = self.try_resolve_dtypes(array.dtype()) else {
            return Ok(None);
        };
        let mut accumulator = Accumulator::from_bound(
            self.vtable.clone(),
            self.options.clone(),
            self_ref.clone(),
            dtypes,
        );
        accumulator.accumulate(array, ctx)?;
        accumulator.finish().map(Some)
    }

    fn accumulator_grouped(&self, input_dtype: &DType) -> VortexResult<GroupedAccumulatorRef> {
        Ok(Box::new(GroupedAccumulator::from_dtypes(
            self.vtable.clone(),
            self.options.clone(),
            self.resolve_dtypes(input_dtype)?,
        )))
    }

    fn options_serialize(&self) -> VortexResult<Option<Vec<u8>>> {
        V::serialize(&self.vtable, &self.options)
    }

    fn options_eq(&self, other_options: &dyn Any) -> bool {
        other_options
            .downcast_ref::<V::Options>()
            .is_some_and(|o| self.options == *o)
    }

    fn options_hash(&self, mut hasher: &mut dyn Hasher) {
        self.options.hash(&mut hasher);
    }

    fn options_display(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.options, f)
    }

    fn options_debug(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.options, f)
    }
}

/// A typed aggregate function instance, parameterized by a concrete [`AggregateFnVTable`].
///
/// You can construct one via [`new()`], and erase the type with [`erased()`] to obtain an
/// [`AggregateFnRef`].
///
/// [`new()`]: AggregateFn::new
/// [`erased()`]: AggregateFn::erased
pub struct AggregateFn<V: AggregateFnVTable>(pub(super) Arc<AggregateFnInner<V>>);

impl<V: AggregateFnVTable> AggregateFn<V> {
    /// Create a new typed aggregate function instance.
    pub fn new(vtable: V, options: V::Options) -> Self {
        Self(Arc::new(AggregateFnInner {
            vtable,
            options,
            resolved: OnceLock::new(),
        }))
    }

    /// Returns a reference to the vtable.
    pub fn vtable(&self) -> &V {
        &self.0.vtable
    }

    /// Returns a reference to the options.
    pub fn options(&self) -> &V::Options {
        &self.0.options
    }

    /// Erase the concrete type information, returning a type-erased [`AggregateFnRef`].
    pub fn erased(self) -> AggregateFnRef {
        AggregateFnRef(self.0)
    }
}
