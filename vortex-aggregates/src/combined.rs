// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Generic adapter for aggregates whose result is computed from two child
//! aggregate functions, e.g. `Mean = Sum / Count`.

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::{self};
use std::hash::Hash;

use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateDTypes;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

/// Pair of options for the two children of a [`BinaryCombined`] aggregate.
///
/// Wrapper around `(L, R)` because the [`AggregateFnVTable::Options`] bound
/// requires `Display`, which tuples don't implement.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PairOptions<L, R>(pub L, pub R);

impl<L: Display, R: Display> Display for PairOptions<L, R> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.0, self.1)
    }
}

// Convenience aliases so signatures stay readable.
type LeftOptions<T> = <<T as BinaryCombined>::Left as AggregateFnVTable>::Options;
type RightOptions<T> = <<T as BinaryCombined>::Right as AggregateFnVTable>::Options;
/// Combined options for a [`BinaryCombined`] aggregate.
pub type CombinedOptions<T> = PairOptions<LeftOptions<T>, RightOptions<T>>;
/// Pair of typed child accumulators holding the partial state of a [`BinaryCombined`] aggregate.
type ChildAccumulators<T> = (
    Accumulator<<T as BinaryCombined>::Left>,
    Accumulator<<T as BinaryCombined>::Right>,
);

/// Declare an aggregate function in terms of two child aggregates.
pub trait BinaryCombined: 'static + Send + Sync + Clone {
    /// The left child aggregate vtable.
    type Left: AggregateFnVTable;
    /// The right child aggregate vtable.
    type Right: AggregateFnVTable;

    /// Stable identifier for the combined aggregate.
    fn id(&self) -> AggregateFnId;

    /// Construct the left child vtable.
    fn left(&self) -> Self::Left;

    /// Construct the right child vtable.
    fn right(&self) -> Self::Right;

    /// Field name for the left child in the partial struct dtype.
    fn left_name(&self) -> &'static str {
        "left"
    }

    /// Field name for the right child in the partial struct dtype.
    fn right_name(&self) -> &'static str {
        "right"
    }

    /// Return type of the combined aggregate.
    fn return_dtype(&self, options: &CombinedOptions<Self>, input_dtype: &DType) -> Option<DType>;

    /// Combine the finalized left and right results into the final aggregate.
    ///
    /// `args` describes the combined aggregate; `left` and `right` already have their child's
    /// result dtype. The returned array must have dtype `args.return_dtype`.
    fn finalize(
        &self,
        args: AggregateArgs<'_, CombinedOptions<Self>>,
        left: ArrayRef,
        right: ArrayRef,
    ) -> VortexResult<ArrayRef>;

    /// Combine the finalized child scalars into a result of dtype `args.return_dtype`.
    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, CombinedOptions<Self>>,
        left_scalar: Scalar,
        right_scalar: Scalar,
    ) -> VortexResult<Scalar>;

    /// Serialize the options for this combined aggregate. Default: not serializable.
    fn serialize(&self, options: &CombinedOptions<Self>) -> VortexResult<Option<Vec<u8>>> {
        let _ = options;
        Ok(None)
    }

    /// Deserialize the options for this combined aggregate. Default: bails.
    fn deserialize(
        &self,
        metadata: &[u8],
        session: &VortexSession,
    ) -> VortexResult<CombinedOptions<Self>> {
        let _ = (metadata, session);
        vortex_bail!(
            "Combined aggregate function {} is not deserializable",
            BinaryCombined::id(self)
        );
    }

    /// Build the partial struct dtype that wraps the two child partials.
    fn partial_struct_dtype(&self, left: DType, right: DType) -> DType {
        DType::Struct(
            StructFields::new(
                FieldNames::from_iter([
                    FieldName::from(self.left_name()),
                    FieldName::from(self.right_name()),
                ]),
                vec![left, right],
            ),
            Nullability::NonNullable,
        )
    }
}

/// Resolve a child's return dtype, the one dtype the combined parent does not already hold.
fn child_return_dtype<V: AggregateFnVTable>(
    vtable: &V,
    options: &V::Options,
    input_dtype: &DType,
) -> VortexResult<DType> {
    vtable.return_dtype(options, input_dtype).ok_or_else(|| {
        vortex_err!(
            "Aggregate function {} cannot be applied to dtype {}",
            vtable.id(),
            input_dtype
        )
    })
}

/// Adapter that exposes any [`BinaryCombined`] as an [`AggregateFnVTable`].
#[derive(Clone, Debug)]
pub struct Combined<T: BinaryCombined>(pub T);

impl<T: BinaryCombined> Combined<T> {
    /// Construct a new combined aggregate vtable.
    pub fn new(inner: T) -> Self {
        Self(inner)
    }

    /// Derive both children's dtypes from the parent's, rather than resolving them again.
    ///
    /// Both children read the parent's input, and the parent's partial dtype is the struct the
    /// children's partials were resolved into: `{left: <left partial>, right: <right partial>}`.
    /// Only the children's return dtypes are left to resolve.
    fn child_dtypes(
        &self,
        args: AggregateArgs<'_, CombinedOptions<T>>,
    ) -> VortexResult<(AggregateDTypes, AggregateDTypes)> {
        let partials = args.partial_dtype.as_struct_fields_opt().ok_or_else(|| {
            vortex_err!(
                "Combined partial dtype must be a struct, got {}",
                args.partial_dtype
            )
        })?;
        let [Some(l_partial), Some(r_partial)] =
            [partials.field_by_index(0), partials.field_by_index(1)]
        else {
            vortex_bail!(
                "Combined partial dtype {} must have two fields",
                args.partial_dtype
            );
        };

        let l_return = child_return_dtype(&self.0.left(), &args.options.0, args.dtype)?;
        let r_return = child_return_dtype(&self.0.right(), &args.options.1, args.dtype)?;

        Ok((
            AggregateDTypes::new(args.dtype.clone(), l_return, l_partial),
            AggregateDTypes::new(args.dtype.clone(), r_return, r_partial),
        ))
    }

    /// Construct a pair of empty child accumulators over the derived child dtypes.
    fn new_child_accumulators(
        &self,
        args: AggregateArgs<'_, CombinedOptions<T>>,
    ) -> VortexResult<ChildAccumulators<T>> {
        let (l_dtypes, r_dtypes) = self.child_dtypes(args)?;

        Ok((
            Accumulator::from_dtypes(self.0.left(), args.options.0.clone(), l_dtypes),
            Accumulator::from_dtypes(self.0.right(), args.options.1.clone(), r_dtypes),
        ))
    }
}

impl<T: BinaryCombined> AggregateFnVTable for Combined<T> {
    type Options = CombinedOptions<T>;
    // Each child is held as a fully-fledged `Accumulator` so that batches dispatched through
    // `try_accumulate` consult the kernel registry per-child (e.g. a `(Dict, Sum)` kernel fires
    // for the inner `Sum` child of `Combined<Mean>`).
    type Partial = ChildAccumulators<T>;

    fn id(&self) -> AggregateFnId {
        self.0.id()
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        BinaryCombined::serialize(&self.0, options)
    }

    fn deserialize(&self, metadata: &[u8], session: &VortexSession) -> VortexResult<Self::Options> {
        BinaryCombined::deserialize(&self.0, metadata, session)
    }

    fn validate_accumulator(&self, options: &Self::Options, dtype: &DType) -> VortexResult<()> {
        self.0.left().validate_accumulator(&options.0, dtype)?;
        self.0.right().validate_accumulator(&options.1, dtype)
    }

    fn return_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        BinaryCombined::return_dtype(&self.0, options, input_dtype)
    }

    fn partial_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        let l = self.0.left().partial_dtype(&options.0, input_dtype)?;
        let r = self.0.right().partial_dtype(&options.1, input_dtype)?;
        Some(self.0.partial_struct_dtype(l, r))
    }

    fn empty_partial(&self, args: AggregateArgs<'_, Self::Options>) -> VortexResult<Self::Partial> {
        self.new_child_accumulators(args)
    }

    fn partial_from_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        let (mut left, mut right) = self.new_child_accumulators(args)?;
        // A null partial represents an empty group and parses to empty child accumulators.
        if !scalar.is_null() {
            let s = scalar.as_struct();
            let lname = self.0.left_name();
            let rname = self.0.right_name();
            let l_field = s
                .field(lname)
                .ok_or_else(|| vortex_err!("BinaryCombined partial missing `{}` field", lname))?;
            let r_field = s
                .field(rname)
                .ok_or_else(|| vortex_err!("BinaryCombined partial missing `{}` field", rname))?;
            left.combine_partials(&l_field)?;
            right.combine_partials(&r_field)?;
        }
        Ok((left, right))
    }

    fn merge_partials(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        (mut left, mut right): Self::Partial,
        (mut other_left, mut other_right): Self::Partial,
    ) -> VortexResult<Self::Partial> {
        // Typed child accumulators merge directly, without any scalar interchange.
        left.merge_from(&mut other_left)?;
        right.merge_from(&mut other_right)?;
        Ok((left, right))
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let l_scalar = partial.0.partial_scalar()?;
        let r_scalar = partial.1.partial_scalar()?;
        Ok(Scalar::struct_(
            args.partial_dtype.clone(),
            vec![l_scalar, r_scalar],
        ))
    }

    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> bool {
        partial.0.is_saturated() && partial.1.is_saturated()
    }

    /// Delegate the batch to each child's `Accumulator::accumulate`, which consults the
    /// kernel registry against the child's `aggregate_fn` id. This is what makes
    /// `(encoding, Child)` kernels reachable through `Combined<Parent>` — without it, a
    /// `(Dict, Sum)` kernel would be dead code for `Combined<Mean>`. We always return
    /// `true` so [`Self::accumulate`] is unreachable.
    fn try_accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        state: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        state.0.accumulate(batch, ctx)?;
        state.1.accumulate(batch, ctx)?;
        Ok(true)
    }

    /// Hand the definedness to each child, which gives it the child's own semantics. The children
    /// keep the parent's input dtype, so their states merge with those of undefined batches.
    fn try_accumulate_defined(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        state: &mut Self::Partial,
        batch: &DefinedBatch<'_>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        state.0.accumulate_defined(batch, ctx)?;
        state.1.accumulate_defined(batch, ctx)?;
        Ok(true)
    }

    fn accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        _state: &mut Self::Partial,
        _batch: &Columnar,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        unreachable!("Combined::try_accumulate handles all batches")
    }

    fn finalize(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        states: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        let l_field = states.get_item(FieldName::from(self.0.left_name()))?;
        let r_field = states.get_item(FieldName::from(self.0.right_name()))?;
        let (l_dtypes, r_dtypes) = self.child_dtypes(args)?;
        let l_finalized = self
            .0
            .left()
            .finalize(l_dtypes.args(&args.options.0), l_field)?;
        let r_finalized = self
            .0
            .right()
            .finalize(r_dtypes.args(&args.options.1), r_field)?;
        BinaryCombined::finalize(&self.0, args, l_finalized, r_finalized)
    }

    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let l_scalar = partial.0.final_scalar()?;
        let r_scalar = partial.1.final_scalar()?;
        BinaryCombined::finalize_scalar(&self.0, args, l_scalar, r_scalar)
    }
}
