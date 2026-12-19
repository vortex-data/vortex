// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

/// Return the last non-null value of an array.
///
/// See [`Last`] for details.
pub fn last(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(Last, EmptyOptions, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

/// Return the last non-null value seen across all batches.
#[derive(Clone, Debug)]
pub struct Last;

/// Partial accumulator state for the [`Last`] aggregate.
pub struct LastPartial {
    /// The last non-null value seen so far, or `None` if no non-null value has been observed.
    value: Option<Scalar>,
}

impl AggregateFnVTable for Last {
    type Options = EmptyOptions;
    type Partial = LastPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.last");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![]))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn return_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        Some(input_dtype.as_nullable())
    }

    fn partial_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        self.return_dtype(options, input_dtype)
    }

    fn empty_partial(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
    ) -> VortexResult<Self::Partial> {
        Ok(LastPartial { value: None })
    }

    fn partial_from_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        // A null partial means the producing accumulator saw nothing valid.
        Ok(LastPartial {
            value: (!scalar.is_null()).then(|| scalar.clone()),
        })
    }

    fn merge_partials(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        first: Self::Partial,
        second: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        // The later value wins.
        Ok(LastPartial {
            value: second.value.or(first.value),
        })
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        Ok(match &partial.value {
            Some(v) => v.clone(),
            None => Scalar::null(args.return_dtype.clone()),
        })
    }

    #[inline]
    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        _partial: &Self::Partial,
    ) -> bool {
        // Last can never short-circuit: a later batch can always supersede the current value.
        false
    }

    fn try_accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        // Probing only the selected row would skip errors in the rest of the batch.
        let batch = batch.clone().execute_for_validity(ctx)?;
        if let Some(idx) = batch.validity()?.execute_mask(batch.len(), ctx)?.last() {
            let scalar = batch.execute_scalar(idx, ctx)?;
            partial.value = Some(scalar.into_nullable());
        }
        Ok(true)
    }

    fn accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        _partial: &mut Self::Partial,
        _batch: &Columnar,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        unreachable!("Last::try_accumulate handles all arrays")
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

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::last::Last;
    use crate::last::last;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn last_reports_overflow_outside_selected_row() -> VortexResult<()> {
        let array = buffer![300i32, 7]
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?;
        assert!(last(&array, &mut SESSION.create_execution_ctx()).is_err());
        Ok(())
    }

    #[test]
    fn last_non_null() -> VortexResult<()> {
        let array = PrimitiveArray::new(buffer![10i32, 20, 30], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(last(&array, &mut ctx)?, Scalar::primitive(30i32, Nullable));
        Ok(())
    }

    #[test]
    fn last_skips_trailing_nulls() -> VortexResult<()> {
        let array =
            PrimitiveArray::from_option_iter([Some(7i32), Some(8), None, None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(last(&array, &mut ctx)?, Scalar::primitive(8i32, Nullable));
        Ok(())
    }

    #[test]
    fn last_all_null() -> VortexResult<()> {
        let array = PrimitiveArray::from_option_iter::<i32, _>([None, None, None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);
        assert_eq!(last(&array, &mut ctx)?, Scalar::null(dtype));
        Ok(())
    }

    #[test]
    fn last_empty() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(Last, EmptyOptions, dtype)?;
        let result = acc.finish()?;
        assert_eq!(result, Scalar::null(DType::Primitive(PType::I32, Nullable)));
        Ok(())
    }

    #[test]
    fn last_constant() -> VortexResult<()> {
        let array = ConstantArray::new(42i32, 10).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(last(&array, &mut ctx)?, Scalar::primitive(42i32, Nullable));
        Ok(())
    }

    #[test]
    fn last_constant_null() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullable);
        let array = ConstantArray::new(Scalar::null(dtype.clone()), 10).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(last(&array, &mut ctx)?, Scalar::null(dtype));
        Ok(())
    }

    #[test]
    fn last_varbin() -> VortexResult<()> {
        let array = VarBinArray::from_iter(
            vec![Some("hello"), Some("world"), None],
            DType::Utf8(Nullable),
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(last(&array, &mut ctx)?, Scalar::utf8("world", Nullable));
        Ok(())
    }

    #[test]
    fn last_multi_batch_picks_latest_non_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);
        let mut acc = Accumulator::try_new(Last, EmptyOptions, dtype)?;

        let batch1 = PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array();
        acc.accumulate(&batch1, &mut ctx)?;

        // All-null batch must not clobber the previously-stored value.
        let batch2 = PrimitiveArray::from_option_iter::<i32, _>([None, None]).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        assert_eq!(acc.final_scalar()?, Scalar::primitive(2i32, Nullable));

        let batch3 = PrimitiveArray::from_option_iter([Some(99i32), None]).into_array();
        acc.accumulate(&batch3, &mut ctx)?;

        // Last is never saturated; later batches keep updating it.
        assert!(!acc.is_saturated());

        let result = acc.finish()?;
        assert_eq!(result, Scalar::primitive(99i32, Nullable));
        Ok(())
    }

    #[test]
    fn last_finish_resets_state() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(Last, EmptyOptions, dtype)?;

        let batch1 = PrimitiveArray::new(buffer![10i32, 20], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::primitive(20i32, Nullable));
        assert_eq!(
            acc.final_scalar()?,
            Scalar::null(DType::Primitive(PType::I32, Nullable))
        );

        let batch2 = PrimitiveArray::new(buffer![3i32, 6, 9], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::primitive(9i32, Nullable));
        Ok(())
    }

    #[test]
    fn last_state_merge() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let owned = AggregateDTypes::try_new(&Last, &EmptyOptions, dtype)?;
        let args = owned.args(&EmptyOptions);
        let partial_of =
            |value: i32| Last.partial_from_scalar(args, &Scalar::primitive(value, Nullable));

        let five = partial_of(5)?;
        let seven = partial_of(7)?;
        let empty = Last.empty_partial(args)?;

        // The last non-empty partial wins, and a trailing empty one changes nothing.
        let merge = |first, second| Last.merge_partials(args, first, second);
        let state = merge(merge(five, seven)?, empty)?;
        assert_eq!(
            Last.to_scalar(args, &state)?,
            Scalar::primitive(7i32, Nullable)
        );
        Ok(())
    }

    #[test]
    fn last_chunked() -> VortexResult<()> {
        let chunk1 = PrimitiveArray::from_option_iter([Some(42i32), Some(100)]);
        let chunk2 = PrimitiveArray::from_option_iter::<i32, _>([None, None]);
        let dtype = chunk1.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk1.into_array(), chunk2.into_array()], dtype)?;
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            last(&chunked.into_array(), &mut ctx)?,
            Scalar::primitive(100i32, Nullable)
        );
        Ok(())
    }
}
