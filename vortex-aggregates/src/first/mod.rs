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

/// Return the first non-null value of an array.
///
/// See [`First`] for details.
pub fn first(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(First, EmptyOptions, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

/// Return the first non-null value seen across all batches.
#[derive(Clone, Debug)]
pub struct First;

/// Partial accumulator state for the [`First`] aggregate.
pub struct FirstPartial {
    /// The first non-null value seen so far, or `None` if no non-null value has been observed.
    value: Option<Scalar>,
}

impl AggregateFnVTable for First {
    type Options = EmptyOptions;
    type Partial = FirstPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.first");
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
        Ok(FirstPartial { value: None })
    }

    fn partial_from_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        // A null partial means the producing accumulator saw nothing valid.
        Ok(FirstPartial {
            value: (!scalar.is_null()).then(|| scalar.clone()),
        })
    }

    fn merge_partials(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        first: Self::Partial,
        second: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        // The earlier value wins.
        Ok(FirstPartial {
            value: first.value.or(second.value),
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
        partial: &Self::Partial,
    ) -> bool {
        partial.value.is_some()
    }

    fn try_accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if partial.value.is_some() {
            return Ok(true);
        }
        // Probing only the selected row would skip errors in the rest of the batch.
        let batch = batch.clone().execute_for_validity(ctx)?;
        if let Some(idx) = batch.validity()?.execute_mask(batch.len(), ctx)?.first() {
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
        unreachable!("First::try_accumulate handles all arrays")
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

    use crate::first::First;
    use crate::first::first;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn first_reports_overflow_outside_selected_row() -> VortexResult<()> {
        let array = buffer![7i32, 300]
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?;
        assert!(first(&array, &mut SESSION.create_execution_ctx()).is_err());
        Ok(())
    }

    #[test]
    fn first_non_null() -> VortexResult<()> {
        let array = PrimitiveArray::new(buffer![10i32, 20, 30], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(first(&array, &mut ctx)?, Scalar::primitive(10i32, Nullable));
        Ok(())
    }

    #[test]
    fn first_skips_leading_nulls() -> VortexResult<()> {
        let array =
            PrimitiveArray::from_option_iter([None, None, Some(7i32), Some(8)]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(first(&array, &mut ctx)?, Scalar::primitive(7i32, Nullable));
        Ok(())
    }

    #[test]
    fn first_all_null() -> VortexResult<()> {
        let array = PrimitiveArray::from_option_iter::<i32, _>([None, None, None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);
        assert_eq!(first(&array, &mut ctx)?, Scalar::null(dtype));
        Ok(())
    }

    #[test]
    fn first_empty() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(First, EmptyOptions, dtype)?;
        let result = acc.finish()?;
        assert_eq!(result, Scalar::null(DType::Primitive(PType::I32, Nullable)));
        Ok(())
    }

    #[test]
    fn first_constant() -> VortexResult<()> {
        let array = ConstantArray::new(42i32, 10).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(first(&array, &mut ctx)?, Scalar::primitive(42i32, Nullable));
        Ok(())
    }

    #[test]
    fn first_constant_null() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullable);
        let array = ConstantArray::new(Scalar::null(dtype.clone()), 10).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(first(&array, &mut ctx)?, Scalar::null(dtype));
        Ok(())
    }

    #[test]
    fn first_varbin() -> VortexResult<()> {
        let array = VarBinArray::from_iter(
            vec![None, Some("hello"), Some("world")],
            DType::Utf8(Nullable),
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(first(&array, &mut ctx)?, Scalar::utf8("hello", Nullable));
        Ok(())
    }

    #[test]
    fn first_multi_batch_picks_earliest_non_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);
        let mut acc = Accumulator::try_new(First, EmptyOptions, dtype)?;

        // First batch is all null - should not saturate.
        let batch1 = PrimitiveArray::from_option_iter::<i32, _>([None, None]).into_array();
        acc.accumulate(&batch1, &mut ctx)?;
        assert!(!acc.is_saturated());

        // Second batch contains the first non-null value.
        let batch2 = PrimitiveArray::from_option_iter([None, Some(99i32), Some(100)]).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        assert!(acc.is_saturated());

        // Third batch must be ignored - First is already saturated.
        let batch3 = PrimitiveArray::from_option_iter([Some(1i32)]).into_array();
        acc.accumulate(&batch3, &mut ctx)?;

        let result = acc.finish()?;
        assert_eq!(result, Scalar::primitive(99i32, Nullable));
        Ok(())
    }

    #[test]
    fn first_finish_resets_state() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(First, EmptyOptions, dtype)?;

        let batch1 = PrimitiveArray::new(buffer![10i32, 20], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::primitive(10i32, Nullable));

        let batch2 = PrimitiveArray::new(buffer![3i32, 6, 9], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::primitive(3i32, Nullable));
        Ok(())
    }

    #[test]
    fn first_state_merge() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let owned = AggregateDTypes::try_new(&First, &EmptyOptions, dtype)?;
        let args = owned.args(&EmptyOptions);
        let partial_of =
            |value: i32| First.partial_from_scalar(args, &Scalar::primitive(value, Nullable));

        let empty = First.empty_partial(args)?;
        assert!(!First.is_saturated(args, &empty));

        // The first non-empty partial wins; later ones are dropped.
        let five = partial_of(5)?;
        let seven = partial_of(7)?;
        let merge = |first, second| First.merge_partials(args, first, second);
        let state = merge(merge(empty, five)?, seven)?;
        assert!(First.is_saturated(args, &state));
        assert_eq!(
            First.to_scalar(args, &state)?,
            Scalar::primitive(5i32, Nullable)
        );
        Ok(())
    }

    #[test]
    fn first_chunked() -> VortexResult<()> {
        let chunk1 = PrimitiveArray::from_option_iter::<i32, _>([None, None]);
        let chunk2 = PrimitiveArray::from_option_iter([None, Some(42i32), Some(100)]);
        let dtype = chunk1.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk1.into_array(), chunk2.into_array()], dtype)?;
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            first(&chunked.into_array(), &mut ctx)?,
            Scalar::primitive(42i32, Nullable)
        );
        Ok(())
    }
}
