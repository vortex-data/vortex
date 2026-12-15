// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use smallvec::SmallVec;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::Dict;
use super::compute::contains_fallible_scalar_fn;
use super::compute::select::has_fallible_scalar_fn;
use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Extension;
use crate::arrays::PrimitiveArray;
use crate::arrays::RepeatedArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::block::MAX_UNFUSED_LEN;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::matcher::Matcher;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar::Scalar;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;
use crate::stats::StatsProviderExt;
use crate::stats::StatsSet;
use crate::validity::Validity;

pub trait TakeReduce: VTable {
    /// Take elements from an array at the given indices without reading buffers.
    ///
    /// This trait is for take implementations that can operate purely on array metadata and
    /// structure without needing to read or execute on the underlying buffers. Implementations
    /// should return `None` if taking requires buffer access.
    ///
    /// # Preconditions
    ///
    /// The indices are guaranteed to be non-empty.
    fn take(array: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>>;
}

pub trait TakeExecute: VTable {
    /// Take elements from an array at the given indices, potentially reading buffers.
    ///
    /// Unlike [`TakeReduce`], this trait is for take implementations that may need to read
    /// and execute on the underlying buffers to produce the result.
    ///
    /// # Preconditions
    ///
    /// The indices are guaranteed to be non-empty.
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;
}

/// Short-circuits take for the inputs that need no encoding-specific work.
///
/// Returns `Some(result)` when the answer is already known, or `None` when take must proceed
/// normally.
fn short_circuit<V: VTable>(array: ArrayView<'_, V>, indices: &ArrayRef) -> Option<ArrayRef> {
    // Fast-path for empty indices.
    if indices.is_empty() {
        let result_dtype = array
            .dtype()
            .clone()
            .union_nullability(indices.dtype().nullability());
        return Some(Canonical::empty(&result_dtype).into_array());
    }

    // Fast-path for empty arrays: all indices must be null, return all-invalid result.
    if array.is_empty() {
        return Some(
            ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                .into_array(),
        );
    }

    None
}

fn evaluate_fallible_codes(
    values_is_empty: bool,
    codes: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if !codes.is_empty()
        && (contains_fallible_scalar_fn(codes)
            || (values_is_empty && !codes.validity()?.definitely_all_null()))
    {
        let executed = codes.clone().execute::<PrimitiveArray>(ctx)?;
        let mask = executed.validity()?.execute_mask(executed.len(), ctx)?;
        if values_is_empty {
            vortex_ensure!(
                mask.all_false(),
                "Cannot take non-null indices from an empty array"
            );
        }
        let validity = Validity::from_mask(mask, executed.dtype().nullability());
        Ok(PrimitiveArray::try_from_buffer_handle(
            executed.buffer_handle().clone(),
            executed.ptype(),
            validity,
        )?
        .into_array())
    } else {
        Ok(codes.clone())
    }
}

#[derive(Default, Debug)]
pub struct TakeReduceAdaptor<V>(pub V);

impl<V> ArrayParentReduceRule<V> for TakeReduceAdaptor<V>
where
    V: TakeReduce,
{
    type Parent = Dict;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ArrayView<'_, Dict>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only handle the values child (index 1), not the codes child (index 0).
        if child_idx != 1 {
            return Ok(None);
        }
        let codes = parent.codes();
        if !codes.is_empty()
            && (contains_fallible_scalar_fn(codes)
                || (array.is_empty() && !codes.validity()?.definitely_all_null()))
        {
            return Ok(None);
        }
        if let Some(result) = short_circuit::<V>(array, codes) {
            return Ok(Some(result));
        }
        let result = <V as TakeReduce>::take(array, codes)?;
        if let Some(taken) = &result {
            propagate_take_stats(array.array(), taken, codes)?;
        }
        Ok(result)
    }
}

impl<V> ExecuteParentKernel<V> for TakeReduceAdaptor<V>
where
    V: TakeReduce,
{
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only handle the values child (index 1), not the codes child (index 0).
        if child_idx != 1 {
            return Ok(None);
        }
        let codes = evaluate_fallible_codes(array.is_empty(), parent.codes(), ctx)?;
        if let Some(result) = short_circuit::<V>(array, &codes) {
            return Ok(Some(result));
        }
        let result = <V as TakeReduce>::take(array, &codes)?;
        if let Some(taken) = &result {
            propagate_take_stats(array.array(), taken, &codes)?;
        }
        Ok(result)
    }
}

#[derive(Default, Debug)]
pub struct TakeExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for TakeExecuteAdaptor<V>
where
    V: TakeExecute,
{
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only handle the values child (index 1), not the codes child (index 0).
        if child_idx != 1 {
            return Ok(None);
        }
        if has_fallible_scalar_fn(array.array()) {
            return Ok(None);
        }
        let codes = evaluate_fallible_codes(array.is_empty(), parent.codes(), ctx)?;
        if let Some(result) = short_circuit::<V>(array, &codes) {
            return Ok(Some(result));
        }
        // Dict::execute handles this lookup at the root. Leaving the dictionary intact lets
        // a waiting spine parent consume the lookup block by block.
        if parent.len() > MAX_UNFUSED_LEN && super::block::can_source(parent.codes(), array.array())
        {
            return Ok(None);
        }
        let result = <V as TakeExecute>::take(array, &codes, ctx)?;
        if let Some(taken) = &result {
            propagate_take_stats(array.array(), taken, &codes)?;
        }
        Ok(result)
    }
}

pub(crate) fn propagate_take_stats(
    source: &ArrayRef,
    target: &ArrayRef,
    indices: &ArrayRef,
) -> VortexResult<()> {
    let indices_all_valid = matches!(
        indices.validity()?,
        Validity::NonNullable | Validity::AllValid
    );
    target.statistics().with_mut_typed_stats_set(|mut st| {
        if indices_all_valid {
            let is_constant = source.statistics().get_as::<bool>(Stat::IsConstant);
            if matches!(is_constant, Precision::Exact(true)) {
                // Any combination of elements from a constant array is still const
                st.set(Stat::IsConstant, Precision::exact(true));
            }
        }
        let inexact_min_max = [Stat::Min, Stat::Max]
            .into_iter()
            .filter_map(|stat| match source.statistics().get(stat).into_inexact() {
                Precision::Exact(scalar) | Precision::Inexact(scalar) => {
                    scalar.into_value().map(|sv| (stat, Precision::Inexact(sv)))
                }
                Precision::Absent => None,
            })
            .collect::<SmallVec<_>>();
        st.combine_sets(
            &(unsafe { StatsSet::new_unchecked(inexact_min_max) }).as_typed_ref(source.dtype()),
        )
    })
}

/// Executes a dictionary whose codes are constant by expanding the one value they select, rather
/// than materializing the codes and gathering through them.
///
/// The executor offers the codes child to its parent's kernels before the values child, so this
/// runs ahead of the values' take kernel, whatever their encoding.
#[derive(Debug)]
pub(crate) struct DictConstantCodesKernel;

impl ExecuteParentKernel<Constant> for DictConstantCodesKernel {
    type Parent = Dict;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Constant>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || parent.is_empty() {
            return Ok(None);
        }
        let value = match array.scalar().as_primitive().as_::<usize>() {
            Some(code) if parent.dtype().is_nested() => {
                // A valid code can select a null row. Its hidden children may fail a later cast.
                if parent.values().is_invalid(code, ctx)? {
                    Scalar::null(parent.dtype().clone())
                } else if matches!(parent.dtype(), DType::List(..) | DType::FixedSizeList(..)) {
                    // Repeat the row without allocating one gather index per output list.
                    // Nullable codes can widen the row's nullability.
                    let row = parent
                        .values()
                        .slice(code..code + 1)?
                        .cast(parent.dtype().clone())?;
                    return Ok(Some(
                        RepeatedArray::try_new(row, parent.len())?.into_array(),
                    ));
                } else {
                    return Ok(None);
                }
            }
            Some(code) => match parent.values().execute_scalar(code, ctx) {
                Ok(scalar) => scalar.cast(parent.dtype())?,
                // Invalid extension values must not prevent storage access or structural
                // operations.
                Err(_) if parent.values().is::<Extension>() => return Ok(None),
                Err(err) => return Err(err),
            },
            None => Scalar::null(parent.dtype().as_nullable()),
        };

        Ok(Some(ConstantArray::new(value, parent.len()).into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::Columnar;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::ExtensionArray;
    use crate::arrays::MaskedArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDType;
    use crate::extension::tests::DivisibleInt;
    use crate::extension::tests::Divisor;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn failing_validity() -> VortexResult<ArrayRef> {
        ConstantArray::new(12i32, 2)
            .into_array()
            .numeric(buffer![0i32, 1].into_array(), NumericOperator::Div)?
            .compare(
                ConstantArray::new(12i32, 2).into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
    }

    #[rstest]
    #[case::constant(ConstantArray::new(42i32, 4).into_array())]
    #[case::constant_null(ConstantArray::new(Scalar::null_native::<i32>(), 4).into_array())]
    #[case::uniform_bool(BoolArray::from_iter([true, true, true, true]).into_array())]
    #[case::zero_field_struct(
        StructArray::new(FieldNames::empty(), vec![], 4, Validity::NonNullable).into_array()
    )]
    #[case::empty_primitive(PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array())]
    #[case::empty_struct(
        StructArray::new(FieldNames::empty(), vec![], 0, Validity::NonNullable).into_array()
    )]
    fn take_evaluates_fallible_codes_error(#[case] target: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let overflow = buffer![256u32, 0]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::Nullable))?;
        let taken = target.take(overflow)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        let null_to_nonnull = PrimitiveArray::from_option_iter([Some(0u32), None])
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let taken = target.take(null_to_nonnull)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        let bad_validity_indices =
            PrimitiveArray::new(buffer![0u8, 0], Validity::Array(failing_validity()?)).into_array();
        let taken = target.take(bad_validity_indices)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        let masked_bad_validity = MaskedArray::try_new(
            buffer![0u8, 0].into_array(),
            Validity::Array(failing_validity()?),
            &mut ctx,
        )?
        .into_array();
        let taken = target.take(masked_bad_validity)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        let chunked_overflow = ChunkedArray::try_new(
            vec![buffer![256u32, 0].into_array()],
            DType::Primitive(PType::U32, Nullability::NonNullable),
        )?
        .into_array()
        .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let taken = target.take(chunked_overflow)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        Ok(())
    }

    #[rstest]
    #[case::constant(
        ConstantArray::new(42i32, 4).into_array(),
        PrimitiveArray::from_iter([42i32, 42]).into_array(),
    )]
    #[case::uniform_bool(
        BoolArray::from_iter([true, true, true, true]).into_array(),
        BoolArray::from_iter([true, true]).into_array(),
    )]
    #[case::zero_field_struct(
        StructArray::new(FieldNames::empty(), vec![], 4, Validity::NonNullable).into_array(),
        StructArray::new(FieldNames::empty(), vec![], 2, Validity::NonNullable).into_array(),
    )]
    fn take_succeeds_for_valid_fallible_codes(
        #[case] target: ArrayRef,
        #[case] expected: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let valid_cast = buffer![0u32, 1]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let taken = target.take(valid_cast)?.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(taken, expected, &mut ctx);

        let empty_cast = PrimitiveArray::empty::<u32>(Nullability::NonNullable)
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let taken_empty = target.take(empty_cast)?.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(
            taken_empty,
            Canonical::empty(target.dtype()).into_array(),
            &mut ctx
        );

        Ok(())
    }

    #[rstest]
    #[case::empty_primitive(PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array())]
    #[case::empty_struct(
        StructArray::new(FieldNames::empty(), vec![], 0, Validity::NonNullable).into_array()
    )]
    #[case::empty_constant(ConstantArray::new(42i32, 0).into_array())]
    fn take_empty_array_enforces_all_null_indices(#[case] empty: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Valid fallible cast producing non-null indices must be rejected.
        let non_null_cast = buffer![0u32, 0]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::Nullable))?;
        let taken = empty.take(non_null_cast)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        // Lazy validity that evaluates to at least one true bit must be rejected.
        let some_true = ConstantArray::new(12i32, 2)
            .into_array()
            .numeric(buffer![2i32, 3].into_array(), NumericOperator::Div)?
            .compare(
                ConstantArray::new(6i32, 2).into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )?;
        let non_null_indices =
            PrimitiveArray::new(buffer![0u8, 0], Validity::Array(some_true)).into_array();
        let taken = empty.take(non_null_indices)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());

        // Lazy validity that evaluates to all-false produces an all-null result.
        let all_false = ConstantArray::new(12i32, 2)
            .into_array()
            .numeric(buffer![2i32, 3].into_array(), NumericOperator::Div)?
            .compare(
                ConstantArray::new(99i32, 2).into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )?;
        let all_null_indices =
            PrimitiveArray::new(buffer![0u8, 0], Validity::Array(all_false)).into_array();
        let taken = empty.take(all_null_indices)?.optimize_ctx(&SESSION)?;
        let expected =
            ConstantArray::new(Scalar::null(empty.dtype().as_nullable()), 2).into_array();
        assert_arrays_eq!(taken, expected, &mut ctx);

        // Fallible cast over all-null values produces an all-null result.
        let all_null_cast = PrimitiveArray::from_option_iter([None::<u32>, None])
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::Nullable))?;
        let taken = empty.take(all_null_cast)?.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(taken, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn take_large_constant_with_fallible_codes_stays_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let target = ConstantArray::new(42i32, 1_000_000_000).into_array();
        let valid_cast = buffer![0u32, 1]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;

        let taken = target.take(valid_cast)?.optimize_ctx(&SESSION)?;
        let executed = taken.execute::<Columnar>(&mut ctx)?;
        assert!(matches!(executed, Columnar::Constant(_)));
        assert_arrays_eq!(
            executed.into_array(),
            PrimitiveArray::from_iter([42i32, 42]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn take_primitive_all_false_mask_evaluates_fallible_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = buffer![10i32, 20].into_array();
        let masked_overflow = buffer![256u32, 0]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?
            .mask(BoolArray::from_iter([false, false]).into_array())?;

        let taken = values.take(masked_overflow)?.optimize_ctx(&SESSION)?;
        assert!(taken.execute::<Canonical>(&mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn take_extension_with_masked_storage_through_null_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let storage = ConstantArray::new(1u64, 2)
            .into_array()
            .mask(BoolArray::from_iter([true, false]).into_array())?;
        let ext_dtype =
            ExtDType::<DivisibleInt>::try_new(Divisor(1), Nullability::Nullable)?.erased();
        let values = ExtensionArray::new(ext_dtype.clone(), storage).into_array();
        let codes = PrimitiveArray::from_option_iter([Some(0u8), None]).into_array();

        let expected = ExtensionArray::new(
            ext_dtype,
            PrimitiveArray::from_option_iter([Some(1u64), None]).into_array(),
        );
        assert_arrays_eq!(values.take(codes)?, expected, &mut ctx);
        Ok(())
    }
}
