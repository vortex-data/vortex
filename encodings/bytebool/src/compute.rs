// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::BooleanKernel;
use vortex_array::scalar_fn::builtin::boolean::kleene_boolean_buffer_scalar;
use vortex_array::scalar_fn::builtin::boolean::kleene_boolean_buffers;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::mask::MaskReduce;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferMut;
use vortex_compute::lane_kernels::IndexedSourceExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use super::ByteBool;

impl CastReduce for ByteBool {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        // ByteBool is essentially a bool array stored as bytes
        // The main difference from BoolArray is the storage format
        // For casting, we can decode to canonical (BoolArray) and let it handle the cast
        // If just changing nullability, we can optimize
        if !dtype.is_boolean() {
            return Ok(None);
        }

        let Some(new_validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };

        Ok(Some(
            ByteBool::new(array.buffer().clone(), new_validity).into_array(),
        ))
    }
}

impl CastKernel for ByteBool {
    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only handle nullability changes here; non-bool targets fall through to canonicalization.
        if !dtype.is_boolean() {
            return Ok(None);
        }

        let new_validity =
            array
                .validity()?
                .cast_nullability(dtype.nullability(), array.len(), ctx)?;

        Ok(Some(
            ByteBool::new(array.buffer().clone(), new_validity).into_array(),
        ))
    }
}

impl MaskReduce for ByteBool {
    const VALIDITY_IS_METADATA_ONLY: bool = true;

    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            ByteBool::new(
                array.buffer().clone(),
                array.validity()?.and(Validity::Array(mask.clone()))?,
            )
            .into_array(),
        ))
    }
}

impl TakeExecute for ByteBool {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let indices_mask = indices.validity()?.execute_mask(indices.len(), ctx)?;
        if matches!(indices_mask, Mask::AllFalse(_)) {
            return Ok(Some(
                ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                    .into_array(),
            ));
        }

        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let values = array.truthy_bytes();

        let validity = array.validity()?.take(&indices.clone().into_array())?;

        let len = indices.len();
        let mut taken = BufferMut::<u8>::with_capacity_in(len, ctx.allocator().clone());
        let out = &mut taken.spare_capacity_mut()[..len];
        match_each_integer_ptype!(indices.ptype(), |I| {
            take_bytes_into(values, indices.as_slice::<I>(), &indices_mask, out)?;
        });

        // SAFETY: every branch wrote all `len` lanes before returning `Ok`.
        unsafe { taken.set_len(len) };

        Ok(Some(
            ByteBool::new(BufferHandle::new_host(taken.freeze()), validity).into_array(),
        ))
    }
}

impl BooleanKernel for ByteBool {
    fn boolean(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: BooleanOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        let lhs_values = truthy_bit_buffer(lhs);

        if let Some(rhs) = rhs.as_opt::<Constant>() {
            let rhs = rhs
                .scalar()
                .as_bool_opt()
                .ok_or_else(|| vortex_err!("expected boolean scalar"))?;
            return kleene_boolean_buffer_scalar(
                lhs_values,
                lhs.validity()?,
                &rhs,
                operator,
                nullability,
                ctx,
            )
            .map(Some);
        }

        let Some(rhs) = rhs.as_opt::<ByteBool>() else {
            return Ok(None);
        };

        kleene_boolean_buffers(
            lhs_values,
            lhs.validity()?,
            truthy_bit_buffer(rhs),
            rhs.validity()?,
            operator,
            nullability,
            ctx,
        )
        .map(Some)
    }
}

/// Writes `values[indices[i]]` into `out[i]` for each valid index; returns an error if one is out
/// of bounds.
///
/// `indices_mask` must not be [`Mask::AllFalse`]; all-null indices are handled by the caller.
fn take_bytes_into<I: IntegerPType>(
    values: &[u8],
    indices: &[I],
    indices_mask: &Mask,
    out: &mut [MaybeUninit<u8>],
) -> VortexResult<()> {
    // Negative and out-of-range indices fail lookup. On targets where `I` is no wider than
    // `usize`, negative signed indices sign-extend to `>= isize::MAX as usize >= values.len()`,
    // so `values.get()` catches both negative and out-of-range indices in a single bounds check.
    let value_at = |index: I| {
        if const { size_of::<I>() <= size_of::<usize>() } {
            values.get(AsPrimitive::<usize>::as_(index)).copied()
        } else {
            index.to_usize().and_then(|i| values.get(i)).copied()
        }
    };
    let gathered = match indices_mask {
        Mask::AllTrue(_) => indices.try_map_into(out, value_at),
        Mask::AllFalse(_) => unreachable!("all-null indices return early"),
        Mask::Values(mask) => indices.try_map_masked_into(mask.bit_buffer(), out, value_at),
    };
    if let Err(position) = gathered {
        vortex_bail!(
            "index {} out of bounds from 0 to {}",
            indices[position],
            values.len()
        );
    }
    Ok(())
}

fn truthy_bit_buffer(array: ArrayView<'_, ByteBool>) -> BitBuffer {
    let bytes = array.truthy_bytes();
    // SAFETY: `collect_bool_multiversioned` invokes the predicate with indices `0..bytes.len()` only;
    // the trivially cheap unchecked gather vectorizes inside the wide pack loop.
    BitBuffer::collect_bool_multiversioned(
        bytes.len(),
        |idx| unsafe { *bytes.get_unchecked(idx) } != 0,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::cast::test_cast_conformance;
    use vortex_array::compute::conformance::consistency::test_array_consistency;
    use vortex_array::compute::conformance::filter::test_filter_conformance;
    use vortex_array::compute::conformance::mask::test_mask_conformance;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::compute::conformance::take::test_take_out_of_bounds;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use super::*;
    use crate::ByteBoolArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        vortex_aggregates::initialize(&session);
        session
    });

    fn bb(v: Vec<bool>) -> ByteBoolArray {
        ByteBool::from_vec(v, Validity::AllValid)
    }

    fn bb_opt(v: Vec<Option<bool>>) -> ByteBoolArray {
        ByteBool::from_option_vec(v)
    }

    #[test]
    fn test_slice() {
        let original = vec![Some(true), Some(true), None, Some(false), None];
        let vortex_arr = bb_opt(original);

        let sliced_arr = vortex_arr.slice(1..4).unwrap();

        let expected = bb_opt(vec![Some(true), None, Some(false)]);
        assert_arrays_eq!(
            sliced_arr,
            expected.into_array(),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_compare_all_equal() {
        let lhs = bb(vec![true; 5]);
        let rhs = bb(vec![true; 5]);

        let arr = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();

        let expected = bb(vec![true; 5]);
        assert_arrays_eq!(
            arr,
            expected.into_array(),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_compare_all_different() {
        let lhs = bb(vec![false; 5]);
        let rhs = bb(vec![true; 5]);

        let arr = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();

        let expected = bb(vec![false; 5]);
        assert_arrays_eq!(
            arr,
            expected.into_array(),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_compare_with_nulls() {
        let lhs = bb(vec![true; 5]);
        let rhs = bb_opt(vec![Some(true), Some(true), Some(true), Some(false), None]);

        let arr = lhs
            .into_array()
            .compare(
                rhs.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();

        let expected = bb_opt(vec![Some(true), Some(true), Some(true), Some(false), None]);
        assert_arrays_eq!(
            arr,
            expected.into_array(),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_boolean_kernel_kleene() -> VortexResult<()> {
        let lhs = bb_opt(vec![Some(false), Some(true), None, Some(false), None]);
        let rhs = bb_opt(vec![None, None, Some(true), Some(false), None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let and_result = <ByteBool as BooleanKernel>::boolean(
            lhs.as_view(),
            &rhs,
            BooleanOperator::And,
            &mut ctx,
        )?
        .ok_or_else(|| vortex_err!("ByteBool should handle ByteBool boolean AND"))?;
        assert_arrays_eq!(
            and_result,
            BoolArray::from_iter([Some(false), None, None, Some(false), None]),
            &mut ctx
        );

        let or_result = <ByteBool as BooleanKernel>::boolean(
            lhs.as_view(),
            &rhs,
            BooleanOperator::Or,
            &mut ctx,
        )?
        .ok_or_else(|| vortex_err!("ByteBool should handle ByteBool boolean OR"))?;
        assert_arrays_eq!(
            or_result,
            BoolArray::from_iter([None, Some(true), Some(true), Some(false), None]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_mask_byte_bool() {
        test_mask_conformance(
            &bb(vec![true, false, true, true, false]).into_array(),
            &mut SESSION.create_execution_ctx(),
        );
        test_mask_conformance(
            &bb_opt(vec![Some(true), Some(true), None, Some(false), None]).into_array(),
            &mut SESSION.create_execution_ctx(),
        );
    }

    #[test]
    fn test_filter_byte_bool() {
        test_filter_conformance(
            &bb(vec![true, false, true, true, false]).into_array(),
            &mut SESSION.create_execution_ctx(),
        );
        test_filter_conformance(
            &bb_opt(vec![Some(true), Some(true), None, Some(false), None]).into_array(),
            &mut SESSION.create_execution_ctx(),
        );
    }

    #[rstest]
    #[case(bb(vec![true, false, true, true, false]))]
    #[case(bb_opt(vec![Some(true), Some(true), None, Some(false), None]))]
    #[case(bb(vec![true, false]))]
    #[case(bb(vec![true]))]
    fn test_take_byte_bool_conformance(#[case] array: ByteBoolArray) {
        test_take_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_take_all_null_indices() -> VortexResult<()> {
        let array = bb(vec![true, false, true]);
        let indices = PrimitiveArray::from_option_iter([None::<u32>, None, None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let taken = <ByteBool as TakeExecute>::take(array.as_view(), &indices, &mut ctx)?
            .ok_or_else(|| vortex_err!("ByteBool should handle take"))?;
        assert!(taken.is::<Constant>());
        assert_arrays_eq!(
            taken,
            BoolArray::from_iter([None::<bool>, None, None]),
            &mut ctx
        );

        Ok(())
    }

    #[rstest]
    #[case(bb(vec![true, false, true, true, false]))]
    #[case(bb_opt(vec![Some(true), Some(false), None, Some(true), None]))]
    #[case(bb(vec![false]))]
    #[case(bb(vec![true]))]
    #[case(bb_opt(vec![Some(true), None]))]
    fn test_cast_bytebool_conformance(#[case] array: ByteBoolArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[rstest]
    #[case::non_nullable(bb(vec![true, false, true, true, false]))]
    #[case::nullable(bb_opt(vec![Some(true), Some(false), None, Some(true), None]))]
    #[case::all_true(bb(vec![true, true, true, true]))]
    #[case::all_false(bb(vec![false, false, false, false]))]
    #[case::single_true(bb(vec![true]))]
    #[case::single_false(bb(vec![false]))]
    #[case::single_null(bb_opt(vec![None]))]
    #[case::mixed_with_nulls(bb_opt(vec![Some(true), None, Some(false), None, Some(true)]))]
    fn test_bytebool_consistency(#[case] array: ByteBoolArray) {
        let ctx = &mut SESSION.create_execution_ctx();
        test_array_consistency(&array.into_array(), ctx);
    }

    #[test]
    fn test_take_out_of_bounds_returns_error() {
        let array = bb((0..300).map(|i| i % 2 == 0).collect()).into_array();
        test_take_out_of_bounds(&array, &mut SESSION.create_execution_ctx());
    }
}
