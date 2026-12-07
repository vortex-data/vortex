// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Slices, filters and takes of [`PivcoTokens`] that move to its byte children, and comparisons
//! against a constant answered from the children's own comparison kernels.

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::dict::TakeReduce;
use vortex_array::arrays::filter::FilterReduce;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::PivcoTokens;
use super::PivcoTokensArrayExt;
use super::PivcoTokensValidity;

impl SliceReduce for PivcoTokens {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            PivcoTokens::try_new(
                array.dtype().nullability(),
                array.hi().slice(range.clone())?,
                array.lo().slice(range.clone())?,
                array.pivco_tokens_validity().slice(range)?,
            )?
            .into_array(),
        ))
    }
}

impl FilterReduce for PivcoTokens {
    fn filter(array: ArrayView<'_, Self>, mask: &Mask) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            PivcoTokens::try_new(
                array.dtype().nullability(),
                array.hi().filter(mask.clone())?,
                array.lo().filter(mask.clone())?,
                array.pivco_tokens_validity().filter(mask)?,
            )?
            .into_array(),
        ))
    }
}

impl TakeReduce for PivcoTokens {
    fn take(array: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        // A null index takes a null value, so only non-nullable indices keep the children
        // non-nullable.
        if indices.dtype().is_nullable() {
            return Ok(None);
        }
        Ok(Some(
            PivcoTokens::try_new(
                array.dtype().nullability(),
                array.hi().take(indices.clone())?,
                array.lo().take(indices.clone())?,
                array.pivco_tokens_validity().take(indices)?,
            )?
            .into_array(),
        ))
    }
}

impl CompareKernel for PivcoTokens {
    /// Compares the high bytes, and the low bytes only decide the rows whose high byte equals the
    /// constant's: `x < c` is `hi(x) < hi(c) || (hi(x) == hi(c) && lo(x) < lo(c))`.
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(constant) = constant.as_primitive_opt() else {
            return Ok(None);
        };
        if constant.ptype() != PType::U16 {
            return Ok(None);
        }
        // The adaptor answers a null constant before dispatching.
        let Some(value) = constant.typed_value::<u16>() else {
            return Ok(None);
        };
        let [lo, hi] = value.to_le_bytes();
        let len = lhs.len();
        let mut byte_compare = |child: &ArrayRef, byte: u8, op: CompareOperator| {
            let constant = ConstantArray::new(Scalar::from(byte), len).into_array();
            child
                .compare(constant, op, CompareMode::TOTAL_ORDER)?
                .execute::<BoolArray>(ctx)
                .map(BoolArray::into_bit_buffer)
        };

        let hi_eq = byte_compare(lhs.hi(), hi, CompareOperator::Eq)?;
        // The rows whose high byte differs from the constant's are decided by it alone.
        let (hi_decides, lo_op) = match operator {
            CompareOperator::Eq | CompareOperator::NotEq => (None, operator),
            CompareOperator::Lt | CompareOperator::Lte => (Some(CompareOperator::Lt), operator),
            CompareOperator::Gt | CompareOperator::Gte => (Some(CompareOperator::Gt), operator),
        };
        let lo_matches = if hi_eq.true_count() == 0 {
            BitBuffer::new_unset(len)
        } else {
            &hi_eq & &byte_compare(lhs.lo(), lo, lo_op)?
        };
        let bits = match (operator, hi_decides) {
            (CompareOperator::NotEq, _) => !&hi_eq | lo_matches,
            (_, Some(op)) => byte_compare(lhs.hi(), hi, op)? | lo_matches,
            (_, None) => lo_matches,
        };
        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        Ok(Some(
            BoolArray::new(
                bits,
                lhs.pivco_tokens_validity().union_nullability(nullability),
            )
            .into_array(),
        ))
    }
}
