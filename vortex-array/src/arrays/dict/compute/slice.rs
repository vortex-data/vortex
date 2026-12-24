// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use super::select::select_codes;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Primitive;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::slice::SliceKernel;
use crate::arrays::slice::SliceReduce;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::stats::Precision;
use crate::stats::Stat;

impl SliceReduce for Dict {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        slice_dict(array, range, None)
    }
}

impl SliceKernel for Dict {
    fn slice(
        array: ArrayView<'_, Dict>,
        range: Range<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        slice_dict(array, range, Some(ctx))
    }
}

fn slice_dict(
    array: ArrayView<'_, Dict>,
    range: Range<usize>,
    ctx: Option<&mut ExecutionCtx>,
) -> VortexResult<Option<ArrayRef>> {
    if let Some(code) = array.codes().as_opt::<Constant>() {
        return slice_constant_code(array, code.scalar(), range.len());
    }

    let sliced_code = if let Some(codes) = array.codes().as_typed::<Primitive>() {
        let sliced_code = <Primitive as SliceReduce>::slice(codes, range)?
            .vortex_expect("Primitive SliceReduce should always return Some");
        // Because we specialize the primitive branch here, we have to make sure to handle the stat inheritance
        inherit_selection_stats(array.codes(), &sliced_code);
        sliced_code
    } else {
        array.codes().slice(range)?
    };

    // TODO(joe): if the range is size 1 replace with a constant array
    select_codes(array, sliced_code, ctx)
}

/// Copies the stats of `source` that hold for any order-preserving selection of its rows, such as a
/// slice or a filter.
pub(super) fn inherit_selection_stats(source: &ArrayRef, selected: &ArrayRef) {
    source.statistics().with_iter(|iter| {
        selected
            .statistics()
            .inherit(iter.filter(|(stat, value)| is_inheritable_selection_stat(*stat, value)));
    });
}

fn is_inheritable_selection_stat(stat: Stat, value: &Precision<ScalarValue>) -> bool {
    matches!(
        stat,
        Stat::IsConstant | Stat::IsSorted | Stat::IsStrictSorted
    ) && value
        .as_ref()
        .as_exact()
        .is_some_and(|value| matches!(value, ScalarValue::Bool(true)))
}

pub(super) fn slice_constant_code(
    array: ArrayView<'_, Dict>,
    code: &Scalar,
    len: usize,
) -> VortexResult<Option<ArrayRef>> {
    let code = code.as_primitive();
    match code.as_opt::<usize>() {
        Some(Some(code)) => {
            let end = code.checked_add(1).ok_or_else(|| {
                vortex_err!(
                    "index {code} out of bounds from 0 to {}",
                    array.values().len()
                )
            })?;
            let values = array.values().slice(code..end)?;
            let codes = ConstantArray::new(Scalar::zero_value(array.codes().dtype()), len);
            Ok(Some(
                DictArray::new(codes.into_array(), values).into_array(),
            ))
        }
        Some(None) => Ok(Some(
            ConstantArray::new(Scalar::null(array.dtype().clone()), len).into_array(),
        )),
        None => vortex_bail!(
            "index {code} out of bounds from 0 to {}",
            array.values().len()
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::arrays::dict::compute::slice::ConstantArray;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::Scalar;
    use crate::session::ArraySession;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn slice_preserves_wide_codes_for_fixed_size_lists() -> VortexResult<()> {
        let mut ctx = VortexSession::empty()
            .with::<ArraySession>()
            .create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(0..1024u32).into_array(),
            512,
            Validity::NonNullable,
            2,
        )?;
        let codes = ConstantArray::new(Scalar::primitive(1u64, Nullable), 5);
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?;
        let sliced = dict.slice(1..3)?.optimize_ctx(&ctx)?;
        let selected = sliced.as_::<Dict>();
        assert_eq!(
            selected.codes().dtype(),
            &DType::Primitive(PType::U64, Nullable)
        );
        assert_eq!(selected.values().len(), 1);

        let expected = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter((512..1024u32).cycle().take(1024)).into_array(),
            512,
            Validity::AllValid,
            2,
        )?;
        assert_arrays_eq!(sliced, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn slice_constant_valid_code() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::new(
            ConstantArray::new(1u8, 5).into_array(),
            buffer![10i32, 20, 30].into_array(),
        );
        let sliced = dict.slice(1..4)?;
        let expected = PrimitiveArray::from_iter([20i32, 20, 20]).into_array();
        assert_arrays_eq!(sliced, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn slice_nullable_constant_valid_code() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::new(
            ConstantArray::new(Scalar::primitive(1u8, Nullable), 5).into_array(),
            buffer![10i32, 20, 30].into_array(),
        );
        let sliced = dict.slice(1..4)?;
        let expected = PrimitiveArray::from_option_iter([Some(20i32), Some(20), Some(20)]);
        assert_arrays_eq!(sliced, expected.into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn slice_constant_null_code() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::new(
            ConstantArray::new(Scalar::null(DType::Primitive(PType::U8, Nullable)), 5).into_array(),
            buffer![10i32, 20, 30].into_array(),
        );
        let sliced = dict.slice(1..4)?;
        let expected =
            PrimitiveArray::from_option_iter([Option::<i32>::None, None, None]).into_array();
        assert_arrays_eq!(sliced, expected, &mut ctx);
        Ok(())
    }
}
