// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeReduceAdaptor;
use vortex_array::arrays::filter::FilterReduceAdaptor;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::dtype::DType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::optimizer::rules::ArrayReduceRule;
use vortex_array::optimizer::rules::ReduceRuleSet;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::mask::MaskReduceAdaptor;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;
use crate::decimal::assemble_decimal_scalar;
use crate::decimal::decimal_lower_u64;
use crate::decimal::decimal_msp_i64;
use crate::layout::MAX_DECIMAL_LOWER_PARTS;
use crate::layout::ptype_bit_width;
use crate::layout::rotate_right_u64;
use crate::split::bits_to_pvalue;
use crate::split::extract_scalar_part;
use crate::split::part_pvalue;

pub(crate) const RULES: ReduceRuleSet<BitSplit> = ReduceRuleSet::new(&[&BitSplitConstantRule]);

/// Folds a [`BitSplit`] whose parts are constants (or whose `first_part` is a null constant)
/// directly into a [`ConstantArray`] without allocating part buffers.
#[derive(Debug)]
struct BitSplitConstantRule;

impl ArrayReduceRule<BitSplit> for BitSplitConstantRule {
    fn reduce(&self, array: ArrayView<'_, BitSplit>) -> VortexResult<Option<ArrayRef>> {
        if array.is_empty() {
            return Ok(None);
        }

        let Some(first_const) = array.first_part().as_opt::<Constant>() else {
            return Ok(None);
        };
        if first_const.scalar().is_null() {
            return Ok(Some(
                ConstantArray::new(Scalar::null(array.dtype().clone()), array.len()).into_array(),
            ));
        }

        let remaining = array.remaining_parts();
        if !remaining.iter().all(|part| part.is::<Constant>()) {
            return Ok(None);
        }

        if let DType::Decimal(decimal_dtype, nullability) = *array.dtype() {
            let msp = decimal_msp_i64(first_const.scalar());
            let mut lower = [0u64; MAX_DECIMAL_LOWER_PARTS];
            for (word, part) in lower.iter_mut().zip(remaining.iter()) {
                *word = decimal_lower_u64(part.as_::<Constant>().scalar());
            }
            // Defer out-of-precision constants to execution rather than erroring inside the
            // optimizer.
            let Ok(scalar) =
                assemble_decimal_scalar(msp, &lower[..remaining.len()], decimal_dtype, nullability)
            else {
                return Ok(None);
            };
            return Ok(Some(ConstantArray::new(scalar, array.len()).into_array()));
        }

        let layout = array.layout();
        let widths = layout.part_bit_widths();
        let shifts = layout.shifts();
        let ptype = array.dtype().as_ptype();

        // Defer out-of-range constant parts to execution rather than erroring inside the optimizer.
        let Ok(first_bits) = extract_scalar_part(part_pvalue(first_const.scalar()), 0, widths[0])
        else {
            return Ok(None);
        };
        let mut rotated = first_bits << shifts[0];

        for (idx, part) in remaining.iter().enumerate() {
            let part_const = part.as_::<Constant>();
            let Ok(bits) =
                extract_scalar_part(part_pvalue(part_const.scalar()), idx + 1, widths[idx + 1])
            else {
                return Ok(None);
            };
            rotated |= bits << shifts[idx + 1];
        }

        let raw = rotate_right_u64(rotated, layout.rotate_left(), ptype_bit_width(ptype));
        let scalar = Scalar::primitive_value(
            bits_to_pvalue(raw, ptype),
            ptype,
            array.dtype().nullability(),
        );
        Ok(Some(ConstantArray::new(scalar, array.len()).into_array()))
    }
}

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, BitSplit, const { &CastReduceAdaptor(BitSplit) });
    kernels.register_reduce_parent_rule(Filter, BitSplit, const { &FilterReduceAdaptor(BitSplit) });
    kernels.register_reduce_parent_rule(MaskFn, BitSplit, const { &MaskReduceAdaptor(BitSplit) });
    kernels.register_reduce_parent_rule(Slice, BitSplit, const { &SliceReduceAdaptor(BitSplit) });
    kernels.register_reduce_parent_rule(Dict, BitSplit, const { &TakeReduceAdaptor(BitSplit) });
    kernels.register_execute_parent_kernel(Dict.id(), BitSplit, TakeReduceAdaptor(BitSplit));
}
