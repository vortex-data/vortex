// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use smallvec::SmallVec;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;
use crate::layout::INLINE_PARTS;
use crate::layout::low_bit_mask_u64;
use crate::layout::part_ptype;
use crate::layout::ptype_bit_width;
use crate::layout::rotate_left_u64;
use crate::split::bits_to_pvalue;
use crate::split::pvalue_to_bits;

impl CompareKernel for BitSplit {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(rhs_const) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(rhs_pvalue) = rhs_const.as_primitive_opt().and_then(|p| p.pvalue()) else {
            return Ok(None);
        };

        let ptype = lhs.dtype().as_ptype();
        let is_eq = matches!(operator, CompareOperator::Eq | CompareOperator::NotEq);
        let is_unrotated_unsigned_ord = !is_eq && lhs.rotate_left() == 0 && ptype.is_unsigned_int();
        if !is_eq && !is_unrotated_unsigned_ord {
            return Ok(None);
        }

        // Delegate NaN constants to canonical compare so NaN payload total-order semantics stay
        // consistent with PrimitiveArray.
        if is_float_nan(rhs_pvalue) {
            return Ok(None);
        }

        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        let layout = lhs.layout();
        let rotated = rotate_left_u64(
            pvalue_to_bits(rhs_pvalue),
            layout.rotate_left(),
            ptype_bit_width(ptype),
        );

        let mut rhs_parts = SmallVec::<[Scalar; INLINE_PARTS]>::with_capacity(layout.part_count());
        for (idx, (&width, &shift)) in layout
            .part_bit_widths()
            .iter()
            .zip(layout.shifts())
            .enumerate()
        {
            let part_bits = (rotated >> shift) & low_bit_mask_u64(width);
            let child_ptype = part_ptype(width)?;
            let child_nullability = if idx == 0 {
                nullability
            } else {
                Nullability::NonNullable
            };
            rhs_parts.push(Scalar::primitive_value(
                bits_to_pvalue(part_bits, child_ptype),
                child_ptype,
                child_nullability,
            ));
        }

        let remaining = lhs.remaining_parts();
        let last_idx = remaining.len() - 1;
        let mut answer = compare_part(&remaining[last_idx], &rhs_parts[last_idx + 1], operator)?;

        for rev_idx in (0..last_idx).rev() {
            answer = combine_part(
                &remaining[rev_idx],
                &rhs_parts[rev_idx + 1],
                operator,
                answer,
            )?;
        }

        let answer = combine_part(lhs.first_part(), &rhs_parts[0], operator, answer)?;
        with_validity(answer, lhs.validity()?, nullability).map(Some)
    }
}

fn is_float_nan(value: PValue) -> bool {
    match value {
        PValue::F16(v) => v.is_nan(),
        PValue::F32(v) => v.is_nan(),
        PValue::F64(v) => v.is_nan(),
        _ => false,
    }
}

fn compare_part(
    part: &ArrayRef,
    constant: &Scalar,
    operator: CompareOperator,
) -> VortexResult<ArrayRef> {
    part.compare(
        ConstantArray::new(constant.clone(), part.len()).into_array(),
        operator,
        CompareMode::TOTAL_ORDER,
    )
}

fn combine_part(
    part: &ArrayRef,
    constant: &Scalar,
    operator: CompareOperator,
    rest: ArrayRef,
) -> VortexResult<ArrayRef> {
    match operator {
        CompareOperator::Eq => {
            compare_part(part, constant, CompareOperator::Eq)?.boolean(rest, BooleanOperator::And)
        }
        CompareOperator::NotEq => {
            compare_part(part, constant, CompareOperator::NotEq)?.boolean(rest, BooleanOperator::Or)
        }
        CompareOperator::Lt | CompareOperator::Lte => {
            let lt = compare_part(part, constant, CompareOperator::Lt)?;
            let eq_and_rest = compare_part(part, constant, CompareOperator::Eq)?
                .boolean(rest, BooleanOperator::And)?;
            lt.boolean(eq_and_rest, BooleanOperator::Or)
        }
        CompareOperator::Gt | CompareOperator::Gte => {
            let gt = compare_part(part, constant, CompareOperator::Gt)?;
            let eq_and_rest = compare_part(part, constant, CompareOperator::Eq)?
                .boolean(rest, BooleanOperator::And)?;
            gt.boolean(eq_and_rest, BooleanOperator::Or)
        }
    }
}

fn with_validity(
    answer: ArrayRef,
    validity: Validity,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    Ok(match validity.union_nullability(nullability) {
        Validity::NonNullable | Validity::AllValid => answer,
        Validity::AllInvalid => ConstantArray::new(
            Scalar::null(DType::Bool(Nullability::Nullable)),
            answer.len(),
        )
        .into_array(),
        Validity::Array(validity) => answer.mask(validity)?,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::compare::CompareKernel;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BitSplit;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    const ALL_OPS: [CompareOperator; 6] = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];

    #[test]
    fn test_compare_unsigned_unrotated_all_ops() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let baseline = PrimitiveArray::from_option_iter([
            Some(0u32),
            None,
            Some(0x0001_0000),
            Some(0x0001_0001),
            Some(u32::MAX),
        ]);
        let encoded = BitSplit::split_bytes(&baseline, &mut ctx)?;

        for pivot in [0u32, 1, 0x0001_0000, 0x0001_0001, u32::MAX] {
            let rhs = ConstantArray::new(
                Scalar::primitive(pivot, Nullability::NonNullable),
                baseline.len(),
            )
            .into_array();
            for op in ALL_OPS {
                let actual =
                    <BitSplit as CompareKernel>::compare(encoded.as_view(), &rhs, op, &mut ctx)?
                        .expect("unrotated unsigned compare must engage");
                let expected = baseline.clone().into_array().compare(
                    rhs.clone(),
                    op,
                    CompareMode::TOTAL_ORDER,
                )?;
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
        }
        Ok(())
    }

    #[test]
    fn test_compare_rotated_float_eq_and_fallback() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let baseline = PrimitiveArray::from_option_iter([
            Some(-0.0f32),
            Some(0.0f32),
            Some(1.5f32),
            None,
            Some(f32::NAN),
            Some(f32::INFINITY),
        ]);
        let encoded = BitSplit::split_float_exponent(&baseline, &mut ctx)?;

        for pivot in [-0.0f32, 0.0f32, 1.5f32, f32::INFINITY] {
            let rhs = ConstantArray::new(
                Scalar::primitive(pivot, Nullability::NonNullable),
                baseline.len(),
            )
            .into_array();
            for op in [CompareOperator::Eq, CompareOperator::NotEq] {
                let actual =
                    <BitSplit as CompareKernel>::compare(encoded.as_view(), &rhs, op, &mut ctx)?
                        .expect("non-NaN float equality must engage");
                let expected = baseline.clone().into_array().compare(
                    rhs.clone(),
                    op,
                    CompareMode::TOTAL_ORDER,
                )?;
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
            // Ordering on rotated floats must fall back rather than compare raw bit slices.
            assert!(
                <BitSplit as CompareKernel>::compare(
                    encoded.as_view(),
                    &rhs,
                    CompareOperator::Lt,
                    &mut ctx,
                )?
                .is_none()
            );
        }

        // NaN RHS must fall back.
        let nan_rhs = ConstantArray::new(
            Scalar::primitive(f32::NAN, Nullability::NonNullable),
            baseline.len(),
        )
        .into_array();
        assert!(
            <BitSplit as CompareKernel>::compare(
                encoded.as_view(),
                &nan_rhs,
                CompareOperator::Eq,
                &mut ctx,
            )?
            .is_none()
        );
        Ok(())
    }
}
