// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::ToPrimitive;
use smallvec::SmallVec;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::WidenArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::ToI256;
use vortex_array::dtype::i256;
use vortex_array::match_each_decimal_value;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;
use crate::decimal::decimal_parts_always_fit_precision;
use crate::layout::DECIMAL_PART_BITS;
use crate::layout::INLINE_PARTS;
use crate::layout::MAX_DECIMAL_LOWER_PARTS;
use crate::layout::low_bit_mask_u64;
use crate::layout::part_ptype;
use crate::layout::ptype_bit_width;
use crate::layout::rotate_left_u64;
use crate::split::bits_to_pvalue;
use crate::split::extract_scalar_part;
use crate::split::part_pvalue;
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

        if let DType::Decimal(decimal_dtype, _) = *lhs.dtype() {
            let Some(rhs_decimal) = rhs_const.as_decimal_opt().and_then(|d| d.decimal_value())
            else {
                return Ok(None);
            };
            // Decline pushdown when valid rows could exceed `decimal_dtype`'s declared precision,
            // so canonical execution validates host precision consistently with `execute` and
            // `probe_scalar`.
            let stored_msp_ptype = WidenArray::to_stored_integer(lhs.first_part())
                .dtype()
                .as_ptype();
            if !decimal_parts_always_fit_precision(
                decimal_dtype,
                stored_msp_ptype,
                lhs.remaining_parts().len(),
            ) {
                return Ok(None);
            }
            let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
            return compare_decimal_constant(lhs, rhs_decimal, operator, nullability).map(Some);
        }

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

        // Only engage comparison pushdown when every part is inherently range-safe (full ptype
        // width or validated constant); otherwise fall back to canonical execution so malformed
        // part values cannot bypass the bit-width invariant.
        let layout = lhs.layout();
        let widths = layout.part_bit_widths();
        if !part_is_range_safe(lhs.first_part(), 0, widths[0])
            || lhs
                .remaining_parts()
                .iter()
                .enumerate()
                .any(|(idx, part)| !part_is_range_safe(part, idx + 1, widths[idx + 1]))
        {
            return Ok(None);
        }

        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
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

/// Compares a wide decimal split into signed `i64` MSP + `u64` lower parts against a constant.
///
/// The MSP is the signed high word and the lower parts are unsigned 64-bit words, so value order
/// is the lexicographic order of the parts.
fn compare_decimal_constant(
    lhs: ArrayView<'_, BitSplit>,
    rhs_decimal: DecimalValue,
    operator: CompareOperator,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    let remaining = lhs.remaining_parts();
    let constant = match_each_decimal_value!(rhs_decimal, |value| {
        value
            .to_i256()
            .vortex_expect("every DecimalValue fits in i256")
    });

    let split = match split_decimal_constant(constant, remaining.len()) {
        Ok(split) => split,
        Err(sign) => {
            let answer =
                ConstantArray::new(unconvertible_value(sign, operator, nullability), lhs.len());
            return with_validity(answer.into_array(), lhs.validity()?, nullability);
        }
    };

    let last = remaining.len() - 1;
    let mut answer = compare_part(&remaining[last], &Scalar::from(split.words[last]), operator)?;
    for rev_idx in (0..last).rev() {
        answer = combine_part(
            &remaining[rev_idx],
            &Scalar::from(split.words[rev_idx]),
            operator,
            answer,
        )?;
    }
    let msp_scalar = Scalar::primitive(split.msp, nullability);
    let answer = combine_part(lhs.first_part(), &msp_scalar, operator, answer)?;

    // Only slot 0 is nullable; restore validity after Kleene combination with non-nullable parts.
    with_validity(answer, lhs.validity()?, nullability)
}

#[derive(Clone, Copy)]
enum OverflowSign {
    Positive,
    Negative,
}

struct SplitDecimalConstant {
    msp: i64,
    words: SmallVec<[u64; MAX_DECIMAL_LOWER_PARTS]>,
}

fn split_decimal_constant(
    constant: i256,
    lower_parts: usize,
) -> Result<SplitDecimalConstant, OverflowSign> {
    let sign = if constant > i256::from(0i64) {
        OverflowSign::Positive
    } else {
        OverflowSign::Negative
    };
    let shifted = |bits: usize| constant >> i256::from(bits as i64);
    let part_bits = usize::from(DECIMAL_PART_BITS);

    let msp = shifted(part_bits * lower_parts).to_i64().ok_or(sign)?;
    let words = (0..lower_parts)
        .map(|index| {
            let (low, _) = shifted(part_bits * (lower_parts - 1 - index)).to_parts();
            u64::try_from(low & 0xFFFF_FFFF_FFFF_FFFF).vortex_expect("masked to 64 bits")
        })
        .collect();
    Ok(SplitDecimalConstant { msp, words })
}

fn unconvertible_value(
    sign: OverflowSign,
    operator: CompareOperator,
    nullability: Nullability,
) -> Scalar {
    match operator {
        CompareOperator::Eq => Scalar::bool(false, nullability),
        CompareOperator::NotEq => Scalar::bool(true, nullability),
        CompareOperator::Gt | CompareOperator::Gte => {
            Scalar::bool(matches!(sign, OverflowSign::Negative), nullability)
        }
        CompareOperator::Lt | CompareOperator::Lte => {
            Scalar::bool(matches!(sign, OverflowSign::Positive), nullability)
        }
    }
}

fn part_is_range_safe(part: &ArrayRef, part_idx: usize, width: u8) -> bool {
    if width == ptype_bit_width(part.dtype().as_ptype()) {
        return true;
    }
    if let Some(constant) = part.as_constant() {
        return constant.is_null()
            || extract_scalar_part(part_pvalue(constant), part_idx, width).is_ok();
    }
    false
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
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::i256;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::compare::CompareKernel;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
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
        let encoded = BitSplit::split(&baseline, 1, [8, 8, 16], &mut ctx)?;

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

    #[test]
    fn test_compare_wide_decimal_all_ops_and_overflow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(76, 2);
        let validity = Validity::from_iter([true, false, true, true, true]);
        // Only 1 lower part on i256, so constants beyond i128 exercise unconvertible overflow.
        let msp = PrimitiveArray::new(buffer![-1i64, 0, 0, 1, 1], validity.clone()).into_array();
        let lower = buffer![u64::MAX, 99, 5, 0, 1].into_array();
        let encoded = BitSplit::try_new_decimal(msp, vec![lower], dtype)?;
        let baseline = DecimalArray::new(
            Buffer::from(vec![
                i256::from_i128(-1),
                i256::ZERO,
                i256::from_i128(5),
                i256::from_i128(1i128 << 64),
                i256::from_i128((1i128 << 64) + 1),
            ]),
            dtype,
            validity,
            &mut ctx,
        );

        let pivots = [
            DecimalValue::I256(i256::from_parts(0, -(1i128 << 100))),
            DecimalValue::I256(i256::from_i128(-1)),
            DecimalValue::I256(i256::from_i128(5)),
            DecimalValue::I256(i256::from_i128(1i128 << 64)),
            DecimalValue::I256(i256::from_parts(0, 1i128 << 100)),
        ];
        for pivot in pivots {
            let rhs = ConstantArray::new(
                Scalar::decimal(pivot, dtype, Nullability::NonNullable),
                baseline.len(),
            )
            .into_array();
            for op in ALL_OPS {
                let actual =
                    <BitSplit as CompareKernel>::compare(encoded.as_view(), &rhs, op, &mut ctx)?
                        .expect("wide decimal compare must engage");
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

    /// Sub-byte/sub-word part widths (like `[4, 4]` on `u8`) decline `CompareKernel` pushdown so
    /// canonical execution catches out-of-width corruption consistently with `execute` and
    /// `scalar_at`.
    #[test]
    fn test_compare_rejects_out_of_width_sub_word_parts() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let malformed = BitSplit::try_new(
            DType::Primitive(PType::U8, Nullability::NonNullable),
            0,
            [4, 4],
            vec![buffer![0u8, 1].into_array(), buffer![16u8, 0].into_array()],
        )?;
        let rhs =
            ConstantArray::new(Scalar::primitive(0u8, Nullability::NonNullable), 2).into_array();

        for op in [CompareOperator::Eq, CompareOperator::Lt] {
            assert!(
                <BitSplit as CompareKernel>::compare(malformed.as_view(), &rhs, op, &mut ctx)?
                    .is_none()
            );
            let err = malformed
                .clone()
                .into_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?
                .execute::<BoolArray>(&mut ctx)
                .expect_err("malformed sub-word part must fail comparison via canonical fallback");
            assert!(err.to_string().contains("exceeding its 4-bit width"));
        }
        Ok(())
    }

    /// Out-of-precision wide decimal parts (e.g. `Decimal(19, 0)` with `2^64 > 10^19 - 1`) are
    /// rejected consistently across `execute`, `scalar_at`, `optimize`, and `compare`.
    #[test]
    fn test_decimal_out_of_precision_rejected_consistently() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(19, 0);
        let malformed = BitSplit::try_new_decimal(
            buffer![1i64, 0].into_array(),
            vec![buffer![0u64, 5].into_array()],
            dtype,
        )?;
        assert!(
            malformed
                .clone()
                .into_array()
                .execute::<DecimalArray>(&mut ctx)
                .is_err()
        );
        assert!(
            malformed
                .clone()
                .into_array()
                .execute_scalar(0, &mut ctx)
                .is_err()
        );

        let rhs = ConstantArray::new(
            Scalar::decimal(DecimalValue::I128(0), dtype, Nullability::NonNullable),
            2,
        )
        .into_array();
        assert!(
            <BitSplit as CompareKernel>::compare(
                malformed.as_view(),
                &rhs,
                CompareOperator::Eq,
                &mut ctx,
            )?
            .is_none()
        );
        assert!(
            malformed
                .into_array()
                .compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?
                .execute::<BoolArray>(&mut ctx)
                .is_err()
        );
        Ok(())
    }
}
