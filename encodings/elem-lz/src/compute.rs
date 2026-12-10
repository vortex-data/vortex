// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `SliceReduce` and homomorphic `CompareKernel` predicate pushdown for [`ElemLZ`].

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;

use crate::array::ElemLZ;
use crate::array::ElemLZArraySlotsExt;
use crate::codec::replay_elem_lz_bits;

impl SliceReduce for ElemLZ {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = Self::validity(array)?.slice(range.clone())?;
        let data = array.data().slice(array.len(), range.clone())?;
        Ok(Some(
            Self::try_new(
                array.dtype().clone(),
                range.len(),
                data,
                array.literals().clone(),
                validity,
            )?
            .into_array(),
        ))
    }
}

impl CompareKernel for ElemLZ {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !lhs.data().is_on_host() {
            return Ok(None);
        }
        let Some(const_scalar) = rhs.as_constant() else {
            return Ok(None);
        };

        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        let validity = Self::validity(lhs)?.union_nullability(nullability);

        // Push comparison down to the `literals` child (which may be `PivcoArray`,
        // `PivcoBytesArray`, `FoRArray`, `BitPackedArray`, etc.).
        let literals = lhs.literals();
        let lit_rhs = ConstantArray::new(const_scalar.clone(), literals.len()).into_array();
        let lit_cmp = literals.compare(lit_rhs, operator, CompareMode::TOTAL_ORDER)?;

        // Fast short-circuit if the child comparison already evaluated to a constant.
        if let Some(const_bool) = lit_cmp.as_constant()
            && let Some(val) = const_bool.as_bool().value()
        {
            return constant_bool_preserving_validity(lhs.len(), validity, val, nullability)
                .map(Some);
        }

        let lit_bits = lit_cmp.execute::<BoolArray>(ctx)?.into_bit_buffer();
        let true_count = lit_bits.true_count();
        if true_count == 0 || true_count == lit_bits.len() {
            // Every output element is copied from some literal, so all-false / all-true on
            // `literals` implies all-false / all-true on the full array with ZERO LZ replay.
            return constant_bool_preserving_validity(
                lhs.len(),
                validity,
                true_count != 0,
                nullability,
            )
            .map(Some);
        }

        // Homomorphically replay LZ77 sequences directly onto the 0/1 boolean bitmap.
        let host = lhs.data().host_sequences()?;
        let seqs = host.as_view();
        let out_bits = replay_elem_lz_bits(&lit_bits, &seqs, lhs.data().offset(), lhs.len())?;
        Ok(Some(BoolArray::new(out_bits, validity).into_array()))
    }
}

fn constant_bool_preserving_validity(
    len: usize,
    validity: Validity,
    value: bool,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    Ok(match validity {
        Validity::NonNullable | Validity::AllValid => {
            ConstantArray::new(Scalar::bool(value, nullability), len).into_array()
        }
        Validity::AllInvalid => {
            ConstantArray::new(Scalar::null(DType::Bool(nullability)), len).into_array()
        }
        validity @ Validity::Array(_) => {
            BoolArray::new(BitBuffer::full(value, len), validity).into_array()
        }
    })
}
