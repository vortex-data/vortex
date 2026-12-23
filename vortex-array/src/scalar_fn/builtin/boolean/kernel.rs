// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter::repeat_n;

use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::read_u64_le;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::BoolArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::ScalarFn;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::ExecuteParentKernel;
use crate::scalar::BoolScalar;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::operators::BooleanOperator;
use crate::validity::Validity;

/// Trait for encoding-specific boolean kernels that operate in encoded space.
///
/// Implementations receive the encoded array as the left operand. `rhs` may be any boolean array
/// encoding or a constant; implementations should return `Ok(None)` when they cannot handle that
/// operand without falling back to ordinary execution.
///
/// Vortex's boolean [`BooleanOperator::And`] and [`BooleanOperator::Or`] variants use Kleene semantics; there is
/// no separate two-valued boolean operator path to dispatch here. Consequently, they are not
/// strict: `false AND null` is `false`, and `true OR null` is `true`.
pub trait BooleanKernel: VTable {
    /// Execute `lhs <operator> rhs` using Kleene boolean semantics.
    fn boolean(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: BooleanOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;
}

/// Adaptor that bridges [`BooleanKernel`] implementations to [`ExecuteParentKernel`].
///
/// When a `ScalarFnArray(Boolean, And|Or)` wraps a child implementing [`BooleanKernel`], this
/// adaptor extracts the other operand and delegates to the encoding-specific kernel.
#[derive(Default, Debug)]
pub struct BooleanExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for BooleanExecuteAdaptor<V>
where
    V: BooleanKernel,
{
    type Parent = ExactScalarFn<Boolean>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, Boolean>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let op = *parent.options;

        let Some(scalar_fn_array) = parent.as_opt::<ScalarFn>() else {
            return Ok(None);
        };
        let other = match child_idx {
            0 => scalar_fn_array.get_child(1),
            1 => scalar_fn_array.get_child(0),
            _ => return Ok(None),
        };

        if let Some(result) = constant_boolean(array.array(), other, op)? {
            return Ok(Some(result));
        }

        V::boolean(array, other, op, ctx)
    }
}

/// Point-wise Kleene logical _and_ between two Boolean arrays.
#[deprecated(note = "Use `ArrayBuiltins::boolean` instead")]
pub fn and_kleene(lhs: &ArrayRef, rhs: &ArrayRef) -> VortexResult<ArrayRef> {
    lhs.clone().boolean(rhs.clone(), BooleanOperator::And)
}

/// Point-wise Kleene logical _or_ between two Boolean arrays.
#[deprecated(note = "Use `ArrayBuiltins::boolean` instead")]
pub fn or_kleene(lhs: &ArrayRef, rhs: &ArrayRef) -> VortexResult<ArrayRef> {
    lhs.clone().boolean(rhs.clone(), BooleanOperator::Or)
}

/// Execute a Kleene boolean operation between two arrays.
///
/// This is the entry point for boolean operations from the [`Boolean`] function.
/// Handles constants and canonical boolean arrays directly, otherwise falls back to Arrow.
pub(super) fn execute_boolean(
    lhs: ArrayRef,
    rhs: ArrayRef,
    op: BooleanOperator,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullable = boolean_nullability(&lhs, &rhs);

    if lhs.is_empty() {
        return Ok(Canonical::empty(&DType::Bool(nullable)).into_array());
    }

    if let Some(result) = constant_boolean(&lhs, &rhs, op)? {
        return Ok(result);
    }

    let lhs = lhs.execute::<BoolArray>(ctx)?;
    let lhs_validity = lhs.validity()?;

    if let Some(rhs) = rhs.as_opt::<Constant>() {
        let rhs = rhs
            .scalar()
            .as_bool_opt()
            .ok_or_else(|| vortex_err!("expected boolean scalar"))?;
        return kleene_boolean_buffer_scalar(
            lhs.into_bit_buffer(),
            lhs_validity,
            &rhs,
            op,
            nullable,
            ctx,
        );
    }

    if let Some(short_circuited) =
        try_short_circuit_boolean(&lhs, &lhs_validity, &rhs, op, nullable, ctx)?
    {
        return Ok(short_circuited);
    }

    let rhs = rhs.execute::<BoolArray>(ctx)?;
    let rhs_validity = rhs.validity()?;
    kleene_boolean_buffers(
        lhs.into_bit_buffer(),
        lhs_validity,
        rhs.into_bit_buffer(),
        rhs_validity,
        op,
        nullable,
        ctx,
    )
}

/// Minimum array length before filtering a lazy RHS under short-circuit boolean evaluation.
const SHORT_CIRCUIT_FILTER_MIN_LEN: usize = 256;

/// Short-circuits Kleene `Or` / `And` when `lhs` already decides all rows, or filters a lazy
/// `rhs` (`ScalarFn` / `Dict`) to only the undecided rows when `lhs` decides more than 25%.
fn try_short_circuit_boolean(
    lhs: &BoolArray,
    lhs_validity: &Validity,
    rhs: &ArrayRef,
    op: BooleanOperator,
    nullable: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let len = lhs.len();
    let lhs_bits = lhs.to_bit_buffer();
    let lhs_valid = lhs_validity.execute_mask(len, ctx)?;

    let decided_bits = match op {
        BooleanOperator::Or => match &lhs_valid {
            Mask::AllTrue(_) => lhs_bits,
            Mask::AllFalse(_) => return Ok(None),
            Mask::Values(v) => &lhs_bits & v.bit_buffer(),
        },
        BooleanOperator::And => match &lhs_valid {
            Mask::AllTrue(_) => !&lhs_bits,
            Mask::AllFalse(_) => return Ok(None),
            Mask::Values(v) => &(!&lhs_bits) & v.bit_buffer(),
        },
    };

    let decided_count = decided_bits.true_count();
    if decided_count == len {
        let val = matches!(op, BooleanOperator::Or);
        return Ok(Some(
            ConstantArray::new(Scalar::bool(val, nullable), len).into_array(),
        ));
    }

    if len < SHORT_CIRCUIT_FILTER_MIN_LEN
        || decided_count == 0
        || (len - decided_count).saturating_mul(4) >= len.saturating_mul(3)
        || !(rhs.is::<ScalarFn>() || rhs.is::<Dict>())
    {
        return Ok(None);
    }

    let rem_bits = !&decided_bits;
    let rem_mask = Mask::from_buffer(rem_bits);
    let rhs_sub = rhs.filter(rem_mask.clone())?.execute::<BoolArray>(ctx)?;
    let rhs_sub_valid = rhs_sub.validity()?.execute_mask(rhs_sub.len(), ctx)?;
    let rhs_sub_bits = rhs_sub.into_bit_buffer();

    let mut out_bits = match op {
        BooleanOperator::Or => {
            let mut buf = BitBufferMut::with_capacity(len);
            buf.append_buffer(&decided_bits);
            buf
        }
        BooleanOperator::And => BitBufferMut::new_unset(len),
    };
    let mut out_valid = nullable.is_nullable().then(|| BitBufferMut::new_set(len));

    let Mask::Values(rem_vals) = &rem_mask else {
        unreachable!("0 < decided_count < len guarantees Mask::Values");
    };

    match op {
        BooleanOperator::Or => {
            for (sub_i, orig_i) in rem_vals.indices().iter().copied().enumerate() {
                let r_valid = rhs_sub_valid.value(sub_i);
                let r_val = rhs_sub_bits.value(sub_i);
                if r_valid && r_val {
                    out_bits.set(orig_i);
                } else if !(lhs_valid.value(orig_i) && r_valid)
                    && let Some(valid) = out_valid.as_mut()
                {
                    valid.unset(orig_i);
                }
            }
        }
        BooleanOperator::And => {
            for (sub_i, orig_i) in rem_vals.indices().iter().copied().enumerate() {
                let r_valid = rhs_sub_valid.value(sub_i);
                let r_val = rhs_sub_bits.value(sub_i);
                if r_valid && !r_val {
                    // Already false and valid.
                } else if lhs_valid.value(orig_i) && r_valid {
                    out_bits.set(orig_i);
                } else if let Some(valid) = out_valid.as_mut() {
                    valid.unset(orig_i);
                }
            }
        }
    }

    let validity = match out_valid {
        Some(v) => Validity::from(v.freeze()),
        None => Validity::NonNullable,
    };
    Ok(Some(
        BoolArray::new(out_bits.freeze(), validity).into_array(),
    ))
}

/// Handles boolean operations where at least one operand is a constant array.
fn constant_boolean(
    lhs: &ArrayRef,
    rhs: &ArrayRef,
    op: BooleanOperator,
) -> VortexResult<Option<ArrayRef>> {
    let nullable = boolean_nullability(lhs, rhs);

    match (lhs.as_opt::<Constant>(), rhs.as_opt::<Constant>()) {
        (Some(lhs), Some(rhs)) => {
            let result = boolean_scalar_scalar(
                bool_scalar_value(lhs.scalar())?,
                bool_scalar_value(rhs.scalar())?,
                op,
            )?;

            Ok(Some(constant_bool_result(result, lhs.len(), nullable)))
        }
        (Some(lhs), None) => constant_array_boolean(lhs.scalar(), rhs, op, nullable),
        (None, Some(rhs)) => constant_array_boolean(rhs.scalar(), lhs, op, nullable),
        (None, None) => Ok(None),
    }
}

fn constant_array_boolean(
    constant: &Scalar,
    array: &ArrayRef,
    op: BooleanOperator,
    nullability: Nullability,
) -> VortexResult<Option<ArrayRef>> {
    match (op, bool_scalar_value(constant)?) {
        (BooleanOperator::And, Some(false)) => Ok(Some(constant_bool_result(
            Some(false),
            array.len(),
            nullability,
        ))),
        (BooleanOperator::And, Some(true)) => Ok(Some(cast_bool_nullability(array, nullability)?)),
        (BooleanOperator::Or, Some(true)) => Ok(Some(constant_bool_result(
            Some(true),
            array.len(),
            nullability,
        ))),
        (BooleanOperator::Or, Some(false)) => Ok(Some(cast_bool_nullability(array, nullability)?)),
        (BooleanOperator::And | BooleanOperator::Or, None) => Ok(None),
    }
}

pub(super) fn boolean_scalar_scalar(
    lhs: Option<bool>,
    rhs: Option<bool>,
    op: BooleanOperator,
) -> VortexResult<Option<bool>> {
    Ok(match op {
        BooleanOperator::And => match (lhs, rhs) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (None, _) | (_, None) => None,
            (Some(l), Some(r)) => Some(l & r),
        },
        BooleanOperator::Or => match (lhs, rhs) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (None, _) | (_, None) => None,
            (Some(l), Some(r)) => Some(l | r),
        },
    })
}

fn bool_scalar_value(scalar: &Scalar) -> VortexResult<Option<bool>> {
    Ok(scalar
        .as_bool_opt()
        .ok_or_else(|| vortex_err!("expected boolean scalar"))?
        .value())
}

/// Execute a Kleene boolean operation from boolean value bitmaps and validity values.
pub fn kleene_boolean_buffers(
    lhs_values: BitBuffer,
    lhs_validity: Validity,
    rhs_values: BitBuffer,
    rhs_validity: Validity,
    operator: BooleanOperator,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let len = lhs_values.len();
    debug_assert_eq!(rhs_values.len(), len);

    if lhs_validity.definitely_no_nulls() && rhs_validity.definitely_no_nulls() {
        let values = match operator {
            BooleanOperator::And => lhs_values & rhs_values,
            BooleanOperator::Or => lhs_values | rhs_values,
        };
        return Ok(BoolArray::try_new(values, Validity::from(nullability))?.into_array());
    }

    let lhs_valid = lhs_validity.execute_mask(len, ctx)?;
    let rhs_valid = rhs_validity.execute_mask(len, ctx)?;
    fused_boolean_buffers(
        len,
        &lhs_values,
        &lhs_valid,
        &rhs_values,
        &rhs_valid,
        operator,
        nullability,
        ctx.allocator(),
    )
}

/// Execute a Kleene boolean operation between boolean value bits and a scalar.
pub fn kleene_boolean_buffer_scalar(
    values: BitBuffer,
    validity: Validity,
    scalar: &BoolScalar<'_>,
    operator: BooleanOperator,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let scalar_value = scalar.value();
    let len = values.len();
    let result = match (operator, scalar_value) {
        (BooleanOperator::And, Some(false)) => {
            return Ok(constant_bool_result(Some(false), len, nullability));
        }
        (BooleanOperator::And, Some(true)) => {
            return Ok(
                BoolArray::try_new(values, validity.union_nullability(nullability))?.into_array(),
            );
        }
        (BooleanOperator::Or, Some(true)) => {
            return Ok(constant_bool_result(Some(true), len, nullability));
        }
        (BooleanOperator::Or, Some(false)) => {
            return Ok(
                BoolArray::try_new(values, validity.union_nullability(nullability))?.into_array(),
            );
        }
        (BooleanOperator::And, None) => {
            let valid = validity
                .execute_mask(len, ctx)?
                .bitand_not(&Mask::from_buffer(values));
            BoolArray::try_new(
                BitBuffer::new_unset_in(len, ctx.allocator().clone()),
                Validity::from_mask(valid, nullability),
            )?
        }
        (BooleanOperator::Or, None) => {
            let valid = validity.execute_mask(len, ctx)? & &Mask::from_buffer(values);
            BoolArray::try_new(
                BitBuffer::new_set_in(len, ctx.allocator().clone()),
                Validity::from_mask(valid, nullability),
            )?
        }
    };

    Ok(result.into_array())
}

#[expect(
    clippy::too_many_arguments,
    reason = "four buffers plus result options"
)]
fn fused_boolean_buffers(
    len: usize,
    lhs_values: &BitBuffer,
    lhs_validity: &Mask,
    rhs_values: &BitBuffer,
    rhs_validity: &Mask,
    operator: BooleanOperator,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    if let Some(result) = fused_boolean_buffers_aligned(
        len,
        lhs_values,
        lhs_validity,
        rhs_values,
        rhs_validity,
        operator,
        nullability,
        allocator,
    )? {
        return Ok(result);
    }

    let n_words = len.div_ceil(64);

    macro_rules! fuse {
        ($lhs_valid_words:expr, $rhs_valid_words:expr) => {
            fused_boolean_words(
                len,
                lhs_values.chunks().iter_padded(),
                rhs_values.chunks().iter_padded(),
                $lhs_valid_words,
                $rhs_valid_words,
                operator,
                nullability,
                allocator,
            )
        };
    }

    match (lhs_validity.bit_buffer(), rhs_validity.bit_buffer()) {
        (AllOr::All, AllOr::All) => {
            fuse!(repeat_n(u64::MAX, n_words), repeat_n(u64::MAX, n_words))
        }
        (AllOr::All, AllOr::None) => {
            fuse!(repeat_n(u64::MAX, n_words), repeat_n(0, n_words))
        }
        (AllOr::All, AllOr::Some(rhs_validity)) => fuse!(
            repeat_n(u64::MAX, n_words),
            rhs_validity.chunks().iter_padded()
        ),
        (AllOr::None, AllOr::All) => {
            fuse!(repeat_n(0, n_words), repeat_n(u64::MAX, n_words))
        }
        (AllOr::None, AllOr::None) => {
            fuse!(repeat_n(0, n_words), repeat_n(0, n_words))
        }
        (AllOr::None, AllOr::Some(rhs_validity)) => {
            fuse!(repeat_n(0, n_words), rhs_validity.chunks().iter_padded())
        }
        (AllOr::Some(lhs_validity), AllOr::All) => fuse!(
            lhs_validity.chunks().iter_padded(),
            repeat_n(u64::MAX, n_words)
        ),
        (AllOr::Some(lhs_validity), AllOr::None) => {
            fuse!(lhs_validity.chunks().iter_padded(), repeat_n(0, n_words))
        }
        (AllOr::Some(lhs_validity), AllOr::Some(rhs_validity)) => fuse!(
            lhs_validity.chunks().iter_padded(),
            rhs_validity.chunks().iter_padded()
        ),
    }
}

#[derive(Clone, Copy)]
enum WordSource<'a> {
    Fill(u64),
    Bytes(&'a [u8]),
}

impl WordSource<'_> {
    #[inline]
    fn word_at(self, byte_offset: usize, len: usize) -> u64 {
        match self {
            Self::Fill(word) => word,
            Self::Bytes(bytes) => read_u64_le(&bytes[byte_offset..byte_offset + len]),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "four buffers plus result options"
)]
fn fused_boolean_buffers_aligned(
    len: usize,
    lhs_values: &BitBuffer,
    lhs_validity: &Mask,
    rhs_values: &BitBuffer,
    rhs_validity: &Mask,
    operator: BooleanOperator,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<Option<ArrayRef>> {
    let Some(lhs_values) = word_source_from_bit_buffer(lhs_values) else {
        return Ok(None);
    };
    let Some(rhs_values) = word_source_from_bit_buffer(rhs_values) else {
        return Ok(None);
    };
    let Some(lhs_validity) = word_source_from_mask(lhs_validity) else {
        return Ok(None);
    };
    let Some(rhs_validity) = word_source_from_mask(rhs_validity) else {
        return Ok(None);
    };

    Ok(Some(fused_boolean_word_sources(
        len,
        lhs_values,
        rhs_values,
        lhs_validity,
        rhs_validity,
        operator,
        nullability,
        allocator,
    )?))
}

fn word_source_from_bit_buffer(buffer: &BitBuffer) -> Option<WordSource<'_>> {
    buffer.byte_aligned_bytes().map(WordSource::Bytes)
}

fn word_source_from_mask(mask: &Mask) -> Option<WordSource<'_>> {
    match mask.bit_buffer() {
        AllOr::All => Some(WordSource::Fill(u64::MAX)),
        AllOr::None => Some(WordSource::Fill(0)),
        AllOr::Some(buffer) => word_source_from_bit_buffer(buffer),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "four word sources plus result options"
)]
fn fused_boolean_word_sources(
    len: usize,
    lhs_words: WordSource<'_>,
    rhs_words: WordSource<'_>,
    lhs_valid_words: WordSource<'_>,
    rhs_valid_words: WordSource<'_>,
    operator: BooleanOperator,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    match operator {
        BooleanOperator::And => fused_boolean_and_word_sources(
            len,
            lhs_words,
            rhs_words,
            lhs_valid_words,
            rhs_valid_words,
            nullability,
            allocator,
        ),
        BooleanOperator::Or => fused_boolean_or_word_sources(
            len,
            lhs_words,
            rhs_words,
            lhs_valid_words,
            rhs_valid_words,
            nullability,
            allocator,
        ),
    }
}

fn fused_boolean_and_word_sources(
    len: usize,
    lhs_words: WordSource<'_>,
    rhs_words: WordSource<'_>,
    lhs_valid_words: WordSource<'_>,
    rhs_valid_words: WordSource<'_>,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    let n_bytes = len.div_ceil(8);
    let n_words = n_bytes.div_ceil(8);
    let full_bytes = n_bytes - n_bytes % 8;
    let mut values = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());
    let mut validity = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());

    for byte_offset in (0..full_bytes).step_by(8) {
        let lhs = lhs_words.word_at(byte_offset, 8);
        let rhs = rhs_words.word_at(byte_offset, 8);
        let lhs_valid = lhs_valid_words.word_at(byte_offset, 8);
        let rhs_valid = rhs_valid_words.word_at(byte_offset, 8);

        // SAFETY: both buffers were allocated with exactly `n_words` capacity, and this
        // loop plus the optional tail push emits at most `n_words` words.
        unsafe {
            values.push_unchecked(lhs & rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & !lhs) | (rhs_valid & !rhs));
        }
    }

    if full_bytes != n_bytes {
        let tail_len = n_bytes - full_bytes;
        let lhs = lhs_words.word_at(full_bytes, tail_len);
        let rhs = rhs_words.word_at(full_bytes, tail_len);
        let lhs_valid = lhs_valid_words.word_at(full_bytes, tail_len);
        let rhs_valid = rhs_valid_words.word_at(full_bytes, tail_len);

        // SAFETY: see the loop safety comment above.
        unsafe {
            values.push_unchecked(lhs & rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & !lhs) | (rhs_valid & !rhs));
        }
    }

    finish_fused_boolean_words(len, n_bytes, values, validity, nullability)
}

fn fused_boolean_or_word_sources(
    len: usize,
    lhs_words: WordSource<'_>,
    rhs_words: WordSource<'_>,
    lhs_valid_words: WordSource<'_>,
    rhs_valid_words: WordSource<'_>,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    let n_bytes = len.div_ceil(8);
    let n_words = n_bytes.div_ceil(8);
    let full_bytes = n_bytes - n_bytes % 8;
    let mut values = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());
    let mut validity = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());

    for byte_offset in (0..full_bytes).step_by(8) {
        let lhs = lhs_words.word_at(byte_offset, 8);
        let rhs = rhs_words.word_at(byte_offset, 8);
        let lhs_valid = lhs_valid_words.word_at(byte_offset, 8);
        let rhs_valid = rhs_valid_words.word_at(byte_offset, 8);

        // SAFETY: both buffers were allocated with exactly `n_words` capacity, and this
        // loop plus the optional tail push emits at most `n_words` words.
        unsafe {
            values.push_unchecked(lhs | rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & lhs) | (rhs_valid & rhs));
        }
    }

    if full_bytes != n_bytes {
        let tail_len = n_bytes - full_bytes;
        let lhs = lhs_words.word_at(full_bytes, tail_len);
        let rhs = rhs_words.word_at(full_bytes, tail_len);
        let lhs_valid = lhs_valid_words.word_at(full_bytes, tail_len);
        let rhs_valid = rhs_valid_words.word_at(full_bytes, tail_len);

        // SAFETY: see the loop safety comment above.
        unsafe {
            values.push_unchecked(lhs | rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & lhs) | (rhs_valid & rhs));
        }
    }

    finish_fused_boolean_words(len, n_bytes, values, validity, nullability)
}

fn finish_fused_boolean_words(
    len: usize,
    n_bytes: usize,
    values: BufferMut<u64>,
    validity: BufferMut<u64>,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    let mut values = values.into_byte_buffer();
    values.truncate(n_bytes);
    let mut validity = validity.into_byte_buffer();
    validity.truncate(n_bytes);
    Ok(BoolArray::try_new(
        BitBuffer::new(values.freeze(), len),
        Validity::from_mask(
            Mask::from_buffer(BitBuffer::new(validity.freeze(), len)),
            nullability,
        ),
    )?
    .into_array())
}

#[expect(
    clippy::too_many_arguments,
    reason = "four word iterators plus result options"
)]
fn fused_boolean_words<L, R, LV, RV>(
    len: usize,
    lhs_words: L,
    rhs_words: R,
    lhs_valid_words: LV,
    rhs_valid_words: RV,
    operator: BooleanOperator,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef>
where
    L: Iterator<Item = u64>,
    R: Iterator<Item = u64>,
    LV: Iterator<Item = u64>,
    RV: Iterator<Item = u64>,
{
    match operator {
        BooleanOperator::And => fused_boolean_and_words(
            len,
            lhs_words,
            rhs_words,
            lhs_valid_words,
            rhs_valid_words,
            nullability,
            allocator,
        ),
        BooleanOperator::Or => fused_boolean_or_words(
            len,
            lhs_words,
            rhs_words,
            lhs_valid_words,
            rhs_valid_words,
            nullability,
            allocator,
        ),
    }
}

fn fused_boolean_and_words<L, R, LV, RV>(
    len: usize,
    lhs_words: L,
    rhs_words: R,
    lhs_valid_words: LV,
    rhs_valid_words: RV,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef>
where
    L: Iterator<Item = u64>,
    R: Iterator<Item = u64>,
    LV: Iterator<Item = u64>,
    RV: Iterator<Item = u64>,
{
    let n_words = len.div_ceil(64);
    let mut values = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());
    let mut validity = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());

    for (((lhs, rhs), lhs_valid), rhs_valid) in lhs_words
        .zip(rhs_words)
        .zip(lhs_valid_words)
        .zip(rhs_valid_words)
        .take(n_words)
    {
        // SAFETY: both buffers were allocated with exactly `n_words` capacity, and this loop is
        // capped at `n_words`.
        unsafe {
            values.push_unchecked(lhs & rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & !lhs) | (rhs_valid & !rhs));
        }
    }

    finish_fused_boolean_words(len, len.div_ceil(8), values, validity, nullability)
}

fn fused_boolean_or_words<L, R, LV, RV>(
    len: usize,
    lhs_words: L,
    rhs_words: R,
    lhs_valid_words: LV,
    rhs_valid_words: RV,
    nullability: Nullability,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef>
where
    L: Iterator<Item = u64>,
    R: Iterator<Item = u64>,
    LV: Iterator<Item = u64>,
    RV: Iterator<Item = u64>,
{
    let n_words = len.div_ceil(64);
    let mut values = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());
    let mut validity = BufferMut::<u64>::with_capacity_in(n_words, allocator.clone());

    for (((lhs, rhs), lhs_valid), rhs_valid) in lhs_words
        .zip(rhs_words)
        .zip(lhs_valid_words)
        .zip(rhs_valid_words)
        .take(n_words)
    {
        // SAFETY: both buffers were allocated with exactly `n_words` capacity, and this loop is
        // capped at `n_words`.
        unsafe {
            values.push_unchecked(lhs | rhs);
            validity
                .push_unchecked((lhs_valid & rhs_valid) | (lhs_valid & lhs) | (rhs_valid & rhs));
        }
    }

    finish_fused_boolean_words(len, len.div_ceil(8), values, validity, nullability)
}

fn constant_bool_result(value: Option<bool>, len: usize, nullability: Nullability) -> ArrayRef {
    let scalar = value
        .map(|b| Scalar::bool(b, nullability))
        .unwrap_or_else(|| Scalar::null(DType::Bool(nullability)));

    ConstantArray::new(scalar, len).into_array()
}

fn cast_bool_nullability(array: &ArrayRef, nullability: Nullability) -> VortexResult<ArrayRef> {
    let dtype = DType::Bool(nullability);
    if array.dtype() == &dtype {
        Ok(array.clone())
    } else {
        array.cast(dtype)
    }
}

fn boolean_nullability(lhs: &ArrayRef, rhs: &ArrayRef) -> Nullability {
    lhs.dtype().nullability() | rhs.dtype().nullability()
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::execute_boolean;
    use super::kleene_boolean_buffer_scalar;
    use super::kleene_boolean_buffers;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::bool::BoolArrayExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_kleene_truth_table() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = BoolArray::from_iter([
            Some(true),
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(false),
            None,
            None,
            None,
        ])
        .into_array();
        let rhs = BoolArray::from_iter([
            Some(true),
            Some(false),
            None,
            Some(true),
            Some(false),
            None,
            Some(true),
            Some(false),
            None,
        ])
        .into_array();

        assert_arrays_eq!(
            lhs.boolean(rhs.clone(), BooleanOperator::And)?,
            BoolArray::from_iter([
                Some(true),
                Some(false),
                None,
                Some(false),
                Some(false),
                Some(false),
                None,
                Some(false),
                None,
            ]),
            &mut ctx
        );

        assert_arrays_eq!(
            lhs.boolean(rhs, BooleanOperator::Or)?,
            BoolArray::from_iter([
                Some(true),
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                None,
                Some(true),
                None,
                None,
            ]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_null_constant_kleene() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = BoolArray::from_iter([Some(false), Some(true), None]).into_array();
        let null = ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), lhs.len())
            .into_array();

        assert_arrays_eq!(
            lhs.boolean(null.clone(), BooleanOperator::And)?,
            BoolArray::from_iter([Some(false), None, None]),
            &mut ctx
        );
        assert_arrays_eq!(
            lhs.boolean(null, BooleanOperator::Or)?,
            BoolArray::from_iter([None, Some(true), None]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_buffer_reused() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let lhs = BoolArray::from_iter([true, true, false, false]);
        let lhs_ptr = lhs.to_bit_buffer().inner().as_ptr();
        let rhs = BoolArray::from_iter([true, false, true, false]).into_array();
        let and = execute_boolean(lhs.into_array(), rhs, BooleanOperator::And, &mut ctx)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_eq!(and.to_bit_buffer().inner().as_ptr(), lhs_ptr);
        assert_arrays_eq!(
            and,
            BoolArray::from_iter([true, false, false, false]),
            &mut ctx
        );

        let lhs = BoolArray::from_iter([true, true, false, false]);
        let _lhs_bits = lhs.to_bit_buffer();
        let rhs = BoolArray::from_iter([true, false, true, false]);
        let rhs_ptr = rhs.to_bit_buffer().inner().as_ptr();
        let or = execute_boolean(
            lhs.into_array(),
            rhs.into_array(),
            BooleanOperator::Or,
            &mut ctx,
        )?
        .execute::<BoolArray>(&mut ctx)?;
        assert_eq!(or.to_bit_buffer().inner().as_ptr(), rhs_ptr);
        assert_arrays_eq!(
            or,
            BoolArray::from_iter([true, true, true, false]),
            &mut ctx
        );

        Ok(())
    }

    #[rstest]
    #[case(
        BoolArray::from_iter([Some(true), Some(true), Some(false), Some(false)]).into_array(),
        BoolArray::from_iter([Some(true), Some(false), Some(true), Some(false)]).into_array(),
    )]
    #[case(
        BoolArray::from_iter([Some(true), Some(false), Some(true), Some(false)]).into_array(),
        BoolArray::from_iter([Some(true), Some(true), Some(false), Some(false)]).into_array(),
    )]
    fn test_or(#[case] lhs: ArrayRef, #[case] rhs: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let result = lhs.boolean(rhs, BooleanOperator::Or)?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([Some(true), Some(true), Some(true), Some(false)]),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case(
        BoolArray::from_iter([Some(true), Some(true), Some(false), Some(false)]).into_array(),
        BoolArray::from_iter([Some(true), Some(false), Some(true), Some(false)]).into_array(),
    )]
    #[case(
        BoolArray::from_iter([Some(true), Some(false), Some(true), Some(false)]).into_array(),
        BoolArray::from_iter([Some(true), Some(true), Some(false), Some(false)]).into_array(),
    )]
    fn test_and(#[case] lhs: ArrayRef, #[case] rhs: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let result = lhs.boolean(rhs, BooleanOperator::And)?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([Some(true), Some(false), Some(false), Some(false)]),
            &mut ctx
        );
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum MaskKind {
        /// Validity::Array whose bits are all true -> Mask::AllTrue at runtime without
        /// hitting the `definitely_no_nulls` fast path.
        AllTrue,
        AllFalse,
        Unaligned,
    }

    fn sliced_bit_buffer(offset: usize, bits: &[bool]) -> BitBuffer {
        let mut raw = vec![true; offset];
        raw.extend_from_slice(bits);
        raw.extend_from_slice(&[true, false, true]);
        BitBuffer::from_iter(raw).slice(offset..offset + bits.len())
    }

    fn build_validity(kind: MaskKind, bits: &[bool], offset: usize) -> (Validity, Vec<bool>) {
        match kind {
            MaskKind::AllTrue => {
                let all_true = vec![true; bits.len()];
                let arr =
                    BoolArray::new(sliced_bit_buffer(offset, &all_true), Validity::NonNullable);
                (Validity::Array(arr.into_array()), all_true)
            }
            MaskKind::AllFalse => (Validity::AllInvalid, vec![false; bits.len()]),
            MaskKind::Unaligned => {
                let arr = BoolArray::new(sliced_bit_buffer(offset, bits), Validity::NonNullable);
                (Validity::Array(arr.into_array()), bits.to_vec())
            }
        }
    }

    fn kleene_reference(
        lhs_vals: &[bool],
        lhs_valid: &[bool],
        rhs_vals: &[bool],
        rhs_valid: &[bool],
        operator: BooleanOperator,
    ) -> BoolArray {
        let out = (0..lhs_vals.len()).map(|i| {
            let l = lhs_valid[i].then_some(lhs_vals[i]);
            let r = rhs_valid[i].then_some(rhs_vals[i]);
            match operator {
                BooleanOperator::And => match (l, r) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                BooleanOperator::Or => match (l, r) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
            }
        });
        BoolArray::from_iter(out)
    }

    #[rstest]
    fn test_fused_boolean_words_unaligned_all_validity_combinations(
        #[values(BooleanOperator::And, BooleanOperator::Or)] operator: BooleanOperator,
        #[values(MaskKind::AllTrue, MaskKind::AllFalse, MaskKind::Unaligned)] lhs_kind: MaskKind,
        #[values(MaskKind::AllTrue, MaskKind::AllFalse, MaskKind::Unaligned)] rhs_kind: MaskKind,
        #[values(9, 135)] len: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs_bits: Vec<bool> = (0..len).map(|i| i % 2 == 0 || i % 7 == 0).collect();
        let rhs_bits: Vec<bool> = (0..len).map(|i| i % 3 == 0 || i % 5 == 1).collect();
        let lhs_val_bits: Vec<bool> = (0..len).map(|i| i % 4 != 1).collect();
        let rhs_val_bits: Vec<bool> = (0..len).map(|i| i % 6 != 2).collect();

        // Use distinct non-byte-aligned bit offsets so `fused_boolean_buffers_aligned`
        // returns `None` and falls through to `fused_boolean_words`.
        let lhs_values = sliced_bit_buffer(1, &lhs_bits);
        let rhs_values = sliced_bit_buffer(5, &rhs_bits);
        let (lhs_validity, lhs_valid) = build_validity(lhs_kind, &lhs_val_bits, 3);
        let (rhs_validity, rhs_valid) = build_validity(rhs_kind, &rhs_val_bits, 7);

        assert_ne!(lhs_values.offset() % 8, 0);
        assert_ne!(rhs_values.offset() % 8, 0);

        let actual = kleene_boolean_buffers(
            lhs_values,
            lhs_validity,
            rhs_values,
            rhs_validity,
            operator,
            Nullability::Nullable,
            &mut ctx,
        )?;
        let expected = kleene_reference(&lhs_bits, &lhs_valid, &rhs_bits, &rhs_valid, operator);
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case(BooleanOperator::And)]
    #[case(BooleanOperator::Or)]
    fn test_kleene_boolean_buffer_null_scalar_unaligned(
        #[case] operator: BooleanOperator,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 73;
        let lhs_bits: Vec<bool> = (0..len).map(|i| i % 3 != 0).collect();
        let lhs_valid: Vec<bool> = (0..len).map(|i| i % 5 != 0).collect();

        let values = sliced_bit_buffer(3, &lhs_bits);
        let validity = Validity::Array(
            BoolArray::new(sliced_bit_buffer(5, &lhs_valid), Validity::NonNullable).into_array(),
        );
        let scalar = Scalar::null(DType::Bool(Nullability::Nullable));

        let actual = kleene_boolean_buffer_scalar(
            values,
            validity,
            &scalar.as_bool(),
            operator,
            Nullability::Nullable,
            &mut ctx,
        )?;
        let rhs_bits = vec![false; len];
        let rhs_valid = vec![false; len];
        let expected = kleene_reference(&lhs_bits, &lhs_valid, &rhs_bits, &rhs_valid, operator);
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }
}
