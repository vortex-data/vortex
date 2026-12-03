// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Native comparison of fixed-size binary arrays over canonical [`FixedSizeBinaryArray`]s.
//!
//! Values are compared in unsigned lexicographic byte order, matching [`BinaryScalar`] ordering.
//! Zero-width values are all empty and therefore always compare equal on valid rows.
//!
//! [`BinaryScalar`]: crate::scalar::BinaryScalar

use std::cmp::Ordering;

use vortex_buffer::BitBuffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::BoolArray;
use crate::arrays::Constant;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::compare::compare_validity;
use crate::scalar_fn::builtin::compare::ordering_predicate;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::validity::Validity;

enum FixedSizeBinaryOperand {
    Array {
        values: ByteBuffer,
        byte_width: usize,
        validity: Validity,
    },
    Constant {
        value: ByteBuffer,
        validity: Validity,
    },
}

impl FixedSizeBinaryOperand {
    fn try_new(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        if let Some(constant) = array.as_opt::<Constant>() {
            let value = constant_bytes(constant.scalar())?;
            let validity = if constant.scalar().dtype().is_nullable() {
                Validity::AllValid
            } else {
                Validity::NonNullable
            };

            return Ok(Self::Constant { value, validity });
        }

        let array = array.clone().execute::<FixedSizeBinaryArray>(ctx)?;
        let byte_width = array.byte_width() as usize;
        let validity = FixedSizeBinaryArrayExt::validity(&array);
        let values = array.values();

        Ok(Self::Array {
            values,
            byte_width,
            validity,
        })
    }

    fn byte_width(&self) -> usize {
        match self {
            Self::Array { byte_width, .. } => *byte_width,
            Self::Constant { value, .. } => value.len(),
        }
    }

    fn validity(&self) -> Validity {
        match self {
            Self::Array { validity, .. } | Self::Constant { validity, .. } => validity.clone(),
        }
    }
}

fn constant_bytes(scalar: &Scalar) -> VortexResult<ByteBuffer> {
    let value = match scalar.dtype() {
        DType::FixedSizeBinary(..) => scalar.as_binary().value().cloned(),
        _ => vortex_bail!("expected fixed-size binary scalar, got {}", scalar.dtype()),
    };

    value.ok_or_else(|| vortex_err!("null constant handled by execute_compare"))
}

/// Compares two fixed-size binary arrays in unsigned lexicographic byte order.
pub(super) fn compare_fixed_size_binary(
    lhs: &ArrayRef,
    rhs: &ArrayRef,
    op: CompareOperator,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let len = lhs.len();
    let lhs = FixedSizeBinaryOperand::try_new(lhs, ctx)?;
    let rhs = FixedSizeBinaryOperand::try_new(rhs, ctx)?;
    let validity = compare_validity(lhs.validity(), rhs.validity(), nullability)?;
    let byte_width = lhs.byte_width();

    // Every zero-width value is empty, so all valid rows compare equal.
    if byte_width == 0 {
        let result = ordering_predicate(op)(Ordering::Equal);
        let bits = BitBuffer::full_in(result, len, ctx.allocator().clone());

        return Ok(BoolArray::try_new(bits, validity)?.into_array());
    }

    let bits = match (&lhs, &rhs) {
        (
            FixedSizeBinaryOperand::Array { values: lhs, .. },
            FixedSizeBinaryOperand::Array { values: rhs, .. },
        ) => compare_slices(
            lhs.as_slice(),
            rhs.as_slice(),
            len,
            byte_width,
            op,
            ctx.allocator(),
        ),
        (
            FixedSizeBinaryOperand::Array { values, .. },
            FixedSizeBinaryOperand::Constant { value, .. },
        ) => compare_slices_constant(
            values.as_slice(),
            value.as_slice(),
            len,
            byte_width,
            op,
            ctx.allocator(),
        ),
        (
            FixedSizeBinaryOperand::Constant { value, .. },
            FixedSizeBinaryOperand::Array { values, .. },
        ) => compare_slices_constant(
            values.as_slice(),
            value.as_slice(),
            len,
            byte_width,
            op.swap(),
            ctx.allocator(),
        ),
        (
            FixedSizeBinaryOperand::Constant { value: lhs, .. },
            FixedSizeBinaryOperand::Constant { value: rhs, .. },
        ) => {
            // Unreachable through `execute_compare`, which folds constant-constant comparisons.
            let result = ordering_predicate(op)(lhs.as_slice().cmp(rhs.as_slice()));
            BitBuffer::full_in(result, len, ctx.allocator().clone())
        }
    };

    Ok(BoolArray::try_new(bits, validity)?.into_array())
}

fn compare_slices(
    lhs: &[u8],
    rhs: &[u8],
    len: usize,
    byte_width: usize,
    op: CompareOperator,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    assert_eq!(
        lhs.len(),
        len * byte_width,
        "lhs fixed-size binary buffer must hold `len * byte_width` bytes"
    );
    assert_eq!(
        rhs.len(),
        len * byte_width,
        "rhs fixed-size binary buffer must hold `len * byte_width` bytes"
    );

    // Dispatch the operator outside the row loop so each predicate inlines into its own loop.
    match op {
        CompareOperator::Eq => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l == r, allocator)
        }
        CompareOperator::NotEq => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l != r, allocator)
        }
        CompareOperator::Gt => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l > r, allocator)
        }
        CompareOperator::Gte => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l >= r, allocator)
        }
        CompareOperator::Lt => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l < r, allocator)
        }
        CompareOperator::Lte => {
            collect_slice_bits(lhs, rhs, len, byte_width, |l, r| l <= r, allocator)
        }
    }
}

fn collect_slice_bits(
    lhs: &[u8],
    rhs: &[u8],
    len: usize,
    byte_width: usize,
    predicate: impl Fn(&[u8], &[u8]) -> bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    BitBuffer::collect_bool_in(
        len,
        |row| {
            let start = row * byte_width;
            let end = start + byte_width;
            predicate(&lhs[start..end], &rhs[start..end])
        },
        allocator.clone(),
    )
}

fn compare_slices_constant(
    lhs: &[u8],
    constant: &[u8],
    len: usize,
    byte_width: usize,
    op: CompareOperator,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    assert_eq!(
        lhs.len(),
        len * byte_width,
        "lhs fixed-size binary buffer must hold `len * byte_width` bytes"
    );
    assert_eq!(
        constant.len(),
        byte_width,
        "fixed-size binary constant must hold `byte_width` bytes"
    );

    match op {
        CompareOperator::Eq => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l == r, allocator)
        }
        CompareOperator::NotEq => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l != r, allocator)
        }
        CompareOperator::Gt => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l > r, allocator)
        }
        CompareOperator::Gte => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l >= r, allocator)
        }
        CompareOperator::Lt => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l < r, allocator)
        }
        CompareOperator::Lte => {
            collect_constant_slice_bits(lhs, constant, len, byte_width, |l, r| l <= r, allocator)
        }
    }
}

fn collect_constant_slice_bits(
    lhs: &[u8],
    constant: &[u8],
    len: usize,
    byte_width: usize,
    predicate: impl Fn(&[u8], &[u8]) -> bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    BitBuffer::collect_bool_in(
        len,
        |row| {
            let start = row * byte_width;
            predicate(&lhs[start..start + byte_width], constant)
        },
        allocator.clone(),
    )
}
