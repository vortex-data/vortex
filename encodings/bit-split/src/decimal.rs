// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Wide decimal assembly and scalar reconstruction for [`BitSplit`](crate::BitSplit).
//!
//! A wide decimal (`i128` or `i256`) splits on 64-bit boundaries into a signed most significant
//! part (`i64`, optionally backed by a narrower signed integer wrapped in [`WidenArray`]) and one
//! to three non-nullable `u64` lower parts ordered most significant first. Reassembly
//! sign-extends the signed MSP to the decimal's canonical width and shifts in each `u64` lower
//! part.

use std::ops::BitOr;
use std::ops::Shl;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::i256;
use vortex_array::match_each_signed_integer_ptype;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;

use crate::layout::DECIMAL_PART_BITS;
use crate::layout::MAX_DECIMAL_LOWER_PARTS;

/// A validated lower `u64` decimal part in columnar (`Constant` or `Primitive`) form.
enum LowerPart {
    Constant(u64),
    Primitive(PrimitiveArray),
}

impl LowerPart {
    fn from_columnar(part: &ArrayRef, part_idx: usize) -> VortexResult<Self> {
        if let Some(constant) = part.as_constant() {
            let word = constant.as_primitive().as_::<u64>().ok_or_else(|| {
                vortex_error::vortex_err!(
                    "bit_split decimal part {part_idx} constant must be non-null u64"
                )
            })?;
            return Ok(Self::Constant(word));
        }
        Ok(Self::Primitive(part.clone().downcast::<Primitive>()))
    }

    #[inline]
    fn get(&self, idx: usize) -> u64 {
        match self {
            Self::Constant(word) => *word,
            Self::Primitive(prim) => prim.as_slice::<u64>()[idx],
        }
    }
}

/// Reassemble a wide decimal [`BitSplit`](crate::BitSplit) array from its signed `first_part`
/// (preserving narrow [`WidenArray`] storage without an intermediate widening copy) and one to
/// three columnar `u64` lower parts.
pub(crate) fn assemble_decimal<'a>(
    first_part: &ArrayRef,
    remaining_parts: impl ExactSizeIterator<Item = &'a ArrayRef>,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<DecimalArray> {
    let msp = WidenArray::to_stored_integer(first_part).execute::<PrimitiveArray>(ctx)?;
    let validity = msp.validity()?;

    let mut lower_parts = Vec::with_capacity(remaining_parts.len());
    for (idx, part) in remaining_parts.enumerate() {
        lower_parts.push(LowerPart::from_columnar(part, idx + 1)?);
    }

    let values = match_each_signed_integer_ptype!(msp.ptype(), |Msp| {
        assemble_canonical_buffer(msp.as_slice::<Msp>(), &lower_parts, decimal_dtype)
    });

    DecimalArray::try_new_handle_from_trusted_values(
        values,
        decimal_dtype.canonical_values_type(),
        decimal_dtype,
        validity,
    )
}

fn assemble_canonical_buffer<Msp>(
    msp: &[Msp],
    lower_parts: &[LowerPart],
    decimal_dtype: DecimalDType,
) -> BufferHandle
where
    Msp: NativePType + Into<i64>,
{
    let canonical_type = decimal_dtype.canonical_values_type();
    let values = match lower_parts {
        [first] => {
            if canonical_type == DecimalType::I256 {
                assemble_one::<i256, Msp>(msp, first).into_byte_buffer()
            } else {
                assemble_one::<i128, Msp>(msp, first).into_byte_buffer()
            }
        }
        [first, second] => assemble_two::<i256, Msp>(msp, first, second).into_byte_buffer(),
        [first, second, third] => {
            assemble_three::<i256, Msp>(msp, first, second, third).into_byte_buffer()
        }
        _ => vortex_panic!(
            "validated decimal bit_split has 1..={MAX_DECIMAL_LOWER_PARTS} lower parts, got {}",
            lower_parts.len()
        ),
    };
    BufferHandle::new_host(values)
}

fn assemble_one<T, Msp>(msp: &[Msp], first: &LowerPart) -> Buffer<T>
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
    Msp: Copy + Into<i64>,
{
    let mut out = BufferMut::<T>::with_capacity(msp.len());
    match first {
        LowerPart::Constant(word) => {
            let word = *word;
            out.extend_trusted(
                msp.iter()
                    .map(|&hi| assemble_wide_decimal_value(hi.into(), [word])),
            );
        }
        LowerPart::Primitive(prim) => {
            out.extend_trusted(
                msp.iter()
                    .zip(prim.as_slice::<u64>())
                    .map(|(&hi, &lo)| assemble_wide_decimal_value(hi.into(), [lo])),
            );
        }
    }
    out.freeze()
}

fn assemble_two<T, Msp>(msp: &[Msp], first: &LowerPart, second: &LowerPart) -> Buffer<T>
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
    Msp: Copy + Into<i64>,
{
    let mut out = BufferMut::<T>::with_capacity(msp.len());
    out.extend_trusted(msp.iter().enumerate().map(|(row, &hi)| {
        assemble_wide_decimal_value(hi.into(), [first.get(row), second.get(row)])
    }));
    out.freeze()
}

fn assemble_three<T, Msp>(
    msp: &[Msp],
    first: &LowerPart,
    second: &LowerPart,
    third: &LowerPart,
) -> Buffer<T>
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
    Msp: Copy + Into<i64>,
{
    let mut out = BufferMut::<T>::with_capacity(msp.len());
    out.extend_trusted(msp.iter().enumerate().map(|(row, &hi)| {
        assemble_wide_decimal_value(hi.into(), [first.get(row), second.get(row), third.get(row)])
    }));
    out.freeze()
}

/// Reassemble a single wide decimal scalar from its signed `i64` MSP and `1..=3` `u64` lower
/// parts, validating that the result fits `decimal_dtype`'s precision.
pub(crate) fn assemble_decimal_scalar(
    msp: i64,
    lower_parts: &[u64],
    decimal_dtype: DecimalDType,
    nullability: Nullability,
) -> VortexResult<Scalar> {
    let value = match lower_parts {
        [first] => DecimalValue::I128(assemble_wide_decimal_value(msp, [*first])),
        [first, second] => DecimalValue::I256(assemble_wide_decimal_value(msp, [*first, *second])),
        [first, second, third] => {
            DecimalValue::I256(assemble_wide_decimal_value(msp, [*first, *second, *third]))
        }
        _ => vortex_bail!(
            "decimal bit_split supports 1..={MAX_DECIMAL_LOWER_PARTS} lower parts, got {}",
            lower_parts.len()
        ),
    };
    Scalar::try_decimal(value, decimal_dtype, nullability)
}

/// Sign-extend `msp` to `T` and append each 64-bit lower word in most-significant-first order.
#[inline]
pub(crate) fn assemble_wide_decimal_value<T, const K: usize>(msp: i64, lower: [u64; K]) -> T
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
{
    let mut value: T = msp.into();
    for part in lower {
        value = (value << usize::from(DECIMAL_PART_BITS)) | part.into();
    }
    value
}

/// Helper to read a non-null `i64` scalar from the signed MSP slot.
#[inline]
pub(crate) fn decimal_msp_i64(scalar: &Scalar) -> i64 {
    scalar
        .as_primitive()
        .as_::<i64>()
        .vortex_expect("validated non-null decimal bit_split MSP scalar")
}

/// Helper to read a non-null `u64` scalar from a decimal lower-part slot.
#[inline]
pub(crate) fn decimal_lower_u64(scalar: &Scalar) -> u64 {
    scalar
        .as_primitive()
        .as_::<u64>()
        .vortex_expect("validated non-null decimal bit_split lower-part scalar")
}
