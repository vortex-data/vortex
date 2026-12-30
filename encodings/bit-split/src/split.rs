// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Splitting primitive arrays into bit-field parts and assembling them back.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::PValue;
use vortex_array::validity::Validity;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::BitSplit;
use crate::BitSplitArray;
use crate::BitSplitLayout;
use crate::layout::low_bit_mask_u64;
use crate::layout::part_ptype;
use crate::layout::ptype_bit_width;

/// Unsigned word backing the bit representation of a primitive element.
pub(crate) trait BitWord: Copy + Default + NativePType + 'static {
    fn rotate_left(self, n: u32) -> Self;
    fn rotate_right(self, n: u32) -> Self;
    fn to_bits_u64(self) -> u64;
    fn from_bits_u64(v: u64) -> Self;
    fn bit_or(self, rhs: Self) -> Self;
    fn shl_bits(self, shift: u8) -> Self;
}

macro_rules! impl_bit_word {
    ($ty:ty $(, $trunc:ident)?) => {
        impl BitWord for $ty {
            #[inline]
            fn rotate_left(self, n: u32) -> Self {
                <$ty>::rotate_left(self, n)
            }

            #[inline]
            fn rotate_right(self, n: u32) -> Self {
                <$ty>::rotate_right(self, n)
            }

            #[inline]
            fn to_bits_u64(self) -> u64 {
                u64::from(self)
            }

            #[inline]
            $(#[expect(
                clippy::$trunc,
                reason = "v is masked to the bit width of the target word type"
            )])?
            fn from_bits_u64(v: u64) -> Self {
                v as $ty
            }

            #[inline]
            fn bit_or(self, rhs: Self) -> Self {
                self | rhs
            }

            #[inline]
            fn shl_bits(self, shift: u8) -> Self {
                self << shift
            }
        }
    };
}

impl_bit_word!(u8, cast_possible_truncation);
impl_bit_word!(u16, cast_possible_truncation);
impl_bit_word!(u32, cast_possible_truncation);
impl_bit_word!(u64);

/// Maps a Vortex [`NativePType`] bijectively to and from its unsigned bit pattern.
pub(crate) trait BitSplittable: NativePType {
    type Word: BitWord;

    fn to_word(self) -> Self::Word;
    fn from_word(word: Self::Word) -> Self;
}

impl BitSplittable for u8 {
    type Word = u8;
    #[inline]
    fn to_word(self) -> u8 {
        self
    }
    #[inline]
    fn from_word(word: u8) -> Self {
        word
    }
}

impl BitSplittable for i8 {
    type Word = u8;
    #[inline]
    fn to_word(self) -> u8 {
        self.cast_unsigned()
    }
    #[inline]
    fn from_word(word: u8) -> Self {
        word.cast_signed()
    }
}

impl BitSplittable for u16 {
    type Word = u16;
    #[inline]
    fn to_word(self) -> u16 {
        self
    }
    #[inline]
    fn from_word(word: u16) -> Self {
        word
    }
}

impl BitSplittable for i16 {
    type Word = u16;
    #[inline]
    fn to_word(self) -> u16 {
        self.cast_unsigned()
    }
    #[inline]
    fn from_word(word: u16) -> Self {
        word.cast_signed()
    }
}

impl BitSplittable for f16 {
    type Word = u16;
    #[inline]
    fn to_word(self) -> u16 {
        self.to_bits()
    }
    #[inline]
    fn from_word(word: u16) -> Self {
        Self::from_bits(word)
    }
}

impl BitSplittable for u32 {
    type Word = u32;
    #[inline]
    fn to_word(self) -> u32 {
        self
    }
    #[inline]
    fn from_word(word: u32) -> Self {
        word
    }
}

impl BitSplittable for i32 {
    type Word = u32;
    #[inline]
    fn to_word(self) -> u32 {
        self.cast_unsigned()
    }
    #[inline]
    fn from_word(word: u32) -> Self {
        word.cast_signed()
    }
}

impl BitSplittable for f32 {
    type Word = u32;
    #[inline]
    fn to_word(self) -> u32 {
        self.to_bits()
    }
    #[inline]
    fn from_word(word: u32) -> Self {
        Self::from_bits(word)
    }
}

impl BitSplittable for u64 {
    type Word = u64;
    #[inline]
    fn to_word(self) -> u64 {
        self
    }
    #[inline]
    fn from_word(word: u64) -> Self {
        word
    }
}

impl BitSplittable for i64 {
    type Word = u64;
    #[inline]
    fn to_word(self) -> u64 {
        self.cast_unsigned()
    }
    #[inline]
    fn from_word(word: u64) -> Self {
        word.cast_signed()
    }
}

impl BitSplittable for f64 {
    type Word = u64;
    #[inline]
    fn to_word(self) -> u64 {
        self.to_bits()
    }
    #[inline]
    fn from_word(word: u64) -> Self {
        Self::from_bits(word)
    }
}

/// Converts a [`PValue`] into its raw unsigned bit pattern stored in the low bits of a `u64`.
#[inline]
pub(crate) fn pvalue_to_bits(value: PValue) -> u64 {
    match value {
        PValue::U8(v) => u64::from(v),
        PValue::U16(v) => u64::from(v),
        PValue::U32(v) => u64::from(v),
        PValue::U64(v) => v,
        PValue::I8(v) => u64::from(v.cast_unsigned()),
        PValue::I16(v) => u64::from(v.cast_unsigned()),
        PValue::I32(v) => u64::from(v.cast_unsigned()),
        PValue::I64(v) => v.cast_unsigned(),
        PValue::F16(v) => u64::from(v.to_bits()),
        PValue::F32(v) => u64::from(v.to_bits()),
        PValue::F64(v) => v.to_bits(),
    }
}

/// Converts raw unsigned bits in the low bits of `bits` back into a [`PValue`] for `ptype`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bits holds the exact ptype.bit_width() pattern in its low bits"
)]
pub(crate) fn bits_to_pvalue(bits: u64, ptype: PType) -> PValue {
    match ptype {
        PType::U8 => PValue::U8(bits as u8),
        PType::U16 => PValue::U16(bits as u16),
        PType::U32 => PValue::U32(bits as u32),
        PType::U64 => PValue::U64(bits),
        PType::I8 => PValue::I8((bits as u8).cast_signed()),
        PType::I16 => PValue::I16((bits as u16).cast_signed()),
        PType::I32 => PValue::I32((bits as u32).cast_signed()),
        PType::I64 => PValue::I64(bits.cast_signed()),
        PType::F16 => PValue::F16(f16::from_bits(bits as u16)),
        PType::F32 => PValue::F32(f32::from_bits(bits as u32)),
        PType::F64 => PValue::F64(f64::from_bits(bits)),
    }
}

/// Split `array` into bit-field parts according to `layout`.
pub(crate) fn split_primitive(
    array: &PrimitiveArray,
    layout: &BitSplitLayout,
    ctx: &mut ExecutionCtx,
) -> VortexResult<BitSplitArray> {
    let ptype = array.ptype();
    let dtype = array.dtype().clone();
    let validity = array.validity()?;
    let mask = validity.execute_mask(array.len(), ctx)?;

    let parts = match_each_native_ptype!(ptype, |T| {
        split_typed(array.as_slice::<T>(), &validity, &mask, layout)?
    });

    BitSplit::try_new_with_layout(dtype, layout.clone(), parts)
}

fn split_typed<T: BitSplittable>(
    values: &[T],
    validity: &Validity,
    mask: &Mask,
    layout: &BitSplitLayout,
) -> VortexResult<Vec<ArrayRef>> {
    let rot = u32::from(layout.rotate_left());
    let mut parts = Vec::with_capacity(layout.part_count());

    for (idx, (&width, &shift)) in layout
        .part_bit_widths()
        .iter()
        .zip(layout.shifts())
        .enumerate()
    {
        let ptype = part_ptype(width)?;
        let part_validity = if idx == 0 {
            validity.clone()
        } else {
            Validity::NonNullable
        };
        let part_array = match_each_unsigned_integer_ptype!(ptype, |P| {
            extract_part::<T, P>(values, mask, rot, shift, width, part_validity)
        });
        parts.push(part_array);
    }

    Ok(parts)
}

fn extract_part<T: BitSplittable, P: BitWord + NativePType>(
    values: &[T],
    mask: &Mask,
    rot: u32,
    shift: u8,
    width: u8,
    validity: Validity,
) -> ArrayRef {
    let bit_mask = low_bit_mask_u64(width);
    let mut out = BufferMut::<P>::with_capacity(values.len());

    match mask.slices() {
        AllOr::All => {
            out.extend_trusted(values.iter().map(|&val| {
                let rotated = val.to_word().rotate_left(rot).to_bits_u64();
                P::from_bits_u64((rotated >> shift) & bit_mask)
            }));
        }
        AllOr::None => {
            out.push_n(P::default(), values.len());
        }
        AllOr::Some(slices) => {
            let mut cursor = 0;
            for &(start, end) in slices {
                if start > cursor {
                    out.push_n(P::default(), start - cursor);
                }
                out.extend_trusted(values[start..end].iter().map(|&val| {
                    let rotated = val.to_word().rotate_left(rot).to_bits_u64();
                    P::from_bits_u64((rotated >> shift) & bit_mask)
                }));
                cursor = end;
            }
            if cursor < values.len() {
                out.push_n(P::default(), values.len() - cursor);
            }
        }
    }

    PrimitiveArray::new(out.freeze(), validity).into_array()
}

/// Assemble decoded `first_part` and owned columnar (`Primitive` or `Constant`) remaining parts
/// back into the canonical [`PrimitiveArray`].
///
/// Consuming `remaining_parts` allows the 2-part fast path to combine directly into a uniquely
/// owned same-width lower-part buffer (e.g. ALP-RD `u32 -> f32` and `u64 -> f64`) without
/// allocating a second output buffer.
pub(crate) fn assemble_primitive(
    first_part: &PrimitiveArray,
    remaining_parts: Vec<ArrayRef>,
    ptype: PType,
    layout: &BitSplitLayout,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let len = first_part.len();
    let mask = validity.execute_mask(len, ctx)?;
    let widths = layout.part_bit_widths();

    validate_part_range(first_part, 0, widths[0], &mask)?;

    let mut remaining = Vec::with_capacity(remaining_parts.len());
    for (idx, part) in remaining_parts.into_iter().enumerate() {
        let part_idx = idx + 1;
        let width = widths[part_idx];
        if let Some(constant) = part.as_constant() {
            let raw = match part_pvalue(constant) {
                PValue::U8(v) => u64::from(v),
                PValue::U16(v) => u64::from(v),
                PValue::U32(v) => u64::from(v),
                PValue::U64(v) => v,
                other => {
                    vortex_error::vortex_bail!(
                        "bit_split part {part_idx} constant must be unsigned integer, got {other:?}"
                    )
                }
            };
            if mask.true_count() > 0 {
                vortex_ensure!(
                    raw >> width == 0,
                    "bit_split part {part_idx} contains a value exceeding its {width}-bit width"
                );
            }
            remaining.push(ColumnarPart::Constant(raw));
        } else {
            let prim = part.downcast::<Primitive>();
            validate_part_range(&prim, part_idx, width, &mask)?;
            remaining.push(ColumnarPart::Primitive(prim));
        }
    }

    let array = match_each_native_ptype!(ptype, |T| {
        assemble_typed::<T>(first_part, remaining, layout, validity)
    });
    Ok(array)
}

enum ColumnarPart {
    Constant(u64),
    Primitive(PrimitiveArray),
}

/// Validates that every valid row in `part` fits in `width` bits.
fn validate_part_range(
    part: &PrimitiveArray,
    part_idx: usize,
    width: u8,
    mask: &Mask,
) -> VortexResult<()> {
    if width == ptype_bit_width(part.ptype()) {
        return Ok(());
    }

    let overflow = match_each_unsigned_integer_ptype!(part.ptype(), |P| {
        or_valid_values(part.as_slice::<P>(), mask)
    });

    vortex_ensure!(
        overflow >> width == 0,
        "bit_split part {part_idx} contains a value exceeding its {width}-bit width"
    );
    Ok(())
}

fn or_valid_values<P: BitWord>(values: &[P], mask: &Mask) -> u64 {
    let mut acc = 0u64;
    match mask.slices() {
        AllOr::All => {
            for &v in values {
                acc |= v.to_bits_u64();
            }
        }
        AllOr::None => {}
        AllOr::Some(slices) => {
            for &(start, end) in slices {
                for &v in &values[start..end] {
                    acc |= v.to_bits_u64();
                }
            }
        }
    }
    acc
}

fn assemble_typed<T: BitSplittable>(
    first: &PrimitiveArray,
    mut remaining: Vec<ColumnarPart>,
    layout: &BitSplitLayout,
    validity: Validity,
) -> PrimitiveArray {
    let len = first.len();
    let rot = u32::from(layout.rotate_left());
    let widths = layout.part_bit_widths();
    let shifts = layout.shifts();

    // Fast path for the common 2-part layout (ALP-RD, exponent/mantissa, hi/lo splits): reuses
    // uniquely owned same-width lower-part buffers in place when available.
    if remaining.len() == 1
        && let Some(only) = remaining.pop()
    {
        return match only {
            ColumnarPart::Constant(lo_raw) => assemble_two_const::<T>(
                first,
                lo_raw & low_bit_mask_u64(widths[1]),
                widths[0],
                shifts[0],
                rot,
                validity,
            ),
            ColumnarPart::Primitive(lo) => {
                assemble_two_parts::<T>(first, lo, widths[0], widths[1], shifts[0], rot, validity)
            }
        };
    }

    let mut words = BufferMut::<T::Word>::with_capacity(len);
    words.push_n(T::Word::default(), len);

    let first_mask = low_bit_mask_u64(widths[0]);
    match_each_unsigned_integer_ptype!(first.ptype(), |P| {
        or_part_into::<T::Word, P>(
            words.as_mut_slice(),
            first.as_slice::<P>(),
            shifts[0],
            first_mask,
        );
    });

    for ((part, &width), &shift) in remaining.iter().zip(&widths[1..]).zip(&shifts[1..]) {
        let bit_mask = low_bit_mask_u64(width);
        match part {
            ColumnarPart::Constant(raw) => {
                let bits = T::Word::from_bits_u64(*raw & bit_mask).shl_bits(shift);
                for out in words.as_mut_slice() {
                    *out = out.bit_or(bits);
                }
            }
            ColumnarPart::Primitive(prim) => {
                match_each_unsigned_integer_ptype!(prim.ptype(), |P| {
                    or_part_into::<T::Word, P>(
                        words.as_mut_slice(),
                        prim.as_slice::<P>(),
                        shift,
                        bit_mask,
                    );
                });
            }
        }
    }

    let mut out = BufferMut::<T>::with_capacity(len);
    out.extend_trusted(
        words
            .as_slice()
            .iter()
            .map(|&word| T::from_word(word.rotate_right(rot))),
    );
    PrimitiveArray::new(out.freeze(), validity)
}

fn assemble_two_const<T: BitSplittable>(
    hi: &PrimitiveArray,
    lo_masked: u64,
    hi_width: u8,
    hi_shift: u8,
    rot: u32,
    validity: Validity,
) -> PrimitiveArray {
    let hi_mask = low_bit_mask_u64(hi_width);
    let lo_bits = T::Word::from_bits_u64(lo_masked);
    match_each_unsigned_integer_ptype!(hi.ptype(), |H| {
        let slice = hi.as_slice::<H>();
        let mut out = BufferMut::<T>::with_capacity(slice.len());
        out.extend_trusted(slice.iter().map(|&h| {
            let hi_bits = T::Word::from_bits_u64(h.to_bits_u64() & hi_mask).shl_bits(hi_shift);
            T::from_word(hi_bits.bit_or(lo_bits).rotate_right(rot))
        }));
        PrimitiveArray::new(out.freeze(), validity)
    })
}

fn assemble_two_parts<T: BitSplittable>(
    hi: &PrimitiveArray,
    lo: PrimitiveArray,
    hi_width: u8,
    lo_width: u8,
    hi_shift: u8,
    rot: u32,
    validity: Validity,
) -> PrimitiveArray {
    let hi_mask = low_bit_mask_u64(hi_width);
    let lo_mask = low_bit_mask_u64(lo_width);

    // When `lo` has the exact same word representation as `T` (e.g. `u32 -> f32` or `u64 -> f64`
    // in ALP-RD) and its host buffer is uniquely owned, combine in place and transmute to `T`
    // with zero extra allocation (`into_buffer_mut` clones only if shared).
    if lo.ptype() == T::Word::PTYPE && lo.buffer_handle().is_on_host() {
        let mut words = lo.into_buffer_mut::<T::Word>();
        match_each_unsigned_integer_ptype!(hi.ptype(), |H| {
            combine_two_in_place::<T::Word, H>(
                words.as_mut_slice(),
                hi.as_slice::<H>(),
                hi_shift,
                hi_mask,
                lo_mask,
                rot,
            );
        });
        // SAFETY: `T::Word` and `T` have identical size/alignment and every `T::Word` bit pattern
        // is a valid `T` (all `BitSplittable` primitive types).
        let out = unsafe { words.transmute::<T>() }.freeze();
        return PrimitiveArray::new(out, validity);
    }

    match_each_unsigned_integer_ptype!(hi.ptype(), |H| {
        match_each_unsigned_integer_ptype!(lo.ptype(), |L| {
            assemble_two_typed::<T, H, L>(
                hi.as_slice::<H>(),
                lo.as_slice::<L>(),
                hi_shift,
                hi_mask,
                lo_mask,
                rot,
                validity,
            )
        })
    })
}

fn combine_two_in_place<W: BitWord, H: BitWord>(
    lo_inplace: &mut [W],
    hi: &[H],
    hi_shift: u8,
    hi_mask: u64,
    lo_mask: u64,
    rot: u32,
) {
    for (slot, &h) in lo_inplace.iter_mut().zip(hi) {
        let hi_bits = W::from_bits_u64(h.to_bits_u64() & hi_mask).shl_bits(hi_shift);
        let lo_bits = W::from_bits_u64(slot.to_bits_u64() & lo_mask);
        *slot = hi_bits.bit_or(lo_bits).rotate_right(rot);
    }
}

fn assemble_two_typed<T: BitSplittable, H: BitWord, L: BitWord>(
    hi: &[H],
    lo: &[L],
    hi_shift: u8,
    hi_mask: u64,
    lo_mask: u64,
    rot: u32,
    validity: Validity,
) -> PrimitiveArray {
    let mut out = BufferMut::<T>::with_capacity(hi.len());
    out.extend_trusted(hi.iter().zip(lo).map(|(&h, &l)| {
        let hi_bits = T::Word::from_bits_u64(h.to_bits_u64() & hi_mask).shl_bits(hi_shift);
        let lo_bits = T::Word::from_bits_u64(l.to_bits_u64() & lo_mask);
        T::from_word(hi_bits.bit_or(lo_bits).rotate_right(rot))
    }));
    PrimitiveArray::new(out.freeze(), validity)
}

fn or_part_into<W: BitWord, P: BitWord>(dst: &mut [W], src: &[P], shift: u8, bit_mask: u64) {
    for (out, &val) in dst.iter_mut().zip(src) {
        let bits = W::from_bits_u64(val.to_bits_u64() & bit_mask).shl_bits(shift);
        *out = out.bit_or(bits);
    }
}

/// Validates and extracts a single scalar part value as `u64`.
#[inline]
pub(crate) fn extract_scalar_part(value: PValue, part_idx: usize, width: u8) -> VortexResult<u64> {
    let raw = match value {
        PValue::U8(v) => u64::from(v),
        PValue::U16(v) => u64::from(v),
        PValue::U32(v) => u64::from(v),
        PValue::U64(v) => v,
        other => {
            vortex_error::vortex_bail!(
                "bit_split part {part_idx} scalar must be unsigned integer, got {other:?}"
            )
        }
    };
    vortex_ensure!(
        raw >> width == 0,
        "bit_split part {part_idx} value {raw} exceeds its {width}-bit width"
    );
    Ok(raw)
}

/// Convenience preset: byte widths `[8, 8, ...]` for byte-stream-splitting `ptype` (`u16`..`f64`).
pub(crate) fn byte_split_widths(ptype: PType) -> VortexResult<Vec<u8>> {
    let n_bytes = usize::from(ptype_bit_width(ptype) / 8);
    vortex_ensure!(
        n_bytes >= 2,
        "byte splitting requires a multi-byte primitive type, got {ptype}"
    );
    Ok(vec![8; n_bytes])
}

/// Convenience preset: `[exp_bits, sign_and_mantissa_bits]` with `rotate_left = 1` for IEEE floats.
pub(crate) fn float_exponent_split(ptype: PType) -> VortexResult<(u8, Vec<u8>)> {
    match ptype {
        PType::F16 => Ok((1, vec![5, 11])),
        PType::F32 => Ok((1, vec![8, 24])),
        PType::F64 => Ok((1, vec![11, 53])),
        _ => vortex_error::vortex_bail!("float exponent split requires a float ptype, got {ptype}"),
    }
}

/// Helper to read a non-null unsigned integer primitive scalar from an array slot.
#[inline]
pub(crate) fn part_pvalue(scalar: &vortex_array::scalar::Scalar) -> PValue {
    scalar
        .as_primitive()
        .pvalue()
        .vortex_expect("validated non-null bit_split part scalar")
}
