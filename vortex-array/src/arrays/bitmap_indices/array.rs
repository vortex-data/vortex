// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;

use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::Array;
use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayParts;
use crate::ArrayRef;
use crate::EqMode;
use crate::IntoArray;
use crate::array::TypedArrayRef;
use crate::array_slots;
use crate::arrays::BoolArray;
use crate::arrays::bool::BoolArrayExt;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::UnsignedPType;
use crate::validity::Validity;

/// A [`BitmapIndices`]-encoded unsigned integer array.
pub type BitmapIndicesArray = Array<BitmapIndices>;

/// Encoding marker for bitmap-backed unsigned integer position arrays (`vortex.bitmap_indices`).
#[derive(Clone, Debug)]
pub struct BitmapIndices;

/// Metadata for a [`BitmapIndicesArray`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BitmapIndicesData {
    /// Logical position represented by bit 0 of the `bitmap` child.
    pub(super) start_pos: u64,
    /// Optional wrap-around modulus (`0` for global strictly-increasing positions;
    /// `m > 0` for `(start_pos + bit) % m`, such as `1024` for chunk-relative patch indices).
    pub(super) modulus: u32,
}

impl fmt::Display for BitmapIndicesData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "start_pos: {}", self.start_pos)?;
        if self.modulus != 0 {
            write!(f, ", modulus: {}", self.modulus)?;
        }
        Ok(())
    }
}

impl ArrayHash for BitmapIndicesData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _mode: EqMode) {
        self.start_pos.hash(state);
        self.modulus.hash(state);
    }
}

impl ArrayEq for BitmapIndicesData {
    fn array_eq(&self, other: &Self, _mode: EqMode) -> bool {
        self.start_pos == other.start_pos && self.modulus == other.modulus
    }
}

/// Child slots of a [`BitmapIndicesArray`].
#[array_slots(BitmapIndices)]
pub struct BitmapIndicesSlots {
    /// Non-nullable `DType::Bool` array whose set bits define the output index positions.
    #[slot(0)]
    pub bitmap: ArrayRef,
}

/// Extension methods for [`BitmapIndicesArray`] and borrowed views.
pub trait BitmapIndicesArrayExt: TypedArrayRef<BitmapIndices> {
    /// Logical position represented by bit 0 of the `bitmap` child.
    fn start_pos(&self) -> u64 {
        self.as_ref().as_::<BitmapIndices>().start_pos
    }

    /// Position wrap-around modulus (`0` for global positions; `> 0` for `(start_pos + b) % m`).
    fn modulus(&self) -> u32 {
        self.as_ref().as_::<BitmapIndices>().modulus
    }
}

impl<T: TypedArrayRef<BitmapIndices>> BitmapIndicesArrayExt for T {}

impl BitmapIndices {
    /// Constructs a [`BitmapIndicesArray`] from a non-nullable `Bool` child array and its
    /// declared set-bit count `len`.
    ///
    /// Structural invariants (non-nullable unsigned integer `dtype`, non-nullable `Bool` `bitmap`,
    /// `len <= bitmap.len()`, and value range fitting in `dtype`) are checked immediately.
    /// Agreement between `len` and the runtime true count of `bitmap` is verified when `bitmap` is
    /// read.
    pub fn try_new(
        bitmap: ArrayRef,
        dtype: DType,
        len: usize,
        start_pos: u64,
        modulus: u32,
    ) -> VortexResult<BitmapIndicesArray> {
        let data = BitmapIndicesData { start_pos, modulus };
        let slots = BitmapIndicesSlots { bitmap };
        Array::try_from_parts(ArrayParts::new(Self, dtype, len, data, slots.into_slots()))
    }

    /// Constructs a [`BitmapIndicesArray`] from a canonical non-nullable [`BoolArray`], computing
    /// `len` from its true count.
    pub fn from_bool(
        bitmap: BoolArray,
        ptype: PType,
        start_pos: u64,
        modulus: u32,
    ) -> VortexResult<BitmapIndicesArray> {
        vortex_ensure!(
            !bitmap.dtype().is_nullable(),
            "BitmapIndices requires a non-nullable Bool bitmap, got {}",
            bitmap.dtype()
        );
        let len = bitmap.bit_buffer_view().true_count();
        Self::try_new(
            bitmap.into_array(),
            DType::Primitive(ptype, Nullability::NonNullable),
            len,
            start_pos,
            modulus,
        )
    }

    /// Encodes strictly increasing positions in `start_pos..start_pos + domain_len` as a
    /// [`BitmapIndicesArray`] backed by an uncompressed [`BoolArray`].
    pub fn from_positions(
        positions: &[u64],
        start_pos: u64,
        domain_len: usize,
        ptype: PType,
        modulus: u32,
    ) -> VortexResult<BitmapIndicesArray> {
        let mut bits = BitBufferMut::new_unset(domain_len);
        let end_pos = start_pos
            .checked_add(domain_len as u64)
            .ok_or_else(|| vortex_err!("BitmapIndices domain range overflows u64"))?;
        let mut prev: Option<u64> = None;
        for &pos in positions {
            vortex_ensure!(
                pos >= start_pos && pos < end_pos,
                "position {pos} out of domain [{start_pos}, {end_pos})"
            );
            if let Some(p) = prev {
                vortex_ensure!(
                    pos > p,
                    "BitmapIndices positions must be strictly increasing"
                );
            }
            prev = Some(pos);
            let rel = usize::try_from(pos - start_pos)?;
            bits.set(rel);
        }
        let bool_array = BoolArray::new(bits.freeze(), Validity::NonNullable);
        Self::try_new(
            bool_array.into_array(),
            DType::Primitive(ptype, Nullability::NonNullable),
            positions.len(),
            start_pos,
            modulus,
        )
    }
}

/// Validates dtype, length, bitmap length, and value range bounds without reading bitmap contents.
pub(super) fn validate_shape(
    dtype: &DType,
    len: usize,
    bitmap_len: usize,
    start_pos: u64,
    modulus: u32,
) -> VortexResult<PType> {
    vortex_ensure!(
        dtype.is_unsigned_int() && !dtype.is_nullable(),
        "BitmapIndices requires a non-nullable unsigned integer dtype, got {dtype}"
    );
    let ptype = dtype.as_ptype();
    vortex_ensure!(
        len <= bitmap_len,
        "BitmapIndices len {len} exceeds bitmap length {bitmap_len}"
    );
    if bitmap_len > 0 {
        let last_pos = start_pos
            .checked_add((bitmap_len - 1) as u64)
            .ok_or_else(|| vortex_err!("BitmapIndices position range overflows u64"))?;
        let max_val = if modulus == 0 {
            last_pos
        } else {
            u64::from(modulus - 1)
        };
        let ptype_max = match ptype {
            PType::U8 => u64::from(u8::MAX),
            PType::U16 => u64::from(u16::MAX),
            PType::U32 => u64::from(u32::MAX),
            PType::U64 => u64::MAX,
            other => vortex_bail!("Unsupported BitmapIndices ptype {other}"),
        };
        vortex_ensure!(
            max_val <= ptype_max,
            "BitmapIndices max value {max_val} does not fit in {ptype}"
        );
    }
    Ok(ptype)
}

/// Maps a relative bit index `bit` into its logical index value using `start_pos` and `modulus`.
#[inline]
pub(super) fn position_value_u64(start_pos: u64, modulus: u32, bit: usize) -> u64 {
    let pos = start_pos + bit as u64;
    if modulus == 0 {
        pos
    } else {
        pos % u64::from(modulus)
    }
}

/// Extracts all set-bit positions from `bits` into a typed `Buffer<T>`, validating that the
/// actual set-bit count matches `expected_len`.
pub(super) fn extract_positions<T>(
    bits: &BitBuffer,
    expected_len: usize,
    start_pos: u64,
    modulus: u32,
) -> VortexResult<Buffer<T>>
where
    T: UnsignedPType,
{
    let mut out = BufferMut::<T>::with_capacity(expected_len);
    let chunks = bits.chunks();
    let mut word_base = 0usize;

    if modulus == 0 {
        for word in chunks.iter() {
            push_word_global(word, start_pos + word_base as u64, expected_len, &mut out)?;
            word_base += 64;
        }
        if chunks.remainder_len() > 0 {
            let rem = chunks.remainder_bits() & ((1u64 << chunks.remainder_len()) - 1);
            push_word_global(rem, start_pos + word_base as u64, expected_len, &mut out)?;
        }
    } else if modulus.is_power_of_two() {
        let mask = u64::from(modulus - 1);
        for word in chunks.iter() {
            push_word_masked(
                word,
                start_pos + word_base as u64,
                mask,
                expected_len,
                &mut out,
            )?;
            word_base += 64;
        }
        if chunks.remainder_len() > 0 {
            let rem = chunks.remainder_bits() & ((1u64 << chunks.remainder_len()) - 1);
            push_word_masked(
                rem,
                start_pos + word_base as u64,
                mask,
                expected_len,
                &mut out,
            )?;
        }
    } else {
        let mod_u64 = u64::from(modulus);
        for word in chunks.iter() {
            push_word_modulo(
                word,
                start_pos + word_base as u64,
                mod_u64,
                expected_len,
                &mut out,
            )?;
            word_base += 64;
        }
        if chunks.remainder_len() > 0 {
            let rem = chunks.remainder_bits() & ((1u64 << chunks.remainder_len()) - 1);
            push_word_modulo(
                rem,
                start_pos + word_base as u64,
                mod_u64,
                expected_len,
                &mut out,
            )?;
        }
    }

    vortex_ensure_eq!(
        out.len(),
        expected_len,
        "BitmapIndices bitmap true count does not match declared length"
    );
    Ok(out.freeze())
}

#[inline]
fn push_word_global<T: UnsignedPType>(
    mut word: u64,
    base: u64,
    expected_len: usize,
    out: &mut BufferMut<T>,
) -> VortexResult<()> {
    let pop = word.count_ones() as usize;
    vortex_ensure!(
        out.len() + pop <= expected_len,
        "BitmapIndices bitmap true count exceeds declared length {expected_len}"
    );
    while word != 0 {
        let tz = u64::from(word.trailing_zeros());
        let val = T::from_u64(base + tz)
            .ok_or_else(|| vortex_err!("BitmapIndices value overflows {}", T::PTYPE))?;
        out.push(val);
        word &= word - 1;
    }
    Ok(())
}

#[inline]
fn push_word_masked<T: UnsignedPType>(
    mut word: u64,
    base: u64,
    mask: u64,
    expected_len: usize,
    out: &mut BufferMut<T>,
) -> VortexResult<()> {
    let pop = word.count_ones() as usize;
    vortex_ensure!(
        out.len() + pop <= expected_len,
        "BitmapIndices bitmap true count exceeds declared length {expected_len}"
    );
    while word != 0 {
        let tz = u64::from(word.trailing_zeros());
        let val = T::from_u64((base + tz) & mask)
            .ok_or_else(|| vortex_err!("BitmapIndices value overflows {}", T::PTYPE))?;
        out.push(val);
        word &= word - 1;
    }
    Ok(())
}

#[inline]
fn push_word_modulo<T: UnsignedPType>(
    mut word: u64,
    base: u64,
    modulus: u64,
    expected_len: usize,
    out: &mut BufferMut<T>,
) -> VortexResult<()> {
    let pop = word.count_ones() as usize;
    vortex_ensure!(
        out.len() + pop <= expected_len,
        "BitmapIndices bitmap true count exceeds declared length {expected_len}"
    );
    while word != 0 {
        let tz = u64::from(word.trailing_zeros());
        let val = T::from_u64((base + tz) % modulus)
            .ok_or_else(|| vortex_err!("BitmapIndices value overflows {}", T::PTYPE))?;
        out.push(val);
        word &= word - 1;
    }
    Ok(())
}
