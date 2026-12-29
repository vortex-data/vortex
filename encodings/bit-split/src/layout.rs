// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validated bit-split partition geometry and bit-width helpers.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;

use smallvec::SmallVec;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

/// Inline capacity for part bit widths (covers 2-part float splits through 4-part decimal or
/// 4-byte splits without heap allocation).
pub(crate) const INLINE_PARTS: usize = 4;

/// Minimum number of parts in a bit-split layout.
pub(crate) const MIN_PARTS: usize = 2;

/// Bit width of every word in a wide decimal bit-split layout.
pub(crate) const DECIMAL_PART_BITS: u8 = 64;

/// Maximum number of 64-bit lower parts for an `i128` decimal.
pub(crate) const MAX_I128_LOWER_PARTS: usize = 1;

/// Maximum number of 64-bit lower parts for an `i256` decimal.
pub(crate) const MAX_I256_LOWER_PARTS: usize = 3;

/// Maximum number of 64-bit lower parts across all supported wide decimal types.
pub(crate) const MAX_DECIMAL_LOWER_PARTS: usize = MAX_I256_LOWER_PARTS;

/// Validated bit-split partition for a primitive or wide decimal type.
///
/// Parts are ordered most significant first.
///
/// - For primitive dtypes, every part has a positive bit width strictly below `ptype.bit_width()`,
///   and their widths sum to `ptype.bit_width()`.
/// - For wide decimal dtypes (`i128` or `i256`), `rotate_left` must be `0`, every part has width
///   `64`, and the part count is `2..=(1 + max_decimal_lower_parts(decimal_dtype))`. Slot 0 holds
///   a signed `i64` most significant word (sign-extended to the canonical decimal width), followed
///   by unsigned `u64` lower words.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct BitSplitLayout {
    rotate_left: u8,
    part_bit_widths: SmallVec<[u8; INLINE_PARTS]>,
    shifts: SmallVec<[u8; INLINE_PARTS]>,
}

impl BitSplitLayout {
    /// Validate and construct a [`BitSplitLayout`] for `ptype`.
    ///
    /// # Errors
    ///
    /// Returns an error if `rotate_left >= ptype.bit_width()`, if fewer than 2 parts are given,
    /// if any part width is 0, or if the part widths do not sum to `ptype.bit_width()`.
    pub fn try_new(
        ptype: PType,
        rotate_left: u8,
        part_bit_widths: impl AsRef<[u8]>,
    ) -> VortexResult<Self> {
        let total_bits = ptype_bit_width(ptype);
        vortex_ensure!(
            rotate_left < total_bits,
            "bit_split rotate_left ({rotate_left}) must be less than {ptype} bit width ({total_bits})"
        );

        let part_bit_widths: SmallVec<[u8; INLINE_PARTS]> =
            SmallVec::from_slice(part_bit_widths.as_ref());
        vortex_ensure!(
            part_bit_widths.len() >= MIN_PARTS,
            "bit_split requires at least {MIN_PARTS} parts, got {}",
            part_bit_widths.len()
        );
        vortex_ensure!(
            part_bit_widths.len() <= usize::from(total_bits),
            "bit_split allows at most {total_bits} parts for {ptype}, got {}",
            part_bit_widths.len()
        );

        let mut remaining = total_bits;
        let mut shifts = SmallVec::with_capacity(part_bit_widths.len());
        for (idx, &width) in part_bit_widths.iter().enumerate() {
            vortex_ensure!(
                width > 0 && width < total_bits,
                "bit_split part {idx} width ({width}) must be in 1..{total_bits}"
            );
            remaining = remaining.checked_sub(width).ok_or_else(|| {
                vortex_error::vortex_err!(
                    "bit_split part widths sum exceeds {ptype} bit width ({total_bits})"
                )
            })?;
            shifts.push(remaining);
        }
        vortex_ensure_eq!(
            remaining,
            0,
            "bit_split part widths must sum to {ptype} bit width ({total_bits})"
        );

        Ok(Self {
            rotate_left,
            part_bit_widths,
            shifts,
        })
    }

    /// Validate and construct a [`BitSplitLayout`] for any supported [`DType`] (`Primitive` or
    /// wide `Decimal`).
    ///
    /// # Errors
    ///
    /// Returns an error if `dtype` is neither primitive nor a wide (`i128`/`i256`) decimal, or if
    /// `rotate_left` or `part_bit_widths` violate that dtype's layout rules.
    pub fn try_new_for_dtype(
        dtype: &DType,
        rotate_left: u8,
        part_bit_widths: impl AsRef<[u8]>,
    ) -> VortexResult<Self> {
        match dtype {
            DType::Primitive(ptype, _) => Self::try_new(*ptype, rotate_left, part_bit_widths),
            DType::Decimal(decimal_dtype, _) => {
                Self::try_new_decimal_with_widths(*decimal_dtype, rotate_left, part_bit_widths)
            }
            _ => vortex_bail!("bit_split requires a primitive or wide decimal dtype, got {dtype}"),
        }
    }

    /// Validate and construct a wide decimal [`BitSplitLayout`] with `lower_part_count` 64-bit
    /// unsigned lower parts (`rotate_left = 0`, all part widths `64`).
    ///
    /// # Errors
    ///
    /// Returns an error if `lower_part_count` is `0` or exceeds
    /// [`max_decimal_lower_parts`]`(decimal_dtype)`.
    pub fn try_new_decimal(
        decimal_dtype: DecimalDType,
        lower_part_count: usize,
    ) -> VortexResult<Self> {
        let max_lower = max_decimal_lower_parts(decimal_dtype);
        vortex_ensure!(
            max_lower > 0,
            "bit_split over decimal requires i128 or i256 canonical width, got {decimal_dtype}"
        );
        vortex_ensure!(
            (1..=max_lower).contains(&lower_part_count),
            "{decimal_dtype} requires 1..={max_lower} lower parts for bit_split, got {lower_part_count}"
        );
        let part_count = 1 + lower_part_count;
        let part_bit_widths = SmallVec::from_elem(DECIMAL_PART_BITS, part_count);
        let shifts = (0..part_count)
            .map(|idx| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "part_count <= 4, so (part_count - 1 - idx) * 64 <= 192 fits in u8"
                )]
                {
                    ((part_count - 1 - idx) as u8) * DECIMAL_PART_BITS
                }
            })
            .collect();
        Ok(Self {
            rotate_left: 0,
            part_bit_widths,
            shifts,
        })
    }

    fn try_new_decimal_with_widths(
        decimal_dtype: DecimalDType,
        rotate_left: u8,
        part_bit_widths: impl AsRef<[u8]>,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            rotate_left == 0,
            "bit_split over decimal requires rotate_left == 0, got {rotate_left}"
        );
        let widths = part_bit_widths.as_ref();
        vortex_ensure!(
            widths.len() >= MIN_PARTS,
            "bit_split requires at least {MIN_PARTS} parts, got {}",
            widths.len()
        );
        for (idx, &width) in widths.iter().enumerate() {
            vortex_ensure_eq!(
                width,
                DECIMAL_PART_BITS,
                "decimal bit_split part {idx} width must be {DECIMAL_PART_BITS}"
            );
        }
        Self::try_new_decimal(decimal_dtype, widths.len() - 1)
    }

    /// Number of bits the raw unsigned bit pattern is rotated left before splitting.
    #[inline]
    pub fn rotate_left(&self) -> u8 {
        self.rotate_left
    }

    /// Bit widths of the child parts, ordered most significant first.
    #[inline]
    pub fn part_bit_widths(&self) -> &[u8] {
        &self.part_bit_widths
    }

    /// Bit shift of each part within the rotated word (`shifts[last] == 0`).
    #[inline]
    pub(crate) fn shifts(&self) -> &[u8] {
        &self.shifts
    }

    /// Number of child parts.
    #[inline]
    pub fn part_count(&self) -> usize {
        self.part_bit_widths.len()
    }
}

impl Display for BitSplitLayout {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "rotate_left={}, widths=[", self.rotate_left)?;
        for (idx, width) in self.part_bit_widths.iter().enumerate() {
            if idx > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{width}")?;
        }
        f.write_str("]")
    }
}

/// Returns the maximum number of 64-bit lower parts supported by a wide decimal [`BitSplitLayout`].
///
/// Decimals whose canonical width is at most `i64` have `0` lower parts and cannot be split into
/// multiple parts. `i128` decimals support `1` lower part and `i256` decimals support up to `3`.
#[inline]
pub fn max_decimal_lower_parts(decimal_dtype: DecimalDType) -> usize {
    match decimal_dtype.canonical_values_type() {
        DecimalType::I8 | DecimalType::I16 | DecimalType::I32 | DecimalType::I64 => 0,
        DecimalType::I128 => MAX_I128_LOWER_PARTS,
        DecimalType::I256 => MAX_I256_LOWER_PARTS,
    }
}

/// Returns the bit width of a primitive [`PType`] as `u8`.
#[inline]
pub(crate) fn ptype_bit_width(ptype: PType) -> u8 {
    match ptype {
        PType::U8 | PType::I8 => 8,
        PType::U16 | PType::I16 | PType::F16 => 16,
        PType::U32 | PType::I32 | PType::F32 => 32,
        PType::U64 | PType::I64 | PType::F64 => 64,
    }
}

/// Returns the narrowest unsigned integer [`PType`] that fits a part of `bit_width` bits.
///
/// # Errors
///
/// Returns an error if `bit_width` is 0 or exceeds 64.
pub fn part_ptype(bit_width: u8) -> VortexResult<PType> {
    match bit_width {
        1..=8 => Ok(PType::U8),
        9..=16 => Ok(PType::U16),
        17..=32 => Ok(PType::U32),
        33..=64 => Ok(PType::U64),
        _ => vortex_bail!("bit_split part bit width must be in 1..=64, got {bit_width}"),
    }
}

/// Low-bit mask `(1 << bit_width) - 1` for a part width in `1..=63`.
#[inline]
pub(crate) fn low_bit_mask_u64(bit_width: u8) -> u64 {
    debug_assert!((1..=63).contains(&bit_width));
    (1u64 << bit_width) - 1
}

/// Rotates a `total_bits`-wide unsigned pattern stored in the low bits of `bits` left by `rot`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "callers pass a total_bits-wide bit pattern in the low bits of u64"
)]
pub(crate) fn rotate_left_u64(bits: u64, rot: u8, total_bits: u8) -> u64 {
    let rot = u32::from(rot);
    match total_bits {
        8 => u64::from((bits as u8).rotate_left(rot)),
        16 => u64::from((bits as u16).rotate_left(rot)),
        32 => u64::from((bits as u32).rotate_left(rot)),
        64 => bits.rotate_left(rot),
        _ => unreachable!("unsupported primitive bit width {total_bits}"),
    }
}

/// Rotates a `total_bits`-wide unsigned pattern stored in the low bits of `bits` right by `rot`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "callers pass a total_bits-wide bit pattern in the low bits of u64"
)]
pub(crate) fn rotate_right_u64(bits: u64, rot: u8, total_bits: u8) -> u64 {
    let rot = u32::from(rot);
    match total_bits {
        8 => u64::from((bits as u8).rotate_right(rot)),
        16 => u64::from((bits as u16).rotate_right(rot)),
        32 => u64::from((bits as u32).rotate_right(rot)),
        64 => bits.rotate_right(rot),
        _ => unreachable!("unsupported primitive bit width {total_bits}"),
    }
}
