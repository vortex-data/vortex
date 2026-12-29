// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validated bit-split partition geometry and bit-width helpers.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;

use smallvec::SmallVec;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

/// Inline capacity for part bit widths (covers 2-part float splits through 4-byte splits without
/// heap allocation).
pub(crate) const INLINE_PARTS: usize = 4;

/// Minimum number of parts in a bit-split layout.
pub(crate) const MIN_PARTS: usize = 2;

/// Validated bit-split partition for a primitive type of a fixed bit width.
///
/// Parts are ordered most significant first. Every part has a positive bit width, and their
/// widths sum to `ptype.bit_width()`.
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
