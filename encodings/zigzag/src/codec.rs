// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::dtype::NativePType;

/// A signed integer with a zigzag mapping to the unsigned integer of the same width.
///
/// The mapping interleaves negative and non-negative values (`0, -1, 1, -2, ...` become
/// `0, 1, 2, 3, ...`), so values close to zero have small encodings.
pub(crate) trait ZigZagInt: NativePType {
    /// The unsigned integer that holds the encoded value.
    type UInt: NativePType;

    /// Encode a signed value.
    fn encode(value: Self) -> Self::UInt;

    /// Decode a value, returning the two's complement bits of the signed result.
    ///
    /// This lets a buffer of encoded values be decoded in place.
    fn decode_bits(value: Self::UInt) -> Self::UInt;

    /// Decode a value.
    fn decode(value: Self::UInt) -> Self;
}

macro_rules! impl_zigzag_int {
    ($int:ty, $uint:ty) => {
        impl ZigZagInt for $int {
            type UInt = $uint;

            #[inline]
            fn encode(value: Self) -> $uint {
                ((value << 1) ^ (value >> (<$int>::BITS - 1))).cast_unsigned()
            }

            #[inline]
            fn decode_bits(value: $uint) -> $uint {
                (value >> 1) ^ (value & 1).wrapping_neg()
            }

            #[inline]
            fn decode(value: $uint) -> Self {
                Self::decode_bits(value).cast_signed()
            }
        }
    };
}

impl_zigzag_int!(i8, u8);
impl_zigzag_int!(i16, u16);
impl_zigzag_int!(i32, u32);
impl_zigzag_int!(i64, u64);
