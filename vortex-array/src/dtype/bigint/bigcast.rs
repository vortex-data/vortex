// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::AsPrimitive;
use num_traits::ToPrimitive;

use crate::dtype::i256;

/// Types that can potentially be converted to an [`i256`].
pub trait ToI256 {
    /// Converts the value of `self` to an `i256`. If the value cannot be represented by an `i256`,
    /// then `None` is returned.
    fn to_i256(&self) -> Option<i256>;
}

/// Implementation for primitive types that already implement ToPrimitive from num-traits.
macro_rules! impl_toprimitive_lossless {
    ($T:ty) => {
        impl ToI256 for $T {
            #[inline(always)]
            fn to_i256(&self) -> Option<i256> {
                Some(i256::from_i128(*self as i128))
            }
        }
    };
}

// unsigned, except for u128, all losslessly cast into i128
impl_toprimitive_lossless!(u8);
impl_toprimitive_lossless!(u16);
impl_toprimitive_lossless!(u32);
impl_toprimitive_lossless!(u64);

// signed all losslessly cast into i128
impl_toprimitive_lossless!(i8);
impl_toprimitive_lossless!(i16);
impl_toprimitive_lossless!(i32);
impl_toprimitive_lossless!(i64);
impl_toprimitive_lossless!(i128);

// u128 -> i256 always lossless
impl ToI256 for u128 {
    fn to_i256(&self) -> Option<i256> {
        Some(i256::from_parts(*self, 0))
    }
}

// identity
impl ToI256 for i256 {
    fn to_i256(&self) -> Option<i256> {
        Some(*self)
    }
}

impl AsPrimitive<i256> for bool {
    fn as_(self) -> i256 {
        i256::from_parts(self as u128, 0)
    }
}

/// Checked numeric casts up to and including i256 support.
///
/// This is meant as a more inclusive version of `NumCast` from the `num-traits` crate.
pub trait BigCast: Sized + ToPrimitive + ToI256 {
    /// Cast the value `n` to Self using the relevant `ToPrimitive` method. If the value cannot
    /// be represented by Self, `None` is returned.
    fn from<T: ToPrimitive + ToI256>(n: T) -> Option<Self>;
}

macro_rules! impl_big_cast {
    ($(#[$attr:meta])? $T:ty, $conv:ident) => {
        impl BigCast for $T {
            $(#[$attr])?
            fn from<T: ToPrimitive + ToI256>(n: T) -> Option<Self> {
                n.$conv()
            }
        }
    };
}

impl_big_cast!(u8, to_u8);
impl_big_cast!(u16, to_u16);
impl_big_cast!(u32, to_u32);
impl_big_cast!(u64, to_u64);
impl_big_cast!(u128, to_u128);
impl_big_cast!(i8, to_i8);
impl_big_cast!(i16, to_i16);
impl_big_cast!(i32, to_i32);
impl_big_cast!(i64, to_i64);
impl_big_cast!(i128, to_i128);
impl_big_cast!(
    #[inline(always)]
    i256,
    to_i256
);

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use rstest::rstest;

    use super::*;

    #[test]
    fn test_bool_as_i256() {
        let value: i256 = false.as_();
        assert_eq!(value, i256::ZERO);

        let value: i256 = true.as_();
        assert_eq!(value, i256::ONE);
    }

    // All BigCast types must losslessly round-trip themselves
    #[rstest]
    #[case(u8::MAX)]
    #[case(u16::MAX)]
    #[case(u32::MAX)]
    #[case(u64::MAX)]
    #[case(u128::MAX)]
    #[case(i8::MAX)]
    #[case(i16::MAX)]
    #[case(i32::MAX)]
    #[case(i64::MAX)]
    #[case(i128::MAX)]
    #[case(i256::MAX)]
    fn test_big_cast_identity<T: BigCast + Eq + Debug + Copy>(#[case] n: T) {
        assert_eq!(<T as BigCast>::from(n).unwrap(), n);
    }

    macro_rules! test_big_cast_overflow {
        ($name:ident, $src:ty => $dst:ty, $max:expr, $one:expr) => {
            #[test]
            fn $name() {
                // lossless upcast of max
                let v = <$dst as BigCast>::from($max).unwrap();
                // Downcast must be lossless.
                assert_eq!(<$src as BigCast>::from(v), Some($max));

                // add one -> out of the bounds of the lower type
                let v = v + $one;
                assert_eq!(<$src as BigCast>::from(v), None);
            }
        };
    }

    // Signed types
    test_big_cast_overflow!(test_i8_overflow, i8 => i16, i8::MAX, 1i16);
    test_big_cast_overflow!(test_i16_overflow, i16 => i32, i16::MAX, 1i32);
    test_big_cast_overflow!(test_i32_overflow, i32 => i64, i32::MAX, 1i64);
    test_big_cast_overflow!(test_i64_overflow, i64 => i128, i64::MAX, 1i128);
    test_big_cast_overflow!(test_i128_overflow, i128 => i256, i128::MAX, i256::ONE);

    // Unsigned types
    test_big_cast_overflow!(test_u8_overflow, u8 => u16, u8::MAX, 1u16);
    test_big_cast_overflow!(test_u16_overflow, u16 => u32, u16::MAX, 1u32);
    test_big_cast_overflow!(test_u32_overflow, u32 => u64, u32::MAX, 1u64);
    test_big_cast_overflow!(test_u64_overflow, u64 => u128, u64::MAX, 1u128);
}
