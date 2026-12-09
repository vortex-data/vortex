// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::arrays::PrimitiveArray;
use vortex_array::match_each_ptype_width;
use vortex_buffer::match_each_power_of_two_width;
use vortex_error::VortexExpect;

/// Portable comparison width in bytes for callers that need a fixed group size.
pub const IS_CONST_LANE_WIDTH: usize = 16;

/// Checks whether every element of a nonempty slice equals the first.
#[inline]
pub fn is_constant_slice<T: Copy + PartialEq>(values: &[T]) -> bool {
    match_each_power_of_two_width!(
        size_of::<T>(),
        widths = [1, 2, 4, 8],
        |W| { is_constant_groups::<T, { IS_CONST_LANE_WIDTH / W }, { 32 / W }>(values) },
        _ => { compute_is_constant::<_, 1>(values) },
    )
}

#[inline]
fn is_constant_groups<T: Copy + PartialEq, const BASE: usize, const WIDE: usize>(
    values: &[T],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { is_constant_avx2::<T, WIDE>(values) };
    }
    compute_is_constant::<T, BASE>(values)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn is_constant_avx2<T: Copy + PartialEq, const WIDTH: usize>(values: &[T]) -> bool {
    compute_is_constant::<T, WIDTH>(values)
}

/// Checks whether every value equals the first value, comparing in groups of `WIDTH`.
///
/// Callers that require bitwise equality must pass byte records or integer bit representations.
/// The slice must be nonempty and `WIDTH` must be nonzero.
#[allow(clippy::inline_always)]
#[inline(always)]
pub fn compute_is_constant<T: Copy + PartialEq, const WIDTH: usize>(values: &[T]) -> bool {
    let first_value = values[0];
    let first_vec = &[first_value; WIDTH];

    let (chunks, remainder) = values[1..].as_chunks::<WIDTH>();
    for chunk in chunks {
        if first_vec != chunk {
            return false;
        }
    }

    for value in remainder {
        if *value != first_value {
            return false;
        }
    }

    true
}

pub(super) fn check_primitive_constant(array: &PrimitiveArray) -> bool {
    let values = array
        .buffer_handle()
        .as_host_opt()
        .vortex_expect("is_constant requires host values");

    match_each_ptype_width!(
        array.ptype(),
        |W| { is_constant_slice(values.as_slice().as_chunks::<W>().0) },
        _ => { unreachable!("primitive widths are specialized") },
    )
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::arrays::PrimitiveArray;

    use super::check_primitive_constant;

    #[rstest]
    #[case::zero(&[0], true)]
    #[case::signed_zero(&[0, 0x80000000], false)]
    #[case::infinity(&[0x7f800000], true)]
    #[case::same_nan(&[0x7fc00001], true)]
    #[case::different_nan(&[0x7fc00001, 0x7fc00002], false)]
    fn compares_stored_bits(
        #[case] bits: &[u32],
        #[case] expected: bool,
        #[values(2, 16, 17, 65)] len: usize,
    ) {
        let values = bits.iter().copied().cycle().take(len).map(f32::from_bits);
        let array = PrimitiveArray::from_iter(values);
        assert_eq!(check_primitive_constant(&array), expected);
    }
}
