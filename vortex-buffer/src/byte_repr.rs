// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_buffer::i256;
use half::f16;

/// Marker trait for plain-old-data element types with a lossless, bidirectional raw-byte
/// representation.
///
/// Types implementing `ByteRepr` can be safely initialized from all-zeroes or arbitrary initialized
/// bytes (for example via [`Buffer::zeroed`](crate::Buffer::zeroed) or
/// [`Buffer::from_byte_buffer`](crate::Buffer::from_byte_buffer)) and safely exposed as a shared
/// `&[u8]` byte slice (for example via [`Buffer::as_bytes`](crate::Buffer::as_bytes) or
/// [`Buffer::into_byte_buffer`](crate::Buffer::into_byte_buffer)).
///
/// # Safety
///
/// Implementors must uphold all of the following invariants:
///
/// 1. **Every bit pattern is valid**: Every initialized byte sequence of length
///    `size_of::<Self>()` (including all-zeroes and arbitrary bytes) is a valid initialized value
///    of `Self`. Types with validity niches or invariants (such as `bool`, `char`, `NonZero*`,
///    references, or `enum`s with unused discriminants) must not implement `ByteRepr`.
/// 2. **No uninitialized padding**: Every byte in `0..size_of::<Self>()` is initialized in every
///    value of `Self` (no inter-field or trailing struct padding, and for `union`s every variant
///    initializes all `size_of::<Self>()` bytes).
/// 3. **No interior mutability**: `Self` contains no [`core::cell::UnsafeCell`] (such as `Cell` or
///    atomics), so aliasing shared `&[u8]` views across threads is sound.
pub unsafe trait ByteRepr: Copy + Send + Sync + Unpin + 'static {}

macro_rules! impl_byte_repr {
    ($($T:ty),* $(,)?) => {
        $(
            // SAFETY: Fixed-size numeric primitive with all bit patterns valid, no padding bytes,
            // and no `UnsafeCell`.
            unsafe impl ByteRepr for $T {}
        )*
    };
}

impl_byte_repr!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64,
);

// SAFETY: `half::f16` is `#[repr(transparent)]` over `u16`: all 2-byte bit patterns are valid, it
// has no padding bytes, and it contains no `UnsafeCell`.
unsafe impl ByteRepr for f16 {}

const _: () = assert!(size_of::<i256>() == 32);
// SAFETY: `arrow_buffer::i256` is a 32-byte two's-complement integer (`#[repr(C)]` over `u128` and
// `i128` / `[u8; 32]`): all 32-byte bit patterns are valid, it has no padding bytes, and it
// contains no `UnsafeCell`.
unsafe impl ByteRepr for i256 {}

// SAFETY: `()` has size 0: the empty byte sequence is valid, it has no padding bytes, and it
// contains no `UnsafeCell`. Note that `Buffer` and `BufferMut` still reject zero-sized types at
// compile time when constructing buffers.
unsafe impl ByteRepr for () {}

// SAFETY: `[T; N]` lays out `N` contiguous `T` elements (`size_of::<[T; N]>() == N * size_of::<T>()`)
// with no inter-element or trailing padding, so `T`'s validity, no-padding, and no-`UnsafeCell`
// guarantees apply to `[T; N]`.
unsafe impl<T: ByteRepr, const N: usize> ByteRepr for [T; N] {}

#[cfg(test)]
mod tests {
    use arrow_buffer::i256;
    use half::f16;

    use crate::Buffer;
    use crate::BufferMut;

    #[test]
    fn test_fixed_array_byte_repr_round_trip() {
        let zeroed = Buffer::<[u32; 4]>::zeroed(2);
        assert_eq!(zeroed.as_slice(), &[[0; 4]; 2]);
        assert_eq!(zeroed.as_bytes(), &[0u8; 32]);

        let mut nested = BufferMut::<[[u16; 2]; 2]>::zeroed(1);
        nested[0] = [[0x0102, 0x0304], [0x0506, 0x0708]];
        let bytes = nested.into_byte_buffer().freeze();
        let round_trip = Buffer::<[[u16; 2]; 2]>::from_byte_buffer(bytes);
        assert_eq!(
            round_trip.as_slice(),
            &[[[0x0102, 0x0304], [0x0506, 0x0708]]]
        );
    }

    #[test]
    fn test_f16_and_i256_byte_repr_round_trip() {
        let f16_values = [f16::from_f32(1.5), f16::from_f32(-2.25)];
        let f16_buf = Buffer::copy_from(f16_values);
        assert_eq!(f16_buf.as_bytes().len(), 4);
        let f16_rt = Buffer::<f16>::from_byte_buffer(f16_buf.into_byte_buffer());
        assert_eq!(f16_rt.as_slice(), &f16_values);

        let i256_values = [i256::MIN, i256::ZERO, i256::MAX];
        let i256_buf = Buffer::copy_from(i256_values);
        let raw = i256_buf.clone().into_bytes();
        assert_eq!(raw.len(), 96);
        let i256_rt = Buffer::<i256>::from_byte_buffer(i256_buf.into_byte_buffer());
        assert_eq!(i256_rt.as_slice(), &i256_values);
    }
}
