// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;

use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

/// The alignment of a buffer.
///
/// This type stores the base-2 exponent of a non-zero power-of-two alignment.
#[derive(Clone, Debug, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Alignment(u8);

impl Alignment {
    /// Largest alignment accepted from untrusted serialized input.
    ///
    /// This admits 64KiB page alignment, as used on some ARM systems, while bounding the extra
    /// allocation required to satisfy an alignment from untrusted input.
    pub const MAX_UNTRUSTED: Self = Alignment::new(64 * 1024);

    /// Default alignment for device-to-host buffer copies.
    pub const HOST_COPY: Self = Alignment::new(256);

    /// Default alignment for all buffers.
    ///
    /// Chosen to be larger than any SIMD register (e.g. AVX-512's 64-byte
    /// registers) so that buffers can be processed with vectorized loads/stores
    /// without alignment fixups, and to match the alignment guarantees of the
    /// CUDA allocator (256 bytes) so host buffers can be copied to/from device
    /// memory without re-alignment.
    pub const DEFAULT_ALIGNMENT: Self = Alignment::new(256);

    /// Create a new alignment.
    ///
    /// ## Panics
    ///
    /// Panics if `align` is zero or is not a power of 2.
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "usize has at most 64 bits")]
    pub const fn new(align: usize) -> Self {
        assert!(align > 0, "Alignment must be greater than 0");
        assert!(align.is_power_of_two(), "Alignment must be a power of 2");
        Self(align.trailing_zeros() as u8)
    }

    /// Create a new 1-byte alignment.
    #[inline]
    pub const fn none() -> Self {
        Self::new(1)
    }

    /// Create an alignment from the alignment of a type `T`.
    ///
    /// ## Example
    ///
    /// ```
    /// use vortex_buffer::Alignment;
    ///
    /// assert_eq!(Alignment::new(4), Alignment::of::<i32>());
    /// assert_eq!(Alignment::new(8), Alignment::of::<i64>());
    /// assert_eq!(Alignment::new(16), Alignment::of::<u128>());
    /// ```
    #[inline]
    pub const fn of<T>() -> Self {
        Self::new(align_of::<T>())
    }

    /// The largest valid alignment: the greatest power of 2 representable in a `usize`.
    pub const MAX: Alignment = Alignment::new(1 << (usize::BITS - 1));

    /// Check if `self` alignment is a "larger" than `other` alignment.
    ///
    /// ## Example
    ///
    /// ```
    /// use vortex_buffer::Alignment;
    ///
    /// let a = Alignment::new(4);
    /// let b = Alignment::new(2);
    /// assert!(a.is_aligned_to(b));
    /// assert!(!b.is_aligned_to(a));
    /// ```
    #[inline]
    pub const fn is_aligned_to(&self, other: Alignment) -> bool {
        // Since both alignments are powers of 2, divisibility is equivalent to ordering.
        self.0 >= other.0
    }

    /// Check if the given byte offset (or length) is a multiple of this alignment.
    ///
    /// ## Example
    ///
    /// ```
    /// use vortex_buffer::Alignment;
    ///
    /// let a = Alignment::new(4);
    /// assert!(a.is_offset_aligned(8));
    /// assert!(!a.is_offset_aligned(2));
    /// ```
    #[inline]
    pub const fn is_offset_aligned(&self, offset: usize) -> bool {
        // Alignment is always a power of 2, so a mask test is equivalent to `offset % self == 0`.
        offset & (self.as_usize() - 1) == 0
    }

    /// Check if the given pointer is aligned to this alignment.
    #[inline]
    pub fn is_ptr_aligned<T>(&self, ptr: *const T) -> bool {
        self.is_offset_aligned(ptr.addr())
    }

    /// The largest alignment that `offset` is a multiple of. Zero is a multiple of every
    /// alignment, so it reports [`Alignment::MAX`].
    ///
    /// ```
    /// use vortex_buffer::Alignment;
    ///
    /// assert_eq!(Alignment::of_offset(24), Alignment::new(8));
    /// assert_eq!(Alignment::of_offset(1), Alignment::none());
    /// assert_eq!(Alignment::of_offset(0), Alignment::MAX);
    /// ```
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "trailing_zeros of a non-zero usize is below usize::BITS"
    )]
    pub const fn of_offset(offset: usize) -> Self {
        Self((offset | Self::MAX.as_usize()).trailing_zeros() as u8)
    }

    /// Returns the log2 of the alignment.
    pub fn exponent(&self) -> u8 {
        self.0
    }

    /// Create from the log2 exponent of the alignment.
    ///
    /// ## Panics
    ///
    /// Panics if `1 << exponent` overflows `usize`. Use [`Self::try_from_exponent`] when parsing
    /// untrusted input.
    #[inline]
    pub const fn from_exponent(exponent: u8) -> Self {
        assert!(
            (exponent as u32) < usize::BITS,
            "Alignment exponent must fit in usize"
        );
        Self(exponent)
    }

    /// Create from the log2 exponent of the alignment, returning an error rather than panicking if
    /// `1 << exponent` would overflow `usize`.
    ///
    /// Prefer this over [`from_exponent`](Self::from_exponent) when the exponent originates from
    /// untrusted input such as a serialized file, where a too-large value must not panic.
    #[inline]
    pub fn try_from_exponent(exponent: u8) -> VortexResult<Self> {
        if u32::from(exponent) >= usize::BITS {
            vortex_bail!(
                "Alignment exponent {exponent} is too large for a {}-bit usize",
                usize::BITS
            );
        }
        Ok(Self::new(1 << exponent))
    }

    /// Create an alignment from an exponent in untrusted serialized input.
    ///
    /// In addition to rejecting exponents that do not fit in `usize`, this rejects alignments
    /// large enough to cause an unreasonable allocation when a buffer needs to be copied to
    /// satisfy the alignment.
    #[inline]
    pub fn try_from_untrusted_exponent(exponent: u8) -> VortexResult<Self> {
        let alignment = Self::try_from_exponent(exponent)?;
        if alignment > Self::MAX_UNTRUSTED {
            vortex_bail!(
                "Untrusted alignment {alignment} exceeds the {}-byte maximum",
                Self::MAX_UNTRUSTED
            );
        }
        Ok(alignment)
    }

    /// Return the alignment in bytes.
    #[inline]
    pub const fn as_usize(self) -> usize {
        1 << self.0
    }
}

impl Display for Alignment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_usize())
    }
}

impl From<usize> for Alignment {
    #[inline]
    fn from(value: usize) -> Self {
        Self::new(value)
    }
}

impl From<u16> for Alignment {
    #[inline]
    fn from(value: u16) -> Self {
        Self::new(usize::from(value))
    }
}

impl From<Alignment> for usize {
    #[inline]
    fn from(value: Alignment) -> Self {
        value.as_usize()
    }
}

impl From<Alignment> for u32 {
    #[inline]
    fn from(value: Alignment) -> Self {
        u32::try_from(value.as_usize()).vortex_expect("Alignment must fit into u32")
    }
}

impl TryFrom<u32> for Alignment {
    type Error = VortexError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        let value = usize::try_from(value)
            .map_err(|_| vortex_err!("Alignment must fit into usize, got {value}"))?;

        if value == 0 {
            return Err(vortex_err!("Alignment must be greater than 0"));
        }
        if !value.is_power_of_two() {
            return Err(vortex_err!("Alignment must be a power of 2, got {value}"));
        }

        Ok(Self::new(value))
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    #[should_panic]
    fn alignment_zero() {
        Alignment::new(0);
    }

    #[test]
    fn alignment_above_u16() {
        // 64KiB alignment (one past `u16::MAX`) is valid — common on ARM with 64K pages.
        let alignment = Alignment::new(u16::MAX as usize + 1);
        assert_eq!(alignment.as_usize(), 1 << 16);
        assert_eq!(alignment, Alignment::from_exponent(16));
    }

    #[test]
    #[should_panic]
    fn alignment_not_power_of_two() {
        Alignment::new(3);
    }

    #[test]
    fn alignment_exponent() {
        let alignment = Alignment::new(1024);
        assert_eq!(alignment.exponent(), 10);
        assert_eq!(Alignment::from_exponent(10), alignment);
    }

    #[test]
    fn is_aligned_to() {
        assert!(Alignment::new(1).is_aligned_to(Alignment::new(1)));
        assert!(Alignment::new(2).is_aligned_to(Alignment::new(1)));
        assert!(Alignment::new(4).is_aligned_to(Alignment::new(1)));
        assert!(!Alignment::new(1).is_aligned_to(Alignment::new(2)));
    }

    #[test]
    fn try_from_u32() {
        match Alignment::try_from(8u32) {
            Ok(alignment) => assert_eq!(alignment, Alignment::new(8)),
            Err(err) => panic!("unexpected error for valid alignment: {err}"),
        }
        match Alignment::try_from(1u32 << 16) {
            Ok(alignment) => assert_eq!(alignment, Alignment::new(1 << 16)),
            Err(err) => panic!("64KiB alignment should be valid: {err}"),
        }
        assert!(Alignment::try_from(0u32).is_err());
        assert!(Alignment::try_from(3u32).is_err());
    }

    #[test]
    fn try_from_exponent() {
        match Alignment::try_from_exponent(10) {
            Ok(alignment) => assert_eq!(alignment, Alignment::new(1024)),
            Err(err) => panic!("valid exponent should succeed: {err}"),
        }
        // Exponents whose `1 << exponent` would overflow a usize must error rather than panic.
        // 64 is `>= usize::BITS` on both 32- and 64-bit targets.
        assert!(Alignment::try_from_exponent(64).is_err());
        assert!(Alignment::try_from_exponent(u8::MAX).is_err());
    }

    #[test]
    fn try_from_untrusted_exponent() {
        assert_eq!(
            Alignment::try_from_untrusted_exponent(16).unwrap(),
            Alignment::new(64 * 1024)
        );
        assert!(Alignment::try_from_untrusted_exponent(17).is_err());
        assert!(Alignment::try_from_untrusted_exponent(u8::MAX).is_err());
    }

    #[test]
    fn into_u32() {
        let alignment = Alignment::new(64);
        assert_eq!(u32::from(alignment), 64u32);
    }

    #[test]
    fn of_offset_boundaries() {
        assert_eq!(Alignment::of_offset(0), Alignment::MAX);
        assert_eq!(Alignment::of_offset(1), Alignment::none());
        assert_eq!(Alignment::of_offset(24), Alignment::new(8));
        assert_eq!(Alignment::of_offset(usize::MAX), Alignment::none());
        assert_eq!(
            Alignment::of_offset(Alignment::MAX.as_usize()),
            Alignment::MAX
        );
    }
}
