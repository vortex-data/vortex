// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Masked AVX2 gathers for four- and eight-byte values.
//!
//! Masking out-of-bounds indices prevents invalid reads. The kernel combines the masks
//! across blocks so it can reject the whole gather with one check after the loop.

#![cfg(any(target_arch = "x86_64", target_arch = "x86"))]

mod gather;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86")]
use std::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as arch;

use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;

use self::arch::__m256i;
use self::arch::_mm256_and_si256;
use self::arch::_mm256_movemask_epi8;
use self::arch::_mm256_set1_epi32;
use self::gather::Avx2Gather;
use self::gather::GatherFn;
use super::FixedWidthTakeValue;
use super::take_values_scalar;
use crate::dtype::PType;
use crate::dtype::UnsignedPType;
use crate::match_each_unsigned_integer_ptype;

/// Returns the selected values in index order, or `None` if any index is out of bounds.
///
/// Falls back to [`take_values_scalar`] if AVX2 lacks a matching lane width or its signed
/// offsets cannot address every value.
///
/// # Safety
///
/// The caller must ensure the `avx2` feature is enabled.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn take_avx2<V: FixedWidthTakeValue, I: UnsignedPType>(
    buffer: &[V],
    indices: &[I],
    allocator: &BufferAllocatorRef,
) -> Option<Buffer<V>> {
    if indices.is_empty() {
        return Some(BufferMut::empty_aligned_in(Alignment::of::<V>(), allocator.clone()).freeze());
    }
    if buffer.is_empty() {
        return None;
    }

    // Each GatherFn implementation needs a concrete index type and lane width.
    macro_rules! dispatch {
        ($lane:ty) => {{
            match_each_unsigned_integer_ptype!(I::PTYPE, |Idx| {
                // SAFETY: I is sealed and dispatch on I::PTYPE selects that same type for Idx.
                let indices = unsafe { std::mem::transmute::<&[I], &[Idx]>(indices) };
                exec_take::<V, $lane, Idx, Avx2Gather>(buffer, indices, allocator)
            })
        }};
    }

    match size_of::<V>() {
        // An i32 gather would interpret a valid u32 index above i32::MAX as a negative offset.
        4 if I::PTYPE == PType::U32 && !i32_gather_can_address(buffer.len()) => {
            take_values_scalar(buffer, indices, allocator)
        }
        4 => dispatch!(u32),
        8 => dispatch!(u64),
        _ => take_values_scalar(buffer, indices, allocator),
    }
}

const fn i32_gather_can_address(values_len: usize) -> bool {
    values_len <= i32::MAX as usize + 1
}

#[inline]
#[target_feature(enable = "avx2")]
fn exec_take<Out, Lane, Idx, Gather>(
    values: &[Out],
    indices: &[Idx],
    allocator: &BufferAllocatorRef,
) -> Option<Buffer<Out>>
where
    Out: FixedWidthTakeValue,
    Idx: UnsignedPType,
    Gather: GatherFn<Idx, Lane>,
{
    assert_eq!(
        size_of::<Out>(),
        size_of::<Lane>(),
        "gather lane and output element must have the same size"
    );

    let indices_len = indices.len();
    let bound = Idx::from(values.len());
    let mut buffer = BufferMut::<Out>::with_capacity_aligned_in(
        indices_len,
        Alignment::of::<__m256i>(),
        allocator.clone(),
    );
    let buf_uninit = buffer.spare_capacity_mut();

    let mut offset = 0;
    let mut all_indices_valid = _mm256_set1_epi32(-1);
    while offset + Gather::STRIDE < indices_len {
        // SAFETY: Both slices have room for STRIDE elements, and WIDTH <= STRIDE.
        // Lane and Out have equal widths and the gather allows unaligned accesses.
        // The mask excludes out-of-bounds indices. take_avx2 ensures valid indices fit
        // the signed offsets used by AVX2.
        let valid_mask = unsafe {
            Gather::gather(
                indices.as_ptr().add(offset),
                bound,
                values.as_ptr().cast::<Lane>(),
                buf_uninit.as_mut_ptr().add(offset).cast::<Lane>(),
            )
        };
        all_indices_valid = _mm256_and_si256(all_indices_valid, valid_mask);
        offset += Gather::WIDTH;
    }

    if _mm256_movemask_epi8(all_indices_valid) != -1 {
        return None;
    }

    for (slot, index) in buf_uninit[offset..indices_len]
        .iter_mut()
        .zip(&indices[offset..])
    {
        slot.write(*values.get(index.to_usize()?)?);
    }

    // SAFETY: The mask proves that every SIMD lane copied a valid Out. The equal-length
    // tail slices ensure that the scalar loop initialized every remaining slot.
    unsafe { buffer.set_len(indices_len) };

    // Do not expose the temporary SIMD over-alignment as part of the returned buffer.
    buffer = buffer.aligned(Alignment::of::<Out>());

    Some(buffer.freeze())
}
