// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Gathers one-byte values with `u8` indices.
//!
//! The SIMD path in [`try_take_bytes`] processes 64 indices at a time for tables of up to
//! 32 bytes. Shorter inputs and larger tables use [`take_values_fallback`].

use std::mem::MaybeUninit;
use std::slice;

use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::try_take_bytes;

use super::FixedWidthTakeValue;
use super::take_values_fallback;
use crate::dtype::PType;
use crate::dtype::UnsignedPType;

// SAFETY: u8 has no padding or uninitialized bytes.
unsafe impl FixedWidthTakeValue for u8 {
    fn take<I: UnsignedPType>(
        values: &[Self],
        indices: &[I],
        allocator: &BufferAllocatorRef,
    ) -> Option<Buffer<Self>> {
        take(values, indices, allocator)
    }
}

// SAFETY: i8 has no padding or uninitialized bytes.
unsafe impl FixedWidthTakeValue for i8 {
    fn take<I: UnsignedPType>(
        values: &[Self],
        indices: &[I],
        allocator: &BufferAllocatorRef,
    ) -> Option<Buffer<Self>> {
        take(values, indices, allocator)
    }
}

// SAFETY: Byte arrays have no padding and every byte is initialized.
unsafe impl<const N: usize> FixedWidthTakeValue for [u8; N] {
    fn take<I: UnsignedPType>(
        values: &[Self],
        indices: &[I],
        allocator: &BufferAllocatorRef,
    ) -> Option<Buffer<Self>> {
        take(values, indices, allocator)
    }
}

fn take<T: FixedWidthTakeValue, I: UnsignedPType>(
    values: &[T],
    indices: &[I],
    allocator: &BufferAllocatorRef,
) -> Option<Buffer<T>> {
    if I::PTYPE != PType::U8
        || values.is_empty()
        || values.len() > 32
        || size_of::<T>() != 1
        || indices.len() < 64
    {
        return take_values_fallback(values, indices, allocator);
    }

    // SAFETY: The sealed index type with PType::U8 is u8.
    let indices: &[u8] = unsafe { slice::from_raw_parts(indices.as_ptr().cast(), indices.len()) };

    // SAFETY: T is one byte wide and FixedWidthTakeValue guarantees that it is initialized.
    let table: &[u8] = unsafe { slice::from_raw_parts(values.as_ptr().cast(), values.len()) };

    let mut output = BufferMut::<T>::with_capacity_in(indices.len(), allocator.clone());

    let spare = output
        .spare_capacity_mut()
        .as_mut_ptr()
        .cast::<MaybeUninit<u8>>();
    // SAFETY: The allocation has space for indices.len() one-byte values and is exclusively held.
    let spare = unsafe { slice::from_raw_parts_mut(spare, indices.len()) };
    try_take_bytes(table, indices, spare).ok()?;

    // SAFETY: try_take_bytes succeeded, so each slot holds a byte copied from a valid `T`.
    unsafe { output.set_len(indices.len()) };
    Some(output.freeze())
}
