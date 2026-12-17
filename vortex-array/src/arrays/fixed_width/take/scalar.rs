// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;

use crate::dtype::UnsignedPType;

#[allow(clippy::inline_always)]
#[inline(always)]
pub(super) fn take_values_scalar<T: Copy, I: UnsignedPType>(
    values: &[T],
    indices: &[I],
    allocator: &BufferAllocatorRef,
) -> Option<Buffer<T>> {
    let mut result = BufferMut::with_capacity_in(indices.len(), allocator.clone());
    let output = &mut result.spare_capacity_mut()[..indices.len()];
    for (slot, index) in output.iter_mut().zip(indices) {
        slot.write(*values.get(index.to_usize()?)?);
    }

    // SAFETY: The slices have equal lengths. A failed lookup returns before setting the length.
    unsafe { result.set_len(indices.len()) };
    Some(result.freeze())
}
