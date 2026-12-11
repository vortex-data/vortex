// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;

use crate::dtype::IntegerPType;

#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn take_values_scalar<T: Copy, I: IntegerPType>(
    values: &[T],
    indices: &[I],
    allocator: &BufferAllocatorRef,
) -> Option<Buffer<T>> {
    // The explicit pointer loop keeps the source length in a register and avoids a capacity check
    // for every output value.
    let mut result = BufferMut::with_capacity_in(indices.len(), allocator.clone());
    let result_ptr = result.spare_capacity_mut().as_mut_ptr().cast::<T>();

    for (output_index, index) in indices.iter().enumerate() {
        let value = *values.get(index.to_usize()?)?;
        // SAFETY: `indices.len()` elements were reserved and each output position is written once.
        unsafe { result_ptr.add(output_index).write(value) };
    }

    // SAFETY: the loop initialized every element in the reserved output range.
    unsafe { result.set_len(indices.len()) };
    Some(result.freeze())
}
