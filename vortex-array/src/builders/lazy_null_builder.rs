// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferAllocatorRef;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_mask::Mask;

use crate::dtype::Nullability;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::Nullability::Nullable;
use crate::validity::Validity;

/// This is borrowed from arrow's null buffer builder, however we expose a `append_buffer`
/// method to append a boolean buffer directly.
pub struct LazyBitBufferBuilder {
    inner: Option<BitBufferMut>,
    len: usize,
    capacity: usize,
    allocator: BufferAllocatorRef,
}

impl LazyBitBufferBuilder {
    /// Creates a new empty builder.
    /// `capacity` is the number of bits in the null buffer.
    pub fn new(capacity: usize, allocator: BufferAllocatorRef) -> Self {
        Self {
            inner: None,
            len: 0,
            capacity,
            allocator,
        }
    }

    /// Appends `n` non-null values to the builder.
    #[inline]
    pub fn append_n_non_nulls(&mut self, n: usize) {
        if let Some(buf) = self.inner.as_mut() {
            buf.append_n(true, n)
        } else {
            self.len += n;
        }
    }

    /// Appends a single non-null value to the builder.
    #[inline]
    pub fn append_non_null(&mut self) {
        if let Some(buf) = self.inner.as_mut() {
            buf.append(true)
        } else {
            self.len += 1;
        }
    }

    /// Appends `n` null values to the builder.
    #[inline]
    pub fn append_n_nulls(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        self.materialize_if_needed();
        self.inner
            .as_mut()
            .vortex_expect("cannot append null to non-nullable builder")
            .append_n(false, n);
    }

    /// Appends a single null value to the builder.
    #[inline]
    pub fn append_null(&mut self) {
        self.materialize_if_needed();
        self.inner
            .as_mut()
            .vortex_expect("cannot append null to non-nullable builder")
            .append(false);
    }

    /// Appends values from a boolean buffer where `true` indicates non-null.
    #[inline]
    pub fn append_buffer(&mut self, bool_buffer: &BitBuffer) {
        self.materialize_if_needed();
        self.inner
            .as_mut()
            .vortex_expect("buffer just materialized")
            .append_buffer(bool_buffer);
    }

    /// Appends values from a validity mask.
    ///
    /// Takes the mask by reference: the `Mask::Values` case copies the underlying buffer into the
    /// running null buffer, so there is nothing to gain from owning the mask.
    pub fn append_validity_mask(&mut self, validity_mask: &Mask) {
        match validity_mask {
            Mask::AllTrue(len) => self.append_n_non_nulls(*len),
            Mask::AllFalse(len) => self.append_n_nulls(*len),
            Mask::Values(is_valid) => self.append_buffer(is_valid.bit_buffer()),
        }
    }

    /// Sets the validity bit at the given index.
    pub fn set_bit(&mut self, index: usize, v: bool) {
        if self.inner.is_none() && v {
            assert!(index < self.len, "index {index} exceeds len {}", self.len);
            return;
        }
        self.materialize_if_needed();
        self.inner
            .as_mut()
            .vortex_expect("buffer just materialized")
            .set_to(index, v);
    }

    /// Truncates the builder to `len` entries. No-op if `len >= self.len()`.
    pub fn truncate(&mut self, len: usize) {
        if let Some(buf) = self.inner.as_mut() {
            buf.truncate(len);
        } else {
            self.len = self.len.min(len);
        }
    }

    /// Returns the current length of the builder.
    /// Whether no entries have been appended.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        // self.len is the length of the builder if the inner buffer is not materialized
        self.inner.as_ref().map(|i| i.len()).unwrap_or(self.len)
    }

    /// The validity bits appended so far, or `None` when every entry is valid.
    pub fn finish(&mut self) -> Option<BitBuffer> {
        self.len = 0;
        self.inner.take().map(|b| b.freeze())
    }

    /// Finishes the builder and returns a `Validity` based on the given nullability.
    pub fn finish_with_nullability(&mut self, nullability: Nullability) -> Validity {
        let nulls = self.finish();

        match (nullability, nulls) {
            (NonNullable, None) => Validity::NonNullable,
            (NonNullable, Some(arr)) if arr.true_count() == arr.len() => Validity::NonNullable,
            (Nullable, None) => Validity::AllValid,
            (Nullable, Some(arr)) => Validity::from(arr),
            (NonNullable, Some(_)) => vortex_panic!("Invalid nullability/nulls combination"),
        }
    }

    /// Ensures the builder can hold `additional` extra values.
    pub fn reserve_exact(&mut self, additional: usize) {
        if let Some(bits) = &mut self.inner {
            bits.reserve(additional);
            return;
        }

        let required_capacity = self
            .len
            .checked_add(additional)
            .vortex_expect("validity buffer capacity overflow");
        self.capacity = self.capacity.max(required_capacity);
    }

    fn materialize_if_needed(&mut self) {
        if self.inner.is_none() {
            self.materialize()
        }
    }

    // This only happens once per builder
    #[cold]
    #[inline(never)]
    fn materialize(&mut self) {
        if self.inner.is_none() {
            let mut bit_mut =
                BitBufferMut::with_capacity_in(self.len.max(self.capacity), self.allocator.clone());
            bit_mut.append_n(true, self.len);
            self.inner = Some(bit_mut);
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::BufferAllocatorRef;

    use super::LazyBitBufferBuilder;
    use crate::dtype::Nullability::NonNullable;
    use crate::validity::Validity;

    #[rstest]
    #[case::all_true_buffer(false)]
    #[case::cleared_with_set_bit(true)]
    fn test_finish_non_nullable_with_materialized_all_true_bits(#[case] via_set_bit: bool) {
        let mut builder = LazyBitBufferBuilder::new(4, BufferAllocatorRef::statically_allocated());
        if via_set_bit {
            builder.append_n_nulls(2);
            builder.set_bit(0, true);
            builder.set_bit(1, true);
        } else {
            builder.append_buffer(&BitBuffer::new_set(3));
        }
        assert!(matches!(
            builder.finish_with_nullability(NonNullable),
            Validity::NonNullable
        ));
    }
}
