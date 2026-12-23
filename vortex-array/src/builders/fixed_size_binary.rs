// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;

use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_mask::MaskValues;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::filter::append_filtered_records;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::DEFAULT_BUILDER_CAPACITY;
use crate::builders::LazyBitBufferBuilder;
use crate::canonical::Canonical;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::scalar::Scalar;

/// Builds a [`FixedSizeBinaryArray`] one value at a time.
pub struct FixedSizeBinaryBuilder {
    dtype: DType,
    /// The byte width of `dtype`, kept as a `usize` for buffer offsets.
    byte_width: usize,
    /// The number of rows. The values cannot give it, because zero-width rows take no bytes.
    len: usize,
    values: ByteBufferMut,
    nulls: LazyBitBufferBuilder,
}

impl FixedSizeBinaryBuilder {
    /// Creates a builder for values of `byte_width` bytes.
    pub fn new_in(
        byte_width: u32,
        nullability: Nullability,
        allocator: &BufferAllocatorRef,
    ) -> Self {
        Self::with_capacity_in(DEFAULT_BUILDER_CAPACITY, byte_width, nullability, allocator)
    }

    /// Creates a builder for values of `byte_width` bytes with room for `capacity` rows.
    ///
    /// # Panics
    ///
    /// Panics if the requested capacity cannot fit in a buffer.
    pub fn with_capacity_in(
        capacity: usize,
        byte_width: u32,
        nullability: Nullability,
        allocator: &BufferAllocatorRef,
    ) -> Self {
        let width = byte_width as usize;
        Self {
            dtype: DType::FixedSizeBinary(byte_width, nullability),
            byte_width: width,
            len: 0,
            values: FixedSizeBinaryArray::allocate_values(
                FixedSizeBinaryArray::checked_values_len(capacity, byte_width)
                    .vortex_expect("fixed-size binary builder capacity overflow"),
                byte_width,
                allocator.clone(),
            ),
            nulls: LazyBitBufferBuilder::new(capacity, allocator.clone()),
        }
    }

    /// Returns the number of bytes in each value.
    pub fn byte_width(&self) -> u32 {
        match self.dtype {
            DType::FixedSizeBinary(byte_width, _) => byte_width,
            _ => unreachable!("FixedSizeBinaryBuilder requires a fixed-size binary dtype"),
        }
    }

    /// Appends one non-null value.
    ///
    /// # Panics
    ///
    /// Panics if `value` does not have exactly the builder's byte width, or if the builder
    /// cannot represent another row.
    pub fn append_value(&mut self, value: impl AsRef<[u8]>) {
        let value = value.as_ref();
        assert_eq!(
            value.len(),
            self.byte_width,
            "fixed-size binary values must have {} bytes, got {}",
            self.byte_width,
            value.len(),
        );
        let new_len = self.checked_new_len(1).vortex_expect("append is too large");
        self.values.extend_from_slice(value);
        self.len = new_len;
        self.nulls.append_non_null();
    }

    /// Appends an optional value, as a null when `value` is `None`.
    ///
    /// # Panics
    ///
    /// Panics if a present value has the wrong byte width, a null is appended to a non-nullable
    /// builder, or the builder cannot represent another row.
    pub fn append_option(&mut self, value: Option<impl AsRef<[u8]>>) {
        match value {
            Some(value) => self.append_value(value),
            None => self.append_null(),
        }
    }

    pub(crate) fn append_filtered(
        &mut self,
        values: &[u8],
        selection: &MaskValues,
        validity: &Mask,
    ) {
        debug_assert_eq!(selection.true_count(), validity.len());
        let new_len = self
            .checked_new_len(selection.true_count())
            .vortex_expect("append is too large");
        append_filtered_records(values, self.byte_width, selection, &mut self.values);
        self.len = new_len;
        self.nulls.append_validity_mask(validity);
    }

    pub(crate) fn append_fixed_size_binary_array(
        &mut self,
        array: ArrayView<'_, FixedSizeBinary>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        vortex_ensure_eq!(
            array.byte_width(),
            self.byte_width(),
            "FixedSizeBinaryBuilder received an array of another byte width"
        );

        let new_len = self.checked_new_len(array.len())?;
        let mask = array.validity()?.execute_mask(array.len(), ctx)?;
        self.values.extend_from_slice(array.values().as_slice());
        self.len = new_len;
        self.nulls.append_validity_mask(&mask);

        Ok(())
    }

    /// Checks the combined row and byte counts so callers can compute the added byte count.
    fn checked_new_len(&self, additional_rows: usize) -> VortexResult<usize> {
        let new_len = self.len.checked_add(additional_rows).ok_or_else(|| {
            vortex_err!(
                "fixed-size binary row count must fit in usize, got {} rows plus {additional_rows}",
                self.len
            )
        })?;
        FixedSizeBinaryArray::checked_values_len(new_len, self.byte_width())?;
        Ok(new_len)
    }

    fn append_zeroed_payload(&mut self, n: usize) {
        let new_len = self.checked_new_len(n).vortex_expect("append is too large");
        self.values.push_n(0, n * self.byte_width);
        self.len = new_len;
    }

    /// Finishes the builder into a [`FixedSizeBinaryArray`], leaving it empty.
    pub fn finish_into_fixed_size_binary(&mut self) -> FixedSizeBinaryArray {
        let validity = self.nulls.finish_with_nullability(self.dtype.nullability());
        let values = self.values.take().freeze();
        let len = std::mem::take(&mut self.len);

        FixedSizeBinaryArray::try_new(values, self.byte_width(), validity, len)
            .vortex_expect("each append adds `byte_width` bytes and one validity bit per row")
    }
}

impl ArrayBuilder for FixedSizeBinaryBuilder {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn len(&self) -> usize {
        self.len
    }

    fn append_zeros(&mut self, n: usize) {
        self.append_zeroed_payload(n);
        self.nulls.append_n_non_nulls(n);
    }

    unsafe fn append_nulls_unchecked(&mut self, n: usize) {
        self.append_zeroed_payload(n);
        self.nulls.append_n_nulls(n);
    }

    fn append_scalar(&mut self, scalar: &Scalar) -> VortexResult<()> {
        vortex_ensure_eq!(
            scalar.dtype(),
            self.dtype(),
            "FixedSizeBinaryBuilder received a scalar with the wrong dtype"
        );
        self.checked_new_len(1)?;

        match scalar.as_binary().value() {
            None => self.append_null(),
            Some(value) => self.append_value(value),
        }

        Ok(())
    }

    fn reserve_exact(&mut self, additional: usize) {
        self.checked_new_len(additional)
            .vortex_expect("reserve is too large");
        self.values.reserve(additional * self.byte_width);
        self.nulls.reserve_exact(additional);
    }

    fn finish(&mut self) -> ArrayRef {
        self.finish_into_fixed_size_binary().into_array()
    }

    fn finish_into_canonical(&mut self, _ctx: &mut ExecutionCtx) -> Canonical {
        Canonical::FixedSizeBinary(self.finish_into_fixed_size_binary())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::BufferAllocatorRef;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::assert_arrays_eq;
    use crate::builders::ArrayBuilder;
    use crate::builders::FixedSizeBinaryBuilder;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn builder(byte_width: u32, nullability: Nullability) -> FixedSizeBinaryBuilder {
        FixedSizeBinaryBuilder::new_in(byte_width, nullability, BufferAllocatorRef::static_ref())
    }

    #[test]
    #[should_panic(expected = "append is too large")]
    fn test_zero_width_rejects_row_count_overflow() {
        let mut builder = builder(0, Nullability::NonNullable);
        builder.append_zeros(1);
        builder.append_zeros(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "reserve is too large")]
    fn test_builder_rejects_byte_count_overflow() {
        let mut builder = builder(2, Nullability::NonNullable);
        builder.append_zeros(1);
        builder.reserve_exact(usize::MAX / 2);
    }

    #[test]
    fn appends_values_and_options() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = builder(2, Nullability::Nullable);
        builder.append_value(b"ab");
        builder.append_option(None::<&[u8]>);
        builder.append_option(Some(b"cd"));

        let expected = FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None, Some(b"cd")], 2);
        assert_arrays_eq!(builder.finish(), expected, &mut ctx);
        assert!(builder.is_empty());
    }

    #[test]
    fn extends_from_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let source = FixedSizeBinaryArray::from_option_iter([Some(b"xyz"), None, Some(b"123")], 3);
        let mut builder = builder(3, Nullability::Nullable);
        builder.append_value(b"abc");
        source
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;

        let expected = FixedSizeBinaryArray::from_option_iter(
            [Some(b"abc"), Some(b"xyz"), None, Some(b"123")],
            3,
        );
        assert_arrays_eq!(builder.finish(), expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn rejects_scalar_of_other_byte_width() {
        let error = builder(3, Nullability::NonNullable)
            .append_scalar(&Scalar::fixed_size_binary(
                b"ab".to_vec(),
                Nullability::NonNullable,
            ))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("FixedSizeBinaryBuilder received a scalar with the wrong dtype"),
            "{error}"
        );
    }

    #[rstest]
    #[case::nullable(Nullability::Nullable)]
    #[case::non_nullable(Nullability::NonNullable)]
    fn zero_width_counts_rows(#[case] nullability: Nullability) {
        let mut builder = builder(0, nullability);
        builder.append_value(b"");
        builder.append_defaults(2);
        let array = builder.finish();
        assert_eq!(array.len(), 3);
        assert_eq!(array.dtype(), &DType::FixedSizeBinary(0, nullability));
    }

    #[test]
    #[should_panic(expected = "fixed-size binary values must have 2 bytes, got 1")]
    fn append_value_checks_width() {
        builder(2, Nullability::NonNullable).append_value(b"a");
    }

    #[test]
    fn preserves_required_alignment_across_growth_and_reuse() {
        let width = 256u32;
        let allocator = BufferAllocatorRef::statically_allocated();
        let mut builder = FixedSizeBinaryBuilder::with_capacity_in(
            0,
            width,
            Nullability::NonNullable,
            &allocator,
        );
        let value = [0xABu8; 256];
        for _ in 0..8 {
            builder.append_value(value);
        }
        let first = builder.finish_into_fixed_size_binary();
        assert_eq!(first.len(), 8);

        for _ in 0..8 {
            builder.append_value(value);
        }
        let second = builder.finish_into_fixed_size_binary();
        assert_eq!(second.len(), 8);
    }
}
