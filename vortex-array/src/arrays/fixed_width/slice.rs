// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared metadata-only slicing for fixed-width canonical arrays.

use std::ops::Range;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::FixedWidthArray;
use super::array::validate_validity;
use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::slice::SliceReduce;

impl<V: FixedWidthArray> SliceReduce for V {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        vortex_ensure!(
            range.start < range.end && range.end <= array.len(),
            "Slice range must be non-empty and within {} rows, got {range:?}",
            array.len(),
        );

        let byte_width = V::byte_width(array);
        let byte_range = range.start * byte_width..range.end * byte_width;
        let buffer = V::buffer_handle(array);
        let values = if buffer.alignment().is_offset_aligned(byte_range.start) {
            buffer.slice(byte_range)
        } else {
            // This row boundary satisfies the required alignment but not the declared alignment.
            buffer
                .clone()
                .ensure_aligned(V::required_alignment(array))?
                .slice(byte_range)
        };

        let len = range.len();
        let validity = array.validity()?.slice(range)?;
        validate_validity(&validity, len)?;

        // SAFETY: The in-bounds row slice preserves the source layout and contains `len` records.
        // The validity was sliced to the same range and checked above.
        let sliced = unsafe { V::with_buffer_handle_unchecked(array, values, len, validity)? };

        Ok(Some(sliced.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::DecimalArray;
    use crate::arrays::FixedSizeBinary;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::slice::SliceReduce;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::dtype::DecimalDType;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn overaligned_i32_bytes() -> ByteBuffer {
        let bytes: Vec<u8> = [10i32, 20, 30, 40]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();

        ByteBuffer::copy_from_aligned(&bytes, Alignment::DEFAULT_ALIGNMENT)
    }

    fn overaligned_primitive() -> VortexResult<ArrayRef> {
        Ok(PrimitiveArray::try_from_buffer_handle(
            BufferHandle::new_host(overaligned_i32_bytes()),
            PType::I32,
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn overaligned_decimal() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(5, 1);

        Ok(DecimalArray::try_new_handle(
            BufferHandle::new_host(overaligned_i32_bytes()),
            dtype.canonical_values_type(),
            dtype,
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array())
    }

    fn overaligned_fixed_size_binary() -> VortexResult<ArrayRef> {
        let values =
            ByteBuffer::copy_from_aligned(b"aaaabbbbccccdddd", Alignment::DEFAULT_ALIGNMENT);

        Ok(FixedSizeBinaryArray::try_new(values, 4, Validity::NonNullable, 4)?.into_array())
    }

    #[rstest]
    #[case::primitive(
        overaligned_primitive(),
        PrimitiveArray::from_iter([20i32, 30]).into_array(),
    )]
    #[case::decimal(
        overaligned_decimal(),
        DecimalArray::from_iter([20i32, 30], DecimalDType::new(5, 1)).into_array(),
    )]
    #[case::fixed_size_binary(
        overaligned_fixed_size_binary(),
        FixedSizeBinaryArray::from_iter([b"bbbb", b"cccc"], 4).into_array(),
    )]
    fn slice_relaxes_overaligned_buffer(
        #[case] array: VortexResult<ArrayRef>,
        #[case] expected: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let sliced = array?.slice(1..3)?;
        assert_arrays_eq!(sliced, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_slice_preserves_overalignment_at_aligned_start() -> VortexResult<()> {
        let array = overaligned_primitive()?;
        let sliced = array.slice(0..2)?.optimize_ctx(&SESSION)?;

        assert_eq!(
            sliced.as_::<Primitive>().buffer_handle().alignment(),
            Alignment::DEFAULT_ALIGNMENT,
        );

        Ok(())
    }

    #[test]
    fn test_slice_rejects_out_of_bounds_range_at_zero_width() {
        let array = FixedSizeBinaryArray::from_iter([b"", b""], 0);

        assert!(<FixedSizeBinary as SliceReduce>::slice(array.as_view(), 1..3).is_err());
    }
}
