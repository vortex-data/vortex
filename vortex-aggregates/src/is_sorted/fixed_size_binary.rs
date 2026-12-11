// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic sortedness for fixed-size binary arrays.
//!
//! At width zero the validity mask determines order because all non-null rows are equal.

use std::ops::Range;

use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::byte_rows_sorted;
use crate::is_sorted::IsSortedOptions;
use crate::is_sorted::NullOrder;

/// Check whether fixed-size binary values are sorted by byte.
pub(super) fn check_fixed_size_binary_sorted(
    array: &FixedSizeBinaryArray,
    options: &IsSortedOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    if validity.all_false() {
        return Ok(!options.strict || validity.len() < 2);
    }

    let byte_width = array.byte_width() as usize;
    if byte_width == 0 {
        return Ok(zero_width_rows_are_sorted(&validity, options));
    }

    let bytes = array.buffer_handle().try_to_host_sync()?;
    Ok(byte_rows_sorted(
        |range: Range<usize>| {
            bytes[range.start * byte_width..range.end * byte_width].chunks_exact(byte_width)
        },
        &validity,
        options,
    ))
}

fn zero_width_rows_are_sorted(validity: &Mask, options: &IsSortedOptions) -> bool {
    let nulls = validity.false_count();
    let valid = validity.true_count();

    // All values are equal, so the valid rows must be grouped where the null order puts them.
    let grouped = match options.null_order {
        NullOrder::First => validity.first().is_none_or(|first| first == nulls),
        NullOrder::Last => validity.last().is_none_or(|last| last + 1 == valid),
    };

    // Strict order allows at most one null and one value.
    grouped && (!options.strict || (nulls <= 1 && valid <= 1))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::test_harness::DeviceBytes;
    use vortex_array::validity::Validity;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_sorted::is_sorted;
    use crate::is_sorted::is_strict_sorted;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[vortex_hegel::test(test_cases = 16)]
    fn test_fixed_size_binary_order_and_fill(tc: TestCase) {
        let byte_width = tc.draw(gs::sampled_from(&[0u32, 1, 3, 16]));
        let value = gs::vecs(gs::integers::<u8>())
            .min_size(byte_width as usize)
            .max_size(byte_width as usize);
        let mut rows = tc.draw(gs::vecs(gs::optional(value)).max_size(24));
        if tc.draw(gs::booleans()) {
            rows.sort_unstable();
        }

        let split = tc.draw(gs::integers::<usize>().max_value(rows.len()));
        check_fixed_size_binary_order_and_fill(byte_width, &rows, split)
            .vortex_expect("check fixed-size binary order and fill");
    }

    /// Compares dense and chunked ordering against the order of optional byte vectors.
    fn check_fixed_size_binary_order_and_fill(
        byte_width: u32,
        rows: &[Option<Vec<u8>>],
        split: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let make_array = |rows: &[Option<Vec<u8>>]| {
            FixedSizeBinaryArray::from_option_iter(rows.iter().map(Option::as_deref), byte_width)
                .into_array()
        };
        let array = make_array(rows);
        let chunked = ChunkedArray::try_new(
            [make_array(&rows[..split]), make_array(&rows[split..])],
            array.dtype().clone(),
        )?
        .into_array();

        let make_scalar = |bytes: &[u8]| {
            Scalar::fixed_size_binary(ByteBuffer::copy_from(bytes), Nullability::NonNullable)
        };
        let expected_sorted = rows.windows(2).all(|pair| pair[0] <= pair[1]);
        let expected_strictly_sorted = rows.windows(2).all(|pair| pair[0] < pair[1]);

        for input in [&array, &chunked] {
            assert_eq!(is_sorted(input, &mut ctx)?, expected_sorted);
            assert_eq!(is_strict_sorted(input, &mut ctx)?, expected_strictly_sorted);
        }

        let fill = vec![0xfe; byte_width as usize];
        let expected = FixedSizeBinaryArray::from_iter(
            rows.iter().map(|value| value.as_deref().unwrap_or(&fill)),
            byte_width,
        );
        assert_arrays_eq!(chunked.fill_null(make_scalar(&fill))?, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_fixed_size_binary_sorted_on_device() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = BufferHandle::new_device(Arc::new(DeviceBytes {
            bytes: ByteBuffer::copy_from(b"abcdef"),
            fail_copy: false,
        }));
        let array = FixedSizeBinaryArray::try_new_handle(values, 3, Validity::NonNullable, 2)?;

        assert!(is_strict_sorted(&array.into_array(), &mut ctx)?);

        Ok(())
    }

    #[test]
    fn test_fixed_size_binary_all_null_sorted_without_device_copy() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = BufferHandle::new_device(Arc::new(DeviceBytes {
            bytes: ByteBuffer::copy_from(b"abcdef"),
            fail_copy: true,
        }));
        let array =
            FixedSizeBinaryArray::try_new_handle(values, 3, Validity::AllInvalid, 2)?.into_array();

        assert!(is_sorted(&array, &mut ctx)?);
        assert!(!is_strict_sorted(&array, &mut ctx)?);
        Ok(())
    }
}
