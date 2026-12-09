// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_buffer::BooleanBuffer;
use arrow_buffer::NullBuffer;
use vortex_array::ExecutionCtx;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_mask::Mask;

/// Converts a [`Validity`] to an Arrow [`NullBuffer`], executing the validity array if needed.
pub fn to_arrow_null_buffer(
    validity: Validity,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<NullBuffer>> {
    Ok(match validity {
        Validity::NonNullable | Validity::AllValid => None,
        Validity::AllInvalid => Some(NullBuffer::new_null(len)),
        Validity::Array(array) => to_null_buffer(array.execute::<Mask>(ctx)?),
    })
}

/// Converts a mask to a null buffer.
pub fn to_null_buffer(mask: Mask) -> Option<NullBuffer> {
    match mask {
        Mask::AllTrue(_) => None,
        Mask::AllFalse(l) => Some(NullBuffer::new_null(l)),
        Mask::Values(values) => {
            let bits = values.bit_buffer();
            let byte_len = (bits.offset() + bits.len()).div_ceil(8);
            // Copy at most one eighth of a backing larger than 4 KiB to avoid pinning read buffers.
            let buffer = if bits
                .inner()
                .allocation_size()
                .is_some_and(|size| size > byte_len.saturating_mul(8).max(4096))
            {
                BooleanBuffer::new(
                    arrow_buffer::Buffer::from(&bits.inner().as_slice()[..byte_len]),
                    bits.offset(),
                    bits.len(),
                )
            } else {
                BooleanBuffer::from(bits.clone())
            };
            let null_count = bits.len() - values.true_count();
            // SAFETY: both buffer paths preserve the bits whose true count is cached by the mask.
            Some(unsafe { NullBuffer::new_unchecked(buffer, null_count) })
        }
    }
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::ByteBuffer;
    use vortex_mask::Mask;

    use crate::null_buffer::to_null_buffer;

    #[vortex_hegel::test]
    fn exported_mask_preserves_bits_and_null_count(tc: TestCase) {
        let mut bytes = tc.draw(gs::vecs(gs::integers::<u8>()).max_size(256));
        match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => bytes.fill(0),
            1 => bytes.fill(u8::MAX),
            _ => {}
        }
        let source_len = bytes.len() * 8;
        let offset = tc.draw(gs::integers::<usize>().max_value(source_len.min(63)));
        let end = tc.draw(gs::integers::<usize>().max_value(source_len - offset));
        let start = tc.draw(gs::integers::<usize>().max_value(end));
        let expected: Vec<bool> = (offset + start..offset + end)
            .map(|i| bytes[i / 8] & (1 << (i % 8)) != 0)
            .collect();
        let expected_nulls = expected.iter().filter(|&&valid| !valid).count();
        let backing_len = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => bytes.len(),
            1 => 4096,
            2 => 4097,
            _ => 8192,
        };
        bytes.resize(backing_len, 0);
        let buffer = if tc.draw(gs::booleans()) {
            ByteBuffer::from_arrow_buffer(arrow_buffer::Buffer::from_vec(bytes), Alignment::none())
        } else {
            ByteBuffer::from(bytes)
        };
        let bits = BitBuffer::new(buffer, source_len).slice(offset..source_len);
        let mask = Mask::from_buffer(bits).slice(start..end);
        let exported = to_null_buffer(mask);
        assert_eq!(
            exported.as_ref().map_or(0, |b| b.null_count()),
            expected_nulls
        );
        let actual = exported.map_or_else(|| vec![true; end - start], |b| b.iter().collect());
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_mask_to_null_buffer() {
        let all_true = Mask::new_true(5);
        assert!(to_null_buffer(all_true).is_none());

        let all_false = Mask::new_false(5);
        let null_buffer = to_null_buffer(all_false).unwrap();
        assert_eq!(null_buffer.iter().collect::<Vec<_>>(), [false; 5]);
        assert_eq!(null_buffer.null_count(), 5);

        let values = Mask::from_buffer(BitBuffer::from_iter([true, false, true, false, true]));
        let null_buffer = to_null_buffer(values).unwrap();
        assert_eq!(null_buffer.null_count(), 2);
        assert_eq!(
            null_buffer.iter().collect::<Vec<_>>(),
            [true, false, true, false, true]
        );
    }

    #[rstest]
    #[case(4096, 5, false)]
    #[case(4097, 5, true)]
    #[case(8192, 1023 * 8, true)]
    #[case(8192, 1024 * 8, false)]
    #[case(8192, 1025 * 8, false)]
    fn test_mask_backing_compaction(
        #[case] backing_bytes: usize,
        #[case] len: usize,
        #[case] copied: bool,
        #[values(false, true)] arrow_backed: bool,
    ) {
        let bytes = vec![0b1010_0110; backing_bytes];
        let buffer = if arrow_backed {
            ByteBuffer::from_arrow_buffer(arrow_buffer::Buffer::from_vec(bytes), Alignment::none())
        } else {
            ByteBuffer::from(bytes)
        };
        let bits = BitBuffer::new_with_offset(buffer, len, 24);
        let ptr = bits.inner().as_ptr();
        let exported = to_null_buffer(Mask::from_buffer(bits)).unwrap();
        assert_eq!(exported.inner().inner().as_ptr() != ptr, copied);
        assert_eq!(exported.len(), len);
        let expected_nulls = (0..len)
            .filter(|i| 0b1010_0110 & (1 << (i % 8)) == 0)
            .count();
        assert_eq!(exported.null_count(), expected_nulls);
        for (i, valid) in exported.iter().enumerate() {
            assert_eq!(valid, 0b1010_0110 & (1 << (i % 8)) != 0);
        }
    }

    #[rstest]
    fn test_compacted_masks_preserve_sliced_bits(#[values(false, true)] arrow_backed: bool) {
        for offset in 0..16 {
            for len in 0..130 {
                let bytes: Vec<u8> = (0..=u8::MAX)
                    .cycle()
                    .take(8192)
                    .map(|i| i.wrapping_mul(37).wrapping_add(19))
                    .collect();
                let expected: Vec<bool> = (offset..offset + len)
                    .map(|i| bytes[i / 8] & (1 << (i % 8)) != 0)
                    .collect();
                let buffer = if arrow_backed {
                    ByteBuffer::from_arrow_buffer(
                        arrow_buffer::Buffer::from_vec(bytes),
                        Alignment::none(),
                    )
                } else {
                    ByteBuffer::from(bytes)
                };
                let mask =
                    Mask::from_buffer(BitBuffer::new(buffer, 8192 * 8)).slice(offset..offset + len);
                let expected_nulls = expected.iter().filter(|&&valid| !valid).count();
                let exported = to_null_buffer(mask);
                assert_eq!(
                    exported.as_ref().map_or(0, |b| b.null_count()),
                    expected_nulls
                );
                let actual = exported.map_or_else(|| vec![true; len], |b| b.iter().collect());
                assert_eq!(actual, expected, "offset={offset}, len={len}");
            }
        }
    }
}
