// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy conversions between buffers and `Vec<T>`, as asked for in
//! <https://github.com/vortex-data/vortex/issues/4719>.

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_buffer::Buffer;
    use vortex_buffer::BufferMut;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;

    #[test]
    fn vec_round_trips_through_buffer_without_copying() -> VortexResult<()> {
        let values: Vec<i32> = (0..1024).collect();
        let (ptr, capacity) = (values.as_ptr(), values.capacity());

        let buffer = Buffer::from(values);
        assert_eq!(buffer.as_ptr(), ptr);

        let values = buffer
            .try_into_vec()
            .map_err(|_| vortex_err!("the sole handle to a Vec's memory must hand it back"))?;
        assert_eq!(values.as_ptr(), ptr);
        assert_eq!(values.capacity(), capacity);
        assert_eq!(values, (0..1024).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn vec_round_trips_through_buffer_mut_with_its_spare_capacity() -> VortexResult<()> {
        let mut values = Vec::with_capacity(16);
        values.extend([1u64, 2, 3]);
        let ptr = values.as_ptr();

        let mut buffer = BufferMut::from(values);
        assert_eq!(buffer.capacity(), 16);
        buffer.extend_from_slice(&[4, 5]);
        assert_eq!(
            buffer.as_ptr(),
            ptr,
            "filling spare capacity must not move the data"
        );

        let values = buffer
            .try_into_vec()
            .map_err(|_| vortex_err!("a buffer adopted from a Vec must hand it back"))?;
        assert_eq!(values.as_ptr(), ptr);
        assert_eq!(values.capacity(), 16);
        assert_eq!(values, [1, 2, 3, 4, 5]);
        Ok(())
    }

    #[test]
    fn growth_keeps_a_buffer_adopted_from_a_vec_returnable() -> VortexResult<()> {
        let mut buffer = BufferMut::from(vec![7u32; 3]);
        buffer.extend(std::iter::repeat_n(9u32, 1000));

        let values = buffer
            .try_into_vec()
            .map_err(|_| vortex_err!("growth must keep the memory freeable as a Vec"))?;
        assert_eq!(values[..3], [7; 3]);
        assert_eq!(values[3..], [9; 1000]);
        Ok(())
    }

    #[test]
    fn shared_and_sliced_buffers_are_not_handed_over() -> VortexResult<()> {
        let buffer = Buffer::from(vec![1u16, 2, 3, 4]);
        let clone = buffer.clone();
        let Err(buffer) = buffer.try_into_vec() else {
            vortex_bail!("a clone still reads the memory, so it cannot be handed over");
        };
        assert_eq!(buffer, clone);
        drop(clone);

        let tail = buffer.slice(1..);
        drop(buffer);
        let Err(tail) = tail.try_into_vec() else {
            vortex_bail!("a Vec has to start at the front of its memory");
        };
        assert_eq!(tail.as_slice(), &[2, 3, 4]);
        assert_eq!(tail.into_vec(), [2, 3, 4]);
        Ok(())
    }

    #[test]
    fn buffers_that_grew_become_vecs_without_copying() -> VortexResult<()> {
        let mut buffer = BufferMut::<u32>::with_capacity(1);
        buffer.extend(0..1000);
        let ptr = buffer.as_ptr();

        let values = buffer
            .freeze()
            .try_into_vec()
            .map_err(|_| vortex_err!("a buffer that grew needs no padding for its alignment"))?;
        assert_eq!(values.as_ptr(), ptr);
        assert_eq!(values, (0..1000).collect::<Vec<_>>());
        Ok(())
    }

    /// Wherever the memory came from and however it was cut, the values come out unchanged.
    #[vortex_hegel::test]
    #[cfg_attr(miri, ignore)]
    fn into_vec_agrees_with_a_vec(tc: TestCase) {
        let mut expected = tc.draw(gs::vecs(gs::integers::<u32>()).max_size(300));
        let extra = tc.draw(gs::vecs(gs::integers::<u32>()).max_size(300));
        let mut buffer = if tc.draw(gs::booleans()) {
            BufferMut::from(expected.clone())
        } else {
            BufferMut::copy_from(&expected)
        };
        buffer.extend_from_slice(&extra);
        expected.extend_from_slice(&extra);

        let end = tc.draw(gs::integers::<usize>().max_value(expected.len()));
        let start = tc.draw(gs::integers::<usize>().max_value(end));
        let buffer = buffer.freeze();
        let slice = buffer.slice(start..end);
        assert!(slice.alignment().is_ptr_aligned(slice.as_ptr()));
        if tc.draw(gs::booleans()) {
            drop(buffer);
        }
        let mut values = slice.into_vec();
        assert_eq!(values, expected[start..end]);
        // The `Vec` owns its memory for real: it can grow and free it.
        values.extend_from_slice(&extra);
        assert_eq!(values.len(), end - start + extra.len());
    }

    #[test]
    fn empty_buffers_become_empty_vecs() -> VortexResult<()> {
        let values = Buffer::<u32>::empty()
            .try_into_vec()
            .map_err(|_| vortex_err!("an empty buffer owns nothing to copy"))?;
        assert!(values.is_empty());
        Ok(())
    }

    #[test]
    fn empty_vec_and_non_pow2_types_stay_returnable_after_growth() -> VortexResult<()> {
        let mut from_empty = BufferMut::from(Vec::<u32>::new());
        from_empty.extend(0..100);
        let expected_cap = from_empty.capacity();
        let values = from_empty
            .try_into_vec()
            .map_err(|_| vortex_err!("empty Vec grown in BufferMut must hand back its memory"))?;
        assert_eq!(values.capacity(), expected_cap);
        assert_eq!(values, (0..100).collect::<Vec<_>>());

        let mut odd = BufferMut::from(vec![[1u8, 2, 3]]);
        odd.push([4, 5, 6]);
        let values = odd
            .try_into_vec()
            .map_err(|_| vortex_err!("non-power-of-two Vec grown in BufferMut must stay valid"))?;
        assert_eq!(values, vec![[1, 2, 3], [4, 5, 6]]);
        Ok(())
    }
}
