// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;
use std::mem::size_of;

use fastlanes::BitPacking;
use vortex_buffer::filter::ChunkDecoder;
use vortex_buffer::filter::FILTER_CHUNK_LEN;

use crate::FL_CHUNK_SIZE;

mod between;
mod cast;
mod compare;
mod compare_fused;
mod filter;
pub(crate) mod is_constant;
mod list_contains;
mod packed_range;
mod slice;
mod stream_predicate;
mod take;

const fn unpack_chunk_threshold<T>() -> usize {
    // FastLanes and Vortex benchmarks set conservative crossovers for each physical type.
    match size_of::<T>() {
        1 => 16,
        2 => 32,
        4 => 64,
        8 => 160,
        _ => unreachable!(),
    }
}

/// The packed FastLanes chunks of a bit-packed array.
pub(super) struct PackedChunks<'a, T> {
    packed: &'a [T],
    bit_width: usize,
    /// Number of `T` words that hold each packed chunk.
    packed_chunk_len: usize,
}

impl<'a, T> PackedChunks<'a, T> {
    /// The chunks of `packed`, at `bit_width` bits per value.
    pub(super) fn new(packed: &'a [T], bit_width: usize) -> Self {
        Self {
            packed,
            bit_width,
            packed_chunk_len: FL_CHUNK_SIZE * bit_width / (8 * size_of::<T>()),
        }
    }

    #[inline]
    fn chunk(&self, chunk_idx: usize) -> &[T] {
        &self.packed[chunk_idx * self.packed_chunk_len..][..self.packed_chunk_len]
    }
}

// SAFETY: the FastLanes unpack kernels initialize every value of `dst`.
unsafe impl<T: BitPacking> ChunkDecoder<T> for PackedChunks<'_, T> {
    #[inline]
    fn decode_chunk(&self, chunk_idx: usize, dst: &mut [MaybeUninit<T>; FILTER_CHUNK_LEN]) {
        // SAFETY: the unpack only writes to `dst`, and the packed chunk holds `FL_CHUNK_SIZE`
        // values of `bit_width` bits.
        unsafe {
            BitPacking::unchecked_unpack_uninit(self.bit_width, self.chunk(chunk_idx), dst);
        }
    }

    #[inline]
    fn decode_indices(&self, chunk_idx: usize, indices: &[usize], dst: &mut [MaybeUninit<T>]) {
        debug_assert!(indices.iter().all(|&index| index < FL_CHUNK_SIZE));
        // SAFETY: every index is within the chunk, and `dst` holds one value for each index.
        unsafe {
            BitPacking::unchecked_unpack_indices(
                self.bit_width,
                self.chunk(chunk_idx),
                indices,
                dst,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::is_constant::is_constant;
    use vortex_array::aggregate_fn::fns::is_sorted::is_sorted;
    use vortex_array::aggregate_fn::fns::is_sorted::is_strict_sorted;
    use vortex_array::aggregate_fn::fns::min_max::min_max;
    use vortex_array::aggregate_fn::fns::sum::sum;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Widen;
    use vortex_array::arrays::WidenArray;
    use vortex_array::arrays::widen::WidenArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::binary_numeric::test_binary_numeric_array;
    use vortex_array::compute::conformance::consistency::test_array_consistency;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::BitPacked;
    use crate::BitPackedArray;
    use crate::bitpack_compress::bitpack_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn bp(array: &PrimitiveArray, bit_width: u8) -> BitPackedArray {
        bitpack_encode(array, bit_width, None, &mut SESSION.create_execution_ctx()).unwrap()
    }

    #[rstest]
    // Basic integer arrays that can be bitpacked
    #[case::u8_small(bp(&PrimitiveArray::from_iter([1u8, 2, 3, 4, 5]), 3))]
    #[case::u16_array(bp(&PrimitiveArray::from_iter([10u16, 20, 30, 40, 50]), 6))]
    #[case::u32_array(bp(&PrimitiveArray::from_iter([100u32, 200, 300, 400, 500]), 9))]
    // Arrays with nulls
    #[case::nullable_u8(bp(&PrimitiveArray::from_option_iter([Some(1u8), None, Some(3), Some(4), None]), 3))]
    #[case::nullable_u32(bp(&PrimitiveArray::from_option_iter([Some(100u32), None, Some(300), Some(400), None]), 9))]
    // Edge cases
    #[case::single_element(bp(&PrimitiveArray::from_iter([42u32]), 6))]
    #[case::all_zeros(bp(&PrimitiveArray::from_iter([0u16; 100]), 1))]
    // Large arrays (multiple chunks - fastlanes uses 1024-element chunks)
    #[case::large_u16(bp(&PrimitiveArray::from_iter((0..2048).map(|i| (i % 256) as u16)), 8))]
    #[case::large_u32(bp(&PrimitiveArray::from_iter((0..3000).map(|i| (i % 1024) as u32)), 10))]
    #[case::large_u8_many_chunks(bp(&PrimitiveArray::from_iter((0..5120).map(|i| (i % 128) as u8)), 7))] // 5 chunks
    #[case::large_nullable(bp(&PrimitiveArray::from_option_iter((0..2500).map(|i| if i % 10 == 0 { None } else { Some((i % 512) as u16) })), 9))]
    // Arrays with specific bit patterns
    #[case::max_value_for_bits(bp(&PrimitiveArray::from_iter([7u8, 7, 7, 7, 7]), 3))] // max value for 3 bits
    #[case::alternating_bits(bp(&PrimitiveArray::from_iter([0u16, 255, 0, 255, 0, 255]), 8))]

    fn test_bitpacked_consistency(#[case] array: BitPackedArray) {
        let ctx = &mut SESSION.create_execution_ctx();
        test_array_consistency(&array.into_array(), ctx);
    }

    #[rstest]
    #[case::u8_basic(bp(&PrimitiveArray::from_iter([1u8, 2, 3, 4, 5]), 3))]
    #[case::u16_basic(bp(&PrimitiveArray::from_iter([10u16, 20, 30, 40, 50]), 6))]
    #[case::u32_basic(bp(&PrimitiveArray::from_iter([100u32, 200, 300, 400, 500]), 9))]
    #[case::u64_basic(bp(&PrimitiveArray::from_iter([1000u64, 2000, 3000, 4000, 5000]), 13))]
    #[case::i32_basic(bp(&PrimitiveArray::from_iter([10i32, 20, 30, 40, 50]), 7))]
    #[case::large_u32(bp(&PrimitiveArray::from_iter((0..100).map(|i| i as u32)), 7))]
    fn test_bitpacked_binary_numeric(#[case] array: BitPackedArray) {
        test_binary_numeric_array(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    fn widen_bitpacked(values: PrimitiveArray, bit_width: u8) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let packed = BitPacked::encode(&values.into_array(), bit_width, &mut ctx)?.into_array();
        let dtype = DType::Primitive(PType::U64, packed.dtype().nullability());
        Ok(WidenArray::try_new(packed, dtype)?.into_array())
    }

    #[test]
    fn test_widen_bitpacked_operations() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = widen_bitpacked(PrimitiveArray::from_iter([0u8, 1, 3, 7]), 3)?;

        let selected = array
            .filter(Mask::from_iter([true, false, true, true]))?
            .optimize_ctx(&SESSION)?;
        assert!(selected.is::<Widen>());
        assert_eq!(selected.as_::<Widen>().values().dtype(), &PType::U8.into());
        assert_arrays_eq!(selected, buffer![0u64, 3, 7].into_array(), &mut ctx);

        assert_arrays_eq!(
            array.take(buffer![3u32, 1].into_array())?,
            buffer![7u64, 1].into_array(),
            &mut ctx
        );
        assert_arrays_eq!(
            array.compare(
                ConstantArray::new(Scalar::from(3u64), 4).into_array(),
                CompareOperator::Lt,
                CompareMode::TOTAL_ORDER
            )?,
            BoolArray::from_iter([true, true, false, false]),
            &mut ctx
        );
        assert_eq!(
            array.execute::<PrimitiveArray>(&mut ctx)?.as_slice::<u64>(),
            &[0, 1, 3, 7]
        );

        Ok(())
    }

    #[rstest]
    #[case::sorted(PrimitiveArray::from_iter([0u8, 1, 3, 7]))]
    #[case::constant(PrimitiveArray::from_iter([5u8, 5, 5, 5]))]
    #[case::partially_valid(PrimitiveArray::from_option_iter([None, Some(6u8), Some(2), None]))]
    fn test_widen_bitpacked_aggregates_match_canonical(
        #[case] values: PrimitiveArray,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let canonical = widen_bitpacked(values.clone(), 3)?
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        let options = NumericalAggregateOpts::default();

        // Each aggregate gets a fresh `Widen`. A statistic cached by an earlier aggregate, such as
        // the min and max that `min_max` caches, would otherwise answer a later one before its
        // kernel runs.
        let widen = || widen_bitpacked(values.clone(), 3);

        assert_eq!(
            min_max(&widen()?, &mut ctx, options)?,
            min_max(&canonical, &mut ctx, options)?
        );
        assert_eq!(
            is_constant(&widen()?, &mut ctx)?,
            is_constant(&canonical, &mut ctx)?
        );
        assert_eq!(
            is_sorted(&widen()?, &mut ctx)?,
            is_sorted(&canonical, &mut ctx)?
        );
        assert_eq!(
            is_strict_sorted(&widen()?, &mut ctx)?,
            is_strict_sorted(&canonical, &mut ctx)?
        );
        assert_eq!(sum(&widen()?, &mut ctx)?, sum(&canonical, &mut ctx)?);

        Ok(())
    }
}
