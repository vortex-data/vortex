// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Defines a compaction operation for VarBinViewArrays that evicts unused buffers so they can
//! be dropped.

use std::ops::Range;

use vortex_buffer::BufferAllocatorRef;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;

use crate::ExecutionCtx;
use crate::array::TypedArrayRef;
use crate::arrays::Bool;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::varbinview::BinaryView;
use crate::arrays::varbinview::Ref;
use crate::buffer::BufferHandle;
use crate::builders::VarBinViewBuilder;
use crate::validity::Validity;

const DEFAULT_COMPACTION_THRESHOLD: f64 = 0.5;
const MIN_RETAINED_BYTES_PER_ROW_TO_CHECK_COMPACTION: u64 = 128;

/// The maximum number of data buffers that compaction keeps as they are, well below the
/// `u16::MAX` buffers that the serializer accepts for an array and all its descendants.
const MAX_RETAINED_DATA_BUFFERS: usize = u16::MAX as usize / 2;

/// A utilization threshold that no buffer can reach, thus compaction rewrites every buffer.
const REWRITE_ALL_THRESHOLD: f64 = f64::INFINITY;

impl VarBinViewArray {
    /// Returns a compacted copy of the input array, where all wasted space has been cleaned up. This
    /// operation can be very expensive, in the worst case copying all existing string data into
    /// a new allocation.
    ///
    /// After slicing/taking operations `VarBinViewArray`s can continue to hold references to buffers
    /// that are no longer visible. We detect when there is wasted space in any of the buffers, and if
    /// so, will aggressively compact all visible outlined string data into new buffers while keeping
    /// well-utilized buffers unchanged.
    pub fn compact_buffers(&self, ctx: &mut ExecutionCtx) -> VortexResult<VarBinViewArray> {
        // If there is nothing to be gained by compaction, return the original array untouched.
        if !self.should_compact(ctx)? {
            return Ok(self.clone());
        }

        // Many buffers fail to serialize even when each one is well used. Copy all referenced
        // bytes into new buffers, which the builder fills before it starts the next one.
        if self.data_buffers().len() > MAX_RETAINED_DATA_BUFFERS {
            return self.compact_with_threshold(REWRITE_ALL_THRESHOLD, ctx);
        }

        self.compact_with_threshold(DEFAULT_COMPACTION_THRESHOLD, ctx)
    }

    fn should_compact(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        let nbuffers = self.data_buffers().len();

        // If the array is entirely inlined strings, do not attempt to compact.
        if nbuffers == 0 {
            return Ok(false);
        }

        // These will fail to write, so in most cases we want to compact this.
        if nbuffers > MAX_RETAINED_DATA_BUFFERS {
            return Ok(true);
        }

        let buffer_total_bytes: u64 = self.buffers.iter().map(|buf| buf.len() as u64).sum();
        if buffer_total_bytes == 0 {
            return Ok(true);
        }

        let len = u64::try_from(self.len()).unwrap_or(u64::MAX);
        if len > 0 && buffer_total_bytes / len <= MIN_RETAINED_BYTES_PER_ROW_TO_CHECK_COMPACTION {
            return Ok(false);
        }

        let bytes_referenced: u64 = self.count_referenced_bytes(ctx)?;
        Ok((bytes_referenced as f64 / buffer_total_bytes as f64) < DEFAULT_COMPACTION_THRESHOLD)
    }

    /// Returns a compacted copy of the input array using selective buffer compaction.
    ///
    /// This method analyzes each buffer's utilization and applies one of three strategies:
    /// - **KeepFull** (zero-copy): Well-utilized buffers are kept unchanged
    /// - **Slice** (zero-copy): Buffers with contiguous ranges of used data are sliced to that range
    /// - **Rewrite**: Poorly-utilized buffers have their data copied to new compact buffers
    ///
    /// By preserving or slicing well-utilized buffers, compaction becomes zero-copy in many cases.
    ///
    /// # Arguments
    ///
    /// * `buffer_utilization_threshold` - Threshold in range [0, 1]. Buffers with utilization
    ///   below this value will be compacted. Use 0.0 for no compaction, 1.0 for aggressive
    ///   compaction of any buffer with wasted space.
    pub fn compact_with_threshold(
        &self,
        buffer_utilization_threshold: f64, // [0, 1]
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<VarBinViewArray> {
        if buffer_utilization_threshold <= 0.0 || self.data_buffers().is_empty() {
            return Ok(self.clone());
        }
        let mask = self.as_ref().validity()?.execute_mask(self.len(), ctx)?;
        Ok(self.compact_with_mask(
            buffer_utilization_threshold,
            false,
            &mask,
            ctx.allocator().clone(),
        ))
    }

    /// Compacts data buffers using already-canonical validity without an [`ExecutionCtx`].
    ///
    /// When `slice_subranges` is true, any buffer whose valid views address a strict subrange
    /// (`start > 0 || end < len`) is sliced zero-copy or rewritten rather than kept whole.
    pub fn compact_canonical_buffers(
        &self,
        buffer_utilization_threshold: f64,
        slice_subranges: bool,
        allocator: BufferAllocatorRef,
    ) -> VortexResult<VarBinViewArray> {
        if buffer_utilization_threshold <= 0.0 || self.data_buffers().is_empty() {
            return Ok(self.clone());
        }
        let mask = match self.validity()? {
            Validity::NonNullable | Validity::AllValid => Mask::AllTrue(self.len()),
            Validity::AllInvalid => Mask::AllFalse(self.len()),
            Validity::Array(arr) => {
                let Some(bool_arr) = arr.as_opt::<Bool>() else {
                    vortex_bail!("compact_canonical_buffers requires canonical Bool validity");
                };
                if !bool_arr.as_ref().is_host() {
                    vortex_bail!("compact_canonical_buffers requires host Bool validity");
                }
                Mask::from_buffer(bool_arr.into_owned().into_bit_buffer())
            }
        };
        Ok(self.compact_with_mask(
            buffer_utilization_threshold,
            slice_subranges,
            &mask,
            allocator,
        ))
    }

    fn compact_with_mask(
        &self,
        buffer_utilization_threshold: f64,
        slice_subranges: bool,
        mask: &Mask,
        allocator: BufferAllocatorRef,
    ) -> VarBinViewArray {
        if buffer_utilization_threshold <= 0.0 || self.data_buffers().is_empty() {
            return self.clone();
        }
        let utilizations = buffer_utilizations_for_mask(self.views(), self.data_buffers(), mask);
        if VarBinViewBuilder::all_buffers_kept(
            &utilizations,
            buffer_utilization_threshold,
            slice_subranges,
        ) {
            return self.clone();
        }
        let mut builder = VarBinViewBuilder::with_compaction_in(
            self.dtype().clone(),
            self.len(),
            buffer_utilization_threshold,
            allocator,
        );
        builder.append_varbinview_array_with_utilizations(
            self.as_view(),
            mask,
            &utilizations,
            slice_subranges,
        );
        builder.finish_into_varbinview()
    }
}

pub(crate) fn buffer_utilizations_for_mask(
    views: &[BinaryView],
    data_buffers: &[BufferHandle],
    mask: &Mask,
) -> Vec<BufferUtilization> {
    let mut utilizations: Vec<BufferUtilization> = data_buffers
        .iter()
        .map(|buf| BufferUtilization::zero(u32::try_from(buf.len()).unwrap_or(u32::MAX)))
        .collect();

    iter_valid_views_for_mask(views, mask, |view| {
        utilizations[view.buffer_index as usize].add(view.offset, view.size);
    });

    utilizations
}

fn iter_valid_views_for_mask<F>(views: &[BinaryView], mask: &Mask, mut f: F)
where
    F: FnMut(&Ref),
{
    match mask {
        Mask::AllTrue(_) => {
            for &view in views.iter() {
                if !view.is_inlined() {
                    f(view.as_view());
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(v) => {
            for (&view, is_valid) in views.iter().zip(v.bit_buffer().iter()) {
                if is_valid && !view.is_inlined() {
                    f(view.as_view());
                }
            }
        }
    }
}

/// Read-only compaction statistics over a `VarBinView` array.
///
/// These live on a trait rather than on [`VarBinViewArray`] so that a borrowed
/// [`ArrayView`](crate::array::ArrayView) can ask for them without cloning the array behind it.
pub(crate) trait VarBinViewCompactExt: TypedArrayRef<VarBinView> {
    /// Iterates over all valid, non-inlined views, calling the provided
    /// closure for each one.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn iter_valid_views<F>(&self, ctx: &mut ExecutionCtx, f: F) -> VortexResult<()>
    where
        F: FnMut(&Ref),
    {
        let mask = self.as_ref().validity()?.execute_mask(self.len(), ctx)?;
        iter_valid_views_for_mask(self.views(), &mask, f);
        Ok(())
    }

    /// Count the number of bytes addressed by the views, not including null
    /// values or any inlined strings.
    fn count_referenced_bytes(&self, ctx: &mut ExecutionCtx) -> VortexResult<u64> {
        let mut total = 0u64;
        self.iter_valid_views(ctx, |view| total += view.size as u64)?;
        Ok(total)
    }

    #[cfg(test)]
    fn buffer_utilizations(&self, ctx: &mut ExecutionCtx) -> VortexResult<Vec<BufferUtilization>> {
        let mask = self.as_ref().validity()?.execute_mask(self.len(), ctx)?;
        Ok(buffer_utilizations_for_mask(
            self.views(),
            self.data_buffers(),
            &mask,
        ))
    }
}

impl<T: TypedArrayRef<VarBinView>> VarBinViewCompactExt for T {}

pub(crate) struct BufferUtilization {
    len: u32,
    used: u32,
    min_offset: u32,
    max_offset_end: u32,
}

impl BufferUtilization {
    pub(crate) fn zero(len: u32) -> Self {
        BufferUtilization {
            len,
            used: 0u32,
            min_offset: u32::MAX,
            max_offset_end: 0,
        }
    }

    pub(crate) fn add(&mut self, offset: u32, size: u32) {
        self.used = self.used.saturating_add(size);
        self.min_offset = self.min_offset.min(offset);
        self.max_offset_end = self.max_offset_end.max(offset + size);
    }

    pub(crate) fn len(&self) -> u32 {
        self.len
    }

    pub(crate) fn used(&self) -> u32 {
        self.used
    }

    pub fn overall_utilization(&self) -> f64 {
        match self.len {
            0 => 0.0,
            len => self.used as f64 / len as f64,
        }
    }

    pub fn range_utilization(&self) -> f64 {
        match self.range_span() {
            0 => 0.0,
            span => self.used as f64 / span as f64,
        }
    }

    pub fn range(&self) -> Range<u32> {
        self.min_offset..self.max_offset_end
    }

    fn range_span(&self) -> u32 {
        self.max_offset_end.saturating_sub(self.min_offset)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::MAX_RETAINED_DATA_BUFFERS;
    use super::VarBinViewCompactExt;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::VarBinArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::varbinview::BinaryView;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);
    #[test]
    fn test_optimize_compacts_buffers() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a VarBinViewArray with some long strings that will create multiple buffers
        let excluded = "unused long string".repeat(100);
        let original = VarBinViewArray::from_iter_nullable_str([
            Some("short"),
            Some("this is a longer string that will be stored in a buffer"),
            Some(excluded.as_str()),
            Some("another very long string that definitely needs a buffer to store it"),
            Some("tiny"),
        ]);

        // Verify it has buffers
        assert!(!original.data_buffers().is_empty());
        let original_buffers = original.data_buffers().len();

        // Take only the first and last elements (indices 0 and 4)
        let indices = buffer![0u32, 4u32].into_array();
        let taken = original.take(indices).unwrap();
        let taken = taken.execute::<VarBinViewArray>(&mut ctx).unwrap();
        // The taken array should still have the same number of buffers
        assert_eq!(taken.data_buffers().len(), original_buffers);

        // Now optimize the taken array
        let optimized_array = taken.compact_buffers(&mut ctx).unwrap();

        assert!(optimized_array.data_buffers().is_empty());

        // Verify the data is still correct
        assert_arrays_eq!(
            optimized_array,
            <VarBinArray as FromIterator<_>>::from_iter([Some("short"), Some("tiny")]),
            &mut ctx
        );
    }

    #[test]
    fn test_optimize_with_long_strings() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create strings that are definitely longer than 12 bytes
        let long_string_1 = "this is definitely a very long string that exceeds the inline limit";
        let long_string_2 = "another extremely long string that also needs external buffer storage";
        let long_string_3 = "yet another long string for testing buffer compaction functionality";

        let original = VarBinViewArray::from_iter_str([
            long_string_1,
            long_string_2,
            long_string_3,
            "short1",
            "short2",
        ]);

        // Take only the first and third long strings (indices 0 and 2)
        let indices = buffer![0u32, 2u32].into_array();
        let taken = original.take(indices).unwrap();
        let taken_array = taken
            .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        let optimized_array = taken_array.compact_with_threshold(1.0, &mut ctx).unwrap();

        // The optimized array should have exactly 1 buffer (consolidated)
        assert_eq!(optimized_array.data_buffers().len(), 1);
        assert_eq!(
            optimized_array.buffer(0).len(),
            long_string_1.len() + long_string_3.len()
        );

        // Verify the data is still correct
        assert_arrays_eq!(
            optimized_array,
            VarBinArray::from(vec![long_string_1, long_string_3]),
            &mut ctx
        );
    }

    #[test]
    fn test_optimize_no_buffers() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create an array with only short strings (all inlined)
        let original = VarBinViewArray::from_iter_str(["a", "bb", "ccc", "dddd"]);

        // This should have no buffers
        assert_eq!(original.data_buffers().len(), 0);

        // Optimize should return the same array
        let optimized_array = original.compact_buffers(&mut ctx).unwrap();

        assert_eq!(optimized_array.data_buffers().len(), 0);

        assert_arrays_eq!(optimized_array, original, &mut ctx);
    }

    #[test]
    fn test_optimize_single_buffer() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create an array that naturally has only one buffer
        let str1 = "this is a long string that goes into a buffer";
        let str2 = "another long string in the same buffer";
        let original = VarBinViewArray::from_iter_str([str1, str2]);

        // Should have 1 compact buffer
        assert_eq!(original.data_buffers().len(), 1);
        assert_eq!(original.buffer(0).len(), str1.len() + str2.len());

        // Optimize should return the same array (no change needed)
        let optimized_array = original.compact_buffers(&mut ctx).unwrap();

        assert_eq!(optimized_array.data_buffers().len(), 1);

        assert_arrays_eq!(optimized_array, original, &mut ctx);
    }

    #[test]
    fn test_selective_compaction_with_threshold_zero() {
        let mut ctx = SESSION.create_execution_ctx();
        // threshold=0 should keep all buffers (no compaction)
        let original = VarBinViewArray::from_iter_str([
            "this is a longer string that will be stored in a buffer",
            "another very long string that definitely needs a buffer to store it",
        ]);

        let original_buffers = original.data_buffers().len();
        assert!(original_buffers > 0);

        // Take only first element
        let indices = buffer![0u32].into_array();
        let taken = original.take(indices).unwrap();
        let taken = taken
            .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        // Compact with threshold=0 (should not compact)
        let compacted = taken.compact_with_threshold(0.0, &mut ctx).unwrap();

        // Should still have the same number of buffers as the taken array
        assert_eq!(compacted.data_buffers().len(), taken.data_buffers().len());

        // Verify correctness
        assert_arrays_eq!(compacted, taken, &mut ctx);
    }

    #[test]
    fn test_selective_compaction_with_high_threshold() {
        let mut ctx = SESSION.create_execution_ctx();
        // threshold=1.0 should compact any buffer with waste
        let original = VarBinViewArray::from_iter_str([
            "this is a longer string that will be stored in a buffer",
            "another very long string that definitely needs a buffer to store it",
            "yet another long string",
        ]);

        // Take only first and last elements
        let indices = buffer![0u32, 2u32].into_array();
        let taken = original.take(indices).unwrap();
        let taken = taken
            .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        let original_buffers = taken.data_buffers().len();

        // Compact with threshold=1.0 (aggressive compaction)
        let compacted = taken.compact_with_threshold(1.0, &mut ctx).unwrap();

        // Should have compacted buffers
        assert!(compacted.data_buffers().len() <= original_buffers);
        assert!(
            compacted
                .data_buffers()
                .iter()
                .map(|b| b.len())
                .sum::<usize>()
                < taken.data_buffers().iter().map(|b| b.len()).sum::<usize>()
        );

        // Verify correctness
        assert_arrays_eq!(compacted, taken, &mut ctx);
    }

    #[test]
    fn test_selective_compaction_preserves_well_utilized_buffers() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create an array with multiple strings in one buffer (well-utilized)
        let str1 = "first long string that needs external buffer storage";
        let str2 = "second long string also in buffer";
        let str3 = "third long string in same buffer";

        let original = VarBinViewArray::from_iter_str([str1, str2, str3]);

        // All strings should be in one well-utilized buffer
        assert_eq!(original.data_buffers().len(), 1);

        // Compact with high threshold
        let compacted = original.compact_with_threshold(0.8, &mut ctx).unwrap();

        // Well-utilized buffer should be preserved
        assert_eq!(compacted.data_buffers().len(), 1);
        assert_eq!(compacted.buffer(0).as_ptr(), original.buffer(0).as_ptr());
        assert_eq!(
            compacted.buffer(0).as_slice(),
            original.buffer(0).as_slice()
        );

        // Verify all data is correct
        assert_arrays_eq!(compacted, original, &mut ctx);
    }

    #[test]
    fn test_selective_compaction_with_mixed_utilization() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create array with some long strings
        let strings: Vec<String> = (0..10)
            .map(|i| {
                format!(
                    "this is a long string number {} that needs buffer storage",
                    i
                )
            })
            .collect();

        let original = VarBinViewArray::from_iter_str(strings.iter().map(|s| s.as_str()));

        // Take every other element to create mixed utilization
        let indices_array = buffer![0u32, 2u32, 4u32, 6u32, 8u32].into_array();
        let taken = original.take(indices_array).unwrap();
        let taken = taken
            .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        // Compact with moderate threshold
        let compacted = taken.compact_with_threshold(0.7, &mut ctx).unwrap();

        let expected = VarBinViewArray::from_iter(
            [0, 2, 4, 6, 8].map(|i| Some(strings[i].as_str())),
            DType::Utf8(Nullability::NonNullable),
        );
        assert_arrays_eq!(compacted, expected, &mut ctx);
    }

    #[test]
    fn test_slice_strategy_with_contiguous_range() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create array with strings that will be in one buffer
        let strings: Vec<String> = (0..20)
            .map(|i| format!("this is a long string number {} for slice test", i))
            .collect();

        let original = VarBinViewArray::from_iter_str(strings.iter().map(|s| s.as_str()));

        // Take only the first 5 elements - they should be in a contiguous range at the start
        let indices_array = buffer![0u32, 1u32, 2u32, 3u32, 4u32].into_array();
        let taken = original.take(indices_array).unwrap();
        let taken = taken
            .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        // Get buffer stats before compaction
        let original_ptr = taken.buffer(0).as_ptr();

        // Compact with a threshold that should trigger slicing
        // The range utilization should be high even if overall utilization is low
        let compacted = taken.compact_with_threshold(0.8, &mut ctx).unwrap();

        // After compaction, we should still have buffers (sliced, not rewritten)
        assert!(
            !compacted.data_buffers().is_empty(),
            "Should have buffers after slice compaction"
        );

        // Verify correctness
        assert_arrays_eq!(&compacted, taken, &mut ctx);

        assert_eq!(compacted.data_buffers().len(), 1);
        assert_eq!(compacted.buffer(0).as_ptr(), original_ptr);
        assert_eq!(
            compacted.buffer(0).len(),
            strings[..5].iter().map(String::len).sum::<usize>()
        );
    }

    const LONG1: &str = "long string one!";
    const LONG2: &str = "long string two!";
    const SHORT: &str = "x";
    const EXPECTED_BYTES: u64 = (LONG1.len() + LONG2.len()) as u64;

    fn mixed_array() -> VarBinViewArray {
        VarBinViewArray::from_iter_nullable_str([Some(LONG1), None, Some(LONG2), Some(SHORT)])
    }

    #[rstest]
    #[case::non_nullable(VarBinViewArray::from_iter_str([LONG1, LONG2, SHORT]), EXPECTED_BYTES, &[1.0])]
    #[case::all_valid(VarBinViewArray::from_iter_nullable_str([Some(LONG1), Some(LONG2), Some(SHORT)]), EXPECTED_BYTES, &[1.0])]
    #[case::all_invalid(VarBinViewArray::from_iter_nullable_str([None::<&str>, None]), 0, &[])]
    #[case::mixed_validity(mixed_array(), EXPECTED_BYTES, &[1.0])]
    fn test_validity_code_paths(
        #[case] arr: VarBinViewArray,
        #[case] expected_bytes: u64,
        #[case] expected_utils: &[f64],
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            arr.count_referenced_bytes(&mut ctx).unwrap(),
            expected_bytes
        );
        let utils: Vec<f64> = arr
            .buffer_utilizations(&mut ctx)
            .unwrap()
            .iter()
            .map(|u| u.overall_utilization())
            .collect();
        assert_eq!(utils, expected_utils);
    }

    /// Each 16-byte value sits in its own fully referenced data buffer.
    fn one_buffer_per_value(nbuffers: usize) -> VortexResult<VarBinViewArray> {
        let mut ctx = SESSION.create_execution_ctx();
        let values: Vec<[u8; 16]> = (0u32..)
            .take(nbuffers)
            .map(|i| {
                let mut value = [b'a'; 16];
                value[..4].copy_from_slice(&i.to_le_bytes());
                value
            })
            .collect();

        VarBinViewArray::try_new(
            values
                .iter()
                .zip(0u32..)
                .map(|(value, i)| BinaryView::make_view(value, i, 0))
                .collect(),
            values.iter().map(ByteBuffer::copy_from).collect(),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
            &mut ctx,
        )
    }

    #[test]
    fn test_compact_keeps_full_buffers_at_limit() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let original = one_buffer_per_value(MAX_RETAINED_DATA_BUFFERS)?;

        let compacted = original.compact_buffers(&mut ctx)?;

        assert_eq!(compacted.data_buffers().len(), MAX_RETAINED_DATA_BUFFERS);
        assert_arrays_eq!(compacted, original, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_compact_too_many_buffers_fits_serializer_limit() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let original = one_buffer_per_value(u16::MAX as usize + 1)?;

        let compacted = original.compact_buffers(&mut ctx)?;

        assert!(compacted.data_buffers().len() < u16::MAX as usize);
        assert_arrays_eq!(compacted, original, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_slice_compaction_zeroes_null_views_past_end() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let strings: Vec<String> = (0..6)
            .map(|i| format!("long-string-for-slice-null-bounds-{i:02}"))
            .collect();
        let base = VarBinViewArray::from_iter_str(strings.iter().map(String::as_str));

        // Attach a mask that keeps only the middle slice [2..4], leaving non-empty views at null
        // slots both before `start` (0, 1) and past `end` (4, 5).
        let validity = Validity::from_iter([false, false, true, true, false, false]);
        let with_nulls = VarBinViewArray::try_new(
            vortex_buffer::Buffer::from_byte_buffer(base.views_handle().as_host().clone()),
            base.data_buffers()
                .iter()
                .map(|b| b.as_host().clone())
                .collect(),
            DType::Utf8(Nullability::Nullable),
            validity,
            &mut ctx,
        )?;

        let compacted = with_nulls.compact_with_threshold(0.8, &mut ctx)?;
        let expected_len: usize = strings[2..4].iter().map(String::len).sum();
        assert_eq!(compacted.data_buffers().len(), 1);
        assert_eq!(compacted.buffer(0).len(), expected_len);

        // Null slots must hold empty views so kernels reading raw views do not go out of bounds.
        for null_idx in [0, 1, 4, 5] {
            assert_eq!(compacted.views()[null_idx].as_u128(), 0);
        }
        let expected = VarBinViewArray::from_iter_nullable_str([
            None,
            None,
            Some(strings[2].as_str()),
            Some(strings[3].as_str()),
            None,
            None,
        ]);
        assert_arrays_eq!(compacted, expected, &mut ctx);
        Ok(())
    }
}
