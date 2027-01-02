// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use itertools::Itertools as _;
use num_traits::AsPrimitive;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::Columnar;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::PiecewiseSequence;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::dict::TakeExecute;
use crate::arrays::piecewise_sequence::constant_unsigned_usize;
use crate::arrays::piecewise_sequence::maybe_contiguous_slices;
use crate::arrays::varbinview::BinaryView;
use crate::buffer::BufferHandle;
use crate::dtype::UnsignedPType;
use crate::executor::ExecutionCtx;
use crate::match_each_integer_ptype;
use crate::match_each_unsigned_integer_ptype;

impl TakeExecute for VarBinView {
    /// Take involves creating a new array that references the old array, just with the given set of views.
    fn take(
        array: ArrayView<'_, VarBinView>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if let Some(piecewise_indices) = indices.as_opt::<PiecewiseSequence>()
            && let Some(taken) = take_contiguous_ranges(array, piecewise_indices, indices, ctx)?
        {
            return Ok(Some(taken));
        }

        vortex_ensure!(
            indices.dtype().is_int(),
            "Invalid indices dtype: {}",
            indices.dtype()
        );

        let validity = array.validity()?.take(indices)?;
        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;

        let indices_mask = indices
            .as_ref()
            .validity()?
            .execute_mask(indices.as_ref().len(), ctx)?;
        let views_buffer = match_each_integer_ptype!(indices.ptype(), |I| {
            take_views(
                array.views(),
                indices.as_slice::<I>(),
                &indices_mask,
                ctx.allocator(),
            )
        });

        // SAFETY: taking all components at same indices maintains invariants
        unsafe {
            Ok(Some(
                VarBinViewArray::new_handle_unchecked(
                    BufferHandle::new_host(views_buffer.into_byte_buffer()),
                    Arc::clone(array.data_buffers()),
                    array
                        .dtype()
                        .union_nullability(indices.dtype().nullability()),
                    validity,
                )
                .into_array(),
            ))
        }
    }
}

fn take_contiguous_ranges(
    array: ArrayView<'_, VarBinView>,
    indices: ArrayView<'_, PiecewiseSequence>,
    indices_ref: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some((starts, lengths)) = maybe_contiguous_slices(indices, ctx)? else {
        return Ok(None);
    };
    let source = array.views();
    let output_len = indices_ref.len();
    let allocator = ctx.allocator();
    let views = match lengths {
        Columnar::Constant(lengths) => {
            let length = constant_unsigned_usize(&lengths);
            match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                gather_view_slices_constant_length(
                    source,
                    starts.as_slice::<S>(),
                    length,
                    output_len,
                    allocator,
                )?
            })
        }
        Columnar::Canonical(lengths) => {
            let lengths = lengths.into_primitive();
            match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                match_each_unsigned_integer_ptype!(lengths.ptype(), |L| {
                    gather_view_slices(
                        source,
                        starts.as_slice::<S>(),
                        lengths.as_slice::<L>(),
                        output_len,
                        allocator,
                    )?
                })
            })
        }
    };
    let validity = array.validity()?.take(indices_ref)?;

    // SAFETY: ranges were validated against the source views, and copied views still reference the
    // same backing data buffers.
    unsafe {
        Ok(Some(
            VarBinViewArray::new_handle_unchecked(
                BufferHandle::new_host(views.into_byte_buffer()),
                Arc::clone(array.data_buffers()),
                array.dtype().clone(),
                validity,
            )
            .into_array(),
        ))
    }
}

fn take_views<I: AsPrimitive<usize>>(
    views_ref: &[BinaryView],
    indices: &[I],
    mask: &Mask,
    allocator: &BufferAllocatorRef,
) -> Buffer<BinaryView> {
    // NOTE(ngates): this deref is not actually trivial, so we run it once.
    // We do not use iter_bools directly, since the resulting dyn iterator cannot
    // implement TrustedLen.
    match mask.bit_buffer() {
        AllOr::All => {
            let mut views =
                BufferMut::<BinaryView>::with_capacity_in(indices.len(), allocator.clone());
            views.extend_trusted(indices.iter().map(|i| views_ref[i.as_()]));
            views.freeze()
        }
        AllOr::None => Buffer::full_in(BinaryView::default(), indices.len(), allocator.clone()),
        AllOr::Some(buffer) => {
            let mut views =
                BufferMut::full_in(BinaryView::default(), indices.len(), allocator.clone());
            let output = views.as_mut_slice();
            buffer.for_each_set_index(|i| output[i] = views_ref[indices[i].as_()]);
            views.freeze()
        }
    }
}

fn gather_view_slices_constant_length<S>(
    source: &[BinaryView],
    starts: &[S],
    length: usize,
    output_len: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<Buffer<BinaryView>>
where
    S: UnsignedPType,
{
    let computed_len = starts
        .len()
        .checked_mul(length)
        .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
    vortex_ensure_eq!(
        computed_len,
        output_len,
        "PiecewiseSequenceArray expanded length does not match declared length",
    );

    let mut views = BufferMut::<BinaryView>::with_capacity_in(output_len, allocator.clone());
    let spare = &mut views.spare_capacity_mut()[..output_len];
    let mut cursor = 0usize;
    for &start in starts {
        let start = start.as_();
        let src = &source[start..][..length];
        spare[cursor..][..src.len()].write_copy_of_slice(src);
        cursor += src.len();
    }
    // SAFETY: the loop initialized the prefix `0..cursor` of the spare capacity.
    unsafe { views.set_len(cursor) };
    vortex_ensure_eq!(
        views.len(),
        output_len,
        "PiecewiseSequenceArray expanded length does not match declared length",
    );
    Ok(views.freeze())
}

fn gather_view_slices<S, L>(
    source: &[BinaryView],
    starts: &[S],
    lengths: &[L],
    output_len: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<Buffer<BinaryView>>
where
    S: UnsignedPType,
    L: UnsignedPType,
{
    let mut views = BufferMut::<BinaryView>::with_capacity_in(output_len, allocator.clone());
    let spare = &mut views.spare_capacity_mut()[..output_len];
    let mut cursor = 0usize;
    for (&start, &length) in starts.iter().zip_eq(lengths) {
        let start = start.as_();
        let length = length.as_();
        let src = &source[start..][..length];
        spare[cursor..][..src.len()].write_copy_of_slice(src);
        cursor += src.len();
    }
    // SAFETY: the loop initialized the prefix `0..cursor` of the spare capacity.
    unsafe { views.set_len(cursor) };
    vortex_ensure_eq!(
        views.len(),
        output_len,
        "PiecewiseSequenceArray expanded length does not match declared length",
    );
    Ok(views.freeze())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::Ordering;

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::PiecewiseSequenceArray;
    use crate::arrays::VarBinView;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::dict::TakeExecute;
    use crate::arrays::varbinview::compute::take::PrimitiveArray;
    use crate::compute::conformance::take::test_take_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::memory::MemorySessionExt;
    use crate::memory::test_allocator::counting_allocator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn take_nullable() -> VortexResult<()> {
        let arr = VarBinViewArray::from_iter_nullable_str([
            Some("one"),
            None,
            Some("three"),
            Some("four"),
            None,
            Some("six"),
        ]);

        let taken = arr.take(buffer![0, 3].into_array())?;

        assert!(taken.dtype().is_nullable());
        let mut ctx = SESSION.create_execution_ctx();
        let taken = taken.execute::<VarBinViewArray>(&mut ctx)?;
        let mask = taken.validity()?.execute_mask(taken.len(), &mut ctx)?;
        let result = (0..taken.len())
            .map(|i| {
                mask.value(i)
                    .then(|| unsafe { String::from_utf8_unchecked(taken.bytes_at(i).to_vec()) })
            })
            .collect::<Vec<_>>();
        assert_eq!(result, [Some("one".to_string()), Some("four".to_string())]);
        Ok(())
    }

    #[test]
    fn take_nullable_indices() -> VortexResult<()> {
        let arr = VarBinViewArray::from_iter(["one", "two"].map(Some), DType::Utf8(NonNullable));

        let indices = PrimitiveArray::new(
            // Verify that garbage values at NULL indices are ignored.
            buffer![1u64, 999],
            Validity::from(BitBuffer::from(vec![true, false])),
        );

        let taken = arr.take(indices.into_array())?;

        assert!(taken.dtype().is_nullable());
        let mut ctx = SESSION.create_execution_ctx();
        let taken = taken.execute::<VarBinViewArray>(&mut ctx)?;
        let mask = taken.validity()?.execute_mask(taken.len(), &mut ctx)?;
        let result = (0..taken.len())
            .map(|i| {
                mask.value(i)
                    .then(|| unsafe { String::from_utf8_unchecked(taken.bytes_at(i).to_vec()) })
            })
            .collect::<Vec<_>>();
        assert_eq!(result, [Some("two".to_string()), None]);
        Ok(())
    }

    #[rstest]
    #[case(VarBinViewArray::from_iter(
        ["hello", "world", "test", "data", "array"].map(Some),
        DType::Utf8(NonNullable),
    ))]
    #[case(VarBinViewArray::from_iter_nullable_str([
        Some("hello"),
        None,
        Some("test"),
        Some("data"),
        None,
    ]))]
    #[case(VarBinViewArray::from_iter(
        [b"hello".as_slice(), b"world", b"test", b"data", b"array"].map(Some),
        DType::Binary(NonNullable),
    ))]
    #[case(VarBinViewArray::from_iter(["single"].map(Some), DType::Utf8(NonNullable)))]
    fn test_take_varbinview_conformance(#[case] array: VarBinViewArray) {
        test_take_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn take_rejects_non_int_indices() {
        let arr = VarBinViewArray::from_iter(["one", "two"].map(Some), DType::Utf8(NonNullable));
        let indices = buffer![0.0f32, 1.0].into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let err = <VarBinView as TakeExecute>::take(arr.as_view(), &indices, &mut ctx).unwrap_err();
        assert!(err.to_string().contains("Invalid indices dtype"), "{err}");
    }

    #[test]
    fn take_and_chunked_canonicalize_use_ctx_allocator() -> VortexResult<()> {
        let arr = VarBinViewArray::from_iter(
            ["alpha", "beta", "gamma", "delta"].map(Some),
            DType::Utf8(NonNullable),
        );

        // Non-null indices take.
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let indices = buffer![3u32, 1, 0, 2].into_array();
        let taken = <VarBinView as TakeExecute>::take(arr.as_view(), &indices, &mut ctx)?;
        assert!(taken.is_some());
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected VarBinView::take (all-valid) to allocate via ctx.allocator()"
        );

        // Nullable indices take.
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let nullable_indices = PrimitiveArray::new(
            buffer![0u32, 999, 2],
            Validity::from(BitBuffer::from(vec![true, false, true])),
        )
        .into_array();
        let taken = <VarBinView as TakeExecute>::take(arr.as_view(), &nullable_indices, &mut ctx)?;
        assert!(taken.is_some());
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected VarBinView::take (nullable) to allocate via ctx.allocator()"
        );

        // All-null indices take.
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let all_null_indices =
            PrimitiveArray::new(buffer![0u32, 1], Validity::AllInvalid).into_array();
        let taken = <VarBinView as TakeExecute>::take(arr.as_view(), &all_null_indices, &mut ctx)?;
        assert!(taken.is_some());
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected VarBinView::take (all-null) to allocate via ctx.allocator()"
        );

        // Chunked VarBinView canonicalization.
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let chunked = ChunkedArray::try_new(
            vec![arr.clone().into_array(), arr.into_array()],
            DType::Utf8(NonNullable),
        )?;
        let canonical = chunked.into_array().execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(canonical.len(), 8);
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected Chunked<VarBinView> canonicalization to allocate via ctx.allocator()"
        );

        // PiecewiseSequence contiguous ranges (constant length).
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let arr2 = VarBinViewArray::from_iter(
            ["a", "b", "c", "d", "e", "f"].map(Some),
            DType::Utf8(NonNullable),
        );
        let const_len_seq = PiecewiseSequenceArray::try_new(
            buffer![0u32, 3].into_array(),
            crate::arrays::ConstantArray::new(2u32, 2).into_array(),
            crate::arrays::ConstantArray::new(1u32, 2).into_array(),
            4,
        )?
        .into_array();
        let taken = <VarBinView as TakeExecute>::take(arr2.as_view(), &const_len_seq, &mut ctx)?;
        assert!(taken.is_some());
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected VarBinView::take (PiecewiseSequence constant length) to allocate via ctx.allocator()"
        );

        // PiecewiseSequence contiguous ranges (variable length).
        let (allocator, allocs) = counting_allocator();
        let session = VortexSession::empty().with_allocator(allocator);
        let mut ctx = session.create_execution_ctx();
        let var_len_seq = PiecewiseSequenceArray::try_new(
            buffer![0u32, 3].into_array(),
            buffer![2u32, 3].into_array(),
            crate::arrays::ConstantArray::new(1u32, 2).into_array(),
            5,
        )?
        .into_array();
        let taken = <VarBinView as TakeExecute>::take(arr2.as_view(), &var_len_seq, &mut ctx)?;
        assert!(taken.is_some());
        assert!(
            allocs.load(Ordering::Relaxed) > 0,
            "expected VarBinView::take (PiecewiseSequence variable length) to allocate via ctx.allocator()"
        );

        Ok(())
    }
}
