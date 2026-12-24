// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter;
use std::sync::Arc;

use itertools::Itertools as _;
use num_traits::AsPrimitive;
use vortex_buffer::Buffer;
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
use crate::arrays::ConstantArray;
use crate::arrays::PiecewiseSequence;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::dict::TakeExecute;
use crate::arrays::dict::try_piece_range;
use crate::arrays::dict::validate_take_indices;
use crate::arrays::piecewise_sequence::constant_unsigned_usize;
use crate::arrays::piecewise_sequence::maybe_contiguous_slices;
use crate::arrays::varbinview::BinaryView;
use crate::buffer::BufferHandle;
use crate::dtype::IntegerPType;
use crate::dtype::UnsignedPType;
use crate::executor::ExecutionCtx;
use crate::match_each_integer_ptype;
use crate::match_each_unsigned_integer_ptype;
use crate::scalar::Scalar;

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

        let indices_mask = if indices.dtype().is_nullable() {
            let mask = indices.validity()?.execute_mask(indices.len(), ctx)?;
            if matches!(mask, Mask::AllFalse(_)) {
                return Ok(Some(
                    ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                        .into_array(),
                ));
            }
            mask
        } else {
            Mask::AllTrue(indices.len())
        };

        let validity = array.validity()?.take(indices)?;
        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;

        let views_buffer = match_each_integer_ptype!(indices.ptype(), |I| {
            take_views(array.views(), indices.as_slice::<I>(), &indices_mask)?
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
    let views = match lengths {
        Columnar::Constant(lengths) => {
            let length = constant_unsigned_usize(&lengths)?;
            match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                gather_view_slices_constant_length(
                    source,
                    starts.as_slice::<S>(),
                    length,
                    output_len,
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

fn take_views<I: IntegerPType + AsPrimitive<usize>>(
    views_ref: &[BinaryView],
    indices: &[I],
    mask: &Mask,
) -> VortexResult<Buffer<BinaryView>> {
    validate_take_indices(indices, mask, views_ref.len())?;

    // NOTE(ngates): this deref is not actually trivial, so we run it once.
    // We do not use iter_bools directly, since the resulting dyn iterator cannot
    // implement TrustedLen.
    Ok(match mask.bit_buffer() {
        AllOr::All => Buffer::<BinaryView>::from_trusted_len_iter(indices.iter().map(|i| {
            // SAFETY: `validate_take_indices` ensured every index is `< views_ref.len()`.
            unsafe { *views_ref.get_unchecked(i.as_()) }
        })),
        AllOr::None => Buffer::<BinaryView>::from_trusted_len_iter(iter::repeat_n(
            BinaryView::default(),
            indices.len(),
        )),
        AllOr::Some(buffer) => {
            let mut views = BufferMut::full(BinaryView::default(), indices.len());
            let output = views.as_mut_slice();
            buffer.for_each_set_index(|i| {
                // SAFETY: `validate_take_indices` ensured every valid index is `< views_ref.len()`,
                // and `mask.len() == indices.len() == output.len()`.
                unsafe {
                    *output.get_unchecked_mut(i) =
                        *views_ref.get_unchecked(indices.get_unchecked(i).as_());
                }
            });
            views.freeze()
        }
    })
}

fn gather_view_slices_constant_length<S>(
    source: &[BinaryView],
    starts: &[S],
    length: usize,
    output_len: usize,
) -> VortexResult<Buffer<BinaryView>>
where
    S: UnsignedPType + Into<u64>,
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

    let mut views = BufferMut::<BinaryView>::with_capacity(output_len);
    let spare = &mut views.spare_capacity_mut()[..output_len];
    let mut cursor = 0usize;
    for &start in starts {
        let range = try_piece_range(start.into(), length as u64, source.len())?;
        let src = &source[range];
        let next_cursor = cursor
            .checked_add(src.len())
            .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
        vortex_ensure!(
            next_cursor <= output_len,
            "PiecewiseSequenceArray expanded length does not match declared length",
        );
        spare[cursor..next_cursor].write_copy_of_slice(src);
        cursor = next_cursor;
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
) -> VortexResult<Buffer<BinaryView>>
where
    S: UnsignedPType + Into<u64>,
    L: UnsignedPType + Into<u64>,
{
    let mut views = BufferMut::<BinaryView>::with_capacity(output_len);
    let spare = &mut views.spare_capacity_mut()[..output_len];
    let mut cursor = 0usize;
    for (&start, &length) in starts.iter().zip_eq(lengths) {
        let range = try_piece_range(start.into(), length.into(), source.len())?;
        let src = &source[range];
        let next_cursor = cursor
            .checked_add(src.len())
            .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
        vortex_ensure!(
            next_cursor <= output_len,
            "PiecewiseSequenceArray expanded length does not match declared length",
        );
        spare[cursor..next_cursor].write_copy_of_slice(src);
        cursor = next_cursor;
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

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::VarBinView;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::dict::TakeExecute;
    use crate::arrays::varbinview::compute::take::PrimitiveArray;
    use crate::compute::conformance::take::test_take_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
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
}
