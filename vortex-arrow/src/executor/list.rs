// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::GenericListArray;
use arrow_array::OffsetSizeTrait;
use arrow_buffer::OffsetBuffer;
use arrow_schema::FieldRef;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListView;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::ListViewDataParts;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::matcher::Matcher;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::ArrowExportOptions;
use crate::ExecuteArrowExt;
use crate::executor::validity::to_arrow_null_buffer;

/// Matches the encodings [`to_arrow_list`] requires for export.
struct ArrowListExportable;

impl Matcher for ArrowListExportable {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<List>() || array.is::<ListView>()).then_some(array)
    }
}

#[allow(rustdoc::broken_intra_doc_links)]
/// Convert a Vortex VarBinArray into an Arrow [`GenericListArray`](arrow_array:array::GenericListArray).
pub(super) fn to_arrow_list<O: OffsetSizeTrait + NativePType>(
    array: ArrayRef,
    elements_field: &FieldRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    vortex_ensure!(
        matches!(array.dtype(), DType::List(..)),
        "Cannot convert Vortex array with dtype {} to an Arrow list array",
        array.dtype()
    );

    let array = array.execute_until::<ArrowListExportable>(ctx)?;

    // If the Vortex array is already in List format, we can directly convert it.
    if let Some(list) = array.as_opt::<List>() {
        return list_to_list::<O>(&list.into_owned(), elements_field, options, ctx);
    }

    // Otherwise the array is canonical: a ListViewArray, which we rebuild to ZCTL if needed.
    // Chunked lists canonicalize to a zero-copy ListView over chunked elements, so they take
    // this path without an intermediate Arrow concatenation.
    // Note: arrow_cast::cast supports ListView → List (apache/arrow-rs#8735), but it
    // unconditionally uses take. Our rebuild uses a heuristic that picks list-by-list
    // for large lists, which avoids materializing a large index buffer.
    let list_view = array
        .as_opt::<ListView>()
        .vortex_expect("Must be ListView from Matcher")
        .into_owned();

    let zctl = if list_view.is_zero_copy_to_list() {
        list_view
    } else {
        list_view.rebuild(ListViewRebuildMode::MakeZeroCopyToList, ctx)?
    };
    list_view_zctl::<O>(zctl, elements_field, options, ctx)
}

#[allow(rustdoc::broken_intra_doc_links)]
/// Convert a Vortex VarBinArray into an Arrow [`GenericListArray`](arrow_array:array::GenericListArray).
fn list_to_list<O: OffsetSizeTrait + NativePType>(
    array: &ListArray,
    elements_field: &FieldRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    // A sliced list keeps its whole elements array. Trim it to the elements the remaining lists
    // reference, so that the export does not convert elements no list reads.
    let array = &array.reset_offsets(false, ctx)?;

    // We must cast the offsets to the required offset type.
    let offsets = array
        .offsets()
        .cast(DType::Primitive(O::PTYPE, Nullability::NonNullable))?
        .execute::<Canonical>(ctx)?
        .into_primitive()
        .to_buffer::<O>();

    validate_arrow_offsets(offsets.as_slice(), array.len(), array.elements().len())?;

    // SAFETY: `validate_arrow_offsets` verified that `offsets` is non-empty, starts at `>= 0`,
    // is monotonically non-decreasing, and ends within `array.elements().len()`.
    let offsets = unsafe { offsets.into_arrow_offset_buffer_unchecked() };

    let elements = array.elements().clone().execute_arrow_with_options(
        Some(elements_field.as_ref()),
        options,
        ctx,
    )?;
    vortex_ensure!(
        elements_field.is_nullable() || elements.null_count() == 0,
        "Cannot convert to non-nullable Arrow array with null elements"
    );

    let null_buffer = to_arrow_null_buffer(array.validity()?, array.len(), ctx)?;

    Ok(Arc::new(GenericListArray::<O>::try_new(
        Arc::clone(elements_field),
        offsets,
        elements,
        null_buffer,
    )?))
}

/// Validates that `offsets` satisfies Arrow `OffsetBuffer` and `GenericListArray` invariants:
/// length `expected_len + 1`, non-negative, monotonically non-decreasing, and bounded by
/// `elements_len`.
fn validate_arrow_offsets<O: OffsetSizeTrait + NativePType>(
    offsets: &[O],
    expected_len: usize,
    elements_len: usize,
) -> VortexResult<()> {
    vortex_ensure_eq!(
        offsets.len(),
        expected_len + 1,
        "ListArray must have one more offset than lists"
    );
    if !is_sorted_chunked(offsets)
        && let Some(idx) = offsets.windows(2).position(|w| w[0] > w[1])
    {
        vortex_bail!(
            "List offsets must be sorted, but offset {} at index {idx} exceeds offset {} at index {}",
            offsets[idx],
            offsets[idx + 1],
            idx + 1
        );
    }
    let zero = O::usize_as(0);
    let first = offsets[0];
    let last = offsets[expected_len];
    vortex_ensure!(
        first >= zero,
        "List start offset {first} must be non-negative"
    );
    vortex_ensure!(
        last.as_usize() <= elements_len,
        "List max offset {last} exceeds elements length {elements_len}"
    );
    Ok(())
}

fn is_sorted_chunked<O: OffsetSizeTrait>(slice: &[O]) -> bool {
    const CHUNK: usize = 64;
    if slice.len() < 2 {
        return true;
    }
    let (lhs_chunks, lhs_rem) = slice[..slice.len() - 1].as_chunks::<CHUNK>();
    let (rhs_chunks, rhs_rem) = slice[1..].as_chunks::<CHUNK>();
    for (a, b) in lhs_chunks.iter().zip(rhs_chunks.iter()) {
        let mut sorted = true;
        for i in 0..CHUNK {
            sorted &= a[i] <= b[i];
        }
        if !sorted {
            return false;
        }
    }
    lhs_rem.iter().zip(rhs_rem).all(|(a, b)| a <= b)
}

fn list_view_zctl<O: OffsetSizeTrait + NativePType>(
    array: ListViewArray,
    elements_field: &FieldRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    assert!(array.is_zero_copy_to_list());

    if array.is_empty() {
        let elements = array.elements().clone().execute_arrow_with_options(
            Some(elements_field.as_ref()),
            options,
            ctx,
        )?;
        return Ok(Arc::new(GenericListArray::<O>::new(
            Arc::clone(elements_field),
            OffsetBuffer::new_empty(),
            elements,
            None,
        )));
    }

    // As for a sliced list: drop the elements before the first list and after the last.
    let array = array.rebuild(ListViewRebuildMode::TrimElements, ctx)?;

    let ListViewDataParts {
        elements,
        offsets,
        sizes,
        validity,
        ..
    } = array.into_data_parts();

    // For ZCTL, we know that we only care about the final size.
    assert!(!sizes.is_empty());
    let final_size = sizes
        .execute_scalar(sizes.len() - 1, ctx)?
        .cast(&DType::Primitive(O::PTYPE, Nullability::NonNullable))?;
    let final_size = final_size
        .as_primitive()
        .typed_value::<O>()
        .vortex_expect("non null");

    let offsets = offsets
        .cast(DType::Primitive(O::PTYPE, Nullability::NonNullable))?
        .execute::<Canonical>(ctx)?
        .into_primitive()
        .to_buffer::<O>();

    // List arrays need one extra element in the offsets buffer to signify the end of the last list.
    // If the offsets original came from a list, chances are there is already capacity for this!
    let mut offsets = offsets.try_into_mut().unwrap_or_else(|o| {
        let mut new_offsets = BufferMut::<O>::with_capacity(o.len() + 1);
        new_offsets.extend_from_slice(&o);
        new_offsets
    });

    // We push the final offset.
    offsets.push(if offsets.is_empty() {
        final_size
    } else {
        offsets[offsets.len() - 1] + final_size
    });

    let elements =
        elements.execute_arrow_with_options(Some(elements_field.as_ref()), options, ctx)?;
    vortex_ensure!(
        elements_field.is_nullable() || elements.null_count() == 0,
        "Cannot convert to non-nullable Arrow array with null elements"
    );

    let null_buffer = to_arrow_null_buffer(validity, sizes.len(), ctx)?;

    // SAFETY: zero-copy-to-list offsets are non-negative and sorted, and the final offset we
    // pushed is the last offset plus a non-negative size. The array is not empty, so the buffer
    // is not empty.
    let offsets = unsafe { offsets.freeze().into_arrow_offset_buffer_unchecked() };

    Ok(Arc::new(GenericListArray::<O>::new(
        Arc::clone(elements_field),
        offsets,
        elements,
        null_buffer,
    )))
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array;
    use arrow_array::GenericListArray;
    use arrow_array::Int32Array;
    use arrow_array::Int64Array;
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::SliceArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::scalar_fn::builtin::mask::Mask;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ExecuteArrowExt;
    use crate::executor::list::ListArray;
    use crate::executor::list::ListViewArray;

    /// A shared session for these list-executor tests, used to create execution contexts.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn chunked_list_exports() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let first = ListArray::try_new(
            buffer![1i32, 2, 3].into_array(),
            buffer![0i32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let second = ListArray::try_new(
            buffer![4i32, 5].into_array(),
            buffer![0i32, 0, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let dtype = first.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![first.into_array(), second.into_array()], dtype)?;

        let field = Field::new("item", DataType::Int32, false);
        let actual = chunked.into_array().execute_arrow(
            Some(&Field::new("", DataType::List(field.clone().into()), true)),
            &mut ctx,
        )?;

        let expected = GenericListArray::<i32>::try_new(
            field.into(),
            OffsetBuffer::new(vec![0, 2, 3, 3, 5].into()),
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            None,
        )?;
        assert_eq!(&expected as &dyn Array, actual.as_ref());
        Ok(())
    }

    #[test]
    fn test_to_arrow_list_i32() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a ListViewArray with i32 elements: [[1, 2, 3], [4, 5]]
        let elements = PrimitiveArray::new(buffer![1i32, 2, 3, 4, 5], Validity::NonNullable);
        let offsets = PrimitiveArray::new(buffer![0i32, 3], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![3i32, 2], Validity::NonNullable);

        let list_array = unsafe {
            ListViewArray::new_unchecked(
                elements.into_array(),
                offsets.into_array(),
                sizes.into_array(),
                Validity::AllValid,
            )
            .with_zero_copy_to_list(true)
        };

        // Convert to Arrow List with i32 offsets.
        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::List(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt.clone(), true)), &mut ctx)?;

        // Verify the type is correct.
        assert_eq!(arrow_array.data_type(), &arrow_dt);

        // Downcast and verify the structure.
        let list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .unwrap();

        assert_eq!(list.len(), 2);
        assert!(!list.is_null(0));
        assert!(!list.is_null(1));

        // Verify the values in the first list.
        let first_list = list.value(0);
        assert_eq!(first_list.len(), 3);
        let first_values = first_list.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first_values.value(0), 1);
        assert_eq!(first_values.value(1), 2);
        assert_eq!(first_values.value(2), 3);

        // Verify the values in the second list.
        let second_list = list.value(1);
        assert_eq!(second_list.len(), 2);
        let second_values = second_list.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(second_values.value(0), 4);
        assert_eq!(second_values.value(1), 5);
        let expected = [Some(vec![1, 2, 3]), Some(vec![4, 5])];
        assert_eq!(list.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(list.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    list.value(index).to_data(),
                    Int32Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_to_arrow_list_i64() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a ListViewArray with i64 offsets: [[10, 20], [30]]
        let elements = PrimitiveArray::new(buffer![10i64, 20, 30], Validity::NonNullable);
        let offsets = PrimitiveArray::new(buffer![0i64, 2], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![2i64, 1], Validity::NonNullable);

        let list_array = unsafe {
            ListViewArray::new_unchecked(
                elements.into_array(),
                offsets.into_array(),
                sizes.into_array(),
                Validity::AllValid,
            )
            .with_zero_copy_to_list(true)
        };

        // Convert to Arrow LargeList with i64 offsets.
        let field = Field::new("item", DataType::Int64, false);
        let arrow_dt = DataType::LargeList(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt.clone(), true)), &mut ctx)?;

        // Verify the type is correct.
        assert_eq!(arrow_array.data_type(), &arrow_dt);

        // Downcast and verify the structure.
        let list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i64>>()
            .unwrap();

        assert_eq!(list.len(), 2);
        assert!(!list.is_null(0));
        assert!(!list.is_null(1));
        let expected = [Some(vec![10, 20]), Some(vec![30])];
        assert_eq!(list.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(list.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    list.value(index).to_data(),
                    Int64Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_to_arrow_list_non_zctl() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Overlapping lists are NOT zero-copy-to-list, so this exercises the rebuild path.
        // Elements: [1, 2, 3, 4], List 0: [1,2,3], List 1: [2,3,4] (overlap at indices 1-2)
        let elements = PrimitiveArray::new(buffer![1i32, 2, 3, 4], Validity::NonNullable);
        let offsets = PrimitiveArray::new(buffer![0i32, 1], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![3i32, 3], Validity::NonNullable);

        let list_array = ListViewArray::new(
            elements.into_array(),
            offsets.into_array(),
            sizes.into_array(),
            Validity::NonNullable,
            &mut ctx,
        );
        assert!(!list_array.is_zero_copy_to_list());

        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::List(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt, true)), &mut ctx)?;

        let list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .unwrap();

        assert_eq!(list.len(), 2);

        let first = list.value(0);
        assert_eq!(first.len(), 3);
        let first_vals = first.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first_vals.values(), &[1, 2, 3]);

        let second = list.value(1);
        assert_eq!(second.len(), 3);
        let second_vals = second.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(second_vals.values(), &[2, 3, 4]);
        let expected = [Some(vec![1, 2, 3]), Some(vec![2, 3, 4])];
        assert_eq!(list.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(list.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    list.value(index).to_data(),
                    Int32Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    /// A few lists cut from a long list export the elements those lists hold, not every element
    /// of the list they were cut from. Lists [0..50), [50], [51] and [52..100) are cut to `rows`.
    #[rstest]
    #[case::prefix(0..2, &[0, 50, 51], 0..51)]
    #[case::middle(1..3, &[0, 1, 2], 50..52)]
    #[case::suffix(3..4, &[0, 48], 52..100)]
    fn sliced_list_exports_only_its_elements(
        #[values(false, true)] list_view: bool,
        #[case] rows: Range<usize>,
        #[case] expected_offsets: &[i32],
        #[case] expected_values: Range<i32>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements =
            PrimitiveArray::new((0..100).collect::<Buffer<i32>>(), Validity::NonNullable)
                .into_array();
        let sliced = if list_view {
            // A zero-copy-to-list ListView of the rows, over all of the elements.
            let offsets: Buffer<i32> = [0, 50, 51, 52][rows.clone()].iter().copied().collect();
            let sizes: Buffer<i32> = [50, 1, 1, 48][rows].iter().copied().collect();
            unsafe {
                ListViewArray::new_unchecked(
                    elements,
                    PrimitiveArray::new(offsets, Validity::NonNullable).into_array(),
                    PrimitiveArray::new(sizes, Validity::NonNullable).into_array(),
                    Validity::NonNullable,
                )
                .with_zero_copy_to_list(true)
            }
            .into_array()
        } else {
            let offsets =
                PrimitiveArray::new(buffer![0i32, 50, 51, 52, 100], Validity::NonNullable);
            let list = ListArray::try_new(
                elements,
                offsets.into_array(),
                Validity::NonNullable,
                &mut ctx,
            )?;
            SliceArray::new(list.into_array(), rows).into_array()
        };

        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::List(field.into());
        let arrow_array = sliced.execute_arrow(Some(&Field::new("", arrow_dt, true)), &mut ctx)?;
        let arrow_list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .unwrap();
        assert_eq!(arrow_list.value_offsets(), expected_offsets);
        let values = arrow_list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(values.values(), &expected_values.collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn slice_wrapped_list_exports() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Lists [[1, 2], [3], [4, 5, 6]] behind a lazy Slice wrapper selecting rows 1..3.
        let elements = PrimitiveArray::new(buffer![1i32, 2, 3, 4, 5, 6], Validity::NonNullable);
        let elements_ptr = elements.as_slice::<i32>().as_ptr();
        let offsets = PrimitiveArray::new(buffer![0i32, 2, 3, 6], Validity::NonNullable);
        let list = ListArray::try_new(
            elements.into_array(),
            offsets.into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let sliced = SliceArray::new(list.into_array(), 1..3).into_array();

        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::List(field.into());
        let arrow_array = sliced.execute_arrow(Some(&Field::new("", arrow_dt, true)), &mut ctx)?;

        let arrow_list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .unwrap();
        assert_eq!(arrow_list.len(), 2);
        let first = arrow_list.value(0);
        let first_vals = first.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first_vals.values(), &[3]);
        let second = arrow_list.value(1);
        let second_vals = second.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(second_vals.values(), &[4, 5, 6]);

        // The conversion shares the elements buffer regardless of which path resolves the
        // Slice (revealed List or zero-copy-to-list ListView), starting at the first element the
        // slice references.
        let values = arrow_list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(values.values().as_ptr(), elements_ptr.wrapping_add(2));
        assert_eq!(values.values(), &[3, 4, 5, 6]);
        let expected = [Some(vec![3]), Some(vec![4, 5, 6])];
        assert_eq!(arrow_list.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(arrow_list.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    arrow_list.value(index).to_data(),
                    Int32Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mask_wrapped_list_exports() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Lists [[1, 2], [3], [4, 5, 6]] behind a lazy `mask` scalar-fn nulling out row 1 —
        // the shape a scan produces when a row mask is applied to a List-encoded column.
        let elements = PrimitiveArray::new(buffer![1i32, 2, 3, 4, 5, 6], Validity::NonNullable);
        let elements_ptr = elements.as_slice::<i32>().as_ptr();
        let offsets = PrimitiveArray::new(buffer![0i32, 2, 3, 6], Validity::NonNullable);
        let list = ListArray::try_new(
            elements.into_array(),
            offsets.into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let mask = BoolArray::from_iter([true, false, true]);
        let masked = Mask::try_new(list.into_array(), mask.into_array())?.into_array();

        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::List(field.into());
        let arrow_array = masked.execute_arrow(Some(&Field::new("", arrow_dt, true)), &mut ctx)?;

        let arrow_list = arrow_array
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .unwrap();
        assert_eq!(arrow_list.len(), 3);
        assert!(!arrow_list.is_null(0));
        assert!(arrow_list.is_null(1));
        assert!(!arrow_list.is_null(2));
        let first = arrow_list.value(0);
        let first_vals = first.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first_vals.values(), &[1, 2]);
        let third = arrow_list.value(2);
        let third_vals = third.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(third_vals.values(), &[4, 5, 6]);

        // Masking only touches validity, so the conversion still shares the elements buffer.
        let values = arrow_list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(values.values().as_ptr(), elements_ptr);
        Ok(())
    }

    #[test]
    fn test_to_arrow_list_empty_zctl() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::List(
            Arc::new(DType::Primitive(
                vortex_array::dtype::PType::I32,
                NonNullable,
            )),
            NonNullable,
        );
        let list_array = unsafe {
            Canonical::empty(&dtype)
                .into_listview()
                .with_zero_copy_to_list(true)
        };

        let arrow_dt = DataType::List(Field::new("item", DataType::Int32, false).into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt.clone(), true)), &mut ctx)?;
        assert_eq!(arrow_array.len(), 0);
        assert_eq!(arrow_array.data_type(), &arrow_dt);
        Ok(())
    }

    #[rstest]
    #[case::negative_interior(buffer![0i32, -1, 2, 4].into_array())]
    #[case::unsorted_interior(buffer![0u32, 3, 1, 4].into_array())]
    #[case::out_of_bounds(buffer![0u32, 2, 99, 100].into_array())]
    fn list_to_list_rejects_malformed_unchecked_offsets(
        #[case] bad_offsets: vortex_array::ArrayRef,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![10i32, 20, 30, 40].into_array();
        // SAFETY: structural invariants hold; offset values are intentionally malformed to simulate
        // an untrusted file read.
        let list =
            unsafe { ListArray::new_unchecked(elements, bad_offsets, Validity::NonNullable) };

        let item_field = Field::new("item", DataType::Int32, false);
        for arrow_dt in [
            DataType::List(item_field.clone().into()),
            DataType::LargeList(item_field.into()),
        ] {
            let result = list
                .clone()
                .into_array()
                .execute_arrow(Some(&Field::new("", arrow_dt, false)), &mut ctx);
            assert!(
                result.is_err(),
                "malformed list offsets must fail Arrow export"
            );
        }
    }
}
