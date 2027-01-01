// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::GenericListViewArray;
use arrow_array::OffsetSizeTrait;
use arrow_schema::FieldRef;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PiecewiseSequenceArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::listview::DEFAULT_REBUILD_DENSITY_THRESHOLD;
use vortex_array::arrays::listview::DEFAULT_TRIM_ELEMENTS_THRESHOLD;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;

use crate::ArrowExportOptions;
use crate::ExecuteArrowExt;
use crate::null_buffer::to_null_buffer;

pub(super) fn to_arrow_list_view<O: OffsetSizeTrait + IntegerPType>(
    array: ArrayRef,
    elements_field: &FieldRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<arrow_array::ArrayRef> {
    vortex_ensure!(
        matches!(array.dtype(), DType::List(..)),
        "Cannot convert Vortex array with dtype {} to an Arrow list-view array",
        array.dtype()
    );

    let array = array.execute::<ListViewArray>(ctx)?;

    // Reclaim unreferenced elements before handing the array to Arrow. Otherwise downstream
    // consumers hold an elements buffer containing unreferenced data in memory indefinitely, and
    // any compute pass over that buffer wastes work on data nothing references.
    let array = if array.is_zero_copy_to_list() {
        // A zctl array has no overlaps and no interior gaps, so the only unreferenced
        // elements are leading and trailing. Trimming them is much cheaper than a full rebuild.
        // Compute the referenced bounds once and reuse them for both the decision and the trim.
        let n_elts = array.elements().len();
        if n_elts == 0 || array.is_empty() {
            array
        } else {
            let (start, end) = array.referenced_element_bounds(ctx)?;
            let waste = (n_elts - (end - start)) as f32 / n_elts as f32;
            if waste > DEFAULT_TRIM_ELEMENTS_THRESHOLD {
                // SAFETY: we calculated valid start and end bounds
                unsafe { array.trim_elements(start, end)? }
            } else {
                array
            }
        }
    } else if array.elements().len() as u64 > O::max_value_as_u64()
        && array.upper_bound_density(ctx)? < DEFAULT_REBUILD_DENSITY_THRESHOLD
    {
        // Rebase wide source offsets before narrowing them to the Arrow offset type.
        array.rebuild(ListViewRebuildMode::MakeZeroCopyToList, ctx)?
    } else {
        array
    };

    list_view_to_list_view::<O>(array, elements_field, options, ctx)
}

fn list_view_to_list_view<O: OffsetSizeTrait + IntegerPType>(
    array: ListViewArray,
    elements_field: &FieldRef,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<arrow_array::ArrayRef> {
    let offsets = view_buffer::<O>(array.offsets().clone(), ctx)?;
    let sizes = view_buffer::<O>(array.sizes().clone(), ctx)?;
    let valid = array.listview_validity().execute_mask(offsets.len(), ctx)?;
    let (elements, offsets, sizes) =
        if !array.is_zero_copy_to_list() && !array.elements().is_empty() {
            compact_sparse_views(array, offsets, sizes, &valid, ctx)?
        } else {
            (array.elements().clone(), offsets, sizes)
        };

    let n_elements = elements.len();
    let elements =
        elements.execute_arrow_with_options(Some(elements_field.as_ref()), options, ctx)?;
    vortex_ensure!(
        elements_field.is_nullable() || elements.null_count() == 0,
        "Elements field is non-nullable but elements array contains nulls"
    );
    // The unchecked construction below needs the views in bounds of the *exported* elements, so
    // confirm the export preserved the length the Vortex invariant was checked against.
    vortex_ensure_eq!(
        elements.len(),
        n_elements,
        "Arrow export changed the elements length"
    );

    // SAFETY: validation and compaction keep every range in bounds, and the length check above
    // carries that across the export. Skips Arrow's unvectorizable re-check.
    Ok(Arc::new(unsafe {
        GenericListViewArray::<O>::new_unchecked(
            Arc::clone(elements_field),
            offsets.into_arrow_scalar_buffer(),
            sizes.into_arrow_scalar_buffer(),
            elements,
            to_null_buffer(valid),
        )
    }))
}

fn view_buffer<O: IntegerPType>(
    array: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Buffer<O>> {
    Ok(array
        .cast(DType::Primitive(O::PTYPE, NonNullable))?
        .execute::<PrimitiveArray>(ctx)?
        .into_buffer::<O>())
}

fn compact_sparse_views<O: OffsetSizeTrait + IntegerPType>(
    array: ListViewArray,
    offsets: Buffer<O>,
    sizes: Buffer<O>,
    valid: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Buffer<O>, Buffer<O>)> {
    let elements = array.elements();
    let threshold = elements.len() as f32 * DEFAULT_REBUILD_DENSITY_THRESHOLD;
    let count: usize = match valid {
        Mask::AllTrue(_) if elements.len().checked_mul(sizes.len()).is_some() => {
            sizes.iter().map(|s| s.as_usize()).sum()
        }
        Mask::AllTrue(_) => sizes
            .iter()
            .fold(0usize, |n, s| n.saturating_add(s.as_usize())),
        Mask::AllFalse(_) => 0,
        Mask::Values(v) => v
            .bit_buffer()
            .set_indices()
            .fold(0usize, |n, i| n.saturating_add(sizes[i].as_usize())),
    };
    // When every view starts at zero the longest view covers the entire union.
    if valid.all_true()
        && offsets.last() == Some(&O::zero())
        && offsets.iter().copied().max() == Some(O::zero())
    {
        let end = sizes.iter().copied().max().unwrap_or_default().as_usize();
        if (count as f32) < threshold {
            return Ok((take_range(elements, 0, end)?, offsets, sizes));
        }
        if (end as f32) < threshold {
            return Ok((elements.slice(0..end)?, offsets, sizes));
        }
        return Ok((elements.clone(), offsets, sizes));
    }

    // Don't sort or build a bitmap for shuffled dense views. At the boundary even a
    // single overlap can bring the union below the rebuild threshold.
    if count as f32 > threshold {
        return Ok((elements.clone(), offsets, sizes));
    }

    // A bitmap and a checkpoint per word cost two words per 64 positions. The sorted
    // alternative stores three words per row. Bound repeated bitmap writes as well.
    let bitmap_budget = offsets.len().saturating_mul(96);
    // Prefer a linear gather when it visits fewer positions than a sort needs comparisons.
    // The offset spread alone can rule out a bitmap without visiting each range.
    let sort_cost = offsets
        .len()
        .saturating_mul(offsets.len().max(1).ilog2() as usize);
    let prefer_gather = count < sort_cost && elements.len() > bitmap_budget && {
        let min = offsets.iter().copied().min().unwrap_or_default();
        let max = offsets.iter().copied().max().unwrap_or_default();
        (max - min).as_usize() > bitmap_budget
    };
    // Adjacent comparisons are independent, unlike tracking the furthest end for overlaps.
    let ordered = || {
        offsets
            .iter()
            .zip(sizes.iter())
            .zip(offsets.iter().skip(1))
            .fold(true, |ok, ((&start, &size), &next)| {
                ok & (next - start >= size)
            })
    };
    if prefer_gather || ordered() {
        if count as f32 >= threshold {
            return Ok((elements.clone(), offsets, sizes));
        }
        // Rebuild reads the metadata again. Give it the decoded buffers for encoded children.
        let array = if array.offsets().is::<Primitive>()
            && array.sizes().is::<Primitive>()
            && array.validity_child().is_none()
        {
            array
        } else {
            // SAFETY: the checked casts preserve the input ranges and their validity.
            unsafe {
                ListViewArray::new_unchecked(
                    elements.clone(),
                    offsets.into_array(),
                    sizes.into_array(),
                    Validity::from_mask(valid.clone(), array.nullability()),
                )
            }
        };
        let parts = array
            .rebuild(ListViewRebuildMode::MakeZeroCopyToList, ctx)?
            .into_data_parts();
        return Ok((
            parts.elements,
            view_buffer(parts.offsets, ctx)?,
            view_buffer(parts.sizes, ctx)?,
        ));
    }

    let elements = elements.clone();
    drop(array);
    let ranges = offsets
        .as_slice()
        .iter()
        .zip(sizes.as_slice())
        .enumerate()
        .filter_map(|(i, (&offset, &size))| {
            if size.is_zero() || !valid.value(i) {
                return None;
            }
            let start = offset.as_usize();
            Some(start..start + size.as_usize())
        });
    let mut first = elements.len();
    let mut end = 0;
    let mut covered = 0;
    for range in ranges.clone() {
        first = first.min(range.start);
        // Only count new positions past the furthest end. This is a lower bound
        // even when later ranges fill earlier holes.
        covered += range.end.saturating_sub(end.max(range.start));
        end = end.max(range.end);
    }
    let span = end.saturating_sub(first);
    // A lower bound equal to the span proves there are no holes, even with overlaps.
    if covered == span {
        if span as f32 >= threshold {
            return Ok((elements, offsets, sizes));
        }
        let sizes = empty_null_sizes(sizes, valid);
        let child = take_range(&elements, first, span)?;
        if first == 0 && offsets.iter().all(|o| o.as_usize() <= end) {
            return Ok((child, offsets, sizes));
        }
        let mut offsets = offsets.into_mut();
        for (offset, size) in offsets.iter_mut().zip(sizes.iter()) {
            *offset = if size.is_zero() {
                O::zero()
            } else {
                *offset - O::usize_as(first)
            };
        }
        return Ok((child, offsets.freeze(), sizes));
    }

    if span > bitmap_budget || count > bitmap_budget {
        return compact_scattered_views(elements, offsets, sizes, valid, ctx);
    }
    let mut used = BitBufferMut::with_capacity_in(span, ctx.allocator().clone());
    used.append_n(false, span);
    for range in ranges {
        used.fill_range(range.start - first, range.end - first, true);
    }
    let bits = used.freeze();
    let mask = Mask::from_buffer(bits.clone());
    if mask.true_count() as f32 >= threshold {
        return Ok((elements, offsets, sizes));
    }
    let sizes = empty_null_sizes(sizes, valid);
    let mut ranks = BufferMut::with_capacity_in(bits.len() / 64 + 1, ctx.allocator().clone());
    ranks.push(0usize);
    for word in bits.chunks().iter() {
        ranks.push(ranks[ranks.len() - 1] + word.count_ones() as usize);
    }
    let mut offsets = offsets.into_mut();
    for (offset, size) in offsets.iter_mut().zip(sizes.iter()) {
        if size.is_zero() {
            *offset = O::zero();
            continue;
        }
        // Filtering retains every position inside this view, so only its start changes.
        let start = offset.as_usize() - first;
        let word = start / 64;
        let rank = ranks[word] + bits.count_range(word * 64, start);
        *offset = O::usize_as(rank);
    }
    let child = if mask.all_true() {
        take_range(&elements, first, span)?
    } else {
        elements.slice(first..end)?.filter(mask)?
    };
    Ok((child, offsets.freeze(), sizes))
}

// A slice would keep the original allocation alive even for a single short view.
fn take_range(elements: &ArrayRef, start: usize, len: usize) -> VortexResult<ArrayRef> {
    if len == 0 {
        return Ok(vortex_array::Canonical::try_empty(elements.dtype())?.into_array());
    }
    let indices = PiecewiseSequenceArray::try_new(
        vortex_buffer::buffer![start as u64].into_array(),
        vortex_buffer::buffer![len as u64].into_array(),
        ConstantArray::new(1u64, 1).into_array(),
        len,
    )?;
    elements.take(indices.into_array())
}

fn empty_null_sizes<O: IntegerPType>(sizes: Buffer<O>, valid: &Mask) -> Buffer<O> {
    if valid.all_true() {
        sizes
    } else {
        let mut sizes = sizes.into_mut();
        for (i, size) in sizes.iter_mut().enumerate() {
            if !valid.value(i) {
                *size = O::zero();
            }
        }
        sizes.freeze()
    }
}

fn compact_scattered_views<O: OffsetSizeTrait + IntegerPType>(
    elements: ArrayRef,
    offsets: Buffer<O>,
    sizes: Buffer<O>,
    valid: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Buffer<O>, Buffer<O>)> {
    let mut rows: Vec<_> = (0..sizes.len())
        .filter(|&i| !sizes[i].is_zero() && valid.value(i))
        .collect();
    rows.sort_unstable_by_key(|&i| offsets[i]);
    let mut starts = BufferMut::with_capacity_in(rows.len(), ctx.allocator().clone());
    let mut lengths = BufferMut::with_capacity_in(rows.len(), ctx.allocator().clone());
    let mut remapped = BufferMut::zeroed_in(offsets.len(), ctx.allocator().clone());
    let mut end = 0usize;
    let mut count = 0usize;
    for i in rows {
        let start = offsets[i].as_usize();
        let stop = start + sizes[i].as_usize();
        // In start order, any overlap is a suffix of the positions already emitted.
        remapped[i] = O::usize_as(count - end.saturating_sub(start));
        if stop > end {
            let next = start.max(end);
            starts.push(next as u64);
            lengths.push((stop - next) as u64);
            count += stop - next;
            end = stop;
        }
    }
    if count as f32 >= elements.len() as f32 * DEFAULT_REBUILD_DENSITY_THRESHOLD {
        return Ok((elements, offsets, sizes));
    }
    let steps = ConstantArray::new(1u64, starts.len()).into_array();
    let indices =
        PiecewiseSequenceArray::try_new(starts.into_array(), lengths.into_array(), steps, count)?;
    Ok((
        elements.take(indices.into_array())?,
        remapped.freeze(),
        empty_null_sizes(sizes, valid),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use arrow_array::Array;
    use arrow_array::GenericListViewArray;
    use arrow_array::Int32Array;
    use arrow_array::Int64Array;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ExecuteArrowExt;
    use crate::executor::list_view::ListViewArray;
    use crate::executor::list_view::PrimitiveArray;

    /// A shared session for these list-view-executor tests, used to create execution contexts.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[vortex_hegel::test]
    fn export_preserves_each_view(tc: TestCase) {
        let mut ctx = SESSION.create_execution_ctx();
        let n = tc.draw(gs::integers::<usize>().max_value(32));
        let mut offsets = Vec::new();
        let mut sizes = Vec::new();
        let mut valid = Vec::new();
        let mut total = 0;
        for _ in 0..n {
            let size = tc.draw(gs::integers::<i32>().max_value(64).min_value(0));
            let present = tc.draw(gs::booleans());
            sizes.push(size);
            valid.push(present);
            if present {
                total += size;
            }
        }
        let len = match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => 128,
            1 => 4096,
            delta => (total * 10 + i32::from(delta) - 3).max(64),
        };
        for &size in &sizes {
            offsets.push(tc.draw(gs::integers::<i32>().min_value(0).max_value(len - size)));
        }
        let child: Vec<_> = (0..len).map(|i| (i % 7 != 0).then_some(i)).collect();
        let array = ListViewArray::try_new(
            PrimitiveArray::from_option_iter(child.iter().copied()).into_array(),
            PrimitiveArray::from_iter(offsets.iter().copied()).into_array(),
            PrimitiveArray::from_iter(sizes.iter().copied()).into_array(),
            Validity::from_iter(valid.iter().copied()),
            &mut ctx,
        )
        .unwrap();
        let item = Field::new("item", DataType::Int32, true);
        let field = Field::new("", DataType::ListView(item.into()), true);
        let result = array
            .into_array()
            .execute_arrow(Some(&field), &mut ctx)
            .unwrap();
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(view.len(), n);
        for i in 0..n {
            assert_eq!(view.is_valid(i), valid[i]);
            let row = view.value(i);
            if valid[i] {
                let start = offsets[i] as usize;
                let expected = &child[start..start + sizes[i] as usize];
                let actual = row.as_any().downcast_ref::<Int32Array>().unwrap();
                assert_eq!(actual.iter().collect::<Vec<_>>(), expected);
            }
        }
    }

    #[test]
    fn rebases_wide_offsets_before_arrow_cast() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ListViewArray::try_new(
            ConstantArray::new(42i32, 3_000_000_000).into_array(),
            buffer![2_500_000_000u64, 2_900_000_000].into_array(),
            buffer![2u64, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let item = Field::new("item", DataType::Int32, false);
        let field = Field::new("", DataType::ListView(item.into()), false);
        let result = array.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(view.value_offsets(), &[0, 2]);
        assert_eq!(view.value_sizes(), &[2, 1]);
        assert_eq!(
            view.values().to_data(),
            Int32Array::from(vec![42; 3]).to_data()
        );
        Ok(())
    }

    #[rstest]
    #[case([false, false], [4, 2])]
    #[case([true, true], [0, 0])]
    fn unordered_views_without_values(
        #[case] valid: [bool; 2],
        #[case] sizes: [i32; 2],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ListViewArray::try_new(
            buffer![0i32..100].into_array(),
            buffer![90i32, 5].into_array(),
            PrimitiveArray::from_iter(sizes).into_array(),
            Validity::from_iter(valid),
            &mut ctx,
        )?;
        let item = Field::new("item", DataType::Int32, false);
        let field = Field::new("", DataType::ListView(item.into()), true);
        let result = array.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert!(view.values().is_empty());
        for (i, present) in valid.into_iter().enumerate() {
            assert_eq!(view.is_valid(i), present);
            assert!(view.value(i).is_empty());
        }
        Ok(())
    }

    #[rstest]
    #[case(10, 69)]
    #[case(75, 69)]
    #[case(500, 73)]
    #[case(790, 73)]
    fn export_preserves_shared_ranges(
        #[case] far: u32,
        #[case] distinct: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // The 80 visible entries cover fewer than 10% of the 800 child positions.
        let source = buffer![0i32..800];
        let array = ListViewArray::try_new(
            source.clone().into_array(),
            buffer![far, 10, 74, far, 200, 800].into_array(),
            buffer![4u16, 67, 5, 4, 80, 0].into_array(),
            Validity::from_iter([true, true, true, true, false, true]),
            &mut ctx,
        )?;
        let item = Field::new("item", DataType::Int32, false);
        let field = Field::new("", DataType::ListView(item.into()), true);
        let result = array.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(view.values().len(), distinct);
        let child = view.values().as_any().downcast_ref::<Int32Array>().unwrap();
        assert!(
            !source
                .as_slice()
                .as_ptr_range()
                .contains(&child.values().as_ptr())
        );
        assert_eq!(view.value_offsets()[0], view.value_offsets()[3]);
        assert!(view.is_null(4));
        assert_eq!(view.value_size(4), 0);
        assert_eq!(view.value_size(5), 0);
        assert!(view.value(4).is_empty());
        assert!(view.value(5).is_empty());
        let far = far as i32;
        for (row, range) in [
            (0, far..far + 4),
            (1, 10..77),
            (2, 74..79),
            (3, far..far + 4),
        ] {
            assert_eq!(
                view.value(row).to_data(),
                Int32Array::from_iter_values(range).to_data()
            );
        }
        Ok(())
    }

    #[rstest]
    #[case(0)]
    #[case(987)]
    fn large_list_view_keeps_shared_prefixes(#[case] start: i64) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let offsets = buffer![start, start, start];
        let source = buffer![0i32..1000];
        let array = ListViewArray::try_new(
            source.clone().into_array(),
            offsets.clone().into_array(),
            buffer![2i32, 3, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let item = Field::new("item", DataType::Int32, false);
        let field = Field::new("", DataType::LargeListView(item.into()), false);
        let result = array.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i64>>()
            .unwrap();
        assert_eq!(view.value_offsets(), &[0, 0, 0]);
        if start == 0 {
            assert_eq!(view.value_offsets().as_ptr(), offsets.as_ptr());
        }
        assert_eq!(view.value_sizes(), &[2, 3, 2]);
        let child = view.values().as_any().downcast_ref::<Int32Array>().unwrap();
        assert!(
            !source
                .as_slice()
                .as_ptr_range()
                .contains(&child.values().as_ptr())
        );
        let start = i32::try_from(start)?;
        assert_eq!(
            view.values().to_data(),
            Int32Array::from_iter_values(start..start + 3).to_data()
        );
        Ok(())
    }

    #[rstest]
    #[case(50, &[1, 10, 40], 2, &[1, 2, 40, 41])]
    #[case(5000, &[4000, 23, 10, 4000, 900], 1, &[4000, 10, 4000, 900])]
    fn gathered_views_skip_null_ranges_and_preserve_order(
        #[case] len: i32,
        #[case] offsets: &[u32],
        #[case] size: u16,
        #[case] expected: &[i32],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ListViewArray::try_new(
            buffer![0i32..len].into_array(),
            PrimitiveArray::from_iter(offsets.iter().copied()).into_array(),
            ConstantArray::new(size, offsets.len()).into_array(),
            Validity::from_iter((0..offsets.len()).map(|i| i != 1)),
            &mut ctx,
        )?;
        let item = Field::new("item", DataType::Int32, false);
        let field = Field::new("", DataType::ListView(item.into()), true);
        let result = array.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let view = result
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(
            view.values().to_data(),
            Int32Array::from(expected.to_vec()).to_data()
        );
        for (i, &start) in offsets.iter().enumerate() {
            assert_eq!(view.is_null(i), i == 1);
            let end = if i == 1 {
                start
            } else {
                start + u32::from(size)
            };
            assert_eq!(
                view.value(i).to_data(),
                Int32Array::from_iter_values(start as i32..end as i32).to_data()
            );
        }
        Ok(())
    }

    #[test]
    fn trims_zero_copy_with_significant_trailing_waste() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Zero-copy-to-list array with 10 elements but only [0, 4) referenced -> 60% waste.
        // The conversion should trim the elements buffer down to the referenced range.
        let elements = PrimitiveArray::new(
            buffer![0i32, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            Validity::NonNullable,
        );
        let offsets = PrimitiveArray::new(buffer![0i32, 2], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![2i32, 2], Validity::NonNullable);
        let list_array = unsafe {
            ListViewArray::new_unchecked(
                elements.into_array(),
                offsets.into_array(),
                sizes.into_array(),
                Validity::NonNullable,
            )
            .with_zero_copy_to_list(true)
        };

        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::ListView(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt, true)), &mut ctx)?;

        let listview = arrow_array
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(listview.values().len(), 4);
        let expected = [Some(vec![0, 1]), Some(vec![2, 3])];
        assert_eq!(listview.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(listview.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    listview.value(index).to_data(),
                    Int32Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_to_arrow_listview_i32() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a ListViewArray with overlapping views: [[1, 2], [2, 3], [3, 4]]
        let elements = PrimitiveArray::new(buffer![1i32, 2, 3, 4], Validity::NonNullable);
        let offsets = PrimitiveArray::new(buffer![0i32, 1, 2], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![2i32, 2, 2], Validity::NonNullable);

        let list_array = ListViewArray::new(
            elements.into_array(),
            offsets.into_array(),
            sizes.into_array(),
            Validity::AllValid,
            &mut ctx,
        );

        // Convert to Arrow ListView with i32 offsets.
        let field = Field::new("item", DataType::Int32, false);
        let arrow_dt = DataType::ListView(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt.clone(), true)), &mut ctx)?;

        // Verify the type is correct.
        assert_eq!(arrow_array.data_type(), &arrow_dt);

        // Downcast and verify the structure.
        let listview = arrow_array
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();

        assert_eq!(listview.len(), 3);

        // Verify first list view [1, 2].
        let first_list = listview.value(0);
        assert_eq!(first_list.len(), 2);
        let first_values = first_list.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first_values.value(0), 1);
        assert_eq!(first_values.value(1), 2);

        // Verify second list view [2, 3].
        let second_list = listview.value(1);
        assert_eq!(second_list.len(), 2);
        let second_values = second_list.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(second_values.value(0), 2);
        assert_eq!(second_values.value(1), 3);
        let expected = [Some(vec![1, 2]), Some(vec![2, 3]), Some(vec![3, 4])];
        assert_eq!(listview.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(listview.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    listview.value(index).to_data(),
                    Int32Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_to_arrow_listview_i64() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a ListViewArray with nullable elements: [[100], null, [200, 300]]
        let elements = PrimitiveArray::new(buffer![100i64, 200, 300], Validity::NonNullable);
        let offsets = PrimitiveArray::new(buffer![0i64, 1, 1], Validity::NonNullable);
        let sizes = PrimitiveArray::new(buffer![1i64, 0, 2], Validity::NonNullable);
        let validity = Validity::from_iter([true, false, true]);

        let list_array = unsafe {
            ListViewArray::new_unchecked(
                elements.into_array(),
                offsets.into_array(),
                sizes.into_array(),
                validity,
            )
            .with_zero_copy_to_list(true)
        };

        // Convert to Arrow LargeListView with i64 offsets.
        let field = Field::new("item", DataType::Int64, false);
        let arrow_dt = DataType::LargeListView(field.into());
        let arrow_array = list_array
            .into_array()
            .execute_arrow(Some(&Field::new("", arrow_dt.clone(), true)), &mut ctx)?;

        // Verify the type is correct.
        assert_eq!(arrow_array.data_type(), &arrow_dt);

        // Downcast and verify the structure.
        let listview = arrow_array
            .as_any()
            .downcast_ref::<GenericListViewArray<i64>>()
            .unwrap();

        assert_eq!(listview.len(), 3);
        assert!(!listview.is_null(0));
        assert!(listview.is_null(1));
        assert!(!listview.is_null(2));

        // Verify the third list [200, 300].
        let third_list = listview.value(2);
        assert_eq!(third_list.len(), 2);
        let third_values = third_list.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(third_values.value(0), 200);
        assert_eq!(third_values.value(1), 300);
        let expected = [Some(vec![100]), None, Some(vec![200, 300])];
        assert_eq!(listview.len(), expected.len());
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(listview.is_null(index), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(
                    listview.value(index).to_data(),
                    Int64Array::from(expected).to_data()
                );
            }
        }
        Ok(())
    }
}
