// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::AsPrimitive;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ChunkedArray;
use crate::arrays::FixedSizeList;
use crate::arrays::FixedSizeListArray;
use crate::arrays::List;
use crate::arrays::ListView;
use crate::arrays::ListViewArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::Struct;
use crate::arrays::StructArray;
use crate::arrays::Variant;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::chunked::array::ChunkedSlots;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use crate::arrays::list::ListArraySlotsExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::VariantBuilder;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_integer_ptype;
use crate::matcher::Matcher;
use crate::validity::Validity;

pub(super) struct ListChunks;

impl Matcher for ListChunks {
    type Match<'a> = ();

    fn try_match(array: &ArrayRef) -> Option<()> {
        (array.is::<List>() || array.is::<ListView>()).then_some(())
    }
}

/// Executes chunks into the required encoding one at a time, then transposes their children.
pub(super) fn swizzle<V: Matcher + 'static>(
    array: ChunkedArray,
    finish: impl FnOnce(ChunkedArray) -> VortexResult<ArrayRef>,
) -> VortexResult<ExecutionResult> {
    let next_chunk = array
        .next_child_slot
        .saturating_sub(ChunkedSlots::CHUNKS_OFFSET);
    let needs_execution = array
        .iter_chunks()
        .enumerate()
        .skip(next_chunk)
        .find(|(_, chunk)| !V::matches(chunk))
        .map(|(idx, _)| idx + ChunkedSlots::CHUNKS_OFFSET);
    if let Some(slot) = needs_execution {
        // Resume at this slot, not after it: single-step execution may hand the chunk back
        // before it matches `V`.
        return Ok(ExecutionResult::execute_slot::<V>(
            array.with_next_child_slot(slot),
            slot,
        ));
    }

    Ok(ExecutionResult::done(finish(array)?))
}

pub(super) fn swizzle_fixed_size_list(array: ChunkedArray) -> VortexResult<ArrayRef> {
    let DType::FixedSizeList(element_dtype, list_size, _) = array.dtype() else {
        unreachable!("called only for a fixed-size list dtype")
    };
    // Canonical FSL children are trimmed to list_size * len; their elements concatenate directly.
    let element_chunks: Vec<_> = array
        .iter_chunks()
        .map(|chunk| chunk.as_::<FixedSizeList>().elements().clone())
        .collect();
    let validity = array.validity()?;
    // SAFETY: all chunks share the parent's FSL dtype, so their elements share element_dtype
    // and their lengths sum to list_size * array.len(). The parent supplies the combined validity.
    Ok(unsafe {
        let elements = ChunkedArray::new_unchecked(element_chunks, element_dtype.as_ref().clone())
            .into_array();
        FixedSizeListArray::new_unchecked(elements, *list_size, validity, array.len()).into_array()
    })
}

pub(super) fn swizzle_struct(array: ChunkedArray) -> VortexResult<ArrayRef> {
    let struct_fields = array.dtype().as_struct_fields();
    let chunks: Vec<_> = array
        .iter_chunks()
        .map(|chunk| chunk.as_::<Struct>())
        .collect();
    let fields = struct_fields.fields().enumerate().map(|(idx, dtype)| {
        let children = chunks.iter().map(|chunk| chunk.unmasked_field(idx).clone());
        // SAFETY: each chunk has the parent's struct dtype, which fixes each field's dtype.
        unsafe { ChunkedArray::new_unchecked(children, dtype) }.into_array()
    });
    let validity = array.validity()?;
    // SAFETY: each field concatenates the same chunk lengths, summing to array.len(). Their
    // dtypes come from the parent and its validity applies to exactly those rows, including nulls.
    Ok(unsafe {
        StructArray::new_unchecked(fields, struct_fields.clone(), array.len(), validity)
            .into_array()
    })
}

pub(super) fn swizzle_list(array: ChunkedArray, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let DType::List(element_dtype, _) = array.dtype() else {
        unreachable!("called only for a list dtype")
    };
    let element_dtype = element_dtype.as_ref().clone();
    if array.is_empty() {
        return Ok(Canonical::empty(array.dtype()).into_array());
    }

    let all_zctl_list_views = array
        .iter_chunks()
        .filter(|chunk| !chunk.is_empty())
        .all(|chunk| {
            chunk
                .as_opt::<ListView>()
                .is_some_and(|list| list.is_zero_copy_to_list())
        });
    if all_zctl_list_views {
        let fits_i32 = array
            .iter_chunks()
            .filter(|chunk| !chunk.is_empty())
            .try_fold(0usize, |acc, chunk| {
                acc.checked_add(chunk.as_::<ListView>().elements().len())
            })
            .is_some_and(|total| total <= i32::MAX as usize);
        return if fits_i32 {
            swizzle_zctl_list_views::<i32>(array, &element_dtype, ctx)
        } else {
            swizzle_zctl_list_views::<u64>(array, &element_dtype, ctx)
        };
    }

    let mut elements = Vec::with_capacity(array.nchunks());
    let mut offsets = ctx.allocator().zeroed::<u64>(array.len());
    let mut sizes = ctx.allocator().zeroed::<u64>(array.len());
    let mut element_base = 0usize;
    let mut row = 0;
    let mut zero_copy_to_list = true;

    for chunk in array.iter_chunks() {
        if chunk.is_empty() {
            continue;
        }
        let offsets_out = &mut offsets.as_mut_slice()[row..row + chunk.len()];
        let sizes_out = &mut sizes.as_mut_slice()[row..row + chunk.len()];
        let window = if let Some(list) = chunk.as_opt::<List>() {
            list_window(list, offsets_out, sizes_out, ctx)?
        } else {
            list_view_window(chunk.as_::<ListView>(), offsets_out, sizes_out, ctx)?
        };

        let start =
            usize::try_from(window.start).vortex_expect("offset is bounded by elements.len()");
        let end =
            usize::try_from(window.end).vortex_expect("view end is bounded by elements.len()");
        let next_base = element_base
            .checked_add(end - start)
            .ok_or_else(|| vortex_err!("combined list elements length overflow"))?;
        for offset in offsets_out {
            *offset = (*offset - start as u64) + element_base as u64;
        }
        elements.push(window.elements.slice(start..end)?);
        zero_copy_to_list &= window.zero_copy_to_list;
        element_base = next_base;
        row += chunk.len();
    }
    let validity = array.validity()?;
    // SAFETY: element dtypes come from the common list dtype. Offsets/sizes are non-nullable u64
    // arrays with one entry per row. Trimming and rebasing preserve each validated view's bounds,
    // and the checked combined length prevents overflow. Validity comes from the parent. If every
    // chunk is zero-copyable, trimming makes adjacent chunks meet without gaps or overlaps.
    Ok(unsafe {
        let elements = ChunkedArray::new_unchecked(elements, element_dtype).into_array();
        let offsets =
            PrimitiveArray::new_unchecked(offsets.freeze(), Validity::NonNullable).into_array();
        let sizes =
            PrimitiveArray::new_unchecked(sizes.freeze(), Validity::NonNullable).into_array();
        ListViewArray::new_unchecked(elements, offsets, sizes, validity)
            .with_zero_copy_to_list(zero_copy_to_list)
            .into_array()
    })
}

/// Fast path for chunked zero-copy-to-list [`ListView`] arrays.
///
/// Rebases offsets in a single pass into an uninitialized buffer (sized with +1 spare element so
/// Arrow `List` export can push the final offset without reallocating) and keeps `sizes` lazy as a
/// [`ChunkedArray`] so Arrow `List` export only reads the final scalar of each chunk instead of
/// decompressing every chunk's sizes.
fn swizzle_zctl_list_views<OutOffset>(
    array: ChunkedArray,
    element_dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    OutOffset: IntegerPType,
    u64: AsPrimitive<OutOffset>,
{
    let mut elements = Vec::with_capacity(array.nchunks());
    let mut size_chunks = Vec::with_capacity(array.nchunks());
    // Reserve one extra slot so downstream Arrow List export can append the final end offset in
    // place without reallocating and copying the offsets buffer.
    let mut offsets =
        BufferMut::<OutOffset>::with_capacity_in(array.len() + 1, ctx.allocator().clone());
    let mut element_base = 0usize;

    for chunk in array.iter_chunks() {
        if chunk.is_empty() {
            continue;
        }
        let list = chunk.as_::<ListView>();
        let chunk_offsets = list.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let last = chunk.len() - 1;
        let last_size: u64 = list
            .sizes()
            .execute_scalar(last, ctx)?
            .as_primitive()
            .as_::<u64>()
            .vortex_expect("list view sizes are non-nullable non-negative integers");

        let (start, end) = match_each_integer_ptype!(chunk_offsets.ptype(), |O| {
            let slice = chunk_offsets.as_slice::<O>();
            let start: u64 = AsPrimitive::<u64>::as_(slice[0]);
            let last_offset: u64 = AsPrimitive::<u64>::as_(slice[last]);
            let end = last_offset
                .checked_add(last_size)
                .ok_or_else(|| vortex_err!("list view end overflow"))?;
            let base = element_base as u64;
            offsets.extend(slice.iter().map(|&offset| {
                let offset_u64: u64 = AsPrimitive::<u64>::as_(offset);
                AsPrimitive::<OutOffset>::as_((offset_u64 - start) + base)
            }));
            (start, end)
        });

        let start = usize::try_from(start).vortex_expect("offset is bounded by elements.len()");
        let end = usize::try_from(end).vortex_expect("view end is bounded by elements.len()");
        let next_base = element_base
            .checked_add(end - start)
            .ok_or_else(|| vortex_err!("combined list elements length overflow"))?;
        elements.push(list.elements().slice(start..end)?);
        size_chunks.push(list.sizes().clone());
        element_base = next_base;
    }

    let sizes = join_list_sizes(size_chunks)?;
    let validity = array.validity()?;
    // SAFETY: element dtypes come from the common list dtype. Every chunk is validated as
    // zero-copy-to-list, so trimming each chunk to `start..end` and rebasing offsets by
    // `element_base` keeps views contiguous without gaps or overlaps, and `OutOffset` holds
    // `element_base` without truncation (checked by caller). `sizes` has the exact length and
    // non-nullable integer values of every chunk.
    Ok(unsafe {
        let elements = if elements.len() == 1 {
            elements.pop().vortex_expect("single element chunk")
        } else {
            ChunkedArray::new_unchecked(elements, element_dtype.clone()).into_array()
        };
        let offsets =
            PrimitiveArray::new_unchecked(offsets.freeze(), Validity::NonNullable).into_array();
        ListViewArray::new_unchecked(elements, offsets, sizes, validity)
            .with_zero_copy_to_list(true)
            .into_array()
    })
}

/// Joins non-empty list-view `sizes` chunks into one lazy integer array without decompressing them.
fn join_list_sizes(mut size_chunks: Vec<ArrayRef>) -> VortexResult<ArrayRef> {
    if size_chunks.len() == 1 {
        return Ok(size_chunks.pop().vortex_expect("single sizes chunk"));
    }

    let first_ptype = size_chunks[0].dtype().as_ptype();
    let target_ptype = if size_chunks
        .iter()
        .all(|chunk| chunk.dtype().as_ptype() == first_ptype)
    {
        first_ptype
    } else {
        let max_width = size_chunks
            .iter()
            .map(|chunk| chunk.dtype().as_ptype().byte_width())
            .max()
            .vortex_expect("non-empty sizes chunks");
        match max_width {
            1 => PType::U8,
            2 => PType::U16,
            4 => PType::U32,
            _ => PType::U64,
        }
    };
    let target_dtype = DType::Primitive(target_ptype, Nullability::NonNullable);
    let cast_chunks: Vec<ArrayRef> = size_chunks
        .into_iter()
        .map(|chunk| {
            if chunk.dtype() == &target_dtype {
                Ok(chunk)
            } else {
                chunk.cast(target_dtype.clone())
            }
        })
        .collect::<VortexResult<_>>()?;
    // SAFETY: every chunk has been cast to `target_dtype`.
    Ok(unsafe { ChunkedArray::new_unchecked(cast_chunks, target_dtype) }.into_array())
}

/// The range of child elements that one list chunk references.
struct ElementWindow {
    elements: ArrayRef,
    start: u64,
    end: u64,
    zero_copy_to_list: bool,
}

/// Writes the `u64` offsets and sizes of a [`List`] chunk and returns its element window.
fn list_window(
    list: ArrayView<'_, List>,
    offsets_out: &mut [u64],
    sizes_out: &mut [u64],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ElementWindow> {
    let chunk_offsets = list.offsets().clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(chunk_offsets.ptype(), |O| {
        for ((out, size), pair) in offsets_out
            .iter_mut()
            .zip(sizes_out.iter_mut())
            .zip(chunk_offsets.as_slice::<O>().windows(2))
        {
            let start: u64 = pair[0].as_();
            let end: u64 = pair[1].as_();
            *out = start;
            *size = end - start;
        }
    });

    let last = offsets_out.len() - 1;
    Ok(ElementWindow {
        elements: list.elements().clone(),
        start: offsets_out[0],
        end: offsets_out[last] + sizes_out[last],
        zero_copy_to_list: true,
    })
}

/// Writes the `u64` offsets and sizes of a [`ListView`] chunk and returns its element window.
fn list_view_window(
    list: ArrayView<'_, ListView>,
    offsets_out: &mut [u64],
    sizes_out: &mut [u64],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ElementWindow> {
    let chunk_offsets = list.offsets().clone().execute::<PrimitiveArray>(ctx)?;
    let chunk_sizes = list.sizes().clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(chunk_offsets.ptype(), |O| {
        for (out, &offset) in offsets_out.iter_mut().zip(chunk_offsets.as_slice::<O>()) {
            *out = offset.as_();
        }
    });
    match_each_integer_ptype!(chunk_sizes.ptype(), |S| {
        for (out, &size) in sizes_out.iter_mut().zip(chunk_sizes.as_slice::<S>()) {
            *out = size.as_();
        }
    });

    // Exact views bound their window with the first and last row. Other layouts need
    // both extrema so that overlaps and interior gaps remain unchanged.
    let (start, end) = if list.is_zero_copy_to_list() {
        let last = offsets_out.len() - 1;
        (offsets_out[0], offsets_out[last] + sizes_out[last])
    } else {
        offsets_out
            .iter()
            .zip(sizes_out.iter())
            .fold((u64::MAX, 0), |(start, end), (&offset, &size)| {
                (start.min(offset), end.max(offset + size))
            })
    };

    Ok(ElementWindow {
        elements: list.elements().clone(),
        start,
        end,
        zero_copy_to_list: list.is_zero_copy_to_list(),
    })
}

pub(super) fn swizzle_variant(
    array: ChunkedArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // The builder merges consecutive chunks of storage whose encoding has a storage builder, and
    // pads the shredded child with nulls for chunks that have none.
    let mut builder = VariantBuilder::new(array.dtype().nullability());
    builder.reserve_chunks(array.nchunks());
    for chunk in array.iter_chunks() {
        builder.append_variant_array(&chunk.as_::<Variant>().into_owned(), ctx)?;
    }
    builder.finish_into_variant().map(IntoArray::into_array)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::ExecutionCtx;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::Chunked;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::ListArray;
    use crate::arrays::ListViewArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VariantArray;
    use crate::arrays::listview::ListViewArraySlotsExt;
    use crate::arrays::listview::list_from_list_view;
    use crate::arrays::variant::VariantArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::dtype::DType::Variant as VariantDType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::PType;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    /// A shared session for these chunked-array tests, used to create execution contexts.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn variant_scalar(value: i32) -> Scalar {
        Scalar::variant(Scalar::primitive(value, NonNullable))
    }

    fn variant_core(values: impl IntoIterator<Item = i32>) -> VortexResult<ArrayRef> {
        Ok(ChunkedArray::try_new(
            values
                .into_iter()
                .map(|value| ConstantArray::new(variant_scalar(value), 1).into_array()),
            VariantDType(NonNullable),
        )?
        .into_array())
    }

    fn variant_chunk(values: impl IntoIterator<Item = i32>) -> VortexResult<VariantArray> {
        VariantArray::try_new(variant_core(values)?, None)
    }

    fn variant_chunk_with_shredded(
        values: impl IntoIterator<Item = i32>,
        shredded: ArrayRef,
    ) -> VortexResult<VariantArray> {
        VariantArray::try_new(variant_core(values)?, Some(shredded))
    }

    fn into_variant(canonical: Canonical) -> VortexResult<VariantArray> {
        match canonical {
            Canonical::Variant(array) => Ok(array),
            other => {
                vortex_bail!("expected Variant canonical array, got {other:?}")
            }
        }
    }

    fn assert_variant_values(array: &VariantArray, expected: &[i32]) -> VortexResult<()> {
        assert_eq!(array.dtype(), &VariantDType(NonNullable));
        assert_eq!(array.len(), expected.len());
        let mut ctx = SESSION.create_execution_ctx();

        for (idx, expected) in expected.iter().copied().enumerate() {
            let scalar = array.execute_scalar(idx, &mut ctx)?;
            let actual = scalar
                .as_variant()
                .value()
                .and_then(|value| value.as_primitive().as_::<i32>());
            assert_eq!(actual, Some(expected), "row {idx}");
        }

        Ok(())
    }

    /// Each chunk executes to a Variant before the builder joins them, and the rows of a chunk
    /// without a shredded child are null in the shredded child.
    #[test]
    fn canonicalize_variant_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunked = ChunkedArray::try_new(
            vec![
                variant_chunk_with_shredded([1], PrimitiveArray::from_iter([10i32]).into_array())?
                    .into_array(),
                variant_chunk([2])?.into_array(),
                variant_chunk_with_shredded([3], PrimitiveArray::from_iter([30i32]).into_array())?
                    .into_array(),
            ],
            VariantDType(NonNullable),
        )?
        .into_array();

        let variant = into_variant(chunked.execute::<Canonical>(&mut ctx)?)?;
        let shredded = variant
            .shredded()
            .ok_or_else(|| vortex_err!("expected shredded child"))?;

        assert_arrays_eq!(
            shredded,
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]),
            &mut ctx
        );
        assert_variant_values(&variant, &[10, 2, 30])
    }

    #[test]
    fn canonicalize_variant_chunks_empty() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunked = ChunkedArray::try_new(vec![], VariantDType(NonNullable))?.into_array();

        let variant = into_variant(chunked.execute::<Canonical>(&mut ctx)?)?;

        assert_eq!(variant.len(), 0);
        assert!(variant.shredded().is_none());
        Ok(())
    }

    fn list_view(
        elements: ArrayRef,
        offsets: &[u32],
        sizes: &[u32],
        ctx: &mut ExecutionCtx,
    ) -> ArrayRef {
        ListViewArray::new(
            elements,
            PrimitiveArray::from_iter(offsets.iter().copied()).into_array(),
            PrimitiveArray::from_iter(sizes.iter().copied()).into_array(),
            Validity::NonNullable,
            ctx,
        )
        .into_array()
    }

    #[test]
    fn list_chunks_drop_an_empty_chunks_elements() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunks = vec![
            list_view(buffer![1i32, 2].into_array(), &[0], &[2], &mut ctx),
            // No lists, but still an element.
            list_view(buffer![99i32].into_array(), &[], &[], &mut ctx),
            list_view(buffer![3i32].into_array(), &[0], &[1], &mut ctx),
        ];
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        // Converting to a list reads the elements back to back, so a leftover 99 would land in
        // the first list.
        let list = list_from_list_view(chunked.execute::<ListViewArray>(&mut ctx)?, &mut ctx)?;
        let expected = ListArray::try_new(
            buffer![1i32, 2, 3].into_array(),
            buffer![0u32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert_arrays_eq!(list, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn zctl_list_chunks_keep_i32_offsets_and_lazy_sizes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Chunk 0 has u8 sizes; chunk 1 has u16 sizes and a non-zero starting offset (sliced).
        let chunk0 = unsafe {
            ListViewArray::new_unchecked(
                buffer![10i32, 20, 30].into_array(),
                buffer![0u32, 2].into_array(),
                buffer![2u8, 1].into_array(),
                Validity::NonNullable,
            )
            .with_zero_copy_to_list(true)
        }
        .into_array();
        let chunk1 = unsafe {
            ListViewArray::new_unchecked(
                buffer![99i32, 40, 50, 60].into_array(),
                buffer![1u32, 1, 3].into_array(),
                buffer![0u16, 2, 1].into_array(),
                Validity::NonNullable,
            )
            .with_zero_copy_to_list(true)
        }
        .into_array();
        let dtype = chunk0.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk0, chunk1], dtype)?.into_array();

        let swizzled = chunked.execute::<ListViewArray>(&mut ctx)?;
        assert!(swizzled.is_zero_copy_to_list());
        assert_eq!(swizzled.offsets().dtype().as_ptype(), PType::I32);
        assert!(swizzled.sizes().is::<Chunked>());

        let list = list_from_list_view(swizzled, &mut ctx)?;
        let expected = ListArray::try_new(
            buffer![10i32, 20, 30, 40, 50, 60].into_array(),
            buffer![0u32, 2, 3, 3, 5, 6].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert_arrays_eq!(list, expected, &mut ctx);
        Ok(())
    }
}
