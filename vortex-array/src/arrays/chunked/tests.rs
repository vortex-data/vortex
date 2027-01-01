// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Deref;
use std::sync::Arc;
use std::sync::LazyLock;

use rand::RngExt;
use rand::SeedableRng;
use rand::prelude::StdRng;
use rstest::rstest;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::AnyCanonical;
use crate::ArrayDeserialization;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySlots;
use crate::Canonical;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::array::TypedArrayRef;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::DictArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListArray;
use crate::arrays::ListViewArray;
use crate::arrays::NullArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::chunked::ChunkedData;
use crate::arrays::chunked::array::ChunkedArraySlotsExt;
use crate::arrays::chunked::vtable::WIRE_CHUNK_OFFSETS_CHILD;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
use crate::assert_arrays_eq;
use crate::builders::builder_with_capacity_in;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::PType::I32;
use crate::executor::execute_into_builder;
use crate::serde::ArrayChildren;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

struct OffsetsOnly<'a> {
    offsets: &'a ArrayRef,
    nchunks: usize,
}

impl ArrayChildren for OffsetsOnly<'_> {
    fn get(&self, index: usize, _dtype: &DType, len: usize) -> VortexResult<ArrayRef> {
        assert_eq!(
            index, WIRE_CHUNK_OFFSETS_CHILD,
            "attempted to decode data child {index} with length {len}"
        );

        // Return the actual offset count so the test can exercise a count mismatch.
        Ok(self.offsets.clone())
    }

    fn len(&self) -> usize {
        self.nchunks + 1
    }
}

struct VecChildren(Vec<ArrayRef>);

impl ArrayChildren for VecChildren {
    fn get(&self, index: usize, dtype: &DType, len: usize) -> VortexResult<ArrayRef> {
        let child = self
            .0
            .as_slice()
            .get(index)
            .ok_or_else(|| vortex_err!("missing child {index}"))?
            .clone();
        assert_eq!(child.dtype(), dtype);
        assert_eq!(child.len(), len);
        Ok(child)
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

#[rstest]
#[case::empty(&[], 0, 0, "must have at least one chunk offset")]
#[case::nonzero_start(&[1, 3], 1, 3, "must start at zero")]
#[case::decreasing(&[0, 2, 1, 3], 3, 3, "must be nondecreasing")]
#[case::wrong_end(&[0, usize::MAX], 1, 3, "must end at the array length")]
#[case::too_few(&[0, 3], 2, 3, "must have one more chunk offset than chunks")]
#[case::too_many(&[0, 1, 3], 1, 3, "must have one more chunk offset than chunks")]
fn rejects_invalid_chunk_offsets(
    #[case] offsets: &[usize],
    #[case] nchunks: usize,
    #[case] len: usize,
    #[case] expected_error: &str,
) {
    let dtype = DType::from(PType::U64);
    let offset_array = ChunkedData::make_chunk_offsets_array(offsets);
    let children = OffsetsOnly {
        offsets: &offset_array,
        nchunks,
    };
    let parts = ArrayDeserialization::new(Chunked.id(), &dtype, len, &[], &[], &children);
    let err = Chunked.deserialize(parts, &SESSION).unwrap_err();
    assert!(err.to_string().contains(expected_error), "{err}");

    let mut slots = ArraySlots::with_capacity(nchunks);
    slots.resize(nchunks, Some(buffer![0u64, 0].into_array()));
    let err = ChunkedArray::try_from_parts(ArrayParts::new(
        Chunked,
        dtype,
        len,
        ChunkedData::with_offsets(Arc::from(offsets)),
        slots,
    ))
    .unwrap_err();
    assert!(err.to_string().contains(expected_error), "{err}");
}

fn chunked_array() -> ChunkedArray {
    ChunkedArray::try_new(
        vec![
            buffer![1u64, 2, 3].into_array(),
            buffer![4u64, 5, 6].into_array(),
            buffer![7u64, 8, 9].into_array(),
        ],
        DType::Primitive(PType::U64, Nullability::NonNullable),
    )
    .unwrap()
}

fn dictionary_chunks(chunk_count: usize) -> (ArrayRef, PrimitiveArray) {
    let mut expected = Vec::new();
    let chunks = (0..chunk_count)
        .map(|_| {
            let mut rng = StdRng::seed_from_u64(0);
            let values: Vec<u32> = (0..3).map(|_| rng.random()).collect();
            let codes: Vec<u16> = (0..8)
                .map(|_| u16::try_from(rng.random_range(0usize..3)).unwrap())
                .collect();
            expected.extend(codes.iter().map(|&code| values[usize::from(code)]));
            DictArray::try_new(
                PrimitiveArray::from_iter(codes).into_array(),
                PrimitiveArray::from_iter(values).into_array(),
            )
            .unwrap()
            .into_array()
        })
        .collect::<ChunkedArray>()
        .into_array();
    (chunks, PrimitiveArray::from_iter(expected))
}

#[test]
fn builder_kernel_path_canonicalizes_primitive_chunks() {
    let mut ctx = SESSION.create_execution_ctx();

    let array = chunked_array().into_array();
    let dtype = array.dtype().clone();
    let len = array.len();

    let builder =
        builder_with_capacity_in(&dtype, len, vortex_buffer::BufferAllocatorRef::static_ref());
    // Clone the array into the builder path — the test also holds `array` so refcount > 1 on
    // entry, which previously caused `take_slot_unchecked` to silently keep slots populated.
    let mut builder = execute_into_builder(array.clone(), builder, &mut ctx).unwrap();
    let output = builder.finish();
    drop(array);

    assert_arrays_eq!(
        output,
        PrimitiveArray::from_iter([1u64, 2, 3, 4, 5, 6, 7, 8, 9]),
        &mut ctx
    );
}

#[test]
fn builder_kernel_nested_chunked_of_chunked() {
    let mut ctx = SESSION.create_execution_ctx();

    let inner_1 = ChunkedArray::try_new(
        vec![buffer![1u64, 2].into_array(), buffer![3u64].into_array()],
        DType::Primitive(PType::U64, Nullability::NonNullable),
    )
    .unwrap()
    .into_array();
    let inner_2 = ChunkedArray::try_new(
        vec![buffer![4u64, 5, 6].into_array()],
        DType::Primitive(PType::U64, Nullability::NonNullable),
    )
    .unwrap()
    .into_array();
    let outer = ChunkedArray::try_new(
        vec![inner_1, inner_2],
        DType::Primitive(PType::U64, Nullability::NonNullable),
    )
    .unwrap()
    .into_array();

    let dtype = outer.dtype().clone();
    let len = outer.len();
    let builder =
        builder_with_capacity_in(&dtype, len, vortex_buffer::BufferAllocatorRef::static_ref());
    let mut builder = execute_into_builder(outer, builder, &mut ctx).unwrap();
    let output = builder.finish();

    assert_arrays_eq!(
        output,
        PrimitiveArray::from_iter([1u64, 2, 3, 4, 5, 6]),
        &mut ctx
    );
}

#[test]
fn builder_kernel_path_repeated_shared_chunked_dict_execution() {
    let mut ctx = SESSION.create_execution_ctx();

    let (array, expected) = dictionary_chunks(3);
    let keep_alive = array.clone();
    let dtype = array.dtype().clone();
    let len = array.len();

    let first = {
        let builder =
            builder_with_capacity_in(&dtype, len, vortex_buffer::BufferAllocatorRef::static_ref());
        let mut builder = execute_into_builder(array.clone(), builder, &mut ctx).unwrap();
        builder.finish()
    };

    let second = {
        let builder =
            builder_with_capacity_in(&dtype, len, vortex_buffer::BufferAllocatorRef::static_ref());
        let mut builder = execute_into_builder(array, builder, &mut ctx).unwrap();
        builder.finish()
    };

    drop(keep_alive);

    assert_arrays_eq!(first, expected, &mut ctx);
    assert_arrays_eq!(second, expected, &mut ctx);
}

#[test]
fn execute_path_repeated_shared_chunked_dict_execution() {
    let mut ctx = SESSION.create_execution_ctx();
    let (array, expected) = dictionary_chunks(3);
    let keep_alive = array.clone();

    let first = array
        .clone()
        .execute::<Canonical>(&mut ctx)
        .unwrap()
        .into_array();

    let second = array.execute::<Canonical>(&mut ctx).unwrap().into_array();

    drop(keep_alive);

    assert_arrays_eq!(first, expected, &mut ctx);
    assert_arrays_eq!(second, expected, &mut ctx);
}

#[rstest::rstest]
#[case(false, 2)]
#[case(true, 2)]
#[case(false, 0)]
#[case(true, 0)]
fn execute_path_repeated_shared_chunked_fsl(
    #[case] nested: bool,
    #[case] list_size: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = PrimitiveArray::from_iter(0..(2 * list_size)).into_array();
    let chunk = FixedSizeListArray::new(elements, list_size, Validity::from_iter([true, false]), 2)
        .into_array();
    let child = if nested {
        ChunkedArray::try_new(vec![chunk.clone()], chunk.dtype().clone())?.into_array()
    } else {
        chunk.clone()
    };
    let array =
        ChunkedArray::try_new(vec![child.clone(), child], chunk.dtype().clone())?.into_array();
    let expected = FixedSizeListArray::new(
        PrimitiveArray::from_iter((0..(2 * list_size)).chain(0..(2 * list_size))).into_array(),
        list_size,
        Validity::from_iter([true, false, true, false]),
        4,
    );

    for _ in 0..2 {
        let output = array.clone().execute::<Canonical>(&mut ctx)?.into_array();
        assert_arrays_eq!(output, expected.clone(), &mut ctx);
        assert_arrays_eq!(
            array.as_::<Chunked>().chunk(0).clone(),
            chunk.clone(),
            &mut ctx
        );
        assert_arrays_eq!(
            array.as_::<Chunked>().chunk(1).clone(),
            chunk.clone(),
            &mut ctx
        );
    }
    Ok(())
}

#[rstest::rstest]
#[case(false, 0)]
#[case(true, 0)]
#[case(false, 2)]
#[case(true, 2)]
fn swizzle_shared_structs(#[case] nested: bool, #[case] nfields: usize) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let field = buffer![10u64, 20].into_array();
    let names = (0..nfields).map(|idx| format!("field_{idx}")).collect();
    let chunk = StructArray::try_new(
        names,
        std::iter::repeat_n(field.clone(), nfields),
        2,
        Validity::from_iter([true, false]),
    )?;
    let expected = StructArray::try_new(
        chunk.names().clone(),
        std::iter::repeat_n(buffer![10u64, 20, 10, 20].into_array(), nfields),
        4,
        Validity::from_iter([true, false, true, false]),
    )?;
    let child = if nested {
        ChunkedArray::try_new(vec![chunk.clone().into_array()], chunk.dtype().clone())?.into_array()
    } else {
        chunk.clone().into_array()
    };
    let array =
        ChunkedArray::try_new(vec![child.clone(), child], chunk.dtype().clone())?.into_array();

    for _ in 0..2 {
        let output = array.clone().execute::<StructArray>(&mut ctx)?;
        if !nested {
            for idx in 0..nfields {
                assert!(ArrayRef::ptr_eq(
                    output.unmasked_field(idx).as_::<Chunked>().chunk(0),
                    &field,
                ));
            }
        }
        assert_arrays_eq!(output, expected.clone(), &mut ctx);
    }
    Ok(())
}

#[rstest::rstest]
#[case(false, false, false)]
#[case(true, false, false)]
#[case(false, true, false)]
#[case(true, true, false)]
#[case(false, true, true)]
#[case(true, true, true)]
fn swizzle_shared_lists(
    #[case] nested: bool,
    #[case] views: bool,
    #[case] overlapping: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validity = Validity::from_iter([true, false, true]);
    let chunk = if overlapping {
        ListViewArray::new(
            buffer![99i32, 10, 11, 12, 88].into_array(),
            buffer![2i64, 2, 1].into_array(),
            buffer![2i16, 1, 2].into_array(),
            validity,
            &mut ctx,
        )
        .into_array()
    } else if views {
        let view = ListViewArray::new(
            buffer![99i32, 11, 12, 42, 10, 11, 88].into_array(),
            buffer![1u32, 3, 4].into_array(),
            buffer![2u16, 1, 2].into_array(),
            validity,
            &mut ctx,
        );
        // SAFETY: the views are contiguous and non-overlapping, with unreferenced ends.
        unsafe { view.with_zero_copy_to_list(true) }.into_array()
    } else {
        ListArray::try_new(
            buffer![99i32, 11, 12, 42, 10, 11, 88].into_array(),
            buffer![1i32, 3, 4, 6].into_array(),
            validity,
            &mut ctx,
        )?
        .into_array()
    };
    let child = if nested {
        ChunkedArray::try_new(vec![chunk.clone()], chunk.dtype().clone())?.into_array()
    } else {
        chunk.clone()
    };
    let array =
        ChunkedArray::try_new(vec![child.clone(), child], chunk.dtype().clone())?.into_array();
    let expected = ListArray::try_new(
        buffer![11i32, 12, 0, 10, 11, 11, 12, 0, 10, 11].into_array(),
        buffer![0u64, 2, 3, 5, 7, 8, 10].into_array(),
        Validity::from_iter([true, false, true, true, false, true]),
        &mut ctx,
    )?;

    for _ in 0..2 {
        let output = array.clone().execute::<ListViewArray>(&mut ctx)?;
        assert_eq!(output.elements().len(), if overlapping { 6 } else { 10 });
        assert_eq!(output.is_zero_copy_to_list(), !overlapping);
        assert_arrays_eq!(output, expected.clone(), &mut ctx);
    }
    Ok(())
}

#[test]
fn swizzle_empty_list_rows() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk = ListArray::try_new(
        buffer![1u64, 2, 3].into_array(),
        buffer![2u32, 2, 2].into_array(),
        Validity::from_iter([true, false]),
        &mut ctx,
    )?
    .into_array();
    let array = ChunkedArray::try_new(vec![chunk.clone(), chunk.clone()], chunk.dtype().clone())?;
    let output = array.into_array().execute::<ListViewArray>(&mut ctx)?;
    let expected = ListArray::try_new(
        Buffer::<u64>::empty().into_array(),
        buffer![0u32, 0, 0, 0, 0].into_array(),
        Validity::from_iter([true, false, true, false]),
        &mut ctx,
    )?;
    assert!(output.elements().is_empty());
    assert_arrays_eq!(output, expected, &mut ctx);
    Ok(())
}

/// Single steps can return a list chunk before it is a `List` or `ListView`.
#[test]
fn single_step_swizzle_list_revisits_unfinished_chunk() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = ListArray::try_new(
        buffer![1i32, 2, 3].into_array(),
        buffer![0u32, 1, 3].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let chunked = |chunks: Vec<ArrayRef>| {
        VortexResult::Ok(ChunkedArray::try_new(chunks, values.dtype().clone())?.into_array())
    };
    // One single step only executes the innermost array, leaving `inner` chunked.
    let inner = chunked(vec![
        chunked(vec![values.clone(), values.clone()])?,
        values.clone(),
    ])?;
    let mut array = chunked(vec![inner, values.clone()])?;

    for _ in 0..16 {
        if array.is::<AnyCanonical>() {
            break;
        }
        array = array.execute::<ArrayRef>(&mut ctx)?;
    }

    let expected = ListArray::try_new(
        buffer![1i32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3].into_array(),
        buffer![0u32, 1, 3, 4, 6, 7, 9, 10, 12].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?;
    assert_arrays_eq!(array, expected, &mut ctx);
    Ok(())
}

#[test]
fn execute_path_nested_chunked_dict_of_dict_into_canonical() {
    let mut ctx = SESSION.create_execution_ctx();
    let (inner_1, expected_1) = dictionary_chunks(2);
    let (inner_2, expected_2) = dictionary_chunks(3);
    let outer = ChunkedArray::try_new(vec![inner_1.clone(), inner_2], inner_1.dtype().clone())
        .unwrap()
        .into_array();
    let keep_alive = outer.clone();

    let expected = PrimitiveArray::from_iter(
        expected_1
            .as_slice::<u32>()
            .iter()
            .chain(expected_2.as_slice::<u32>())
            .copied(),
    );

    let first = outer
        .clone()
        .execute::<Canonical>(&mut ctx)
        .unwrap()
        .into_array();

    let second = outer.execute::<Canonical>(&mut ctx).unwrap().into_array();

    drop(keep_alive);

    assert_arrays_eq!(first, expected, &mut ctx);
    assert_arrays_eq!(second, expected, &mut ctx);
}

#[test]
fn with_slot_rewrites_chunk_and_offsets() {
    let mut ctx = SESSION.create_execution_ctx();
    let array = chunked_array().into_array();

    let replacement = buffer![1u64, 2, 3].into_array();
    // SAFETY: the replacement chunk has the same logical values as the original chunk; only the
    // physical child handle changes.
    let array = unsafe { array.with_slot(0, replacement.clone()) }.unwrap();
    let array = array.as_::<Chunked>();

    assert!(ArrayRef::ptr_eq(array.chunk(0), &replacement));
    assert_eq!(array.nchunks(), 3);
    assert_eq!(array.chunk_offset_values(), [0, 3, 6, 9]);
    assert_arrays_eq!(
        array.chunk(0).clone(),
        PrimitiveArray::from_iter([1u64, 2, 3]),
        &mut ctx
    );
    assert_arrays_eq!(
        array.array().clone(),
        PrimitiveArray::from_iter([1u64, 2, 3, 4, 5, 6, 7, 8, 9]),
        &mut ctx
    );
}

#[test]
fn with_slot_rejects_len_mismatch() {
    // SAFETY: this call is expected to fail the checked slot length invariant before any rewritten
    // array is returned or observed.
    let err = unsafe {
        chunked_array()
            .into_array()
            .with_slot(0, buffer![10u64, 11].into_array())
    }
    .unwrap_err();

    assert!(err.to_string().contains("physical rewrite"));
}

#[test]
pub fn pack_nested_structs() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let struct_array = StructArray::try_new(
        ["a"].into(),
        vec![VarBinViewArray::from_iter_str(["foo", "bar", "baz", "quak"]).into_array()],
        4,
        Validity::NonNullable,
    )?;
    let dtype = struct_array.dtype().clone();
    let chunked = ChunkedArray::try_new(
        vec![
            ChunkedArray::try_new(vec![struct_array.clone().into_array()], dtype.clone())?
                .into_array(),
        ],
        dtype,
    )?
    .into_array();
    assert_arrays_eq!(chunked, struct_array, &mut ctx);
    Ok(())
}

#[test]
pub fn pack_nested_lists() {
    let mut ctx = SESSION.create_execution_ctx();
    let l1 = ListArray::try_new(
        buffer![1, 2, 3, 4].into_array(),
        buffer![0, 3].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();

    let l2 = ListArray::try_new(
        buffer![5, 6].into_array(),
        buffer![0, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();

    let chunked_list = ChunkedArray::try_new(
        vec![l1.into_array(), l2.into_array()],
        DType::List(
            Arc::new(DType::Primitive(I32, Nullability::NonNullable)),
            Nullability::NonNullable,
        ),
    );

    let expected = ListArray::try_new(
        buffer![1, 2, 3, 5, 6].into_array(),
        buffer![0, 3, 5].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();
    assert_arrays_eq!(chunked_list.unwrap(), expected, &mut ctx);
}

/// Reads slots through a view that is dropped before the returned references are used. This
/// only compiles because the view accessors borrow for the view's lifetime rather than from the
/// local view.
fn view_slots(array: &ArrayRef) -> (&ArrayRef, &ArrayRef) {
    let view = array.as_::<Chunked>();
    let first = view.chunks().get(0).vortex_expect("first chunk");
    let second = view.chunks().get(1).vortex_expect("second chunk");
    (first, second)
}

#[test]
fn view_slot_accessors_outlive_local_view() {
    let mut ctx = SESSION.create_execution_ctx();
    let array = chunked_array().into_array();
    let (first, second) = view_slots(&array);
    assert_arrays_eq!(first, buffer![1u64, 2, 3].into_array(), &mut ctx);
    assert_arrays_eq!(second, buffer![4u64, 5, 6].into_array(), &mut ctx);
}

#[test]
fn chunk_offsets_cache_is_lazy_and_shared_across_clones() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = ChunkedArray::try_new(
        [buffer![1u64, 2].into_array(), buffer![3u64, 4].into_array()],
        DType::from(PType::U64),
    )?;
    assert!(array.chunk_offsets.get().is_none());

    // Iterating chunks and serializing should not force cache initialization.
    assert_eq!(array.iter_chunks().count(), 2);
    assert!(array.chunk_offsets.get().is_none());

    let serialized = Chunked
        .serialize(&array.clone().into_array(), &SESSION)?
        .ok_or_else(|| vortex_err!("Chunked serialization returned None"))?;
    assert_eq!(serialized.children.len(), 3);
    assert_arrays_eq!(
        serialized.children[WIRE_CHUNK_OFFSETS_CHILD].clone(),
        buffer![0u64, 2, 4].into_array(),
        &mut ctx
    );
    assert!(array.chunk_offsets.get().is_none());

    // Structural validation via try_from_parts does not force cache initialization.
    let parts = array
        .try_into_parts()
        .map_err(|_| vortex_err!("expected unique ChunkedArray"))?;
    let array = ChunkedArray::try_from_parts(parts)?;
    assert!(array.chunk_offsets.get().is_none());

    // First lookup initializes the cache.
    assert_eq!(array.chunk_offset_values(), [0, 2, 4]);
    let cached = array
        .chunk_offsets
        .get()
        .ok_or_else(|| vortex_err!("expected cached offsets after lookup"))?;

    // Cloning ChunkedData (e.g. via with_slot) shares the cached offsets allocation.
    let replacement = buffer![1u64, 2].into_array();
    // SAFETY: replacement has identical logical values and length.
    let rewritten = unsafe { array.clone().into_array().with_slot(0, replacement) }?;
    let rewritten_view = rewritten.as_::<Chunked>();
    let rewritten_cached = rewritten_view
        .chunk_offsets
        .get()
        .ok_or_else(|| vortex_err!("expected cached offsets to be preserved on clone"))?;
    assert!(Arc::ptr_eq(cached, rewritten_cached));
    Ok(())
}

#[test]
fn try_from_parts_rejects_stale_cached_offsets() -> VortexResult<()> {
    let array = ChunkedArray::try_new(
        [buffer![1u64, 2].into_array(), buffer![3u64, 4].into_array()],
        DType::from(PType::U64),
    )?;
    assert_eq!(array.chunk_offset_values(), [0, 2, 4]);

    let mut parts = array
        .try_into_parts()
        .map_err(|_| vortex_err!("expected unique ChunkedArray"))?;
    parts.slots[0] = Some(buffer![1u64].into_array());
    parts.slots[1] = Some(buffer![2u64, 3, 4].into_array());

    let Err(err) = ChunkedArray::try_from_parts(parts) else {
        vortex_bail!("expected validation error for stale cached offsets");
    };
    assert!(
        err.to_string().contains("does not match cached offsets"),
        "{err}"
    );
    Ok(())
}

#[test]
fn try_from_parts_uninitialized_cloned_data_computes_independent_offsets() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::from(PType::U64);
    let original = ChunkedArray::try_new(
        [buffer![1u64, 2].into_array(), buffer![3u64, 4].into_array()],
        dtype.clone(),
    )?;
    assert!(original.chunk_offsets.get().is_none());

    // Replacing all chunks by a single chunk of the same length would leave
    // the displayed count stale, even before offsets have been initialized.
    let mut replacement = ArraySlots::with_capacity(1);
    replacement.push(Some(buffer![1u64, 2, 3, 4].into_array()));
    let err = ChunkedArray::try_from_parts(ArrayParts::new(
        Chunked,
        dtype.clone(),
        4,
        original.clone().into_data(),
        replacement,
    ))
    .unwrap_err();
    assert!(err.to_string().contains("chunk count"), "{err}");

    let mut slots = ArraySlots::with_capacity(2);
    slots.push(Some(buffer![1u64].into_array()));
    slots.push(Some(buffer![2u64, 3, 4].into_array()));
    let modified = ChunkedArray::try_from_parts(ArrayParts::new(
        Chunked,
        dtype,
        4,
        original.clone().into_data(),
        slots,
    ))?;

    assert_eq!(original.chunk_offset_values(), [0, 2, 4]);
    assert_eq!(modified.chunk_offset_values(), [0, 1, 4]);

    let serialized = Chunked
        .serialize(&modified.into_array(), &SESSION)?
        .ok_or_else(|| vortex_err!("Chunked serialization returned None"))?;
    assert_arrays_eq!(
        serialized.children[WIRE_CHUNK_OFFSETS_CHILD].clone(),
        buffer![0u64, 1, 4].into_array(),
        &mut ctx
    );
    Ok(())
}

#[rstest]
#[case::empty(vec![], &[0usize])]
#[case::mixed_empty_chunks(
    vec![
        Buffer::<u64>::empty().into_array(),
        buffer![1u64, 2].into_array(),
        Buffer::<u64>::empty().into_array(),
        buffer![3u64, 4, 5].into_array(),
    ],
    &[0usize, 0, 2, 2, 5],
)]
fn serialize_deserialize_roundtrip(
    #[case] chunks: Vec<ArrayRef>,
    #[case] expected_offsets: &[usize],
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::from(PType::U64);
    let array = ChunkedArray::try_new(chunks, dtype.clone())?;
    let serialized = Chunked
        .serialize(&array.clone().into_array(), &SESSION)?
        .ok_or_else(|| vortex_err!("Chunked serialization returned None"))?;
    let children = VecChildren(serialized.children);
    let parts = ArrayDeserialization::new(
        serialized.serialized_id,
        &dtype,
        array.len(),
        &serialized.metadata,
        &[],
        &children,
    );
    let roundtripped = Chunked.deserialize(parts, &SESSION)?;
    let roundtripped_chunked = roundtripped.as_::<Chunked>();

    assert_eq!(roundtripped_chunked.nchunks(), array.nchunks());
    assert_eq!(roundtripped_chunked.chunk_offset_values(), expected_offsets);
    assert_arrays_eq!(roundtripped, array, &mut ctx);
    Ok(())
}

#[test]
fn mismatched_typed_array_ref_cannot_poison_offsets_cache() -> VortexResult<()> {
    struct MismatchedTypedRef {
        data_owner: ChunkedArray,
        slots_owner: ArrayRef,
    }

    impl AsRef<ArrayRef> for MismatchedTypedRef {
        fn as_ref(&self) -> &ArrayRef {
            &self.slots_owner
        }
    }

    impl Deref for MismatchedTypedRef {
        type Target = ChunkedData;

        fn deref(&self) -> &Self::Target {
            &self.data_owner
        }
    }

    impl TypedArrayRef<Chunked> for MismatchedTypedRef {}

    let dtype = DType::from(PType::U64);
    let data_owner = ChunkedArray::try_new(
        [buffer![1u64, 2].into_array(), buffer![3u64, 4].into_array()],
        dtype.clone(),
    )?;
    let slots_owner = ChunkedArray::try_new(
        [
            buffer![10u64].into_array(),
            buffer![20u64, 30, 40].into_array(),
        ],
        dtype,
    )?
    .into_array();

    let wrapper = MismatchedTypedRef {
        data_owner: data_owner.clone(),
        slots_owner: slots_owner.clone(),
    };
    assert_eq!(wrapper.chunk_offset_values(), [0, 1, 4]);
    assert!(data_owner.chunk_offsets.get().is_none());
    assert_eq!(data_owner.chunk_offset_values(), [0, 2, 4]);
    assert_eq!(
        slots_owner.as_::<Chunked>().chunk_offset_values(),
        [0, 1, 4]
    );
    Ok(())
}

#[test]
fn validate_and_try_new_reject_length_overflow() -> VortexResult<()> {
    let chunks = vec![
        NullArray::new(usize::MAX).into_array(),
        NullArray::new(1).into_array(),
    ];

    let Err(validate_err) = ChunkedData::validate(&chunks, &DType::Null) else {
        vortex_bail!("expected ChunkedData::validate to reject length overflow");
    };
    assert!(
        validate_err.to_string().contains("overflow"),
        "{validate_err}"
    );

    let Err(try_new_err) = ChunkedArray::try_new(chunks, DType::Null) else {
        vortex_bail!("expected ChunkedArray::try_new to reject length overflow");
    };
    assert!(
        try_new_err.to_string().contains("overflow"),
        "{try_new_err}"
    );

    Ok(())
}
