// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use fastlanes::BitPacking;
use itertools::Itertools;
use num_traits::AsPrimitive;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::PrimitiveBuilder;
use vortex_array::builders::UninitRange;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::patches::Patches;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::unpack_iter::BitPacked as BitPackedUnpack;
use crate::unpack_iter::BitUnpackedChunks;

/// Unpacks a bit-packed array into a primitive array.
pub fn unpack_array(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    match_each_integer_ptype!(array.dtype().as_ptype(), |P| {
        unpack_primitive_array::<P>(array, ctx)
    })
}

pub fn unpack_primitive_array<T: BitPackedUnpack>(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let mut builder = PrimitiveBuilder::with_capacity_in(
        array.dtype().nullability(),
        array.len(),
        ctx.allocator(),
    );
    unpack_into_primitive_builder::<T>(array, &mut builder, ctx)?;
    assert_eq!(builder.len(), array.len());
    Ok(builder.finish_into_primitive())
}

/// Unpack a bit-packed array directly into a same-typed `PrimitiveBuilder`.
///
/// This is the fast path for ordinary decompression: full FastLanes chunks are unpacked straight
/// into the final output buffer, avoiding the scratch chunk and copy needed by mapped decode.
pub(crate) fn unpack_into_primitive_builder<T: BitPackedUnpack>(
    array: ArrayView<'_, BitPacked>,
    builder: &mut PrimitiveBuilder<T>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    unpack_into_builder_with(
        array,
        builder,
        ctx,
        |v: T| v,
        |chunks, output, _| {
            chunks.decode_into(output);
        },
    )
}

/// Unpack a bit-packed array of physical type `F` into a `PrimitiveBuilder<T>`, applying `map`
/// to each value during decompression.
///
/// Use [`unpack_into_primitive_builder`] for same-type plain decompression. This mapped path is
/// for widening casts or other element-wise transforms: each 1024-element FastLanes chunk is
/// unpacked into a cache-resident scratch buffer and written through `map` directly into the `T`
/// output, so when `F != T` no full-length `F`-typed intermediate is materialized.
///
/// The caller must ensure that every valid source value is representable in `T` under `map`; no
/// per-value bounds check is performed.
pub(crate) fn unpack_map_into_builder<F, T, M>(
    array: ArrayView<'_, BitPacked>,
    builder: &mut PrimitiveBuilder<T>,
    ctx: &mut ExecutionCtx,
    map: M,
) -> VortexResult<()>
where
    F: BitPackedUnpack,
    T: NativePType,
    M: Fn(F) -> T,
{
    unpack_into_builder_with(array, builder, ctx, map, |chunks, output, map| {
        chunks.decode_map_into(output, map);
    })
}

fn unpack_into_builder_with<F, T, M, D>(
    array: ArrayView<'_, BitPacked>,
    builder: &mut PrimitiveBuilder<T>,
    ctx: &mut ExecutionCtx,
    map: M,
    decode: D,
) -> VortexResult<()>
where
    F: BitPackedUnpack,
    T: NativePType,
    M: Fn(F) -> T,
    D: FnOnce(&mut BitUnpackedChunks<'_, F>, &mut [MaybeUninit<T>], &M),
{
    if array.is_empty() {
        return Ok(());
    }

    let len = array.len();
    let mut scratch = [const { MaybeUninit::<F>::uninit() }; FL_CHUNK_SIZE];
    let mut chunks = array.unpacked_chunks::<F>(&mut scratch)?;
    let validity = array.validity()?.execute_mask(len, ctx)?;
    let mut uninit_range = builder.uninit_range(len);

    // SAFETY: We initialize all `len` values below via `decode` and the patch loop.
    unsafe {
        uninit_range.append_mask(&validity);
    }

    // SAFETY: `decode` writes a value to every slot in this range.
    let uninit_slice = unsafe { uninit_range.slice_uninit_mut(0, len) };

    decode(&mut chunks, uninit_slice, &map);

    if let Some(patches) = array.patches() {
        apply_patches_to_uninit_range(&mut uninit_range, &patches, ctx, &map)?;
    }

    // SAFETY: A correct validity mask of `len` values was set via `append_mask`, and the same
    // number of values was initialized via `decode` (and overwritten by patches).
    unsafe {
        uninit_range.finish();
    }
    Ok(())
}

pub(crate) fn apply_patches_to_uninit_range<S: NativePType, T: NativePType, F: Fn(S) -> T>(
    dst: &mut UninitRange<T>,
    patches: &Patches,
    ctx: &mut ExecutionCtx,
    f: F,
) -> VortexResult<()> {
    assert_eq!(patches.array_len(), dst.len());

    let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let values = patches.values().clone().execute::<PrimitiveArray>(ctx)?;
    vortex_ensure!(
        ctx.without_stats(|ctx| values.all_valid(ctx))?,
        "Patch values must be all valid"
    );
    let values = values.as_slice::<S>();

    match_each_unsigned_integer_ptype!(indices.ptype(), |P| {
        set_patch_values(dst, indices.as_slice::<P>(), values, patches.offset(), f)
    });
    Ok(())
}

/// Write `f` of each patch value into `dst` at its index, less `patch_offset`.
fn set_patch_values<P, S, T, F>(
    dst: &mut UninitRange<T>,
    indices: &[P],
    values: &[S],
    patch_offset: usize,
    f: F,
) where
    P: AsPrimitive<usize>,
    S: NativePType,
    T: NativePType,
    F: Fn(S) -> T,
{
    for (index, &value) in indices.iter().zip_eq(values) {
        dst.set_value(
            <P as AsPrimitive<usize>>::as_(*index) - patch_offset,
            f(value),
        );
    }
}

pub fn unpack_single(array: ArrayView<'_, BitPacked>, index: usize) -> VortexResult<Scalar> {
    let BitWidthsView::Global(bit_width) = array.bit_widths() else {
        vortex_bail!("BitPacked array has per-block bit widths");
    };
    let bit_width = bit_width as usize;
    let ptype = array.dtype().as_ptype();
    // let packed = array.packed().into_primitive()?;
    let index_in_encoded = index + array.offset() as usize;
    let scalar: Scalar = match_each_unsigned_integer_ptype!(ptype.to_unsigned(), |P| {
        unsafe {
            unpack_single_primitive::<P>(array.packed_slice::<P>(), bit_width, index_in_encoded)
                .into()
        }
    });
    // Cast to fix signedness and nullability
    scalar.cast(array.dtype())
}

/// # Safety
///
/// The caller must ensure the following invariants hold:
/// * `packed.len() == (length + 1023) / 1024 * 128 * bit_width`
/// * `index_to_decode < length`
///
/// Where `length` is the length of the array/slice backed by `packed`
/// (but is not provided to this function).
pub unsafe fn unpack_single_primitive<T: NativePType + BitPacking>(
    packed: &[T],
    bit_width: usize,
    index_to_decode: usize,
) -> T {
    let chunk_index = index_to_decode / 1024;
    let index_in_chunk = index_to_decode % 1024;
    let elems_per_chunk: usize = 128 * bit_width / size_of::<T>();

    let packed_chunk = &packed[chunk_index * elems_per_chunk..][0..elems_per_chunk];
    unsafe { BitPacking::unchecked_unpack_single(bit_width, packed_chunk, index_in_chunk) }
}

pub fn count_exceptions(bit_width: u8, bit_width_freq: &[usize]) -> usize {
    if bit_width_freq.len() <= bit_width as usize {
        return 0;
    }
    bit_width_freq[bit_width as usize + 1..].iter().sum()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::builders::ListBuilder;
    use vortex_array::builders::ListViewBuilder;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::BufferMut;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_session::VortexSession;

    use super::*;
    use crate::BitPackedArray;
    use crate::BitPackedData;
    use crate::bitpack_compress::bitpack_encode;

    fn encode(array: &PrimitiveArray, bit_width: u8) -> BitPackedArray {
        bitpack_encode(array, bit_width, None, &mut SESSION.create_execution_ctx()).unwrap()
    }

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn unpack(bitpacked: &BitPackedArray) -> VortexResult<PrimitiveArray> {
        unpack_array(bitpacked.as_view(), &mut SESSION.create_execution_ctx())
    }

    fn compression_roundtrip(n: usize) {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..n).map(|i| (i % 2047) as u16));
        let compressed = BitPackedData::encode(&values.clone().into_array(), 11, &mut ctx).unwrap();
        assert_arrays_eq!(compressed, values, &mut ctx);

        values
            .as_slice::<u16>()
            .iter()
            .enumerate()
            .for_each(|(i, v)| {
                let scalar: u16 = (&unpack_single(compressed.as_view(), i).unwrap())
                    .try_into()
                    .unwrap();
                assert_eq!(scalar, *v);
            });
    }

    #[test]
    fn test_compression_roundtrip_fast() {
        compression_roundtrip(125);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // This test is too slow on miri
    fn test_compression_roundtrip() {
        compression_roundtrip(1024);
        compression_roundtrip(10_000);
        compression_roundtrip(10_240);
    }

    /// List builders bulk-append the source's elements into their internal elements builder.
    /// Fixed-width builder appends assume the caller reserved capacity, so the list builders
    /// must grow the elements builder themselves; encoded elements exercise that because
    /// BitPacked's `append_to_builder` writes through `uninit_range`.
    #[test]
    fn test_list_append_grows_elements_builder() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let elements = encode(&PrimitiveArray::from_iter((0..3072u32).map(|i| i % 256)), 8);
        let element_dtype: Arc<DType> = Arc::new(PType::U32.into());

        // 48 lists of 64 elements each.
        let offsets = Buffer::from_iter((0..=48u64).map(|i| i * 64)).into_array();
        let list = ListArray::try_new(
            elements.clone().into_array(),
            offsets,
            Validity::NonNullable,
            &mut ctx,
        )?;

        let mut listview_builder = ListViewBuilder::<u64, u32>::with_capacity_in(
            Arc::clone(&element_dtype),
            Nullability::NonNullable,
            0,
            ctx.allocator(),
        );
        list.clone()
            .into_array()
            .append_to_builder(&mut listview_builder, &mut ctx)?;
        assert_arrays_eq!(listview_builder.finish(), list, &mut ctx);

        let mut list_builder = ListBuilder::<u64>::with_capacity_in(
            Arc::clone(&element_dtype),
            Nullability::NonNullable,
            0,
            ctx.allocator(),
        );
        list.clone()
            .into_array()
            .append_to_builder(&mut list_builder, &mut ctx)?;
        assert_arrays_eq!(list_builder.finish(), list, &mut ctx);

        // A `ListViewArray` source appended into a `ListBuilder` appends elements list by list.
        let listview = ListViewArray::try_new(
            elements.into_array(),
            Buffer::from_iter((0..48u64).map(|i| i * 64)).into_array(),
            Buffer::from_iter(std::iter::repeat_n(64u32, 48)).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let mut list_builder = ListBuilder::<u64>::with_capacity_in(
            element_dtype,
            Nullability::NonNullable,
            0,
            vortex_buffer::BufferAllocatorRef::static_ref(),
        );
        listview
            .into_array()
            .append_to_builder(&mut list_builder, &mut ctx)?;
        assert_arrays_eq!(list_builder.finish(), list, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_all_zeros() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = buffer![0u16, 0, 0, 0]
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 0);
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter([0u16, 0, 0, 0]), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_simple_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = buffer![0u16, 1, 0, 1]
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 0);
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter([0u16, 1, 0, 1]), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_one_full_chunk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter(0u16..1024)
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 10);
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter(0u16..1024), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_three_full_chunks_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter((5u16..1029).chain(5u16..1029).chain(5u16..1029))
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 10);
        assert!(bitpacked.patches().is_some());
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter((5u16..1029).chain(5u16..1029).chain(5u16..1029)),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_one_full_chunk_and_one_short_chunk_no_patch() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter(0u16..1025)
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 11);
        assert!(bitpacked.patches().is_none());
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter(0u16..1025), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_one_full_chunk_and_one_short_chunk_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter(512u16..1537)
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 10);
        assert_eq!(bitpacked.len(), 1025);
        assert!(bitpacked.patches().is_some());
        let actual = unpack(&bitpacked)?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter(512u16..1537), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_offset_and_short_chunk_and_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter(512u16..1537)
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 10);
        assert_eq!(bitpacked.len(), 1025);
        assert!(bitpacked.patches().is_some());
        let slice_ref = bitpacked.into_array().slice(1023..1025)?;
        assert_arrays_eq!(
            slice_ref,
            PrimitiveArray::from_iter([1535u16, 1536]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_offset_and_short_chunk_with_chunks_between_and_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zeros = BufferMut::from_iter(512u16..2741)
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let bitpacked = encode(&zeros, 10);
        assert_eq!(bitpacked.len(), 2229);
        assert!(bitpacked.patches().is_some());
        let slice_ref = bitpacked.into_array().slice(1023..2049)?;
        assert_arrays_eq!(
            slice_ref,
            PrimitiveArray::from_iter((1023u16..2049).map(|x| x + 512)),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_unpack_into_empty_array() -> VortexResult<()> {
        let empty: PrimitiveArray = PrimitiveArray::from_iter(Vec::<u32>::new());
        let bitpacked = encode(&empty, 0);

        let mut builder = PrimitiveBuilder::<u32>::new_in(
            Nullability::NonNullable,
            vortex_buffer::BufferAllocatorRef::static_ref(),
        );
        unpack_map_into_builder(
            bitpacked.as_view(),
            &mut builder,
            &mut SESSION.create_execution_ctx(),
            |v: u32| v,
        )?;

        let result = builder.finish_into_primitive();
        assert_eq!(
            result.len(),
            0,
            "Empty array should result in empty builder"
        );
        Ok(())
    }

    /// This test ensures that the mask is properly appended to the range, not the builder.
    #[test]
    fn test_unpack_into_with_validity_mask() -> VortexResult<()> {
        // Create an array with some null values.
        let values = Buffer::from_iter([1u32, 0, 3, 4, 0]);
        let validity = Validity::from_iter([true, false, true, true, false]);
        let array = PrimitiveArray::new(values, validity);

        // Bitpack the array.
        let bitpacked = encode(&array, 3);

        // Unpack into a new builder.
        let mut builder = PrimitiveBuilder::<u32>::with_capacity_in(
            Nullability::Nullable,
            5,
            vortex_buffer::BufferAllocatorRef::static_ref(),
        );
        unpack_map_into_builder(
            bitpacked.as_view(),
            &mut builder,
            &mut SESSION.create_execution_ctx(),
            |v: u32| v,
        )?;

        let result = builder.finish_into_primitive();

        assert_arrays_eq!(result, array, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// Test that `unpack_into` correctly handles arrays with patches.
    #[test]
    fn test_unpack_into_with_patches() -> VortexResult<()> {
        // Create an array where most values fit in 4 bits but some need patches.
        let values: Vec<u32> = (0..100)
            .map(|i| if i % 20 == 0 { 1000 + i } else { i % 16 })
            .collect();
        let array = PrimitiveArray::from_iter(values.clone());

        // Bitpack with a bit width that will require patches.
        let bitpacked = encode(&array, 4);
        assert!(
            bitpacked.patches().is_some(),
            "Should have patches for values > 15"
        );

        // Unpack into a new builder.
        let mut builder = PrimitiveBuilder::<u32>::with_capacity_in(
            Nullability::NonNullable,
            100,
            vortex_buffer::BufferAllocatorRef::static_ref(),
        );
        unpack_map_into_builder(
            bitpacked.as_view(),
            &mut builder,
            &mut SESSION.create_execution_ctx(),
            |v: u32| v,
        )?;

        let result = builder.finish_into_primitive();

        // Verify all values were correctly unpacked including patches.
        assert_arrays_eq!(
            result,
            PrimitiveArray::from_iter(values),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// Test unpacking with patches at various positions.
    #[test]
    fn test_unpack_to_primitive_with_patches() -> VortexResult<()> {
        // Create an array where patches are needed at start, middle, and end.
        let values = buffer![
            2000u32, // Patch at start
            5, 10, 15, 20, 25, 30, 3000, // Patch in middle
            35, 40, 45, 50, 55, 4000, // Patch at end
        ];
        let array = PrimitiveArray::new(values, Validity::NonNullable);

        // Bitpack with a small bit width to force patches.
        let bitpacked = encode(&array, 6);
        assert!(bitpacked.patches().is_some(), "Should have patches");

        let result = unpack(&bitpacked)?;
        assert_arrays_eq!(result, array, &mut SESSION.create_execution_ctx());

        // Test with a larger array with multiple patches across chunks.
        let large_values: Vec<u16> = (0..3072)
            .map(|i| {
                if i % 500 == 0 {
                    2000 + i as u16 // Values that need patches
                } else {
                    (i % 256) as u16 // Values that fit in 8 bits
                }
            })
            .collect();
        let large_array = PrimitiveArray::from_iter(large_values);
        let large_bitpacked = encode(&large_array, 8);
        assert!(large_bitpacked.patches().is_some());

        let large_result = unpack(&large_bitpacked)?;
        assert_arrays_eq!(
            large_result,
            large_array,
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// Test unpacking with nullability and validity masks.
    #[test]
    fn test_unpack_to_primitive_nullability() {
        // Test with null values at various positions.
        let values = Buffer::from_iter([100u32, 0, 200, 0, 300, 0, 400]);
        let validity = Validity::from_iter([true, false, true, false, true, false, true]);
        let array = PrimitiveArray::new(values, validity);

        let bitpacked = encode(&array, 9);
        let result = unpack(&bitpacked).vortex_expect("unpack");

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(result, array, &mut ctx);

        // Test combining patches with nullability.
        let patch_values = Buffer::from_iter([10u16, 0, 2000, 0, 30, 3000, 0]);
        let patch_validity = Validity::from_iter([true, false, true, false, true, true, false]);
        let patch_array = PrimitiveArray::new(patch_values, patch_validity);

        let patch_bitpacked = encode(&patch_array, 5);
        assert!(patch_bitpacked.patches().is_some());

        let patch_result = unpack(&patch_bitpacked).vortex_expect("unpack");
        assert_arrays_eq!(patch_result, patch_array, &mut ctx);

        // Test all nulls edge case.
        let all_nulls = PrimitiveArray::new(
            Buffer::from_iter([0u32, 0, 0, 0]),
            Validity::from_iter([false, false, false, false]),
        );
        let all_nulls_bp = encode(&all_nulls, 0);
        let all_nulls_result = unpack(&all_nulls_bp).vortex_expect("unpack");
        assert_arrays_eq!(all_nulls_result, all_nulls, &mut ctx);
    }

    /// Test that the execute method produces consistent results with other unpacking methods.
    #[test]
    fn test_execute_method_consistency() -> VortexResult<()> {
        let test_consistency = |array: &PrimitiveArray, bit_width: u8| -> VortexResult<()> {
            let bitpacked = encode(array, bit_width);
            let unpacked = unpack(&bitpacked)?;
            let mut ctx = SESSION.create_execution_ctx();
            assert_arrays_eq!(unpacked, array, &mut ctx);
            assert_arrays_eq!(bitpacked, array, &mut ctx);
            Ok(())
        };

        // Test various scenarios without patches.
        test_consistency(&PrimitiveArray::from_iter(0u16..100), 7)?;
        test_consistency(&PrimitiveArray::from_iter(0u32..1024), 10)?;

        // Exercise signed values.
        test_consistency(&PrimitiveArray::from_iter((0i16..2048).map(|x| x % 128)), 7)?;

        // Test with an array that definitely has patches.
        let patch_values: Vec<u32> = (0..100)
            .map(|i| if i % 20 == 0 { 1000 + i } else { i % 16 })
            .collect();
        let patch_array = PrimitiveArray::from_iter(patch_values);
        test_consistency(&patch_array, 4)?;

        // Test with sliced array (offset > 0).
        let values = PrimitiveArray::from_iter(0u32..2048);
        let bitpacked = encode(&values, 11);
        let slice_ref = bitpacked.into_array().slice(500..1500)?;
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(slice_ref, PrimitiveArray::from_iter(500u32..1500), &mut ctx);
        Ok(())
    }

    /// Test edge cases for unpacking.
    #[test]
    fn test_unpack_edge_cases() -> VortexResult<()> {
        // Empty array.
        let empty: PrimitiveArray = PrimitiveArray::from_iter(Vec::<u64>::new());
        let empty_bp = encode(&empty, 0);
        let empty_result = unpack(&empty_bp)?;
        assert_arrays_eq!(empty_result, empty, &mut SESSION.create_execution_ctx());

        // All zeros (bit_width = 0).
        let zeros = PrimitiveArray::from_iter([0u32; 100]);
        let zeros_bp = encode(&zeros, 0);
        let zeros_result = unpack(&zeros_bp)?;
        assert_arrays_eq!(zeros_result, zeros, &mut SESSION.create_execution_ctx());

        // Maximum bit width for u16 (15 bits, since bitpacking requires bit_width < type bit width).
        let max_values = PrimitiveArray::from_iter([32767u16; 50]); // 2^15 - 1
        let max_bp = encode(&max_values, 15);
        let max_result = unpack(&max_bp)?;
        assert_arrays_eq!(max_result, max_values, &mut SESSION.create_execution_ctx());

        // Exactly 3072 elements with patches across chunks.
        let boundary_values: Vec<u32> = (0..3072)
            .map(|i| {
                if i == 1023 || i == 1024 || i == 2047 || i == 2048 {
                    50000 // Force patches at chunk boundaries
                } else {
                    (i % 128) as u32
                }
            })
            .collect();
        let boundary_array = PrimitiveArray::from_iter(boundary_values);
        let boundary_bp = encode(&boundary_array, 7);
        assert!(boundary_bp.patches().is_some());

        let boundary_result = unpack(&boundary_bp)?;
        assert_arrays_eq!(
            boundary_result,
            boundary_array,
            &mut SESSION.create_execution_ctx()
        );

        // Single element.
        let single = PrimitiveArray::from_iter([42u8]);
        let single_bp = encode(&single, 6);
        let single_result = unpack(&single_bp)?;
        assert_arrays_eq!(single_result, single, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_unpack_rejects_null_patch_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity_bools = BoolArray::from_iter([true, false]).into_array();
        // Forge stats claiming the validity bitmap is all true.
        validity_bools
            .statistics()
            .set(Stat::Min, Precision::exact(true));
        validity_bools
            .statistics()
            .set(Stat::Max, Precision::exact(true));
        let patch_values =
            PrimitiveArray::new(buffer![100u32, 200], Validity::Array(validity_bools)).into_array();
        let patches = Patches::new(
            4,
            0,
            buffer![0u32, 2].into_array(),
            patch_values,
            None,
            &mut ctx,
        )?;
        let bitpacked = BitPacked::try_new(
            BufferHandle::new_host(ByteBuffer::empty()),
            PType::U32,
            Validity::AllValid,
            Some(patches),
            0,
            4,
            0,
        )?;
        let err = unpack_array(bitpacked.as_view(), &mut ctx).unwrap_err();
        assert!(
            err.to_string().contains("Patch values must be all valid"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
