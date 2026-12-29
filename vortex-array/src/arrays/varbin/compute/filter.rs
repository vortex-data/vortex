// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use itertools::Itertools;
use num_traits::AsPrimitive;
use vortex_buffer::BufferAllocatorRef;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_mask::MaskIter;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBin;
use crate::arrays::VarBinArray;
use crate::arrays::filter::FilterKernel;
use crate::arrays::filter::sparse_offsets::SparseOffsetProbe;
use crate::arrays::filter::sparse_offsets::should_probe_sparse_offsets;
use crate::arrays::varbin::VarBinArrayExt;
use crate::arrays::varbin::VarBinArraySlotsExt;
use crate::arrays::varbin::builder::VarBinBuilder;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::OffsetBuilderPType;
use crate::match_each_integer_ptype;
use crate::match_smallest_list_offset_type;
use crate::validity::Validity;

fn all_null_varbin(
    dtype: DType,
    selection_count: usize,
    allocator: &BufferAllocatorRef,
) -> VarBinArray {
    let mut builder = VarBinBuilder::<u32>::with_capacity_in(dtype, selection_count, allocator);
    builder.push_nulls(selection_count);
    builder.finish_into_varbin()
}

impl FilterKernel for VarBin {
    fn filter(
        array: ArrayView<'_, VarBin>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        filter_select_var_bin(array, mask, ctx).map(|a| Some(a.into_array()))
    }
}

fn filter_select_var_bin(
    arr: ArrayView<'_, VarBin>,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<VarBinArray> {
    let selection = mask
        .values()
        .vortex_expect("AllTrue and AllFalse are handled by filter fn");
    let selection_count = selection.true_count();
    if arr.varbin_validity().definitely_all_null() {
        return Ok(all_null_varbin(
            arr.dtype().clone(),
            selection_count,
            ctx.allocator(),
        ));
    }

    match selection.threshold_iter(0.5) {
        MaskIter::Indices(indices) => {
            filter_select_var_bin_by_index(arr, indices, selection_count, ctx)
        }
        MaskIter::Slices(slices) => {
            filter_select_var_bin_by_slice(arr, slices, selection_count, ctx)
        }
    }
}

fn filter_select_var_bin_by_slice(
    values: ArrayView<'_, VarBin>,
    mask_slices: &[(usize, usize)],
    selection_count: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<VarBinArray> {
    let offsets = values.offsets().clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(offsets.ptype(), |O| {
        match_smallest_list_offset_type!(values.bytes().len(), |B| {
            filter_select_var_bin_by_slice_primitive_offset::<O, B>(
                values.dtype().clone(),
                offsets.as_slice::<O>(),
                values.bytes().as_slice(),
                mask_slices,
                values
                    .varbin_validity()
                    .execute_mask(values.as_ref().len(), ctx)
                    .vortex_expect("Failed to compute validity mask"),
                selection_count,
                ctx.allocator(),
            )
        })
    })
}

fn filter_select_var_bin_by_slice_primitive_offset<O, B>(
    dtype: DType,
    offsets: &[O],
    data: &[u8],
    mask_slices: &[(usize, usize)],
    logical_validity: Mask,
    selection_count: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<VarBinArray>
where
    O: IntegerPType,
    B: OffsetBuilderPType,
    usize: AsPrimitive<B>,
{
    let mut builder = VarBinBuilder::<B>::with_capacity_in(dtype, selection_count, allocator);
    match logical_validity.bit_buffer() {
        AllOr::All => {
            for &(start, end) in mask_slices {
                update_non_nullable_slice(data, offsets, &mut builder, start, end)?;
            }
        }
        AllOr::None => {
            builder.push_nulls(selection_count);
        }
        AllOr::Some(validity) => {
            for (start, end) in mask_slices.iter().copied() {
                let null_sl = validity.slice(start..end);
                if null_sl.true_count() == null_sl.len() {
                    update_non_nullable_slice(data, offsets, &mut builder, start, end)?;
                } else {
                    for (idx, valid) in null_sl.iter().enumerate() {
                        if valid {
                            let s = offsets[idx + start].to_usize().ok_or_else(|| {
                                vortex_err!(
                                    "Failed to convert offset to usize: {}",
                                    offsets[idx + start]
                                )
                            })?;
                            let e = offsets[idx + start + 1].to_usize().ok_or_else(|| {
                                vortex_err!(
                                    "Failed to convert offset to usize: {}",
                                    offsets[idx + start + 1]
                                )
                            })?;
                            builder.append_value(&data[s..e])
                        } else {
                            builder.push_null()
                        }
                    }
                }
            }
        }
    }
    Ok(builder.finish_into_varbin())
}

fn update_non_nullable_slice<O, B>(
    data: &[u8],
    offsets: &[O],
    builder: &mut VarBinBuilder<B>,
    start: usize,
    end: usize,
) -> VortexResult<()>
where
    O: IntegerPType,
    B: OffsetBuilderPType,
    usize: AsPrimitive<B>,
{
    let offset_start = offsets[start]
        .to_usize()
        .ok_or_else(|| vortex_err!("Failed to convert offset to usize: {}", offsets[start]))?;
    let offset_end = offsets[end]
        .to_usize()
        .ok_or_else(|| vortex_err!("Failed to convert offset to usize: {}", offsets[end]))?;
    let new_data = &data[offset_start..offset_end];
    let new_offsets = offsets[start..end + 1]
        .iter()
        .map(|o| *o - offsets[start])
        .dropping(1);
    builder.append_values(new_data, new_offsets, &Mask::new_true(end - start))
}

fn filter_select_var_bin_by_index(
    values: ArrayView<'_, VarBin>,
    mask_indices: &[usize],
    selection_count: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<VarBinArray> {
    if should_probe_sparse_offsets(values.offsets(), selection_count, values.len()) {
        return filter_select_var_bin_sparse_offsets(values, mask_indices, ctx);
    }

    let offsets = values.offsets().clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(offsets.ptype(), |O| {
        match_smallest_list_offset_type!(values.bytes().len(), |B| {
            filter_select_var_bin_by_index_primitive_offset::<O, B>(
                values.dtype().clone(),
                offsets.as_slice::<O>(),
                values.bytes().as_slice(),
                mask_indices,
                values
                    .varbin_validity()
                    .execute_mask(values.as_ref().len(), ctx)
                    .vortex_expect("Failed to compute validity mask"),
                selection_count,
                ctx.allocator(),
            )
        })
    })
}

fn filter_select_var_bin_sparse_offsets(
    values: ArrayView<'_, VarBin>,
    mask_indices: &[usize],
    ctx: &mut ExecutionCtx,
) -> VortexResult<VarBinArray> {
    let dtype = values.dtype().clone();
    let selection_count = mask_indices.len();
    let validity = values.varbin_validity();

    let data = values.bytes().as_slice();
    let mut offset_probe = SparseOffsetProbe::new(values.offsets(), data.len());

    let slice_at = |probe: &mut SparseOffsetProbe,
                    row: usize,
                    ctx: &mut ExecutionCtx|
     -> VortexResult<&[u8]> {
        let (start, end) = probe.range_at(row, ctx)?;
        data.get(start..end).ok_or_else(|| {
            vortex_err!(
                "Invalid VarBin offset range {start}..{end} at row {row} for byte length {}",
                data.len()
            )
        })
    };

    match_smallest_list_offset_type!(values.bytes().len(), |B| {
        let mut builder =
            VarBinBuilder::<B>::with_capacity_in(dtype, selection_count, ctx.allocator());
        match validity {
            Validity::NonNullable | Validity::AllValid => {
                for &idx in mask_indices {
                    builder.append_value(slice_at(&mut offset_probe, idx, ctx)?);
                }
            }
            Validity::AllInvalid => unreachable!("all-null handled in filter_select_var_bin"),
            Validity::Array(validity_arr) => {
                let mut validity_probe = validity_arr.repeated_probe();
                for &idx in mask_indices {
                    let is_valid = validity_probe
                        .execute_scalar(idx, ctx)?
                        .as_bool()
                        .value()
                        .ok_or_else(|| vortex_err!("Failed to read validity bit at index {idx}"))?;
                    if is_valid {
                        builder.append_value(slice_at(&mut offset_probe, idx, ctx)?);
                    } else {
                        builder.push_null();
                    }
                }
            }
        }
        Ok(builder.finish_into_varbin())
    })
}

fn filter_select_var_bin_by_index_primitive_offset<O: IntegerPType, B: OffsetBuilderPType>(
    dtype: DType,
    offsets: &[O],
    data: &[u8],
    mask_indices: &[usize],
    mask: Mask,
    selection_count: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<VarBinArray> {
    let value_at = |idx: usize| -> VortexResult<&[u8]> {
        let start = offsets[idx]
            .to_usize()
            .ok_or_else(|| vortex_err!("Failed to convert offset to usize: {}", offsets[idx]))?;
        let end = offsets[idx + 1].to_usize().ok_or_else(|| {
            vortex_err!("Failed to convert offset to usize: {}", offsets[idx + 1])
        })?;
        Ok(&data[start..end])
    };

    let mut builder = VarBinBuilder::<B>::with_capacity_in(dtype, selection_count, allocator);
    match mask.bit_buffer() {
        AllOr::All => {
            for idx in mask_indices.iter().copied() {
                builder.append_value(value_at(idx)?)
            }
        }
        AllOr::None => {
            builder.push_nulls(selection_count);
        }
        AllOr::Some(validity) => {
            for idx in mask_indices.iter().copied() {
                if validity.value(idx) {
                    builder.append_value(value_at(idx)?)
                } else {
                    builder.push_null()
                }
            }
        }
    }
    Ok(builder.finish_into_varbin())
}

#[cfg(test)]
#[expect(clippy::cast_possible_truncation)]
mod test {
    use std::sync::LazyLock;

    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::PiecewiseSequenceArray;
    use crate::arrays::RunEnd;
    use crate::arrays::VarBinArray;
    use crate::arrays::varbin::compute::filter::filter_select_var_bin_by_index;
    use crate::arrays::varbin::compute::filter::filter_select_var_bin_by_slice;
    use crate::assert_arrays_eq;
    use crate::compute::conformance::filter::test_filter_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn filter_var_bin_test() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = VarBinArray::from_vec(
            vec![
                b"hello".as_slice(),
                b"world".as_slice(),
                b"filter".as_slice(),
            ],
            DType::Utf8(NonNullable),
        );
        let arr = arr.as_view();
        let buf = filter_select_var_bin_by_index(arr, &[0, 2], 2, &mut ctx).unwrap();

        assert_arrays_eq!(buf, VarBinArray::from(vec!["hello", "filter"]), &mut ctx);
    }

    #[test]
    fn filter_var_bin_slice_test() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = VarBinArray::from_vec(
            vec![
                b"hello".as_slice(),
                b"world".as_slice(),
                b"filter".as_slice(),
                b"filter2".as_slice(),
                b"filter3".as_slice(),
            ],
            DType::Utf8(NonNullable),
        );

        let arr = arr.as_view();
        let buf =
            filter_select_var_bin_by_slice(arr, &[(0, 1), (2, 3), (4, 5)], 3, &mut ctx).unwrap();

        assert_arrays_eq!(
            buf,
            VarBinArray::from(vec!["hello", "filter", "filter3"]),
            &mut ctx
        );
    }

    #[test]
    fn filter_var_bin_slice_null() {
        let mut ctx = SESSION.create_execution_ctx();
        let bytes = [
            b"one".as_slice(),
            b"two".as_slice(),
            b"three".as_slice(),
            b"four".as_slice(),
            b"five".as_slice(),
            b"six".as_slice(),
        ]
        .into_iter()
        .flat_map(|x| x.iter().cloned())
        .collect::<ByteBuffer>();

        let offsets = buffer![0, 3, 6, 11, 15, 19, 22].into_array();
        let validity = Validity::Array(
            BoolArray::from_iter([true, false, true, true, true, true]).into_array(),
        );
        let arr = VarBinArray::try_new(offsets, bytes, DType::Utf8(Nullable), validity, &mut ctx)
            .unwrap();

        let arr = arr.as_view();
        let buf = filter_select_var_bin_by_slice(arr, &[(0, 3), (4, 6)], 5, &mut ctx).unwrap();

        assert_arrays_eq!(
            buf,
            VarBinArray::from(vec![
                Some("one"),
                None,
                Some("three"),
                Some("five"),
                Some("six")
            ]),
            &mut ctx
        );
    }

    #[test]
    fn filter_varbin_nulls() {
        let mut ctx = SESSION.create_execution_ctx();
        let bytes = [b"".as_slice(), b"two".as_slice(), b"two".as_slice()]
            .into_iter()
            .flat_map(|x| x.iter().cloned())
            .collect::<ByteBuffer>();

        let offsets = buffer![0, 0, 3, 6].into_array();
        let validity = Validity::Array(BoolArray::from_iter([false, true, true]).into_array());
        let arr = VarBinArray::try_new(offsets, bytes, DType::Utf8(Nullable), validity, &mut ctx)
            .unwrap();

        let arr = arr.as_view();
        let buf = filter_select_var_bin_by_slice(arr, &[(0, 1), (2, 3)], 2, &mut ctx).unwrap();

        assert_arrays_eq!(buf, VarBinArray::from(vec![None, Some("two")]), &mut ctx);
    }

    #[test]
    fn filter_varbin_all_null() {
        let mut ctx = SESSION.create_execution_ctx();
        let offsets = buffer![0, 0, 0, 0].into_array();
        let validity = Validity::Array(BoolArray::from_iter([false, false, false]).into_array());
        let arr = VarBinArray::try_new(
            offsets,
            ByteBuffer::empty(),
            DType::Utf8(Nullable),
            validity,
            &mut ctx,
        )
        .unwrap();

        let arr = arr.as_view();
        let buf = filter_select_var_bin_by_slice(arr, &[(0, 1), (2, 3)], 2, &mut ctx).unwrap();

        assert_arrays_eq!(buf, VarBinArray::from(vec![None::<&str>, None]), &mut ctx);
    }

    #[test]
    fn test_filter_var_bin_array() {
        let array = VarBinArray::from_vec(
            vec!["hello", "world", "filter", "good", "bye"],
            DType::Utf8(NonNullable),
        );
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());

        let array = VarBinArray::from_iter(
            vec![Some("hello"), None, Some("filter"), Some("good"), None],
            DType::Utf8(Nullable),
        );
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn sparse_filter_non_canonical_offsets_boundaries_and_adjacent() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_rows = 2048usize;
        let width = 4usize;
        let strings = (0..num_rows).map(|i| format!("{i:04}")).collect::<Vec<_>>();
        let bytes = ByteBuffer::from(
            strings
                .iter()
                .flat_map(|s| s.as_bytes().iter().copied())
                .collect::<Vec<u8>>(),
        );
        let offsets = PiecewiseSequenceArray::try_new(
            buffer![0u64].into_array(),
            buffer![(num_rows + 1) as u64].into_array(),
            buffer![width as u64].into_array(),
            num_rows + 1,
        )?
        .into_array();
        // SAFETY: `offsets` is `[0, 4, 8, ..., 8192]` over valid ASCII UTF-8 bytes.
        let arr = unsafe {
            VarBinArray::new_unchecked(
                offsets,
                bytes,
                DType::Utf8(NonNullable),
                Validity::NonNullable,
            )
        }
        .into_array();

        for indices in [
            vec![0usize],
            vec![1023],
            vec![num_rows - 1],
            vec![0, 1, 1000, num_rows - 1],
            vec![500, 501, 502],
        ] {
            let mask = Mask::from_indices(num_rows, indices.clone());
            let filtered = arr.filter(mask)?;
            let expected = VarBinArray::from(
                indices
                    .iter()
                    .map(|&i| strings[i].as_str())
                    .collect::<Vec<_>>(),
            );
            assert_arrays_eq!(filtered, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn sparse_filter_non_canonical_empty_and_binary() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_rows = 2048usize;
        let bytes = ByteBuffer::from(b"alpha\x00\xffbeta".to_vec());
        // Row 5: b"alpha" (0..5), row 6: b"" (5..5), row 7: b"\x00\xff" (5..7),
        // row 2000: b"beta" (7..11), all others empty.
        let offsets = RunEnd::try_new(
            buffer![6u32, 8, 2001, (num_rows + 1) as u32].into_array(),
            buffer![0u32, 5, 7, 11].into_array(),
            &mut ctx,
        )?
        .into_array();
        // SAFETY: `offsets` is monotonic within `bytes.len() == 11`.
        let arr = unsafe {
            VarBinArray::new_unchecked(
                offsets,
                bytes,
                DType::Binary(NonNullable),
                Validity::NonNullable,
            )
        }
        .into_array();

        let mask = Mask::from_indices(num_rows, [0, 5, 6, 7, 2000, num_rows - 1]);
        let filtered = arr.filter(mask)?;
        let expected = VarBinArray::from(vec![
            b"".as_slice(),
            b"alpha".as_slice(),
            b"".as_slice(),
            b"\x00\xff".as_slice(),
            b"beta".as_slice(),
            b"".as_slice(),
        ]);
        assert_arrays_eq!(filtered, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn sparse_filter_non_canonical_validity_and_signed_sliced_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_rows = 2048usize;
        let width = 4usize;
        let prefix = 16usize;
        let strings = (0..num_rows).map(|i| format!("{i:04}")).collect::<Vec<_>>();
        let mut raw = vec![b'X'; prefix];
        for s in &strings {
            raw.extend_from_slice(s.as_bytes());
        }
        raw.extend_from_slice(b"YYYY");
        let bytes = ByteBuffer::from(raw);
        let signed_offsets = PiecewiseSequenceArray::try_new_i64(
            buffer![prefix as i64].into_array(),
            buffer![(num_rows + 1) as u64].into_array(),
            buffer![width as i64].into_array(),
            num_rows + 1,
        )?
        .into_array();

        // Validity::AllValid
        let all_valid = unsafe {
            VarBinArray::new_unchecked(
                signed_offsets.clone(),
                bytes.clone(),
                DType::Utf8(Nullable),
                Validity::AllValid,
            )
        }
        .into_array();
        let filtered_valid = all_valid.filter(Mask::from_indices(num_rows, [0, num_rows - 1]))?;
        assert_arrays_eq!(
            filtered_valid,
            VarBinArray::from(vec![
                Some(strings[0].as_str()),
                Some(strings[num_rows - 1].as_str()),
            ]),
            &mut ctx
        );

        // Validity::AllInvalid
        let all_invalid = unsafe {
            VarBinArray::new_unchecked(
                signed_offsets.clone(),
                bytes.clone(),
                DType::Utf8(Nullable),
                Validity::AllInvalid,
            )
        }
        .into_array();
        let filtered_invalid = all_invalid.filter(Mask::from_indices(num_rows, [0, 1000]))?;
        assert_arrays_eq!(
            filtered_invalid,
            VarBinArray::from(vec![None::<&str>, None]),
            &mut ctx
        );

        // Validity::Array backed by non-canonical RunEndArray, including adjacent valid/null/valid.
        let validity_arr = RunEnd::try_new(
            buffer![11u32, 12, 1500, num_rows as u32].into_array(),
            BoolArray::from_iter([true, false, true, false]).into_array(),
            &mut ctx,
        )?
        .into_array();
        let nullable = unsafe {
            VarBinArray::new_unchecked(
                signed_offsets,
                bytes,
                DType::Utf8(Nullable),
                Validity::Array(validity_arr),
            )
        }
        .into_array();
        let filtered_nullable =
            nullable.filter(Mask::from_indices(num_rows, [10, 11, 12, 2000]))?;
        assert_arrays_eq!(
            filtered_nullable,
            VarBinArray::from(vec![
                Some(strings[10].as_str()),
                None,
                Some(strings[12].as_str()),
                None,
            ]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn sparse_varbin_filter_rejects_malformed_offsets() -> VortexResult<()> {
        use vortex_buffer::ByteBuffer;

        use crate::arrays::PrimitiveArray;

        let mut ctx = SESSION.create_execution_ctx();
        let num_rows = 200usize;
        // Encoded offsets (ChunkedArray) so the sparse offset probe path triggers.
        let mut bad_vec = vec![0u32; num_rows + 1];
        bad_vec[1] = 100; // exceeds 4-byte buffer length
        bad_vec[2] = 2; // non-monotonic: 100..2
        let bad_offsets = crate::arrays::ChunkedArray::try_new(
            vec![
                PrimitiveArray::from_iter(bad_vec[..100].iter().copied()).into_array(),
                PrimitiveArray::from_iter(bad_vec[100..].iter().copied()).into_array(),
            ],
            DType::Primitive(crate::dtype::PType::U32, NonNullable),
        )?
        .into_array();
        // Deliberately malformed offsets to verify sparse filter rejects them without panicking.
        let malformed = unsafe {
            VarBinArray::new_unchecked(
                bad_offsets,
                ByteBuffer::from(b"abcd".to_vec()),
                DType::Utf8(NonNullable),
                Validity::NonNullable,
            )
        }
        .into_array();

        // Non-contiguous sparse masks avoid slice reductions and hit `SparseOffsetProbe`.
        for bad_row in [0usize, 1] {
            let res = malformed.filter(Mask::from_indices(num_rows, [bad_row, 150]))?;
            assert!(res.execute::<crate::Canonical>(&mut ctx).is_err());
        }
        Ok(())
    }
}
