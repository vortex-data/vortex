// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared helpers for fused `Dict`/`Chunked` Arrow export fast paths.

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::dtype::IntegerPType;
use vortex_array::match_each_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

/// Returns `true` if `array` is guaranteed all-valid without evaluating a validity buffer.
pub(super) fn is_trivially_all_valid(array: &ArrayRef) -> VortexResult<bool> {
    Ok(matches!(
        array.validity()?,
        Validity::NonNullable | Validity::AllValid
    ))
}

/// Returns `true` if `codes` is a host-resident, trivially all-valid integer [`PrimitiveArray`].
pub(super) fn is_host_all_valid_int_codes(codes: ArrayView<'_, Primitive>) -> VortexResult<bool> {
    Ok(codes.ptype().is_int()
        && codes.buffer_handle().is_on_host()
        && is_trivially_all_valid(codes.array())?)
}

/// Flattens a `Chunked` array (including nested `Chunked` arrays) or a single leaf array into
/// non-empty leaves in row order.
pub(super) fn flatten_non_empty_leaves(array: &ArrayRef) -> Vec<ArrayRef> {
    let mut pending = vec![array.clone()];
    let mut leaves = Vec::new();
    while let Some(node) = pending.pop() {
        if let Some(chunked) = node.as_opt::<Chunked>() {
            let start = pending.len();
            pending.extend(chunked.non_empty_chunks().cloned());
            pending[start..].reverse();
        } else if !node.is_empty() {
            leaves.push(node);
        }
    }
    leaves
}

/// Validates that every integer code in `codes` is in `0..entries_len` using a branchless fold.
pub(super) fn validate_dict_codes(codes: &PrimitiveArray, entries_len: usize) -> VortexResult<()> {
    if codes.is_empty() {
        return Ok(());
    }

    let in_bounds = match_each_integer_ptype!(codes.ptype(), |C| {
        codes_in_bounds_branchless(codes.as_slice::<C>(), entries_len)
    });
    vortex_ensure!(
        in_bounds,
        "Dictionary code out of bounds for {entries_len} values"
    );
    Ok(())
}

fn codes_in_bounds_branchless<C: IntegerPType>(codes: &[C], entries_len: usize) -> bool {
    if C::PTYPE.is_signed_int() {
        let (min_code, max_code) = codes
            .iter()
            .copied()
            .fold((C::zero(), C::zero()), |(mn, mx), c| (mn.min(c), mx.max(c)));
        min_code >= C::zero() && max_code.to_usize().is_some_and(|m| m < entries_len)
    } else {
        let max_code = codes.iter().copied().fold(C::zero(), C::max);
        max_code.to_usize().is_some_and(|m| m < entries_len)
    }
}

/// Gathers `entries[code]` for each `code` in `codes` into `out` without per-element bounds checks.
///
/// # Safety
/// Every code in `codes` must satisfy `0 <= code < entries.len()`.
pub(super) unsafe fn gather_unchecked<C: IntegerPType, T: Copy>(
    codes: &[C],
    entries: &[T],
    out: &mut BufferMut<T>,
) {
    out.reserve(codes.len());
    let spare = out.spare_capacity_mut();
    for (dst, &code) in spare.iter_mut().zip(codes) {
        // SAFETY: caller validated `0 <= code < entries.len()` for every code.
        dst.write(unsafe { *entries.get_unchecked(code.as_()) });
    }
    // SAFETY: the loop initialized `codes.len()` elements in `spare`.
    unsafe { out.set_len(out.len() + codes.len()) };
}

/// Gathers `map(entries[code])` for each `code` in `codes` into `out` without per-element bounds
/// checks.
///
/// # Safety
/// Every code in `codes` must satisfy `0 <= code < entries.len()`.
pub(super) unsafe fn gather_map_unchecked<C: IntegerPType, S: Copy, T>(
    codes: &[C],
    entries: &[S],
    out: &mut BufferMut<T>,
    map: impl Fn(S) -> T,
) {
    out.reserve(codes.len());
    let spare = out.spare_capacity_mut();
    for (dst, &code) in spare.iter_mut().zip(codes) {
        // SAFETY: caller validated `0 <= code < entries.len()` for every code.
        dst.write(map(unsafe { *entries.get_unchecked(code.as_()) }));
    }
    // SAFETY: the loop initialized `codes.len()` elements in `spare`.
    unsafe { out.set_len(out.len() + codes.len()) };
}

#[cfg(test)]
mod tests {
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use allocator_api2::alloc::AllocError;
    use allocator_api2::alloc::Allocator;
    use allocator_api2::alloc::Global;
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::WidenArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::i256 as VortexI256;
    use vortex_array::memory::BufferAllocatorRef;
    use vortex_array::memory::MemorySessionExt;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrowExportOptions;
    use crate::CompactBuffers;
    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[derive(Debug)]
    struct CountingAllocator(Arc<AtomicUsize>);

    unsafe impl Allocator for CountingAllocator {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Global.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { Global.deallocate(ptr, layout) }
        }
    }

    fn counting_session() -> (VortexSession, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let session = VortexSession::empty().with_allocator(BufferAllocatorRef::new(
            CountingAllocator(Arc::clone(&count)),
        ));
        (session, count)
    }

    #[rstest]
    #[case::decimal32(DataType::Decimal32(9, 2), 9)]
    #[case::decimal64(DataType::Decimal64(18, 2), 18)]
    #[case::decimal128(DataType::Decimal128(18, 2), 18)]
    #[case::decimal256(DataType::Decimal256(18, 2), 18)]
    fn fused_decimal_dict_and_chunked_match_canonical(
        #[case] target_dt: DataType,
        #[case] precision: u8,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dec_dtype = DecimalDType::new(precision, 2);
        let field = Field::new("d", target_dt, false);

        // Dict with entries.len() < codes.len() (triggers pre-widening) and signed codes.
        let dict_small = DictArray::try_new(
            buffer![0i16, 2, 1, 0, 2, 1, 0].into_array(),
            DecimalArray::from_iter([-100i64, 0, 42_000], dec_dtype).into_array(),
        )?
        .into_array();
        let canonical = dict_small
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &dict_small.clone().execute_arrow(Some(&field), &mut ctx)?,
            &canonical.execute_arrow(Some(&field), &mut ctx)?
        );

        // Mixed Chunked([Dict, Plain, Dict(entries >= codes)])
        let plain = DecimalArray::from_iter([7i64, -9, 1234], dec_dtype).into_array();
        let dict_large = DictArray::try_new(
            buffer![3u8, 1].into_array(),
            DecimalArray::from_iter([10i64, 20, 30, 40, 50], dec_dtype).into_array(),
        )?
        .into_array();
        let chunked = ChunkedArray::try_new(
            vec![dict_small, plain, dict_large],
            DType::Decimal(dec_dtype, Nullability::NonNullable),
        )?
        .into_array();
        let canonical_chunked = chunked
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &chunked.execute_arrow(Some(&field), &mut ctx)?,
            &canonical_chunked.execute_arrow(Some(&field), &mut ctx)?
        );

        // Empty Chunked
        let empty =
            ChunkedArray::try_new(vec![], DType::Decimal(dec_dtype, Nullability::NonNullable))?
                .into_array();
        let exported_empty = empty.execute_arrow(Some(&field), &mut ctx)?;
        assert!(exported_empty.is_empty());

        Ok(())
    }

    #[test]
    fn fused_decimal_oob_and_null_fallback() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dec_dtype = DecimalDType::new(18, 2);
        let field = Field::new("d", DataType::Decimal128(18, 2), true);

        // Unsigned OOB code
        let oob_u = DictArray::try_new(
            buffer![0u8, 5].into_array(),
            DecimalArray::from_iter([1i64, 2], dec_dtype).into_array(),
        )?
        .into_array();
        assert!(oob_u.execute_arrow(Some(&field), &mut ctx).is_err());

        // Signed negative code
        let oob_i = DictArray::try_new(
            buffer![0i16, -1].into_array(),
            DecimalArray::from_iter([1i64, 2], dec_dtype).into_array(),
        )?
        .into_array();
        assert!(oob_i.execute_arrow(Some(&field), &mut ctx).is_err());

        // Nullable codes fall back cleanly to canonical path
        let nullable_codes = PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]);
        let nullable_dict = DictArray::try_new(
            nullable_codes.into_array(),
            DecimalArray::from_iter([10i64, 20], dec_dtype).into_array(),
        )?
        .into_array();
        let canonical = nullable_dict
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &nullable_dict.execute_arrow(Some(&field), &mut ctx)?,
            &canonical.execute_arrow(Some(&field), &mut ctx)?
        );

        Ok(())
    }

    #[test]
    fn fused_primitive_dict_and_chunked_match_canonical() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let field = Field::new("p", DataType::Int64, false);

        let dict = DictArray::try_new(
            buffer![2u16, 0, 1, 2, 0].into_array(),
            buffer![100i64, 200, 300].into_array(),
        )?
        .into_array();
        let plain = buffer![400i64, 500].into_array();
        let chunked = ChunkedArray::try_new(
            vec![dict.clone(), plain],
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )?
        .into_array();

        let canonical_dict = dict
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &dict.execute_arrow(Some(&field), &mut ctx)?,
            &canonical_dict.execute_arrow(Some(&field), &mut ctx)?
        );

        let canonical_chunked = chunked
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &chunked.execute_arrow(Some(&field), &mut ctx)?,
            &canonical_chunked.execute_arrow(Some(&field), &mut ctx)?
        );

        // OOB code errors
        let oob = DictArray::try_new(buffer![0u8, 3].into_array(), buffer![1i64, 2].into_array())?
            .into_array();
        assert!(oob.execute_arrow(Some(&field), &mut ctx).is_err());

        // Nullable fallback
        let nullable = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array(),
            buffer![10i64, 20].into_array(),
        )?
        .into_array();
        let canonical_nullable = nullable
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        let nullable_field = Field::new("p", DataType::Int64, true);
        assert_eq!(
            &nullable.execute_arrow(Some(&nullable_field), &mut ctx)?,
            &canonical_nullable.execute_arrow(Some(&nullable_field), &mut ctx)?
        );

        Ok(())
    }

    #[test]
    fn fused_byte_view_dict_chunked_dedup_and_compact() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let no_compact = ArrowExportOptions::default().with(CompactBuffers(false));
        let compact = ArrowExportOptions::default().with(CompactBuffers(true));
        let field = Field::new("s", DataType::Utf8View, false);

        // Mix of inlined (<=12B) and non-inlined (>12B) strings.
        let shared_dict_vals = VarBinViewArray::from_iter_str([
            "short",
            "this_is_a_much_longer_string_exceeding_12_bytes",
            "tiny",
            "another_non_inlined_dictionary_string_value",
        ])
        .into_array();
        let dict1 = DictArray::try_new(
            buffer![0u8, 1, 3, 2, 1, 0].into_array(),
            shared_dict_vals.clone(),
        )?
        .into_array();
        let dict2 =
            DictArray::try_new(buffer![3u8, 0, 1].into_array(), shared_dict_vals)?.into_array();
        let plain = VarBinViewArray::from_iter_str([
            "plain_inlined",
            "plain_chunk_non_inlined_string_requiring_remapping",
        ])
        .into_array();

        let chunked = ChunkedArray::try_new(
            vec![dict1, plain, dict2],
            DType::Utf8(Nullability::NonNullable),
        )?
        .into_array();

        let canonical = chunked
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?
            .into_array();
        let expected = canonical.execute_arrow_with_options(Some(&field), &no_compact, &mut ctx)?;
        let actual_no_compact =
            chunked
                .clone()
                .execute_arrow_with_options(Some(&field), &no_compact, &mut ctx)?;
        let actual_compact =
            chunked.execute_arrow_with_options(Some(&field), &compact, &mut ctx)?;

        assert_eq!(&actual_no_compact, &expected);
        assert_eq!(&actual_compact, &expected);

        // Verify shared dictionary buffers were deduplicated: dict1 and dict2 share 1 data buffer,
        // plain has 1 data buffer -> total 2 data buffers (not 3).
        let string_view = actual_no_compact.as_string_view();
        assert_eq!(string_view.data_buffers().len(), 2);

        Ok(())
    }

    #[test]
    fn fused_exports_use_ctx_allocator() -> VortexResult<()> {
        let (session, alloc_count) = counting_session();
        let mut ctx = session.create_execution_ctx();

        // 1. Decimal Dict widening (i64 -> Decimal128)
        let dec_dtype = DecimalDType::new(18, 2);
        let dec_dict = DictArray::try_new(
            buffer![0u8, 1, 0, 1, 0].into_array(),
            DecimalArray::new(
                buffer![10i64, 20],
                dec_dtype,
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
            .into_array(),
        )?
        .into_array();
        let before = alloc_count.load(Ordering::Relaxed);
        let _exported = dec_dict.execute_arrow(
            Some(&Field::new("d", DataType::Decimal128(18, 2), false)),
            &mut ctx,
        )?;
        assert!(
            alloc_count.load(Ordering::Relaxed) > before,
            "fused decimal export must allocate through ctx.allocator()"
        );

        // 2. Primitive Dict
        let prim_dict = DictArray::try_new(
            buffer![0u8, 1, 0, 1].into_array(),
            buffer![1i32, 2].into_array(),
        )?
        .into_array();
        let before = alloc_count.load(Ordering::Relaxed);
        let _exported =
            prim_dict.execute_arrow(Some(&Field::new("p", DataType::Int32, false)), &mut ctx)?;
        assert!(
            alloc_count.load(Ordering::Relaxed) > before,
            "fused primitive export must allocate through ctx.allocator()"
        );

        // 3. VarBinView Dict with CompactBuffers(false)
        let vbv_dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            VarBinViewArray::from_iter_str(["a", "longer_than_twelve_bytes_string"]).into_array(),
        )?
        .into_array();
        let before = alloc_count.load(Ordering::Relaxed);
        let _exported = vbv_dict.execute_arrow_with_options(
            Some(&Field::new("s", DataType::Utf8View, false)),
            &ArrowExportOptions::default().with(CompactBuffers(false)),
            &mut ctx,
        )?;
        assert!(
            alloc_count.load(Ordering::Relaxed) > before,
            "fused byte_view export must allocate through ctx.allocator()"
        );

        Ok(())
    }

    #[test]
    fn fused_decimal_widen_unwrapping_preserves_logical_precision() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let narrow_dtype = DecimalDType::new(9, 2);
        let wide_dtype = DecimalDType::new(18, 2);
        let wide_vortex_dtype = DType::Decimal(wide_dtype, Nullability::NonNullable);
        let target_field = Field::new("d", DataType::Decimal128(18, 2), false);

        // Widen(Dict(..))
        let dict = DictArray::try_new(
            buffer![0u8, 1, 0, 2].into_array(),
            DecimalArray::from_iter([-10i32, 0, 999], narrow_dtype).into_array(),
        )?
        .into_array();
        let widened_dict = WidenArray::try_new(dict, wide_vortex_dtype.clone())?.into_array();
        let canonical = widened_dict
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        let exported = widened_dict.execute_arrow(Some(&target_field), &mut ctx)?;
        assert_eq!(exported.data_type(), &DataType::Decimal128(18, 2));
        assert_eq!(
            &exported,
            &canonical.execute_arrow(Some(&target_field), &mut ctx)?
        );

        // Widen(Chunked([Dict, Plain]))
        let dict2 = DictArray::try_new(
            buffer![1u8, 0].into_array(),
            DecimalArray::from_iter([1i32, 2], narrow_dtype).into_array(),
        )?
        .into_array();
        let plain = DecimalArray::from_iter([3i32, 4], narrow_dtype).into_array();
        let chunked = ChunkedArray::try_new(
            vec![dict2, plain],
            DType::Decimal(narrow_dtype, Nullability::NonNullable),
        )?
        .into_array();
        let widened_chunked = WidenArray::try_new(chunked, wide_vortex_dtype)?.into_array();
        let canonical = widened_chunked
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        let exported = widened_chunked.execute_arrow(Some(&target_field), &mut ctx)?;
        assert_eq!(exported.data_type(), &DataType::Decimal128(18, 2));
        assert_eq!(
            &exported,
            &canonical.execute_arrow(Some(&target_field), &mut ctx)?
        );

        Ok(())
    }

    #[test]
    fn fused_decimal_i128_i256_and_narrowing_fallback() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // DecimalType::I128 -> Decimal256
        let d128_dtype = DecimalDType::new(38, 2);
        let d128_dict = DictArray::try_new(
            buffer![0u8, 1, 0, 1].into_array(),
            DecimalArray::from_iter([i128::MIN / 2, i128::MAX / 2], d128_dtype).into_array(),
        )?
        .into_array();
        let f256 = Field::new("d", DataType::Decimal256(38, 2), false);
        let canonical = d128_dict
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &d128_dict.execute_arrow(Some(&f256), &mut ctx)?,
            &canonical.execute_arrow(Some(&f256), &mut ctx)?
        );

        // DecimalType::I256 -> Decimal256
        let d256_dtype = DecimalDType::new(76, 2);
        let d256_dict = DictArray::try_new(
            buffer![1u8, 0, 1].into_array(),
            DecimalArray::new(
                buffer![VortexI256::from_i128(-42), VortexI256::from_i128(99)],
                d256_dtype,
                Validity::NonNullable,
                &mut ctx,
            )
            .into_array(),
        )?
        .into_array();
        let f256_76 = Field::new("d", DataType::Decimal256(76, 2), false);
        let canonical = d256_dict
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &d256_dict.execute_arrow(Some(&f256_76), &mut ctx)?,
            &canonical.execute_arrow(Some(&f256_76), &mut ctx)?
        );

        // Narrowing fallback: Dict of I128 exported to Decimal64 must fall back to `narrow_values`
        // and reject a valid value that does not fit in i64.
        let narrow_dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            DecimalArray::new(
                buffer![i128::from(i64::MAX) + 1, 0i128],
                DecimalDType::new(19, 2),
                Validity::NonNullable,
                &mut ctx,
            )
            .into_array(),
        )?
        .into_array();
        let f64 = Field::new("d", DataType::Decimal64(18, 2), false);
        let err = narrow_dict
            .execute_arrow(Some(&f64), &mut ctx)
            .expect_err("narrowing a valid i128 value that overflows i64 must fail");
        assert!(
            err.to_string()
                .contains("every valid i128 value must fit in i64 to narrow")
        );

        Ok(())
    }

    #[test]
    fn fused_byte_view_utf8_binary_cast_guard() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let no_compact = ArrowExportOptions::default().with(CompactBuffers(false));

        // Dict of Binary with invalid UTF-8 exported to Utf8View must fail UTF-8 validation.
        let invalid_utf8 = VarBinViewArray::from_iter_bin([b"\xff\xfe".as_slice()]).into_array();
        let bin_dict = DictArray::try_new(buffer![0u8, 0].into_array(), invalid_utf8)?.into_array();
        let utf8_field = Field::new("s", DataType::Utf8View, false);
        assert!(
            bin_dict
                .execute_arrow_with_options(Some(&utf8_field), &no_compact, &mut ctx)
                .is_err()
        );

        // Dict of Utf8 exported to BinaryView must not bypass the dtype guard.
        let utf8_vals =
            VarBinViewArray::from_iter_str(["abc", "longer_utf8_value_for_binary_view"])
                .into_array();
        let utf8_dict =
            DictArray::try_new(buffer![0u8, 1, 0].into_array(), utf8_vals)?.into_array();
        let bin_field = Field::new("b", DataType::BinaryView, false);
        assert!(
            utf8_dict
                .execute_arrow_with_options(Some(&bin_field), &no_compact, &mut ctx)
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn fused_dict_and_chunked_edge_cases() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let field_i64 = Field::new("p", DataType::Int64, true);

        // 1. Dict with nullable values + mixed nullable/all-valid Chunked
        let nullable_vals_dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            PrimitiveArray::from_option_iter([Some(10i64), None]).into_array(),
        )?
        .into_array();
        let valid_plain = PrimitiveArray::new(buffer![30i64, 40], Validity::AllValid).into_array();
        let mixed_chunked = ChunkedArray::try_new(
            vec![nullable_vals_dict, valid_plain],
            DType::Primitive(PType::I64, Nullability::Nullable),
        )?
        .into_array();
        let canonical = mixed_chunked
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &mixed_chunked.execute_arrow(Some(&field_i64), &mut ctx)?,
            &canonical.execute_arrow(Some(&field_i64), &mut ctx)?
        );

        // 2. Dict with empty values + non-empty codes must error
        let empty_vals_dict = DictArray::try_new(
            buffer![0u8].into_array(),
            PrimitiveArray::from_iter(std::iter::empty::<i64>()).into_array(),
        )?
        .into_array();
        assert!(
            empty_vals_dict
                .execute_arrow(Some(&field_i64), &mut ctx)
                .is_err()
        );

        // 3. Signed minimum codes (i8::MIN, i64::MIN) must error
        let min_i8 =
            DictArray::try_new(buffer![i8::MIN].into_array(), buffer![1i64, 2].into_array())?
                .into_array();
        assert!(min_i8.execute_arrow(Some(&field_i64), &mut ctx).is_err());

        let min_i64 = DictArray::try_new(
            buffer![i64::MIN].into_array(),
            buffer![1i64, 2].into_array(),
        )?
        .into_array();
        assert!(min_i64.execute_arrow(Some(&field_i64), &mut ctx).is_err());

        // 4. Nested Chunked(Chunked(..)) preserves row ordering
        let inner = ChunkedArray::try_new(
            vec![buffer![1i64, 2].into_array(), buffer![3i64, 4].into_array()],
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )?
        .into_array();
        let outer = ChunkedArray::try_new(
            vec![inner, buffer![5i64, 6].into_array()],
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )?
        .into_array();
        let canonical = outer
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        let field_nn = Field::new("p", DataType::Int64, false);
        assert_eq!(
            &outer.execute_arrow(Some(&field_nn), &mut ctx)?,
            &canonical.execute_arrow(Some(&field_nn), &mut ctx)?
        );

        // 5. Primitive Dict with mismatched PType (i32 -> Int64) falls back cleanly
        let i32_dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            buffer![10i32, 20].into_array(),
        )?
        .into_array();
        let canonical = i32_dict
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_eq!(
            &i32_dict.execute_arrow(Some(&field_nn), &mut ctx)?,
            &canonical.execute_arrow(Some(&field_nn), &mut ctx)?
        );

        Ok(())
    }
}
