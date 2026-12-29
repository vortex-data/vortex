// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::MaskValues;

use crate::ArrayRef;
use crate::ArrayView;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Decimal;
use crate::arrays::Filter;
use crate::arrays::FixedSizeBinary;
use crate::arrays::Primitive;
use crate::arrays::VarBinView;
use crate::arrays::filter::FilterArraySlotsExt;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::builders::ArrayBuilder;
use crate::builders::DecimalBuilder;
use crate::builders::FixedSizeBinaryBuilder;
use crate::builders::PrimitiveBuilder;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::match_each_native_ptype;
use crate::matcher::Matcher;

/// Stop before filtering a host-resident canonical array would allocate a temporary filtered copy.
struct FilteredAppendable;

enum FilteredChild<'a> {
    Primitive(ArrayView<'a, Primitive>),
    Decimal(ArrayView<'a, Decimal>),
    FixedSizeBinary(ArrayView<'a, FixedSizeBinary>),
    VarBinView(ArrayView<'a, VarBinView>),
}

impl Matcher for FilteredAppendable {
    type Match<'a> = (FilteredChild<'a>, &'a MaskValues);

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        let filter = array.as_opt::<Filter>()?;
        let selection = filter.data().filter_mask().values()?;
        let child = filter.child();
        let matched = match array.dtype() {
            DType::Primitive(..) => {
                let values = child.as_opt::<Primitive>()?;
                Primitive::buffer_handle(values).as_host_opt()?;
                FilteredChild::Primitive(values)
            }
            DType::Decimal(..) => {
                let values = child.as_opt::<Decimal>()?;
                Decimal::buffer_handle(values).as_host_opt()?;
                FilteredChild::Decimal(values)
            }
            DType::FixedSizeBinary(..) => {
                let values = child.as_opt::<FixedSizeBinary>()?;
                FixedSizeBinary::buffer_handle(values).as_host_opt()?;
                FilteredChild::FixedSizeBinary(values)
            }
            DType::Utf8(..) | DType::Binary(..) => {
                let values = child.as_opt::<VarBinView>()?;
                values.views_handle().as_host_opt()?;
                values
                    .data_buffers()
                    .iter()
                    .all(|buffer| buffer.as_host_opt().is_some())
                    .then_some(FilteredChild::VarBinView(values))?
            }
            _ => return None,
        };
        Some((matched, selection))
    }
}

pub(super) fn append_filter_to_builder(
    array: ArrayView<'_, Filter>,
    builder: &mut dyn ArrayBuilder,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if array.is_empty() {
        return Ok(());
    }

    if array.filter_mask().all_true() {
        return array.child().append_to_builder(builder, ctx);
    }

    // Execute the filter, not just its child, so encoded children such as RunEnd
    // can still apply their own filter kernels before decoding.
    let result = array
        .array()
        .clone()
        .execute_until::<FilteredAppendable>(ctx)?;
    let Some((child, selection)) = result.as_opt::<FilteredAppendable>() else {
        return result.append_to_builder(builder, ctx);
    };

    match child {
        FilteredChild::Primitive(values) => {
            match_each_native_ptype!(values.ptype(), |T| {
                if let Some(builder) = builder.as_any_mut().downcast_mut::<PrimitiveBuilder<T>>() {
                    let validity = result.validity()?.execute_mask(result.len(), ctx)?;
                    builder.append_filtered(values.as_slice::<T>(), selection, &validity);
                    return Ok(());
                }
            });
        }
        FilteredChild::Decimal(values) => {
            if let Some(builder) = builder.as_any_mut().downcast_mut::<DecimalBuilder>() {
                let validity = result.validity()?.execute_mask(result.len(), ctx)?;
                return builder.append_filtered(values, selection, &validity);
            }
        }
        FilteredChild::FixedSizeBinary(values) => {
            if let Some(builder) = builder
                .as_any_mut()
                .downcast_mut::<FixedSizeBinaryBuilder>()
            {
                vortex_ensure_eq!(
                    values.byte_width(),
                    builder.byte_width(),
                    "FixedSizeBinaryBuilder received an array of another byte width"
                );
                let validity = result.validity()?.execute_mask(result.len(), ctx)?;
                return builder.append_filtered(
                    values.buffer_handle().as_host().as_slice(),
                    selection,
                    &validity,
                );
            }
        }
        FilteredChild::VarBinView(values) => {
            if let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>() {
                let validity = result.validity()?.execute_mask(result.len(), ctx)?;
                builder.append_views_filtered(
                    values
                        .data_buffers()
                        .iter()
                        .map(|buffer| buffer.as_host().clone()),
                    values.views(),
                    selection,
                    &validity,
                );
                return Ok(());
            }
        }
    }

    let canonical = result.execute::<Canonical>(ctx)?.into_array();
    canonical.append_to_builder(builder, ctx)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::DecimalArray;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::varbinview::BinaryView;
    use crate::arrays::varbinview::VarBinViewArrayExt;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::builders::DecimalBuilder;
    use crate::builders::FixedSizeBinaryBuilder;
    use crate::builders::PrimitiveBuilder;
    use crate::builders::VarBinViewBuilder;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;

    const FIRST: &str = "the first selected long string";
    const LAST: &str = "the last selected long string";

    #[test]
    fn filtered_primitives_append_values_and_validity_after_a_prefix() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = PrimitiveArray::from_option_iter([Some(1i64), None, Some(3), None, Some(5)]);
        let filtered = values.filter(Mask::from_iter([true, false, false, true, true]))?;
        let mut builder =
            PrimitiveBuilder::<i64>::with_capacity_in(Nullability::Nullable, 4, ctx.allocator());
        builder.append_value(0);
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_primitive(),
            PrimitiveArray::from_option_iter([Some(0i64), Some(1), None, Some(5)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn selected_null_views_do_not_dereference_payloads() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = VarBinViewArray::from_iter_nullable_str([
            Some(FIRST),
            None,
            Some("discarded"),
            Some(LAST),
        ]);
        let mut views = values.views().to_vec();
        views[1] = BinaryView::make_view(FIRST.as_bytes(), u32::MAX, u32::MAX);
        let values = VarBinViewArray::new_handle(
            BufferHandle::new_host(Buffer::from(views).into_byte_buffer()),
            Arc::clone(values.data_buffers()),
            values.dtype().clone(),
            values.varbinview_validity(),
        );
        let filtered = values.filter(Mask::from_iter([true, true, false, true]))?;
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            3,
            ctx.allocator().clone(),
        );
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            VarBinViewArray::from_iter_nullable_str([Some(FIRST), None, Some(LAST)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn selected_null_views_append_as_nulls() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = VarBinViewArray::from_iter_nullable_str([Some(FIRST), None, Some(LAST), None]);
        let filtered = values.filter(Mask::from_iter([false, true, false, true]))?;
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            2,
            ctx.allocator().clone(),
        );
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            VarBinViewArray::from_iter_nullable_str([None::<&str>, None]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn filtered_views_append_after_existing_values() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = VarBinViewArray::from_iter_nullable_str([
            Some(FIRST),
            None,
            Some("discarded"),
            Some(LAST),
            Some("x"),
        ]);
        let filtered = values.filter(Mask::from_iter([true, true, false, true, true]))?;
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            4,
            ctx.allocator().clone(),
        );
        builder.append_value("an existing long string");
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            VarBinViewArray::from_iter_nullable_str([
                Some("an existing long string"),
                Some(FIRST),
                None,
                Some(LAST),
                Some("x"),
            ]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn filtered_views_respect_builder_compaction() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let discarded = "discarded".repeat(1_024);
        let values = VarBinViewArray::from_iter_nullable_str([
            Some(discarded.as_str()),
            Some(FIRST),
            Some("also discarded"),
            None,
        ]);
        let filtered = values.filter(Mask::from_iter([false, true, false, true]))?;
        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            2,
            1.0,
            ctx.allocator().clone(),
        );
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        let result = builder.finish_into_varbinview();
        assert_arrays_eq!(
            result,
            VarBinViewArray::from_iter_nullable_str([Some(FIRST), None]),
            &mut ctx
        );
        let retained_bytes: usize = result
            .data_buffers()
            .iter()
            .map(|b| b.as_host().len())
            .sum();
        assert_eq!(retained_bytes, FIRST.len());
        Ok(())
    }

    #[test]
    fn filtered_fixed_size_binary_appends_values_and_validity() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        // Width 64, non-nullable, with prefix and sparse/dense/contiguous masks.
        let rows: Vec<[u8; 64]> = (0..10u8).map(|i| [i; 64]).collect();
        let values = FixedSizeBinaryArray::from_iter(&rows, 64).into_array();
        let prefix = [0xFFu8; 64];

        for (mask_bits, expected_indices) in [
            (
                vec![
                    true, false, false, false, false, false, false, false, false, true,
                ],
                vec![0usize, 9],
            ),
            (
                vec![
                    true, true, false, true, true, true, false, true, true, false,
                ],
                vec![0, 1, 3, 4, 5, 7, 8],
            ),
            (
                vec![
                    false, false, true, true, true, true, false, false, false, false,
                ],
                vec![2, 3, 4, 5],
            ),
        ] {
            let filtered = values.filter(Mask::from_iter(mask_bits))?;
            let mut builder = FixedSizeBinaryBuilder::with_capacity_in(
                1 + expected_indices.len(),
                64,
                Nullability::NonNullable,
                ctx.allocator(),
            );
            builder.append_value(prefix);
            filtered.append_to_builder(&mut builder, &mut ctx)?;

            let mut expected = vec![prefix];
            expected.extend(expected_indices.into_iter().map(|i| rows[i]));
            assert_arrays_eq!(
                builder.finish_into_fixed_size_binary(),
                FixedSizeBinaryArray::from_iter(&expected, 64),
                &mut ctx
            );
        }

        // Nullable width 64 with existing prefix.
        let nullable = FixedSizeBinaryArray::from_option_iter(
            [Some(rows[0]), None, Some(rows[2]), None, Some(rows[4])],
            64,
        )
        .into_array();
        let filtered = nullable.filter(Mask::from_iter([true, true, false, false, true]))?;
        let mut builder =
            FixedSizeBinaryBuilder::with_capacity_in(4, 64, Nullability::Nullable, ctx.allocator());
        builder.append_value(prefix);
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_fixed_size_binary(),
            FixedSizeBinaryArray::from_option_iter(
                [Some(prefix), Some(rows[0]), None, Some(rows[4])],
                64,
            ),
            &mut ctx
        );

        // Zero-width nullable fixed-size binary.
        let zero_width =
            FixedSizeBinaryArray::from_option_iter([Some(b""), None, Some(b""), None], 0)
                .into_array();
        let filtered_zero = zero_width.filter(Mask::from_iter([false, true, true, false]))?;
        let mut zero_builder =
            FixedSizeBinaryBuilder::with_capacity_in(3, 0, Nullability::Nullable, ctx.allocator());
        zero_builder.append_value(b"");
        filtered_zero.append_to_builder(&mut zero_builder, &mut ctx)?;
        assert_arrays_eq!(
            zero_builder.finish_into_fixed_size_binary(),
            FixedSizeBinaryArray::from_option_iter([Some(b""), None, Some(b"")], 0),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn filtered_primitives_across_ptypes_and_nullability() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        let u8_arr = PrimitiveArray::from_iter([1u8, 2, 3, 4, 5]).into_array();
        let u8_filtered = u8_arr.filter(Mask::from_iter([false, true, false, true, true]))?;
        let mut u8_builder =
            PrimitiveBuilder::<u8>::with_capacity_in(Nullability::NonNullable, 4, ctx.allocator());
        u8_builder.append_value(0);
        u8_filtered.append_to_builder(&mut u8_builder, &mut ctx)?;
        assert_arrays_eq!(
            u8_builder.finish_into_primitive(),
            PrimitiveArray::from_iter([0u8, 2, 4, 5]),
            &mut ctx
        );

        let f64_arr = PrimitiveArray::from_option_iter([Some(1.5f64), None, Some(3.5), Some(4.5)])
            .into_array();
        let f64_filtered = f64_arr.filter(Mask::from_iter([true, true, false, true]))?;
        let mut f64_builder =
            PrimitiveBuilder::<f64>::with_capacity_in(Nullability::Nullable, 4, ctx.allocator());
        f64_builder.append_value(0.5);
        f64_filtered.append_to_builder(&mut f64_builder, &mut ctx)?;
        assert_arrays_eq!(
            f64_builder.finish_into_primitive(),
            PrimitiveArray::from_option_iter([Some(0.5f64), Some(1.5), None, Some(4.5)]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn filtered_decimals_append_values_and_validity() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        let decimal_dtype = DecimalDType::new(10, 2);
        let nullable = DecimalArray::from_option_iter(
            [Some(100i64), None, Some(300), None, Some(500)],
            decimal_dtype,
        )
        .into_array();
        let filtered = nullable.filter(Mask::from_iter([true, false, false, true, true]))?;
        let mut builder = DecimalBuilder::with_capacity_in(
            4,
            decimal_dtype,
            Nullability::Nullable,
            ctx.allocator(),
        );
        builder.append_value(50i64);
        filtered.append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_decimal(),
            DecimalArray::from_option_iter(
                [Some(50i64), Some(100), None, Some(500)],
                decimal_dtype
            ),
            &mut ctx
        );

        let wide_dtype = DecimalDType::new(30, 4);
        let non_nullable = DecimalArray::from_iter([1i128, 2, 3, 4, 5], wide_dtype).into_array();
        let filtered_wide =
            non_nullable.filter(Mask::from_iter([false, true, true, false, true]))?;
        let mut wide_builder = DecimalBuilder::with_capacity_in(
            4,
            wide_dtype,
            Nullability::NonNullable,
            ctx.allocator(),
        );
        wide_builder.append_value(0i128);
        filtered_wide.append_to_builder(&mut wide_builder, &mut ctx)?;
        assert_arrays_eq!(
            wide_builder.finish_into_decimal(),
            DecimalArray::from_iter([0i128, 2, 3, 5], wide_dtype),
            &mut ctx
        );

        let i256_dtype = DecimalDType::new(50, 2);
        let i256_values = DecimalArray::from_option_iter(
            [
                Some(crate::dtype::i256::from_i128(10)),
                None,
                Some(crate::dtype::i256::from_i128(30)),
            ],
            i256_dtype,
        )
        .into_array();
        let filtered_i256 = i256_values.filter(Mask::from_iter([true, true, false]))?;
        let mut i256_builder =
            DecimalBuilder::with_capacity_in(3, i256_dtype, Nullability::Nullable, ctx.allocator());
        i256_builder.append_value(crate::dtype::i256::from_i128(5));
        filtered_i256.append_to_builder(&mut i256_builder, &mut ctx)?;
        assert_arrays_eq!(
            i256_builder.finish_into_decimal(),
            DecimalArray::from_option_iter(
                [
                    Some(crate::dtype::i256::from_i128(5)),
                    Some(crate::dtype::i256::from_i128(10)),
                    None,
                ],
                i256_dtype,
            ),
            &mut ctx
        );

        // Non-contiguous mask keeps the Filter node alive so `append_filter_to_builder` reaches
        // its FixedSizeBinary width mismatch guard and returns an error.
        let fsb4 = crate::arrays::FilterArray::try_new(
            FixedSizeBinaryArray::from_iter([[1u8; 4], [2; 4], [3; 4]], 4).into_array(),
            Mask::from_iter([true, false, true]),
        )?;
        let mut fsb8_builder = FixedSizeBinaryBuilder::with_capacity_in(
            2,
            8,
            Nullability::NonNullable,
            ctx.allocator(),
        );
        assert!(
            super::append_filter_to_builder(fsb4.as_view(), &mut fsb8_builder, &mut ctx).is_err()
        );

        Ok(())
    }

    #[test]
    fn chunked_filtered_fixed_width_arrays_canonicalize() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        // Chunked FixedSizeBinary(64) with filtered and sliced+filtered chunks.
        let chunk0 = FixedSizeBinaryArray::from_iter([[1u8; 64], [2; 64], [3; 64], [4; 64]], 64)
            .into_array()
            .filter(Mask::from_iter([true, false, true, false]))?;
        let chunk1 =
            FixedSizeBinaryArray::from_iter([[5u8; 64], [6; 64], [7; 64], [8; 64], [9; 64]], 64)
                .into_array()
                .slice(1..5)?
                .filter(Mask::from_iter([false, true, false, true]))?;
        let fsb_chunked = ChunkedArray::try_new(
            vec![chunk0, chunk1],
            DType::FixedSizeBinary(64, Nullability::NonNullable),
        )?
        .into_array();
        let fsb_canonical = fsb_chunked.execute::<FixedSizeBinaryArray>(&mut ctx)?;
        assert_arrays_eq!(
            fsb_canonical,
            FixedSizeBinaryArray::from_iter([[1u8; 64], [3; 64], [7; 64], [9; 64]], 64),
            &mut ctx
        );

        // Chunked Primitive of filtered chunks.
        let prim_chunked = ChunkedArray::try_new(
            vec![
                PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)])
                    .into_array()
                    .filter(Mask::from_iter([true, true, false]))?,
                PrimitiveArray::from_option_iter([Some(40i32), Some(50), None])
                    .into_array()
                    .filter(Mask::from_iter([false, true, true]))?,
            ],
            DType::Primitive(crate::dtype::PType::I32, Nullability::Nullable),
        )?
        .into_array();
        let prim_canonical = prim_chunked.execute::<PrimitiveArray>(&mut ctx)?;
        assert_arrays_eq!(
            prim_canonical,
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(50), None]),
            &mut ctx
        );

        // Chunked Decimal of filtered chunks.
        let decimal_dtype = DecimalDType::new(9, 2);
        let dec_chunked = ChunkedArray::try_new(
            vec![
                DecimalArray::from_option_iter([Some(1i32), None, Some(3)], decimal_dtype)
                    .into_array()
                    .filter(Mask::from_iter([false, true, true]))?,
                DecimalArray::from_option_iter([Some(4i32), Some(5), None], decimal_dtype)
                    .into_array()
                    .filter(Mask::from_iter([true, false, true]))?,
            ],
            DType::Decimal(decimal_dtype, Nullability::Nullable),
        )?
        .into_array();
        let dec_canonical = dec_chunked.execute::<DecimalArray>(&mut ctx)?;
        assert_arrays_eq!(
            dec_canonical,
            DecimalArray::from_option_iter([None, Some(3i32), Some(4), None], decimal_dtype),
            &mut ctx
        );

        Ok(())
    }
}
