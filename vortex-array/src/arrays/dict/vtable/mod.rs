// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hash::Hasher;

use num_traits::AsPrimitive;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::DictData;
use super::DictOwnedExt;
use super::DictParts;
use super::array::DictSlots;
use super::array::DictSlotsView;
use crate::AnyCanonical;
use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayRef;
use crate::Canonical;
use crate::CanonicalView;
use crate::EqMode;
use crate::IntoArray;
use crate::array::Array;
use crate::array::ArrayId;
use crate::array::ArrayParts;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::array::with_empty_buffers;
use crate::arrays::ConstantArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinView;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::dict::compute::rules::RULES;
use crate::arrays::dict::compute::select::has_fallible_scalar_fn;
use crate::arrays::dict::compute::select::select_codes;
use crate::arrays::dict::execute::take_canonical;
use crate::arrays::dict::take::TakeExecute;
use crate::arrays::varbinview::BinaryView;
use crate::block::BlockProgram;
use crate::block::BlockSource;
use crate::buffer::BufferHandle;
use crate::builders::ArrayBuilder;
use crate::builders::VarBinBuilder;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::OffsetBuilderPType;
use crate::executor::ExecutionCtx;
use crate::executor::ExecutionResult;
use crate::match_each_integer_ptype;
use crate::match_each_varbin_builder;
use crate::require_child;
use crate::scalar::Scalar;
use crate::validity::Validity;

mod kernel;
mod operations;
mod plugin;
mod validity;

/// A [`Dict`]-encoded Vortex array.
pub type DictArray = Array<Dict>;

pub(crate) fn initialize(session: &VortexSession) {
    kernel::initialize(session);
}

#[derive(Clone, Debug)]
pub struct Dict;

impl ArrayHash for DictData {
    fn array_hash<H: Hasher>(&self, _state: &mut H, _accuracy: EqMode) {}
}

impl ArrayEq for DictData {
    fn array_eq(&self, _other: &Self, _accuracy: EqMode) -> bool {
        true
    }
}

impl VTable for Dict {
    type TypedArrayData = DictData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.dict");
        *ID
    }

    fn validate(
        &self,
        _data: &DictData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let view = DictSlotsView::from_slots(slots);
        let codes = view.codes;
        let values = view.values;
        vortex_ensure_eq!(codes.len(), len, "DictArray codes length mismatch");
        vortex_ensure_eq!(
            values
                .dtype()
                .union_nullability(codes.dtype().nullability()),
            *dtype,
            "DictArray dtype does not match codes/values dtype",
        );
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("DictArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        DictSlots::NAMES[idx].to_string()
    }

    fn block_source(
        array: ArrayView<'_, Self>,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        Ok(super::block::source(array))
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        if array.is_empty() {
            let result_dtype = array
                .dtype()
                .union_nullability(array.codes().dtype().nullability());
            return Ok(ExecutionResult::done(Canonical::empty(&result_dtype)));
        }

        // The take kernel of primitive values declines these lookups, so a waiting spine parent
        // can fuse them. At the root, gather directly: the codes are non-nullable, so none of the
        // validity handling below applies.
        if super::block::can_source(array.codes(), array.values()) {
            let result = if array.codes().is::<Primitive>() {
                <Primitive as TakeExecute>::take(
                    array.values().as_::<Primitive>(),
                    array.codes(),
                    ctx,
                )?
                .vortex_expect("take primitive should not return None")
            } else {
                let source = super::block::source(array.as_view())
                    .vortex_expect("can_source admits these codes");
                BlockProgram::new(source, array.dtype().as_ptype(), array.len())
                    .run(array.dtype().nullability(), ctx)?
                    .into_array()
            };
            super::take::propagate_take_stats(array.values(), &result, array.codes())?;
            return Ok(ExecutionResult::done(result));
        }

        let array = require_child!(array, array.codes(), DictSlots::CODES => Primitive);

        if array.codes().validity()?.definitely_all_null() {
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(array.dtype().as_nullable()),
                array.codes().len(),
            )));
        }

        if array.values().is_empty() {
            let mask = array
                .codes()
                .validity()?
                .execute_mask(array.codes().len(), ctx)?;
            vortex_ensure!(
                mask.all_false(),
                "Cannot take non-null indices from an empty array"
            );
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(array.dtype().as_nullable()),
                array.codes().len(),
            )));
        }

        let array = if let Validity::Array(validity) = array.codes().validity()?
            && super::compute::contains_fallible_scalar_fn(&validity)
        {
            let mask = Validity::Array(validity).execute_mask(array.codes().len(), ctx)?;
            if mask.all_false() {
                return Ok(ExecutionResult::done(ConstantArray::new(
                    Scalar::null(array.dtype().as_nullable()),
                    array.codes().len(),
                )));
            }
            let codes = array.codes().as_::<Primitive>();
            let validity = Validity::from_mask(mask, codes.dtype().nullability());
            let materialized = PrimitiveArray::try_from_buffer_handle(
                codes.buffer_handle().clone(),
                codes.ptype(),
                validity,
            )?
            .into_array();
            // SAFETY: `materialized` has the same length, dtype, and values as `array.codes()`.
            unsafe {
                DictArray::new_unchecked(materialized, array.values().clone())
                    .set_all_values_referenced(array.has_all_values_referenced())
            }
        } else {
            array
        };

        if !array.has_all_values_referenced()
            && has_fallible_scalar_fn(array.values())
            && let Some(selected) = select_codes(array.as_view(), array.codes().clone(), Some(ctx))?
        {
            return Ok(ExecutionResult::done(selected));
        }
        let array = require_child!(array, array.values(), DictSlots::VALUES => AnyCanonical);

        let all_values_referenced = array.has_all_values_referenced();
        let DictParts { values, codes, .. } = array.into_parts();

        Ok(ExecutionResult::done(take_canonical(
            values.as_::<AnyCanonical>(),
            codes.as_::<Primitive>(),
            all_values_referenced,
            ctx,
        )?))
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if !array.is_empty()
            && !array.values().is_empty()
            && !array.codes().validity()?.definitely_all_null()
            && !super::compute::contains_fallible_scalar_fn(array.codes())
        {
            let values = array.values();

            if (array.len() <= values.len() / sparse_take_ratio(array.dtype())
                && !values.is::<AnyCanonical>())
                || (!array.has_all_values_referenced() && has_fallible_scalar_fn(values))
            {
                // A Dict with few codes over encoded values is usually a lazy `take`. Execute it
                // so the take kernel of the values (ALP-RD, BitPacked, the OnPair token-run
                // gather, ...) decodes only the selected rows, rather than decoding every value
                // and then gathering. The codes stay as they are: a kernel can take a structured
                // index array, such as the runs of a `PiecewiseSequenceArray`, faster than the
                // same indices expanded one by one.
                let canonical = array
                    .array()
                    .clone()
                    .execute::<Canonical>(ctx)?
                    .into_array();
                return canonical.append_to_builder(builder, ctx);
            }

            let codes = array.codes().clone().execute::<PrimitiveArray>(ctx)?;

            // Decode the children without taking values to the full row count. The
            // variable-binary builders gather directly through these dictionary codes.
            let values = if array.values().is::<AnyCanonical>() {
                array.values().clone()
            } else {
                array
                    .values()
                    .clone()
                    .execute::<Canonical>(ctx)?
                    .into_array()
            };
            let values = values.as_::<AnyCanonical>();
            let codes = codes.as_view();
            if let CanonicalView::VarBinView(values) = values
                && let Some(result) = match_each_varbin_builder!(builder, |builder| {
                    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
                    append_dict_to_varbin(codes, values, validity, builder)
                })
            {
                return result;
            }
            if let CanonicalView::VarBinView(values) = values
                && let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>()
            {
                let validity = array.validity()?.execute_mask(array.len(), ctx)?;
                return append_dict_to_varbinview(codes, values, validity, builder);
            }
            let canonical =
                take_canonical(values, codes, array.has_all_values_referenced(), ctx)?.into_array();
            canonical.append_to_builder(builder, ctx)?;
            return Ok(());
        }

        let canonical = array
            .array()
            .clone()
            .execute::<Canonical>(ctx)?
            .into_array();
        canonical.append_to_builder(builder, ctx)?;
        Ok(())
    }

    fn reduce(array: ArrayView<'_, Self>) -> VortexResult<Option<ArrayRef>> {
        RULES.evaluate(array)
    }
}

/// The values-to-codes ratio at or above which `Dict::append_to_builder` runs the take kernel of
/// encoded values instead of decoding all of them.
///
/// Fixed-width encodings decode in bulk for under a nanosecond per value, while their take kernels
/// cost over ten times that per row: taking rows of an ALP-RD `f32` segment breaks even at about
/// one row in eleven (see the `alp_rd_take_chunked` benchmark in `vortex-alp`). The ratio for
/// variable-width values was chosen for their take kernels, such as the OnPair token-run gather.
fn sparse_take_ratio(dtype: &DType) -> usize {
    match dtype {
        DType::Utf8(_) | DType::Binary(_) => 4,
        _ => 16,
    }
}

/// Gathers the dictionary values straight into `builder` as views.
///
/// The canonical route first takes the values to full logical length — allocating an intermediate
/// views buffer proportional to the row count — and then `append_varbinview_array` walks all
/// those views a second time to rebase their buffer indices onto the builder's. Gathering through
/// the codes directly instead adopts the dictionary's buffers once (deduplicated across chunks
/// sharing the dictionary, when the builder deduplicates) and writes each row's rebased view in a
/// single pass, with no byte copy at all.
fn validate_dict_codes<C: IntegerPType>(
    codes: &[C],
    values_len: usize,
    validity: &Mask,
) -> VortexResult<()> {
    let in_bounds = match validity {
        Mask::AllTrue(_) => codes
            .iter()
            .all(|&code| code.to_usize().is_some_and(|idx| idx < values_len)),
        Mask::AllFalse(_) => true,
        Mask::Values(values) => values
            .bit_buffer()
            .set_indices()
            .all(|row| codes[row].to_usize().is_some_and(|idx| idx < values_len)),
    };
    vortex_ensure!(
        in_bounds,
        "dictionary code out of bounds for {values_len} values"
    );
    Ok(())
}

fn append_dict_to_varbinview(
    codes: ArrayView<'_, Primitive>,
    values: ArrayView<'_, VarBinView>,
    validity: Mask,
    builder: &mut VarBinViewBuilder,
) -> VortexResult<()> {
    vortex_ensure_eq!(
        validity.len(),
        codes.len(),
        "Dictionary gather validity length mismatch"
    );

    let views = values.views();
    match_each_integer_ptype!(codes.ptype(), |C| {
        let codes = codes.as_slice::<C>();
        validate_dict_codes(codes, views.len(), &validity)?;
        let buffers = values
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>();
        builder.append_views_gathered(buffers, views, &validity, |row| {
            AsPrimitive::<usize>::as_(codes[row])
        });
    });
    Ok(())
}

/// Gathers the dictionary values straight into `builder`.
///
/// The canonical route first takes the values to full logical length, which allocates and then
/// re-reads a views buffer proportional to the row count. The dictionary is usually far smaller
/// than the column, so resolving each code against it in place skips that intermediate entirely
/// and leaves one `memcpy` per row as the only work.
fn append_dict_to_varbin<O: OffsetBuilderPType>(
    codes: ArrayView<'_, Primitive>,
    values: ArrayView<'_, VarBinView>,
    validity: Mask,
    builder: &mut VarBinBuilder<O>,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let len = codes.as_ref().len();
    vortex_ensure_eq!(
        validity.len(),
        len,
        "Dictionary gather validity length mismatch"
    );

    // Resolve the dictionary's storage once so that looking up a code is an O(1) read.
    let views = values.views();
    let buffers = values
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().as_slice())
        .collect::<Vec<_>>();

    match_each_integer_ptype!(codes.ptype(), |C| {
        append_dict_to_varbin_typed(codes.as_slice::<C>(), views, &buffers, &validity, builder)
    })
}

// Keep each code-width specialization out of the 8-way dispatch function so LLVM does not blow
// past its inline budget and leave `BitBuffer::for_each_set_index`'s per-row closure out-of-line.
#[inline(never)]
fn append_dict_to_varbin_typed<C: IntegerPType, O: OffsetBuilderPType>(
    codes: &[C],
    views: &[BinaryView],
    buffers: &[&[u8]],
    validity: &Mask,
    builder: &mut VarBinBuilder<O>,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let len = codes.len();
    let view = |row: usize| &views[AsPrimitive::<usize>::as_(codes[row])];

    // Both passes below resolve a row through its code, so the byte total comes from the same
    // walk over the valid rows that the copy will make.
    let num_bytes = match validity.bit_buffer() {
        AllOr::All => (0..len).map(|row| view(row).len() as usize).sum(),
        AllOr::None => {
            builder.push_nulls(len);
            return Ok(());
        }
        AllOr::Some(bits) => {
            let mut total = 0;
            bits.for_each_set_index(|row| total += view(row).len() as usize);
            total
        }
    };

    builder.append_valid_slices(num_bytes, validity, |row| {
        // SAFETY: the byte-count pass checked every selected code against `views`, and
        // append_valid_slices visits exactly those same rows. The slices and validity are
        // immutable, and the length check above bounds every visited row within `codes`.
        let value =
            unsafe { views.get_unchecked(AsPrimitive::<usize>::as_(*codes.get_unchecked(row))) };
        value.bytes(buffers)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_session::VortexSession;

    use super::*;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::dict::DictArray;
    use crate::assert_arrays_eq;
    use crate::builders::builder_with_capacity_in;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    const LONG: &str = "a string that is far too long to be inlined in a view";

    #[test]
    fn dictionary_gather_rejects_mismatched_validity() -> VortexResult<()> {
        let ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([0u8, 1]);
        let values = VarBinViewArray::from_iter([Some("one"), Some("two")], DType::Utf8(Nullable));
        let mut builder = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());
        let result = append_dict_to_varbin(
            codes.as_view(),
            values.as_view(),
            Mask::new_true(3),
            &mut builder,
        );
        assert!(result.is_err());
        assert_eq!(builder.len(), 0);
        Ok(())
    }

    #[test]
    fn dictionary_gather_does_not_read_null_row_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([0u8, 255, 1]);
        let values = VarBinViewArray::from_iter([Some("one"), Some("two")], DType::Utf8(Nullable));
        let mut builder = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());
        append_dict_to_varbin(
            codes.as_view(),
            values.as_view(),
            Mask::from_iter([true, false, true]),
            &mut builder,
        )?;
        let expected =
            VarBinViewArray::from_iter([Some("one"), None, Some("two")], DType::Utf8(Nullable));
        assert_arrays_eq!(builder.finish_into_varbin(), expected, &mut ctx);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn dictionary_gather_checks_selected_codes_before_copy() {
        let ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([0u8, 255]);
        let values = VarBinViewArray::from_iter([Some("one")], DType::Utf8(Nullable));
        let mut builder = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());
        drop(append_dict_to_varbin(
            codes.as_view(),
            values.as_view(),
            Mask::new_true(2),
            &mut builder,
        ));
    }

    #[test]
    fn append_to_builder_gathers_through_the_dictionary() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u32), Some(2), None, Some(1), Some(0)])
                .into_array(),
            VarBinViewArray::from_iter([Some(LONG), None, Some("short")], DType::Utf8(Nullable))
                .into_array(),
        )?;

        let mut builder = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());
        dict.append_to_builder(&mut builder, &mut ctx)?;

        let expected = VarBinViewArray::from_iter(
            [Some(LONG), Some("short"), None, None, Some(LONG)],
            DType::Utf8(Nullable),
        );
        assert_arrays_eq!(builder.finish_into_varbin(), expected, &mut ctx);
        Ok(())
    }

    /// A few codes over encoded values are appended through the take of the values, which must
    /// match the gather through the decoded values, including null codes.
    #[test]
    fn append_to_builder_takes_few_rows_of_encoded_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = ChunkedArray::try_new(
            [
                PrimitiveArray::from_iter(0i32..32).into_array(),
                PrimitiveArray::from_iter(32i32..64).into_array(),
            ],
            DType::Primitive(PType::I32, NonNullable),
        )?;
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(40u32), None, Some(3)]).into_array(),
            values.into_array(),
        )?;
        assert!(dict.len() <= dict.values().len() / sparse_take_ratio(dict.dtype()));

        let mut builder = builder_with_capacity_in(dict.dtype(), 4, ctx.allocator());
        builder.append_scalar(&Scalar::primitive(-1i32, Nullable))?;
        dict.append_to_builder(builder.as_mut(), &mut ctx)?;

        let expected = PrimitiveArray::from_option_iter([Some(-1i32), Some(40), None, Some(3)]);
        assert_arrays_eq!(builder.finish(), expected, &mut ctx);
        Ok(())
    }

    /// The view-builder path gathers views through the codes without materializing the taken
    /// array, so the result must still match the canonical take — including rows whose code is
    /// null and rows whose dictionary value is null.
    #[test]
    fn append_to_view_builder_gathers_through_the_dictionary() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u32), Some(2), None, Some(1), Some(0)])
                .into_array(),
            VarBinViewArray::from_iter([Some(LONG), None, Some("short")], DType::Utf8(Nullable))
                .into_array(),
        )?;

        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullable),
            8,
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        builder.append_value(LONG);
        dict.append_to_builder(&mut builder, &mut ctx)?;

        let expected = VarBinViewArray::from_iter(
            [
                Some(LONG),
                Some(LONG),
                Some("short"),
                None,
                None,
                Some(LONG),
            ],
            DType::Utf8(Nullable),
        );
        assert_arrays_eq!(builder.finish_into_varbinview(), expected, &mut ctx);
        Ok(())
    }

    /// Two chunks gathered through the same dictionary into a deduplicating builder must adopt
    /// the dictionary's data buffers once.
    #[test]
    fn append_to_dedup_view_builder_adopts_the_dictionary_once() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = VarBinViewArray::from_iter([Some(LONG), Some("short")], DType::Utf8(Nullable));
        assert_eq!(values.data_buffers().len(), 1);

        let first = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u32), Some(1)]).into_array(),
            values.clone().into_array(),
        )?;
        let second = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(1u32), Some(0)]).into_array(),
            values.into_array(),
        )?;

        let mut builder = VarBinViewBuilder::with_buffer_deduplication_in(
            DType::Utf8(Nullable),
            8,
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        first.append_to_builder(&mut builder, &mut ctx)?;
        second.append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 1);

        let expected = VarBinViewArray::from_iter(
            [Some(LONG), Some("short"), Some("short"), Some(LONG)],
            DType::Utf8(Nullable),
        );
        assert_arrays_eq!(builder.finish_into_varbinview(), expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn append_to_builder_rejects_non_null_indices_from_empty_null_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let taken = NullArray::new(0)
            .into_array()
            .take(PrimitiveArray::from_iter([0u32, 1]).into_array())?;

        let mut builder = builder_with_capacity_in(&DType::Null, 4, ctx.allocator());
        builder.append_null();
        assert!(taken.append_to_builder(builder.as_mut(), &mut ctx).is_err());
        assert_eq!(builder.len(), 1);

        let all_null_taken = NullArray::new(0)
            .into_array()
            .take(PrimitiveArray::from_option_iter([None::<u32>, None]).into_array())?;
        all_null_taken.append_to_builder(builder.as_mut(), &mut ctx)?;
        assert_eq!(builder.len(), 3);
        Ok(())
    }

    #[test]
    fn append_dict_to_varbinview_rejects_out_of_bounds_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = VarBinViewArray::from_iter([Some("one")], DType::Utf8(NonNullable));
        let dict = DictArray::try_new(
            PrimitiveArray::from_iter([0u8, 9]).into_array(),
            values.into_array(),
        )?;
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(NonNullable),
            2,
            ctx.allocator().clone(),
        );
        let result = dict.append_to_builder(&mut builder, &mut ctx);
        assert!(result.is_err());
        assert_eq!(builder.len(), 0);
        Ok(())
    }

    #[test]
    fn append_dict_to_varbinview_rejects_negative_signed_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = VarBinViewArray::from_iter([Some("one")], DType::Utf8(NonNullable));
        let dict = DictArray::try_new(
            PrimitiveArray::from_iter([0i32, -1]).into_array(),
            values.into_array(),
        )?;
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(NonNullable),
            2,
            ctx.allocator().clone(),
        );
        let result = dict.append_to_builder(&mut builder, &mut ctx);
        assert!(result.is_err());
        assert_eq!(builder.len(), 0);
        Ok(())
    }

    #[test]
    fn append_dict_to_varbinview_ignores_out_of_bounds_null_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([0u8, 9]);
        let values = VarBinViewArray::from_iter([Some("one")], DType::Utf8(Nullable));
        let mut builder =
            VarBinViewBuilder::with_capacity_in(DType::Utf8(Nullable), 2, ctx.allocator().clone());
        append_dict_to_varbinview(
            codes.as_view(),
            values.as_view(),
            Mask::from_iter([true, false]),
            &mut builder,
        )?;
        let expected = VarBinViewArray::from_iter([Some("one"), None], DType::Utf8(Nullable));
        assert_arrays_eq!(builder.finish_into_varbinview(), expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn append_dict_to_varbinview_rejects_mismatched_validity() -> VortexResult<()> {
        let ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([0u8, 0]);
        let values = VarBinViewArray::from_iter([Some("one")], DType::Utf8(Nullable));
        let mut builder =
            VarBinViewBuilder::with_capacity_in(DType::Utf8(Nullable), 2, ctx.allocator().clone());
        let result = append_dict_to_varbinview(
            codes.as_view(),
            values.as_view(),
            Mask::new_true(3),
            &mut builder,
        );
        assert!(result.is_err());
        assert_eq!(builder.len(), 0);
        Ok(())
    }
}
