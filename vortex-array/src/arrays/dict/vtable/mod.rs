// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execution of [`Dict`] arrays.
//!
//! A row is null if its code or the value it selects is null. The binary builders gather
//! directly from the dictionary to avoid allocating a temporary view for every row.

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
use super::block::can_source;
use crate::AnyCanonical;
use crate::AnyColumnar;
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
            return Ok(ExecutionResult::done(Canonical::empty(array.dtype())));
        }

        // The take kernel of primitive values declines these lookups, so a waiting spine parent
        // can fuse them. At the root, gather directly: the codes are non-nullable, so none of the
        // validity handling below applies.
        if !array.values().is_empty() && can_source(array.codes(), array.values()) {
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

        // When the dictionary holds small, infallible boolean values (such as a comparison pushed
        // down onto the values), evaluate the values before unpacking the codes so `Bool::take` or
        // `Constant::take` can push a uniform or single-match lookup directly onto compressed codes.
        let array = if matches!(array.values().dtype(), DType::Bool(_))
            && !array.values().is_empty()
            && array.values().len() <= array.codes().len()
            && !array.codes().is::<Primitive>()
            && !array.codes().validity()?.definitely_all_null()
            && !super::compute::contains_fallible_scalar_fn(array.codes())
            && !super::compute::contains_fallible_scalar_fn(array.values())
        {
            require_child!(array, array.values(), DictSlots::VALUES => AnyColumnar)
        } else {
            array
        };

        let array = require_child!(array, array.codes(), DictSlots::CODES => Primitive);

        if array.codes().validity()?.definitely_all_null() {
            vortex_ensure!(
                array.dtype().is_nullable(),
                "Non-nullable DictArray cannot have all-null codes"
            );
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(array.dtype().clone()),
                array.codes().len(),
            )));
        }

        if array.values().is_empty() {
            let mask = array
                .codes()
                .validity()?
                .execute_mask(array.codes().len(), ctx)?;
            vortex_ensure!(
                mask.all_false() && array.dtype().is_nullable(),
                "Cannot take non-null indices from an empty array"
            );
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(array.dtype().clone()),
                array.codes().len(),
            )));
        }

        let array = if let Validity::Array(validity) = array.codes().validity()?
            && super::compute::contains_fallible_scalar_fn(&validity)
        {
            let mask = Validity::Array(validity).execute_mask(array.codes().len(), ctx)?;
            if mask.all_false() {
                vortex_ensure!(
                    array.dtype().is_nullable(),
                    "Non-nullable DictArray cannot have all-null codes"
                );
                return Ok(ExecutionResult::done(ConstantArray::new(
                    Scalar::null(array.dtype().clone()),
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
            if let CanonicalView::VarBinView(values) = values {
                if let Some(result) = match_each_varbin_builder!(builder, |builder| {
                    append_dict_to_varbin(codes, values, builder, ctx)
                }) {
                    return result;
                }
                if let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>() {
                    return append_dict_to_varbinview(codes, values, builder, ctx);
                }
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

/// Checks that each non-null code fits in `usize` and indexes a value. Null codes may
/// contain arbitrary bits.
fn validate_view_codes<C: IntegerPType>(
    codes: &[C],
    validity: &Mask,
    values_len: usize,
) -> VortexResult<()> {
    vortex_ensure_eq!(validity.len(), codes.len());

    let in_bounds = |code: C| code.to_usize().is_some_and(|idx| idx < values_len);
    let valid = match validity.bit_buffer() {
        AllOr::All => {
            let Some(&first) = codes.first() else {
                return Ok(());
            };

            // Computing the minimum and maximum lets LLVM vectorize the bounds check.
            let (min, max) = codes
                .iter()
                .fold((first, first), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            min >= C::zero() && in_bounds(max)
        }
        AllOr::None => true,
        AllOr::Some(bits) => bits.set_indices().all(|row| in_bounds(codes[row])),
    };
    vortex_ensure!(
        valid,
        "dictionary code out of bounds for {values_len} values"
    );

    Ok(())
}

/// Computes row validity from the decoded codes and values.
///
/// Checking non-null codes first protects the bitmap lookup in [`Validity::take`] and
/// lets both builders reject invalid codes before appending, even when all values are null.
fn view_gather_validity(
    codes: ArrayView<'_, Primitive>,
    values: ArrayView<'_, VarBinView>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Mask> {
    let code_validity = codes.validity()?.execute_mask(codes.len(), ctx)?;
    match_each_integer_ptype!(codes.ptype(), |C| {
        validate_view_codes(codes.as_slice::<C>(), &code_validity, values.len())
    })?;

    let value_validity = values.validity()?;
    if value_validity.definitely_no_nulls() {
        return Ok(code_validity);
    }

    let validity = value_validity
        .take(codes.array())?
        .execute_mask(codes.len(), ctx)?;
    vortex_ensure_eq!(validity.len(), codes.len());

    Ok(validity)
}

fn append_dict_to_varbinview(
    codes: ArrayView<'_, Primitive>,
    values: ArrayView<'_, VarBinView>,
    builder: &mut VarBinViewBuilder,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let validity = view_gather_validity(codes, values, ctx)?;

    let views = values.views();
    let buffers = values
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().clone())
        .collect::<Vec<_>>();

    match_each_integer_ptype!(codes.ptype(), |C| {
        let codes = codes.as_slice::<C>();
        builder.append_views_gathered(buffers, views, &validity, |row| {
            AsPrimitive::<usize>::as_(codes[row])
        });
    });
    Ok(())
}

fn append_dict_to_varbin<O: OffsetBuilderPType>(
    codes: ArrayView<'_, Primitive>,
    values: ArrayView<'_, VarBinView>,
    builder: &mut VarBinBuilder<O>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let validity = view_gather_validity(codes, values, ctx)?;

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

// Inlining all eight code widths into the dispatcher can exhaust LLVM's inlining budget
// and leave a call per valid row in BitBuffer::for_each_set_index.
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
    let len = validity.len();
    let view = |row: usize| &views[AsPrimitive::<usize>::as_(codes[row])];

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
        // SAFETY: The byte-count pass indexed both `codes` and `views` for every valid row.
        // `append_valid_slices` visits the same rows with the same immutable slices and mask.
        let value =
            unsafe { views.get_unchecked(AsPrimitive::<usize>::as_(*codes.get_unchecked(row))) };
        value.bytes(buffers)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::*;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::dict::DictArray;
    use crate::assert_arrays_eq;
    use crate::builders::builder_with_capacity_in;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    const LONG: &str = "a string that is far too long to be inlined in a view";

    #[test]
    fn dictionary_gather_rejects_mismatched_validity() {
        assert!(validate_view_codes(&[0u8, 1], &Mask::new_true(3), 2).is_err());
    }

    #[test]
    fn dictionary_gather_does_not_read_null_row_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::new(
            buffer![0u8, 255, 1],
            Validity::from_iter([true, false, true]),
        );
        let values = VarBinViewArray::from_iter([Some("one"), Some("two")], DType::Utf8(Nullable));
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?;
        let mut builder = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());

        dict.append_to_builder(&mut builder, &mut ctx)?;

        let expected =
            VarBinViewArray::from_iter([Some("one"), None, Some("two")], DType::Utf8(Nullable));
        assert_arrays_eq!(builder.finish_into_varbin(), expected, &mut ctx);
        Ok(())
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
        let codes = PrimitiveArray::new(
            buffer![0u32, 2, 9, 1, 0],
            Validity::from_iter([true, true, false, true, true]),
        );
        let dict = DictArray::try_new(
            codes.into_array(),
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

    #[rstest]
    #[case::unsigned(buffer![0u8, 9].into_array(), vec![Some("one")])]
    #[case::wide(buffer![0u64, 1u64 << 32].into_array(), vec![Some("one")])]
    #[case::negative(buffer![0i32, -1].into_array(), vec![Some("one")])]
    #[case::nullable_codes(
        PrimitiveArray::from_option_iter([None, Some(9u8)]).into_array(),
        vec![Some("one")]
    )]
    #[case::nullable_values(buffer![0u8, 9].into_array(), vec![Some("a"), None, Some("b"), None])]
    #[case::all_null_values(buffer![0u8, 9].into_array(), vec![None])]
    fn dictionary_gather_rejects_invalid_codes_before_appending(
        #[case] codes: ArrayRef,
        #[case] values: Vec<Option<&str>>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = VarBinViewArray::from_iter(values, DType::Utf8(Nullable));
        let taken = values.into_array().take(codes)?;
        let mut varbin = VarBinBuilder::<i32>::new_in(DType::Utf8(Nullable), ctx.allocator());
        let mut view =
            VarBinViewBuilder::with_capacity_in(DType::Utf8(Nullable), 3, ctx.allocator().clone());
        let builders: [&mut dyn ArrayBuilder; 2] = [&mut varbin, &mut view];

        for builder in builders {
            builder.append_scalar(&Scalar::utf8(LONG, Nullable))?;
            let err = taken
                .append_to_builder(builder, &mut ctx)
                .expect_err("the second code is outside the dictionary");
            assert!(
                err.to_string().contains("dictionary code out of bounds"),
                "{err}"
            );

            let expected = VarBinViewArray::from_iter_nullable_str([Some(LONG)]);
            assert_arrays_eq!(builder.finish(), expected, &mut ctx);
        }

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
    fn empty_non_nullable_dict_preserves_dtype_on_execute() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let empty_dict = DictArray::try_new(
            PrimitiveArray::empty::<u8>(NonNullable).into_array(),
            PrimitiveArray::empty::<i32>(NonNullable).into_array(),
        )?
        .into_array();
        assert_eq!(
            empty_dict.dtype(),
            &DType::Primitive(PType::I32, NonNullable)
        );

        let canonical = empty_dict
            .clone()
            .execute::<Canonical>(&mut ctx)?
            .into_array();
        assert_eq!(
            canonical.dtype(),
            &DType::Primitive(PType::I32, NonNullable)
        );
        assert_arrays_eq!(
            canonical,
            PrimitiveArray::empty::<i32>(NonNullable),
            &mut ctx
        );

        // Execute inside a NonNullable parent slot (ScalarFn Add) and inside a NonNullable StructArray.
        let sum = empty_dict
            .numeric(
                PrimitiveArray::empty::<i32>(NonNullable).into_array(),
                NumericOperator::Add,
            )?
            .execute::<Canonical>(&mut ctx)?
            .into_array();
        assert_eq!(sum.dtype(), &DType::Primitive(PType::I32, NonNullable));

        let parent_struct = StructArray::try_new(
            FieldNames::from(["x"]),
            vec![empty_dict],
            0,
            Validity::NonNullable,
        )?
        .into_array();
        assert_arrays_eq!(
            parent_struct,
            StructArray::try_new(
                FieldNames::from(["x"]),
                vec![PrimitiveArray::empty::<i32>(NonNullable).into_array()],
                0,
                Validity::NonNullable,
            )?,
            &mut ctx
        );
        Ok(())
    }
}
