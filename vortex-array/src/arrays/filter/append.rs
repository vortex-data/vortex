// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::MaskValues;

use crate::ArrayRef;
use crate::ArrayView;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Filter;
use crate::arrays::Primitive;
use crate::arrays::VarBinView;
use crate::arrays::filter::FilterArraySlotsExt;
use crate::arrays::varbinview::VarBinViewArrayExt;
use crate::block::FilterSink;
use crate::block::FusedChain;
use crate::builders::ArrayBuilder;
use crate::builders::PrimitiveBuilder;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::dtype::NativePType;
use crate::match_each_native_ptype;
use crate::matcher::Matcher;

/// Stop before filtering a decoded primitive would allocate a temporary values buffer.
struct FilteredPrimitive;

impl Matcher for FilteredPrimitive {
    type Match<'a> = (ArrayView<'a, Primitive>, &'a MaskValues);

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        let filter = array.as_opt::<Filter>()?;
        let values = filter.child().as_opt::<Primitive>()?;
        values.buffer_handle().as_host_opt()?;
        Some((values, filter.data().filter_mask().values()?))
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

    if let Some(values) = array.child().as_opt::<VarBinView>()
        && let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>()
    {
        let selection = array
            .filter_mask()
            .values()
            .vortex_expect("empty and unfiltered masks are handled above");

        let validity = values
            .varbinview_validity()
            .filter(array.filter_mask())?
            .execute_mask(array.len(), ctx)?;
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

    // Execute the filter, not just its child, so encoded children such as RunEnd
    // can still apply their own filter kernels before decoding. A fused chain that decodes the
    // child is handed to the builder, which runs the filter as the chain's last stage straight
    // into its own buffer.
    if let DType::Primitive(ptype, _) = array.dtype() {
        match_each_native_ptype!(*ptype, |T| {
            if let Some(builder) = builder.as_any_mut().downcast_mut::<PrimitiveBuilder<T>>() {
                return append_primitive_filter(array, builder, ctx);
            }
        });
    }

    let canonical = array
        .array()
        .clone()
        .execute::<Canonical>(ctx)?
        .into_array();
    canonical.append_to_builder(builder, ctx)
}

/// Append a filter over primitives to `builder` without a temporary values buffer: a decoded
/// child is gathered from, and a fused chain decoding one is filtered block by block into the
/// builder.
fn append_primitive_filter<T: NativePType>(
    array: ArrayView<'_, Filter>,
    builder: &mut PrimitiveBuilder<T>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let mut sink = BuilderSink(builder);
    let Some(result) = array
        .array()
        .clone()
        .execute_until_or_sink::<FilteredPrimitive>(&mut sink, ctx)?
    else {
        return Ok(());
    };
    let builder = sink.0;
    let Some((values, selection)) = result.as_opt::<FilteredPrimitive>() else {
        return result.append_to_builder(builder, ctx);
    };
    let validity = result.validity()?.execute_mask(result.len(), ctx)?;
    builder.append_filtered(values.as_slice::<T>(), selection, &validity);
    Ok(())
}

/// Runs a fused chain under the filter being appended, with the filter as its last stage, into
/// the builder's values.
struct BuilderSink<'a, T>(&'a mut PrimitiveBuilder<T>);

impl<T: NativePType> FilterSink for BuilderSink<'_, T> {
    fn sink(
        &mut self,
        chain: FusedChain,
        mask: &MaskValues,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        self.0
            .append_with(|values| chain.drive_filtered_into(mask, values))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::VortexSessionExecute;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::varbinview::BinaryView;
    use crate::arrays::varbinview::VarBinViewArrayExt;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::builders::PrimitiveBuilder;
    use crate::builders::VarBinViewBuilder;
    use crate::dtype::DType;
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
}
