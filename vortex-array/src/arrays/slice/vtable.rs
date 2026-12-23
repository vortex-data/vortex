// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::AnyCanonical;
use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayParts;
use crate::ArrayRef;
use crate::CanonicalView;
use crate::EqMode;
use crate::array::Array;
use crate::array::ArrayId;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::array::VTable;
use crate::array::ValidityVTable;
use crate::array::with_empty_buffers;
use crate::arrays::slice::SliceArraySlotsExt;
use crate::arrays::slice::SliceReduce;
use crate::arrays::slice::array::SliceData;
use crate::arrays::slice::array::SliceSlots;
use crate::arrays::slice::short_circuit;
use crate::buffer::BufferHandle;
use crate::builders::ArrayBuilder;
use crate::dtype::DType;
use crate::executor::ExecutionCtx;
use crate::executor::ExecutionResult;
use crate::matcher::Matcher;
use crate::optimizer::ArrayOptimizer;
use crate::require_child;
use crate::scalar::Scalar;
use crate::validity::Validity;

/// A [`Slice`]-encoded Vortex array.
pub type SliceArray = Array<Slice>;

#[derive(Clone, Debug)]
pub struct Slice;

impl ArrayHash for SliceData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.range.start.hash(state);
        self.range.end.hash(state);
    }
}

impl ArrayEq for SliceData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.range == other.range
    }
}

impl VTable for Slice {
    type TypedArrayData = SliceData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.slice");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            slots[SliceSlots::CHILD].is_some(),
            "SliceArray child slot must be present"
        );
        let child = slots[SliceSlots::CHILD]
            .as_ref()
            .vortex_expect("validated child slot");
        vortex_ensure_eq!(
            child.dtype(),
            dtype,
            "SliceArray dtype does not match outer dtype",
        );
        vortex_ensure_eq!(
            data.len(),
            len,
            "SliceArray length does not match outer length",
        );
        vortex_ensure!(
            data.range.end <= child.len(),
            "SliceArray range {:?} exceeds child length {}",
            data.range,
            child.len()
        );
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, _idx: usize) -> BufferHandle {
        vortex_panic!("SliceArray has no buffers")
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
        SliceSlots::NAMES[idx].to_string()
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        // Execute the slice, not the whole array to canonical, so that a child that can take the
        // slice itself, such as a chunked or compressed array, appends what is left directly.
        let sliced = array.array().clone().execute_until::<NotSlice>(ctx)?;
        sliced.append_to_builder(builder, ctx)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(array, array.child(), SliceSlots::CHILD => AnyCanonical);

        let child = array
            .child()
            .as_opt::<AnyCanonical>()
            .vortex_expect("require_child! executed the child to canonical");
        slice_canonical(child, array.range.clone())?
            .optimize_ctx(ctx)
            .map(ExecutionResult::done)
    }
}

/// Matches every array but a [`Slice`]: where executing a slice stops once it is taken.
struct NotSlice;

impl Matcher for NotSlice {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (!array.is::<Slice>()).then_some(array)
    }
}

/// Slices a canonical array with its own [`SliceReduce`] implementation.
///
/// Calling it directly, rather than through the registered [`SliceReduceAdaptor`] parent rules,
/// lets a `Slice` execute in a session that registers none of those rules.
///
/// [`SliceReduceAdaptor`]: crate::arrays::slice::SliceReduceAdaptor
fn slice_canonical(child: CanonicalView<'_>, range: Range<usize>) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        range.start <= range.end,
        "SliceArray range start {} > end {}",
        range.start,
        range.end
    );
    match child {
        CanonicalView::Null(a) => slice_reduce(a, range),
        CanonicalView::Bool(a) => slice_reduce(a, range),
        CanonicalView::Primitive(a) => slice_reduce(a, range),
        CanonicalView::Decimal(a) => slice_reduce(a, range),
        CanonicalView::VarBinView(a) => slice_reduce(a, range),
        CanonicalView::FixedSizeBinary(a) => slice_reduce(a, range),
        CanonicalView::List(a) => slice_reduce(a, range),
        CanonicalView::Map(a) => slice_reduce(a, range),
        CanonicalView::FixedSizeList(a) => slice_reduce(a, range),
        CanonicalView::Struct(a) => slice_reduce(a, range),
        CanonicalView::Union(a) => slice_reduce(a, range),
        CanonicalView::Extension(a) => slice_reduce(a, range),
        CanonicalView::Variant(a) => slice_reduce(a, range),
    }
}

fn slice_reduce<V: SliceReduce>(
    array: ArrayView<'_, V>,
    range: Range<usize>,
) -> VortexResult<ArrayRef> {
    if let Some(result) = short_circuit(array, &range) {
        return Ok(result);
    }
    let sliced = <V as SliceReduce>::slice(array, range)?;
    Ok(sliced.vortex_expect("canonical arrays slice without reading buffers"))
}

impl OperationsVTable<Slice> for Slice {
    type ProbeState = ();

    fn probe_is_valid(
        state: &mut ProbeState<'_, Slice>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let index = state.array().range.start + index;
        let slot = SliceSlots::CHILD;
        state
            .slot(slot)?
            .ok_or_else(|| vortex_err!("Slice slot {slot} is missing"))?
            .execute_is_valid(index, ctx)
    }

    fn probe_scalar(
        state: &mut ProbeState<'_, Slice>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let child_index = state.array().range.start + index;
        state
            .slot(SliceSlots::CHILD)?
            .ok_or_else(|| vortex_err!("Slice child slot is missing"))?
            .execute_scalar(child_index, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, Slice>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl ValidityVTable<Slice> for Slice {
    fn validity(array: ArrayView<'_, Slice>) -> VortexResult<Validity> {
        array.child().validity()?.slice(array.range.clone())
    }
}

pub struct SliceMetadata(pub(super) Range<usize>);

impl Debug for SliceMetadata {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}..{}", self.0.start, self.0.end)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::ExecutionConfig;
    use crate::IntoArray;
    use crate::RecursiveCanonical;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::DictArray;
    use crate::arrays::ListArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::SliceArray;
    use crate::arrays::VarBinViewArray;
    use crate::assert_arrays_eq;
    use crate::builders::builder_with_capacity_in;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_slice_slice() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Slice(1..4, Slice(2..8, base)) combines to Slice(3..6, base)
        let arr = PrimitiveArray::from_iter(0i32..10).into_array();
        let inner_slice = SliceArray::new(arr, 2..8).into_array();
        let slice = inner_slice.slice(1..4)?;

        assert_arrays_eq!(slice, PrimitiveArray::from_iter([3i32, 4, 5]), &mut ctx);

        Ok(())
    }

    /// Slice rules are optional optimizations, so a `Slice` of a canonical array must execute
    /// even when the session registers none of them. Canonicalizing a `List` slices its offsets,
    /// which once looped until the iteration limit (fuzzer crash #12223).
    #[test]
    fn execute_slice_without_slice_rules() -> VortexResult<()> {
        let session = VortexSession::empty()
            .with_some(KernelSession::empty())
            .with_some(ExecutionConfig {
                max_iterations: 1 << 16,
            });
        let mut ctx = session.create_execution_ctx();
        let list = ListArray::try_new(
            ConstantArray::new("", 3).into_array(),
            buffer![0u8, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let canonical = list.execute::<RecursiveCanonical>(&mut ctx)?.0.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let expected = ListArray::try_new(
            VarBinViewArray::from_iter_str(["", "", ""]).into_array(),
            buffer![0u8, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert_arrays_eq!(canonical, expected, &mut ctx);
        Ok(())
    }

    /// Rows `0..8` as two chunks of nullable integers.
    fn chunked() -> VortexResult<ArrayRef> {
        let chunks = vec![
            PrimitiveArray::from_option_iter([Some(0i32), None, Some(2)]).into_array(),
            PrimitiveArray::from_option_iter([Some(3i32), Some(4), None, Some(6), Some(7)])
                .into_array(),
        ];
        let dtype = chunks[0].dtype().clone();
        Ok(ChunkedArray::try_new(chunks, dtype)?.into_array())
    }

    /// The same rows as a dictionary.
    fn dictionary() -> VortexResult<ArrayRef> {
        let values = PrimitiveArray::from_option_iter([
            Some(0i32),
            Some(2),
            Some(3),
            Some(4),
            Some(6),
            Some(7),
            None,
        ]);
        let codes = buffer![0u8, 6, 1, 2, 3, 6, 4, 5].into_array();
        Ok(DictArray::try_new(codes, values.into_array())?.into_array())
    }

    /// A slice appended to a builder that already holds rows gives the rows of the slice,
    /// whether its child takes the slice itself or is canonicalized first.
    #[rstest]
    #[case::chunked_across_chunks(chunked(), 1..7)]
    #[case::chunked_within_a_chunk(chunked(), 4..7)]
    #[case::dictionary(dictionary(), 1..7)]
    fn slice_appends_its_rows_to_a_builder(
        #[case] child: VortexResult<ArrayRef>,
        #[case] range: Range<usize>,
        #[values(true, false)] slice_kernels: bool,
    ) -> VortexResult<()> {
        let session = if slice_kernels {
            VortexSession::empty()
        } else {
            VortexSession::empty().with_some(KernelSession::empty())
        };
        let mut ctx = session.create_execution_ctx();
        let rows = [
            Some(0i32),
            None,
            Some(2),
            Some(3),
            Some(4),
            None,
            Some(6),
            Some(7),
        ];
        let sliced = SliceArray::new(child?, range.clone()).into_array();

        let mut builder =
            builder_with_capacity_in(sliced.dtype(), range.len() + 1, ctx.allocator());
        builder.append_scalar(&Scalar::from(Some(-1i32)))?;
        sliced.append_to_builder(builder.as_mut(), &mut ctx)?;

        let expected = std::iter::once(Some(-1i32)).chain(rows[range].iter().copied());
        assert_arrays_eq!(
            builder.finish(),
            PrimitiveArray::from_option_iter(expected),
            &mut ctx
        );
        Ok(())
    }
}
