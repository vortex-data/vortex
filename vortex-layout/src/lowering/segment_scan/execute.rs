// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reading and decoding one segment.

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::serde::SerializedArray;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_scan::execution::operator::Cx;
use vortex_scan::execution::operator::Input;
use vortex_scan::execution::operator::Operator;
use vortex_scan::execution::operator::Source;
use vortex_scan::execution::operator::SourceBlocked;
use vortex_scan::execution::operator::SourceReady;
use vortex_scan::execution::operator::Step;
use vortex_session::VortexSession;

use super::SegmentScanPlan;
use crate::arrays::shared::Shared;
use crate::segments::SegmentId;

/// Decodes the whole of a scan's segment.
pub(crate) fn decode(
    plan: &SegmentScanPlan,
    segment: BufferHandle,
    session: &VortexSession,
) -> VortexResult<ArrayRef> {
    let serialized = match &plan.data().array_tree {
        Some(tree) => SerializedArray::from_flatbuffer_and_segment(tree.clone(), segment)?,
        None => SerializedArray::try_from(segment)?,
    };
    let array = serialized.decode(
        plan.dtype(),
        usize::try_from(plan.row_count())?,
        &plan.data().array_ctx,
        session,
    )?;
    Ok(array)
}

/// Shares the children of a Variant's core storage, so that each is decoded at most once however
/// many `variant_get` calls read it.
///
/// Every extraction from an unshredded path decodes the metadata and the value of the storage.
/// Sharing keeps that lazy: a query that only reads shredded children never decodes them.
fn share_variant_storage(array: ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let ctx = &mut session.create_execution_ctx();
    let mut variant = array.execute::<VariantArray>(ctx)?;
    while variant.shredded().is_none() {
        let storage = variant
            .core_storage()
            .clone()
            .execute::<VariantArray>(ctx)?;
        if storage.core_storage().encoding_id() == variant.core_storage().encoding_id() {
            break;
        }
        variant = storage;
    }
    let core_storage = share_core_storage(variant.core_storage().clone())?;
    Ok(VariantArray::try_new(core_storage, variant.shredded().cloned())?.into_array())
}

fn share_core_storage(core_storage: ArrayRef) -> VortexResult<ArrayRef> {
    let slots = core_storage
        .slots()
        .iter()
        .map(|slot| {
            slot.as_ref()
                .map(|child| {
                    if child.dtype().is_variant() {
                        if child
                            .as_opt::<Variant>()
                            .is_some_and(|variant| variant.shredded().is_some())
                        {
                            Ok(child.clone())
                        } else {
                            share_core_storage(child.clone())
                        }
                    } else {
                        Ok(Shared::new(child.clone()).into_array())
                    }
                })
                .transpose()
        })
        .collect::<VortexResult<ArraySlots>>()?;
    // SAFETY: a shared array has the logical values of its source.
    unsafe { core_storage.with_slots(slots) }
}

/// Slices a whole decoded segment to `slice`, then keeps the rows `filter` selects.
fn select(
    array: ArrayRef,
    slice: Option<&Range<usize>>,
    filter: Option<&Mask>,
) -> VortexResult<ArrayRef> {
    let array = match slice {
        Some(slice) => array.slice(slice.clone())?,
        None => array,
    };
    match filter {
        Some(filter) => array.filter(filter.clone()),
        None => Ok(array),
    }
}

/// Reads one segment, decodes it, and emits its rows of `slice`, filtered by `filter`.
pub(crate) struct ScanSource {
    plan: SegmentScanPlan,
    slice: Option<Range<usize>>,
    filter: Option<Mask>,
    /// The segment to read, until it has been asked for.
    unread: Option<SegmentId>,
    /// The segment has been emitted.
    done: bool,
}

impl ScanSource {
    pub(crate) fn new(
        plan: SegmentScanPlan,
        slice: Option<Range<usize>>,
        filter: Option<Mask>,
    ) -> Self {
        Self {
            unread: Some(plan.data().segment_id),
            plan,
            slice,
            filter,
            done: false,
        }
    }
}

impl Source for ScanSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        if let Some(segment) = self.unread.take() {
            cx.request_read(segment);
            return Ok(SourceReady::Blocked(SourceBlocked::Io));
        }
        Ok(if self.done || cx.has_bytes() {
            SourceReady::Ready
        } else {
            SourceReady::Blocked(SourceBlocked::Io)
        })
    }
}

impl Operator for ScanSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        if self.done {
            return Ok(Step::End);
        }
        let (_, bytes) = cx
            .take_segment()
            .ok_or_else(|| vortex_err!("Segment scan ran without its bytes"))?;
        self.done = true;
        let array = decode(&self.plan, bytes, cx.session())?;
        let array = select(array, self.slice.as_ref(), self.filter.as_ref())?;
        let array = if array.dtype().is_variant() && !array.is_empty() {
            share_variant_storage(array, cx.session())?
        } else {
            array
        };
        Ok(Step::Final(array))
    }
}
