// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_utils::retained_size::RetainedSize;

use crate::DynLayout;
use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutId;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentSource;

/// Shared, erased handle to a layout tree node.
pub type LayoutRef = Arc<dyn DynLayout>;

/// Layout-specific data for a layout that has none.
#[derive(Clone, Debug)]
pub struct EmptyLayoutData;

impl Display for EmptyLayoutData {
    fn fmt(&self, _f: &mut Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

/// Layout-specific behavior for a typed [`Layout`].
///
/// Common fields are stored by [`Layout`]. Implementations own only their layout-specific data,
/// child typing, and reader construction. The wire format of a layout, its metadata included,
/// belongs to its [`LayoutPlugin`](crate::LayoutPlugin).
pub trait VTable: 'static + Clone + Send + Sync + Debug {
    /// Layout-specific data.
    ///
    /// Its [`Display`] implementation describes the data for people, and the verbose layout tree
    /// prints it as the node's `metadata`. A layout with nothing worth showing writes nothing.
    type LayoutData: 'static + Clone + Send + Sync + Debug + Display;

    /// Returns the globally unique layout ID.
    fn id(&self) -> LayoutId;

    /// Returns the number of logical child *slots* of this layout.
    ///
    /// Slots are fixed logical positions: a given child always occupies the same slot index
    /// regardless of which optional siblings are present. A slot may be absent (see
    /// [`slot_to_child`](VTable::slot_to_child)), in which case it has no corresponding serialized
    /// child. The default implementation reports one slot per serialized child, i.e. every slot is
    /// always present.
    fn nslots(layout: &Layout<Self>) -> usize {
        layout.nchildren()
    }

    /// Maps a logical `slot` to the index of its serialized (dense) child, or `None` if the slot
    /// is absent for this layout instance.
    ///
    /// Serialized children are stored densely (present-only), so an absent slot shifts the dense
    /// indices of the slots that follow it. This mapping centralizes that arithmetic; the default
    /// implementation is the identity, treating slot indices and dense child indices as equal.
    fn slot_to_child(layout: &Layout<Self>, slot: usize) -> Option<usize> {
        (slot < Self::nslots(layout)).then_some(slot)
    }

    /// Returns the expected dtype of the child in logical `slot`.
    fn child_dtype(layout: &Layout<Self>, slot: usize) -> VortexResult<DType>;

    /// Returns the relationship between the child in logical `slot` and its parent.
    fn child_type(layout: &Layout<Self>, slot: usize) -> LayoutChildType;

    /// Construct a reader for this layout.
    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef>;

    /// Construct a physical plan for this layout.
    ///
    /// The root operator should be built immediately and its children planned lazily, on first
    /// access, so that planning a layout tree reads and plans only what is used.
    ///
    /// The default implementation returns an error: the layout has no physical plan.
    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        vortex_bail!(
            "No physical plan implementation for layout '{}'",
            layout.vtable().id()
        )
    }

    /// Returns `true` if this layout is indivisible: its readers never register natural split
    /// boundaries strictly inside their row range (see [`crate::LayoutReader::register_splits`]).
    ///
    /// Indivisible layouts — like flat, whose readers only ever push the end of the requested
    /// range — let parent layouts skip materializing the child entirely during split collection.
    fn is_indivisible(&self) -> bool {
        false
    }

    /// Visits heap-owned state in this layout's data.
    fn visit_retained<'a>(_data: &'a Self::LayoutData, _size: &mut RetainedSize<'a>) {}
}
