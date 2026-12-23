// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! An experimental structural layout for list-typed columns.

mod element_index;
mod expr;
mod plugin;
mod reader;
pub mod writer;

use std::sync::Arc;

pub use element_index::ListElementIndex;
pub use element_index::ListElementIndexBuilder;
pub(crate) use element_index::ListElementIndexMetadata;
pub use plugin::ListLayoutMetadata;
use reader::ListReader;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::lowering::slots_from_layout;
use crate::plan::physical::ListPackPlan;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentSource;

/// Child index of the elements layout.
pub const ELEMENTS_CHILD_INDEX: usize = 0;
/// Child index of the offsets layout.
pub const OFFSETS_CHILD_INDEX: usize = 1;
/// Child index of the validity layout, present exactly when the list dtype is nullable.
pub const VALIDITY_CHILD_INDEX: usize = 2;
/// Number of children for a non-nullable list.
pub const NUM_CHILDREN_NON_NULLABLE: usize = 2;

/// List layout vtable.
#[derive(Clone, Debug)]
pub struct List;

/// Backwards-compatible name for the list layout plugin.
pub use List as ListLayoutEncoding;

/// List-layout-specific data.
#[derive(Clone, Debug)]
pub struct ListData {
    offsets_ptype: PType,
    /// Which element rows hold which lists.
    index: ListElementIndex,
}

impl std::fmt::Display for ListData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "offsets: {}, index: {} entries",
            self.offsets_ptype,
            self.index.list_rows().len()
        )
    }
}

/// A list layout shredded into elements, offsets, and optional validity children.
pub type ListLayout = Layout<List>;

impl VTable for List {
    type LayoutData = ListData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.list");
        *ID
    }

    fn nslots(_layout: &Layout<Self>) -> usize {
        // Elements, offsets, and an always-slotted (optionally present) validity child.
        VALIDITY_CHILD_INDEX + 1
    }

    fn slot_to_child(layout: &Layout<Self>, slot: usize) -> Option<usize> {
        match slot {
            ELEMENTS_CHILD_INDEX | OFFSETS_CHILD_INDEX => Some(slot),
            VALIDITY_CHILD_INDEX => layout.dtype().is_nullable().then_some(VALIDITY_CHILD_INDEX),
            _ => None,
        }
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            ELEMENTS_CHILD_INDEX => layout
                .dtype()
                .as_list_element_opt()
                .map(|dtype| dtype.as_ref().clone())
                .ok_or_else(|| vortex_err!("ListLayout requires a List dtype")),
            OFFSETS_CHILD_INDEX => Ok(DType::Primitive(
                layout.offsets_ptype,
                Nullability::NonNullable,
            )),
            VALIDITY_CHILD_INDEX if layout.dtype().is_nullable() => {
                Ok(DType::Bool(Nullability::NonNullable))
            }
            _ => vortex_bail!("Invalid child index {idx} for ListLayout"),
        }
    }

    fn child_type(layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            ELEMENTS_CHILD_INDEX => LayoutChildType::Auxiliary("elements".into()),
            OFFSETS_CHILD_INDEX => LayoutChildType::Auxiliary("offsets".into()),
            VALIDITY_CHILD_INDEX if layout.dtype().is_nullable() => {
                LayoutChildType::Auxiliary("validity".into())
            }
            _ => vortex_panic!("Invalid child index {idx} for ListLayout"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(ListReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
            ctx,
        )?))
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        // SAFETY: List layout construction validates its element, offsets, and optional validity
        // child shapes. Its slots are `[elements, offsets, validity]`, which are the ListPack
        // slots.
        let plan = unsafe {
            ListPackPlan::from_slots_unchecked(
                layout.dtype().clone(),
                layout.row_count(),
                slots_from_layout(&layout.to_layout()),
            )
        };
        Ok(plan.into_plan())
    }
}

impl Layout<List> {
    /// Construct a list layout from its children and the index that maps its lists to their
    /// elements, which must span the lists and lie within the elements.
    pub fn try_new(
        dtype: DType,
        elements: LayoutRef,
        offsets: LayoutRef,
        validity: Option<LayoutRef>,
        index: ListElementIndex,
    ) -> VortexResult<Self> {
        let element_dtype = dtype
            .as_list_element_opt()
            .ok_or_else(|| vortex_err!("ListLayout requires a List dtype, got {dtype}"))?;
        vortex_ensure_eq!(
            elements.dtype(),
            element_dtype.as_ref(),
            "List elements must have the element type of the list"
        );
        vortex_ensure!(
            matches!(
                offsets.dtype(),
                DType::Primitive(ptype, Nullability::NonNullable) if ptype.is_int()
            ),
            "List offsets must be non-nullable integers, got {}",
            offsets.dtype()
        );
        if let Some(validity) = &validity {
            vortex_ensure_eq!(
                validity.dtype(),
                &DType::Bool(Nullability::NonNullable),
                "List validity must be non-nullable booleans"
            );
        }
        // A list of no rows still holds the offset that its first list would start at.
        let row_count = offsets
            .row_count()
            .checked_sub(1)
            .ok_or_else(|| vortex_err!("List offsets must have one more row than the list"))?;
        if let Some(validity) = &validity {
            vortex_ensure_eq!(
                validity.row_count(),
                row_count,
                "List validity row count does not match parent"
            );
        }
        Self::validate_index(&index, row_count, elements.row_count())?;
        let offsets_ptype = offsets.dtype().as_ptype();
        let mut children = vec![elements, offsets];
        children.extend(validity);
        Self::validate_children(&dtype, children.len())?;
        Ok(LayoutParts::new(
            List,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(children),
            ListData {
                offsets_ptype,
                index,
            },
        )
        .into_typed())
    }

    /// Checks that `index` spans `list_count` lists and lies within `element_count` elements.
    fn validate_index(
        index: &ListElementIndex,
        list_count: u64,
        element_count: u64,
    ) -> VortexResult<()> {
        // The last entry is for the list count and for the element row the last list ends at.
        let spanned = index.list_rows().last().copied().unwrap_or_default();
        vortex_ensure_eq!(
            spanned,
            list_count,
            "List element index spans {spanned} lists of {list_count}"
        );
        let last = index.element_rows().last().copied().unwrap_or_default();
        vortex_ensure!(
            last <= element_count,
            "List element index maps to element row {last} of {element_count}"
        );
        Ok(())
    }

    /// Returns the elements child.
    pub fn elements(&self) -> VortexResult<LayoutRef> {
        self.slot(ELEMENTS_CHILD_INDEX)?
            .ok_or_else(|| vortex_err!("ListLayout elements slot is absent"))
    }

    /// Returns the offsets child.
    pub fn offsets(&self) -> VortexResult<LayoutRef> {
        self.slot(OFFSETS_CHILD_INDEX)?
            .ok_or_else(|| vortex_err!("ListLayout offsets slot is absent"))
    }

    /// Returns the optional validity child.
    pub fn validity(&self) -> VortexResult<Option<LayoutRef>> {
        self.slot(VALIDITY_CHILD_INDEX)
    }

    /// Returns the integer ptype used by offsets.
    pub fn offsets_ptype(&self) -> PType {
        self.offsets_ptype
    }

    /// Returns the index that maps the lists to the element rows that hold them.
    pub fn element_index(&self) -> &ListElementIndex {
        &self.index
    }

    /// Returns the list element dtype.
    pub fn elements_dtype(&self) -> &DType {
        self.dtype()
            .as_list_element_opt()
            .vortex_expect("ListLayout dtype must be a List")
    }

    /// The number of children the wire contract defines for a list of `dtype`.
    fn required_children(dtype: &DType) -> usize {
        NUM_CHILDREN_NON_NULLABLE + usize::from(dtype.is_nullable())
    }

    /// The writer emits exactly the children the wire contract defines.
    fn validate_children(dtype: &DType, nchildren: usize) -> VortexResult<()> {
        vortex_ensure_eq!(nchildren, Self::required_children(dtype));
        Ok(())
    }
}
