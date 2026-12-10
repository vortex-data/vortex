// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod plugin;
mod reader;
pub mod writer;

use std::sync::Arc;

pub use plugin::DictLayoutMetadata;
use reader::DictReader;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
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
use crate::plan::physical::LazyPlanRef;
use crate::plan::physical::PlanRef;
use crate::plan::physical::PlanSlots;
use crate::plan::physical::SharePlan;
use crate::plan::physical::TakePlan;
use crate::segments::SegmentSource;

/// Dictionary layout vtable.
#[derive(Clone, Debug)]
pub struct Dict;

/// Backwards-compatible name for the dictionary layout plugin.
pub use Dict as DictLayoutEncoding;

/// Dictionary-layout-specific data.
#[derive(Clone, Debug)]
pub struct DictData {
    codes_dtype: DType,
    all_values_referenced: bool,
}

impl std::fmt::Display for DictData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "codes: {}, all_values_referenced: {}",
            self.codes_dtype, self.all_values_referenced
        )
    }
}

/// A dictionary values child paired with a codes child.
pub type DictLayout = Layout<Dict>;

impl VTable for Dict {
    type LayoutData = DictData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.dict");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            1 => Ok(layout.codes_dtype.clone()),
            _ => vortex_bail!("Dict child index out of bounds: {idx}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Auxiliary("values".into()),
            1 => LayoutChildType::Transparent("codes".into()),
            _ => vortex_panic!("Dict child index out of bounds: {idx}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(DictReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )?))
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        // Dict serialization stores values before codes; the plan order is deliberately codes,
        // values because that is the optimizer-facing logical shape.
        let raw = layout.to_layout();
        let codes = {
            let layout = Arc::clone(&raw);
            LazyPlanRef::lazy(move || {
                layout
                    .slot(1)?
                    .ok_or_else(|| vortex_err!("Dict layout codes slot is absent"))?
                    .new_plan()
            })
        };
        let values = {
            let layout = Arc::clone(&raw);
            LazyPlanRef::lazy(move || {
                let child = layout
                    .slot(0)?
                    .ok_or_else(|| vortex_err!("Dict layout values slot is absent"))?
                    .new_plan()?;
                // The values sit under a share, so the filter evaluating a predicate over them and
                // the projection taking from them decode them once between them. Struct values stay
                // bare: field selections must push through their pack to avoid reading unused
                // fields.
                Ok(if !child.dtype().is_struct() {
                    SharePlan::new(child).into_plan()
                } else {
                    child
                })
            })
        };
        // SAFETY: Dict layout construction validates its values and codes slots. The plan reorders
        // those slots to [codes, values], with non-struct values under a share that keeps their
        // dtype and row count, preserving the derived output dtype and row domain.
        let plan = unsafe {
            TakePlan::from_slots_unchecked(
                layout.dtype().clone(),
                layout.row_count(),
                PlanSlots::from_iter([Some(codes), Some(values)]),
            )
        };
        Ok(plan.into_plan())
    }
}

impl Layout<Dict> {
    #[cfg(test)]
    pub(crate) fn new(values: LayoutRef, codes: LayoutRef) -> Self {
        Self::new_with_all_values_referenced(values, codes, false)
    }

    /// A dictionary layout whose writer records whether every value is referenced by a present,
    /// defined row, so that readers may use the values without the codes.
    pub(crate) fn new_with_all_values_referenced(
        values: LayoutRef,
        codes: LayoutRef,
        all_values_referenced: bool,
    ) -> Self {
        let dtype = values.dtype().clone();
        let row_count = codes.row_count();
        let codes_dtype = codes.dtype().clone();
        LayoutParts::new(
            Dict,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![values, codes]),
            DictData {
                codes_dtype,
                all_values_referenced,
            },
        )
        .into_typed()
    }

    /// Returns whether every dictionary value is known to be referenced.
    pub fn has_all_values_referenced(&self) -> bool {
        self.all_values_referenced
    }
}
