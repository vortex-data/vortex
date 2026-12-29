// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

use crate::arrays::shared::Shared;
use crate::execution::operators::OnceSource;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::WholeSource;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Compiler;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;

/// Produces its child's whole value once per split, as a
/// [`SharedArray`](crate::arrays::shared::SharedArray) that the split's later scans reuse.
///
/// Dictionary values sit under a share. An expression the optimizer pushes onto the values stays
/// above it, so the expression runs over values canonicalized once, and the projection reading the
/// same dictionary finds them already canonical, rather than each evaluating over the encoded
/// values.
#[derive(Clone, Debug)]
pub struct Share;

/// Operator-specific data for a [`Share`] plan.
#[derive(Clone, Debug, Default)]
pub struct ShareData;

/// A plan that shares its child's value between executions.
pub type SharePlan = Plan<Share>;

impl SharePlan {
    /// Creates a share of `child`.
    pub fn new(child: PlanRef) -> Self {
        PlanParts {
            vtable: Share,
            dtype: child.dtype().clone(),
            row_count: child.row_count(),
            slots: [child].into(),
            data: ShareData,
        }
        .into_typed()
    }

    /// Returns the shared plan.
    pub fn child_plan(&self) -> VortexResult<PlanRef> {
        self.slot_required(0)
    }
}

impl PlanVTable for Share {
    type PlanData = ShareData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.share");
        *ID
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        Some(EmptyMetadata)
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        _data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("Share", 1)?;
        let child = slots.required(0)?;
        if child.dtype() != plan.dtype() || child.row_count() != plan.row_count() {
            vortex_bail!("Share child does not match the share's dtype and row count");
        }
        Ok(())
    }

    fn slot_name(_plan: &Plan<Self>, index: usize) -> Cow<'_, str> {
        if index == 0 {
            Cow::Borrowed("child")
        } else {
            Cow::Owned(format!("slot[{index}]"))
        }
    }

    /// A share whose value an earlier scan of the split produced emits the selected rows of it;
    /// otherwise it collects its child whole, keeps it for the split, and emits the selected
    /// rows.
    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        if mask.all_false() {
            return Ok(None);
        }
        let cache = compiler.values().clone();
        let shared = plan.clone().into_plan();
        if let Some(value) = cache.get(&shared) {
            let output = if compiler.is_discovering_segments() {
                value
            } else {
                selected_rows(&value, &rows, mask)?
            };
            return Ok(Some(Chain::new(OnceSource::new(output))));
        }
        let child = plan.child_plan()?;
        let len = usize::try_from(plan.row_count())?;
        let Some(chain) = compiler.compile(&child, 0..plan.row_count(), &Mask::new_true(len))?
        else {
            return Ok(None);
        };
        let mask = mask.clone();
        let source = WholeSource::new(plan.dtype().clone(), move |whole, cx| {
            let whole = whole.optimize_ctx(cx.session())?;
            let value = cache.insert(&shared, Shared::new(whole).into_array());
            selected_rows(&value, &rows, &mask)
        });
        Ok(Some(compiler.join_with(vec![chain], |_| UNBOUNDED, source)))
    }
}

/// The rows of `rows` that `mask` selects, from a whole shared value.
pub(crate) fn selected_rows(
    value: &ArrayRef,
    rows: &Range<u64>,
    mask: &Mask,
) -> VortexResult<ArrayRef> {
    let slice = usize::try_from(rows.start)?..usize::try_from(rows.end)?;
    selected_slice_rows(value, &slice, mask)
}

/// The rows of `slice` that `mask` selects from `value`.
pub(crate) fn selected_slice_rows(
    value: &ArrayRef,
    slice: &Range<usize>,
    mask: &Mask,
) -> VortexResult<ArrayRef> {
    let array = if slice.start == 0 && slice.end == value.len() {
        value.clone()
    } else {
        value.slice(slice.clone())?
    };
    if mask.all_true() {
        return Ok(array);
    }
    array.filter(mask.clone())
}
