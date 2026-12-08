// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use vortex_array::EmptyMetadata;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_expr::get_item;
use vortex_expr::or;
use vortex_expr::root;
use vortex_mask::Mask;
use vortex_scan::execution::pipeline::Chain;
use vortex_scan::execution::pipeline::Compiler;
use vortex_scan::plan::Eval;
use vortex_scan::plan::EvalPlan;
use vortex_scan::plan::OptimizeMode;
use vortex_scan::plan::PackPlan;
use vortex_scan::plan::Plan;
use vortex_scan::plan::PlanId;
use vortex_scan::plan::PlanParts;
use vortex_scan::plan::PlanRef;
use vortex_scan::plan::PlanSlots;
use vortex_scan::plan::PlanVTable;
use vortex_scan::plan::ZonedPlan;
use vortex_scan::plan::is_zone_pruning;
use vortex_scan::plan::optimizer::PlanParentReduceRule;
use vortex_scan::plan::optimizer::PlanParentReduceRuleAdapter;
use vortex_scan::plan::optimizer::PlanParentRuleSet;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::layouts::zoned::ZoneMapSpec;

const DATA: usize = 0;

/// Data alongside the zone tables of a zoned layout with several zone maps, each with its own
/// zone length and aggregate functions.
///
/// Slot 0 is the data and slot `i + 1` the table of zone map `i`. A plan that reads the data is
/// optimized to the data alone. A statistics predicate over it is rewritten into one
/// [`Zoned`](vortex_scan::plan::Zoned) pruning plan for each zone map that stores a statistic the
/// predicate reads, and a row is pruned if any of them prunes it. Compiled unoptimized, it reads
/// its data and prunes nothing.
#[derive(Clone, Debug)]
pub struct ZoneMaps;

/// The zone maps of a [`ZoneMapsPlan`], in slot order.
#[derive(Clone, Debug)]
pub struct ZoneMapsData {
    zone_maps: Arc<[ZoneMapSpec]>,
}

/// A plan that pairs data with several zone tables.
pub type ZoneMapsPlan = Plan<ZoneMaps>;

impl ZoneMaps {
    /// Pairs a data slot and one slot for each of `zone_maps` with the description of each zone
    /// map.
    pub(crate) fn from_slots(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        zone_maps: Arc<[ZoneMapSpec]>,
    ) -> ZoneMapsPlan {
        PlanParts {
            vtable: ZoneMaps,
            dtype,
            row_count,
            slots,
            data: ZoneMapsData { zone_maps },
        }
        .into_typed()
    }
    /// Returns the zone map descriptions of `plan` in slot order.
    pub(crate) fn zone_maps(plan: &ZoneMapsPlan) -> &[ZoneMapSpec] {
        &plan.data().zone_maps
    }

    /// Returns the plan producing the zone table for zone map `idx` of `plan`.
    pub(crate) fn zone_table_plan(plan: &ZoneMapsPlan, idx: usize) -> VortexResult<PlanRef> {
        plan.slot_required(idx + 1)
    }
}

impl PlanVTable for ZoneMaps {
    type PlanData = ZoneMapsData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.zone_maps");
        *ID
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        None
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("ZoneMaps", 1 + data.zone_maps.len())?;
        let data = slots.required(DATA)?;
        if data.dtype() != plan.dtype() || data.row_count() != plan.row_count() {
            vortex_bail!("ZoneMaps data child shape does not match the plan output");
        }
        Ok(())
    }

    fn slot_name(_plan: &Plan<Self>, index: usize) -> Cow<'_, str> {
        match index {
            DATA => Cow::Borrowed("data"),
            _ => Cow::Owned(format!("zones_{}", index - 1)),
        }
    }

    /// A scan reads the data through this plan and never its zone tables. Pruning plans are
    /// derived from the filter over the lowered plan before this runs.
    fn reduce(plan: &Plan<Self>, _session: &VortexSession) -> VortexResult<Option<PlanRef>> {
        plan.slot_required(DATA).map(Some)
    }

    fn reduce_with_mode(
        plan: &Plan<Self>,
        mode: OptimizeMode,
        session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        match mode {
            OptimizeMode::FileStats => Ok(None),
            OptimizeMode::Scan | OptimizeMode::FilePruning => Self::reduce(plan, session),
        }
    }

    fn reduce_parent(
        plan: &Plan<Self>,
        parent: &PlanRef,
        slot: usize,
        session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        static RULES: PlanParentRuleSet =
            PlanParentRuleSet::new(&[&PlanParentReduceRuleAdapter::new(ExpressionZoneMapsRule {
                whole_column_only: false,
            })]);
        RULES.evaluate(&plan.clone().into_plan(), parent, slot, session)
    }

    fn reduce_parent_with_mode(
        plan: &Plan<Self>,
        parent: &PlanRef,
        slot: usize,
        mode: OptimizeMode,
        session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        match mode {
            OptimizeMode::FileStats => Ok(None),
            OptimizeMode::Scan => Self::reduce_parent(plan, parent, slot, session),
            OptimizeMode::FilePruning => {
                static COARSE_RULES: PlanParentRuleSet = PlanParentRuleSet::new(&[
                    &PlanParentReduceRuleAdapter::new(ExpressionZoneMapsRule {
                        whole_column_only: true,
                    }),
                ]);
                COARSE_RULES.evaluate(&plan.clone().into_plan(), parent, slot, session)
            }
        }
    }

    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        compiler.compile(&plan.slot_required(DATA)?, rows, mask)
    }
}

/// Rewrites a statistics predicate over a [`ZoneMapsPlan`] into the same predicate over a
/// [`Zoned`](vortex_scan::plan::Zoned) plan for each zone map, which the optimizer turns into
/// pruning plans. A row is pruned if any zone map prunes it.
///
/// A zone map that stores no statistic the predicate reads proves nothing, so it is left out and
/// its table is never read. If that leaves no zone map, the predicate stays as it is, as it does
/// over a zoned plan without zones.
#[derive(Debug)]
struct ExpressionZoneMapsRule {
    whole_column_only: bool,
}

impl PlanParentReduceRule<ZoneMaps> for ExpressionZoneMapsRule {
    type Parent = Eval;

    fn reduce_parent(
        &self,
        child: &ZoneMapsPlan,
        parent: &Plan<Eval>,
        _child_idx: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        if !is_zone_pruning(parent)? {
            return Ok(None);
        }
        let predicate = parent.expression();

        let mut pruning = Vec::new();
        for (idx, zone_map) in child.data().zone_maps.iter().enumerate() {
            if self.whole_column_only && (zone_map.zone_len() as u64) < child.row_count() {
                continue;
            }
            if !zone_map.stores_stat_of(child.dtype(), predicate)? {
                continue;
            }
            let zoned = ZonedPlan::from_slots(
                child.dtype().clone(),
                child.row_count(),
                [child.slots()[DATA].clone(), child.slots()[idx + 1].clone()]
                    .into_iter()
                    .collect(),
                u64::try_from(zone_map.zone_len())?,
                Arc::clone(zone_map.aggregate_fns()),
            );
            pruning.push(EvalPlan::try_new(predicate.clone(), zoned.into_plan())?.into_plan());
        }
        any_of(pruning, parent.dtype(), parent.row_count())
    }
}

/// A plan that is true on the rows where any of `plans` is, each a boolean plan of `dtype` over
/// `row_count` rows. Returns `None` if there are no plans.
fn any_of(mut plans: Vec<PlanRef>, dtype: &DType, row_count: u64) -> VortexResult<Option<PlanRef>> {
    if plans.len() <= 1 {
        return Ok(plans.pop());
    }
    let names: Vec<_> = (0..plans.len()).map(|idx| idx.to_string()).collect();
    let fields = StructFields::from_iter(names.iter().map(|name| (name.as_str(), dtype.clone())));
    let any = names
        .iter()
        .map(|name| get_item(name.as_str(), root()))
        .reduce(or)
        .vortex_expect("there are several plans")
        .bind(&DType::Struct(fields.clone(), Nullability::NonNullable))?;
    let pack = PackPlan::try_new(fields, Nullability::NonNullable, row_count, plans, None)?;
    Ok(Some(EvalPlan::try_new(any, pack.into_plan())?.into_plan()))
}
