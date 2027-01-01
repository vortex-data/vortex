// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use parking_lot::RwLock;
use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::get_item;
use vortex_expr::lit;
use vortex_expr::or;
use vortex_expr::root;
use vortex_expr::stats::stat_fn::StatFn;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::execution::operators::OnceSource;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::WholeSource;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Compiler;
use crate::execution::zone_map::ZoneMap;
use crate::execution::zone_map::ZoneMapSpec;
use crate::plan::Eval;
use crate::plan::EvalPlan;
use crate::plan::PackPlan;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::optimizer::PlanReduceRule;

const DATA: usize = 0;

#[derive(Clone, Debug)]
struct ZonedPruningState {
    expression: BoundExpression,
    /// The dtype of the column the zones summarise, which the expression is bound to.
    column_dtype: DType,
    /// Which zones the expression proves can be pruned, shared by every execution of this plan.
    pruned_zones: Arc<PrunedZones>,
}

/// Which zones a pruning expression proves can be pruned, shared by every execution of a plan.
///
/// The expression is bound to the fields of the zone table when the plan is built, so nothing is
/// bound again here. The zone table is read once and kept. An expression with dynamic comparisons,
/// such as a top-N bound an engine tightens during the scan, is proven again over the kept zones
/// whenever one of them changes, as the default scan's zoned reader does.
pub(crate) struct PrunedZones {
    /// The pruning expression with its statistics bound to the fields of the zone table.
    lowered: BoundExpression,
    updates: Option<DynamicExprUpdates>,
    /// The zones, and the pruned zones as of an update version.
    state: RwLock<Option<(ZoneMap, u64, Mask)>>,
}

impl PrunedZones {
    fn new(lowered: BoundExpression) -> Self {
        Self {
            updates: DynamicExprUpdates::new(&lowered),
            lowered,
            state: RwLock::new(None),
        }
    }

    fn version(&self) -> u64 {
        self.updates.as_ref().map_or(0, DynamicExprUpdates::version)
    }

    /// The pruned zones, proven again if a dynamic comparison changed, or `None` before any
    /// execution read the zones.
    pub(crate) fn get(&self, session: &VortexSession) -> VortexResult<Option<Mask>> {
        let version = self.version();
        {
            let state = self.state.read();
            match &*state {
                None => return Ok(None),
                Some((_, proven, pruned)) if *proven >= version => return Ok(Some(pruned.clone())),
                Some(_) => {}
            }
        }
        let mut state = self.state.write();
        let Some((zones, proven, pruned)) = state.as_mut() else {
            return Ok(None);
        };
        if *proven < version {
            *pruned = zones.prune_lowered(&self.lowered, session)?;
            *proven = version;
        }
        Ok(Some(pruned.clone()))
    }

    /// Proves the expression over `zones` and keeps them, unless another execution did first.
    pub(crate) fn init(&self, zones: ZoneMap, session: &VortexSession) -> VortexResult<Mask> {
        let version = self.version();
        let pruned = zones.prune_lowered(&self.lowered, session)?;
        let mut state = self.state.write();
        if state.is_none() {
            *state = Some((zones, version, pruned.clone()));
        }
        Ok(pruned)
    }
}

impl fmt::Debug for PrunedZones {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrunedZones")
            .field("dynamic", &self.updates.is_some())
            .field("read", &self.state.read().is_some())
            .finish()
    }
}

/// Zoned-plan-specific data.
#[derive(Clone, Debug)]
pub struct ZonedData {
    /// The zone maps in slot order: the table of zone map `i` is slot `i + 1`. A pruning plan has
    /// one.
    zone_maps: Arc<[ZoneMapSpec]>,
    pruning: Option<ZonedPruningState>,
}

/// Reads data alongside the zone statistics summarising it.
///
/// The table of each of its zone maps stores aggregate states supplied by the source adapter, for
/// zones of its own length. An expression containing abstract statistic functions rewrites it into
/// one pruning plan for each zone map that stores a statistic the expression reads. A pruning plan
/// has no data slot and retains only that zone map. A plan that reads the data is optimized to
/// its data child alone. Its slots are `[data, zones...]`, one for each zone map.
#[derive(Clone, Debug)]
pub struct Zoned;

/// A plan that pairs data with its zone statistics or represents a zone-backed pruning proof.
pub type ZonedPlan = Plan<Zoned>;

impl ZonedPlan {
    /// Pairs a data slot and one statistics slot for each of `zone_maps` with the description of
    /// each zone map.
    ///
    /// Fails unless `slots` holds the data slot followed by exactly one slot for each zone map.
    pub fn from_slots(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        zone_maps: Arc<[ZoneMapSpec]>,
    ) -> VortexResult<Self> {
        slots.check_len("Zoned", 1 + zone_maps.len())?;
        vortex_ensure!(
            slots.iter().all(Option::is_some),
            "Zoned plan needs its data child and every zones child"
        );
        Ok(Self::with_zone_maps(dtype, row_count, slots, zone_maps))
    }

    fn with_zone_maps(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        zone_maps: Arc<[ZoneMapSpec]>,
    ) -> Self {
        PlanParts {
            vtable: Zoned,
            dtype,
            row_count,
            slots,
            data: ZonedData {
                zone_maps,
                pruning: None,
            },
        }
        .into_typed()
    }

    /// Creates a zoned plan over `data` summarised by `zones` of `zone_len` rows each, whose
    /// fields hold the results of `aggregate_fns`.
    pub fn new(
        data: PlanRef,
        zones: PlanRef,
        zone_len: usize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> Self {
        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        let zone_map = ZoneMapSpec::new(&dtype, zone_len, aggregate_fns);
        Self::with_zone_maps(dtype, row_count, [data, zones].into(), [zone_map].into())
    }

    /// Returns the zone maps in slot order. A pruning plan has one.
    pub fn zone_maps(&self) -> &[ZoneMapSpec] {
        &self.data().zone_maps
    }

    /// Returns the dtype of the column the zones summarise, when this is a pruning plan.
    pub fn pruning_column_dtype(&self) -> Option<&DType> {
        self.data()
            .pruning
            .as_ref()
            .map(|state| &state.column_dtype)
    }

    /// Returns the cache of pruned zones shared by every execution of this pruning plan.
    pub(crate) fn pruned_zones(&self) -> Option<&Arc<PrunedZones>> {
        self.data()
            .pruning
            .as_ref()
            .map(|state| &state.pruned_zones)
    }

    /// Returns the plan producing the summarised data, unless this is a pruning plan.
    pub fn data_plan(&self) -> VortexResult<Option<PlanRef>> {
        self.slot(DATA)
    }

    /// Returns the plan producing the table of zone map `zone_map`.
    pub fn zones_plan(&self, zone_map: usize) -> VortexResult<PlanRef> {
        self.slot_required(zone_map + 1)
    }

    /// Returns whether this plan represents a zone-backed pruning proof.
    pub fn is_pruning(&self) -> bool {
        self.data().pruning.is_some()
    }

    /// Returns the abstract pruning proof carried by this plan, when present.
    pub fn pruning_expression(&self) -> Option<&BoundExpression> {
        self.data().pruning.as_ref().map(|state| &state.expression)
    }

    /// The pruning plan that proves `expression` over zone map `idx` of this data plan, with the
    /// statistics that `expression` reads bound to the fields of the zone table.
    ///
    /// Returns `None` if that zone map proves nothing: it is not readable, or it stores no
    /// statistic that `expression` reads, so its table is never read.
    fn with_pruning(&self, idx: usize, expression: &BoundExpression) -> VortexResult<Option<Self>> {
        let zone_map = &self.data().zone_maps[idx];
        if !zone_map.is_readable() {
            return Ok(None);
        }
        let Some(lowered) = zone_map.try_lower_stats(self.dtype(), expression.clone())? else {
            return Ok(None);
        };
        Ok(Some(
            PlanParts {
                vtable: Zoned,
                dtype: expression.dtype().clone(),
                row_count: self.row_count(),
                slots: [None, self.slots()[idx + 1].clone()].into_iter().collect(),
                data: ZonedData {
                    zone_maps: [zone_map.clone()].into(),
                    pruning: Some(ZonedPruningState {
                        expression: expression.clone(),
                        column_dtype: self.dtype().clone(),
                        pruned_zones: Arc::new(PrunedZones::new(lowered)),
                    }),
                },
            }
            .into_typed(),
        ))
    }
}

impl PlanVTable for Zoned {
    type PlanData = ZonedData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.zoned");
        *ID
    }

    fn fmt(plan: &Plan<Self>, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(expression) = plan.pruning_expression() {
            write!(formatter, " prune={expression}")?;
        }
        Ok(())
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        None
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("Zoned", 1 + data.zone_maps.len())?;
        if slots.iter().skip(1).any(Option::is_none) {
            vortex_bail!("Zoned plan has no zones child");
        }
        if plan.is_pruning() {
            if slots[DATA].is_some() {
                vortex_bail!("Zoned pruning plan has a data child");
            }
            // New zones may prove different zones, so the proof of the old ones is not kept.
            if let Some(state) = &mut data.pruning {
                state.pruned_zones = Arc::new(PrunedZones::new(state.pruned_zones.lowered.clone()));
            }
            return Ok(());
        }

        let data = slots.required(DATA)?;
        if data.dtype() != plan.dtype() || data.row_count() != plan.row_count() {
            vortex_bail!("Zoned data child shape does not match the plan output");
        }
        Ok(())
    }

    fn slot_name(plan: &Plan<Self>, slot: usize) -> Cow<'_, str> {
        match slot {
            DATA => Cow::Borrowed("data"),
            1 if plan.zone_maps().len() == 1 => Cow::Borrowed("zones"),
            _ if slot <= plan.zone_maps().len() => Cow::Owned(format!("zones_{}", slot - 1)),
            _ => Cow::Owned(format!("slot[{slot}]")),
        }
    }

    /// A data plan compiles as its data child. A pruning plan whose zones an earlier execution
    /// proved emits the expanded result; otherwise it collects the whole zone table, proves the
    /// expression over it, keeps the result, and emits it expanded to the selected rows.
    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        if !plan.is_pruning() {
            let Some(data) = plan.data_plan()? else {
                vortex_bail!("Zoned plan has no data child");
            };
            return compiler.compile(&data, rows, mask);
        }
        if mask.all_false() {
            return Ok(None);
        }
        if let Some(pruned) = pruned_zones(plan)?.get(compiler.session())? {
            return Ok(Some(Chain::new(OnceSource::new(expand_zones(
                plan, &rows, mask, &pruned,
            )?))));
        }
        let zones = plan.zones_plan(0)?;
        let count = usize::try_from(zones.row_count())?;
        let Some(chain) = compiler.compile(&zones, 0..zones.row_count(), &Mask::new_true(count))?
        else {
            vortex_bail!("Zoned pruning plan has an empty zone table");
        };
        let zoned = plan.clone();
        let mask = mask.clone();
        let source = WholeSource::new(zones.dtype().clone(), move |table, cx| {
            let pruned = prune_zones(&zoned, cx.session(), table)?;
            expand_zones(&zoned, &rows, &mask, &pruned)
        });
        Ok(Some(compiler.join_with(vec![chain], |_| UNBOUNDED, source)))
    }
}

/// The zone map of a pruning `plan`.
fn pruning_zone_map(plan: &ZonedPlan) -> VortexResult<&ZoneMapSpec> {
    match plan.zone_maps() {
        [zone_map] if plan.is_pruning() => Ok(zone_map),
        _ => vortex_bail!("Zone pruning needs a pruning plan"),
    }
}

/// The per-zone results kept on a pruning `plan`.
fn pruned_zones(plan: &ZonedPlan) -> VortexResult<&Arc<PrunedZones>> {
    plan.pruned_zones()
        .ok_or_else(|| vortex_err!("Zone pruning needs a pruning plan"))
}

/// Builds the zone map from the zone table and proves the expression over it, one value per
/// zone, keeping both on the plan.
pub fn prune_zones(
    plan: &ZonedPlan,
    session: &VortexSession,
    table: ArrayRef,
) -> VortexResult<Mask> {
    let table = table.execute::<StructArray>(&mut session.create_execution_ctx())?;
    let Some(column_dtype) = plan.pruning_column_dtype() else {
        vortex_bail!("Zone pruning needs a pruning plan");
    };
    let zone_map = pruning_zone_map(plan)?;
    let zones = ZoneMap::try_new(
        column_dtype.clone(),
        table,
        Arc::clone(zone_map.aggregate_fns()),
        zone_map.zone_len() as u64,
        plan.row_count(),
    )?;
    pruned_zones(plan)?.init(zones, session)
}

/// Expands the per-zone result to one value per row of `rows` that `mask` selects.
///
/// Every row of a zone shares the zone's value, so the rows are filled a zone at a time and the
/// selection is applied once at the end.
fn expand_zones(
    plan: &ZonedPlan,
    rows: &Range<u64>,
    mask: &Mask,
    pruned: &Mask,
) -> VortexResult<ArrayRef> {
    let zone_len = pruning_zone_map(plan)?.zone_len() as u64;
    let start_zone = usize::try_from(rows.start / zone_len)?;
    let end_zone = usize::try_from(rows.end.div_ceil(zone_len))?;
    vortex_ensure!(
        end_zone <= pruned.len(),
        "Zoned pruning mask has {} zones, fewer than required {end_zone} for rows {rows:?}",
        pruned.len()
    );
    let selected_zones = pruned.slice(start_zone..end_zone);
    if selected_zones.all_true() || selected_zones.all_false() {
        let scalar = Scalar::from(selected_zones.all_true()).cast(plan.dtype())?;
        return Ok(ConstantArray::new(scalar, mask.true_count()).into_array());
    }
    let mut bits = BitBufferMut::with_capacity(mask.len());
    let mut row = rows.start;
    while row < rows.end {
        let zone = usize::try_from(row / zone_len).vortex_expect("zone index must fit in usize");
        let zone_end = (row / zone_len).saturating_add(1).saturating_mul(zone_len);
        let end = zone_end.min(rows.end);
        bits.append_n(
            pruned.value(zone),
            usize::try_from(end - row).vortex_expect("zone rows must fit in usize"),
        );
        row = end;
    }
    let validity = if plan.dtype().is_nullable() {
        Validity::AllValid
    } else {
        Validity::NonNullable
    };
    let array = BoolArray::try_new(bits.freeze(), validity)?.into_array();
    if mask.all_true() {
        return Ok(array);
    }
    array.filter(mask.clone())
}

/// Rewrites an abstract statistic expression over a zoned plan into a pruning plan for each zone
/// map that stores a statistic the expression reads. A row is pruned if any of them prunes it.
///
/// If no zone map does, the zones prove nothing about the expression, and it becomes a constant
/// that reads nothing: unknown, as the expression is over a zone map that stores none of its
/// statistics. It must not stay unresolved: an expression over several columns is only run when
/// every column's part of it is answered from metadata, so one unresolved part would stop the
/// parts of the other columns from pruning.
///
/// Each zone map evaluates the whole expression on its own, and a statistic it does not store is
/// unknown to it. So an expression that needs statistics of two zone maps at once, such as
/// `min == c and max == c` with the minimum in one and the maximum in the other, prunes nothing:
/// the statistics a predicate reads together, as the minimum and maximum are, belong in one zone
/// map.
#[derive(Debug)]
pub(crate) struct ExpressionZonedRule;

impl PlanParentReduceRule<Zoned> for ExpressionZonedRule {
    type Parent = Eval;

    fn reduce_parent(
        &self,
        child: &ZonedPlan,
        parent: &Plan<Eval>,
        _child_idx: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        child.pruning_plan(parent, false)
    }
}

impl ZonedPlan {
    /// File pruning can consult single-zone tables only. Ordinary scans use all resolutions.
    pub(crate) fn pruning_plan(
        &self,
        parent: &Plan<Eval>,
        whole_column: bool,
    ) -> VortexResult<Option<PlanRef>> {
        if self.is_pruning() || !is_zone_pruning(parent)? {
            return Ok(None);
        }
        let pruning = self
            .zone_maps()
            .iter()
            .enumerate()
            .filter(|(_, map)| !whole_column || map.zone_len() as u64 >= self.row_count())
            .filter_map(|(idx, _)| self.with_pruning(idx, parent.expression()).transpose())
            .map(|pruning| pruning.map(Plan::into_plan))
            .collect::<VortexResult<_>>()?;
        any_of(pruning, parent.dtype(), parent.row_count()).map(Some)
    }
}

/// A plan that is true on the rows where any of `plans` is, each a boolean plan of `dtype` over
/// `row_count` rows.
///
/// Without plans it reads nothing and is unknown on every row: null, so that an expression which
/// negates it stays unknown too, or false if `dtype` has no null.
fn any_of(mut plans: Vec<PlanRef>, dtype: &DType, row_count: u64) -> VortexResult<PlanRef> {
    if plans.len() == 1
        && let Some(plan) = plans.pop()
    {
        return Ok(plan);
    }
    let names: Vec<_> = (0..plans.len()).map(|idx| idx.to_string()).collect();
    let fields = StructFields::from_iter(names.iter().map(|name| (name.as_str(), dtype.clone())));
    let any = names
        .iter()
        .map(|name| get_item(name.as_str(), root()))
        .reduce(or)
        .unwrap_or_else(|| {
            if dtype.is_nullable() {
                lit(Scalar::null(dtype.clone()))
            } else {
                lit(false)
            }
        })
        .bind(&DType::Struct(fields.clone(), Nullability::NonNullable))?;
    let pack = PackPlan::try_new(fields, Nullability::NonNullable, row_count, plans, None)?;
    Ok(EvalPlan::try_new(any, pack.into_plan())?.into_plan())
}

/// Checks whether `expression` contains a [`StatFn`] node and whether any `root()` appears
/// outside a [`StatFn`] subtree.
fn inspect_stat_refs(expression: &BoundExpression) -> VortexResult<(bool, bool)> {
    let mut contains_stat = false;
    let mut contains_root = false;
    expression.clone().transform_down(|node| {
        if node
            .as_scalar()
            .is_some_and(|scalar_fn| scalar_fn.is::<StatFn>())
        {
            contains_stat = true;
            return Ok(Transformed {
                value: node,
                order: TraversalOrder::Skip,
                changed: false,
            });
        }
        contains_root |= node.is_root();
        Ok(Transformed::no(node))
    })?;
    Ok((contains_stat, contains_root))
}

/// Whether `expression` contains any unresolved [`StatFn`] node.
pub fn contains_stat_fn(expression: &BoundExpression) -> VortexResult<bool> {
    Ok(inspect_stat_refs(expression)?.0)
}

/// Whether `eval` is a boolean expression over abstract statistics alone, which a zone table can
/// prune without reading the data it summarises.
pub fn is_zone_pruning(eval: &Plan<Eval>) -> VortexResult<bool> {
    let (contains_stat, contains_root) = inspect_stat_refs(eval.expression())?;
    Ok(eval.dtype().is_boolean() && contains_stat && !contains_root)
}

/// Replaces a zoned data plan by its data: a scan reads the data through it and never its zone
/// table. Pruning plans are derived from the filter over the lowered plan before this runs, so
/// an optimized plan carries a zone table only where a pruning plan reads it.
#[derive(Debug)]
pub(crate) struct ZonedDataRule;

impl PlanReduceRule<Zoned> for ZonedDataRule {
    fn reduce(
        &self,
        plan: &Plan<Zoned>,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        plan.data_plan()
    }
}

#[cfg(test)]
mod tests;
