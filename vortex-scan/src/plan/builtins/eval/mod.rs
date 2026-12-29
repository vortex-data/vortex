// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(crate) mod execute;

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use vortex_array::Canonical;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_expr::BoundExpression;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::execution::operators::EvalStage;
use crate::execution::operators::OnceSource;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::WholeSource;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Compiler;
use crate::execution::pipeline::overlapping;
use crate::plan::Concat;
use crate::plan::Filter;
use crate::plan::ListPack;
use crate::plan::Pack as PackOp;
use crate::plan::PackPlan;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::RowIdx;
use crate::plan::Share;
use crate::plan::Take;
use crate::plan::Zoned;
use crate::plan::builtins::share::selected_slice_rows;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::optimizer::PlanReduceRule;

/// Minimum row count for caching a partial sub-range of an [`EvalPlan`], avoiding cache thrash
/// from tiny `selected_slice` trims during sparse scans while still caching full chunks and large
/// splits.
const MIN_SUBRANGE_CACHE_ROWS: u64 = 64;

/// Applies an expression to the output of its child.
#[derive(Clone, Debug)]
pub struct Eval;

/// The expression evaluated by an [`Eval`].
#[derive(Clone, Debug)]
pub struct EvalData {
    expression: BoundExpression,
}

/// A plan that applies an expression to its child.
pub type EvalPlan = Plan<Eval>;

impl EvalPlan {
    /// Creates an evaluation of `expression`, which must be bound to the child's dtype.
    pub fn try_new(expression: BoundExpression, child: PlanRef) -> VortexResult<Self> {
        validate_expression_child(&expression, &child)?;

        // SAFETY: The expression root dtype was validated against the child dtype above.
        Ok(unsafe { Self::new_unchecked(expression, child) })
    }

    /// Creates an evaluation without validating the expression's root dtype.
    ///
    /// # Safety
    ///
    /// Every scope root in `expression` must have the same dtype as `child`.
    pub unsafe fn new_unchecked(expression: BoundExpression, child: PlanRef) -> Self {
        PlanParts {
            vtable: Eval,
            dtype: expression.dtype().clone(),
            row_count: child.row_count(),
            slots: [child].into(),
            data: EvalData { expression },
        }
        .into_typed()
    }

    /// Returns the expression evaluated by this plan.
    pub fn expression(&self) -> &BoundExpression {
        &self.data().expression
    }

    /// Returns the child plan supplying the expression root.
    pub fn child_plan(&self) -> VortexResult<PlanRef> {
        self.slot_required(0)
    }
}

impl PlanVTable for Eval {
    type PlanData = EvalData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.eval");
        *ID
    }

    fn fmt(plan: &Plan<Self>, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, " expr={}", plan.expression())
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        // Expressions serialize through `vortex.expr` protobuf, which is not wired up here yet.
        None
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        _data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("Eval", 1)?;
        let child = slots.required(0)?;
        validate_expression_child(plan.expression(), child)?;
        if child.row_count() != plan.row_count() {
            vortex_error::vortex_bail!(
                "Eval child has {} rows but the plan has {}",
                child.row_count(),
                plan.row_count()
            );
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

    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        if mask.all_false() {
            return Ok(None);
        }

        let plan_ref = plan.clone().into_plan();
        if let Some((cached, slice)) = compiler.values().get_eval(&plan_ref, &rows) {
            let output = if compiler.is_discovering_segments() {
                cached
            } else {
                selected_slice_rows(&cached, &slice, mask)?
            };
            return Ok(Some(Chain::new(OnceSource::new(output))));
        }

        let row_len = rows.end.saturating_sub(rows.start);
        let cacheable_range =
            (rows.start == 0 && rows.end == plan.row_count()) || row_len >= MIN_SUBRANGE_CACHE_ROWS;
        let cache = (!compiler.is_discovering_segments()
            && mask.all_true()
            && cacheable_range
            && compiler.values().eval_cache_enabled()
            && estimated_min_bytes(plan.dtype(), row_len) <= compiler.values().eval_budget()
            && is_cacheable(&plan_ref, &rows)?)
        .then(|| compiler.values().clone());

        let Some(chain) = compiler.compile(&plan.child_plan()?, rows.clone(), mask)? else {
            return Ok(None);
        };
        let chain = chain.with(EvalStage::new(plan.expression().clone()));

        let Some(cache) = cache else {
            return Ok(Some(chain));
        };

        let source = WholeSource::new(plan.dtype().clone(), move |whole, cx| {
            let evaluated = whole.execute::<Canonical>(cx.exec)?.into_array();
            Ok(cache.insert_eval(&plan_ref, rows, evaluated))
        });
        Ok(Some(compiler.join_with(vec![chain], |_| UNBOUNDED, source)))
    }
}

/// Conservative lower bound on the canonical byte size of `rows` values of `dtype`, used to skip
/// buffering clearly over-budget outputs in [`WholeSource`] before evaluation.
fn estimated_min_bytes(dtype: &DType, rows: u64) -> u64 {
    match dtype {
        DType::Null => 0,
        DType::Bool(_) => rows.div_ceil(8),
        DType::Primitive(ptype, _) => rows.saturating_mul(ptype.byte_width() as u64),
        DType::Decimal(decimal, _) => {
            let width = match decimal.precision() {
                0..=2 => 1,
                3..=4 => 2,
                5..=9 => 4,
                10..=18 => 8,
                19..=38 => 16,
                _ => 32,
            };
            rows.saturating_mul(width)
        }
        DType::FixedSizeBinary(width, _) => rows.saturating_mul(u64::from(*width)),
        DType::FixedSizeList(elem, size, _) => {
            estimated_min_bytes(elem, rows.saturating_mul(u64::from(*size)))
        }
        DType::Struct(fields, _) => fields.fields().fold(0u64, |acc, field| {
            acc.saturating_add(estimated_min_bytes(&field, rows))
        }),
        DType::Extension(ext) => estimated_min_bytes(ext.storage_dtype(), rows),
        // Canonical VarBinView stores a 16-byte BinaryView per row.
        DType::Utf8(_) | DType::Binary(_) => rows.saturating_mul(16),
        // Conservative lower bound for list/map offsets or union/variant headers so tiny budgets
        // do not force unbounded `WholeSource` materialization.
        DType::List(..) | DType::Map(..) | DType::Union(..) | DType::Variant(_) => {
            rows.saturating_mul(4)
        }
    }
}

/// Returns whether `plan` over `rows` produces a deterministic, execution-independent value of
/// length `rows.end - rows.start` that can be safely cached in
/// [`ValueCache`](crate::execution::pipeline::ValueCache).
///
/// Dispatches explicitly across row-domain boundaries (`Concat`, `Take`, `Share`, `ListPack`),
/// skips unused lazy zone-map slots on non-pruning [`Zoned`] plans, and rejects [`RowIdx`],
/// pruning [`Zoned`], dynamic [`Eval`], and unknown slot-bearing plans (including internal
/// `Selected` wrappers).
fn is_cacheable(plan: &PlanRef, rows: &Range<u64>) -> VortexResult<bool> {
    if plan.is::<RowIdx>() {
        return Ok(false);
    }
    if let Some(filter) = plan.as_opt::<Filter>() {
        return is_cacheable(&filter.child_plan()?, rows);
    }
    if let Some(zoned) = plan.as_opt::<Zoned>() {
        if zoned.is_pruning() {
            return Ok(false);
        }
        let Some(data) = zoned.data_plan()? else {
            return Ok(false);
        };
        return is_cacheable(&data, rows);
    }
    if let Some(eval) = plan.as_opt::<Eval>() {
        if DynamicExprUpdates::new(eval.expression()).is_some() {
            return Ok(false);
        }
        return is_cacheable(&eval.child_plan()?, rows);
    }
    if let Some(concat) = plan.as_opt::<Concat>() {
        for (index, start, local) in overlapping(concat, rows) {
            let chunk = concat.slot_required(index)?;
            let local_rows = local.start - start..local.end - start;
            if !is_cacheable(&chunk, &local_rows)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if let Some(take) = plan.as_opt::<Take>() {
        let codes = take.codes()?;
        let values = take.values()?;
        return Ok(is_cacheable(&codes, rows)? && is_cacheable(&values, &(0..values.row_count()))?);
    }
    if let Some(share) = plan.as_opt::<Share>() {
        let child = share.child_plan()?;
        return is_cacheable(&child, &(0..child.row_count()));
    }
    if let Some(list_pack) = plan.as_opt::<ListPack>() {
        let elements = list_pack.elements()?;
        let offsets = list_pack.offsets()?;
        let offsets_rows = rows.start..rows.end.saturating_add(1).min(offsets.row_count());
        if !is_cacheable(&elements, &(0..elements.row_count()))?
            || !is_cacheable(&offsets, &offsets_rows)?
        {
            return Ok(false);
        }
        if let Some(validity) = list_pack.validity()? {
            return is_cacheable(&validity, rows);
        }
        return Ok(true);
    }
    if plan.is::<PackOp>() {
        for (_, lazy) in plan.slots().present() {
            if !is_cacheable(lazy.get()?, rows)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    // Only leaf plans that explicitly opt in via `PlanVTable::is_cacheable_leaf` (such as
    // `SegmentScan` and `TestSource`) are considered deterministic; custom/synthetic leaves and
    // unknown slot-bearing plans default to non-cacheable.
    Ok(plan.slots().is_empty() && plan.is_cacheable_leaf())
}

fn validate_expression_child(expression: &BoundExpression, child: &PlanRef) -> VortexResult<()> {
    if !expression.is_root_bound_to(child.dtype()) {
        vortex_bail!(
            "Eval expression is not bound to child dtype {}",
            child.dtype()
        );
    }
    Ok(())
}

/// Removes an [`Eval`] whose expression is the identity expression.
#[derive(Debug)]
pub(crate) struct EvalIdentityRule;

impl PlanReduceRule<Eval> for EvalIdentityRule {
    fn reduce(&self, plan: &Plan<Eval>, _session: &VortexSession) -> VortexResult<Option<PlanRef>> {
        if plan.expression().is_root() {
            Ok(Some(plan.child_plan()?))
        } else {
            Ok(None)
        }
    }
}

/// Eval(expr1, Eval(expr2)) -> Eval(expr1 . expr2)
#[derive(Debug)]
pub(crate) struct EvalEvalRule;
impl PlanParentReduceRule<Eval> for EvalEvalRule {
    type Parent = Eval;
    fn reduce_parent(
        &self,
        child: &Plan<Eval>,
        parent: &Plan<Eval>,
        _: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        let child_expr = child.expression();
        let expr = parent.expression().clone().transform_down(|expr| {
            if !expr.is_root() {
                return Ok(Transformed::no(expr));
            }
            Ok(Transformed {
                value: child_expr.clone(),
                order: TraversalOrder::Skip,
                changed: true,
            })
        })?;
        // We want to fold repeated expressions like ($.a).b -> $.a.b, wherever they are in the
        // expression: under a comparison, say, in a filter. Keep the parent's declared dtype when
        // optimization narrows nullability.
        let expr = expr.into_inner();
        let expr = match expr.try_optimize_recursive()? {
            Some(optimized) if optimized.dtype() == parent.dtype() => optimized,
            _ => expr,
        };
        let plan = EvalPlan::try_new(expr, child.child_plan()?)?;
        Ok(Some(plan.into_plan()))
    }
}

/// Eval(pack({0: expr})) -> PackPlan(expr) for a non-nullable pack
#[derive(Debug)]
pub(crate) struct EvalPackRule;
impl PlanReduceRule<Eval> for EvalPackRule {
    fn reduce(&self, plan: &Plan<Eval>, _session: &VortexSession) -> VortexResult<Option<PlanRef>> {
        let Some(expr) = plan.expression.as_opt::<Pack>() else {
            return Ok(None);
        };
        if expr.nullability != Nullability::NonNullable {
            return Ok(None);
        }
        let [child_expr] = plan.expression.children() else {
            return Ok(None);
        };
        let fields = StructFields::new(expr.names.clone(), vec![child_expr.dtype().clone()]);

        let child_plan = plan.slot(0)?.vortex_expect("no child plan");
        let child_plan = EvalPlan::try_new(child_expr.clone(), child_plan)?.into_plan();

        let plan = PackPlan::try_new(
            fields,
            Nullability::NonNullable,
            plan.row_count(),
            vec![child_plan],
            None,
        )?;
        Ok(Some(plan.into_plan()))
    }
}
