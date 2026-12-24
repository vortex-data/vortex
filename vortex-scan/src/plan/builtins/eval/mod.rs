// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(crate) mod execute;

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use vortex_array::Canonical;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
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
use crate::plan::PackPlan;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::RowIdx;
use crate::plan::Zoned;
use crate::plan::builtins::share::selected_slice_rows;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::optimizer::PlanReduceRule;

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
            return Ok(Some(Chain::new(OnceSource::new(selected_slice_rows(
                &cached, &slice, mask,
            )?))));
        }

        let cache = (mask.all_true()
            && compiler.values().eval_cache_enabled()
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

/// Returns whether `plan` over `rows` produces a deterministic, execution-independent value that
/// can be safely cached in [`ValueCache`](crate::execution::pipeline::ValueCache).
///
/// Rejects subtrees containing [`RowIdx`] (which depends on the scan's `row_offset`), pruning
/// [`Zoned`] plans (which manage their own zone-map proof cache and dynamic versions), and
/// [`Eval`] nodes with dynamic expressions. For [`Concat`], only inspects the chunks overlapping
/// `rows` so unaccessed lazy chunks are never initialized.
fn is_cacheable(plan: &PlanRef, rows: &Range<u64>) -> VortexResult<bool> {
    if plan.is::<RowIdx>() {
        return Ok(false);
    }
    if plan
        .as_opt::<Zoned>()
        .is_some_and(|zoned| zoned.is_pruning())
    {
        return Ok(false);
    }
    if let Some(eval) = plan.as_opt::<Eval>()
        && DynamicExprUpdates::new(eval.expression()).is_some()
    {
        return Ok(false);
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
    for (_, lazy) in plan.slots().present() {
        let child = lazy.get()?;
        if !is_cacheable(child, rows)? {
            return Ok(false);
        }
    }
    Ok(true)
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
