// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plan optimization.
//!
//! The optimizer applies static rewrites top-down, optimizes the children in every present slot,
//! then retries rewrites exposed by the optimized children.

mod registry;
mod rules;

pub use rules::*;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_session::VortexSession;

use self::registry::OptimizeMode;
use self::registry::reduce_parent;
use self::registry::reduce_plan;
use crate::plan::Concat;
use crate::plan::Eval;
use crate::plan::LazyPlanRef;
use crate::plan::Pack;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::Zoned;

fn reduce(
    plan: &PlanRef,
    session: &VortexSession,
    mode: OptimizeMode,
) -> VortexResult<Option<PlanRef>> {
    if let Some(rewritten) = reduce_plan(plan, session)? {
        return Ok(Some(rewritten));
    }

    for (slot, child) in plan.slots().present() {
        let child = child.get()?;
        if mode == OptimizeMode::FileStats
            && let Some(zoned) = child.as_opt::<Zoned>()
            && let Some(eval) = plan.as_opt::<Eval>()
        {
            return zoned.pruning_plan(eval, true);
        }
        if let Some(rewritten) = reduce_parent(child, plan, slot, session, mode)? {
            return Ok(Some(rewritten));
        }
    }

    Ok(None)
}

/// Optimizes `plan`, preserving its dtype and row domain.
pub fn optimize(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, session, OptimizeMode::Exact)
}

/// Optimizes a pruning proof `plan`, preserving its dtype and row domain.
///
/// Rewrites may weaken a proof from `true` to `false` or `null`, but only along paths that sit in
/// monotone (`AND`/`OR`) positions relative to the root proof so weakening can never turn a
/// non-pruned zone into a pruned one.
pub fn optimize_pruning(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, session, OptimizeMode::Pruning)
}

/// Preserves zone maps at projected leaves and restricts pruning to whole-column maps.
pub fn optimize_file_stats(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, session, OptimizeMode::FileStats)
}

fn optimize_with_mode(
    plan: PlanRef,
    session: &VortexSession,
    mode: OptimizeMode,
) -> VortexResult<PlanRef> {
    // Statistics consumers need the tables, never the data child or its payloads.
    if mode == OptimizeMode::FileStats && plan.is::<Zoned>() {
        return Ok(plan);
    }
    // Concat has no local rewrites. Optimizing its independent chunks eagerly traverses the
    // entire file even when a partition only scans a small row range.
    if let Some(concat) = plan.as_opt::<Concat>() {
        let session = session.clone();
        return Ok(concat
            .map_chunks(plan.dtype().clone(), move |chunk| {
                optimize_with_mode(chunk, &session, mode)
            })
            .into_plan());
    }

    if let Some(rewritten) = reduce(&plan, session, mode)? {
        return optimize_with_mode(rewritten, session, mode);
    }

    // Absent slots stay absent, and unchanged slots keep their shared lazy slot.
    let mut changed = false;
    let slots = plan
        .slots()
        .iter()
        .enumerate()
        .map(|(slot_idx, slot)| {
            let Some(lazy) = slot else {
                return Ok(None);
            };
            let child = lazy.get()?;
            let child_mode = child_optimize_mode(&plan, slot_idx, mode);
            let optimized = optimize_with_mode(child.clone(), session, child_mode)?;
            if PlanRef::ptr_eq(child, &optimized) {
                return Ok(Some(lazy.clone()));
            }
            changed = true;
            Ok(Some(LazyPlanRef::ready(optimized)))
        })
        .collect::<VortexResult<PlanSlots>>()?;

    if !changed {
        return Ok(plan);
    }

    let plan = plan.with_slots(slots)?;
    if let Some(rewritten) = reduce(&plan, session, mode)? {
        return optimize_with_mode(rewritten, session, mode);
    }

    Ok(plan)
}

/// Returns the optimization mode for `slot` of `plan`.
///
/// Pruning mode only propagates through monotone boolean combiners (`AND`/`OR`) and the field
/// slots of the non-nullable [`Pack`] holding their sub-proofs. Any other parent (such as an outer
/// `NOT`) switches children back to [`OptimizeMode::Exact`], because weakening a sub-proof under a
/// negation can turn a `false` proof into `true` and skip a matching zone.
fn child_optimize_mode(plan: &PlanRef, slot: usize, mode: OptimizeMode) -> OptimizeMode {
    if mode != OptimizeMode::Pruning {
        return mode;
    }

    if let Some(eval) = plan.as_opt::<Eval>() {
        return if is_monotone_pruning_combiner(eval.expression()) {
            OptimizeMode::Pruning
        } else {
            OptimizeMode::Exact
        };
    }

    if let Some(pack) = plan.as_opt::<Pack>() {
        return if !pack.dtype().is_nullable() && slot >= Pack::FIELDS_OFFSET {
            OptimizeMode::Pruning
        } else {
            OptimizeMode::Exact
        };
    }

    OptimizeMode::Exact
}

/// Whether weakening any boolean leaf read from `root()` (turning `true` into `false` or `null`)
/// can only weaken `expr` (never turn `false` or `null` into `true`).
fn is_monotone_pruning_combiner(expr: &BoundExpression) -> bool {
    if !expr.dtype().is_boolean() {
        return false;
    }

    if expr.is_root() || expr.is::<Literal>() {
        return true;
    }

    if expr.is::<GetItem>() && expr.child(0).is_root() {
        return true;
    }

    if matches!(
        expr.as_opt::<Boolean>(),
        Some(BooleanOperator::And | BooleanOperator::Or)
    ) {
        return is_monotone_pruning_combiner(expr.child(0))
            && is_monotone_pruning_combiner(expr.child(1));
    }

    false
}
