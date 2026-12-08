// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plan optimization.
//!
//! The optimizer applies static rewrites top-down, optimizes the children in every present slot,
//! then retries rewrites exposed by the optimized children.

mod registry;
mod rules;

pub use rules::*;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use self::registry::reduce_parent;
use self::registry::reduce_plan;
use crate::plan::Concat;
use crate::plan::LazyPlanRef;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;

/// Controls which plan rewrites run during optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizeMode {
    /// Standard scan optimization: drops unused zone tables and rewrites pruning predicates over
    /// all zone maps.
    Scan,
    /// Metadata-only file-level statistics resolution: keeps [`Zoned`](crate::plan::Zoned) and
    /// multi-zone nodes intact so projected expressions push down to column zone tables.
    FileStats,
    /// Metadata-only whole-file pruning: restricts zone pruning to single-zone (whole-column)
    /// zone maps so fine-grained zone tables are never read when checking whole-file pruning.
    FilePruning,
}

fn reduce(
    plan: &PlanRef,
    mode: OptimizeMode,
    session: &VortexSession,
) -> VortexResult<Option<PlanRef>> {
    if let Some(rewritten) = reduce_plan(plan, mode, session)? {
        return Ok(Some(rewritten));
    }
    for (slot, child) in plan.slots().present() {
        if let Some(rewritten) = reduce_parent(child.get()?, plan, slot, mode, session)? {
            return Ok(Some(rewritten));
        }
    }
    Ok(None)
}

/// Optimizes `plan` for scan execution, preserving its dtype and row domain.
pub fn optimize(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, OptimizeMode::Scan, session)
}

/// Optimizes `plan` for file-level column statistics extraction.
pub fn optimize_file_stats(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, OptimizeMode::FileStats, session)
}

/// Optimizes `plan` for whole-file pruning over single-zone (whole-column) zone maps.
pub fn optimize_file_pruning(plan: PlanRef, session: &VortexSession) -> VortexResult<PlanRef> {
    optimize_with_mode(plan, OptimizeMode::FilePruning, session)
}

fn optimize_with_mode(
    plan: PlanRef,
    mode: OptimizeMode,
    session: &VortexSession,
) -> VortexResult<PlanRef> {
    // Concat has no local rewrites. In standard scan mode, optimizing its independent chunks
    // eagerly would traverse the entire file even when a partition only scans a small row range.
    if mode == OptimizeMode::Scan
        && let Some(concat) = plan.as_opt::<Concat>()
    {
        let session = session.clone();
        return Ok(concat
            .map_chunks(plan.dtype().clone(), move |chunk| optimize(chunk, &session))
            .into_plan());
    }
    if let Some(rewritten) = reduce(&plan, mode, session)? {
        return optimize_with_mode(rewritten, mode, session);
    }

    // Absent slots stay absent, and unchanged slots keep their shared lazy slot.
    let mut changed = false;
    let slots = plan
        .slots()
        .iter()
        .map(|slot| {
            let Some(lazy) = slot else {
                return Ok(None);
            };
            let child = lazy.get()?;
            let optimized = optimize_with_mode(child.clone(), mode, session)?;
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
    if let Some(rewritten) = reduce(&plan, mode, session)? {
        return optimize_with_mode(rewritten, mode, session);
    }
    Ok(plan)
}
