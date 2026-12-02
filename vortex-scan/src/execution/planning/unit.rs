// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Work as data: ranges of units of a plan, from which workers claim one unit at a time.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use vortex_io::request::ObjectId;

use crate::planning::planner::Planner;
use crate::planning::planner::WorkScope;

/// Units of one plan. No planner exists for a unit until a worker claims it.
#[derive(Clone)]
pub struct WorkRange {
    /// The object every unit's chain reads, or `None` when each unit opens its own object.
    pub object: Option<ObjectId>,
    /// The plan the units belong to.
    pub plan: Arc<dyn UnitPlan>,
    /// The units, in row order.
    pub units: Range<u32>,
}

impl WorkRange {
    /// The units of `plan`, reading `object`.
    pub fn new(object: Option<ObjectId>, plan: Arc<dyn UnitPlan>, units: Range<u32>) -> Self {
        Self {
            object,
            plan,
            units,
        }
    }

    /// The number of units.
    pub fn len(&self) -> u32 {
        self.units.end.saturating_sub(self.units.start)
    }

    /// Whether the range holds no unit.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The plan's weight of the units.
    pub fn weight(&self) -> u64 {
        self.plan.weight(self.units.clone())
    }

    /// The same plan and object over `units`.
    pub fn with_units(&self, units: Range<u32>) -> Self {
        Self {
            object: self.object,
            plan: Arc::clone(&self.plan),
            units,
        }
    }
}

impl fmt::Debug for WorkRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkRange")
            .field("object", &self.object)
            .field("units", &self.units)
            .finish_non_exhaustive()
    }
}

/// How the units of one plan become planners, and what each weighs.
pub trait UnitPlan: Send + Sync {
    /// The planner for `unit`, or `None` if nothing selects it. Called by the claiming worker.
    fn planner(&self, unit: u32) -> Option<(WorkScope, Box<dyn Planner>)>;

    /// Weight of `units`: the rows that survive what is known of the scan's filter.
    fn weight(&self, units: Range<u32>) -> u64;

    /// Whether a unit's chain can end in [`Expand`](crate::planning::planner::PlannerOutput::Expand).
    fn expands(&self) -> bool;

    /// The rows of `units`, cut into at least `pieces` units where the plan can cut them finer,
    /// for a host that splits a scan into more pieces than it has units. `None` keeps the units.
    fn recut(&self, units: Range<u32>, pieces: usize) -> Option<WorkRange> {
        let _ = (units, pieces);
        None
    }
}
