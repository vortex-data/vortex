// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The planner side of the protocol: work scopes, object state, and planner outputs.

use std::fmt;
use std::ops::Range;

use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_io::request::IoBatch;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_io::request::ObjectId;

use crate::planning::morsel::Morsel;
use crate::planning::unit::WorkRange;

/// Logical position carried with work and output for future driver ordering policies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkScope {
    /// Ordinal of the file the work belongs to.
    pub file_ordinal: u64,
    /// File-local row domain covered by the work.
    pub rows: Range<u64>,
}

/// What an object needs next. Cheap and side-effect free.
///
/// `state()` is called before every `compute()`, and `compute()` only when `state()` is
/// `NeedsCompute`. It never lists requests: every request is published once, from `compute()`,
/// and the driver keeps each `Fetch` until it is delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// The object has finished and will be dropped without further calls.
    Done,
    /// The object can make progress on the CPU.
    NeedsCompute,
    /// The object waits for a delivery of one of the `Fetch` requests it published; any delivery
    /// may make it runnable. Waiting with no fetch outstanding is a protocol error.
    Waiting,
}

/// What one `compute()` produced.
///
/// Returning `NeedsIO` registers the batch immediately, and each request in it exactly once. The
/// next `state()` determines whether the object waits or has more CPU work. Optional requests
/// never require a wait or delivery. After `Done` the object is dropped without further calls.
pub enum PlannerOutput {
    /// The planner has finished.
    Done,
    /// A CPU-only checkpoint; the driver requeues the planner.
    Continue,
    /// Requests the planner publishes: fetches it needs, and optional hints.
    NeedsIO(IoBatch),
    /// A child planner, with the scope it is responsible for, reading the same object.
    Planner(WorkScope, Box<dyn Planner>),
    /// A child planner reading `object`, with the planner's own scope. The chain that continues from
    /// the child reads `object`.
    Open(ObjectId, Box<dyn Planner>),
    /// Finishes the planner. The range is every unit it found: the worker queues them in place of
    /// the planner, where other workers may take them.
    Expand(WorkRange),
    /// A morsel authorised to produce arrays for the scope.
    Morsel(WorkScope, Box<dyn Morsel>),
}

/// A planner decides which work is needed.
///
/// It privately owns cursors, selections, and pending inputs. `compute()` advances CPU work
/// when `state()` reports `NeedsCompute` and may produce one child, one IO batch, a checkpoint,
/// or finish. A planner moves between threads with the worker that owns it, and is never shared.
pub trait Planner: IoConsumer + Send {
    /// Reports what the planner needs next without doing work.
    fn state(&self) -> State;

    /// Advances CPU work. Only called when [`state`](Self::state) is `NeedsCompute`.
    fn compute(&mut self) -> VortexResult<PlannerOutput>;

    /// The rows of its scope this planner, or a child it has yet to emit, may still touch.
    ///
    /// After every [`compute`](Self::compute), a worker that tracks
    /// [`Liveness`](super::liveness::Liveness) narrows the planner's claim to these rows, releasing
    /// values pinned only to rows it has handed to children or proven it does not need. It may
    /// only shrink. `None`, the default, keeps the planner's current claim until it retires.
    fn remaining_rows(&self) -> Option<Range<u64>> {
        None
    }
}

impl fmt::Debug for PlannerOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Done => f.write_str("Done"),
            Self::Continue => f.write_str("Continue"),
            Self::NeedsIO(batch) => f.debug_tuple("NeedsIO").field(batch).finish(),
            Self::Planner(scope, _) => f.debug_tuple("Planner").field(scope).finish(),
            Self::Open(object, _) => f.debug_tuple("Open").field(object).finish(),
            Self::Expand(range) => f.debug_tuple("Expand").field(range).finish(),
            Self::Morsel(scope, _) => f.debug_tuple("Morsel").field(scope).finish(),
        }
    }
}

/// A unit's planner that opens an object: its first `compute()` continues as `child` reading
/// `object`, and its second finishes. The child holds whatever keeps the object registered.
pub struct OpenPlanner {
    open: Option<(ObjectId, Box<dyn Planner>)>,
}

impl OpenPlanner {
    /// Continues as `child`, reading `object`.
    pub fn new(object: ObjectId, child: Box<dyn Planner>) -> Self {
        Self {
            open: Some((object, child)),
        }
    }
}

impl IoConsumer for OpenPlanner {
    fn set_io_result(&mut self, request: IoRequestId, _result: BufferHandle) {
        vortex_panic!("an open planner requests nothing, but got {request:?}");
    }
}

impl Planner for OpenPlanner {
    fn state(&self) -> State {
        if self.open.is_some() {
            State::NeedsCompute
        } else {
            State::Done
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        Ok(match self.open.take() {
            Some((object, child)) => PlannerOutput::Open(object, child),
            None => PlannerOutput::Done,
        })
    }
}
