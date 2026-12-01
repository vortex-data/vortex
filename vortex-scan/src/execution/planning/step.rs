// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scan steps, their outputs, and the shared work protocol.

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
pub enum StepOutput {
    /// The step has finished.
    Done,
    /// A CPU-only checkpoint; the driver requeues the step.
    Continue,
    /// Requests the step publishes: fetches it needs, and optional hints.
    NeedsIO(IoBatch),
    /// A child step, with the scope it is responsible for, reading the same object.
    Step(WorkScope, Box<dyn Step>),
    /// A child step reading `object`, with the step's own scope. The chain that continues from
    /// the child reads `object`.
    Open(ObjectId, Box<dyn Step>),
    /// Finishes the step. The range is every unit it found: the worker queues them in place of
    /// the step, where other workers may take them.
    Expand(WorkRange),
    /// A morsel authorised to produce arrays for the scope.
    Morsel(WorkScope, Box<dyn Morsel>),
}

/// A step decides which work is needed.
///
/// It privately owns cursors, selections, and pending inputs. `compute()` advances CPU work
/// when `state()` reports `NeedsCompute` and may produce one child, one IO batch, a checkpoint,
/// or finish. A step moves between threads with the worker that owns it, and is never shared.
pub trait Step: IoConsumer + Send {
    /// Reports what the step needs next without doing work.
    fn state(&self) -> State;

    /// Advances CPU work. Only called when [`state`](Self::state) is `NeedsCompute`.
    fn compute(&mut self) -> VortexResult<StepOutput>;
}

impl fmt::Debug for StepOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Done => f.write_str("Done"),
            Self::Continue => f.write_str("Continue"),
            Self::NeedsIO(batch) => f.debug_tuple("NeedsIO").field(batch).finish(),
            Self::Step(scope, _) => f.debug_tuple("Step").field(scope).finish(),
            Self::Open(object, _) => f.debug_tuple("Open").field(object).finish(),
            Self::Expand(range) => f.debug_tuple("Expand").field(range).finish(),
            Self::Morsel(scope, _) => f.debug_tuple("Morsel").field(scope).finish(),
        }
    }
}

/// A unit's step that opens an object: its first `compute()` continues as `child` reading
/// `object`, and its second finishes. The child holds whatever keeps the object registered.
pub struct OpenStep {
    open: Option<(ObjectId, Box<dyn Step>)>,
}

impl OpenStep {
    /// Continues as `child`, reading `object`.
    pub fn new(object: ObjectId, child: Box<dyn Step>) -> Self {
        Self {
            open: Some((object, child)),
        }
    }
}

impl IoConsumer for OpenStep {
    fn set_io_result(&mut self, request: IoRequestId, _result: BufferHandle) {
        vortex_panic!("an open step requests nothing, but got {request:?}");
    }
}

impl Step for OpenStep {
    fn state(&self) -> State {
        if self.open.is_some() {
            State::NeedsCompute
        } else {
            State::Done
        }
    }

    fn compute(&mut self) -> VortexResult<StepOutput> {
        Ok(match self.open.take() {
            Some((object, child)) => StepOutput::Open(object, child),
            None => StepOutput::Done,
        })
    }
}
