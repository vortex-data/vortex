// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scripted steps, morsels, and a recording IO pump for worker tests.
//!
//! A scripted object follows its script exactly and panics when the worker calls it against the
//! protocol, so a worker bug becomes a test failure that names the script position.

use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::LazyLock;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;

use futures::Stream;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::request::ByteRead;
use vortex_io::request::IoBatch;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_io::request::IoScheduler;
use vortex_io::request::ObjectId;
use vortex_io::request::ObjectIdentity;
use vortex_io::request::ObjectSpec;
use vortex_io::request::ReadResult;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::exec::ExhaustedFlag;
use crate::exec::RowLimit;
use crate::planning::morsel::Morsel;
use crate::planning::morsel::MorselOutput;
use crate::planning::step::State;
use crate::planning::step::Step;
use crate::planning::step::StepOutput;
use crate::planning::step::WorkScope;
use crate::planning::unit::UnitPlan;
use crate::planning::unit::WorkRange;
use crate::planning::work::Work;
use crate::planning::worker::Worker;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Shared record of the calls the driver made, as readable one-line events.
#[derive(Clone, Default)]
pub struct Log(Arc<Mutex<Vec<String>>>);

impl Log {
    fn push(&self, event: String) {
        self.0.lock().push(event);
    }

    pub fn events(&self) -> Vec<String> {
        self.0.lock().clone()
    }
}

/// One action in a scripted scan step.
///
/// Each action except `Await` and `Wait` produces one `compute()` output.
pub enum StepAction {
    Done,
    Continue,
    /// Publishes the batch and goes straight on to the next step.
    NeedsIO(IoBatch),
    Step(WorkScope, Vec<StepAction>),
    Morsel(WorkScope, Vec<MorselStep>),
    /// Publishes the batch, then waits until every request in it is delivered.
    Io(IoBatch),
    /// Waits for requests an earlier `NeedsIO` step published.
    Await(Vec<IoRequestId>),
    /// Reports `Waiting` without having published anything.
    Wait,
    /// Runs the closure, then continues.
    Call(Box<dyn FnOnce() + Send>),
}

/// One scripted morsel step.
pub enum MorselStep {
    Compute(MorselOutput),
    /// Publishes the batch, then waits until every request in it is delivered.
    Io(IoBatch),
}

/// The ids a waiting step still expects.
struct Pending(Vec<IoRequestId>);

impl Pending {
    fn of(batch: &IoBatch) -> Self {
        Self(batch.iter().map(|request| request.request).collect())
    }

    /// Removes a delivered id and returns whether the step has everything it waited for.
    fn deliver(&mut self, name: &str, position: usize, request: IoRequestId) -> bool {
        let index = self
            .0
            .iter()
            .position(|pending| *pending == request)
            .unwrap_or_else(|| {
                panic!("{name}: delivery of unknown request {request:?} at step {position}")
            });
        self.0.remove(index);
        self.0.is_empty()
    }
}

pub struct ScriptedStep {
    name: &'static str,
    script: Vec<StepAction>,
    position: usize,
    /// What the step at `position` waits for, once it has published or received something.
    pending: Option<Pending>,
    log: Log,
}

impl ScriptedStep {
    pub fn new(name: &'static str, script: Vec<StepAction>, log: &Log) -> Self {
        Self {
            name,
            script,
            position: 0,
            pending: None,
            log: log.clone(),
        }
    }

    /// A fresh scripted step, boxed as the driver takes it.
    pub fn boxed(name: &'static str, script: Vec<StepAction>, log: &Log) -> Box<dyn Step> {
        Box::new(Self::new(name, script, log))
    }
}

impl IoConsumer for ScriptedStep {
    fn set_io_result(&mut self, request: IoRequestId, _result: BufferHandle) {
        self.log
            .push(format!("deliver {} {}", self.name, request.0));
        let position = self.position;
        if let Some(StepAction::Await(ids)) = self.script.get(position)
            && self.pending.is_none()
        {
            self.pending = Some(Pending(ids.clone()));
        }
        let Some(pending) = self.pending.as_mut() else {
            panic!(
                "{}: unexpected delivery at script step {position}",
                self.name
            );
        };
        if pending.deliver(self.name, position, request) {
            self.pending = None;
            self.position += 1;
        }
    }
}

impl Step for ScriptedStep {
    fn state(&self) -> State {
        match self.script.get(self.position) {
            None => State::Done,
            Some(StepAction::Io(_)) if self.pending.is_none() => State::NeedsCompute,
            Some(StepAction::Io(_) | StepAction::Await(_) | StepAction::Wait) => State::Waiting,
            Some(_) => State::NeedsCompute,
        }
    }

    fn compute(&mut self) -> VortexResult<StepOutput> {
        let position = self.position;
        if let Some(StepAction::Io(batch)) = self.script.get(position) {
            assert!(
                self.pending.is_none(),
                "{}: compute called while script step {position} waits for IO",
                self.name
            );
            self.log.push(format!("publish {}", self.name));
            // A batch with nothing to wait for is left for the driver to reject.
            self.pending = Some(Pending::of(batch));
            return Ok(StepOutput::NeedsIO(batch.clone()));
        }
        self.log.push(format!("compute {}", self.name));
        self.position += 1;
        let Some(slot) = self.script.get_mut(position) else {
            panic!("{}: compute past the end of the script", self.name);
        };
        let step = std::mem::replace(slot, StepAction::Done);
        Ok(match step {
            StepAction::Done => StepOutput::Done,
            StepAction::Continue => StepOutput::Continue,
            StepAction::Call(call) => {
                call();
                StepOutput::Continue
            }
            StepAction::NeedsIO(batch) => StepOutput::NeedsIO(batch),
            StepAction::Step(scope, script) => {
                StepOutput::Step(scope, Self::boxed("child", script, &self.log))
            }
            StepAction::Morsel(scope, script) => StepOutput::Morsel(
                scope,
                Box::new(ScriptedMorsel::new("morsel", script, &self.log)),
            ),
            StepAction::Io(_) | StepAction::Await(_) | StepAction::Wait => panic!(
                "{}: compute called while script step {position} waits for IO",
                self.name
            ),
        })
    }
}

pub struct ScriptedMorsel {
    name: &'static str,
    script: Vec<MorselStep>,
    position: usize,
    pending: Option<Pending>,
    log: Log,
}

impl ScriptedMorsel {
    pub fn new(name: &'static str, script: Vec<MorselStep>, log: &Log) -> Self {
        Self {
            name,
            script,
            position: 0,
            pending: None,
            log: log.clone(),
        }
    }
}

impl IoConsumer for ScriptedMorsel {
    fn set_io_result(&mut self, request: IoRequestId, _result: BufferHandle) {
        self.log
            .push(format!("deliver {} {}", self.name, request.0));
        let position = self.position;
        let Some(pending) = self.pending.as_mut() else {
            panic!(
                "{}: unexpected delivery at script step {position}",
                self.name
            );
        };
        if pending.deliver(self.name, position, request) {
            self.pending = None;
            self.position += 1;
        }
    }
}

impl Morsel for ScriptedMorsel {
    fn state(&self) -> State {
        match self.script.get(self.position) {
            None => State::Done,
            Some(MorselStep::Io(_)) if self.pending.is_some() => State::Waiting,
            Some(_) => State::NeedsCompute,
        }
    }

    fn compute(&mut self) -> VortexResult<MorselOutput> {
        let position = self.position;
        match self.script.get_mut(position) {
            Some(MorselStep::Io(batch)) => {
                assert!(
                    self.pending.is_none(),
                    "{}: compute called while script step {position} waits for IO",
                    self.name
                );
                let batch = batch.clone();
                self.log.push(format!("publish {}", self.name));
                self.pending = Some(Pending::of(&batch));
                Ok(MorselOutput::NeedsIO(batch))
            }
            Some(MorselStep::Compute(output)) => {
                self.log.push(format!("compute {}", self.name));
                self.position += 1;
                Ok(std::mem::replace(output, MorselOutput::Done))
            }
            None => panic!("{}: compute past the end of the script", self.name),
        }
    }
}

#[derive(Clone)]
enum Canned {
    Bytes(ByteBuffer),
    Fail(String),
}

/// The order in which [`RecordingIo::pump`] completes the reads it takes.
#[derive(Clone, Copy, Default)]
pub enum Order {
    /// Oldest demand first.
    #[default]
    Fifo,
    /// Newest demand first, so a batch and concurrently parked items complete in reverse.
    Lifo,
}

/// A scheduler with one object, whose reads a test performs synchronously from canned buffers
/// keyed by offset. It records the reads it performs, in the order the scheduler formed them.
pub struct RecordingIo {
    scheduler: Arc<IoScheduler>,
    object: ObjectId,
    canned: Mutex<HashMap<u64, Canned>>,
    performed: Mutex<Vec<ByteRead>>,
    /// The location of each performed read's object.
    performed_on: Mutex<Vec<Arc<str>>>,
    order: Order,
}

impl Default for RecordingIo {
    fn default() -> Self {
        Self::with_order(Order::Fifo)
    }
}

impl RecordingIo {
    pub fn lifo() -> Self {
        Self::with_order(Order::Lifo)
    }

    fn with_order(order: Order) -> Self {
        let scheduler = IoScheduler::new();
        let object = scheduler.register(ObjectSpec {
            identity: ObjectIdentity::unique("recording"),
            open: None,
            concurrency: usize::MAX,
            coalesce: None,
            len: None,
        });
        Self {
            scheduler,
            object,
            canned: Mutex::default(),
            performed: Mutex::default(),
            performed_on: Mutex::default(),
            order,
        }
    }

    pub fn scheduler(&self) -> &Arc<IoScheduler> {
        &self.scheduler
    }

    /// Answers a read at `offset` with `bytes`.
    pub fn canned_bytes(&self, offset: u64, bytes: ByteBuffer) {
        self.canned.lock().insert(offset, Canned::Bytes(bytes));
    }

    pub fn fail(&self, offset: u64, message: &str) {
        self.canned
            .lock()
            .insert(offset, Canned::Fail(message.to_string()));
    }

    pub fn performed(&self) -> Vec<ByteRead> {
        self.performed.lock().clone()
    }

    /// The location of the object of each read performed, in order.
    pub fn performed_on(&self) -> Vec<Arc<str>> {
        self.performed_on.lock().clone()
    }

    /// Performs every read the scheduler forms now, and returns how many.
    pub fn pump(&self) -> usize {
        let mut reads = Vec::new();
        self.scheduler.take_reads(usize::MAX, &mut reads);
        self.performed
            .lock()
            .extend(reads.iter().map(|read| read.read));
        self.performed_on
            .lock()
            .extend(reads.iter().map(|read| Arc::clone(&read.identity.location)));
        if matches!(self.order, Order::Lifo) {
            reads.reverse();
        }
        let count = reads.len();
        for read in reads {
            let offset = match read.read {
                ByteRead::Range { offset, .. } => Some(offset),
                ByteRead::Suffix { .. } => None,
            };
            let result = match offset.and_then(|offset| self.canned.lock().get(&offset).cloned()) {
                Some(Canned::Bytes(bytes)) => Ok(ReadResult::bytes(BufferHandle::new_host(bytes))),
                Some(Canned::Fail(message)) => Err(vortex_err!("{message}")),
                None => Err(vortex_err!("no canned answer for {:?}", read.read)),
            };
            self.scheduler.complete(read.id, result);
        }
        count
    }

    /// A worker over `steps`, one unit each, reading this source's object.
    pub fn worker(&self, steps: Vec<Box<dyn Step>>, ordered: bool) -> Worker {
        let work = Work::new(self.range(steps), ExhaustedFlag::new());
        Worker::new(work, &self.scheduler, RowLimit::new(None), ordered)
    }

    /// A range of one unit per step, reading this source's object.
    pub fn range(&self, steps: Vec<Box<dyn Step>>) -> WorkRange {
        let units = u32::try_from(steps.len()).expect("few scripted units");
        WorkRange::new(
            Some(self.object),
            Arc::new(ScriptedUnits::new(steps)),
            0..units,
        )
    }

    /// Polls `worker` once, performing the reads it waits for until it returns something.
    pub fn next(&self, worker: &mut Worker) -> Option<VortexResult<ArrayRef>> {
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            match Pin::new(&mut *worker).poll_next(&mut cx) {
                Poll::Ready(next) => return next,
                Poll::Pending => {
                    if self.pump() == 0 {
                        return Some(Err(vortex_err!("the worker waits with nothing to read")));
                    }
                }
            }
        }
    }

    /// Drains `worker`, returning its batches in the order it returned them.
    pub fn drain(&self, worker: &mut Worker) -> VortexResult<Vec<ArrayRef>> {
        let mut batches = Vec::new();
        while let Some(batch) = self.next(worker) {
            batches.push(batch?);
        }
        Ok(batches)
    }

    /// Runs a single `root` to completion, returning batches in emission order.
    pub fn run(&self, root: Box<dyn Step>) -> VortexResult<Vec<ArrayRef>> {
        self.drain(&mut self.worker(vec![root], false))
    }
}

/// One unit per scripted step, each of weight one, whose steps can be claimed once.
pub struct ScriptedUnits(Mutex<Vec<Option<Box<dyn Step>>>>);

impl ScriptedUnits {
    pub fn new(steps: Vec<Box<dyn Step>>) -> Self {
        Self(Mutex::new(steps.into_iter().map(Some).collect()))
    }
}

impl UnitPlan for ScriptedUnits {
    fn step(&self, unit: u32) -> Option<(WorkScope, Box<dyn Step>)> {
        let step = self.0.lock()[unit as usize]
            .take()
            .unwrap_or_else(|| panic!("unit {unit} claimed twice"));
        Some((scope(u64::from(unit)..u64::from(unit) + 1), step))
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        u64::from(units.end - units.start)
    }

    fn expands(&self) -> bool {
        false
    }
}

/// A small non-nullable `u32` array of `n` rows.
pub fn array_of(n: u64) -> ArrayRef {
    PrimitiveArray::from_iter(0..u32::try_from(n).expect("small test array")).into_array()
}

/// An execution context over a bare array session, for `assert_arrays_eq!`.
pub fn ctx() -> ExecutionCtx {
    SESSION.create_execution_ctx()
}

pub fn scope(rows: Range<u64>) -> WorkScope {
    WorkScope {
        file_ordinal: 0,
        rows,
    }
}
