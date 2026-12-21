// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Drives a prepared scan on the session's runtime.
//!
//! A planner says what it needs: compute, or reads. This driver decides where each runs. It
//! composes the planners over a [`PreparedScan`], the pruning plans first when the scan has a
//! filter and the chunks of the rows they keep after, and runs them on planning runs it owns:
//! the root run stepped on `spawn_cpu` tasks as the stream is polled, each spawned chunk on a
//! task of its own, up to the concurrency, or on the root run when driving chunks inline. Each
//! root reads through its own IO session. Per-batch output mapping runs on the task that
//! produced the batch, beside the scan's other chunks.

use std::future;
use std::sync::Arc;
use std::task::Poll;

use async_lock::Semaphore;
use async_lock::SemaphoreGuardArc;
use futures::SinkExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::channel::mpsc;
use futures::future::Either;
use futures::stream;
use futures::stream::BoxStream;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::request::IoService;
use vortex_io::runtime::Handle;
use vortex_mask::Mask;

use crate::planning::driver::Progress;
use crate::planning::driver::Run;
use crate::planning::planner::Planner;
use crate::planning::planner::WorkScope;
use crate::prepare::ChunkPlanner;
use crate::prepare::PreparedScan;
use crate::prepare::PrunePlanner;
use crate::prepare::RowLimit;
use crate::prepare::ScanBuilder;

/// Runs a scan on the session's runtime.
pub struct ScanDriver {
    handle: Handle,
    concurrency: usize,
    budget: Option<ChunkBudget>,
    ordered: bool,
    /// EXPERIMENT: whether a limited scan's stream ends when its last row is delivered.
    limit_stop: bool,
    /// EXPERIMENT: the chunks a limited scan starts with in flight, doubling as they end.
    limit_ramp: Option<RampPolicy>,
}

/// EXPERIMENT: how a limited scan widens the chunks it has started.
#[derive(Clone, Copy, Debug)]
pub struct RampPolicy {
    /// The chunks started before any has ended.
    pub initial: usize,
    /// The most the chunks started may grow by, as a multiple of the chunks that have ended.
    pub factor: usize,
    /// Whether to start as many chunks as the rows found so far say the limit still needs,
    /// with half as many again, instead of always growing by `factor`.
    pub guided: bool,
}

/// EXPERIMENT: gates the chunks a limited scan starts. It starts few, and each chunk that ends
/// with the limit unspent raises how many may have started, so a scan whose first chunks fill
/// the limit never starts the rest.
#[derive(Clone)]
struct Ramp {
    policy: RampPolicy,
    limit: RowLimit,
    window: Arc<Semaphore>,
    /// The chunks allowed to have started, and the chunks that have ended.
    state: Arc<Mutex<(usize, usize)>>,
}

impl Ramp {
    fn new(policy: RampPolicy, limit: RowLimit) -> Self {
        let initial = policy.initial.max(1);
        Self {
            policy,
            limit,
            window: Arc::new(Semaphore::new(initial)),
            state: Arc::new(Mutex::new((initial, 0))),
        }
    }

    /// Waits until the chunk may start.
    async fn enter(self) -> Widen {
        self.window.acquire_arc().await.forget();
        Widen { ramp: self }
    }
}

/// Held by a running chunk: dropping it raises the chunks that may have started.
struct Widen {
    ramp: Ramp,
}

impl Drop for Widen {
    fn drop(&mut self) {
        let ramp = &self.ramp;
        let mut state = ramp.state.lock();
        let (allowed, done) = &mut *state;
        *done += 1;
        let target = if ramp.limit.is_spent() {
            // Chunks still waiting end at their first step: let them all through.
            allowed.saturating_add(1 << 20)
        } else {
            let grown = done.saturating_mul(ramp.policy.factor.max(2));
            let found = ramp.limit.granted();
            let target = if ramp.policy.guided && found > 0 {
                // The chunks the limit needs at the rows found per chunk so far, and half again.
                let needed = (ramp.limit.rows() as f64 * 1.5 * *done as f64 / found as f64).ceil();
                (needed as usize).min(grown)
            } else {
                grown
            };
            target.max(*done + 1)
        };
        if target > *allowed {
            ramp.window.add_permits(target - *allowed);
            *allowed = target;
        }
    }
}

/// A bound on the chunks in flight that the scans of several drivers share, so a scan with more
/// work left can use the slots the others leave idle.
#[derive(Clone)]
pub struct ChunkBudget {
    chunks: usize,
    slots: Arc<Semaphore>,
}

impl ChunkBudget {
    /// A budget of `chunks` chunks in flight at once.
    pub fn new(chunks: usize) -> Self {
        Self {
            chunks,
            slots: Arc::new(Semaphore::new(chunks)),
        }
    }
}

impl ScanDriver {
    /// A driver spawning on `handle`, with at most `concurrency` chunks in flight at once, whatever
    /// the machine's core count. If `concurrency` is zero, chunks run inline on the root run,
    /// which interleaves every chunk's reads. When `ordered`, the driver holds batches until the
    /// scan is done and yields them in row order.
    pub fn new(handle: Handle, concurrency: usize, ordered: bool) -> Self {
        Self {
            handle,
            concurrency,
            budget: None,
            ordered,
            limit_stop: true,
            limit_ramp: None,
        }
    }

    /// EXPERIMENT: whether a limited scan's stream ends as soon as its last row is delivered,
    /// dropping the chunks still running. On by default.
    pub fn with_limit_stop(mut self, stop: bool) -> Self {
        self.limit_stop = stop;
        self
    }

    /// EXPERIMENT: starts a limited scan with few chunks, widening as they end without filling
    /// the limit, up to the driver's concurrency.
    pub fn with_limit_ramp(mut self, policy: Option<RampPolicy>) -> Self {
        self.limit_ramp = policy;
        self
    }

    /// A driver spawning on `handle` whose chunks take their slots from `budget`, shared with
    /// every other driver holding it. Each driver can also always run one chunk of its own, so a
    /// scan whose output is not being read cannot hold up the others.
    pub fn with_budget(handle: Handle, budget: ChunkBudget, ordered: bool) -> Self {
        Self {
            handle,
            concurrency: budget.chunks + 1,
            budget: Some(budget),
            ordered,
            limit_stop: true,
            limit_ramp: None,
        }
    }

    /// Prepares `builder` where compute runs, composes its planners, and streams their batches.
    /// Preparation errors are the stream's first item.
    pub fn run(
        self,
        builder: impl Into<ScanBuilder>,
    ) -> BoxStream<'static, VortexResult<ArrayRef>> {
        self.run_mapped(builder, Ok)
    }

    /// Prepares and runs a scan, applying `map_fn` to each batch on the worker producing it.
    ///
    /// Output adapters can perform per-batch work here so it runs alongside the scan's other
    /// chunks instead of on the single task polling the output stream. Mapping errors are
    /// yielded through that stream.
    pub fn run_mapped<A: Send + 'static>(
        self,
        builder: impl Into<ScanBuilder>,
        map_fn: impl Fn(ArrayRef) -> VortexResult<A> + Send + Sync + 'static,
    ) -> BoxStream<'static, VortexResult<A>> {
        let mut builder = builder.into();
        let handle = self.handle.clone();
        stream::once(async move {
            builder.resolve_io().await?;
            handle
                .spawn_cpu(move || {
                    let scan = builder.prepare()?;
                    VortexResult::Ok(self.run_prepared(scan, map_fn))
                })
                .await
        })
        .try_flatten()
        .boxed()
    }

    /// Runs an already prepared scan, applying `map_fn` on the task that produced each batch.
    /// Use this when preparation errors must be reported before returning the stream.
    pub fn run_prepared<A: Send + 'static>(
        self,
        scan: PreparedScan,
        map_fn: impl Fn(ArrayRef) -> VortexResult<A> + Send + Sync + 'static,
    ) -> BoxStream<'static, VortexResult<A>> {
        let scan = Arc::new(scan);
        let map_fn: MapFn<A> = Arc::new(map_fn);
        let in_flight = self.concurrency;
        let inline = in_flight == 0;
        let scope = WorkScope {
            file_ordinal: 0,
            rows: scan.rows().clone(),
        };
        let io = scan.io();
        let root = compose(&scan);
        let limit = scan.limit().cloned();
        // Without a filter the chunk planner grants the rows in order as it emits chunks, so it
        // never starts one the limit does not need: there is nothing to hold back.
        let ramp = limit
            .clone()
            .zip(self.limit_ramp)
            .filter(|_| scan.filter.is_some())
            .map(|(limit, policy)| Ramp::new(policy, limit));
        let (chunk_handle, chunk_io, chunk_map) =
            (self.handle.clone(), Arc::clone(&io), Arc::clone(&map_fn));
        let slots = self
            .budget
            .map(|budget| (Arc::new(Semaphore::new(1)), budget.slots));
        let batches = run_stream(self.handle, root, scope, io, map_fn, inline)
            .map_ok(move |yielded| match yielded {
                Yielded::Batch(start, rows, batch) => {
                    stream::once(future::ready(Ok((start, rows, batch)))).boxed()
                }
                Yielded::Spawn(scope, chunk) => {
                    let (handle, io, map_fn) = (
                        chunk_handle.clone(),
                        Arc::clone(&chunk_io),
                        Arc::clone(&chunk_map),
                    );
                    let (slots, ramp) = (slots.clone(), ramp.clone());
                    if slots.is_none() && ramp.is_none() {
                        return chunk_stream(&handle, chunk, scope, io, map_fn);
                    }
                    stream::once(async move {
                        let widen = match ramp {
                            Some(ramp) => Some(ramp.enter().await),
                            None => None,
                        };
                        let slot = match slots {
                            Some((own, shared)) => Some(acquire_slot(own, shared).await),
                            None => None,
                        };
                        chunk_stream(&handle, chunk, scope, io, map_fn).map(move |batch| {
                            let _ = (&slot, &widen);
                            batch
                        })
                    })
                    .flatten()
                    .boxed()
                }
            })
            .try_flatten_unordered(in_flight);
        // The prepared scan holds the file's shared cache: keep it until the stream ends, so
        // scans of the file that start meanwhile find it.
        let batches = batches.chain(stream::poll_fn(move |_| {
            let _ = &scan;
            Poll::Ready(None)
        }));
        // The planners grant a limit's rows exactly, so the scan is over when they are delivered.
        let batches = match limit {
            Some(limit) if self.limit_stop => until_rows(batches.boxed(), limit.rows()),
            _ => batches.boxed(),
        };
        if !self.ordered {
            return batches.map_ok(|(_, _, batch)| batch).boxed();
        }
        stream::once(async move {
            let mut held: Vec<(u64, usize, A)> = batches.try_collect().await?;
            // Morsels finish in whatever order their reads arrive.
            held.sort_by_key(|(start, ..)| *start);
            VortexResult::Ok(stream::iter(
                held.into_iter().map(|(_, _, batch)| Ok(batch)),
            ))
        })
        .try_flatten()
        .boxed()
    }
}

/// Ends `batches` once they have delivered `rows` rows, without polling for another batch:
/// dropping the stream aborts the chunks still running and clears their reads.
fn until_rows<A: Send + 'static>(
    batches: BoxStream<'static, VortexResult<(u64, usize, A)>>,
    rows: u64,
) -> BoxStream<'static, VortexResult<(u64, usize, A)>> {
    stream::unfold((batches, rows), |(mut batches, remaining)| async move {
        if remaining == 0 {
            return None;
        }
        let batch = batches.next().await?;
        let remaining = match &batch {
            Ok((_, rows, _)) => remaining.saturating_sub(*rows as u64),
            Err(_) => remaining,
        };
        Some((batch, (batches, remaining)))
    })
    .boxed()
}

/// Waits for a slot to run a chunk in: the driver's own slot or one from the shared budget,
/// whichever frees first. The chunk holds it until it ends.
async fn acquire_slot(own: Arc<Semaphore>, shared: Arc<Semaphore>) -> SemaphoreGuardArc {
    if let Some(slot) = own.try_acquire_arc().or_else(|| shared.try_acquire_arc()) {
        return slot;
    }
    match futures::future::select(Box::pin(own.acquire_arc()), Box::pin(shared.acquire_arc())).await
    {
        Either::Left((slot, _)) | Either::Right((slot, _)) => slot,
    }
}

/// The planners of a scan, composed: with a filter, its pruning plans first over the whole scan,
/// continuing into the chunks of the rows they keep; without, the chunks directly.
fn compose(scan: &Arc<PreparedScan>) -> Box<dyn Planner> {
    let rows = scan.rows().clone();
    let chunks = {
        let scan = Arc::clone(scan);
        let rows = rows.clone();
        move |kept: Option<Mask>| -> Box<dyn Planner> {
            let selection = scan.selection().clone();
            Box::new(ChunkPlanner::new(scan, rows, selection, kept))
        }
    };
    if scan.filter().is_some() {
        Box::new(PrunePlanner::new(Arc::clone(scan), rows, Box::new(chunks)))
    } else {
        chunks(None)
    }
}

/// A mapping applied to each batch on the task that produced it.
type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

/// What the root run's stream yields: a mapped batch with the row it starts at, or a chunk a
/// planner of the run spawned.
enum Yielded<A> {
    Batch(u64, usize, A),
    Spawn(WorkScope, Box<dyn Planner>),
}

/// One CPU step of a run, taken on a `spawn_cpu` task with the run.
enum Step<A> {
    Batch(u64, usize, A),
    Spawn(WorkScope, Box<dyn Planner>),
    RootDone,
    Idle,
    Waiting,
}

/// The state of the root run's stream.
struct RunState<A> {
    handle: Handle,
    /// Taken while a CPU step runs on its task and put back with its result.
    run: Option<Run>,
    /// Each root owns a session that the run clears when the root retires.
    io: Arc<dyn IoService>,
    map_fn: MapFn<A>,
    /// Whether a spawned chunk runs on this run, as another root, instead of being yielded.
    inline: bool,
}

/// Runs `root` over `scope` on a planning run of its own, reading through `io`, each CPU step
/// on a `spawn_cpu` task, and yields its mapped batches and, unless `inline`, the chunks it
/// spawns.
fn run_stream<A: Send + 'static>(
    handle: Handle,
    root: Box<dyn Planner>,
    scope: WorkScope,
    io: Arc<dyn IoService>,
    map_fn: MapFn<A>,
    inline: bool,
) -> BoxStream<'static, VortexResult<Yielded<A>>> {
    let mut run = Run::new();
    run.admit(root, scope, io.session());
    let state = RunState {
        handle,
        run: Some(run),
        io,
        map_fn,
        inline,
    };
    stream::try_unfold(state, |mut state| async move {
        loop {
            let run = state
                .run
                .take()
                .ok_or_else(|| vortex_err!("the scan's run is missing"))?;
            let map_fn = Arc::clone(&state.map_fn);
            let (run, step) = state
                .handle
                .spawn_cpu(move || {
                    let mut run = run;
                    let step = run.advance().and_then(|progress| {
                        Ok(match progress {
                            Progress::Batch(batch) => {
                                let rows = batch.array.len();
                                Step::Batch(batch.scope.rows.start, rows, map_fn(batch.array)?)
                            }
                            Progress::Spawn(scope, child) => Step::Spawn(scope, child),
                            Progress::RootDone(_) => Step::RootDone,
                            Progress::Idle => Step::Idle,
                            Progress::Waiting => Step::Waiting,
                        })
                    });
                    (run, step)
                })
                .await;
            let run = state.run.insert(run);
            match step? {
                Step::Batch(start, rows, batch) => {
                    return Ok(Some((Yielded::Batch(start, rows, batch), state)));
                }
                Step::Spawn(scope, child) if state.inline => {
                    run.admit(child, scope, state.io.session());
                }
                Step::Spawn(scope, child) => {
                    return Ok(Some((Yielded::Spawn(scope, child), state)));
                }
                Step::RootDone if run.live_roots() > 0 => {}
                Step::RootDone | Step::Idle => return Ok(None),
                Step::Waiting => future::poll_fn(|cx| run.poll_completion(cx)).await?,
            }
        }
    })
    .boxed()
}

/// Runs a spawned chunk's `root` over `scope` on a planning run of its own, on one task that
/// drives the run to its end and awaits only its reads, and yields its mapped batches with the
/// row each starts at. A planner the chunk spawns in turn runs as another root of the same run.
fn chunk_stream<A: Send + 'static>(
    handle: &Handle,
    root: Box<dyn Planner>,
    scope: WorkScope,
    io: Arc<dyn IoService>,
    map_fn: MapFn<A>,
) -> BoxStream<'static, VortexResult<(u64, usize, A)>> {
    let (mut send, recv) = mpsc::channel(1);
    let task = handle.spawn(async move {
        let mut run = Run::new();
        run.admit(root, scope, io.session());
        loop {
            match run.advance()? {
                Progress::Batch(batch) => {
                    let start = batch.scope.rows.start;
                    let rows = batch.array.len();
                    let batch = map_fn(batch.array);
                    let failed = batch.is_err();
                    if send
                        .send(batch.map(|batch| (start, rows, batch)))
                        .await
                        .is_err()
                        || failed
                    {
                        return Ok(());
                    }
                }
                Progress::Spawn(scope, child) => {
                    run.admit(child, scope, io.session());
                }
                Progress::RootDone(_) if run.live_roots() > 0 => {}
                Progress::RootDone(_) | Progress::Idle => return Ok(()),
                Progress::Waiting => future::poll_fn(|cx| run.poll_completion(cx)).await?,
            }
        }
    });
    let errors = stream::once(task)
        .filter_map(|result: VortexResult<()>| future::ready(result.err().map(Err)));
    stream::select(recv, errors).boxed()
}

#[cfg(test)]
mod tests;
