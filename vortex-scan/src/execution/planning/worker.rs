// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The single-partition driver: a stream that claims units of a [`Work`] and runs their planners.
//!
//! A worker computes on the thread that polls it and spawns nothing. Its live planners and morsels
//! are run in key order, a depth-first preorder: a unit's key comes from its claim, a child's from
//! its parent, so a parent's continuation follows its emitted child's entire subtree. Waiting work
//! is skipped and regains its priority when a read it waits for completes.
//!
//! A worker claims a unit when none of its planners can compute and, if it is already running one,
//! the bytes it holds are below its read-ahead, [`DEFAULT_READ_AHEAD_BYTES`] unless the scan sets
//! one, fewer than [`MAX_LIVE_CLAIMS`] of its units are running, and the work has an unclaimed
//! unit for every worker. So its reads run ahead of its compute by a bounded amount, and the units
//! it has not claimed, the last ones above all, stay where other workers can take them. It
//! returns `Pending` only in a pass where nothing could compute and the session's completions, or
//! the work's claims when nothing is live, were `Pending`, so its waker is registered wherever it
//! waits. Its submits and releases are staged in its session and flushed before every return, so
//! a host's drain after the poll sees a whole pass's demand, applied with one lock per object.
//!
//! A worker given a [`Liveness`] has each item it runs claim its scope's rows there while the
//! item is live, narrowed to the item's remaining rows after each step, so values pinned to rows
//! no live item needs are dropped.
//!
//! An ordered worker returns its batches in key order, holding a batch until no live item or
//! unclaimed unit of its own could produce an earlier one. One stream of a scan is then in row
//! order; several streams of one scan are not ordered among themselves.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;

use futures::Stream;
use vortex_array::ArrayRef;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_io::request::Completion;
use vortex_io::request::IoBatch;
use vortex_io::request::IoIntent;
use vortex_io::request::IoOwnerId;
use vortex_io::request::IoRequestId;
use vortex_io::request::IoScheduler;
use vortex_io::request::IoScope;
use vortex_io::request::IoSession;
use vortex_io::request::ObjectId;
use vortex_io::request::ReadResult;
use vortex_utils::aliases::hash_map::Entry;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use super::liveness::Liveness;
use super::liveness::RowClaim;
use super::work::Claim;
use super::work::Pending;
use super::work::Work;
use super::work::WorkerId;
use crate::exec::RowLimit;
use crate::planning::morsel::Morsel;
use crate::planning::morsel::MorselOutput;
use crate::planning::planner::Planner;
use crate::planning::planner::PlannerOutput;
use crate::planning::planner::State;
use crate::planning::planner::WorkScope;

/// The bytes a worker's reads may hold, in flight or delivered, before it stops claiming units,
/// unless its scan sets its own read-ahead.
pub(crate) const DEFAULT_READ_AHEAD_BYTES: u64 = 32 << 20;

/// The claimed units a worker may run at once. Read-ahead bounds the bytes of what a worker runs;
/// this bounds the units, so units that read almost nothing, such as parts waiting on one shared
/// zone map or the footers of a table's tiny files, cannot let one worker claim, and open, a
/// scan's units before the other workers join.
///
/// Chosen from measurement, as the smallest cap that hides reads: one claim loses 1.5-2.5x to
/// develop under 20 ms of injected store latency (TPC-H SF10 q1, q6, q14 on DataFusion), four
/// matches or beats develop there (q6 100 vs 142 ms, q14 200 vs 198, q1 439 vs 432), and on NVMe
/// four costs at most a few percent over one. 64 ran DuckDB SF1 q1 in 19.7 ms against 11.6 at
/// four. The bound that generalises is bytes in flight against the store's latency; this cap
/// stands in for it until a measured rule holds on every host.
pub(crate) const MAX_LIVE_CLAIMS: usize = 4;

/// Visits between polls of the session's completions while work stays runnable.
const IO_POLL_INTERVAL: usize = 64;

enum Kind {
    Planner(Box<dyn Planner>),
    Morsel(Box<dyn Morsel>),
}

enum Output {
    Planner(PlannerOutput),
    Morsel(MorselOutput),
}

/// One live planner or morsel of a worker.
struct Item {
    id: IoOwnerId,
    scope: WorkScope,
    kind: Kind,
    /// The object the item's chain reads.
    object: Option<ObjectId>,
    /// Held while the chain of a claimed unit of an expanding plan is live.
    pending: Option<Arc<Pending>>,
    /// Held while the chain of a claimed unit is live.
    claim: Arc<LiveClaim>,
    /// The item's key: its claim's key, or its parent's priority when it was emitted.
    path: Vec<u64>,
    /// Children emitted so far. The item's continuation sorts after every one of them.
    next_child: u64,
    /// Published fetches not yet delivered.
    outstanding: HashSet<IoRequestId>,
    /// The rows this item may still touch, when its worker tracks liveness. Dropping the item
    /// releases them.
    rows: Option<RowClaim>,
}

impl Item {
    fn priority(&self) -> Vec<u64> {
        let mut priority = self.path.clone();
        priority.push(self.next_child);
        priority
    }

    fn child_path(&mut self) -> Vec<u64> {
        let path = self.priority();
        self.next_child += 1;
        path
    }

    fn state(&self) -> State {
        match &self.kind {
            Kind::Planner(planner) => planner.state(),
            Kind::Morsel(morsel) => morsel.state(),
        }
    }

    fn deliver(&mut self, request: IoRequestId, result: ReadResult) -> VortexResult<()> {
        if !self.outstanding.remove(&request) {
            vortex_bail!(
                "completion for {request:?} of {:?}, which is not outstanding",
                self.id
            );
        }
        match &mut self.kind {
            Kind::Planner(planner) => planner.set_io_read(request, result),
            Kind::Morsel(morsel) => morsel.set_io_read(request, result),
        }
        Ok(())
    }

    /// The item `kind` emitted over `scope`, claiming its rows in `liveness`.
    fn child(
        &mut self,
        id: IoOwnerId,
        scope: WorkScope,
        kind: Kind,
        liveness: Option<&Liveness>,
    ) -> Box<Self> {
        Box::new(Self {
            id,
            rows: liveness.map(|liveness| liveness.claim(scope.rows.clone())),
            scope,
            kind,
            object: self.object,
            pending: self.pending.clone(),
            claim: Arc::clone(&self.claim),
            path: self.child_path(),
            next_child: 0,
            outstanding: HashSet::default(),
        })
    }

    /// Narrows the item's row claim to the rows it reports it may still touch.
    fn narrow(&mut self) -> VortexResult<()> {
        let Some(claim) = &mut self.rows else {
            return Ok(());
        };
        let remaining = match &self.kind {
            Kind::Planner(planner) => planner.remaining_rows(),
            Kind::Morsel(morsel) => morsel.remaining_rows(),
        };
        let Some(rows) = remaining else {
            return Ok(());
        };
        let claimed = claim.rows();
        if rows == *claimed {
            return Ok(());
        }
        if rows.start > rows.end || rows.start < claimed.start || rows.end > claimed.end {
            vortex_bail!(
                "work for scope {:?} reported remaining rows {rows:?} outside its claim {claimed:?}",
                self.scope
            );
        }
        claim.restrict_to(rows);
        Ok(())
    }
}

/// Counts one claimed unit of a worker as running until the unit's chain ends.
struct LiveClaim(Arc<AtomicUsize>);

impl LiveClaim {
    fn new(live: &Arc<AtomicUsize>) -> Arc<Self> {
        live.fetch_add(1, Ordering::Relaxed);
        Arc::new(Self(Arc::clone(live)))
    }
}

impl Drop for LiveClaim {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Runnable items in key order.
#[derive(Default)]
struct ReadyQueue {
    order: BTreeMap<Vec<u64>, IoOwnerId>,
    items: HashMap<IoOwnerId, Box<Item>>,
}

impl ReadyQueue {
    fn insert(&mut self, item: Box<Item>) {
        self.order.insert(item.priority(), item.id);
        self.items.insert(item.id, item);
    }

    fn pop(&mut self) -> Option<Box<Item>> {
        let (_, id) = self.order.pop_first()?;
        self.items.remove(&id)
    }

    fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    fn first_key(&self) -> Option<&Vec<u64>> {
        self.order.keys().next()
    }
}

/// Batches waiting to be returned.
enum Outbox {
    /// Returned as produced.
    Unordered(VecDeque<ArrayRef>),
    /// Returned in key order.
    Ordered(BTreeMap<Vec<u64>, ArrayRef>),
}

/// One stream of an opened scan: claims units of the scan's work and runs their chains.
pub(crate) struct Worker {
    id: WorkerId,
    work: Arc<Work>,
    /// Dropping it removes the demand of every chain this worker ran.
    scope: IoScope,
    io: IoSession,
    queue: ReadyQueue,
    parked: HashMap<IoOwnerId, Box<Item>>,
    completions: Vec<Completion>,
    outbox: Outbox,
    limit: RowLimit,
    /// The bytes this worker's reads may hold before it stops claiming units.
    read_ahead: u64,
    /// This worker's claimed units whose chains are live.
    live_claims: Arc<AtomicUsize>,
    next_owner: u64,
    visits_until_poll: usize,
    finished: bool,
    /// Where this worker's items claim the rows they may still touch, when it tracks liveness.
    liveness: Option<Liveness>,
}

impl Worker {
    /// A worker over `work`, reading through a session of `scheduler`. Reads nothing.
    pub(crate) fn new(
        work: Arc<Work>,
        scheduler: &Arc<IoScheduler>,
        limit: RowLimit,
        ordered: bool,
    ) -> Self {
        Self {
            id: work.add_worker(),
            work,
            scope: scheduler.scope(),
            io: scheduler.session(),
            queue: ReadyQueue::default(),
            parked: HashMap::default(),
            completions: Vec::new(),
            outbox: if ordered {
                Outbox::Ordered(BTreeMap::new())
            } else {
                Outbox::Unordered(VecDeque::new())
            },
            limit,
            read_ahead: DEFAULT_READ_AHEAD_BYTES,
            live_claims: Arc::default(),
            next_owner: 0,
            visits_until_poll: 0,
            finished: false,
            liveness: None,
        }
    }

    /// Has every item this worker runs claim its rows in `liveness` while it is live. Every
    /// worker of one file should report to the same liveness.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "no host tracks liveness yet; its first caller wires it up"
        )
    )]
    pub(crate) fn with_liveness(mut self, liveness: Liveness) -> Self {
        self.liveness = Some(liveness);
        self
    }

    /// Stops claiming units once this worker's reads hold `bytes`.
    pub(crate) fn with_read_ahead(mut self, bytes: u64) -> Self {
        self.read_ahead = bytes;
        self
    }

    fn is_live(&self) -> bool {
        !self.queue.is_empty() || !self.parked.is_empty()
    }

    fn poll_inner(&mut self, cx: &mut Context<'_>) -> Poll<Option<VortexResult<ArrayRef>>> {
        loop {
            if let Some(array) = self.take_output()? {
                return Poll::Ready(Some(Ok(array)));
            }
            if self.limit.is_exhausted() {
                self.work.exhaust();
                return Poll::Ready(None);
            }
            let mut delivered = false;
            if self.visits_until_poll == 0 || self.queue.is_empty() {
                self.visits_until_poll = IO_POLL_INTERVAL;
                match self.io.poll_completions(cx, &mut self.completions) {
                    Poll::Ready(Ok(())) => {
                        self.deliver_completions()?;
                        delivered = true;
                    }
                    Poll::Ready(Err(error)) => return Poll::Ready(Some(Err(error))),
                    Poll::Pending => {}
                }
            }
            if let Some(item) = self.queue.pop() {
                self.visits_until_poll -= 1;
                self.visit(item)?;
                continue;
            }
            if delivered {
                continue;
            }
            let live = self.is_live();
            if !live || self.may_claim_ahead() {
                match self.work.poll_claim(self.id, cx) {
                    Poll::Ready(Some(claim)) => {
                        self.start(claim);
                        continue;
                    }
                    Poll::Ready(None) if !live => {
                        return match self.take_output()? {
                            Some(array) => Poll::Ready(Some(Ok(array))),
                            None => Poll::Ready(None),
                        };
                    }
                    Poll::Ready(None) | Poll::Pending => {}
                }
            }
            return Poll::Pending;
        }
    }

    /// Whether a worker that is running a unit may claim another: its reads hold fewer bytes than
    /// its read-ahead, fewer than [`MAX_LIVE_CLAIMS`] of its units run, and the work has an
    /// unclaimed unit for every worker. A claimed unit cannot be stolen, so claiming ahead at the
    /// end of a scan would leave workers idle while one runs the last units in turn: on TPC-H SF10
    /// q14 that held workers idle for a quarter of their time, and leaving the tail unclaimed ran
    /// q14 in 17.8 ms against 19.1 and q15 in 35.4 against 38.0 (develop 17.4 and 33.8).
    fn may_claim_ahead(&self) -> bool {
        self.io.bytes_held() < self.read_ahead
            && self.live_claims.load(Ordering::Relaxed) < MAX_LIVE_CLAIMS
            && self.work.has_a_unit_per_worker()
    }

    /// Builds the planner of a claimed unit and queues it, unless nothing selects the unit.
    fn start(&mut self, claim: Claim) {
        let Claim {
            range,
            unit,
            key,
            pending,
        } = claim;
        let Some((scope, planner)) = range.plan.planner(unit) else {
            return;
        };
        let id = self.owner();
        let rows = self
            .liveness
            .as_ref()
            .map(|liveness| liveness.claim(scope.rows.clone()));
        self.queue.insert(Box::new(Item {
            id,
            rows,
            scope,
            kind: Kind::Planner(planner),
            object: range.object,
            pending,
            claim: LiveClaim::new(&self.live_claims),
            path: key,
            next_child: 0,
            outstanding: HashSet::default(),
        }));
    }

    fn owner(&mut self) -> IoOwnerId {
        let id = IoOwnerId(self.next_owner);
        self.next_owner += 1;
        id
    }

    /// The next batch to return: any, unordered; ordered, the first held one that no live item or
    /// unclaimed unit of this worker could precede. Trimmed to the row limit.
    fn take_output(&mut self) -> VortexResult<Option<ArrayRef>> {
        loop {
            let array = match &mut self.outbox {
                Outbox::Unordered(ready) => ready.pop_front(),
                Outbox::Ordered(held) => {
                    let Some(first) = held.keys().next() else {
                        return Ok(None);
                    };
                    let precedes = |bound: Option<&Vec<u64>>| bound.is_some_and(|b| b < first);
                    if precedes(self.queue.first_key())
                        || self.parked.values().any(|item| item.priority() < *first)
                        || precedes(self.work.front_key(self.id).as_ref())
                    {
                        return Ok(None);
                    }
                    held.pop_first().map(|(_, array)| array)
                }
            };
            let Some(array) = array else {
                return Ok(None);
            };
            if let Some(array) = self.limit.trim(array)? {
                return Ok(Some(array));
            }
            if self.limit.is_exhausted() {
                return Ok(None);
            }
        }
    }

    fn deliver_completions(&mut self) -> VortexResult<()> {
        for completion in std::mem::take(&mut self.completions) {
            self.complete(completion)?;
        }
        Ok(())
    }

    fn complete(&mut self, completion: Completion) -> VortexResult<()> {
        let Completion {
            owner,
            request,
            result,
        } = completion;
        let result = result?;
        if let Entry::Occupied(mut parked) = self.parked.entry(owner) {
            let item = parked.get_mut();
            item.deliver(request, result)?;
            if item.state() != State::Waiting {
                let item = parked.remove();
                self.queue.insert(item);
            } else if item.outstanding.is_empty() {
                vortex_bail!(
                    "work for scope {:?} waits with no outstanding fetch",
                    item.scope
                );
            }
            return Ok(());
        }
        // An item that published fetches and had CPU work left is still in the queue.
        let Some(item) = self.queue.items.get_mut(&owner) else {
            vortex_bail!("completion for unknown work {owner:?}");
        };
        item.deliver(request, result)
    }

    /// Releases the session's state for `item`, which the caller then drops.
    fn retire(&mut self, item: &Item) {
        self.io.release(item.id);
    }

    fn park(&mut self, item: Box<Item>) -> VortexResult<()> {
        if item.outstanding.is_empty() {
            vortex_bail!(
                "work for scope {:?} waits with no outstanding fetch",
                item.scope
            );
        }
        self.parked.insert(item.id, item);
        Ok(())
    }

    fn settle(&mut self, item: Box<Item>) -> VortexResult<()> {
        match item.state() {
            State::Done => self.retire(&item),
            State::NeedsCompute => self.queue.insert(item),
            State::Waiting => self.park(item)?,
        }
        Ok(())
    }

    /// Computes an item once if it is ready, and settles it otherwise.
    fn visit(&mut self, mut item: Box<Item>) -> VortexResult<()> {
        let output = match &mut item.kind {
            Kind::Planner(planner) => match planner.state() {
                State::NeedsCompute => Output::Planner(planner.compute()?),
                _ => return self.settle(item),
            },
            Kind::Morsel(morsel) => match morsel.state() {
                State::NeedsCompute => Output::Morsel(morsel.compute()?),
                _ => return self.settle(item),
            },
        };
        match output {
            Output::Planner(PlannerOutput::Done) | Output::Morsel(MorselOutput::Done) => {
                self.retire(&item);
            }
            Output::Planner(PlannerOutput::Continue) | Output::Morsel(MorselOutput::Continue) => {
                item.narrow()?;
                self.queue.insert(item);
            }
            Output::Planner(PlannerOutput::NeedsIO(batch))
            | Output::Morsel(MorselOutput::NeedsIO(batch)) => {
                item.narrow()?;
                self.submit(&mut item, batch)?;
                self.settle(item)?;
            }
            // A child claims its rows when it is emitted, before its parent narrows, so rows
            // handed from parent to child are never left unclaimed in between.
            Output::Planner(PlannerOutput::Planner(scope, child)) => {
                let id = self.owner();
                let child = item.child(id, scope, Kind::Planner(child), self.liveness.as_ref());
                self.queue.insert(child);
                item.narrow()?;
                self.queue.insert(item);
            }
            Output::Planner(PlannerOutput::Open(object, child)) => {
                let id = self.owner();
                let scope = item.scope.clone();
                let mut child = item.child(id, scope, Kind::Planner(child), self.liveness.as_ref());
                child.object = Some(object);
                self.queue.insert(child);
                item.narrow()?;
                self.queue.insert(item);
            }
            Output::Planner(PlannerOutput::Morsel(scope, morsel)) => {
                let id = self.owner();
                let child = item.child(id, scope, Kind::Morsel(morsel), self.liveness.as_ref());
                self.queue.insert(child);
                item.narrow()?;
                self.queue.insert(item);
            }
            Output::Planner(PlannerOutput::Expand(range)) => {
                // Queued before the planner retires, so its pending claim never lets the scan
                // exhaust with the range unseen.
                // Its units claim their rows when a worker starts them, so the range's rows are
                // unclaimed in between unless the host holds a claim over them.
                let prefix = item.child_path();
                self.work.push_front(self.id, range, prefix);
                self.retire(&item);
            }
            Output::Morsel(MorselOutput::Batch(array)) => {
                if array.is_empty() {
                    vortex_bail!("morsel for scope {:?} returned an empty batch", item.scope);
                }
                match &mut self.outbox {
                    Outbox::Unordered(ready) => ready.push_back(array),
                    Outbox::Ordered(held) => {
                        held.insert(item.child_path(), array);
                    }
                }
                item.narrow()?;
                self.queue.insert(item);
            }
        }
        Ok(())
    }

    fn submit(&mut self, item: &mut Item, mut batch: IoBatch) -> VortexResult<()> {
        if batch.is_empty() {
            vortex_bail!("compute() published an empty batch");
        }
        for request in &batch {
            if request.intent == IoIntent::Fetch && !item.outstanding.insert(request.request) {
                vortex_bail!(
                    "fetch {:?} of {:?} was published while it is outstanding",
                    request.request,
                    item.id
                );
            }
        }
        let object = item
            .object
            .ok_or_else(|| vortex_err!("work for scope {:?} reads no object", item.scope))?;
        self.io.submit(&self.scope, object, item.id, &mut batch)
    }

    /// Drops every live item and gives the worker's unclaimed units to the others.
    fn finish(&mut self) {
        if !self.finished {
            self.finished = true;
            let queued = std::mem::take(&mut self.queue).items.into_values();
            let parked = std::mem::take(&mut self.parked).into_values();
            for item in queued.chain(parked) {
                self.retire(&item);
            }
            self.work.abandon(self.id);
            // The stream has ended, so a submit that fails now has no one to report to.
            drop(self.io.flush());
        }
    }
}

impl Stream for Worker {
    type Item = VortexResult<ArrayRef>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.finished {
            return Poll::Ready(None);
        }
        let mut polled = this.poll_inner(cx);
        // A pass's submits and releases reach the scheduler together, before the worker yields.
        if let Err(error) = this.io.flush() {
            polled = Poll::Ready(Some(Err(error)));
        }
        match polled {
            Poll::Ready(Some(Err(error))) => {
                this.finish();
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.finish();
                Poll::Ready(None)
            }
            polled => polled,
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests;
