// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Demand, sessions and scopes, and the forming of physical reads.
//!
//! Each object's demand sits behind its own lock, so sessions reading different objects never
//! meet, and a session stages its submits and releases locally and applies them with one lock per
//! object it touched when it [flushes](IoSession::flush). The registry of objects is written only
//! when an object is registered or forgotten.

use std::any::Any;
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::fmt;
use std::mem;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Arc;
use std::sync::Weak;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;

use futures::task::AtomicWaker;
use parking_lot::Mutex;
use parking_lot::RwLock;
use smallvec::SmallVec;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use super::ByteRead;
use super::Completion;
use super::IoBatch;
use super::IoIntent;
use super::IoOwnerId;
use super::IoRequest;
use super::IoRequestId;
use super::ObjectId;
use super::ObjectIdentity;
use super::ObjectSpec;
use super::ReadResult;
use super::ReadTarget;
use super::coalesce::coalesce_into;
use crate::Openable;

/// Identifies one physical read until it completes.
///
/// The scheduler packs the read's object into the high 32 bits, so a completion finds its object
/// without a scheduler-wide table of reads.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PhysicalReadId(pub u64);

impl PhysicalReadId {
    fn new(object: ObjectId, read: u32) -> Self {
        Self((u64::from(object.0) << 32) | u64::from(read))
    }

    fn object(self) -> ObjectId {
        ObjectId(u32::try_from(self.0 >> 32).vortex_expect("the high half of a u64 fits u32"))
    }

    #[expect(clippy::cast_possible_truncation, reason = "the low half is the read")]
    fn read(self) -> u32 {
        self.0 as u32
    }
}

/// One read for the host to perform. `read` may span several coalesced requests.
pub struct PhysicalRead {
    /// Hand this back to [`IoScheduler::complete`] with the result.
    pub id: PhysicalReadId,
    /// What the bytes are.
    pub identity: Arc<ObjectIdentity>,
    /// How to open the object, when the scheduler's registration said.
    pub open: Option<Arc<dyn Openable>>,
    /// The bytes to read.
    pub read: ByteRead,
}

impl fmt::Debug for PhysicalRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicalRead")
            .field("id", &self.id)
            .field("identity", &self.identity)
            .field("read", &self.read)
            .finish_non_exhaustive()
    }
}

type ScopeId = u64;
type SessionId = u64;

/// Demand for objects' bytes, and the forming of the reads that serve it.
///
/// It performs no I/O and holds no runtime. Demand changes only when a session flushes its
/// submits and releases, a scope drops, or a read completes, so a host that drains
/// [`take_reads`](Self::take_reads) after polling its workers and after every
/// [`complete`](Self::complete) never leaves a formable read behind.
///
/// Reads are formed late, inside `take_reads`, for an object with a free slot, from the demand
/// outstanding then. Objects that can form a read take turns; within one, the seed is the oldest
/// request that can start a read, and it grows over its neighbours by [`coalesce`]. Demand removed
/// before its read is formed is never read; a read already in flight completes, and bytes
/// nothing wants any more are dropped.
pub struct IoScheduler {
    registry: RwLock<Registry>,
    /// Objects that may be able to form a read, each at most once.
    formable: Mutex<VecDeque<Arc<ObjectShard>>>,
    /// The length of `formable`, so a drain with nothing to form takes no lock.
    formable_len: AtomicUsize,
    next_scope: AtomicU64,
    next_session: AtomicU64,
    live_scopes: AtomicUsize,
}

#[derive(Default)]
struct Registry {
    objects: HashMap<ObjectId, Registered>,
    by_identity: HashMap<Arc<ObjectIdentity>, ObjectId>,
    next_object: u32,
    /// The most objects registered at once.
    peak_objects: usize,
}

struct Registered {
    shard: Arc<ObjectShard>,
    registrations: usize,
}

/// One object: what it is, and the demand for its bytes behind its own lock.
struct ObjectShard {
    id: ObjectId,
    spec: ObjectSpec,
    demand: Mutex<Demand>,
}

/// How far a scope's key list may outgrow twice the live entries before it is pruned. Chosen,
/// not measured: large enough that a scope with a few keys is never pruned, small next to the
/// entries of a busy object.
const SCOPE_KEYS_SLACK: usize = 64;

/// The buffers [`Demand::form`] fills and clears for each coalesced read.
#[derive(Default)]
struct FormScratch {
    candidates: Vec<ByteRead>,
    wanted: Vec<(Range<u64>, Alignment)>,
    taken: Vec<bool>,
    picked: Vec<usize>,
}

/// The demand for one object's bytes and its reads in flight.
#[derive(Default)]
struct Demand {
    entries: HashMap<ByteRead, Entry>,
    /// Wanted entries that can seed a read, by registration order.
    seeds: BTreeMap<u64, ByteRead>,
    /// Wanted ranges by offset, the neighbours a seed grows over.
    by_offset: BTreeMap<(u64, u64), ByteRead>,
    /// The keys each live scope submitted, so dropping a scope visits only its own entries. A
    /// list may name keys whose entries are gone, up to [`SCOPE_KEYS_SLACK`] more than twice the
    /// live entries.
    by_scope: HashMap<ScopeId, Vec<ByteRead>>,
    /// Buffers that forming a read reuses.
    scratch: FormScratch,
    /// Registration order of the next entry.
    next_seq: u64,
    next_read: u32,
    in_flight: HashMap<u32, InFlight>,
    /// Whether the object is in the scheduler's formable queue.
    queued: bool,
    /// Set when the object is forgotten. A forgotten object forms nothing and takes no demand.
    forgotten: bool,
}

/// The demand for one [`ReadTarget`].
struct Entry {
    seq: u64,
    /// The largest alignment requested.
    alignment: Alignment,
    state: EntryState,
    /// Most entries are wanted by one fetch or one interest, which these hold inline.
    fetches: SmallVec<[Fetch; 1]>,
    /// Prefetch and announce interest, owned by a scope until a fetch of the scope takes it.
    interests: SmallVec<[(ScopeId, IoIntent); 1]>,
}

enum EntryState {
    Wanted,
    InFlight,
    /// Delivered, and kept for the interest still outstanding. The bytes are not yet aligned.
    Held(ReadResult),
}

struct Fetch {
    mailbox: Arc<Mailbox>,
    session: SessionId,
    /// The owner's incarnation within its session.
    ticket: u64,
    owner: IoOwnerId,
    request: IoRequestId,
    scope: ScopeId,
}

struct InFlight {
    /// The offset of the physical read's first byte.
    base: u64,
    /// The object's length, when the read was issued knowing it.
    object_len: Option<u64>,
    members: Vec<ByteRead>,
}

/// A result for one fetch, cut from its read but not yet aligned.
struct Delivery {
    mailbox: Arc<Mailbox>,
    ticket: u64,
    owner: IoOwnerId,
    request: IoRequestId,
    alignment: Alignment,
    result: Result<ReadResult, Arc<VortexError>>,
}

impl Delivery {
    /// Aligns the bytes, and fails the fetch if aligning them panics.
    fn into_completion(self) -> (Arc<Mailbox>, u64, Completion) {
        let Self {
            mailbox,
            ticket,
            owner,
            request,
            alignment,
            result,
        } = self;
        let result = result.map_err(VortexError::from).and_then(|read| {
            let ReadResult { bytes, object_len } = read;
            catch_unwind(AssertUnwindSafe(|| bytes.ensure_aligned(alignment)))
                .unwrap_or_else(|panic| {
                    Err(vortex_err!(
                        "aligning a read for {request:?} panicked: {}",
                        panic_message(&*panic)
                    ))
                })
                .map(|bytes| ReadResult { bytes, object_len })
        });
        (
            mailbox,
            ticket,
            Completion {
                owner,
                request,
                result,
            },
        )
    }
}

/// A completion, and the ticket of the owner it was fetched for.
type Ticketed = (u64, Completion);

/// Completions for one session, pushed by whichever thread completes a read.
#[derive(Default)]
struct Mailbox {
    ready: Mutex<VecDeque<Ticketed>>,
    waker: AtomicWaker,
}

/// Pushes each completion to its mailbox, aligning its bytes outside the lock, and wakes a
/// mailbox once its run of completions is pushed. A read's fetches mostly come from one session,
/// so this is mostly one wake per read.
fn deliver(deliveries: Vec<Delivery>) {
    let mut run: Option<Arc<Mailbox>> = None;
    for delivery in deliveries {
        let (mailbox, ticket, completion) = delivery.into_completion();
        mailbox.ready.lock().push_back((ticket, completion));
        if !run.as_ref().is_some_and(|run| Arc::ptr_eq(run, &mailbox))
            && let Some(ended) = run.replace(mailbox)
        {
            ended.waker.wake();
        }
    }
    if let Some(ended) = run {
        ended.waker.wake();
    }
}

impl IoScheduler {
    /// A scheduler with nothing registered.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            registry: RwLock::default(),
            formable: Mutex::default(),
            formable_len: AtomicUsize::new(0),
            next_scope: AtomicU64::new(0),
            next_session: AtomicU64::new(0),
            live_scopes: AtomicUsize::new(0),
        })
    }

    /// Registers an object. Reads nothing. Equal identities return one id, counted per call.
    pub fn register(&self, object: ObjectSpec) -> ObjectId {
        let mut registry = self.registry.write();
        if let Some(&id) = registry.by_identity.get(&object.identity) {
            registry
                .objects
                .get_mut(&id)
                .vortex_expect("a registered identity has an object")
                .registrations += 1;
            return id;
        }
        let id = ObjectId(registry.next_object);
        registry.next_object += 1;
        registry
            .by_identity
            .insert(Arc::clone(&object.identity), id);
        let shard = Arc::new(ObjectShard {
            id,
            spec: ObjectSpec {
                concurrency: object.concurrency.max(1),
                ..object
            },
            demand: Mutex::default(),
        });
        registry.objects.insert(
            id,
            Registered {
                shard,
                registrations: 1,
            },
        );
        registry.peak_objects = registry.peak_objects.max(registry.objects.len());
        id
    }

    /// Registers an object for as long as the returned registration, or a clone of its `Arc`,
    /// lives.
    pub fn registration(self: &Arc<Self>, object: ObjectSpec) -> ObjectRegistration {
        ObjectRegistration {
            id: self.register(object),
            scheduler: Arc::clone(self),
        }
    }

    /// Undoes one [`register`](Self::register). The object is forgotten at zero.
    pub fn unregister(&self, object: ObjectId) {
        let forgotten = {
            let mut registry = self.registry.write();
            let Some(registered) = registry.objects.get_mut(&object) else {
                return;
            };
            registered.registrations -= 1;
            if registered.registrations > 0 {
                return;
            }
            let Some(forgotten) = registry.objects.remove(&object) else {
                return;
            };
            registry.by_identity.remove(&forgotten.shard.spec.identity);
            forgotten.shard
        };
        // A queued handle on the object may outlive it, so it is emptied as well as dropped.
        let mut demand = forgotten.demand.lock();
        demand.forgotten = true;
        demand.entries.clear();
        demand.seeds.clear();
        demand.by_offset.clear();
    }

    /// A new scope. Demand submitted under it is removed when its last clone drops.
    pub fn scope(self: &Arc<Self>) -> IoScope {
        let id = self.next_scope.fetch_add(1, Ordering::Relaxed);
        self.live_scopes.fetch_add(1, Ordering::Relaxed);
        IoScope(Arc::new(ScopeInner {
            id,
            scheduler: Arc::downgrade(self),
            touched: Mutex::default(),
        }))
    }

    /// The number of objects registered now. For tests and diagnostics.
    pub fn registered_objects(&self) -> usize {
        self.registry.read().objects.len()
    }

    /// The most objects ever registered at once. For tests and diagnostics.
    pub fn peak_objects(&self) -> usize {
        self.registry.read().peak_objects
    }

    /// The number of scopes not yet dropped. For tests and diagnostics.
    pub fn live_scopes(&self) -> usize {
        self.live_scopes.load(Ordering::Relaxed)
    }

    /// A new session: one worker's completion mailbox, and the work it has staged.
    pub fn session(self: &Arc<Self>) -> IoSession {
        IoSession {
            id: self.next_session.fetch_add(1, Ordering::Relaxed),
            mailbox: Arc::default(),
            scheduler: Arc::downgrade(self),
            owners: HashMap::default(),
            next_ticket: 0,
            held: 0,
            submits: Vec::new(),
            releases: Vec::new(),
            flushing: Vec::new(),
            releasing: Vec::new(),
            objects: Vec::new(),
            shards: Vec::new(),
            held_deliveries: Vec::new(),
            arrived: VecDeque::new(),
            spare_pending: Vec::new(),
            recorded: HashSet::default(),
            local: Vec::new(),
        }
    }

    /// Forms and appends up to `max` reads from current demand. Never blocks.
    ///
    /// Objects that can form a read take turns, each forming as many as its free slots and `max`
    /// allow. Within an object the oldest seeding request seeds first. A `Fetch` or a `Prefetch`
    /// seeds; an `Announce` is only ever absorbed into another read. Prefetches seed like fetches
    /// for now; they are to take only slots no fetch can use. Takes no lock when no object can
    /// form a read.
    pub fn take_reads(&self, max: usize, out: &mut Vec<PhysicalRead>) -> usize {
        let mut formed = 0;
        while formed < max && self.formable_len.load(Ordering::Acquire) > 0 {
            let Some(shard) = self.pop_formable() else {
                break;
            };
            let mut demand = shard.demand.lock();
            demand.queued = false;
            while formed < max && demand.can_form(&shard.spec) {
                out.push(demand.form(&shard));
                formed += 1;
            }
            self.enqueue_if_formable(&shard, &mut demand);
        }
        formed
    }

    /// Delivers `result` to every session that fetches part of `read`, and wakes them. Bytes
    /// nothing fetches are kept only for outstanding interest, and dropped otherwise.
    pub fn complete(&self, read: PhysicalReadId, result: VortexResult<ReadResult>) {
        let Some(shard) = self.shard(read.object()) else {
            return;
        };
        let deliveries = {
            let mut demand = shard.demand.lock();
            let deliveries = demand.complete(read.read(), result);
            self.enqueue_if_formable(&shard, &mut demand);
            deliveries
        };
        deliver(deliveries);
    }

    /// The number of objects queued to form a read. For tests.
    #[cfg(test)]
    fn queued_objects(&self) -> usize {
        self.formable_len.load(Ordering::Acquire)
    }

    fn shard(&self, object: ObjectId) -> Option<Arc<ObjectShard>> {
        self.registry
            .read()
            .objects
            .get(&object)
            .map(|registered| Arc::clone(&registered.shard))
    }

    fn pop_formable(&self) -> Option<Arc<ObjectShard>> {
        let mut formable = self.formable.lock();
        let shard = formable.pop_front();
        self.formable_len.store(formable.len(), Ordering::Release);
        shard
    }

    /// Queues `shard` for [`take_reads`](Self::take_reads) if it can form a read and is not
    /// queued. Called with the shard's lock held; takes the queue's lock after it.
    fn enqueue_if_formable(&self, shard: &Arc<ObjectShard>, demand: &mut Demand) {
        if demand.queued || !demand.can_form(&shard.spec) {
            return;
        }
        demand.queued = true;
        let mut formable = self.formable.lock();
        formable.push_back(Arc::clone(shard));
        self.formable_len.store(formable.len(), Ordering::Release);
    }

    /// Applies a session's staged releases, then its staged submits, one object at a time.
    /// Returns the first object that is no longer registered, after applying everything else.
    fn flush(&self, session: &mut IoSession) -> VortexResult<()> {
        // The staging vectors trade places with the session's spares, so a flush allocates
        // nothing once they have grown.
        let mut submits = mem::replace(&mut session.submits, mem::take(&mut session.flushing));
        let mut releases = mem::replace(&mut session.releases, mem::take(&mut session.releasing));
        let mut objects = mem::take(&mut session.objects);
        let mut shards = mem::take(&mut session.shards);
        submits.sort_by_key(|submit| submit.object);
        releases.sort_by_key(|release| release.object);
        objects.extend(
            submits
                .iter()
                .map(|submit| submit.object)
                .chain(releases.iter().map(|release| release.object)),
        );
        objects.sort_unstable();
        objects.dedup();
        {
            let registry = self.registry.read();
            shards.extend(objects.iter().map(|object| {
                registry
                    .objects
                    .get(object)
                    .map(|registered| Arc::clone(&registered.shard))
            }));
        }

        let mut unregistered = None;
        let mut held = mem::take(&mut session.held_deliveries);
        let (mut submits_left, mut releases_left) = (&submits[..], &releases[..]);
        for (object, shard) in objects.iter().copied().zip(shards.drain(..)) {
            let split = submits_left
                .iter()
                .position(|submit| submit.object != object)
                .unwrap_or(submits_left.len());
            let (object_submits, rest) = submits_left.split_at(split);
            submits_left = rest;
            let split = releases_left
                .iter()
                .position(|release| release.object != object)
                .unwrap_or(releases_left.len());
            let (object_releases, rest) = releases_left.split_at(split);
            releases_left = rest;

            let shard = match shard {
                Some(shard) => shard,
                None => {
                    if !object_submits.is_empty() {
                        unregistered.get_or_insert(object);
                    }
                    continue;
                }
            };
            for submit in object_submits.iter() {
                session.record_touch(&submit.scope, object);
            }
            let mut demand = shard.demand.lock();
            if demand.forgotten {
                if !object_submits.is_empty() {
                    unregistered.get_or_insert(object);
                }
                continue;
            }
            for release in object_releases {
                demand.release(session.id, release.ticket, release.read);
            }
            for submit in object_submits.iter() {
                let (owner, request) = match submit.op {
                    StagedOp::Submit { owner, request } => (owner, request),
                    StagedOp::Withdraw(read) => {
                        demand.withdraw(submit.scope.0.id, read);
                        continue;
                    }
                };
                let ticket = session.owners.get(&owner).map(|owner| owner.ticket);
                let fetch = match (request.intent, ticket) {
                    (IoIntent::Fetch, Some(ticket)) => Some(Fetch {
                        mailbox: Arc::clone(&session.mailbox),
                        session: session.id,
                        ticket,
                        owner,
                        request: request.request,
                        scope: submit.scope.0.id,
                    }),
                    _ => None,
                };
                let target = ReadTarget {
                    object,
                    read: request.read,
                };
                match demand.submit(submit.scope.0.id, request.intent, request.read, fetch) {
                    Submitted::Registered => {
                        if let Some(owner) = session.owners.get_mut(&owner) {
                            owner.pending.insert(request.request, target);
                        }
                    }
                    Submitted::Held(delivery) => held.push(delivery),
                    Submitted::Interest => {}
                }
            }
            self.enqueue_if_formable(&shard, &mut demand);
        }
        // Cleared only now, outside every object's lock, since dropping a scope's last clone
        // takes the locks of the objects it touched.
        submits.clear();
        releases.clear();
        objects.clear();
        session.flushing = submits;
        session.releasing = releases;
        session.objects = objects;
        session.shards = shards;
        // The pairs dedupe one pass's touches. A session whose scopes come and go, one per read,
        // would otherwise keep a pair for every scope it ever had.
        session.recorded.clear();

        if !held.is_empty() {
            session.local.extend(held.drain(..).map(|delivery| {
                let (_, ticket, completion) = delivery.into_completion();
                (ticket, completion)
            }));
            // The session's worker may already have polled its completions in this pass.
            session.mailbox.waker.wake();
        }
        session.held_deliveries = held;
        match unregistered {
            Some(object) => Err(vortex_err!("submit to {object:?}, which is not registered")),
            None => Ok(()),
        }
    }

    fn drop_scope(&self, scope: ScopeId, touched: HashSet<ObjectId>) {
        self.live_scopes.fetch_sub(1, Ordering::Relaxed);
        for object in touched {
            if let Some(shard) = self.shard(object) {
                shard.demand.lock().drop_scope(scope);
            }
        }
    }
}

impl fmt::Debug for IoScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IoScheduler")
            .field("objects", &self.registry.read().objects.len())
            .finish_non_exhaustive()
    }
}

/// What submitting one request to an object did.
enum Submitted {
    /// A fetch now waits for a read.
    Registered,
    /// A fetch of bytes the object holds, to be delivered at once.
    Held(Delivery),
    /// Prefetch or announce interest, owned by its scope.
    Interest,
}

impl Demand {
    fn can_form(&self, spec: &ObjectSpec) -> bool {
        !self.seeds.is_empty() && self.in_flight.len() < spec.concurrency
    }

    fn submit(
        &mut self,
        scope: ScopeId,
        intent: IoIntent,
        key: ByteRead,
        fetch: Option<Fetch>,
    ) -> Submitted {
        let next_seq = &mut self.next_seq;
        let entry = self.entries.entry(key).or_insert_with(|| {
            let seq = *next_seq;
            *next_seq += 1;
            Entry {
                seq,
                alignment: Alignment::none(),
                state: EntryState::Wanted,
                fetches: SmallVec::new(),
                interests: SmallVec::new(),
            }
        });
        if let ByteRead::Range { alignment, .. } = key {
            entry.alignment = entry.alignment.max(alignment);
        }
        let submitted = match (intent, fetch) {
            (IoIntent::Fetch, Some(fetch)) => {
                if let EntryState::Held(result) = &entry.state {
                    let delivery = Delivery {
                        mailbox: fetch.mailbox,
                        ticket: fetch.ticket,
                        owner: fetch.owner,
                        request: fetch.request,
                        alignment: entry.alignment,
                        result: Ok(result.clone()),
                    };
                    if let Some(position) = entry.interests.iter().position(|i| i.0 == scope) {
                        entry.interests.swap_remove(position);
                    }
                    Submitted::Held(delivery)
                } else {
                    entry.fetches.push(fetch);
                    Submitted::Registered
                }
            }
            (IoIntent::Fetch, None) => Submitted::Interest,
            (intent @ (IoIntent::Prefetch | IoIntent::Announce), _) => {
                entry.interests.push((scope, intent));
                Submitted::Interest
            }
        };
        self.record_scope_key(scope, key);
        self.reindex(key);
        submitted
    }

    fn release(&mut self, session: SessionId, ticket: u64, key: ByteRead) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry
                .fetches
                .retain(|fetch| fetch.session != session || fetch.ticket != ticket);
        }
        self.reindex(key);
    }

    /// Records that `scope` submitted `key`. A long-lived scope submits far more keys than stay
    /// live, so once its list outgrows the live entries by half it keeps only the live ones,
    /// once each, at amortized constant cost.
    fn record_scope_key(&mut self, scope: ScopeId, key: ByteRead) {
        let keys = self.by_scope.entry(scope).or_default();
        keys.push(key);
        if keys.len() > SCOPE_KEYS_SLACK + 2 * self.entries.len() {
            let entries = &self.entries;
            let mut seen = HashSet::with_capacity(entries.len());
            keys.retain(|key| entries.contains_key(key) && seen.insert(*key));
        }
    }

    /// Removes one of `scope`'s announce or prefetch interests in `key`.
    fn withdraw(&mut self, scope: ScopeId, key: ByteRead) {
        if let Some(entry) = self.entries.get_mut(&key)
            && let Some(position) = entry.interests.iter().position(|i| i.0 == scope)
        {
            entry.interests.swap_remove(position);
        }
        self.reindex(key);
    }

    fn drop_scope(&mut self, scope: ScopeId) {
        let Some(keys) = self.by_scope.remove(&scope) else {
            return;
        };
        for key in keys {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.fetches.retain(|fetch| fetch.scope != scope);
                entry.interests.retain(|interest| interest.0 != scope);
            }
            self.reindex(key);
        }
    }

    /// Forms the read seeded by this object's oldest seed.
    fn form(&mut self, shard: &ObjectShard) -> PhysicalRead {
        let read_id = self.next_read;
        self.next_read = self.next_read.wrapping_add(1);
        let (_, &seed) = self
            .seeds
            .first_key_value()
            .vortex_expect("a formable object has a seed");
        let spec = &shard.spec;
        let (read, base, object_len, members) = match seed {
            ByteRead::Suffix { len } => match spec.len {
                Some(object_len) => {
                    let offset = object_len.saturating_sub(u64::from(len));
                    let len = u32::try_from(object_len - offset)
                        .vortex_expect("a suffix's length bounds its range");
                    let read = ByteRead::range(offset, len, Alignment::none());
                    (read, offset, Some(object_len), vec![seed])
                }
                None => (seed, 0, None, vec![seed]),
            },
            ByteRead::Range { offset, len, .. } => {
                let alignment = self.entries[&seed].alignment;
                match spec.coalesce {
                    None => (
                        ByteRead::range(offset, len, alignment),
                        offset,
                        None,
                        vec![seed],
                    ),
                    Some(config) => {
                        let reach = config.max_size.saturating_add(config.distance);
                        let low = offset.saturating_sub(reach);
                        let high = offset.saturating_add(u64::from(len)).saturating_add(reach);
                        let FormScratch {
                            candidates,
                            wanted,
                            taken,
                            picked,
                        } = &mut self.scratch;
                        candidates.clear();
                        candidates.extend(
                            self.by_offset
                                .range((low, 0)..=(high, u64::MAX))
                                .map(|(_, key)| *key),
                        );
                        wanted.clear();
                        wanted.extend(candidates.iter().map(|key| {
                            let ByteRead::Range { offset, len, .. } = *key else {
                                unreachable!("only ranges are indexed by offset")
                            };
                            (offset..offset + u64::from(len), self.entries[key].alignment)
                        }));
                        let position = candidates
                            .iter()
                            .position(|key| *key == seed)
                            .vortex_expect("a wanted range seed is indexed by offset");
                        let (range, alignment) =
                            coalesce_into(position, wanted, &config, taken, picked);
                        let len = u32::try_from(range.end - range.start)
                            .vortex_expect("a coalesced read fits u32");
                        (
                            ByteRead::range(range.start, len, alignment),
                            range.start,
                            None,
                            picked.iter().map(|&index| candidates[index]).collect(),
                        )
                    }
                }
            }
        };
        for key in &members {
            let entry = self
                .entries
                .get_mut(key)
                .vortex_expect("a member is a demand entry");
            entry.state = EntryState::InFlight;
            self.reindex(*key);
        }
        self.in_flight.insert(
            read_id,
            InFlight {
                base,
                object_len,
                members,
            },
        );
        PhysicalRead {
            id: PhysicalReadId::new(shard.id, read_id),
            identity: Arc::clone(&spec.identity),
            open: spec.open.clone(),
            read,
        }
    }

    /// Settles every member of a finished read and returns its fetches' results, cut but not
    /// yet aligned.
    fn complete(&mut self, read: u32, result: VortexResult<ReadResult>) -> Vec<Delivery> {
        let Some(flight) = self.in_flight.remove(&read) else {
            return Vec::new();
        };
        // Most members have one fetch.
        let mut deliveries = Vec::with_capacity(flight.members.len());
        // A suffix issued as a range learns the object's length from the scheduler.
        let result = result
            .map(|read| ReadResult {
                object_len: read.object_len.or(flight.object_len),
                ..read
            })
            .map_err(Arc::new);
        for key in flight.members {
            let Some(entry) = self.entries.get_mut(&key) else {
                continue;
            };
            let delivered = match &result {
                // A panic cutting the member out would leave its fetches waiting forever, since
                // the read is no longer in flight, so it fails them instead.
                Ok(read) => {
                    catch_unwind(AssertUnwindSafe(|| member_bytes(&key, flight.base, read)))
                        .unwrap_or_else(|panic| {
                            Err(vortex_err!(
                                "cutting {key:?} out of a read panicked: {}",
                                panic_message(&*panic)
                            ))
                        })
                        .map(|bytes| ReadResult {
                            bytes,
                            object_len: read.object_len,
                        })
                        .map_err(Arc::new)
                }
                Err(error) => Err(Arc::clone(error)),
            };
            for fetch in mem::take(&mut entry.fetches) {
                deliveries.push(Delivery {
                    mailbox: fetch.mailbox,
                    ticket: fetch.ticket,
                    owner: fetch.owner,
                    request: fetch.request,
                    alignment: entry.alignment,
                    result: delivered.clone(),
                });
            }
            match delivered {
                Ok(delivered) if !entry.interests.is_empty() => {
                    entry.state = EntryState::Held(delivered);
                }
                // Nothing wants the bytes, so the entry goes. A failed read fails the fetches in
                // it and drops any interest, so a later fetch reads again.
                _ => {
                    entry.interests.clear();
                    entry.state = EntryState::Wanted;
                }
            }
            self.reindex(key);
        }
        deliveries
    }

    /// Brings the indices of entry `key` up to date with its state, and removes it once nothing
    /// wants it.
    fn reindex(&mut self, key: ByteRead) {
        let Some(entry) = self.entries.get(&key) else {
            return;
        };
        let seq = entry.seq;
        let has_demand = !entry.fetches.is_empty() || !entry.interests.is_empty();
        let removable = match entry.state {
            EntryState::Wanted | EntryState::Held(_) => !has_demand,
            EntryState::InFlight => false,
        };
        let wanted = matches!(entry.state, EntryState::Wanted) && !removable;
        let seeds = wanted
            && (!entry.fetches.is_empty()
                || entry
                    .interests
                    .iter()
                    .any(|interest| interest.1 == IoIntent::Prefetch));
        if seeds {
            self.seeds.insert(seq, key);
        } else {
            self.seeds.remove(&seq);
        }
        if let ByteRead::Range { offset, .. } = key {
            if wanted {
                self.by_offset.insert((offset, seq), key);
            } else {
                self.by_offset.remove(&(offset, seq));
            }
        }
        if removable {
            self.entries.remove(&key);
        }
    }
}

/// The message of a caught panic.
fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("a panic without a message")
}

/// The bytes of member `key` of a physical read starting at `base`, not yet aligned.
fn member_bytes(key: &ByteRead, base: u64, read: &ReadResult) -> VortexResult<BufferHandle> {
    match *key {
        ByteRead::Range { offset, len, .. } => {
            let start = usize::try_from(offset - base)?;
            let end = start + usize::try_from(len)?;
            if end > read.bytes.len() {
                return Err(vortex_err!(
                    "read of {} bytes is too short for {key:?} from offset {base}",
                    read.bytes.len()
                ));
            }
            // The read is aligned to its most aligned member, which may not divide this
            // member's start, so the cut asks for no alignment; delivery aligns it to its own.
            Ok(match read.bytes.as_host_opt() {
                Some(host) => BufferHandle::new_host(host.slice_unaligned(start..end)),
                None => read.bytes.slice(start..end),
            })
        }
        ByteRead::Suffix { len } => {
            // An object shorter than the suffix is returned whole.
            let expected = match read.object_len {
                Some(object_len) => u64::from(len).min(object_len),
                None => u64::from(len),
            };
            if read.bytes.len() as u64 != expected {
                return Err(vortex_err!(
                    "suffix read of {len} bytes returned {}, not {expected}",
                    read.bytes.len()
                ));
            }
            Ok(read.bytes.clone())
        }
    }
}

/// Demand submitted under a scope is removed when its last clone drops.
#[derive(Clone)]
pub struct IoScope(Arc<ScopeInner>);

struct ScopeInner {
    id: ScopeId,
    scheduler: Weak<IoScheduler>,
    /// The objects demand was submitted to under this scope, so dropping it visits only them.
    touched: Mutex<HashSet<ObjectId>>,
}

impl Drop for ScopeInner {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.upgrade() {
            scheduler.drop_scope(self.id, mem::take(self.touched.get_mut()));
        }
    }
}

impl fmt::Debug for IoScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("IoScope").field(&self.0.id).finish()
    }
}

/// One registration of an object, undone when it drops.
pub struct ObjectRegistration {
    id: ObjectId,
    scheduler: Arc<IoScheduler>,
}

impl ObjectRegistration {
    /// The registered object.
    pub fn id(&self) -> ObjectId {
        self.id
    }

    /// The scheduler the object is registered with.
    pub fn scheduler(&self) -> &Arc<IoScheduler> {
        &self.scheduler
    }
}

impl fmt::Debug for ObjectRegistration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ObjectRegistration").field(&self.id).finish()
    }
}

impl Drop for ObjectRegistration {
    fn drop(&mut self) {
        self.scheduler.unregister(self.id);
    }
}

/// The fetches of one owner that the session knows of.
struct Owner {
    /// Distinguishes this owner from an earlier one with the same id, whose completions may
    /// still arrive.
    ticket: u64,
    /// Bytes this owner fetches.
    held: u64,
    /// Flushed fetches not yet delivered, which a release must remove from their objects.
    pending: HashMap<IoRequestId, ReadTarget>,
}

/// A submitted request or withdrawal not yet applied to its object.
struct StagedSubmit {
    scope: IoScope,
    object: ObjectId,
    op: StagedOp,
}

enum StagedOp {
    Submit {
        owner: IoOwnerId,
        request: IoRequest,
    },
    /// Remove one of the scope's announce or prefetch interests in a read.
    Withdraw(ByteRead),
}

/// A released fetch not yet removed from its object.
struct StagedRelease {
    object: ObjectId,
    read: ByteRead,
    ticket: u64,
}

/// How many emptied owner tables a session keeps for reuse. Chosen, not measured: enough for
/// the owners a worker has in flight at once, few enough that idle sessions hold little.
const SPARE_PENDING_TABLES: usize = 64;

/// One worker's handle on a scheduler: a completion mailbox, the bytes it holds, and the submits
/// and releases it has staged. Dropping it removes every fetch it submitted.
///
/// Submits and releases take effect at the next [`flush`](Self::flush), or at a
/// [`poll_completions`](Self::poll_completions) that finds nothing ready, so a worker that
/// flushes before it yields applies a whole pass's demand with one lock per object it touched.
pub struct IoSession {
    id: SessionId,
    mailbox: Arc<Mailbox>,
    scheduler: Weak<IoScheduler>,
    /// Owners that fetch.
    owners: HashMap<IoOwnerId, Owner>,
    next_ticket: u64,
    /// Bytes every owner fetches.
    held: u64,
    submits: Vec<StagedSubmit>,
    releases: Vec<StagedRelease>,
    /// Empty spares that a flush swaps with the staging vectors, and its scratch, kept to reuse
    /// their allocations.
    flushing: Vec<StagedSubmit>,
    releasing: Vec<StagedRelease>,
    objects: Vec<ObjectId>,
    shards: Vec<Option<Arc<ObjectShard>>>,
    held_deliveries: Vec<Delivery>,
    /// Emptied queue the mailbox's arrivals are swapped into.
    arrived: VecDeque<Ticketed>,
    /// Emptied `pending` tables of released owners, for the next owners to reuse.
    spare_pending: Vec<HashMap<IoRequestId, ReadTarget>>,
    /// Scope and object pairs already recorded on the scope in this flush.
    recorded: HashSet<(ScopeId, ObjectId)>,
    /// Completions of fetches of held bytes, delivered by this session's own flush.
    local: Vec<Ticketed>,
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<IoSession>();
};

impl IoSession {
    /// Stages a batch of requests for `owner` on `object`, draining `batch`. Reads nothing, and
    /// takes effect at the next flush. The fetches' bytes count against the session at once.
    pub fn submit(
        &mut self,
        scope: &IoScope,
        object: ObjectId,
        owner: IoOwnerId,
        batch: &mut IoBatch,
    ) -> VortexResult<()> {
        if self.scheduler.strong_count() == 0 {
            vortex_bail!("the IO scheduler was dropped");
        }
        // A fetch's bytes count against its session from submission, so a worker stops
        // claiming before demand it has not dispatched grows without bound.
        let fetched: u64 = batch
            .iter()
            .filter(|request| request.intent == IoIntent::Fetch)
            .map(|request| u64::from(request.read.len()))
            .sum();
        if batch
            .iter()
            .any(|request| request.intent == IoIntent::Fetch)
        {
            let next_ticket = &mut self.next_ticket;
            let spare_pending = &mut self.spare_pending;
            let state = self.owners.entry(owner).or_insert_with(|| {
                let ticket = *next_ticket;
                *next_ticket += 1;
                Owner {
                    ticket,
                    held: 0,
                    pending: spare_pending.pop().unwrap_or_default(),
                }
            });
            state.held += fetched;
            self.held += fetched;
        }
        self.submits
            .extend(batch.drain(..).map(|request| StagedSubmit {
                scope: scope.clone(),
                object,
                op: StagedOp::Submit { owner, request },
            }));
        Ok(())
    }

    /// Stages the removal of one announce or prefetch interest that `scope` submitted in `read`
    /// of `object`, applied at the next flush after the submits staged before it. Each withdraw
    /// matches one announce or prefetch, so readers sharing a scope can each withdraw their own.
    /// Unlike dropping the scope, it leaves the scope's other demand in place.
    pub fn withdraw(&mut self, scope: &IoScope, object: ObjectId, read: ByteRead) {
        self.submits.push(StagedSubmit {
            scope: scope.clone(),
            object,
            op: StagedOp::Withdraw(read),
        });
    }

    /// Applies the staged submits and releases, with one lock per object they touch. `Err` when
    /// a submit names an object that is not registered, after applying the rest, or when the
    /// scheduler was dropped.
    pub fn flush(&mut self) -> VortexResult<()> {
        if self.submits.is_empty() && self.releases.is_empty() {
            return Ok(());
        }
        let Some(scheduler) = self.scheduler.upgrade() else {
            self.submits.clear();
            self.releases.clear();
            vortex_bail!("the IO scheduler was dropped");
        };
        scheduler.flush(self)
    }

    /// Drains completions into `ready`. `Ready(Ok(()))` when it appended anything. On an empty
    /// mailbox it flushes, registers `cx`'s waker, drains again, and only then returns
    /// `Pending`, so a session never waits on a fetch it has not applied. `Err` when the flush
    /// fails or the scheduler was dropped.
    pub fn poll_completions(
        &mut self,
        cx: &mut Context<'_>,
        ready: &mut Vec<Completion>,
    ) -> Poll<VortexResult<()>> {
        if self.drain(ready) {
            return Poll::Ready(Ok(()));
        }
        if let Err(error) = self.flush() {
            return Poll::Ready(Err(error));
        }
        self.mailbox.waker.register(cx.waker());
        if self.drain(ready) {
            return Poll::Ready(Ok(()));
        }
        if self.scheduler.strong_count() == 0 {
            return Poll::Ready(Err(vortex_err!("the IO scheduler was dropped")));
        }
        Poll::Pending
    }

    /// Removes the owner's fetches and frees its bytes. Its scope keeps any prefetch or announce
    /// interest. Fetches not yet flushed are dropped here; flushed ones that are undelivered are
    /// removed from their objects at the next flush. An owner with no undelivered flushed fetch
    /// touches nothing shared.
    pub fn release(&mut self, owner: IoOwnerId) {
        let Some(state) = self.owners.remove(&owner) else {
            return;
        };
        self.held -= state.held;
        self.submits.retain(|submit| match submit.op {
            StagedOp::Submit { owner: o, request } => {
                o != owner || request.intent != IoIntent::Fetch
            }
            StagedOp::Withdraw(_) => true,
        });
        let mut pending = state.pending;
        self.releases
            .extend(pending.drain().map(|(_, target)| StagedRelease {
                object: target.object,
                read: target.read,
                ticket: state.ticket,
            }));
        if self.spare_pending.len() < SPARE_PENDING_TABLES {
            self.spare_pending.push(pending);
        }
    }

    /// Bytes this session fetches, from submission until their owners are released: staged,
    /// wanted, in flight, or delivered.
    pub fn bytes_held(&self) -> u64 {
        self.held
    }

    /// Moves every completion of a live owner to `ready`, returning whether there was any.
    /// Completions for owners released since their fetch was applied are dropped.
    fn drain(&mut self, ready: &mut Vec<Completion>) -> bool {
        let before = ready.len();
        let mut local = mem::take(&mut self.local);
        self.accept(local.drain(..), ready);
        self.local = local;
        // The mailbox takes the session's emptied queue in exchange for its arrivals, so
        // draining allocates nothing.
        let mut arrived = mem::take(&mut self.arrived);
        mem::swap(&mut *self.mailbox.ready.lock(), &mut arrived);
        self.accept(arrived.drain(..), ready);
        self.arrived = arrived;
        ready.len() > before
    }

    fn accept(&mut self, completions: impl Iterator<Item = Ticketed>, ready: &mut Vec<Completion>) {
        for (ticket, completion) in completions {
            let Some(owner) = self.owners.get_mut(&completion.owner) else {
                continue;
            };
            if owner.ticket != ticket {
                continue;
            }
            owner.pending.remove(&completion.request);
            ready.push(completion);
        }
    }

    /// Records on `scope` that it submitted to `object`, once per pair.
    fn record_touch(&mut self, scope: &IoScope, object: ObjectId) {
        if self.recorded.insert((scope.0.id, object)) {
            scope.0.touched.lock().insert(object);
        }
    }

    /// Whether any submit or release waits for a flush. For tests.
    #[cfg(test)]
    fn has_staged(&self) -> bool {
        !self.submits.is_empty() || !self.releases.is_empty()
    }
}

impl Drop for IoSession {
    fn drop(&mut self) {
        let owners: Vec<IoOwnerId> = self.owners.keys().copied().collect();
        for owner in owners {
            self.release(owner);
        }
        // What is left is scope-owned interest and the releases. A submit to an object that is
        // gone has no one left to report to.
        if let Some(scheduler) = self.scheduler.upgrade() {
            drop(scheduler.flush(self));
        }
    }
}

impl fmt::Debug for IoSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IoSession")
            .field("id", &self.id)
            .field("bytes_held", &self.bytes_held())
            .finish()
    }
}

#[cfg(test)]
mod tests;
