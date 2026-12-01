// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Demand, sessions and scopes, and the forming of physical reads.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::mem;
use std::sync::Arc;
use std::sync::Weak;
use std::task::Context;
use std::task::Poll;

use futures::task::AtomicWaker;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;

use super::ByteRead;
use super::Completion;
use super::IoBatch;
use super::IoIntent;
use super::IoOwnerId;
use super::IoRequestId;
use super::ObjectId;
use super::ObjectIdentity;
use super::ObjectSpec;
use super::ReadResult;
use super::ReadTarget;
use super::coalesce;
use crate::Openable;

/// Identifies one physical read until it completes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PhysicalReadId(pub u64);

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

/// One engine session's demand: every object's wanted bytes, and the reads in flight.
///
/// It performs no I/O and holds no runtime. Demand changes only when a session submits or
/// releases, a scope drops, or a read completes, so a host that drains
/// [`take_reads`](Self::take_reads) after polling its workers and after every
/// [`complete`](Self::complete) never leaves a formable read behind.
///
/// Reads are formed late, inside `take_reads`, for an object with a free slot, from the demand
/// outstanding then. The seed is the oldest request that can start a read, and it grows over its
/// neighbours by [`coalesce`]. Demand removed before its read is formed is never read; a read
/// already in flight completes, and bytes nothing wants any more are dropped.
pub struct IoScheduler {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    objects: HashMap<ObjectId, Object>,
    by_identity: HashMap<Arc<ObjectIdentity>, ObjectId>,
    next_object: u32,
    /// Registration order of demand entries, across objects.
    next_seq: u64,
    next_read: u64,
    next_scope: u64,
    next_session: u64,
    live_scopes: usize,
    /// The most objects registered at once.
    peak_objects: usize,
    in_flight: HashMap<PhysicalReadId, InFlight>,
    sessions: HashMap<SessionId, Arc<Mailbox>>,
    /// The targets each owner fetches, so `release` finds them.
    owners: HashMap<(SessionId, IoOwnerId), Vec<ReadTarget>>,
}

struct Object {
    spec: ObjectSpec,
    registrations: usize,
    reads_in_flight: usize,
    entries: HashMap<ByteRead, Entry>,
    /// Wanted entries that can seed a read, by registration order.
    seeds: BTreeMap<u64, ByteRead>,
    /// Wanted ranges by offset, the neighbours a seed grows over.
    by_offset: BTreeMap<(u64, u64), ByteRead>,
}

/// The demand for one [`ReadTarget`].
struct Entry {
    seq: u64,
    /// The largest alignment requested.
    alignment: Alignment,
    state: EntryState,
    fetches: Vec<Fetch>,
    /// Prefetch and announce interest, owned by a scope until a fetch of the scope takes it.
    interests: Vec<(ScopeId, IoIntent)>,
}

enum EntryState {
    Wanted,
    InFlight,
    /// Delivered, and kept for the interest still outstanding.
    Held(ReadResult),
}

struct Fetch {
    session: SessionId,
    owner: IoOwnerId,
    request: IoRequestId,
    scope: ScopeId,
}

struct InFlight {
    object: ObjectId,
    /// The offset of the physical read's first byte.
    base: u64,
    /// The object's length, when the read was issued knowing it.
    object_len: Option<u64>,
    members: Vec<ByteRead>,
}

/// Completions for one session, and the bytes it holds.
#[derive(Default)]
struct Mailbox {
    inner: Mutex<MailboxInner>,
    waker: AtomicWaker,
}

#[derive(Default)]
struct MailboxInner {
    ready: VecDeque<Completion>,
    held: HashMap<IoOwnerId, u64>,
    held_total: u64,
}

impl Mailbox {
    fn hold(&self, owner: IoOwnerId, bytes: u64) {
        let mut inner = self.inner.lock();
        *inner.held.entry(owner).or_default() += bytes;
        inner.held_total += bytes;
    }

    fn push(&self, completion: Completion) {
        self.inner.lock().ready.push_back(completion);
    }

    fn release(&self, owner: IoOwnerId) {
        let mut inner = self.inner.lock();
        inner.ready.retain(|completion| completion.owner != owner);
        if let Some(bytes) = inner.held.remove(&owner) {
            inner.held_total -= bytes;
        }
    }

    /// Moves every ready completion to `ready`, returning whether there was any.
    fn drain(&self, ready: &mut Vec<Completion>) -> bool {
        let mut inner = self.inner.lock();
        if inner.ready.is_empty() {
            return false;
        }
        ready.extend(inner.ready.drain(..));
        true
    }
}

impl IoScheduler {
    /// A scheduler with nothing registered.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::default(),
        })
    }

    /// Registers an object. Reads nothing. Equal identities return one id, counted per call.
    pub fn register(&self, object: ObjectSpec) -> ObjectId {
        let mut state = self.state.lock();
        if let Some(&id) = state.by_identity.get(&object.identity) {
            state
                .objects
                .get_mut(&id)
                .vortex_expect("a registered identity has an object")
                .registrations += 1;
            return id;
        }
        let id = ObjectId(state.next_object);
        state.next_object += 1;
        state.by_identity.insert(Arc::clone(&object.identity), id);
        state.objects.insert(
            id,
            Object {
                spec: ObjectSpec {
                    concurrency: object.concurrency.max(1),
                    ..object
                },
                registrations: 1,
                reads_in_flight: 0,
                entries: HashMap::default(),
                seeds: BTreeMap::new(),
                by_offset: BTreeMap::new(),
            },
        );
        state.peak_objects = state.peak_objects.max(state.objects.len());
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
        let mut state = self.state.lock();
        let Some(registered) = state.objects.get_mut(&object) else {
            return;
        };
        registered.registrations -= 1;
        if registered.registrations == 0
            && let Some(forgotten) = state.objects.remove(&object)
        {
            state.by_identity.remove(&forgotten.spec.identity);
        }
    }

    /// A new scope. Demand submitted under it is removed when its last clone drops.
    pub fn scope(self: &Arc<Self>) -> IoScope {
        let mut state = self.state.lock();
        let id = state.next_scope;
        state.next_scope += 1;
        state.live_scopes += 1;
        IoScope(Arc::new(ScopeInner {
            id,
            scheduler: Arc::downgrade(self),
        }))
    }

    /// A new session: one worker's completion mailbox.
    pub fn session(self: &Arc<Self>) -> IoSession {
        let mailbox = Arc::new(Mailbox::default());
        let mut state = self.state.lock();
        let id = state.next_session;
        state.next_session += 1;
        state.sessions.insert(id, Arc::clone(&mailbox));
        IoSession {
            id,
            mailbox,
            scheduler: Arc::downgrade(self),
            _not_sync: PhantomData,
        }
    }

    /// The number of objects registered now. For tests and diagnostics.
    pub fn registered_objects(&self) -> usize {
        self.state.lock().objects.len()
    }

    /// The most objects ever registered at once. For tests and diagnostics.
    pub fn peak_objects(&self) -> usize {
        self.state.lock().peak_objects
    }

    /// The number of scopes not yet dropped. For tests and diagnostics.
    pub fn live_scopes(&self) -> usize {
        self.state.lock().live_scopes
    }

    /// Forms and appends up to `max` reads from current demand. Never blocks.
    ///
    /// Each read goes to the object, among those with a free slot, whose oldest seeding request
    /// is oldest. A `Fetch` or a `Prefetch` seeds; an `Announce` is only ever absorbed into
    /// another read. Prefetches seed like fetches for now; they are to take only slots no fetch
    /// can use.
    pub fn take_reads(&self, max: usize, out: &mut Vec<PhysicalRead>) -> usize {
        let mut state = self.state.lock();
        let mut formed = 0;
        while formed < max {
            let next = state
                .objects
                .iter()
                .filter(|(_, object)| object.reads_in_flight < object.spec.concurrency)
                .filter_map(|(&id, object)| {
                    object.seeds.first_key_value().map(|(&seq, _)| (seq, id))
                })
                .min();
            let Some((seq, object)) = next else {
                break;
            };
            out.push(state.form(object, seq));
            formed += 1;
        }
        formed
    }

    /// Delivers `result` to every session that fetches part of `read`, and wakes them. Bytes
    /// nothing fetches are kept only for outstanding interest, and dropped otherwise.
    pub fn complete(&self, read: PhysicalReadId, result: VortexResult<ReadResult>) {
        let woken = self.state.lock().complete(read, result);
        for mailbox in woken {
            mailbox.waker.wake();
        }
    }

    fn submit(
        &self,
        session: SessionId,
        mailbox: &Mailbox,
        scope: ScopeId,
        object: ObjectId,
        owner: IoOwnerId,
        batch: &mut IoBatch,
    ) -> VortexResult<()> {
        let mut state = self.state.lock();
        let State {
            objects,
            owners,
            next_seq,
            ..
        } = &mut *state;
        let Some(target) = objects.get_mut(&object) else {
            vortex_bail!("submit to {object:?}, which is not registered");
        };
        for request in batch.drain(..) {
            let key = request.read;
            let entry = target.entries.entry(key).or_insert_with(|| {
                let seq = *next_seq;
                *next_seq += 1;
                Entry {
                    seq,
                    alignment: Alignment::none(),
                    state: EntryState::Wanted,
                    fetches: Vec::new(),
                    interests: Vec::new(),
                }
            });
            if let ByteRead::Range { alignment, .. } = key {
                entry.alignment = entry.alignment.max(alignment);
            }
            match request.intent {
                IoIntent::Fetch => {
                    // A fetch's bytes count against its session from submission, so a worker
                    // stops claiming before demand it has not dispatched grows without bound.
                    mailbox.hold(owner, u64::from(key.len()));
                    if let EntryState::Held(result) = &entry.state {
                        mailbox.push(Completion {
                            owner,
                            request: request.request,
                            result: Ok(result.clone()),
                        });
                        if let Some(position) = entry.interests.iter().position(|i| i.0 == scope) {
                            entry.interests.swap_remove(position);
                        }
                    } else {
                        entry.fetches.push(Fetch {
                            session,
                            owner,
                            request: request.request,
                            scope,
                        });
                        owners
                            .entry((session, owner))
                            .or_default()
                            .push(ReadTarget { object, read: key });
                    }
                }
                intent @ (IoIntent::Prefetch | IoIntent::Announce) => {
                    entry.interests.push((scope, intent));
                }
            }
            target.reindex(key);
        }
        Ok(())
    }

    fn release(&self, session: SessionId, mailbox: &Mailbox, owner: IoOwnerId) {
        self.state.lock().release(session, owner);
        mailbox.release(owner);
    }

    fn drop_scope(&self, scope: ScopeId) {
        let mut state = self.state.lock();
        state.live_scopes -= 1;
        for object in state.objects.values_mut() {
            let keys: Vec<ByteRead> = object.entries.keys().copied().collect();
            for key in keys {
                if let Some(entry) = object.entries.get_mut(&key) {
                    entry.fetches.retain(|fetch| fetch.scope != scope);
                    entry.interests.retain(|interest| interest.0 != scope);
                }
                object.reindex(key);
            }
        }
    }

    fn drop_session(&self, session: SessionId) {
        let mut state = self.state.lock();
        state.sessions.remove(&session);
        let owners: Vec<IoOwnerId> = state
            .owners
            .keys()
            .filter(|(owner_session, _)| *owner_session == session)
            .map(|(_, owner)| *owner)
            .collect();
        for owner in owners {
            state.release(session, owner);
        }
    }
}

impl fmt::Debug for IoScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock();
        f.debug_struct("IoScheduler")
            .field("objects", &state.objects.len())
            .field("in_flight", &state.in_flight.len())
            .finish_non_exhaustive()
    }
}

impl State {
    /// Forms the read seeded by entry `seq` of `object`.
    fn form(&mut self, object_id: ObjectId, seq: u64) -> PhysicalRead {
        let id = PhysicalReadId(self.next_read);
        self.next_read += 1;
        let object = self
            .objects
            .get_mut(&object_id)
            .vortex_expect("a seed's object is registered");
        let seed = object.seeds[&seq];
        let (read, base, object_len, members) = match seed {
            ByteRead::Suffix { len } => match object.spec.len {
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
                let alignment = object.entries[&seed].alignment;
                match object.spec.coalesce {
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
                        let candidates: Vec<ByteRead> = object
                            .by_offset
                            .range((low, 0)..=(high, u64::MAX))
                            .map(|(_, key)| *key)
                            .collect();
                        let wanted: Vec<_> = candidates
                            .iter()
                            .map(|key| {
                                let ByteRead::Range { offset, len, .. } = *key else {
                                    unreachable!("only ranges are indexed by offset")
                                };
                                (
                                    offset..offset + u64::from(len),
                                    object.entries[key].alignment,
                                )
                            })
                            .collect();
                        let position = candidates
                            .iter()
                            .position(|key| *key == seed)
                            .vortex_expect("a wanted range seed is indexed by offset");
                        let (range, alignment, taken) = coalesce(position, &wanted, &config);
                        let len = u32::try_from(range.end - range.start)
                            .vortex_expect("a coalesced read fits u32");
                        (
                            ByteRead::range(range.start, len, alignment),
                            range.start,
                            None,
                            taken.into_iter().map(|index| candidates[index]).collect(),
                        )
                    }
                }
            }
        };
        for key in &members {
            let entry = object
                .entries
                .get_mut(key)
                .vortex_expect("a member is a demand entry");
            entry.state = EntryState::InFlight;
            object.reindex(*key);
        }
        object.reads_in_flight += 1;
        self.in_flight.insert(
            id,
            InFlight {
                object: object_id,
                base,
                object_len,
                members,
            },
        );
        PhysicalRead {
            id,
            identity: Arc::clone(&object.spec.identity),
            open: object.spec.open.clone(),
            read,
        }
    }

    fn complete(
        &mut self,
        read: PhysicalReadId,
        result: VortexResult<ReadResult>,
    ) -> Vec<Arc<Mailbox>> {
        let mut woken: Vec<Arc<Mailbox>> = Vec::new();
        let Some(flight) = self.in_flight.remove(&read) else {
            return woken;
        };
        let Some(object) = self.objects.get_mut(&flight.object) else {
            return woken;
        };
        object.reads_in_flight -= 1;
        let result = result.map_err(Arc::new);
        for key in flight.members {
            let Some(entry) = object.entries.get_mut(&key) else {
                continue;
            };
            let delivered = match &result {
                Ok(read) => member_result(
                    &key,
                    entry.alignment,
                    flight.base,
                    &ReadResult {
                        bytes: read.bytes.clone(),
                        object_len: read.object_len.or(flight.object_len),
                    },
                )
                    .map(|bytes| ReadResult {
                        bytes,
                        object_len: read.object_len.or(flight.object_len),
                    })
                    .map_err(Arc::new),
                Err(error) => Err(Arc::clone(error)),
            };
            for fetch in mem::take(&mut entry.fetches) {
                let Some(mailbox) = self.sessions.get(&fetch.session) else {
                    continue;
                };
                mailbox.push(Completion {
                    owner: fetch.owner,
                    request: fetch.request,
                    result: delivered.clone().map_err(VortexError::from),
                });
                if !woken.iter().any(|woke| Arc::ptr_eq(woke, mailbox)) {
                    woken.push(Arc::clone(mailbox));
                }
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
            object.reindex(key);
        }
        woken
    }

    fn release(&mut self, session: SessionId, owner: IoOwnerId) {
        let Some(targets) = self.owners.remove(&(session, owner)) else {
            return;
        };
        for target in targets {
            let Some(object) = self.objects.get_mut(&target.object) else {
                continue;
            };
            if let Some(entry) = object.entries.get_mut(&target.read) {
                entry
                    .fetches
                    .retain(|fetch| fetch.session != session || fetch.owner != owner);
            }
            object.reindex(target.read);
        }
    }
}

/// The bytes of member `key` of a physical read starting at `base`.
fn member_result(
    key: &ByteRead,
    alignment: Alignment,
    base: u64,
    read: &ReadResult,
) -> VortexResult<BufferHandle> {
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
            read.bytes.slice(start..end).ensure_aligned(alignment)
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

impl Object {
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

/// Demand submitted under a scope is removed when its last clone drops.
#[derive(Clone)]
pub struct IoScope(Arc<ScopeInner>);

struct ScopeInner {
    id: ScopeId,
    scheduler: Weak<IoScheduler>,
}

impl Drop for ScopeInner {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.upgrade() {
            scheduler.drop_scope(self.id);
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

/// One worker's handle on a scheduler: a completion mailbox and a byte count. Dropping it
/// removes every fetch it submitted.
///
/// `Send` but not `Sync`: a session moves with its worker and is used by one thread at a time.
pub struct IoSession {
    id: SessionId,
    mailbox: Arc<Mailbox>,
    scheduler: Weak<IoScheduler>,
    _not_sync: PhantomData<Cell<()>>,
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<IoSession>();
};

impl IoSession {
    /// Registers a batch of requests for `owner` on `object`, draining `batch`. Reads nothing.
    pub fn submit(
        &mut self,
        scope: &IoScope,
        object: ObjectId,
        owner: IoOwnerId,
        batch: &mut IoBatch,
    ) -> VortexResult<()> {
        let scheduler = self.scheduler()?;
        scheduler.submit(self.id, &self.mailbox, scope.0.id, object, owner, batch)
    }

    /// Drains the mailbox into `ready`. `Ready(Ok(()))` when it appended anything. On an empty
    /// mailbox it registers `cx`'s waker, drains again, and only then returns `Pending`. `Err`
    /// when the scheduler was dropped.
    pub fn poll_completions(
        &mut self,
        cx: &mut Context<'_>,
        ready: &mut Vec<Completion>,
    ) -> Poll<VortexResult<()>> {
        if self.mailbox.drain(ready) {
            return Poll::Ready(Ok(()));
        }
        self.mailbox.waker.register(cx.waker());
        if self.mailbox.drain(ready) {
            return Poll::Ready(Ok(()));
        }
        if self.scheduler.strong_count() == 0 {
            return Poll::Ready(Err(vortex_err!("the IO scheduler was dropped")));
        }
        Poll::Pending
    }

    /// Removes the owner's fetches and frees its delivered bytes. Its scope keeps any prefetch
    /// or announce interest.
    pub fn release(&mut self, owner: IoOwnerId) {
        match self.scheduler.upgrade() {
            Some(scheduler) => scheduler.release(self.id, &self.mailbox, owner),
            None => self.mailbox.release(owner),
        }
    }

    /// Bytes this session fetches, from submission until their owners are released: wanted,
    /// in flight, or delivered.
    pub fn bytes_held(&self) -> u64 {
        self.mailbox.inner.lock().held_total
    }

    fn scheduler(&self) -> VortexResult<Arc<IoScheduler>> {
        self.scheduler
            .upgrade()
            .ok_or_else(|| vortex_err!("the IO scheduler was dropped"))
    }
}

impl Drop for IoSession {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.upgrade() {
            scheduler.drop_session(self.id);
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
