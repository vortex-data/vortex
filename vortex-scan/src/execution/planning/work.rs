// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The unclaimed units of one scan, and one deque of them per worker.
//!
//! The root range waits until the first worker claims, which takes all of it. A worker claims
//! from the front of its own deque. A worker whose deque is empty steals: it takes the back half,
//! by weight, of the deque of the worker with the most weight left, or the whole deque of a worker
//! that was dropped. A range a planner [`Expand`](crate::planning::planner::PlannerOutput::Expand)s into
//! goes to the front of the expanding worker's deque, so the units it found run before that
//! worker's later units, and their back half is there to steal.
//!
//! Every unit carries a key: the key of the planner that expanded its range, then its index. Keys
//! order the units of one scan as their rows are ordered.
//!
//! # Exhaustion
//!
//! The scan is exhausted once no unit is unclaimed and no claimed unit of an expanding plan is
//! pending: its chain has neither expanded nor finished. Before then a unit may still appear, so
//! a worker with nothing to take waits; after, no worker finds work again.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;

use parking_lot::Mutex;
use vortex_utils::aliases::hash_map::HashMap;

use crate::exec::ExhaustedFlag;
use crate::exec::Progress;
use crate::planning::unit::WorkRange;

/// One worker of a [`Work`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WorkerId(u32);

/// A unit a worker claimed: its plan, object and key, and, for an expanding plan, the guard its
/// chain holds while it is pending.
pub(crate) struct Claim {
    pub(crate) range: WorkRange,
    pub(crate) unit: u32,
    pub(crate) key: Vec<u64>,
    pub(crate) pending: Option<Arc<Pending>>,
}

/// Held by every live item of a claimed unit's chain whose plan expands. The scan cannot be
/// exhausted until the last clone drops.
pub(crate) struct Pending {
    work: Arc<Work>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut state = self.work.state.lock();
        state.pending -= 1;
        self.work.settle(&mut state);
    }
}

/// The work of one scan, which its workers claim units from.
pub(crate) struct Work {
    state: Mutex<State>,
    exhausted: ExhaustedFlag,
    /// Units claimed so far. Changed under the state lock; read without it.
    claimed: AtomicUsize,
    /// Units known so far, which only grows. Changed under the state lock, before the units it
    /// counts can be claimed; read without it.
    total: AtomicUsize,
}

struct State {
    /// The root range, until the first worker claims.
    root: Option<Keyed>,
    deques: Vec<Deque>,
    unclaimed: u64,
    /// Claimed units of expanding plans whose chains are live.
    pending: usize,
    /// Workers waiting for a unit to appear.
    waiting: HashMap<WorkerId, Waker>,
}

#[derive(Default)]
struct Deque {
    ranges: VecDeque<Keyed>,
    /// Set when the worker is dropped: thieves take the whole deque.
    abandoned: bool,
}

struct Keyed {
    range: WorkRange,
    /// The key of every unit of the range starts with this.
    prefix: Vec<u64>,
}

impl Keyed {
    fn weight(&self) -> u64 {
        self.range.weight()
    }

    fn key(&self, unit: u32) -> Vec<u64> {
        let mut key = self.prefix.clone();
        key.push(u64::from(unit));
        key
    }
}

impl Work {
    /// The work of `root`, setting `exhausted` once it is.
    pub(crate) fn new(root: WorkRange, exhausted: ExhaustedFlag) -> Arc<Self> {
        let units = u64::from(root.len());
        let work = Arc::new(Self {
            state: Mutex::new(State {
                root: (units > 0).then_some(Keyed {
                    range: root,
                    prefix: Vec::new(),
                }),
                deques: Vec::new(),
                unclaimed: units,
                pending: 0,
                waiting: HashMap::default(),
            }),
            exhausted,
            claimed: AtomicUsize::new(0),
            total: AtomicUsize::new(usize::try_from(units).unwrap_or(usize::MAX)),
        });
        work.settle(&mut work.state.lock());
        work
    }

    /// Adds a worker with an empty deque.
    pub(crate) fn add_worker(&self) -> WorkerId {
        let mut state = self.state.lock();
        state.deques.push(Deque::default());
        WorkerId(u32::try_from(state.deques.len() - 1).unwrap_or(u32::MAX))
    }

    /// Gives a dropped worker's unclaimed units to the others.
    pub(crate) fn abandon(&self, worker: WorkerId) {
        let mut state = self.state.lock();
        state.waiting.remove(&worker);
        if let Some(deque) = state.deques.get_mut(worker.0 as usize) {
            deque.abandoned = true;
            if !deque.ranges.is_empty() {
                wake_all(&mut state.waiting);
            }
        }
    }

    /// Adds `range`, found by the planner whose key is `prefix`, to the front of the worker's deque
    /// and wakes idle workers.
    pub(crate) fn push_front(&self, worker: WorkerId, range: WorkRange, prefix: Vec<u64>) {
        if range.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        let units = range.len();
        state.unclaimed += u64::from(units);
        self.total.fetch_add(units as usize, Ordering::Release);
        state.deques[worker.0 as usize]
            .ranges
            .push_front(Keyed { range, prefix });
        wake_all(&mut state.waiting);
    }

    /// The next unit for `worker`: the front of its deque, else the back half of the richest
    /// worker's. With nothing to take it registers the waker and returns `Pending`, under the
    /// same lock that found nothing. `Ready(None)` once the scan is exhausted.
    pub(crate) fn poll_claim(
        self: &Arc<Self>,
        worker: WorkerId,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Claim>> {
        let mut state = self.state.lock();
        if self.exhausted.is_set() {
            return Poll::Ready(None);
        }
        let own = worker.0 as usize;
        if state.deques[own].ranges.is_empty() {
            let taken = match state.root.take() {
                Some(root) => Some(VecDeque::from([root])),
                None => steal(&mut state.deques, own),
            };
            if let Some(taken) = taken {
                state.deques[own].ranges = taken;
            }
        }
        let Some(front) = state.deques[own].ranges.front_mut() else {
            state.waiting.insert(worker, cx.waker().clone());
            self.settle(&mut state);
            return if self.exhausted.is_set() {
                Poll::Ready(None)
            } else {
                Poll::Pending
            };
        };
        let unit = front.range.units.start;
        let key = front.key(unit);
        let range = front.range.with_units(unit..unit + 1);
        front.range.units.start += 1;
        if front.range.is_empty() {
            state.deques[own].ranges.pop_front();
        }
        state.unclaimed -= 1;
        self.claimed.fetch_add(1, Ordering::Release);
        state.waiting.remove(&worker);
        let pending = range.plan.expands().then(|| {
            state.pending += 1;
            Arc::new(Pending {
                work: Arc::clone(self),
            })
        });
        self.settle(&mut state);
        Poll::Ready(Some(Claim {
            range,
            unit,
            key,
            pending,
        }))
    }

    /// Whether at least as many units are unclaimed as the work has workers.
    pub(crate) fn has_a_unit_per_worker(&self) -> bool {
        let state = self.state.lock();
        state.unclaimed >= state.deques.len() as u64
    }

    /// The key of the next unit `worker` would claim from its own deque.
    pub(crate) fn front_key(&self, worker: WorkerId) -> Option<Vec<u64>> {
        let state = self.state.lock();
        let front = state.deques[worker.0 as usize].ranges.front()?;
        Some(front.key(front.range.units.start))
    }

    /// Marks the scan exhausted early, as when its row limit is spent, and drops what is left.
    pub(crate) fn exhaust(&self) {
        let mut state = self.state.lock();
        state.root = None;
        for deque in &mut state.deques {
            deque.ranges.clear();
        }
        state.unclaimed = 0;
        self.exhausted.set();
        wake_all(&mut state.waiting);
    }

    /// Claimed units out of the units known so far. Takes no lock. `total` is read after
    /// `claimed` and only grows, so `claimed <= total`.
    pub(crate) fn progress(&self) -> Progress {
        let claimed = self.claimed.load(Ordering::Acquire);
        let total = self.total.load(Ordering::Acquire);
        Progress { claimed, total }
    }

    /// Sets the flag, and wakes every waiting worker, once the scan is exhausted.
    fn settle(&self, state: &mut State) {
        if state.unclaimed == 0 && state.pending == 0 && !self.exhausted.is_set() {
            self.exhausted.set();
            wake_all(&mut state.waiting);
        }
    }
}

fn wake_all(waiting: &mut HashMap<WorkerId, Waker>) {
    for (_, waker) in waiting.drain() {
        waker.wake();
    }
}

/// Takes the units a worker with an empty deque at `thief` runs next: an abandoned deque whole,
/// else the back half by weight of the deque with the most weight. A single unit is taken whole.
fn steal(deques: &mut [Deque], thief: usize) -> Option<VecDeque<Keyed>> {
    if let Some(abandoned) = deques
        .iter_mut()
        .enumerate()
        .find(|(idx, deque)| *idx != thief && deque.abandoned && !deque.ranges.is_empty())
        .map(|(_, deque)| deque)
    {
        return Some(std::mem::take(&mut abandoned.ranges));
    }
    let victim = deques
        .iter_mut()
        .enumerate()
        .filter(|(idx, deque)| *idx != thief && !deque.ranges.is_empty())
        .map(|(_, deque)| {
            let weight: u64 = deque.ranges.iter().map(Keyed::weight).sum();
            let units: u64 = deque.ranges.iter().map(|k| u64::from(k.range.len())).sum();
            (weight, units, deque)
        })
        .max_by_key(|(weight, units, _)| (*weight, *units))?;
    let (weight, units, deque) = victim;
    if units == 1 {
        return Some(std::mem::take(&mut deque.ranges));
    }
    Some(back_half(&mut deque.ranges, weight, units))
}

/// Splits `ranges` where the back part weighs closest to half of `weight`, leaving at least one
/// unit in front and taking at least one. Without weight, splits by unit count.
fn back_half(ranges: &mut VecDeque<Keyed>, weight: u64, units: u64) -> VecDeque<Keyed> {
    let by_count = weight == 0;
    let heft = |keyed: &Keyed, units: Range<u32>| -> u64 {
        if by_count {
            u64::from(units.end - units.start)
        } else {
            keyed.range.plan.weight(units)
        }
    };
    let total = if by_count { units } else { weight };
    let goal = total / 2;
    let mut taken = VecDeque::new();
    let mut back = 0u64;
    loop {
        let keeps_front = ranges.len() > 1;
        let Some(last) = ranges.back_mut() else {
            break;
        };
        let whole = heft(last, last.range.units.clone());
        if back + whole <= goal && keeps_front {
            back += whole;
            taken.push_front(ranges.pop_back().unwrap_or_else(|| unreachable!()));
            continue;
        }
        // Cut this range at the unit whose back part brings the taken weight closest to the goal.
        let units = last.range.units.clone();
        let lowest = if keeps_front {
            units.start
        } else {
            units.start + 1
        };
        let mut best = (u64::MAX, units.end);
        for cut in (lowest..units.end).rev() {
            let distance = (back + heft(last, cut..units.end)).abs_diff(goal);
            if distance <= best.0 {
                best = (distance, cut);
            } else {
                break;
            }
        }
        let cut = best.1;
        if cut == units.start {
            taken.push_front(ranges.pop_back().unwrap_or_else(|| unreachable!()));
        } else if cut < units.end {
            let tail = Keyed {
                range: last.range.with_units(cut..units.end),
                prefix: last.prefix.clone(),
            };
            last.range.units.end = cut;
            taken.push_front(tail);
        }
        break;
    }
    if taken.is_empty()
        && let Some(last) = ranges.back_mut()
    {
        // Every unit weighs more than half: take the last unit.
        let end = last.range.units.end;
        let tail = Keyed {
            range: last.range.with_units(end - 1..end),
            prefix: last.prefix.clone(),
        };
        last.range.units.end -= 1;
        if last.range.is_empty() {
            ranges.pop_back();
        }
        taken.push_front(tail);
    }
    taken
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::task::Context;
    use std::task::Poll;
    use std::task::Waker;

    use vortex_error::VortexResult;

    use super::*;
    use crate::planning::planner::Planner;
    use crate::planning::planner::WorkScope;
    use crate::planning::unit::UnitPlan;

    /// Units of 100 rows each, weighing their rows, or by `weights` when given.
    struct Rows {
        weights: Option<Vec<u64>>,
        expands: bool,
    }

    impl UnitPlan for Rows {
        fn planner(&self, _unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
            None
        }

        fn weight(&self, units: Range<u32>) -> u64 {
            match &self.weights {
                Some(weights) => units.map(|unit| weights[unit as usize]).sum(),
                None => u64::from(units.end - units.start) * 100,
            }
        }

        fn expands(&self) -> bool {
            self.expands
        }
    }

    fn range(units: Range<u32>, weights: Option<Vec<u64>>, expands: bool) -> WorkRange {
        WorkRange::new(None, Arc::new(Rows { weights, expands }), units)
    }

    fn claim(work: &Arc<Work>, worker: WorkerId) -> Poll<Option<(u32, Option<Arc<Pending>>)>> {
        let mut cx = Context::from_waker(Waker::noop());
        work.poll_claim(worker, &mut cx)
            .map(|claim| claim.map(|claim| (claim.unit, claim.pending)))
    }

    fn unit(work: &Arc<Work>, worker: WorkerId) -> Option<u32> {
        match claim(work, worker) {
            Poll::Ready(claim) => claim.map(|(unit, _)| unit),
            Poll::Pending => None,
        }
    }

    #[test]
    fn a_thief_takes_the_back_half() {
        let work = Work::new(range(0..10, None, false), ExhaustedFlag::new());
        let (a, b) = (work.add_worker(), work.add_worker());
        assert_eq!(unit(&work, a), Some(0));
        // Nine units are left: the thief takes the back four or five.
        let stolen = unit(&work, b);
        assert!(matches!(stolen, Some(5) | Some(6)), "{stolen:?}");
        assert_eq!(unit(&work, a), Some(1));
    }

    #[test]
    fn a_thief_follows_the_weight() {
        let weights = vec![1, 1, 1, 1, 1, 1, 1, 1, 50, 50];
        let work = Work::new(range(0..10, Some(weights), false), ExhaustedFlag::new());
        let (a, b) = (work.add_worker(), work.add_worker());
        assert_eq!(unit(&work, a), Some(0));
        assert_eq!(unit(&work, b), Some(9));
        assert_eq!(unit(&work, a), Some(1));
    }

    #[test]
    fn every_unit_is_claimed_once_and_the_scan_then_exhausts() {
        let flag = ExhaustedFlag::new();
        let work = Work::new(range(0..37, None, false), flag.clone());
        let workers: Vec<WorkerId> = (0..5).map(|_| work.add_worker()).collect();
        let mut claimed = Vec::new();
        let mut done = vec![false; workers.len()];
        while done.iter().any(|done| !done) {
            for (idx, worker) in workers.iter().enumerate() {
                if done[idx] {
                    continue;
                }
                match claim(&work, *worker) {
                    Poll::Ready(Some((unit, _))) => claimed.push(unit),
                    Poll::Ready(None) => done[idx] = true,
                    Poll::Pending => unreachable!("nothing expands"),
                }
            }
        }
        claimed.sort_unstable();
        assert_eq!(claimed, (0..37).collect::<Vec<_>>());
        assert!(flag.is_set());
        assert_eq!(work.progress().claimed, 37);
    }

    #[test]
    fn a_pending_expansion_holds_off_exhaustion() -> VortexResult<()> {
        let flag = ExhaustedFlag::new();
        let work = Work::new(range(0..1, None, true), flag.clone());
        let (a, b) = (work.add_worker(), work.add_worker());
        let Poll::Ready(Some((0, Some(pending)))) = claim(&work, a) else {
            unreachable!("the root's only unit expands")
        };
        assert!(!flag.is_set());
        assert!(claim(&work, b).is_pending());
        work.push_front(a, range(0..4, None, false), vec![0, 0]);
        drop(pending);
        assert!(!flag.is_set());
        // The thief takes the back half of what the expansion found.
        assert_eq!(unit(&work, b), Some(2));
        assert_eq!(work.front_key(a), Some(vec![0, 0, 0]));
        Ok(())
    }

    #[test]
    fn an_abandoned_deque_is_taken_whole() {
        let work = Work::new(range(0..6, None, false), ExhaustedFlag::new());
        let (a, b) = (work.add_worker(), work.add_worker());
        assert_eq!(unit(&work, a), Some(0));
        work.abandon(a);
        assert_eq!(unit(&work, b), Some(1));
        assert_eq!(unit(&work, b), Some(2));
    }

    #[test]
    fn an_empty_root_opens_exhausted() {
        let flag = ExhaustedFlag::new();
        let work = Work::new(range(0..0, None, false), flag.clone());
        assert!(flag.is_set());
        let worker = work.add_worker();
        assert!(matches!(claim(&work, worker), Poll::Ready(None)));
    }
}
