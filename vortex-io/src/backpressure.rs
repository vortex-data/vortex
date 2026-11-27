// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::poll_fn;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Poll;
use std::task::Waker;

use parking_lot::Mutex;

use crate::CountingVortexWrite;
use crate::VortexWrite;

/// The compression ratio to use before a write measures one.
///
/// A ratio of one assumes that the data does not compress. Thus, a size estimate made before the
/// first measurement does not underestimate the file.
const DEFAULT_COMPRESSION_RATIO: f64 = 1.0;

/// The number of times that [`Backpressure::ready`] yields while no work is in progress, before
/// it admits input above the limit.
const IDLE_POLLS: u32 = 256;

/// The byte accounting of one write, and the limit on its work in progress.
///
/// Each byte that a write accepted is in one of three states:
///
/// 1. Pending: not compressed yet. This is the input queue, the data that a strategy coalesces
///    before compression, and the chunks in compression. See [`Self::pending_bytes`].
/// 2. Buffered: compressed, but not given to the output yet. See [`Self::buffered_bytes`].
/// 3. Written: given to the output. See [`Self::written_bytes`].
///
/// [`Self::estimated_size`] is the written bytes, plus the buffered bytes, plus the estimated
/// compressed size of the pending bytes. Pending bytes count in a tree of scopes, made with
/// [`Self::child`], because data compresses at a different ratio in each column and form. Each
/// scope has its own pending count and its own ratio. A scope without a sample uses the ratio of
/// its nearest ancestor with a sample, then the ratio over all the samples, then one.
///
/// # Limit
///
/// The limit applies to the held bytes: all the buffered bytes, the chunks in compression, and
/// the bytes that the output did not store yet. See [`Self::held_bytes`].
///
/// Some of the held bytes are work in progress: work that completes without more input, such as
/// a chunk in compression, a segment whose turn to be written came, or an upload that runs in a
/// task. A holder marks them with [`BackpressureReservation::in_progress`]. Bytes that can wait
/// for more input must not be marked.
///
/// A write takes the next chunk from its input while the held bytes are below the limit, see
/// [`Self::ready`]. It also takes a chunk when no work is in progress, because then only more
/// input can release the held bytes. Thus the held bytes can go above the limit, for example
/// while a dictionary layout holds back the segments that follow it.
///
/// Clones share the same counts, so a handle can be captured before the write begins and polled
/// while it runs. [`Self::share_limit`] makes the accounting of another write under the same
/// limit.
#[derive(Clone, Debug)]
pub struct Backpressure {
    write: Arc<WriteState>,
    scope: Arc<Scope>,
}

/// A limit, and the held bytes and the bytes in progress of all the writes that share it.
#[derive(Debug)]
struct Limit {
    limit: u64,
    held: AtomicU64,
    in_progress: AtomicU64,
    waiters: Mutex<Vec<Waker>>,
}

/// The counts of one write.
#[derive(Debug)]
struct WriteState {
    limit: Arc<Limit>,
    written: Arc<AtomicU64>,
    buffered: AtomicU64,
    scopes: Mutex<Vec<Arc<Scope>>>,
    overall: Ratio,
    /// The uncompressed bytes of the chunks that were written as constants, which take no space.
    constant: AtomicU64,
}

/// The pending bytes and the compression ratio of the data in one form.
#[derive(Debug, Default)]
struct Scope {
    pending: AtomicU64,
    ratio: Ratio,
    parent: Option<Arc<Scope>>,
}

/// The compressed bytes out and the uncompressed bytes in, over all the recorded samples.
#[derive(Debug, Default)]
struct Ratio {
    totals: Mutex<RatioTotals>,
}

#[derive(Debug, Default)]
struct RatioTotals {
    uncompressed: u64,
    compressed: u64,
}

impl Ratio {
    fn record(&self, uncompressed: u64, compressed: u64) {
        let mut totals = self.totals.lock();
        totals.uncompressed = totals.uncompressed.saturating_add(uncompressed);
        totals.compressed = totals.compressed.saturating_add(compressed);
    }

    fn measured(&self, extra_uncompressed: u64) -> Option<f64> {
        let totals = self.totals.lock();
        if totals.uncompressed == 0 {
            return None;
        }

        let denominator = totals.uncompressed.saturating_add(extra_uncompressed);
        Some(totals.compressed as f64 / denominator as f64)
    }
}

impl Scope {
    fn ratio(&self) -> Option<f64> {
        self.ratio
            .measured(0)
            .or_else(|| self.parent.as_ref().and_then(|parent| parent.ratio()))
    }
}

impl Limit {
    fn new(limit: u64) -> Self {
        Self {
            // A limit of zero would never admit a chunk.
            limit: limit.max(1),
            held: AtomicU64::new(0),
            in_progress: AtomicU64::new(0),
            waiters: Mutex::new(Vec::new()),
        }
    }

    fn is_below(&self) -> bool {
        self.held.load(Ordering::Acquire) < self.limit
    }

    fn is_idle(&self) -> bool {
        self.in_progress.load(Ordering::Acquire) == 0
    }

    fn has_room(&self) -> bool {
        self.is_below() || self.is_idle()
    }

    fn release(&self, held: u64, in_progress: u64) {
        self.held.fetch_sub(held, Ordering::AcqRel);
        self.in_progress.fetch_sub(in_progress, Ordering::AcqRel);
        if !self.has_room() {
            return;
        }

        let waiters = std::mem::take(&mut *self.waiters.lock());
        for waiter in waiters {
            waiter.wake();
        }
    }
}

impl Default for Backpressure {
    fn default() -> Self {
        Self::new()
    }
}

impl Backpressure {
    /// Creates the accounting of a write that never waits.
    pub fn new() -> Self {
        Self::with_limit(u64::MAX)
    }

    /// Creates the accounting of a write that waits while it holds `limit` or more bytes and some
    /// of them are in progress.
    pub fn with_limit(limit: u64) -> Self {
        Self::for_limit(Arc::new(Limit::new(limit)))
    }

    /// Creates the accounting of another write, which shares the limit, the held bytes and the
    /// bytes in progress of this one.
    pub fn share_limit(&self) -> Self {
        Self::for_limit(Arc::clone(&self.write.limit))
    }

    fn for_limit(limit: Arc<Limit>) -> Self {
        let scope = Arc::new(Scope::default());

        Self {
            write: Arc::new(WriteState {
                limit,
                written: Arc::default(),
                buffered: AtomicU64::new(0),
                scopes: Mutex::new(vec![Arc::clone(&scope)]),
                overall: Ratio::default(),
                constant: AtomicU64::new(0),
            }),
            scope,
        }
    }

    /// Creates a scope for data in a new form, which inherits the ratio of this scope until it
    /// has a sample of its own.
    pub fn child(&self) -> Self {
        let scope = Arc::new(Scope {
            parent: Some(Arc::clone(&self.scope)),
            ..Scope::default()
        });

        let mut scopes = self.write.scopes.lock();
        // Remove the scopes that no handle or reservation uses.
        scopes.retain(|scope| Arc::strong_count(scope) > 1);
        scopes.push(Arc::clone(&scope));
        drop(scopes);

        Self {
            write: Arc::clone(&self.write),
            scope,
        }
    }

    /// Returns the bytes that the write gave to the output.
    pub fn written_bytes(&self) -> u64 {
        self.write.written.load(Ordering::Relaxed)
    }

    /// Returns the compressed bytes that the write holds and did not give to the output yet.
    pub fn buffered_bytes(&self) -> u64 {
        self.write.buffered.load(Ordering::Relaxed)
    }

    /// Returns the bytes that the write accepted but did not compress yet, in all the scopes.
    pub fn pending_bytes(&self) -> u64 {
        self.write
            .scopes
            .lock()
            .iter()
            .map(|scope| scope.pending.load(Ordering::Relaxed))
            .sum()
    }

    /// Returns the bytes that count on the limit, over all the writes that share the limit.
    pub fn held_bytes(&self) -> u64 {
        self.write.limit.held.load(Ordering::Acquire)
    }

    /// Returns the bytes of the work in progress, over all the writes that share the limit.
    pub fn in_progress_bytes(&self) -> u64 {
        self.write.limit.in_progress.load(Ordering::Acquire)
    }

    /// Returns the compressed bytes divided by the uncompressed bytes over all the samples of the
    /// write, or one if there is no sample.
    ///
    /// The constant bytes are included only after the first compressed sample. Thus a write that
    /// starts with constant columns does not estimate its other data at zero bytes.
    pub fn compression_ratio(&self) -> f64 {
        self.write
            .overall
            .measured(self.write.constant.load(Ordering::Relaxed))
            .unwrap_or(DEFAULT_COMPRESSION_RATIO)
    }

    /// Returns the estimated compressed size of the pending bytes in all the scopes.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the ratios are not negative, and the cast saturates at u64::MAX"
    )]
    pub fn estimated_pending_bytes(&self) -> u64 {
        let fallback = self.compression_ratio();
        let estimate: f64 = self
            .write
            .scopes
            .lock()
            .iter()
            .map(|scope| {
                let pending = scope.pending.load(Ordering::Relaxed);
                if pending == 0 {
                    return 0.0;
                }
                pending as f64 * scope.ratio().unwrap_or(fallback)
            })
            .sum();
        estimate.round() as u64
    }

    /// Returns the estimated size of the output if the write finished now.
    ///
    /// The estimate does not include the footer of a file, which the write makes when it
    /// finishes. It can go down a small amount when a measured compression ratio changes.
    pub fn estimated_size(&self) -> u64 {
        self.written_bytes()
            .saturating_add(self.buffered_bytes())
            .saturating_add(self.estimated_pending_bytes())
    }

    /// Wraps the output sink so each successful write contributes to [`Self::written_bytes`].
    pub fn track_output<W: VortexWrite>(&self, sink: W) -> impl VortexWrite + use<W> {
        CountingVortexWrite::with_counter(sink, Arc::clone(&self.write.written))
    }

    /// Records that `uncompressed` bytes of the data in this scope compressed to `compressed`
    /// bytes.
    pub fn record_ratio(&self, uncompressed: u64, compressed: u64) {
        self.scope.ratio.record(uncompressed, compressed);
        self.write.overall.record(uncompressed, compressed);
    }

    /// Records that `uncompressed` bytes of a chunk were written as a constant, which takes no
    /// space in the output.
    pub fn record_constant(&self, uncompressed: u64) {
        self.write
            .constant
            .fetch_add(uncompressed, Ordering::Relaxed);
    }

    /// Counts `bytes` as pending in this scope until the returned reservation is dropped.
    pub fn reserve_pending(&self, bytes: u64) -> BackpressureReservation {
        self.scope.pending.fetch_add(bytes, Ordering::Relaxed);
        self.reservation(State::Pending, bytes)
    }

    /// Counts `bytes` as buffered until the returned reservation is dropped.
    pub fn reserve_buffered(&self, bytes: u64) -> BackpressureReservation {
        self.write.buffered.fetch_add(bytes, Ordering::Relaxed);
        self.write.limit.held.fetch_add(bytes, Ordering::AcqRel);
        self.reservation(State::Buffered, bytes)
    }

    /// Counts `bytes` that the output holds as work in progress until the returned reservation is
    /// dropped.
    ///
    /// An output uses this for written bytes that it did not store yet, such as an upload that
    /// runs in a task. The bytes stay in the written count.
    pub fn reserve_written(&self, bytes: u64) -> BackpressureReservation {
        self.reservation(State::Written, bytes).in_progress()
    }

    /// Waits until the held bytes are below the limit, or no work is in progress.
    pub async fn ready(&self) {
        let limit = &self.write.limit;
        let mut idle_polls = 0;

        poll_fn(|cx| {
            if limit.is_below() {
                return Poll::Ready(());
            }

            // A task that was woken to continue held work did not mark it in progress yet. Let
            // the other tasks run before the conclusion that only more input releases the bytes.
            if limit.is_idle() {
                if idle_polls >= IDLE_POLLS {
                    return Poll::Ready(());
                }

                idle_polls += 1;
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            idle_polls = 0;

            let mut waiters = limit.waiters.lock();
            if !waiters.iter().any(|waiter| waiter.will_wake(cx.waker())) {
                waiters.push(cx.waker().clone());
            }
            drop(waiters);

            // A release between the first check and the registration did not see this waker.
            if limit.has_room() {
                return Poll::Ready(());
            }

            Poll::Pending
        })
        .await
    }

    fn reservation(&self, state: State, bytes: u64) -> BackpressureReservation {
        BackpressureReservation {
            backpressure: self.clone(),
            state,
            bytes,
            in_progress: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum State {
    Pending,
    Buffered,
    Written,
}

/// A claim on the counts of a [`Backpressure`], released when dropped.
#[derive(Debug)]
pub struct BackpressureReservation {
    backpressure: Backpressure,
    state: State,
    bytes: u64,
    in_progress: bool,
}

impl BackpressureReservation {
    /// Returns the number of bytes held by this reservation.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Also counts these bytes as work in progress until the reservation is dropped.
    ///
    /// Call this only for work that completes without more input. See [`Backpressure`].
    pub fn in_progress(mut self) -> Self {
        if !self.in_progress {
            let limit = &self.backpressure.write.limit;
            // Buffered bytes are held from the time of their reservation.
            if !matches!(self.state, State::Buffered) {
                limit.held.fetch_add(self.bytes, Ordering::AcqRel);
            }
            limit.in_progress.fetch_add(self.bytes, Ordering::AcqRel);
            self.in_progress = true;
        }

        self
    }
}

impl Drop for BackpressureReservation {
    fn drop(&mut self) {
        let in_progress = if self.in_progress { self.bytes } else { 0 };

        let held = match self.state {
            State::Pending => {
                let pending = &self.backpressure.scope.pending;
                pending.fetch_sub(self.bytes, Ordering::Relaxed);
                in_progress
            }
            State::Buffered => {
                let buffered = &self.backpressure.write.buffered;
                buffered.fetch_sub(self.bytes, Ordering::Relaxed);
                self.bytes
            }
            State::Written => in_progress,
        };

        if held > 0 {
            self.backpressure.write.limit.release(held, in_progress);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::pin::pin;
    use std::sync::Barrier;
    use std::task::Context;

    use super::*;

    /// Polls `ready` past the grace period for work that did not mark itself yet.
    fn admits(backpressure: &Backpressure) -> bool {
        let mut ready = pin!(backpressure.ready());
        let mut cx = Context::from_waker(Waker::noop());

        (0..=IDLE_POLLS).any(|_| ready.as_mut().poll(&mut cx).is_ready())
    }

    #[tokio::test]
    async fn reservations_and_successful_writes_count_toward_size() -> std::io::Result<()> {
        let accounting = Backpressure::new();
        let pending = accounting.reserve_pending(16);
        let buffered = accounting.reserve_buffered(32);
        let mut storage = [0; 64];
        let mut output = accounting.track_output(Cursor::new(&mut storage[..]));
        output.write_all([0; 64]).await?;
        assert_eq!(accounting.estimated_size(), 16 + 32 + 64);

        drop((pending, buffered));
        assert!(output.write_all([0]).await.is_err());
        assert_eq!(accounting.estimated_size(), 64);
        Ok(())
    }

    #[test]
    fn pending_bytes_use_the_closest_measured_ratio() {
        let root = Backpressure::new();
        let values = root.child();
        let codes = values.child();
        let _root = root.reserve_pending(1000);
        let _codes = codes.reserve_pending(1000);

        root.record_constant(100);
        assert_eq!(root.estimated_pending_bytes(), 2000);
        values.record_ratio(100, 40);
        // The root includes the constant in its overall ratio. Codes inherit the values' ratio.
        assert_eq!(root.estimated_pending_bytes(), 200 + 400);
        codes.record_ratio(100, 50);
        assert_eq!(root.estimated_pending_bytes(), 300 + 500);
    }

    #[test]
    fn a_reservation_keeps_its_scope_alive() {
        let root = Backpressure::new();
        let child = root.child();
        let scope = Arc::downgrade(&child.scope);
        let pending = child.reserve_pending(10);
        drop(child);

        drop(root.child());
        assert_eq!(root.pending_bytes(), 10);
        drop(pending);
        drop(root.child());
        assert!(scope.upgrade().is_none());
    }

    #[test]
    fn ratio_accumulates_samples_and_extra_uncompressed() {
        let ratio = Ratio::default();
        assert_eq!(ratio.measured(0), None);
        assert_eq!(ratio.measured(100), None);

        ratio.record(0, 50);
        assert_eq!(ratio.measured(0), None);

        ratio.record(100, 50);
        assert_eq!(ratio.measured(0), Some(1.0));
        assert_eq!(ratio.measured(100), Some(0.5));

        ratio.record(100, 20);
        assert_eq!(ratio.measured(0), Some(0.6));
    }

    #[test]
    fn concurrent_ratio_record_never_collapses_pending_estimate() {
        let root = Backpressure::new();
        let child = root.child();
        let _pending = child.reserve_pending(1000);
        let start = Barrier::new(2);

        std::thread::scope(|scope| {
            let recorder = child.clone();
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for _ in 0..10_000 {
                    recorder.record_ratio(100, 40);
                }
            });

            start.wait();
            for _ in 0..10_000 {
                let estimate = root.estimated_pending_bytes();
                assert!(
                    estimate == 1000 || estimate == 400,
                    "unexpected torn estimate: {estimate}"
                );
                let ratio = root.compression_ratio();
                assert!(
                    ratio == 1.0 || (ratio - 0.4).abs() < 1e-12,
                    "unexpected torn ratio: {ratio}"
                );
            }
        });

        assert_eq!(root.estimated_pending_bytes(), 400);
    }

    #[test]
    fn ready_waits_while_the_held_bytes_are_at_the_limit_and_work_is_in_progress() {
        let backpressure = Backpressure::with_limit(10);
        assert!(admits(&backpressure));

        // Pending bytes that are not in progress do not count on the limit.
        let _at_rest = backpressure.reserve_pending(100);
        assert_eq!(backpressure.held_bytes(), 0);

        // Buffered bytes count, but only more input can release them while no work is in
        // progress.
        let waiting = backpressure.reserve_buffered(12);
        assert_eq!(backpressure.held_bytes(), 12);
        assert!(admits(&backpressure));

        let compressing = backpressure.reserve_pending(6).in_progress();
        assert_eq!(backpressure.held_bytes(), 18);
        assert_eq!(backpressure.in_progress_bytes(), 6);
        assert!(!admits(&backpressure));

        drop(compressing);
        assert!(admits(&backpressure));

        let writing = waiting.in_progress();
        assert_eq!(backpressure.held_bytes(), 12);
        assert!(!admits(&backpressure));

        drop(writing);
        assert_eq!(backpressure.held_bytes(), 0);
        assert_eq!(backpressure.in_progress_bytes(), 0);
    }

    #[test]
    fn writes_that_share_a_limit_share_the_held_bytes() {
        let first = Backpressure::with_limit(1);
        let second = first.share_limit();

        let upload = first.reserve_written(8);
        assert!(!admits(&second));
        assert_eq!(second.in_progress_bytes(), 8);

        drop(upload);
        assert!(admits(&second));
    }

    #[tokio::test]
    async fn release_wakes_a_waiter() {
        let backpressure = Backpressure::with_limit(1);
        let reservation = backpressure.reserve_buffered(1).in_progress();

        let waiter = tokio::spawn({
            let backpressure = backpressure.clone();
            async move { backpressure.ready().await }
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());

        drop(reservation);
        waiter.await.unwrap();
    }
}
