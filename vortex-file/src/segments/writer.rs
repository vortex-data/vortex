// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::poll_fn;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Poll;
use std::task::Waker;

use async_trait::async_trait;
use futures::channel::mpsc::UnboundedReceiver;
use futures::channel::mpsc::UnboundedSender;
use futures::channel::mpsc::unbounded;
use parking_lot::Mutex;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSink;
use vortex_layout::sequence::SequenceId;

use crate::footer::SegmentSpec;

/// Maximum collapsed segments queued for a slow sink when [`Backpressure`] has no byte limit.
///
/// Allows one segment inside `VortexWrite::write_all` and one ready next segment, matching the
/// previous `bounded(1)` segment channel while staying after `SequenceId::collapse` so held-back
/// sequence IDs (such as dictionaries) can never deadlock.
pub(crate) const UNLIMITED_MAX_QUEUED_SEGMENTS: usize = 2;

/// Bounds how many collapsed segments may sit queued for the output sink when [`Backpressure`]
/// has no byte limit.
#[derive(Debug)]
pub(crate) struct SegmentQueueGate {
    limit: usize,
    queued: AtomicUsize,
    waiters: Mutex<Vec<Waker>>,
}

impl SegmentQueueGate {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            queued: AtomicUsize::new(0),
            waiters: Mutex::new(Vec::new()),
        }
    }

    fn has_room(&self) -> bool {
        self.queued.load(Ordering::Acquire) < self.limit
    }

    fn acquire(self: &Arc<Self>) -> QueuedSegmentPermit {
        self.queued.fetch_add(1, Ordering::AcqRel);
        QueuedSegmentPermit {
            gate: Arc::clone(self),
        }
    }

    /// Waits until fewer than `limit` collapsed segments are queued for the output sink.
    pub(crate) async fn ready(&self) {
        poll_fn(|cx| {
            if self.has_room() {
                return Poll::Ready(());
            }

            let mut waiters = self.waiters.lock();
            // A release before the lock was acquired did not see this waker.
            if self.has_room() {
                return Poll::Ready(());
            }
            if !waiters.iter().any(|waiter| waiter.will_wake(cx.waker())) {
                waiters.push(cx.waker().clone());
            }

            Poll::Pending
        })
        .await
    }
}

/// Releases one queued-segment slot on [`SegmentQueueGate`] when dropped.
pub(crate) struct QueuedSegmentPermit {
    gate: Arc<SegmentQueueGate>,
}

impl Drop for QueuedSegmentPermit {
    fn drop(&mut self) {
        self.gate.queued.fetch_sub(1, Ordering::AcqRel);
        if !self.gate.has_room() {
            return;
        }

        let waiters = std::mem::take(&mut *self.gate.waiters.lock());
        for waiter in waiters {
            waiter.wake();
        }
    }
}

/// Holds the accounting and optional sink-queue permit for a [`QueuedSegment`] until written.
pub(crate) struct QueuedSegmentGuard {
    _reservation: BackpressureReservation,
    _permit: Option<QueuedSegmentPermit>,
}

/// A serialized segment ordered and queued for writing to the output sink.
///
/// The reservation counts the segment as buffered and in progress until the file writer finishes
/// writing all of its buffers, so every segment waiting on slow I/O counts toward the
/// [`Backpressure`] limit.
pub(crate) struct QueuedSegment {
    padding: Option<ByteBuffer>,
    buffers: Vec<ByteBuffer>,
    guard: QueuedSegmentGuard,
}

impl QueuedSegment {
    /// Returns the buffers to write in order and the guard to drop once they are written.
    pub(crate) fn into_parts(self) -> (impl Iterator<Item = ByteBuffer>, QueuedSegmentGuard) {
        (self.padding.into_iter().chain(self.buffers), self.guard)
    }
}

pub(crate) struct BufferedSegmentSink {
    segments: UnboundedSender<QueuedSegment>,
    byte_offset: AtomicU64,
    segment_specs: Mutex<Vec<SegmentSpec>>,
    /// Counts the segments that the sink has not written yet, so that the writer's buffered bytes
    /// include them.
    backpressure: Backpressure,
    /// Caps collapsed segments waiting on a slow sink when `backpressure` has no byte limit.
    segment_gate: Option<Arc<SegmentQueueGate>>,
}

impl BufferedSegmentSink {
    pub(crate) fn new(
        byte_offset: u64,
        backpressure: Backpressure,
        segment_gate: Option<Arc<SegmentQueueGate>>,
    ) -> (Self, UnboundedReceiver<QueuedSegment>) {
        let (segments, receiver) = unbounded();
        (
            Self {
                segments,
                byte_offset: AtomicU64::new(byte_offset),
                segment_specs: Default::default(),
                backpressure,
                segment_gate,
            },
            receiver,
        )
    }

    /// Returns the recorded segment specs in segment ID order.
    pub(crate) fn segment_specs(&self) -> Arc<[SegmentSpec]> {
        let specs = self.segment_specs.lock();
        specs.clone().into()
    }
}

#[async_trait]
impl SegmentSink for BufferedSegmentSink {
    async fn write(
        &self,
        mut sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        // Segments reach the file in sequence order. While an earlier sequence ID is still held
        // upstream, later segments wait here as buffered bytes without counting as in progress.
        let segment_bytes: usize = buffers.iter().map(|buffer| buffer.len()).sum();
        let reservation = self.backpressure.reserve_buffered(segment_bytes as u64);

        // Wait for all sequence IDs before this one to drop. While `sequence_id` stays live below,
        // no later segment can pass `collapse`, giving exclusive access to `segment_specs` and the
        // FIFO output queue.
        sequence_id.collapse().await;

        // From here the segment waits only on the output sink, so mark it in progress and enqueue
        // it synchronously so `sequence_id` drops immediately and lets ready successors queue too.
        let reservation = reservation.in_progress();
        let permit = self.segment_gate.as_ref().map(SegmentQueueGate::acquire);

        let (segment_id, padding) = {
            let mut specs = self.segment_specs.lock();
            let segment_id = SegmentId::from(
                u32::try_from(specs.len())
                    .map_err(|_| vortex_err!("Too mant segments, u32 overflow"))?,
            );

            // The API requires us to write these buffers contiguously. Therefore, we can only
            // respect the alignment of the first one.
            // Don't worry, in most cases the caller knows what they're doing and will align the
            // buffers themselves, inserting padding buffers where necessary.
            let alignment = buffers
                .first()
                .map(|buffer| buffer.alignment())
                .unwrap_or_else(Alignment::none);
            let length = u32::try_from(segment_bytes)
                .map_err(|_| vortex_err!("segment buffer length exceeds maximum u32"))?;

            // Add any padding required to align the segment.
            let byte_offset = self.byte_offset.load(Ordering::Relaxed);
            let padding = byte_offset.next_multiple_of(alignment.as_usize() as u64) - byte_offset;
            let offset = byte_offset + padding;
            specs.push(SegmentSpec {
                offset,
                length,
                alignment,
            });

            self.byte_offset
                .store(byte_offset + padding + u64::from(length), Ordering::Relaxed);

            let padding = (padding > 0).then(|| ByteBuffer::zeroed(padding as usize));
            (segment_id, padding)
        };

        // A closed receiver drops the queued segment with its reservation and sink-queue permit.
        drop(self.segments.unbounded_send(QueuedSegment {
            padding,
            buffers,
            guard: QueuedSegmentGuard {
                _reservation: reservation,
                _permit: permit,
            },
        }));
        drop(sequence_id);

        Ok(segment_id)
    }
}

#[cfg(test)]
mod tests {
    use std::pin::pin;

    use futures::StreamExt;
    use futures::poll;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_io::Backpressure;
    use vortex_layout::segments::SegmentSink;
    use vortex_layout::sequence::SequenceId;

    use super::BufferedSegmentSink;

    #[tokio::test]
    async fn segments_count_in_progress_once_collapsed_until_written() -> VortexResult<()> {
        let tracker = Backpressure::new();
        let (sink, mut recv) = BufferedSegmentSink::new(0, tracker.clone(), None);

        let mut pointer = SequenceId::root();
        let first = pointer.advance();
        let second = pointer.advance();

        // The second segment waits until the first sequence ID is dropped.
        let mut write = pin!(sink.write(second, vec![ByteBuffer::zeroed(24)]));
        assert!(poll!(write.as_mut()).is_pending());
        assert_eq!(tracker.buffered_bytes(), 24);
        assert_eq!(tracker.in_progress_bytes(), 0);

        // Once collapsed, the segment queues as work in progress until its reservation drops.
        drop(first);
        write.await?;
        assert_eq!(tracker.buffered_bytes(), 24);
        assert_eq!(tracker.in_progress_bytes(), 24);

        let (buffers, reservation) = recv
            .next()
            .await
            .ok_or_else(|| vortex_err!("The sink sent no segment"))?
            .into_parts();
        assert_eq!(buffers.map(|buf| buf.len()).sum::<usize>(), 24);
        drop(reservation);
        assert_eq!(tracker.buffered_bytes(), 0);
        assert_eq!(tracker.in_progress_bytes(), 0);

        Ok(())
    }
}
