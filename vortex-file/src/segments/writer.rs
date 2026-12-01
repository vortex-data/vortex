// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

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

/// A serialized segment ordered and queued for writing to the output sink.
///
/// The reservation counts the segment as buffered and in progress until the file writer finishes
/// writing all of its buffers, so every segment waiting on slow I/O counts toward the
/// [`Backpressure`] limit.
pub(crate) struct QueuedSegment {
    padding: Option<ByteBuffer>,
    buffers: Vec<ByteBuffer>,
    reservation: BackpressureReservation,
}

impl QueuedSegment {
    /// Returns the buffers to write in order and the reservation to drop once they are written.
    pub(crate) fn into_parts(
        self,
    ) -> (impl Iterator<Item = ByteBuffer>, BackpressureReservation) {
        (
            self.padding.into_iter().chain(self.buffers),
            self.reservation,
        )
    }
}

pub(crate) struct BufferedSegmentSink {
    segments: UnboundedSender<QueuedSegment>,
    byte_offset: AtomicU64,
    segment_specs: Mutex<Vec<SegmentSpec>>,
    /// Counts the segments that the sink has not written yet, so that the writer's buffered bytes
    /// include them.
    backpressure: Backpressure,
}

impl BufferedSegmentSink {
    pub(crate) fn new(
        byte_offset: u64,
        backpressure: Backpressure,
    ) -> (Self, UnboundedReceiver<QueuedSegment>) {
        let (segments, receiver) = unbounded();
        (
            Self {
                segments,
                byte_offset: AtomicU64::new(byte_offset),
                segment_specs: Default::default(),
                backpressure,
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

        // A closed receiver drops the queued segment with its reservation.
        drop(self.segments.unbounded_send(QueuedSegment {
            padding,
            buffers,
            reservation,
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
        let (sink, mut recv) = BufferedSegmentSink::new(0, tracker.clone());

        let mut pointer = SequenceId::root();
        let first = pointer.advance();
        let second = pointer.advance();
        let third = pointer.advance();

        // Later segments wait at collapse while `first` is live, counting only as buffered.
        let mut write_second = pin!(sink.write(second, vec![ByteBuffer::zeroed(24)]));
        let mut write_third = pin!(sink.write(third, vec![ByteBuffer::zeroed(16)]));
        assert!(poll!(write_second.as_mut()).is_pending());
        assert!(poll!(write_third.as_mut()).is_pending());
        assert_eq!(tracker.buffered_bytes(), 40);
        assert_eq!(tracker.in_progress_bytes(), 0);

        // Once `first` drops, both segments collapse and queue as work in progress without
        // waiting for the output consumer to drain `second` first.
        drop(first);
        write_second.await?;
        write_third.await?;
        assert_eq!(tracker.buffered_bytes(), 40);
        assert_eq!(tracker.in_progress_bytes(), 40);

        let (buffers, reservation) = recv
            .next()
            .await
            .ok_or_else(|| vortex_err!("The sink sent no segment"))?
            .into_parts();
        assert_eq!(buffers.map(|buf| buf.len()).sum::<usize>(), 24);
        drop(reservation);
        assert_eq!(tracker.buffered_bytes(), 16);
        assert_eq!(tracker.in_progress_bytes(), 16);

        let (buffers, reservation) = recv
            .next()
            .await
            .ok_or_else(|| vortex_err!("The sink sent no second segment"))?
            .into_parts();
        assert_eq!(buffers.map(|buf| buf.len()).sum::<usize>(), 16);
        drop(reservation);
        assert_eq!(tracker.buffered_bytes(), 0);
        assert_eq!(tracker.in_progress_bytes(), 0);

        Ok(())
    }
}
