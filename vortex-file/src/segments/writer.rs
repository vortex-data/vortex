// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use async_channel::Sender;
use async_trait::async_trait;
use futures::channel::oneshot;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSeal;
use vortex_layout::segments::SegmentSink;
use vortex_layout::sequence::SequenceId;

/// A segment on its way to the file, in file order.
///
/// The writer aligns the segment at its write position and records where it put it. It drops the
/// reservation after it writes the segment, so the bytes of a segment are always in the buffered
/// bytes or in the bytes written.
pub(crate) enum SegmentBuffer {
    Ready(ResolvedSegment),
    /// Reserve the position in file order before sealing starts.
    Sealing(oneshot::Receiver<VortexResult<ResolvedSegment>>),
}

/// A segment that is ready to write.
pub(crate) struct ResolvedSegment {
    pub(crate) buffers: Vec<ByteBuffer>,
    pub(crate) alignment: Alignment,
    pub(crate) reservation: BackpressureReservation,
}

impl SegmentBuffer {
    /// Wait for the bytes of the segment.
    pub(crate) async fn resolve(self) -> VortexResult<ResolvedSegment> {
        match self {
            Self::Ready(segment) => Ok(segment),
            Self::Sealing(receiver) => receiver
                .await
                .map_err(|_| vortex_err!("Segment seal was cancelled"))?,
        }
    }
}

/// The segment sink of a file. It assigns segment ids in file order, and the writer records the
/// offset of each segment when it writes it.
pub(crate) struct BufferedSegmentSink {
    segments: Sender<SegmentBuffer>,
    next_id: AtomicU32,
    /// Counts the segments that the sink has not written yet, so that the writer's buffered bytes
    /// include them.
    backpressure: Backpressure,
}

impl BufferedSegmentSink {
    pub(crate) fn new(segments: Sender<SegmentBuffer>, backpressure: Backpressure) -> Self {
        Self {
            segments,
            next_id: AtomicU32::new(0),
            backpressure,
        }
    }

    /// Wait for the turn of `sequence_id`, and assign the next segment id.
    ///
    /// The caller must send the segment before it drops `sequence_id`, so that the ids follow
    /// the file order.
    async fn next_segment(
        &self,
        sequence_id: &mut SequenceId,
        buffers: &[ByteBuffer],
    ) -> VortexResult<(SegmentId, Alignment, BackpressureReservation)> {
        // Segments reach the file in sequence order. A layout that holds an early sequence ID,
        // such as a dictionary that writes its values last, can hold back every later segment
        // until the end of the file. Count the segment as buffered until the writer writes it.
        let segment_bytes: usize = buffers.iter().map(ByteBuffer::len).sum();
        let reservation = self.backpressure.reserve_buffered(segment_bytes as u64);

        // We wait for all segment IDs before this one to be dropped. Then while we hold a strong
        // reference to this one, we essentially have an exclusive lock on the segment writer.
        sequence_id.collapse().await;

        // The sequence ID orders this call after all earlier ones, so no other call changes the
        // counter until this one returns.
        let segment_id = self.next_id.load(Ordering::Relaxed);
        let next_id = segment_id
            .checked_add(1)
            .ok_or_else(|| vortex_err!("Too many segments, u32 overflow"))?;
        self.next_id.store(next_id, Ordering::Relaxed);

        // The API requires us to write these buffers contiguously. Therefore, we can only
        // respect the alignment of the first one.
        // Don't worry, in most cases the caller knows what they're doing and will align the
        // buffers themselves, inserting padding buffers where necessary.
        let alignment = buffers
            .first()
            .map(ByteBuffer::alignment)
            .unwrap_or_else(Alignment::none);

        Ok((SegmentId::from(segment_id), alignment, reservation))
    }
}

#[async_trait]
impl SegmentSink for BufferedSegmentSink {
    async fn write(
        &self,
        mut sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        let (segment_id, alignment, reservation) =
            self.next_segment(&mut sequence_id, &buffers).await?;

        // A failed send drops the segment with its reservation. The writer has failed already,
        // and reports why itself.
        drop(
            self.segments
                .send(SegmentBuffer::Ready(ResolvedSegment {
                    buffers,
                    alignment,
                    reservation,
                }))
                .await,
        );

        Ok(segment_id)
    }

    async fn write_sealed(
        &self,
        mut sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
        seal: SegmentSeal,
    ) -> VortexResult<SegmentId> {
        let (segment_id, alignment, reservation) =
            self.next_segment(&mut sequence_id, &buffers).await?;

        // Reserve the segment's place in the stream, then release the ordering before sealing,
        // so that later segments, of this column or others, are not held up by it.
        let (sealed_tx, sealed_rx) = oneshot::channel();
        drop(self.segments.send(SegmentBuffer::Sealing(sealed_rx)).await);
        drop(sequence_id);

        let sealed = seal(segment_id, buffers).map(|bytes| {
            // Keep the input charged throughout sealing. Hand the writer a
            // reservation for the actual output, including any nonce and tag.
            let size = bytes.len() as u64;
            let reservation = if size == reservation.bytes() {
                reservation
            } else {
                self.backpressure.reserve_buffered(size)
            };
            ResolvedSegment {
                buffers: vec![bytes],
                alignment,
                reservation,
            }
        });
        let failed = sealed.is_err();

        // The file writer reports the error it receives, before it awaits the layout. If it
        // dropped the receiver, it failed already, and reports why itself.
        drop(sealed_tx.send(sealed));
        if failed {
            vortex_bail!("Failed to seal segment {}", *segment_id);
        }

        Ok(segment_id)
    }
}

#[cfg(test)]
mod tests {
    use std::pin::pin;
    use std::sync::Arc;

    use async_channel::bounded;
    use futures::poll;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_io::Backpressure;
    use vortex_layout::segments::SegmentSeal;
    use vortex_layout::segments::SegmentSink;
    use vortex_layout::sequence::SequenceId;

    use super::BufferedSegmentSink;

    #[tokio::test]
    async fn segments_count_as_buffered_until_written() -> VortexResult<()> {
        let tracker = Backpressure::new();
        let (send, recv) = bounded(4);
        let sink = BufferedSegmentSink::new(send, tracker.clone());

        let mut pointer = SequenceId::root();
        let first = pointer.advance();
        let second = pointer.advance();

        // The second segment waits until the first sequence ID is dropped.
        let mut write = pin!(sink.write(second, vec![ByteBuffer::zeroed(24)]));
        assert!(poll!(write.as_mut()).is_pending());
        assert_eq!(tracker.buffered_bytes(), 24);

        // A sent segment counts until the writer drops its reservation.
        drop(first);
        write.await?;
        assert_eq!(tracker.buffered_bytes(), 24);

        let segment = recv
            .recv()
            .await
            .map_err(|e| vortex_err!("The sink sent no segment: {e}"))?
            .resolve()
            .await?;
        assert_eq!(
            segment.buffers.iter().map(ByteBuffer::len).sum::<usize>(),
            24
        );
        assert_eq!(tracker.buffered_bytes(), 24);

        drop(segment.reservation);
        assert_eq!(tracker.buffered_bytes(), 0);

        Ok(())
    }

    #[tokio::test]
    async fn sealing_charges_input_then_output() -> VortexResult<()> {
        let tracker = Backpressure::new();
        let (send, recv) = bounded(1);
        let sink = BufferedSegmentSink::new(send, tracker.clone());
        let during = tracker.clone();
        let seal: SegmentSeal = Arc::new(move |_, _| {
            assert_eq!(during.buffered_bytes(), 8);
            Ok(ByteBuffer::zeroed(36))
        });
        sink.write_sealed(
            SequenceId::root().advance(),
            vec![ByteBuffer::zeroed(8)],
            seal,
        )
        .await?;
        assert_eq!(tracker.buffered_bytes(), 36);
        let segment = recv
            .recv()
            .await
            .map_err(|e| vortex_err!("{e}"))?
            .resolve()
            .await?;
        assert_eq!(tracker.buffered_bytes(), 36);
        drop(segment);
        assert_eq!(tracker.buffered_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn sealed_segments_are_sealed_with_their_ids_in_order() -> VortexResult<()> {
        let (send, recv) = bounded(4);
        let tracker = Backpressure::new();
        let sink = BufferedSegmentSink::new(send, tracker.clone());

        // The seal replaces the bytes with the segment id, so the test sees which id it got.
        let seal: SegmentSeal =
            Arc::new(|segment_id, _buffers| Ok(ByteBuffer::copy_from(segment_id.to_le_bytes())));

        let mut pointer = SequenceId::root();
        let first = pointer.advance();
        let second = pointer.advance();
        let third = pointer.advance();

        // Written out of order, the segments still get ids and file positions in sequence order.
        let third = sink.write_sealed(third, vec![ByteBuffer::zeroed(8)], Arc::clone(&seal));
        let second = sink.write(second, vec![ByteBuffer::zeroed(8)]);
        let mut third = pin!(third);
        let mut second = pin!(second);
        assert!(poll!(third.as_mut()).is_pending());
        assert!(poll!(second.as_mut()).is_pending());
        assert!(recv.is_empty());
        let first = sink.write_sealed(first, vec![ByteBuffer::zeroed(8)], seal);
        let (first, second, third) = futures::try_join!(first, second, third)?;
        assert_eq!((*first, *second, *third), (0, 1, 2));

        assert_eq!(tracker.buffered_bytes(), 4 + 8 + 4);
        let mut written = Vec::new();
        for _ in 0..3 {
            let segment = recv
                .recv()
                .await
                .map_err(|e| vortex_err!("The sink sent no segment: {e}"))?
                .resolve()
                .await?;
            written.push(segment.buffers);
        }
        assert_eq!(tracker.buffered_bytes(), 0);
        assert_eq!(written[0], vec![ByteBuffer::copy_from(0u32.to_le_bytes())]);
        assert_eq!(written[1], vec![ByteBuffer::zeroed(8)]);
        assert_eq!(written[2], vec![ByteBuffer::copy_from(2u32.to_le_bytes())]);

        Ok(())
    }
}
