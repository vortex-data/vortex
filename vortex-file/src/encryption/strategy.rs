// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSeal;
use vortex_layout::segments::SegmentSink;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequencePointer;
use vortex_session::VortexSession;

use crate::encryption::Encrypted;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;

/// The strategy that the file writer wraps around a layout strategy, so that every data segment
/// it writes is encrypted with one key, and its layout is wrapped in a `vortex.encrypted` layout.
///
/// It seals the segments of its child through the segment sink that it is given. The sink
/// assigns the segment id that the ciphertext is bound to.
pub(crate) struct EncryptingStrategy {
    child: Arc<dyn LayoutStrategy>,
    seal: SegmentSeal,
    /// The index of the cipher's spec in the footer's encryption specs.
    spec: u16,
}

impl EncryptingStrategy {
    pub(crate) fn new(child: Arc<dyn LayoutStrategy>, cipher: SegmentCipher, spec: u16) -> Self {
        let seal: SegmentSeal = Arc::new(move |segment_id, buffers| {
            cipher.encrypt(SegmentRole::Data(*segment_id), &buffers, Alignment::none())
        });

        Self { child, seal, spec }
    }
}

#[async_trait]
impl LayoutStrategy for EncryptingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let sink = Arc::new(SealingSegmentSink {
            inner: segment_sink,
            seal: Arc::clone(&self.seal),
        });
        let child = self
            .child
            .write_stream(ctx, sink, stream, eof, session)
            .await?;

        Ok(Encrypted::wrap(child, self.spec))
    }
}

/// A segment sink that seals every segment with one seal.
struct SealingSegmentSink {
    inner: SegmentSinkRef,
    seal: SegmentSeal,
}

#[async_trait]
impl SegmentSink for SealingSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.inner
            .write_sealed(sequence_id, buffers, Arc::clone(&self.seal))
            .await
    }

    /// A segment that a nested node seals keeps that seal, so the nearest node wins.
    async fn write_sealed(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
        seal: SegmentSeal,
    ) -> VortexResult<SegmentId> {
        self.inner.write_sealed(sequence_id, buffers, seal).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AssignId;

    #[async_trait]
    impl SegmentSink for AssignId {
        async fn write(
            &self,
            _seq: SequenceId,
            _buffers: Vec<ByteBuffer>,
        ) -> VortexResult<SegmentId> {
            unreachable!("a sealed write must carry its seal")
        }

        async fn write_sealed(
            &self,
            _seq: SequenceId,
            buffers: Vec<ByteBuffer>,
            seal: SegmentSeal,
        ) -> VortexResult<SegmentId> {
            let id = SegmentId::from(42u32);
            assert_eq!(seal(id, buffers)?.as_slice(), &[42]);
            Ok(id)
        }
    }

    #[tokio::test]
    async fn nested_sink_preserves_innermost_seal_and_assigned_id() -> VortexResult<()> {
        let outer = SealingSegmentSink {
            inner: Arc::new(AssignId),
            seal: Arc::new(|_, _| unreachable!("outer seal must not replace an inner seal")),
        };
        let inner = SealingSegmentSink {
            inner: Arc::new(outer),
            seal: Arc::new(|id, buffers| {
                assert_eq!(*id, 42);
                assert_eq!(buffers[0].as_slice(), b"data");
                Ok(ByteBuffer::copy_from([42u8]))
            }),
        };
        let id = inner
            .write(
                SequenceId::root().advance(),
                vec![ByteBuffer::copy_from(b"data")],
            )
            .await?;
        assert_eq!(*id, 42);
        Ok(())
    }
}
