// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSink;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequencePointer;
use vortex_session::VortexSession;

use crate::encryption::Encrypted;
use crate::encryption::SegmentCipher;
use crate::segments::writer::BufferedSegmentSink;

/// The strategy that the file writer wraps around a layout strategy, so that every data segment
/// it writes is encrypted with one key, and its layout is wrapped in a `vortex.encrypted` layout.
///
/// It writes to the file's segment sink directly, whichever sink it is given, because only that
/// sink knows the segment ids that the ciphertext is bound to.
pub(crate) struct EncryptingStrategy {
    child: Arc<dyn LayoutStrategy>,
    file: Arc<BufferedSegmentSink>,
    cipher: SegmentCipher,
    /// The index of the cipher's spec in the footer's encryption specs.
    spec: u16,
}

impl EncryptingStrategy {
    pub(crate) fn new(
        child: Arc<dyn LayoutStrategy>,
        file: Arc<BufferedSegmentSink>,
        cipher: SegmentCipher,
        spec: u16,
    ) -> Self {
        Self {
            child,
            file,
            cipher,
            spec,
        }
    }
}

#[async_trait]
impl LayoutStrategy for EncryptingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        _segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let sink = Arc::new(EncryptingSegmentSink {
            file: Arc::clone(&self.file),
            cipher: self.cipher.clone(),
        });
        let child = self
            .child
            .write_stream(ctx, sink, stream, eof, session)
            .await?;
        Ok(Encrypted::wrap(child, self.spec))
    }
}

/// A segment sink that encrypts every segment with one cipher.
struct EncryptingSegmentSink {
    file: Arc<BufferedSegmentSink>,
    cipher: SegmentCipher,
}

#[async_trait]
impl SegmentSink for EncryptingSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.file
            .write_segment(sequence_id, buffers, Some(&self.cipher))
            .await
    }
}
