// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::pin_mut;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ConstantArray;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt as _;

#[derive(Clone)]
pub struct BufferedStrategy {
    child: Arc<dyn LayoutStrategy>,
    buffer_size: u64,
}

impl BufferedStrategy {
    pub fn new<S: LayoutStrategy>(child: S, buffer_size: u64) -> Self {
        Self {
            child: Arc::new(child),
            buffer_size,
        }
    }
}

#[async_trait]
impl LayoutStrategy for BufferedStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let coalesce_strings = dtype.is_utf8() || dtype.is_binary();
        let buffer_size = self.buffer_size;
        let backpressure = ctx.backpressure().clone();

        let buffered_stream = try_stream! {
            let stream = stream.peekable();
            pin_mut!(stream);

            let mut nbytes = 0u64;
            let mut chunks = VecDeque::<(ArrayRef, Definedness, _)>::new();

            while let Some(chunk) = stream.as_mut().next().await {
                let (sequence_id, chunk, defined) = chunk?.into_parts();
                // Sorted labels can span many compression blocks. A longer constant has the
                // same payload, so it can keep the previous block's reservation.
                if coalesce_strings
                    && defined.all_true()
                    && let Some(scalar) = chunk.as_constant()
                    && let Some((previous, previous_defined, _)) = chunks.back_mut()
                    && previous_defined.all_true()
                    && previous.as_constant() == Some(scalar)
                    && let Some(len) = previous.len().checked_add(chunk.len())
                {
                    *previous = ConstantArray::new(scalar.clone(), len).into_array();
                    *previous_defined = Definedness::new_true(len);
                } else {
                    let chunk_size = chunk.nbytes();
                    nbytes += chunk_size;
                    chunks.push_back((chunk, defined, backpressure.reserve_buffered(chunk_size)));
                }

                // If this is the last element, flush everything.
                if stream.as_mut().peek().await.is_none() {
                    let mut sequence_ptr = sequence_id.descend();
                    while let Some((chunk, defined, reservation)) = chunks.pop_front() {
                        drop(reservation);
                        yield SequentialChunk::try_new(sequence_ptr.advance(), chunk, defined)?
                    }
                    break;
                }

                if nbytes < 2 * buffer_size {
                    continue;
                };

                // Wait until we're at 2x the buffer size before flushing 1x the buffer size.
                // This avoids small tail stragglers being flushed at the end of the file.
                let mut sequence_ptr = sequence_id.descend();
                while nbytes > buffer_size {
                    let Some((chunk, defined, reservation)) = chunks.pop_front() else {
                        break;
                    };
                    nbytes -= reservation.bytes();
                    drop(reservation);
                    yield SequentialChunk::try_new(sequence_ptr.advance(), chunk, defined)?
                }
            }
        };

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, buffered_stream).sendable(),
                eof,
                session,
            )
            .await
    }
}
