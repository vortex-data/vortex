// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io;
use std::pin::Pin;
use std::task::Context;
use std::task::Poll;
use std::task::ready;

use bytes::BytesMut;
use futures::AsyncRead;
use futures::Stream;
use pin_project_lite::pin_project;
use vortex_error::VortexResult;

use super::reader_sync::grow_frame_buffer;
use crate::messages::CustomMetadata;
use crate::messages::DecoderMessage;
use crate::messages::MessageDecoder;
use crate::messages::PollRead;

pin_project! {
    /// An IPC message reader backed by an `AsyncRead` stream.
    ///
    /// # Error handling
    ///
    /// - [`io::ErrorKind::Interrupted`] is retried transparently in place.
    /// - [`io::ErrorKind::WouldBlock`] and [`io::ErrorKind::TimedOut`] are returned to the caller
    ///   while preserving any partial frame already buffered so the next poll resumes where reading
    ///   stopped.
    /// - Any other I/O error, EOF error, or decode error clears the internal buffer and terminates
    ///   the stream so subsequent polls return `None`.
    pub struct AsyncMessageReader<R> {
        #[pin]
        read: R,
        buffer: BytesMut,
        decoder: MessageDecoder,
        state: ReadState,
    }
}

impl<R> AsyncMessageReader<R> {
    pub fn new(read: R) -> Self {
        AsyncMessageReader {
            read,
            buffer: BytesMut::new(),
            decoder: MessageDecoder::default(),
            state: ReadState::default(),
        }
    }

    /// Metadata of the most recently decoded message.
    pub fn custom_metadata(&self) -> Option<&CustomMetadata> {
        self.decoder.custom_metadata()
    }

    pub(crate) fn take_custom_metadata(&mut self) -> Option<CustomMetadata> {
        self.decoder.take_custom_metadata()
    }
}

/// The state of an in-progress read operation.
#[derive(Default)]
enum ReadState {
    /// Ready to consult the decoder for the next operation.
    #[default]
    AwaitingDecoder,
    /// Filling the buffer with data from the underlying reader.
    ///
    /// Async readers may return fewer bytes than requested (partial reads), especially over network
    /// connections. This state persists across multiple `poll_next` calls until the buffer is
    /// completely filled, at which point we transition back to [`Self::AwaitingDecoder`].
    Filling {
        /// The total frame length requested by the decoder.
        target_len: usize,
        /// The number of bytes read into the buffer so far.
        total_bytes_read: usize,
    },
    /// Terminal state after clean EOF or a fatal I/O, decoder, or EOF error.
    Done,
}

/// Result of polling the reader to fill the buffer.
enum FillResult {
    /// The buffer has been completely filled.
    Filled,
    /// Need more data (partial read occurred).
    Pending,
    /// Underlying reader reached EOF (`poll_read` returned `0`).
    Eof,
}

/// Polls the reader to fill the buffer, handling partial reads.
fn poll_fill_buffer<R: AsyncRead>(
    read: Pin<&mut R>,
    buffer: &mut [u8],
    total_bytes_read: &mut usize,
    cx: &mut Context<'_>,
) -> Poll<io::Result<FillResult>> {
    let unfilled = &mut buffer[*total_bytes_read..];

    let bytes_read = ready!(read.poll_read(cx, unfilled))?;

    // `0` bytes read indicates an EOF.
    Poll::Ready(if bytes_read == 0 {
        Ok(FillResult::Eof)
    } else {
        *total_bytes_read += bytes_read;
        if *total_bytes_read == buffer.len() {
            Ok(FillResult::Filled)
        } else {
            debug_assert!(*total_bytes_read < buffer.len());
            Ok(FillResult::Pending)
        }
    })
}

impl<R: AsyncRead> Stream for AsyncMessageReader<R> {
    type Item = VortexResult<DecoderMessage>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        loop {
            match this.state {
                ReadState::Done => return Poll::Ready(None),
                ReadState::AwaitingDecoder => match this.decoder.read_next(this.buffer) {
                    Ok(PollRead::Some(msg)) => return Poll::Ready(Some(Ok(msg))),
                    Ok(PollRead::NeedMore(new_len)) => {
                        this.buffer.clear();
                        *this.state = ReadState::Filling {
                            target_len: new_len,
                            total_bytes_read: 0,
                        };
                    }
                    Err(e) => {
                        this.buffer.clear();
                        *this.state = ReadState::Done;
                        return Poll::Ready(Some(Err(e)));
                    }
                },
                ReadState::Filling {
                    target_len,
                    total_bytes_read,
                } => {
                    if *total_bytes_read == *target_len {
                        *this.state = ReadState::AwaitingDecoder;
                        continue;
                    }
                    if this.buffer.len() == *total_bytes_read {
                        grow_frame_buffer(this.buffer, *total_bytes_read, *target_len);
                    }
                    match ready!(poll_fill_buffer(
                        this.read.as_mut(),
                        this.buffer,
                        total_bytes_read,
                        cx
                    )) {
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            return Poll::Ready(Some(Err(e.into())));
                        }
                        Err(e) => {
                            this.buffer.clear();
                            *this.state = ReadState::Done;
                            return Poll::Ready(Some(Err(e.into())));
                        }
                        Ok(FillResult::Eof) => {
                            let bytes_read = *total_bytes_read;
                            this.buffer.clear();
                            *this.state = ReadState::Done;
                            return match this.decoder.finish_eof(bytes_read) {
                                Ok(()) => Poll::Ready(None),
                                Err(e) => Poll::Ready(Some(Err(e))),
                            };
                        }
                        Ok(FillResult::Filled) => {
                            if *total_bytes_read == *target_len {
                                *this.state = ReadState::AwaitingDecoder;
                            }
                        }
                        Ok(FillResult::Pending) => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::pin::Pin;
    use std::task::Context;
    use std::task::Poll;

    use futures::AsyncRead;
    use futures::StreamExt;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;

    use super::super::reader_sync::MAX_READ_CHUNK;
    use super::*;
    use crate::messages::EncoderMessage;
    use crate::messages::MessageEncoder;
    use crate::test::SESSION;
    use crate::test::assert_io_error_kind;

    /// An `AsyncRead` that alternates `Poll::Pending` with 1-byte reads.
    struct PendingByteReader {
        data: Vec<u8>,
        pos: usize,
        yield_pending: bool,
    }

    impl PendingByteReader {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data,
                pos: 0,
                yield_pending: true,
            }
        }
    }

    impl AsyncRead for PendingByteReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            if self.yield_pending {
                self.yield_pending = false;
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            self.yield_pending = true;

            if buf.is_empty() || self.pos >= self.data.len() {
                return Poll::Ready(Ok(0));
            }
            buf[0] = self.data[self.pos];
            self.pos += 1;
            Poll::Ready(Ok(1))
        }
    }

    #[tokio::test]
    async fn truncated_message_errors_once_then_terminates() -> VortexResult<()> {
        let array = buffer![0i32, 1, 2, 3].into_array();
        let mut encoder = MessageEncoder::new(SESSION.clone());
        let parts = encoder.encode(EncoderMessage::Array(&array))?;
        let header_len = parts[1].len();
        let body_len: usize = parts[2..].iter().map(|b| b.len()).sum();
        let full: Vec<u8> = parts.iter().flat_map(|b| b.as_ref()).copied().collect();

        let cut_points = [
            2,
            4,
            4 + header_len / 2,
            4 + header_len,
            4 + header_len + body_len / 2,
        ];

        for cut in cut_points {
            let mut reader = AsyncMessageReader::new(PendingByteReader::new(full[..cut].to_vec()));
            let err = reader
                .next()
                .await
                .vortex_expect("expected error on truncated frame")
                .unwrap_err();
            assert_io_error_kind(&err, io::ErrorKind::UnexpectedEof);
            assert!(reader.next().await.is_none());
            assert!(reader.next().await.is_none());
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_huge_length_prefix_on_short_stream_returns_eof_without_oom() {
        let mut reader = AsyncMessageReader::new(PendingByteReader::new(vec![
            0xff, 0xff, 0xff, 0xff, 0x00, 0x01,
        ]));
        let err = reader
            .next()
            .await
            .vortex_expect("expected error on truncated frame")
            .unwrap_err();
        assert_io_error_kind(&err, io::ErrorKind::UnexpectedEof);
        assert!(reader.next().await.is_none());
    }

    #[tokio::test]
    async fn test_multi_chunk_frame_decodes_cleanly() -> VortexResult<()> {
        let array = PrimitiveArray::from_iter(0i32..20_000).into_array();
        let mut encoder = MessageEncoder::new(SESSION.clone());
        let full: Vec<u8> = encoder
            .encode(EncoderMessage::Array(&array))?
            .iter()
            .flat_map(|b| b.as_ref())
            .copied()
            .collect();
        assert!(full.len() > MAX_READ_CHUNK);

        let mut reader = AsyncMessageReader::new(futures::io::Cursor::new(full));
        let DecoderMessage::Array((parts, ctx, row_count)) = reader
            .next()
            .await
            .vortex_expect("expected multi-chunk array message")?
        else {
            vortex_error::vortex_panic!("expected an array message");
        };
        let actual = parts.decode(array.dtype(), row_count, &ctx, &SESSION)?;
        let mut exec_ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(actual, array, &mut exec_ctx);
        assert!(reader.next().await.is_none());
        Ok(())
    }
}
