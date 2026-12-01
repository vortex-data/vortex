// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io;
use std::io::Read;

use bytes::BytesMut;
use vortex_error::VortexResult;

use crate::messages::DecoderMessage;
use crate::messages::MessageDecoder;
use crate::messages::PollRead;

/// Maximum number of bytes to grow the read buffer by before confirming the stream provides data.
pub(super) const MAX_READ_CHUNK: usize = 64 * 1024;

/// Grows `buffer`, which holds `filled` bytes of a `target_len`-byte frame, for the next read.
///
/// A new allocation is at most twice the bytes already received, or `filled + MAX_READ_CHUNK`,
/// so an untrusted length prefix cannot pre-allocate memory. Growth is geometric, so a large frame
/// costs O(n) copies, and the last allocation is exactly `target_len` bytes.
pub(super) fn grow_frame_buffer(buffer: &mut BytesMut, filled: usize, target_len: usize) {
    let next_len = filled.saturating_add(MAX_READ_CHUNK).min(target_len);
    if next_len > buffer.capacity() {
        let new_cap = filled.saturating_mul(2).max(next_len).min(target_len);
        let mut grown = BytesMut::with_capacity(new_cap);
        grown.extend_from_slice(&buffer[..filled]);
        *buffer = grown;
    }
    buffer.resize(next_len, 0x00);
}

#[derive(Default)]
enum ReadState {
    #[default]
    AwaitingDecoder,
    Filling {
        target_len: usize,
        total_bytes_read: usize,
    },
    Done,
}

/// An IPC message reader backed by a `Read` stream.
///
/// # Error handling
///
/// - [`io::ErrorKind::Interrupted`] is retried transparently in place.
/// - [`io::ErrorKind::WouldBlock`] and [`io::ErrorKind::TimedOut`] are returned to the caller
///   while preserving any partial frame already buffered so the next call resumes where reading
///   stopped.
/// - Any other I/O error, EOF error, or decode error clears the internal buffer and terminates
///   the reader so subsequent calls return `None`.
pub struct SyncMessageReader<R> {
    read: R,
    buffer: BytesMut,
    decoder: MessageDecoder,
    state: ReadState,
}

impl<R: Read> SyncMessageReader<R> {
    pub fn new(read: R) -> Self {
        SyncMessageReader {
            read,
            buffer: BytesMut::new(),
            decoder: MessageDecoder::default(),
            state: ReadState::default(),
        }
    }
}

impl<R: Read> Iterator for SyncMessageReader<R> {
    type Item = VortexResult<DecoderMessage>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match &mut self.state {
                ReadState::Done => return None,
                ReadState::AwaitingDecoder => match self.decoder.read_next(&mut self.buffer) {
                    Ok(PollRead::Some(msg)) => {
                        return Some(Ok(msg));
                    }
                    Ok(PollRead::NeedMore(nbytes)) => {
                        self.buffer.clear();
                        self.state = ReadState::Filling {
                            target_len: nbytes,
                            total_bytes_read: 0,
                        };
                    }
                    Err(e) => {
                        self.buffer.clear();
                        self.state = ReadState::Done;
                        return Some(Err(e));
                    }
                },
                ReadState::Filling {
                    target_len,
                    total_bytes_read,
                } => {
                    // `Read` can return fewer bytes than requested; fill completely
                    // before decoding, which reads `nbytes` regardless of how many
                    // were actually written. Grow in bounded chunks so an untrusted
                    // length prefix on a short stream cannot pre-allocate gigabytes.
                    while *total_bytes_read < *target_len {
                        if self.buffer.len() == *total_bytes_read {
                            grow_frame_buffer(&mut self.buffer, *total_bytes_read, *target_len);
                        }
                        match self.read.read(&mut self.buffer[*total_bytes_read..]) {
                            Ok(0) => {
                                let bytes_read = *total_bytes_read;
                                self.buffer.clear();
                                self.state = ReadState::Done;
                                return match self.decoder.finish_eof(bytes_read) {
                                    Ok(()) => None,
                                    Err(e) => Some(Err(e)),
                                };
                            }
                            Ok(n) => *total_bytes_read += n,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                                ) =>
                            {
                                return Some(Err(e.into()));
                            }
                            Err(e) => {
                                self.buffer.clear();
                                self.state = ReadState::Done;
                                return Some(Err(e.into()));
                            }
                        }
                    }
                    self.state = ReadState::AwaitingDecoder;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use bytes::BytesMut;

    use super::*;

    #[test]
    fn test_grow_frame_buffer_bounds_and_exact_final_capacity() {
        let target_len = 1_000_003;
        let mut buffer = BytesMut::new();
        let mut filled = 0;

        while filled < target_len {
            grow_frame_buffer(&mut buffer, filled, target_len);
            let max_allowed = filled
                .saturating_mul(2)
                .max(filled.saturating_add(MAX_READ_CHUNK));
            assert!(buffer.capacity() <= max_allowed);
            filled = buffer.len();
        }

        assert_eq!(buffer.len(), target_len);
        assert_eq!(buffer.capacity(), target_len);
    }
}
