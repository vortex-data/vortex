// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::io;
use std::sync::Arc;

use bytes::Buf;
use flatbuffers::root;
use flatbuffers::root_unchecked;
use vortex_array::ArrayId;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_array::serde::SerializedArray;
use vortex_buffer::AlignedBuf;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::registry::ReadContext;

use crate::flatbuffers::message as fb;
use crate::flatbuffers::message::MessageHeader;
use crate::flatbuffers::message::MessageVersion;

/// A message decoded from an IPC stream.
#[derive(Debug)]
pub enum DecoderMessage {
    Array((SerializedArray, ReadContext, usize)),
    Buffer(ByteBuffer),
    DType(FlatBuffer),
}

#[derive(Default)]
enum State {
    #[default]
    Length,
    Header(usize),
    Reading(FlatBuffer),
}

#[derive(Debug)]
pub enum PollRead {
    /// A complete message was decoded.
    Some(DecoderMessage),
    /// The decoder needs more data to make progress.
    ///
    /// The inner value is the **total*k number of bytes the buffer should contain, not the
    /// incremental amount needed. Callers should:
    ///
    /// 1. Resize the buffer to this length.
    /// 2. Fill the buffer completely (handling partial reads as needed).
    /// 3. Only then call [`MessageDecoder::read_next`] again.
    ///
    /// The decoder checks [`bytes::Buf::remaining`] to determine available data, which for
    /// [`bytes::BytesMut`] returns the buffer length regardless of how many bytes were actually
    /// written. Calling `read_next` before the buffer is fully populated will cause the decoder
    /// to read garbage data.
    NeedMore(usize),
}

// NOTE(ngates): we should design some trait that the Decoder can take that doesn't require unique
//  ownership of the underlying bytes. The decoder needs to split out bytes, and advance a cursor,
//  but it doesn't need to mutate any bytes. So in theory, we should be able to do this zero-copy
//  over a shared buffer of bytes, instead of requiring a `BytesMut`.
/// A stateful reader for decoding IPC messages from an arbitrary stream of bytes.
#[derive(Default)]
pub struct MessageDecoder {
    /// The current state of the decoder.
    state: State,
}

impl MessageDecoder {
    /// Attempt to read the next message from the bytes object.
    ///
    /// If the message is incomplete, the function will return `NeedMore` with the _total_ number
    /// of bytes needed to make progress. The next call to read_next _should_ provide at least
    /// this number of bytes otherwise it will be given the same `NeedMore` response.
    pub fn read_next<B: AlignedBuf>(&mut self, bytes: &mut B) -> VortexResult<PollRead> {
        loop {
            match &self.state {
                State::Length => {
                    if bytes.remaining() < 4 {
                        return Ok(PollRead::NeedMore(4));
                    }

                    let msg_length = bytes.get_u32_le();
                    self.state = State::Header(msg_length as usize);
                }
                State::Header(msg_length) => {
                    if bytes.remaining() < *msg_length {
                        return Ok(PollRead::NeedMore(*msg_length));
                    }

                    let msg_bytes = bytes.copy_to_const_aligned(*msg_length);
                    let msg = root::<fb::Message>(msg_bytes.as_ref())?;
                    if msg.version() != MessageVersion::V0 {
                        vortex_bail!("Unsupported message version {:?}", msg.version());
                    }

                    self.state = State::Reading(msg_bytes);
                }
                State::Reading(msg_bytes) => {
                    // SAFETY: we've already validated the header in the previous state
                    let msg = unsafe { root_unchecked::<fb::Message>(msg_bytes.as_ref()) };

                    // Now we read the body
                    let body_length = usize::try_from(msg.body_size()).map_err(|_| {
                        vortex_err!("body size {} is too large for usize", msg.body_size())
                    })?;
                    if bytes.remaining() < body_length {
                        return Ok(PollRead::NeedMore(body_length));
                    }

                    match msg.header_type() {
                        MessageHeader::ArrayMessage => {
                            // We don't care about alignment here since ArrayParts will handle it.
                            let body = bytes.copy_to_aligned(body_length, Alignment::new(1));
                            let parts = SerializedArray::try_from(body)?;

                            let header = msg
                                .header_as_array_message()
                                .vortex_expect("header is array");

                            #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
                            let encoding_ids: Arc<_> = header
                                .encodings()
                                .iter()
                                .flat_map(|e| e.iter())
                                .map(ArrayId::new)
                                .collect();

                            let ctx = ReadContext::new(encoding_ids);
                            let row_count = header.row_count() as usize;

                            self.state = Default::default();
                            return Ok(PollRead::Some(DecoderMessage::Array((
                                parts, ctx, row_count,
                            ))));
                        }
                        MessageHeader::BufferMessage => {
                            let body = bytes.copy_to_aligned(
                                body_length,
                                Alignment::try_from_untrusted_exponent(
                                    msg.header_as_buffer_message()
                                        .vortex_expect("header is buffer")
                                        .alignment_exponent(),
                                )?,
                            );

                            self.state = Default::default();
                            return Ok(PollRead::Some(DecoderMessage::Buffer(body)));
                        }
                        MessageHeader::DTypeMessage => {
                            let dtype: FlatBuffer = bytes.copy_to_const_aligned::<8>(body_length);
                            self.state = Default::default();
                            return Ok(PollRead::Some(DecoderMessage::DType(dtype)));
                        }
                        _ => {
                            vortex_bail!("Unsupported message header {:?}", msg.header_type());
                        }
                    }
                }
            }
        }
    }

    /// Check whether the decoder is at a clean end-of-input boundary.
    ///
    /// Returns `Ok(())` only when the decoder is waiting for a new message with no buffered
    /// prefix bytes. Otherwise returns an [`io::ErrorKind::UnexpectedEof`] error.
    pub(crate) fn finish_eof(&self, buffered_bytes: usize) -> VortexResult<()> {
        match &self.state {
            State::Length if buffered_bytes == 0 => Ok(()),
            _ => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("unexpected EOF inside an IPC message after {buffered_bytes} bytes"),
            )
            .into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use bytes::BytesMut;
    use hegel::Generator;
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::ArrayRef;
    use vortex_array::ArrayVTable;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::Widen;
    use vortex_array::arrays::WidenArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::validity::Validity;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_panic;

    use super::*;
    use crate::messages::EncoderMessage;
    use crate::messages::MessageEncoder;
    use crate::test::SESSION;
    use crate::test::assert_io_error_kind;

    fn write_and_read(expected: &ArrayRef) {
        let mut ipc_bytes = BytesMut::new();
        let mut encoder = MessageEncoder::new(SESSION.clone());
        for buf in encoder.encode(EncoderMessage::Array(expected)).unwrap() {
            ipc_bytes.extend_from_slice(buf.as_ref());
        }

        let mut decoder = MessageDecoder::default();

        // Since we provide all bytes up-front, we should never hit a NeedMore.
        let mut buffer = BytesMut::from(ipc_bytes.as_ref());
        let (array_parts, ctx, row_count) = match decoder.read_next(&mut buffer).unwrap() {
            PollRead::Some(DecoderMessage::Array(array_parts)) => array_parts,
            otherwise => vortex_panic!("Expected an array, got {:?}", otherwise),
        };

        // Decode the array parts with the context
        let actual = array_parts
            .decode(expected.dtype(), row_count, &ctx, &SESSION)
            .unwrap();

        assert_eq!(expected.len(), actual.len());
        assert_eq!(expected.encoding_id(), actual.encoding_id());
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn array_ipc() {
        write_and_read(&buffer![0i32, 1, 2, 3].into_array());
    }

    #[test]
    fn array_constant_single_buffer() {
        // Constant arrays have a single buffer
        let array = ConstantArray::new(10i32, 20);
        assert_eq!(array.nbuffers(), 1, "Array should have a single buffer");
        write_and_read(&array.into_array());
    }

    #[test]
    fn array_ipc_writes_decimal_widen() -> VortexResult<()> {
        let values = DecimalArray::new(
            buffer![-125i32, 50, 900],
            DecimalDType::new(9, 2),
            Validity::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx(),
        );
        let dtype = DType::Decimal(DecimalDType::new(38, 2), Nullability::Nullable);
        let array = WidenArray::try_new(values.into_array(), dtype)?.into_array();

        let mut ipc_bytes = BytesMut::new();
        let mut encoder = MessageEncoder::new(SESSION.clone());
        for buf in encoder.encode(EncoderMessage::Array(&array))? {
            ipc_bytes.extend_from_slice(buf.as_ref());
        }

        let (array_parts, ctx, row_count) =
            match MessageDecoder::default().read_next(&mut ipc_bytes)? {
                PollRead::Some(DecoderMessage::Array(array_parts)) => array_parts,
                otherwise => vortex_panic!("Expected an array, got {:?}", otherwise),
            };
        let actual = array_parts.decode(array.dtype(), row_count, &ctx, &SESSION)?;

        assert!(!ctx.ids().contains(&ArrayVTable::id(&Widen)));
        assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    enum ExpectedMessage {
        Array(ArrayRef),
        Buffer(ByteBuffer),
        DType(DType),
    }

    fn draw_message(tc: &TestCase) -> ExpectedMessage {
        match tc.draw(gs::integers::<u8>().min_value(0).max_value(2)) {
            0 => {
                let null = Nullability::from(tc.draw(gs::booleans()));
                let dtype = match tc.draw(gs::integers::<u8>().min_value(0).max_value(4)) {
                    0 => DType::Bool(null),
                    1 => DType::Primitive(PType::I32, null),
                    2 => DType::Utf8(null),
                    3 => DType::Decimal(DecimalDType::new(10, 2), null),
                    _ => DType::Struct(
                        StructFields::from_iter([
                            ("a", DType::Primitive(PType::I64, Nullability::Nullable)),
                            ("b", DType::Utf8(Nullability::NonNullable)),
                        ]),
                        null,
                    ),
                };
                ExpectedMessage::DType(dtype)
            }
            1 => {
                let alignment =
                    Alignment::from_exponent(tc.draw(gs::integers::<u8>().max_value(6)));
                let payload = tc.draw(gs::vecs(gs::integers::<u8>()).max_size(96));
                let mut buf = ByteBufferMut::with_capacity_aligned(payload.len(), alignment);
                buf.extend_from_slice(&payload);
                ExpectedMessage::Buffer(buf.freeze())
            }
            _ => {
                let len = tc.draw(gs::integers::<usize>().max_value(16));
                let arr = match tc.draw(gs::integers::<u8>().max_value(3)) {
                    0 => PrimitiveArray::from_option_iter(
                        tc.draw(
                            gs::vecs(gs::optional(
                                gs::integers::<i32>().min_value(-100).max_value(100),
                            ))
                            .min_size(len)
                            .max_size(len),
                        ),
                    )
                    .into_array(),
                    1 => BoolArray::from_iter(
                        tc.draw(
                            gs::vecs(gs::optional(gs::booleans()))
                                .min_size(len)
                                .max_size(len),
                        ),
                    )
                    .into_array(),
                    2 => VarBinViewArray::from_iter_nullable_str(
                        tc.draw(
                            gs::vecs(gs::optional(
                                gs::sampled_from(vec!["", "a", "hello", "vortex-ipc-payload"])
                                    .map(str::to_owned),
                            ))
                            .min_size(len)
                            .max_size(len),
                        ),
                    )
                    .into_array(),
                    _ => ConstantArray::new(
                        tc.draw(gs::integers::<i32>().min_value(-50).max_value(50)),
                        len,
                    )
                    .into_array(),
                };
                ExpectedMessage::Array(arr)
            }
        }
    }

    fn encode_messages(messages: &[ExpectedMessage]) -> VortexResult<(Vec<u8>, Vec<usize>)> {
        let mut encoder = MessageEncoder::new(SESSION.clone());
        let mut stream = Vec::new();
        let mut boundaries = vec![0];
        for msg in messages {
            let encoded = match msg {
                ExpectedMessage::Array(a) => encoder.encode(EncoderMessage::Array(a))?,
                ExpectedMessage::Buffer(b) => encoder.encode(EncoderMessage::Buffer(b))?,
                ExpectedMessage::DType(d) => encoder.encode(EncoderMessage::DType(d))?,
            };
            for part in encoded {
                stream.extend_from_slice(part.as_ref());
            }
            boundaries.push(stream.len());
        }
        Ok((stream, boundaries))
    }

    fn decode_with_chunks(
        stream: &[u8],
        chunk_sizes: &[usize],
    ) -> VortexResult<(Vec<DecoderMessage>, MessageDecoder, usize)> {
        let mut decoder = MessageDecoder::default();
        let mut buf = BytesMut::new();
        let mut out = Vec::new();
        let mut offset = 0usize;
        let mut idx = 0usize;
        let fallback = chunk_sizes
            .iter()
            .rev()
            .copied()
            .find(|&n| n > 0)
            .unwrap_or(1);

        while offset < stream.len() {
            let step = chunk_sizes.get(idx).copied().unwrap_or(fallback);
            idx += 1;
            let end = (offset + step).min(stream.len());
            buf.extend_from_slice(&stream[offset..end]);
            offset = end;

            loop {
                match decoder.read_next(&mut buf)? {
                    PollRead::Some(msg) => out.push(msg),
                    PollRead::NeedMore(needed) => {
                        assert!(needed > buf.len());
                        break;
                    }
                }
            }
        }
        Ok((out, decoder, buf.len()))
    }

    fn assert_messages_match(
        actual: Vec<DecoderMessage>,
        expected: &[ExpectedMessage],
    ) -> VortexResult<()> {
        assert_eq!(actual.len(), expected.len());
        let mut exec_ctx = SESSION.create_execution_ctx();
        for (act, exp) in actual.into_iter().zip(expected) {
            match (act, exp) {
                (DecoderMessage::DType(fb), ExpectedMessage::DType(exp_dtype)) => {
                    assert_eq!(&DType::from_flatbuffer(fb, &SESSION)?, exp_dtype);
                }
                (DecoderMessage::Buffer(buf), ExpectedMessage::Buffer(exp_buf)) => {
                    assert_eq!(buf.as_slice(), exp_buf.as_slice());
                    assert_eq!(buf.alignment(), exp_buf.alignment());
                    assert_eq!(buf.as_ptr() as usize % usize::from(exp_buf.alignment()), 0);
                }
                (
                    DecoderMessage::Array((parts, ctx, row_count)),
                    ExpectedMessage::Array(exp_arr),
                ) => {
                    assert_eq!(row_count, exp_arr.len());
                    let decoded = parts.decode(exp_arr.dtype(), row_count, &ctx, &SESSION)?;
                    assert_arrays_eq!(decoded, exp_arr, &mut exec_ctx);
                }
                (act, _) => vortex_panic!("decoded message variant mismatch: {act:?}"),
            }
        }
        Ok(())
    }

    #[hegel::test(test_cases = 25)]
    fn decoder_chunk_split_and_truncation_invariance(tc: TestCase) {
        let count = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
        let messages: Vec<ExpectedMessage> = (0..count).map(|_| draw_message(&tc)).collect();
        let (stream, boundaries) = encode_messages(&messages).vortex_expect("encode IPC stream");
        let chunk_sizes = tc.draw(
            gs::vecs(gs::integers::<usize>().min_value(0).max_value(64))
                .min_size(1)
                .max_size(16),
        );

        let (decoded, decoder, remaining) =
            decode_with_chunks(&stream, &chunk_sizes).vortex_expect("decode chunked IPC stream");
        assert_eq!(remaining, 0);
        decoder
            .finish_eof(remaining)
            .vortex_expect("clean EOF after full stream");
        assert_messages_match(decoded, &messages).vortex_expect("decoded messages match");

        let cut = tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(stream.len() - 1),
        );
        let (prefix_decoded, prefix_decoder, prefix_remaining) =
            decode_with_chunks(&stream[..cut], &chunk_sizes)
                .vortex_expect("decode truncated prefix");
        let completed_count = boundaries.partition_point(|&b| b <= cut) - 1;
        assert_messages_match(prefix_decoded, &messages[..completed_count])
            .vortex_expect("completed prefix messages match");

        if boundaries.binary_search(&cut).is_ok() {
            assert_eq!(prefix_remaining, 0);
            prefix_decoder
                .finish_eof(prefix_remaining)
                .vortex_expect("clean EOF at message boundary");
        } else {
            let err = prefix_decoder
                .finish_eof(prefix_remaining)
                .expect_err("mid-message truncation must fail finish_eof");
            assert_io_error_kind(&err, io::ErrorKind::UnexpectedEof);
        }
    }
}
