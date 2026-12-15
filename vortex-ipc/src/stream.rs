// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::Future;
use std::pin::Pin;
use std::task::Poll;
use std::task::ready;

use bytes::Bytes;
use bytes::BytesMut;
use futures::AsyncRead;
use futures::AsyncWrite;
use futures::AsyncWriteExt;
use futures::Stream;
use futures::StreamExt;
use futures::TryStreamExt;
use pin_project_lite::pin_project;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::stream::ArrayStream;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::messages::ArrayMetadataFn;
use crate::messages::AsyncMessageReader;
use crate::messages::CustomMetadata;
use crate::messages::DecoderMessage;
use crate::messages::EncoderMessage;
use crate::messages::MessageEncoder;

pin_project! {
    /// An [`ArrayStream`] for reading messages off an async IPC stream.
    pub struct AsyncIPCReader<R> {
        #[pin]
        reader: AsyncMessageReader<R>,
        stream_metadata: Option<CustomMetadata>,
        dtype: DType,
        session: VortexSession,
    }
}

impl<R: AsyncRead + Unpin> AsyncIPCReader<R> {
    pub async fn try_new(read: R, session: &VortexSession) -> VortexResult<Self> {
        let mut reader = AsyncMessageReader::new(read);

        let dtype = match reader.next().await.transpose()? {
            Some(msg) => match msg {
                DecoderMessage::DType(dtype) => dtype,
                msg => {
                    vortex_bail!("Expected DType message, got {:?}", msg);
                }
            },
            None => vortex_bail!("Expected DType message, got EOF"),
        };

        let dtype = DType::from_flatbuffer(dtype, session)?;

        Ok(AsyncIPCReader {
            stream_metadata: reader.take_custom_metadata(),
            reader,
            dtype,
            session: session.clone(),
        })
    }
}

impl<R> AsyncIPCReader<R> {
    /// Application metadata from the initial DType message.
    pub fn stream_metadata(&self) -> Option<&CustomMetadata> {
        self.stream_metadata.as_ref()
    }

    /// Application metadata from the last array message. Read this after a successful `next`.
    pub fn array_metadata(&self) -> Option<&CustomMetadata> {
        self.reader.custom_metadata()
    }
}

impl<R: AsyncRead> ArrayStream for AsyncIPCReader<R> {
    fn dtype(&self) -> &DType {
        &self.dtype
    }
}

impl<R: AsyncRead> Stream for AsyncIPCReader<R> {
    type Item = VortexResult<ArrayRef>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.project();

        match ready!(this.reader.poll_next(cx)) {
            None => Poll::Ready(None),
            Some(msg) => match msg {
                Ok(DecoderMessage::Array((array_parts, ctx, row_count))) => Poll::Ready(Some(
                    array_parts
                        .decode(this.dtype, row_count, &ctx, this.session)
                        .and_then(|array| {
                            if array.dtype() != this.dtype {
                                Err(vortex_err!(
                                    "Array data type mismatch: expected {:?}, got {:?}",
                                    this.dtype,
                                    array.dtype()
                                ))
                            } else {
                                Ok(array)
                            }
                        }),
                )),
                Ok(msg) => Poll::Ready(Some(Err(vortex_err!(
                    "Expected Array message, got {:?}",
                    msg
                )))),
                Err(e) => Poll::Ready(Some(Err(e))),
            },
        }
    }
}

/// A trait for converting an [`ArrayStream`] into IPC streams.
pub trait ArrayStreamIPC {
    fn into_ipc(self, session: &VortexSession) -> ArrayStreamIPCBytes
    where
        Self: Sized;

    /// Set stream metadata and call `array_metadata` once per array, including empty arrays.
    fn into_ipc_with_metadata(
        self,
        session: &VortexSession,
        stream_metadata: Option<CustomMetadata>,
        array_metadata: impl FnMut(&ArrayRef) -> Option<CustomMetadata> + 'static,
    ) -> ArrayStreamIPCBytes
    where
        Self: ArrayStream + Sized + 'static,
    {
        ArrayStreamIPCBytes {
            stream: Box::pin(self),
            array_metadata: Box::new(array_metadata),
            encoder: MessageEncoder::new(session.clone()),
            buffers: vec![],
            state: StreamState::Init(stream_metadata),
        }
    }

    fn write_ipc<W: AsyncWrite + Unpin>(
        self,
        write: W,
        session: &VortexSession,
    ) -> impl Future<Output = VortexResult<W>>
    where
        Self: Sized;
}

impl<S: ArrayStream + 'static> ArrayStreamIPC for S {
    fn into_ipc(self, session: &VortexSession) -> ArrayStreamIPCBytes
    where
        Self: Sized,
    {
        self.into_ipc_with_metadata(session, None, |_| None)
    }

    async fn write_ipc<W: AsyncWrite + Unpin>(
        self,
        mut write: W,
        session: &VortexSession,
    ) -> VortexResult<W>
    where
        Self: Sized,
    {
        let mut stream = self.into_ipc(session);
        while let Some(chunk) = stream.next().await {
            write.write_all(&chunk?).await?;
        }
        Ok(write)
    }
}

enum StreamState {
    Init(Option<CustomMetadata>),
    Streaming,
    Done,
}

pub struct ArrayStreamIPCBytes {
    stream: Pin<Box<dyn ArrayStream + 'static>>,
    array_metadata: ArrayMetadataFn,
    encoder: MessageEncoder,
    buffers: Vec<Bytes>,
    state: StreamState,
}

impl ArrayStreamIPCBytes {
    /// Collects the IPC bytes into a single `Bytes`.
    pub async fn collect_to_buffer(self) -> VortexResult<Bytes> {
        let buffers: Vec<Bytes> = self.try_collect().await?;
        let mut buffer = BytesMut::with_capacity(buffers.iter().map(|b| b.len()).sum());
        for buf in buffers {
            buffer.extend_from_slice(buf.as_ref());
        }
        Ok(buffer.freeze())
    }
}

impl Stream for ArrayStreamIPCBytes {
    type Item = VortexResult<Bytes>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        match this.state {
            StreamState::Done => return Poll::Ready(None),
            StreamState::Init(ref metadata) => {
                match this.encoder.encode_with_metadata(
                    EncoderMessage::DType(this.stream.dtype()),
                    metadata.as_ref(),
                ) {
                    Ok(buffers) => {
                        this.buffers.extend(buffers);
                        this.state = StreamState::Streaming;
                    }
                    Err(e) => {
                        this.state = StreamState::Done;
                        return Poll::Ready(Some(Err(
                            e.with_context("Failed to encode DType message")
                        )));
                    }
                }
            }
            StreamState::Streaming => {}
        }

        // Try to flush any buffers we have
        if !this.buffers.is_empty() {
            return Poll::Ready(Some(Ok(this.buffers.remove(0))));
        }

        // Or else try to serialize the next array
        match ready!(this.stream.poll_next_unpin(cx)) {
            None => {
                this.state = StreamState::Done;
                return Poll::Ready(None);
            }
            Some(chunk) => match chunk.and_then(|chunk| {
                let metadata = (this.array_metadata)(&chunk);
                this.encoder
                    .encode_with_metadata(EncoderMessage::Array(&chunk), metadata.as_ref())
            }) {
                Ok(buffers) => {
                    this.buffers.extend(buffers);
                }
                Err(e) => return Poll::Ready(Some(Err(e))),
            },
        }

        // Try to flush any buffers we have again
        if !this.buffers.is_empty() {
            return Poll::Ready(Some(Ok(this.buffers.remove(0))));
        }

        // Otherwise, we're done
        this.state = StreamState::Done;
        Poll::Ready(None)
    }
}

#[cfg(test)]
mod test {
    use std::io;
    use std::pin::Pin;
    use std::task::Context;
    use std::task::Poll;

    use futures::io::Cursor;
    use vortex_array::IntoArray as _;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::dtype::extension::ExtId;
    use vortex_array::dtype::extension::ExtVTable;
    use vortex_array::iter::ArrayIteratorAdapter;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::stream::ArrayStream;
    use vortex_array::stream::ArrayStreamAdapter;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;

    use super::*;
    use crate::iterator::ArrayIteratorIPC;
    use crate::iterator::SyncIPCReader;
    use crate::test::SESSION;
    use crate::test::assert_io_error_kind;

    #[tokio::test]
    async fn metadata_follows_messages_across_stream_adapters() -> VortexResult<()> {
        let array = buffer![1i32, 2, 3].into_array();
        let empty = array.slice(0..0)?;
        let stream_metadata = vec![(Bytes::from("method"), Bytes::from("fetch"))];
        let control = vec![
            (Bytes::from("state"), Bytes::from_static(b"\xff\x00")),
            (Bytes::from("cancel"), Bytes::new()),
        ];
        let chunks = [Ok(empty.clone()), Ok(array.clone()), Ok(array.clone())];
        let mut annotations = [Some(control.clone()), None, Some(vec![])].into_iter();
        let bytes = ArrayStreamAdapter::new(array.dtype().clone(), futures::stream::iter(chunks))
            .into_ipc_with_metadata(&SESSION, Some(stream_metadata.clone()), move |_| {
                annotations.next().vortex_expect("one call per array")
            })
            .collect_to_buffer()
            .await?;

        let mut reader = SyncIPCReader::try_new(io::Cursor::new(bytes), &SESSION)?;
        assert_eq!(reader.stream_metadata(), Some(&stream_metadata));
        assert_eq!(reader.array_metadata(), None);
        let mut ctx = SESSION.create_execution_ctx();
        let expected_chunks = [(&empty, Some(control)), (&array, None), (&array, Some(vec![]))];
        for (expected, metadata) in expected_chunks {
            let actual = reader.next().vortex_expect("expected a chunk")?;
            assert_arrays_eq!(actual, expected, &mut ctx);
            assert_eq!(reader.array_metadata(), metadata.as_ref());
        }
        assert!(reader.next().is_none());
        assert_eq!(reader.stream_metadata(), Some(&stream_metadata));

        let chunks =
            ArrayIteratorAdapter::new(array.dtype().clone(), [Ok(array.clone())].into_iter());
        let bytes = chunks
            .into_ipc_with_metadata(&SESSION, None, |_| Some(vec![]))?
            .collect_to_buffer()?;
        let source = ChunkedReader {
            inner: Cursor::new(bytes),
            chunk_size: 1,
        };
        let mut reader = AsyncIPCReader::try_new(source, &SESSION).await?;
        assert_eq!(reader.stream_metadata(), None);
        let actual = reader.next().await.vortex_expect("expected a chunk")?;
        assert_arrays_eq!(actual, array, &mut ctx);
        assert_eq!(reader.array_metadata(), Some(&vec![]));
        assert!(reader.next().await.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn test_async_stream() {
        let array = buffer![1, 2, 3].into_array();
        let ipc_buffer = array
            .to_array_stream()
            .into_ipc(&SESSION)
            .collect_to_buffer()
            .await
            .unwrap();

        let reader = AsyncIPCReader::try_new(Cursor::new(ipc_buffer), &SESSION)
            .await
            .unwrap();

        assert_eq!(reader.dtype(), array.dtype());
        let result = reader.read_all().await.unwrap();
        assert_arrays_eq!(result, array, &mut SESSION.create_execution_ctx());
    }

    /// Wrapper that limits reads to small chunks to simulate network behavior
    struct ChunkedReader<R> {
        inner: R,
        chunk_size: usize,
    }

    impl<R: AsyncRead + Unpin> AsyncRead for ChunkedReader<R> {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            let chunk_size = self.chunk_size.min(buf.len());
            Pin::new(&mut self.inner).poll_read(cx, &mut buf[..chunk_size])
        }
    }

    #[tokio::test]
    async fn test_async_stream_chunked() {
        let array = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10].into_array();
        let ipc_buffer = array
            .to_array_stream()
            .into_ipc(&SESSION)
            .collect_to_buffer()
            .await
            .unwrap();

        let chunked = ChunkedReader {
            inner: Cursor::new(ipc_buffer),
            chunk_size: 3,
        };

        let reader = AsyncIPCReader::try_new(chunked, &SESSION).await.unwrap();

        let result = reader.read_all().await.unwrap();
        let expected = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10].into_array();
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    }

    /// Test with 1-byte chunks to stress-test partial read handling.
    #[tokio::test]
    async fn test_async_stream_single_byte_chunks() {
        let array = buffer![42i64, -1, 0, i64::MAX, i64::MIN].into_array();
        let ipc_buffer = array
            .to_array_stream()
            .into_ipc(&SESSION)
            .collect_to_buffer()
            .await
            .unwrap();

        let chunked = ChunkedReader {
            inner: Cursor::new(ipc_buffer),
            chunk_size: 1,
        };

        let reader = AsyncIPCReader::try_new(chunked, &SESSION).await.unwrap();

        let result = reader.read_all().await.unwrap();
        let expected = buffer![42i64, -1, 0, i64::MAX, i64::MIN].into_array();
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    }

    #[tokio::test]
    async fn sync_and_async_adapters_reject_truncated_second_chunk() -> VortexResult<()> {
        let chunk1 = buffer![1i32, 2, 3].into_array();
        let chunk2 = buffer![4i32, 5, 6, 7].into_array();

        let mut encoder = MessageEncoder::new(SESSION.clone());
        let mut truncated = Vec::new();
        for part in encoder.encode(EncoderMessage::DType(chunk1.dtype()))? {
            truncated.extend_from_slice(part.as_ref());
        }
        for part in encoder.encode(EncoderMessage::Array(&chunk1))? {
            truncated.extend_from_slice(part.as_ref());
        }
        let chunk2_parts = encoder.encode(EncoderMessage::Array(&chunk2))?;
        // Include only the 4-byte length prefix of chunk 2.
        truncated.extend_from_slice(chunk2_parts[0].as_ref());

        let mut ctx = SESSION.create_execution_ctx();

        let mut sync_reader = SyncIPCReader::try_new(io::Cursor::new(truncated.clone()), &SESSION)?;
        let first = sync_reader.next().vortex_expect("expected first chunk")?;
        assert_arrays_eq!(first, chunk1, &mut ctx);
        let err = sync_reader
            .next()
            .vortex_expect("expected error on truncated chunk")
            .unwrap_err();
        assert_io_error_kind(&err, io::ErrorKind::UnexpectedEof);
        assert!(sync_reader.next().is_none());

        let mut async_reader = AsyncIPCReader::try_new(Cursor::new(truncated), &SESSION).await?;
        let first = async_reader
            .next()
            .await
            .vortex_expect("expected first chunk")?;
        assert_arrays_eq!(first, chunk1, &mut ctx);
        let err = async_reader
            .next()
            .await
            .vortex_expect("expected error on truncated chunk")
            .unwrap_err();
        assert_io_error_kind(&err, io::ErrorKind::UnexpectedEof);
        assert!(async_reader.next().await.is_none());
        Ok(())
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct FailingSerializeExt;

    impl ExtVTable for FailingSerializeExt {
        type Metadata = u8;
        type StoredMetadata = u8;
        type NativeValue<'a> = i32;

        #[expect(clippy::disallowed_methods, reason = "test-only id")]
        fn id(&self) -> ExtId {
            ExtId::new("test.failing_serialize")
        }

        fn serialize_metadata(&self, _metadata: &u8) -> VortexResult<Vec<u8>> {
            vortex_bail!("metadata serialization failed")
        }

        fn deserialize_metadata(&self, _metadata: &[u8]) -> VortexResult<u8> {
            Ok(0)
        }

        fn metadata_from_storage(
            &self,
            stored_metadata: u8,
            _storage_dtype: &DType,
        ) -> VortexResult<u8> {
            Ok(stored_metadata)
        }

        fn storage_dtype(_metadata: &u8) -> DType {
            DType::Primitive(PType::I32, Nullability::NonNullable)
        }

        fn unpack_native<'a>(
            _dtype: &'a ExtDType<Self>,
            value: &'a ScalarValue,
        ) -> VortexResult<i32> {
            value.as_primitive().cast::<i32>()
        }
    }

    #[tokio::test]
    async fn test_dtype_encode_error_terminates_ipc_byte_stream() -> VortexResult<()> {
        let ext_dtype = ExtDType::<FailingSerializeExt>::try_new(0, Nullability::NonNullable)?;
        let dtype = DType::Extension(ext_dtype.erased());
        let stream = ArrayStreamAdapter::new(dtype, futures::stream::empty());

        let mut ipc_bytes = stream.into_ipc(&SESSION);
        let err = ipc_bytes
            .next()
            .await
            .vortex_expect("expected DType encoding error")
            .unwrap_err();
        assert!(
            err.to_string().contains("Failed to encode DType message"),
            "unexpected error: {err}"
        );
        assert!(ipc_bytes.next().await.is_none());
        assert!(ipc_bytes.next().await.is_none());
        Ok(())
    }
}
