// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::Future;
use std::future::ready;
use std::io::Cursor;
use std::io::Write;
use std::io::{self};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use futures::AsyncWrite;
use futures::AsyncWriteExt;
use vortex_buffer::ByteBufferMut;

use crate::IoBuf;

/// The unified write trait for Vortex I/O sinks.
///
/// Implementations and their returned futures are `Send`, mirroring [`VortexReadAt`], so writers
/// can be driven from multi-threaded executors and moved into spawned tasks.
///
/// [`VortexReadAt`]: crate::VortexReadAt
pub trait VortexWrite: Send {
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send;
    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send;
    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send;
}

/// A wrapper around a [`VortexWrite`] that counts the number of bytes written.
pub struct CountingVortexWrite<W> {
    inner: W,
    bytes_written: Arc<AtomicU64>,
}

impl<W: VortexWrite> CountingVortexWrite<W> {
    /// Wrap a writer with a new byte counter.
    pub fn new(inner: W) -> Self {
        Self::with_counter(inner, Arc::default())
    }

    /// Wrap a writer with an existing byte counter.
    pub(crate) fn with_counter(inner: W, bytes_written: Arc<AtomicU64>) -> Self {
        Self {
            inner,
            bytes_written,
        }
    }

    /// Returns the shared byte counter updated by this writer.
    pub fn counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.bytes_written)
    }
}

impl<W: VortexWrite> VortexWrite for CountingVortexWrite<W> {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        let buf_len = buffer.as_slice().len() as u64;
        let buffer = self.inner.write_all(buffer).await?;
        self.bytes_written.fetch_add(buf_len, Ordering::Relaxed);
        Ok(buffer)
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        self.inner.flush()
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        self.inner.shutdown()
    }
}

impl VortexWrite for Vec<u8> {
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send {
        self.extend_from_slice(buffer.as_slice());
        ready(Ok(buffer))
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Ok(()))
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Ok(()))
    }
}

impl VortexWrite for ByteBufferMut {
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send {
        self.extend_from_slice(buffer.as_slice());
        ready(Ok(buffer))
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Ok(()))
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Ok(()))
    }
}

impl<T: Send> VortexWrite for Cursor<T>
where
    Cursor<T>: Write,
{
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send {
        ready(Write::write_all(self, buffer.as_slice()).map(|_| buffer))
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Write::flush(self))
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Write::flush(self))
    }
}

impl<W: VortexWrite> VortexWrite for futures::io::Cursor<W> {
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send {
        self.set_position(self.position() + buffer.as_slice().len() as u64);
        VortexWrite::write_all(self.get_mut(), buffer)
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        VortexWrite::flush(self.get_mut())
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        VortexWrite::shutdown(self.get_mut())
    }
}

impl<W: VortexWrite> VortexWrite for &mut W {
    fn write_all<B: IoBuf>(&mut self, buffer: B) -> impl Future<Output = io::Result<B>> + Send {
        (*self).write_all(buffer)
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        (*self).flush()
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        (*self).shutdown()
    }
}

#[cfg(feature = "smol")]
impl VortexWrite for async_fs::File {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        AsyncWriteExt::write_all(self, buffer.as_slice()).await?;
        Ok(buffer)
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        AsyncWriteExt::flush(self)
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        AsyncWriteExt::close(self)
    }
}

/// An adapter to use an `AsyncWrite` as a `VortexWrite`.
pub struct AsyncWriteAdapter<W: AsyncWrite>(pub W);
impl<W: AsyncWrite + Unpin + Send> VortexWrite for AsyncWriteAdapter<W> {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        self.0.write_all(buffer.as_slice()).await?;
        Ok(buffer)
    }

    async fn flush(&mut self) -> io::Result<()> {
        self.0.flush().await
    }

    async fn shutdown(&mut self) -> io::Result<()> {
        self.0.close().await
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_buffer::ByteBufferMut;

    use super::*;

    /// A generic writer's futures must stay `Send` so writers can be driven on multi-threaded
    /// executors; this only compiles while that holds.
    #[tokio::test]
    async fn test_write_futures_are_send() -> io::Result<()> {
        async fn write_generic<W: VortexWrite>(mut writer: W) -> io::Result<W> {
            VortexWrite::write_all(&mut writer, vec![1, 2, 3]).await?;
            VortexWrite::flush(&mut writer).await?;
            VortexWrite::shutdown(&mut writer).await?;
            Ok(writer)
        }

        fn assert_send<F: Future + Send>(future: F) -> F {
            future
        }

        assert_eq!(assert_send(write_generic(Vec::new())).await?, vec![1, 2, 3]);
        Ok(())
    }

    #[rstest]
    #[case::single_write(vec![vec![1, 2, 3]], vec![1, 2, 3])]
    #[case::two_writes(vec![vec![1, 2], vec![3, 4]], vec![1, 2, 3, 4])]
    #[case::three_writes(vec![vec![1], vec![2], vec![3]], vec![1, 2, 3])]
    #[case::with_empty(vec![vec![1, 2], vec![], vec![3, 4]], vec![1, 2, 3, 4])]
    #[tokio::test]
    async fn test_vec_multiple_writes(#[case] writes: Vec<Vec<u8>>, #[case] expected: Vec<u8>) {
        let mut writer = Vec::new();

        for data in writes {
            VortexWrite::write_all(&mut writer, data).await.unwrap();
        }

        VortexWrite::flush(&mut writer).await.unwrap();
        VortexWrite::shutdown(&mut writer).await.unwrap();
        assert_eq!(writer, expected);
    }

    #[rstest]
    #[case::single_write(vec![vec![5, 6, 7]], vec![5, 6, 7])]
    #[case::two_writes(vec![vec![10], vec![20]], vec![10, 20])]
    #[case::multiple_small(vec![vec![1], vec![2], vec![3], vec![4]], vec![1, 2, 3, 4])]
    #[tokio::test]
    async fn test_byte_buffer_mut_operations(
        #[case] writes: Vec<Vec<u8>>,
        #[case] expected: Vec<u8>,
    ) {
        let mut buffer = ByteBufferMut::with_capacity(0);

        for data in writes {
            VortexWrite::write_all(&mut buffer, data).await.unwrap();
        }

        VortexWrite::flush(&mut buffer).await.unwrap();
        VortexWrite::shutdown(&mut buffer).await.unwrap();
        assert_eq!(buffer.as_ref(), &expected[..]);
    }

    #[rstest]
    #[case::empty(vec![], 0)]
    #[case::single_byte(vec![42], 1)]
    #[case::multiple_bytes(vec![1, 2, 3, 4, 5], 5)]
    #[case::large(vec![0; 1024], 1024)]
    #[tokio::test]
    async fn test_various_write_sizes(#[case] data: Vec<u8>, #[case] expected_len: usize) {
        let mut writer = Vec::new();
        VortexWrite::write_all(&mut writer, data.clone())
            .await
            .unwrap();
        assert_eq!(writer.len(), expected_len);
        assert_eq!(writer, data);
    }

    #[tokio::test]
    async fn test_cursor_operations() {
        let mut data = [0u8; 20];
        {
            let mut cursor = Cursor::new(&mut data[..]);

            // Write to cursor
            VortexWrite::write_all(&mut cursor, vec![1, 2, 3, 4, 5])
                .await
                .unwrap();
            assert_eq!(cursor.position(), 5);

            // Write more data
            VortexWrite::write_all(&mut cursor, vec![6, 7, 8, 9, 10])
                .await
                .unwrap();
            assert_eq!(cursor.position(), 10);

            // Test flush
            VortexWrite::flush(&mut cursor).await.unwrap();
        }

        // Check data after cursor is dropped
        assert_eq!(&data[..10], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    }

    #[tokio::test]
    async fn test_futures_cursor() {
        let mut vec = Vec::new();
        {
            let mut cursor = futures::io::Cursor::new(&mut vec);

            // Test write operations
            VortexWrite::write_all(&mut cursor, vec![10, 20, 30])
                .await
                .unwrap();
            assert_eq!(cursor.position(), 3);

            VortexWrite::write_all(&mut cursor, vec![40, 50])
                .await
                .unwrap();
            assert_eq!(cursor.position(), 5);

            // Test flush and shutdown
            VortexWrite::flush(&mut cursor).await.unwrap();
            VortexWrite::shutdown(&mut cursor).await.unwrap();
        }

        assert_eq!(vec, vec![10, 20, 30, 40, 50]);
    }

    #[tokio::test]
    async fn test_mutable_reference() {
        let mut vec = Vec::new();
        {
            let mut writer_ref = &mut vec;

            // Test operations through mutable reference
            VortexWrite::write_all(&mut writer_ref, vec![100, 101, 102])
                .await
                .unwrap();

            VortexWrite::flush(&mut writer_ref).await.unwrap();
            VortexWrite::shutdown(&mut writer_ref).await.unwrap();
        }

        assert_eq!(vec, vec![100, 101, 102]);
    }

    #[tokio::test]
    async fn test_large_writes() {
        let mut writer = Vec::new();
        let large_data = vec![42u8; 100_000];

        VortexWrite::write_all(&mut writer, large_data.clone())
            .await
            .unwrap();
        assert_eq!(writer.len(), 100_000);
        assert!(writer.iter().all(|&b| b == 42));
    }

    #[tokio::test]
    async fn test_empty_writes() {
        let mut writer = Vec::new();
        let empty = vec![];

        VortexWrite::write_all(&mut writer, empty.clone())
            .await
            .unwrap();
        assert!(writer.is_empty());

        VortexWrite::write_all(&mut writer, vec![1, 2, 3])
            .await
            .unwrap();
        VortexWrite::write_all(&mut writer, empty).await.unwrap();
        assert_eq!(writer, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn test_sequential_accumulation() {
        let mut buffer = ByteBufferMut::with_capacity(0);

        for i in 0u8..5 {
            VortexWrite::write_all(&mut buffer, vec![i]).await.unwrap();
        }

        assert_eq!(buffer.len(), 5);
        assert_eq!(buffer.as_ref(), &[0, 1, 2, 3, 4]);
    }
}
