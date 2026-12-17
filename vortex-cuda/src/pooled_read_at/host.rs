// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBuffer;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::io::CoalesceConfig;
use vortex::io::ReadAtRequest;
use vortex::io::ReadAtStream;
use vortex::io::VortexReadAt;

use crate::CudaDeviceBuffer;
use crate::pinned::PinnedByteBufferPool;
use crate::stream::VortexCudaStream;

/// Pinned staging granularity for host results larger than one chunk.
const PLACE_CHUNK_BYTES: usize = 4 << 20;

/// Places another reader's host results on the device.
///
/// Reads, batching, concurrency and coalescing are delegated to the inner reader, so a caller's
/// own I/O stack and cache supply the bytes. Each host result is copied into the session's pinned
/// pool and transferred on `stream`; results the inner reader already placed on the device pass
/// through unchanged.
#[derive(Clone)]
pub struct DevicePlacingReadAt<R> {
    inner: R,
    pool: Arc<PinnedByteBufferPool>,
    stream: VortexCudaStream,
}

impl<R: VortexReadAt> DevicePlacingReadAt<R> {
    /// Wrap `inner`, staging through `pool` and transferring on `stream`.
    pub fn new(inner: R, pool: Arc<PinnedByteBufferPool>, stream: VortexCudaStream) -> Self {
        Self {
            inner,
            pool,
            stream,
        }
    }
}

/// Place one result on the device, rejecting alignments the device allocation cannot honor.
///
/// Fresh CUDA allocations are at least 256-byte aligned; larger requests fail here with an error
/// instead of a later panic in `CudaDeviceBuffer::aligned`.
fn place(
    handle: BufferHandle,
    alignment: Alignment,
    pool: &Arc<PinnedByteBufferPool>,
    stream: &VortexCudaStream,
) -> VortexResult<BufferHandle> {
    let placed = place_unchecked(handle, pool, stream)?;
    vortex_ensure!(
        placed.alignment() >= alignment,
        "device placement provides {} alignment, {alignment} requested",
        placed.alignment()
    );
    Ok(placed)
}

fn place_unchecked(
    handle: BufferHandle,
    pool: &Arc<PinnedByteBufferPool>,
    stream: &VortexCudaStream,
) -> VortexResult<BufferHandle> {
    if handle.is_on_device() {
        return Ok(handle);
    }
    let host: &ByteBuffer = handle.as_host();
    let length = host.len();
    if length == 0 {
        // The pinned pool cannot hand out empty buffers.
        return stream.copy_to_device(host.as_slice());
    }
    if length <= PLACE_CHUNK_BYTES {
        let mut target = pool.get(length)?;
        target.as_mut_slice().copy_from_slice(host.as_slice());
        let device = target.transfer_to_device(stream)?;
        return Ok(BufferHandle::new_device(Arc::new(device)));
    }
    let mut output = stream.device_alloc::<u8>(length)?;
    for start in (0..length).step_by(PLACE_CHUNK_BYTES) {
        let end = (start + PLACE_CHUNK_BYTES).min(length);
        let mut target = pool.get(end - start)?;
        target
            .as_mut_slice()
            .copy_from_slice(&host.as_slice()[start..end]);
        target.copy_to_device(stream, 0..end - start, &mut output.slice_mut(start..end))?;
    }
    Ok(BufferHandle::new_device(Arc::new(
        CudaDeviceBuffer::from_allocation(output),
    )))
}

impl<R: VortexReadAt + Clone> VortexReadAt for DevicePlacingReadAt<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.inner.uri()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.inner.coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.inner.concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.inner.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let read = self.inner.read_at(offset, length, alignment);
        let pool = Arc::clone(&self.pool);
        let stream = self.stream.clone();
        async move { place(read.await?, alignment, &pool, &stream) }.boxed()
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let pool = Arc::clone(&self.pool);
        let stream = self.stream.clone();
        self.inner
            .read_ranges(requests)
            .map(move |(request, result)| {
                (
                    request,
                    result.and_then(|handle| place(handle, request.alignment, &pool, &stream)),
                )
            })
            .boxed()
    }
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;
    use futures::StreamExt;
    use futures::future::BoxFuture;
    use rstest::rstest;
    use vortex::array::buffer::BufferHandle;
    use vortex::buffer::Alignment;
    use vortex::buffer::ByteBuffer;
    use vortex::error::VortexResult;
    use vortex::error::vortex_err;
    use vortex::io::ReadAtRequest;
    use vortex::io::VortexReadAt;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::runtime::current::CurrentThreadRuntime;
    use vortex::io::session::RuntimeSessionExt;

    use super::*;
    use crate::CudaSessionExt;
    use crate::PooledByteBufferReadAt;

    /// Host reader over in-memory bytes; reads starting at `fail_at` fail.
    #[derive(Clone)]
    struct HostBytes {
        bytes: ByteBuffer,
        fail_at: Option<u64>,
    }

    impl VortexReadAt for HostBytes {
        fn concurrency(&self) -> usize {
            4
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            let len = self.bytes.len() as u64;
            async move { Ok(len) }.boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            let bytes = self.bytes.clone();
            let fail = self.fail_at == Some(offset);
            async move {
                if fail {
                    return Err(vortex_err!("injected read failure at {offset}"));
                }
                let start = usize::try_from(offset)?;
                Ok(BufferHandle::new_host(bytes.slice(start..start + length)))
            }
            .boxed()
        }
    }

    fn bytes(len: usize) -> ByteBuffer {
        #[expect(clippy::cast_possible_truncation)]
        ByteBuffer::from((0..len).map(|i| (i % 251) as u8).collect::<Vec<_>>())
    }

    fn adapter<R: VortexReadAt + Clone>(
        inner: R,
    ) -> VortexResult<(CurrentThreadRuntime, DevicePlacingReadAt<R>)> {
        let runtime = CurrentThreadRuntime::new();
        let session = crate::cuda_session().with_handle(runtime.handle());
        let cuda = session.cuda_session();
        let reader = DevicePlacingReadAt::new(
            inner,
            Arc::clone(cuda.staging_buffer_pool()),
            cuda.stream()?,
        );
        Ok((runtime, reader))
    }

    #[rstest]
    #[case::empty(0)]
    #[case::below_chunk(PLACE_CHUNK_BYTES - 1)]
    #[case::one_chunk(PLACE_CHUNK_BYTES)]
    #[case::above_chunk(PLACE_CHUNK_BYTES + 1)]
    #[case::multi_chunk_tail(2 * PLACE_CHUNK_BYTES + 123)]
    #[crate::test]
    fn places_host_results_on_device_across_chunk_boundaries(
        #[case] length: usize,
    ) -> VortexResult<()> {
        let source = bytes(length + 17);
        let (runtime, reader) = adapter(HostBytes {
            bytes: source.clone(),
            fail_at: None,
        })?;
        let placed = runtime.block_on(reader.read_at(17, length, Alignment::of::<u8>()))?;
        assert!(placed.is_on_device());
        assert_eq!(placed.len(), length);
        assert_eq!(
            placed.into_host_sync().as_slice(),
            &source.as_slice()[17..17 + length]
        );
        Ok(())
    }

    #[crate::test]
    fn device_results_pass_through_and_batches_keep_per_request_errors() -> VortexResult<()> {
        let source = bytes(1 << 16);
        let runtime = CurrentThreadRuntime::new();
        let session = crate::cuda_session().with_handle(runtime.handle());
        let cuda = session.cuda_session();
        let device_inner = PooledByteBufferReadAt::new(
            source.clone(),
            Arc::clone(cuda.staging_buffer_pool()),
            cuda.stream()?,
        );
        let (_device_runtime, device) = adapter(device_inner)?;
        let placed = runtime.block_on(device.read_at(64, 512, Alignment::of::<u8>()))?;
        assert!(placed.is_on_device());
        assert_eq!(
            placed.into_host_sync().as_slice(),
            &source.as_slice()[64..576]
        );

        let (runtime, reader) = adapter(HostBytes {
            bytes: source,
            fail_at: Some(1024),
        })?;
        let requests: Arc<[ReadAtRequest]> = [0u64, 1024, 4096]
            .into_iter()
            .map(|offset| ReadAtRequest {
                offset,
                length: 256,
                alignment: Alignment::of::<u8>(),
            })
            .collect();
        let mut results: Vec<_> =
            runtime.block_on(reader.read_ranges(requests).collect::<Vec<_>>());
        results.sort_by_key(|(request, _)| request.offset);
        assert!(results[0].1.as_ref().is_ok_and(|h| h.is_on_device()));
        assert!(results[1].1.is_err(), "only the failing request errors");
        assert!(results[2].1.as_ref().is_ok_and(|h| h.is_on_device()));
        Ok(())
    }

    #[crate::test]
    fn unsupported_alignment_is_an_error_not_a_panic() -> VortexResult<()> {
        let (runtime, reader) = adapter(HostBytes {
            bytes: bytes(1 << 16),
            fail_at: None,
        })?;
        let result = runtime.block_on(reader.read_at(0, 4096, Alignment::new(1 << 16)));
        assert!(result.is_err());
        assert!(
            runtime
                .block_on(reader.read_at(0, 4096, Alignment::new(256)))
                .is_ok()
        );
        Ok(())
    }
}
