// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::c_uint;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBuffer;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::utils::aliases::hash_map::HashMap;
use vortex_cuda_driver::CudaContext;
use vortex_cuda_driver::CudaEvent;
use vortex_cuda_driver::CudaViewMut;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::DriverError;
use vortex_cuda_driver::memory;
use vortex_cuda_driver::sys;
use vortex_cuda_driver::sys::CU_MEMHOSTALLOC_WRITECOMBINED;
use vortex_cuda_driver::sys::CUevent_flags;

use crate::CudaDeviceBuffer;
use crate::stream::VortexCudaStream;

/// A page-locked host buffer allocated by CUDA.
///
/// This is intended as a staging buffer for H2D transfers. Contents are uninitialized after
/// allocation.
pub(crate) struct PinnedByteBuffer {
    ptr: *mut u8,
    capacity: usize,
    logical_len: usize,
    event: CudaEvent,
}

// The allocation is uniquely owned, mutable only through `&mut self`, and retained by the pool
// while CUDA reads it asynchronously.
unsafe impl Send for PinnedByteBuffer {}
unsafe impl Sync for PinnedByteBuffer {}

impl PinnedByteBuffer {
    /// Allocate a pinned host buffer with a given capacity, logical length and `cuMemHostAlloc`
    /// flags.
    ///
    /// # Safety
    /// The returned buffer's contents are uninitialized. The caller must initialize before read.
    pub(crate) unsafe fn uninit_with_capacity(
        ctx: &Arc<CudaContext>,
        capacity: usize,
        logical_len: usize,
        host_alloc_flags: c_uint,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            capacity < isize::MAX as usize,
            "pinned host buffer capacity is too large: {capacity}"
        );
        vortex_ensure!(
            logical_len <= capacity,
            "pinned host buffer length {logical_len} exceeds capacity {capacity}"
        );
        let event = ctx
            .new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(|e| vortex_err!("failed to create pinned host buffer event: {e}"))?;
        // Bind explicitly rather than relying on event creation to bind this worker thread.
        ctx.bind_to_thread()
            .map_err(|e| vortex_err!("failed to bind pinned host buffer context: {e}"))?;
        let ptr = unsafe { memory::malloc_host(capacity, host_alloc_flags) }
            .map_err(|e| vortex_err!("failed to allocate pinned host buffer: {e}"))?
            .cast::<u8>();
        vortex_ensure!(!ptr.is_null(), "CUDA returned a null pinned host buffer");
        Ok(Self {
            ptr,
            capacity,
            logical_len,
            event,
        })
    }

    /// Returns the buffer as a mutable slice.
    pub(crate) fn as_mut_slice(&mut self) -> VortexResult<&mut [u8]> {
        self.event
            .synchronize()
            .map_err(|e| vortex_err!("failed to access pinned host buffer: {e}"))?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.logical_len) })
    }

    fn set_logical_len(&mut self, len: usize) {
        assert!(len <= self.capacity);
        self.logical_len = len;
    }
}

impl Drop for PinnedByteBuffer {
    fn drop(&mut self) {
        if let Err(error) = self.event.synchronize() {
            // An old or failed fence cannot justify freeing a possible DMA source.
            tracing::error!(%error, "Failed to synchronize pinned host buffer; leaking allocation");
            return;
        }
        if let Err(error) = unsafe { memory::free_host(self.ptr.cast()) } {
            tracing::error!(%error, "Failed to free pinned host buffer");
        }
    }
}

/// A simple pinned host buffer pool keyed by allocation size.
///
/// Requested sizes are rounded up to the next power of two so that buffers are reusable across
/// similar-but-not-identical request sizes.
///
/// Buffers are write-combined by default: staging is filled by the CPU and only read by DMA, and
/// write-combined memory bypasses the CPU caches, so DMA reads need no cache snooping. CPU reads
/// from write-combined memory are very slow, so pools whose buffers the host reads should use
/// [`Self::cacheable`].
pub struct PinnedByteBufferPool {
    ctx: Arc<CudaContext>,
    max_keep_per_size: usize,
    host_alloc_flags: c_uint,
    buckets: Mutex<HashMap<usize, Vec<PinnedByteBuffer>>>,
    /// Buffers whose last transfer may still read them, reclaimed once its event fires.
    inflight: Mutex<Vec<PinnedByteBuffer>>,
    hits: AtomicU64,
    misses: AtomicU64,
    allocs: AtomicU64,
    puts: AtomicU64,
}

impl std::fmt::Debug for PinnedByteBufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedByteBufferPool")
            .field("max_keep_per_size", &self.max_keep_per_size)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl PinnedByteBufferPool {
    /// Create a new pool with default limits.
    pub fn new(ctx: Arc<CudaContext>) -> Self {
        Self::with_limits(ctx, 256)
    }

    /// Create a new pool with a maximum number of cached buffers per size class.
    pub fn with_limits(ctx: Arc<CudaContext>, max_keep_per_size: usize) -> Self {
        Self {
            ctx,
            max_keep_per_size: max_keep_per_size.max(1),
            host_alloc_flags: CU_MEMHOSTALLOC_WRITECOMBINED,
            buckets: Mutex::new(HashMap::new()),
            inflight: Mutex::new(Vec::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
            puts: AtomicU64::new(0),
        }
    }

    /// Allocate cacheable rather than write-combined buffers, for staging the host also reads.
    ///
    /// Call it when building the pool: buffers it already holds keep the flags they were allocated
    /// with.
    pub fn cacheable(mut self) -> Self {
        self.host_alloc_flags = 0;
        self
    }

    /// Try to get a pooled pinned buffer without performing expensive allocation.
    ///
    /// Returns `Ok(None)` if no buffer is available in the pool for the requested size class.
    /// Unlike `get`, this will never call `cuMemAllocHost`.
    pub fn try_get(self: &Arc<Self>, len: usize) -> VortexResult<Option<PooledPinnedBuffer>> {
        self.reclaim_completed()?;
        let key_len = self.size_class_len(len);
        let mut buckets = self.buckets.lock();
        if let Some(bucket) = buckets.get_mut(&key_len)
            && let Some(mut buf) = bucket.pop()
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            buf.set_logical_len(len);
            Ok(Some(PooledPinnedBuffer::new(buf, Arc::clone(self))))
        } else {
            Ok(None)
        }
    }

    /// Acquire a pooled pinned buffer of the given size in bytes.
    ///
    /// The buffer is returned to the pool when the [`PooledPinnedBuffer`] is dropped.
    pub(crate) fn get(self: &Arc<Self>, len: usize) -> VortexResult<PooledPinnedBuffer> {
        if let Some(buffer) = self.try_get(len)? {
            return Ok(buffer);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        self.allocs.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Callers initialize the staging buffer before submitting a transfer.
        let inner = unsafe {
            PinnedByteBuffer::uninit_with_capacity(
                &self.ctx,
                self.size_class_len(len),
                len,
                self.host_alloc_flags,
            )?
        };
        Ok(PooledPinnedBuffer::new(inner, Arc::clone(self)))
    }

    /// Snapshot pool reuse statistics.
    pub fn stats(&self) -> PinnedPoolStats {
        PinnedPoolStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            allocs: self.allocs.load(Ordering::Relaxed),
            puts: self.puts.load(Ordering::Relaxed),
        }
    }

    fn size_class_len(&self, len: usize) -> usize {
        if len == 0 { 0 } else { len.next_power_of_two() }
    }

    /// Reclaim inflight pinned buffers whose CUDA completion events have fired.
    ///
    /// Completed buffers are moved back into size-class buckets for reuse.
    fn reclaim_completed(&self) -> VortexResult<()> {
        let mut inflight = self.inflight.lock();
        if inflight.is_empty() {
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| vortex_err!("Failed to bind CUDA context: {e}"))?;
        let mut idx = 0usize;
        while idx < inflight.len() {
            if !inflight[idx].event.is_complete() {
                idx += 1;
                continue;
            }
            let completed = inflight.swap_remove(idx);
            self.put(completed);
        }
        Ok(())
    }

    fn put(&self, buf: PinnedByteBuffer) {
        let len = buf.capacity;
        let overflow = {
            let mut buckets = self.buckets.lock();
            let bucket = buckets.entry(len).or_default();
            if bucket.len() < self.max_keep_per_size {
                bucket.push(buf);
                None
            } else {
                Some(buf)
            }
        };
        // If the pool is full, the buffer (cuMemFreeHost) is dropped outside the lock.
        drop(overflow);
        self.puts.fetch_add(1, Ordering::Relaxed);
    }
}

/// Reuse counters for a pinned buffer pool.
#[derive(Clone, Copy, Debug, Default)]
pub struct PinnedPoolStats {
    pub hits: u64,
    pub misses: u64,
    pub allocs: u64,
    pub puts: u64,
}

/// A pinned buffer that is returned to its pool when dropped.
///
/// This wrapper owns a pinned byte buffer and ensures it gets returned to the
/// [`PinnedByteBufferPool`] when the buffer is no longer needed. This enables efficient
/// buffer reuse for I/O operations.
pub struct PooledPinnedBuffer {
    inner: Option<PinnedByteBuffer>,
    pool: Arc<PinnedByteBufferPool>,
}

impl PooledPinnedBuffer {
    /// Create a new pooled buffer.
    pub(crate) fn new(inner: PinnedByteBuffer, pool: Arc<PinnedByteBufferPool>) -> Self {
        Self {
            inner: Some(inner),
            pool,
        }
    }

    /// Returns the buffer as a mutable slice.
    ///
    /// # Panics
    ///
    /// Panics if the buffer has already been consumed or if the CUDA context is invalid.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.inner
            .as_mut()
            .vortex_expect("buffer already consumed")
            .as_mut_slice()
            .vortex_expect("failed to access pinned host buffer")
    }

    /// Copies device bytes into cacheable pinned storage, retaining it on cancellation.
    pub(crate) async fn read_bytes<T: DeviceRepr>(
        self,
        source: &impl DevicePtr<T>,
        stream: &VortexCudaStream,
        alignment: Alignment,
    ) -> VortexResult<ByteBuffer> {
        vortex_ensure!(
            &self.pool.ctx == stream.context(),
            "pinned readback context mismatch"
        );
        let owner = Arc::new(self);
        let pinned = owner
            .inner
            .as_ref()
            .vortex_expect("buffer already consumed");
        vortex_ensure_eq!(pinned.logical_len, source.num_bytes());
        // A pooled buffer may have returned to its bucket with its previous transfer in flight.
        stream.wait(&pinned.event).map_err(VortexError::external)?;
        let (ptr, guard) = source.device_ptr(stream).map_err(VortexError::external)?;
        // SAFETY: Both extents are live through enqueue. The stream's read guard tracks the
        // device allocation, and the completion below retains the pinned owner through DMA.
        let copied = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                pinned.ptr.cast(),
                ptr,
                pinned.logical_len,
                stream.cu_stream(),
            )
            .result()
        };
        let recorded = guard.finish();
        crate::completion::Completion::record(Arc::clone(&stream.0), Arc::clone(&owner))?
            .wait()
            .await?;
        copied.map_err(VortexError::external)?;
        recorded.map_err(VortexError::external)?;
        // SAFETY: The successful checked completion initialized every host byte.
        let bytes = unsafe { std::slice::from_raw_parts(pinned.ptr, pinned.logical_len) };
        Ok(ByteBuffer::copy_from_aligned(bytes, alignment))
    }

    /// Reads a single checked-kernel status word from device storage.
    pub(crate) async fn read_u32(
        self,
        source: &impl DevicePtr<u32>,
        stream: &VortexCudaStream,
    ) -> VortexResult<u32> {
        vortex_ensure_eq!(source.len(), 1);
        let bytes = self
            .read_bytes(source, stream, Alignment::of::<u32>())
            .await?;
        Ok(vortex::buffer::Buffer::<u32>::from_byte_buffer(bytes)[0])
    }

    /// Shortens the logical length without reallocating the pinned buffer.
    ///
    /// This is an O(1) metadata update; the allocation capacity is unchanged.
    #[cfg(target_os = "linux")]
    pub(crate) fn truncate(&mut self, len: usize) {
        let inner = self.inner.as_mut().vortex_expect("buffer already consumed");
        assert!(len <= inner.logical_len);
        inner.set_logical_len(len);
    }

    /// Submits a non-blocking H2D DMA transfer and returns a device buffer.
    ///
    /// The pinned buffer is placed in the pool's inflight queue, gated on a `CudaEvent` marking
    /// the transfer completion. The pool reclaims it once the event fires.
    pub fn transfer_to_device(self, stream: &VortexCudaStream) -> VortexResult<CudaDeviceBuffer> {
        let len = self
            .inner
            .as_ref()
            .vortex_expect("buffer already consumed")
            .logical_len;
        let mut cuda_slice = stream.device_alloc::<u8>(len)?;
        self.copy_to_device(stream, 0..len, &mut cuda_slice.slice_mut(..))?;
        CudaDeviceBuffer::new(cuda_slice)
    }

    /// Submits a non-blocking H2D copy of `range` into an equally sized destination view.
    ///
    /// Validates the range against the source's logical length and the destination length before
    /// enqueuing. The pool retains the entire pinned allocation until completion, even if the
    /// caller drops the destination or stops waiting.
    pub(crate) fn copy_to_device(
        mut self,
        stream: &VortexCudaStream,
        range: Range<usize>,
        destination: &mut CudaViewMut<'_, u8>,
    ) -> VortexResult<()> {
        vortex_ensure!(
            &self.pool.ctx == stream.context(),
            "pinned buffer and transfer stream must use the same CUDA context"
        );
        let pinned = self.inner.as_mut().vortex_expect("buffer already consumed");
        vortex_ensure!(
            range.start <= range.end && range.end <= pinned.logical_len,
            "invalid pinned host buffer range {:?} for length {}",
            range,
            pinned.logical_len
        );
        vortex_ensure_eq!(
            range.len(),
            destination.len(),
            "pinned host buffer range length does not match destination length"
        );

        // Chain the old transfer before this stream replaces the completion fence, even for
        // buffers returned directly to a bucket. Check the wait before recording: on failure,
        // preserve the old fence rather than recording over it on this stream.
        stream
            .wait(&pinned.event)
            .map_err(|error| vortex_err!("Failed to wait for pinned source transfer: {error}"))?;
        // SAFETY: The range is initialized and bounds-checked above, and the old fence was
        // waited on. The checked record below fences the copy, and failures take the recovery
        // path, before the allocation can return to the pool.
        let source =
            unsafe { std::slice::from_raw_parts(pinned.ptr.add(range.start), range.len()) };
        // SAFETY: The pool retains the allocation until the fence recorded below completes.
        let completion = unsafe { stream.memcpy_htod_async(source, destination) }
            .and_then(|()| pinned.event.record(stream));
        self.retain_after_transfer(stream, completion)
    }

    fn retain_after_transfer(
        mut self,
        stream: &VortexCudaStream,
        completion: Result<(), DriverError>,
    ) -> VortexResult<()> {
        if let Err(error) = completion {
            // A failed record can leave an old event behind after DMA was already submitted.
            // Fence the actual stream before recycling, independently of event tracking.
            if let Err(sync_error) = stream.synchronize() {
                // Completion is unknown: leaking is safer than freeing an active DMA source.
                let _leaked =
                    ManuallyDrop::new(self.inner.take().vortex_expect("buffer already consumed"));
                return Err(vortex_err!(
                    "H2D transfer fence failed: {error}; stream synchronization failed: {sync_error}"
                ));
            }
            return Err(vortex_err!("H2D transfer fence failed: {error}"));
        }

        let inner = self.inner.take().vortex_expect("buffer already consumed");
        self.pool.inflight.lock().push(inner);
        Ok(())
    }
}

impl Drop for PooledPinnedBuffer {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            self.pool.put(inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::Receiver;
    use std::sync::mpsc::Sender;
    use std::sync::mpsc::channel;

    use rstest::rstest;
    use vortex::array::buffer::DeviceBuffer;
    use vortex::buffer::Alignment;
    use vortex::error::VortexResult;
    use vortex_cuda_driver::CudaContext;
    use vortex_cuda_driver::CudaSlice;
    use vortex_cuda_driver::stream;
    use vortex_cuda_driver::sys::cudaError_enum;

    use super::*;

    fn setup() -> VortexResult<(Arc<PinnedByteBufferPool>, VortexCudaStream)> {
        let ctx = CudaContext::new(0).map_err(|e| vortex_err!("Failed to initialize CUDA: {e}"))?;
        let pool = Arc::new(PinnedByteBufferPool::new(Arc::clone(&ctx)));
        let stream = VortexCudaStream(
            ctx.new_stream()
                .map_err(|e| vortex_err!("Failed to create stream: {e}"))?,
            None,
        );
        Ok((pool, stream))
    }

    #[rstest]
    #[case::length_exceeds_capacity(16, 17, "exceeds capacity")]
    #[case::capacity_too_large(usize::MAX, 1, "capacity is too large")]
    #[crate::test]
    fn rejects_invalid_allocation_size(
        #[case] capacity: usize,
        #[case] logical_len: usize,
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let (pool, _stream) = setup()?;
        let error = unsafe {
            PinnedByteBuffer::uninit_with_capacity(
                &pool.ctx,
                capacity,
                logical_len,
                pool.host_alloc_flags,
            )
        }
        .err()
        .vortex_expect("invalid allocation must fail");
        assert!(error.to_string().contains(expected_error), "{error}");
        Ok(())
    }

    #[crate::test]
    fn transfer_to_device_round_trip() -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let data: Vec<u8> = (0..=255u8).collect();

        let mut pinned = pool.get(data.len())?;
        pinned.as_mut_slice().copy_from_slice(&data);

        let device_buf = pinned.transfer_to_device(&stream)?;

        let host_buf = device_buf.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host_buf.as_ref(), &data[..]);
        Ok(())
    }

    #[rstest]
    #[case::nonzero_range(3, 9, 2..8, None)]
    #[case::empty_at_end(10, 10, 4..4, None)]
    #[case::reversed(6, 2, 2..6, Some("invalid pinned host buffer range"))]
    #[case::end_past_logical_length(4, 11, 2..9, Some("invalid pinned host buffer range"))]
    #[case::destination_too_short(2, 6, 2..5, Some("range length does not match destination length"))]
    #[case::destination_too_long(2, 6, 2..7, Some("range length does not match destination length"))]
    #[crate::test]
    fn copy_to_device_subview(
        #[case] start: usize,
        #[case] end: usize,
        #[case] destination_range: Range<usize>,
        #[case] expected_error: Option<&str>,
    ) -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let data: Vec<u8> = (0..10).collect();
        let mut pinned = pool.get(data.len())?;
        pinned.as_mut_slice().copy_from_slice(&data);
        let mut expected = vec![0xA5u8; 12];
        let mut destination = stream
            .clone_htod(&expected)
            .map_err(|e| vortex_err!("Failed to initialize destination: {e}"))?;
        let result = pinned.copy_to_device(
            &stream,
            start..end,
            &mut destination.slice_mut(destination_range.clone()),
        );
        if let Some(expected_error) = expected_error {
            let error = result.expect_err("invalid copy range must fail");
            assert!(error.to_string().contains(expected_error), "{error}");
            assert!(pool.inflight.lock().is_empty());
            assert_eq!(pool.stats().puts, 1);
        } else {
            result?;
            expected[destination_range].copy_from_slice(&data[start..end]);
        }
        let host = CudaDeviceBuffer::new(destination)?.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), &expected[..]);
        Ok(())
    }

    #[rstest]
    #[crate::test]
    fn transfer_retains_and_reuses_source(#[values(false, true)] ranged: bool) -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let mut pinned = pool.get(1024)?;
        pinned.as_mut_slice().fill(0xAB);
        let allocation = pinned.as_mut_slice().as_ptr();
        let destination = if ranged {
            let mut destination = stream.device_alloc::<u8>(256)?;
            pinned.copy_to_device(&stream, 128..384, &mut destination.slice_mut(..))?;
            CudaDeviceBuffer::new(destination)?
        } else {
            pinned.transfer_to_device(&stream)?
        };

        assert_eq!(pool.stats().allocs, 1);
        assert_eq!(pool.stats().hits, 0);
        assert_eq!(pool.stats().puts, 0);
        {
            let inflight = pool.inflight.lock();
            assert_eq!(inflight.len(), 1);
            assert_eq!(inflight[0].ptr.cast_const(), allocation);
        }
        stream
            .synchronize()
            .map_err(|e| vortex_err!("Failed to sync stream: {e}"))?;

        let mut reused = pool.get(1024)?;
        assert_eq!(reused.as_mut_slice().as_ptr(), allocation);
        assert!(pool.inflight.lock().is_empty());
        assert_eq!(pool.stats().allocs, 1);
        assert_eq!(pool.stats().hits, 1);
        assert_eq!(pool.stats().puts, 1);
        reused.as_mut_slice().fill(0xCD);
        let host = destination.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), vec![0xAB; if ranged { 256 } else { 1024 }]);
        pool.reclaim_completed()?;
        assert_eq!(pool.stats().puts, 1);

        let other_stream = VortexCudaStream(
            stream
                .context()
                .new_stream()
                .map_err(|e| vortex_err!("Failed to create stream: {e}"))?,
            None,
        );
        let second = reused.transfer_to_device(&other_stream)?;
        let host = second.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), vec![0xCD; 1024]);
        pool.reclaim_completed()?;
        assert_eq!(pool.stats().puts, 2);
        Ok(())
    }

    #[crate::test]
    fn host_access_waits_when_transfer_returns_directly_to_bucket() -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let mut pinned = pool.get(1024 * 1024)?;
        pinned.as_mut_slice().fill(0x5A);
        let mut destination = stream.device_alloc::<u8>(1024 * 1024)?;
        submit_to_bucket(pinned, &stream, &mut destination)?;
        let mut reused = pool.get(1024 * 1024)?;
        reused.as_mut_slice().fill(0xA5);
        let host = CudaDeviceBuffer::new(destination)?.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), vec![0x5A; 1024 * 1024]);
        Ok(())
    }

    fn setup_resubmission() -> VortexResult<(
        Arc<PinnedByteBufferPool>,
        VortexCudaStream,
        VortexCudaStream,
    )> {
        // Other tests synchronize the primary context. Keep the gated DMA independent of them.
        let ctx = CudaContext::new_non_primary(0, 0)
            .map_err(|e| vortex_err!("Failed to initialize CUDA: {e}"))?;
        let pool = Arc::new(PinnedByteBufferPool::new(Arc::clone(&ctx)));
        let stream = VortexCudaStream(
            ctx.new_stream()
                .map_err(|e| vortex_err!("Failed to create stream: {e}"))?,
            None,
        );
        let other = VortexCudaStream(
            pool.ctx
                .new_stream()
                .map_err(|error| vortex_err!("{error}"))?,
            None,
        );
        Ok((pool, stream, other))
    }

    fn submit_to_bucket(
        mut pinned: PooledPinnedBuffer,
        stream: &VortexCudaStream,
        destination: &mut CudaSlice<u8>,
    ) -> VortexResult<()> {
        let owner = pinned.inner.as_mut().unwrap();
        // SAFETY: Tests initialize the source. On failure retain_after_transfer synchronizes
        // the stream or leaks the allocation; on success the bucket retains the recorded fence.
        let source = unsafe { std::slice::from_raw_parts(owner.ptr, owner.logical_len) };
        // SAFETY: As above.
        let completion = unsafe { stream.memcpy_htod_async(source, destination) }
            .and_then(|()| owner.event.record(stream));
        if completion.is_err() {
            return pinned.retain_after_transfer(stream, completion);
        }
        // Exercise direct bucket return rather than normal inflight reclamation.
        drop(pinned);
        Ok(())
    }

    fn block_stream(stream: &VortexCudaStream) -> VortexResult<Sender<()>> {
        let (release, receiver) = channel::<()>();
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| vortex_err!("{e}"))?;
        unsafe extern "C" fn wait(data: *mut std::ffi::c_void) {
            // SAFETY: Registration transfers sole ownership of the boxed receiver here.
            let receiver = unsafe { Box::from_raw(data.cast::<Receiver<()>>()) };
            // Dropping the sender releases the gate, including during unwinding. The timeout
            // also bounds cleanup if a failing CUDA operation synchronizes before unwinding.
            let _ = receiver.recv_timeout(std::time::Duration::from_secs(10));
        }
        let data = Box::into_raw(Box::new(receiver));
        // SAFETY: The stream is live; the callback owns data on successful registration.
        unsafe {
            stream::launch_host_function(stream.cu_stream(), wait, data.cast()).map_err(
                |error| {
                    drop(Box::from_raw(data));
                    vortex_err!("Failed to block test stream: {error}")
                },
            )?;
        }
        Ok(release)
    }

    fn assert_source_retained(pool: &PinnedByteBufferPool) -> VortexResult<()> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        // Give an incorrectly unfenced second transfer time to finish; an immediate query
        // could pass just because that stream has not progressed yet.
        while std::time::Instant::now() < deadline {
            pool.reclaim_completed()?;
            assert_eq!(
                pool.inflight.lock().len(),
                1,
                "source reclaimed before first DMA"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }

    fn assert_device_bytes(device: CudaSlice<u8>, byte: u8) -> VortexResult<()> {
        let host = CudaDeviceBuffer::new(device)?.copy_to_host_sync(Alignment::of::<u8>())?;
        assert!(host.as_ref().iter().all(|value| *value == byte));
        Ok(())
    }

    #[crate::test]
    fn pending_bucket_source_resubmission() -> VortexResult<()> {
        let (pool, stream, other) = setup_resubmission()?;
        let len = 1024 * 1024;
        let mut pinned = pool.get(len)?;
        pinned.as_mut_slice().fill(0x5A);
        let mut first = stream.device_alloc::<u8>(len)?;
        let mut second = other.device_alloc::<u8>(len)?;
        pool.ctx.synchronize().map_err(|e| vortex_err!("{e}"))?;
        // Declare the gate last so unwinding releases it before CUDA allocations are dropped.
        let gate = block_stream(&stream)?;
        submit_to_bucket(pinned, &stream, &mut first)?;
        let pinned = pool.get(len)?;
        pinned.copy_to_device(&other, 0..len, &mut second.slice_mut(..))?;
        assert_source_retained(&pool)?;
        drop(gate);
        other.synchronize().map_err(|e| vortex_err!("{e}"))?;
        pool.reclaim_completed()?;
        assert!(pool.inflight.lock().is_empty());
        pool.get(len)?.as_mut_slice().fill(0xA5);
        assert_device_bytes(first, 0x5A)?;
        assert_device_bytes(second, 0x5A)
    }

    #[crate::test]
    fn pending_bucket_source_completion_failure() -> VortexResult<()> {
        let (pool, stream, other) = setup_resubmission()?;
        let len = 1024 * 1024;
        let mut pinned = pool.get(len)?;
        pinned.as_mut_slice().fill(0x5A);
        let allocation = pinned.as_mut_slice().as_ptr();
        let mut first = stream.device_alloc::<u8>(len)?;
        let mut second = other.device_alloc::<u8>(len)?;
        pool.ctx.synchronize().map_err(|e| vortex_err!("{e}"))?;
        let gate = block_stream(&stream)?;
        submit_to_bucket(pinned, &stream, &mut first)?;
        let pinned = pool.get(len)?;
        // Inject failure at the completion boundary without damaging the context. Recovery
        // on the idle stream must preserve the old fence for the still-pending first DMA.
        let error = pinned
            .retain_after_transfer(
                &other,
                Err(DriverError(cudaError_enum::CUDA_ERROR_INVALID_VALUE)),
            )
            .expect_err("failed completion must be returned");
        assert!(error.to_string().contains("H2D transfer fence failed"));
        assert!(pool.inflight.lock().is_empty());
        let returned = pool.get(len)?;
        let owner = returned.inner.as_ref().unwrap();
        assert_eq!(owner.ptr.cast_const(), allocation);
        assert!(!owner.event.is_complete(), "old DMA fence was lost");
        returned.copy_to_device(&other, 0..len, &mut second.slice_mut(..))?;
        assert_source_retained(&pool)?;
        drop(gate);
        other.synchronize().map_err(|e| vortex_err!("{e}"))?;
        pool.reclaim_completed()?;
        assert!(pool.inflight.lock().is_empty());
        pool.get(len)?.as_mut_slice().fill(0xA5);
        assert_device_bytes(first, 0x5A)?;
        assert_device_bytes(second, 0x5A)
    }

    #[crate::test]
    fn failed_fence_waits_before_reuse() -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let mut pinned = pool.get(1024 * 1024)?;
        pinned.as_mut_slice().fill(0x3C);
        let mut destination = stream.device_alloc::<u8>(1024 * 1024)?;
        let owner = pinned.inner.as_mut().unwrap();
        // SAFETY: The source is initialized above and retained by pinned.
        // retain_after_transfer synchronizes the stream or leaks the allocation on failure.
        let source = unsafe { std::slice::from_raw_parts(owner.ptr, owner.logical_len) };
        // SAFETY: As above.
        let completion = unsafe { stream.memcpy_htod_async(source, &mut destination) };
        if completion.is_err() {
            return pinned.retain_after_transfer(&stream, completion);
        }
        let result = pinned.retain_after_transfer(
            &stream,
            Err(DriverError(cudaError_enum::CUDA_ERROR_INVALID_VALUE)),
        );
        assert!(result.is_err());
        assert!(pool.inflight.lock().is_empty());
        let mut reused = pool.get(1024 * 1024)?;
        reused.as_mut_slice().fill(0xC3);
        let host = CudaDeviceBuffer::new(destination)?.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), vec![0x3C; 1024 * 1024]);
        Ok(())
    }

    #[crate::test]
    fn rejects_transfer_between_contexts() -> VortexResult<()> {
        let (pool, _) = setup()?;
        let context = CudaContext::new_non_primary(0, 0)
            .map_err(|e| vortex_err!("Failed to create context: {e}"))?;
        let stream = VortexCudaStream(
            context
                .new_stream()
                .map_err(|e| vortex_err!("Failed to create stream: {e}"))?,
            None,
        );
        let mut pinned = pool.get(1024)?;
        pinned.as_mut_slice().fill(0xFF);
        assert!(pinned.transfer_to_device(&stream).is_err());
        assert!(pool.inflight.lock().is_empty());
        pool.get(1024)?;
        Ok(())
    }

    #[crate::test]
    fn copy_to_device_pool_drop_waits_for_source() -> VortexResult<()> {
        let (pool, stream) = setup()?;
        let len = 1024 * 1024;
        let mut pinned = pool.get(len)?;
        pinned.as_mut_slice().fill(0xEF);
        let mut destination = stream.device_alloc::<u8>(len - 16)?;
        pinned.copy_to_device(&stream, 16..len, &mut destination.slice_mut(..))?;

        // Dropping the last pool owner must not free the source while DMA still reads it.
        drop(pool);
        let host = CudaDeviceBuffer::new(destination)?.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(host.as_ref(), vec![0xEF; len - 16].as_slice());
        Ok(())
    }

    #[rstest]
    #[crate::test]
    fn drop_returns_buffer_to_pool(#[values(false, true)] try_get: bool) -> VortexResult<()> {
        let (pool, _stream) = setup()?;
        assert!(pool.try_get(512)?.is_none());
        assert_eq!(pool.stats().allocs, 0);
        assert_eq!(pool.stats().misses, 0);

        let allocation = {
            let mut pinned = pool.get(512)?;
            pinned.as_mut_slice().fill(0);
            pinned.as_mut_slice().as_ptr()
        };

        let stats = pool.stats();
        assert_eq!(stats.puts, 1);
        assert_eq!(stats.allocs, 1);
        assert_eq!(stats.misses, 1);

        // A shorter request in the same size class reuses storage and updates the logical length.
        let mut reused = if try_get {
            pool.try_get(300)?
                .vortex_expect("expected cached pinned buffer")
        } else {
            pool.get(300)?
        };
        assert_eq!(reused.as_mut_slice().len(), 300);
        assert_eq!(reused.as_mut_slice().as_ptr(), allocation);
        let stats = pool.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.allocs, 1);
        assert_eq!(stats.misses, 1);

        Ok(())
    }
}
