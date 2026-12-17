// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA stream utility functions.

use std::fmt::Debug;
use std::mem::size_of;
use std::mem::size_of_val;
use std::ops::Deref;
use std::sync::Arc;

use async_channel::Receiver;
use async_channel::Sender;
use tracing::warn;
use vortex::array::buffer::BufferHandle;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaStream;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::SyncOnDrop;
use vortex_cuda_driver::ValidAsZeroBits;
use vortex_cuda_driver::stream;
use vortex_cuda_driver::sys::CUresult;
use vortex_cuda_driver::sys::CUstream;

use crate::CudaDeviceBuffer;
use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;

// cuDF imports Arrow validity masks into padded buffers and kernels may read through that
// padded extent. Keep copied device buffers padded and zero-tailed so Arrow validity exports
// can safely reuse matching bitmaps without repacking.

#[derive(Clone)]
pub struct VortexCudaStream(
    pub(crate) Arc<CudaStream>,
    pub(crate) Option<Arc<dyn crate::CudaMemoryPool>>,
);

impl Deref for VortexCudaStream {
    type Target = Arc<CudaStream>;

    fn deref(&self) -> &Arc<CudaStream> {
        &self.0
    }
}

impl VortexCudaStream {
    /// Allocates a typed buffer on the GPU.
    ///
    /// Note: Allocation is async in case the CUDA driver supports this.
    ///
    /// The condition for alloc to be async is support for memory pools:
    /// `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`.
    ///
    /// Any kernel submitted to the stream after alloc can safely use the
    /// memory, as operations on the stream are ordered sequentially.
    pub(crate) fn device_alloc<T: DeviceRepr + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> VortexResult<CudaSlice<T>> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            crate::DeviceAllocationFailure::wrap(vortex_err!("device allocation size overflow"))
        })?;
        let Some(pool) = self.1.as_ref().filter(|_| bytes != 0) else {
            // SAFETY: Producers initialize memory before handing it to consumers.
            return unsafe { self.alloc::<T>(len) }.map_err(|e| {
                vortex_err!(External: crate::DeviceAllocationFailure::new(e))
                    .with_context(format!("device allocation ({bytes} bytes)"))
            });
        };
        self.context()
            .bind_to_thread()
            .map_err(VortexError::external)?;
        // SAFETY: This pool is attached to the stream by its session. Both retain the context.
        let (ptr, charge) = unsafe { pool.allocate(bytes, self.cu_stream()) }
            .map_err(crate::DeviceAllocationFailure::wrap)?;
        let pool = Arc::clone(pool);
        // SAFETY: The allocator returned this byte extent and its matching release operation.
        Ok(unsafe {
            CudaSlice::from_external(ptr, len, Arc::clone(&self.0), move |stream| {
                if let Err(error) =
                    pool.deallocate(ptr, bytes, stream.cu_stream(), charge.as_deref())
                {
                    tracing::error!(%error, "pool deallocation failed; retaining allocation owner");
                    let _retained = std::mem::ManuallyDrop::new((pool, charge, Arc::clone(stream)));
                }
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn new(
        stream: Arc<CudaStream>,
        pool: Option<Arc<dyn crate::CudaMemoryPool>>,
    ) -> Self {
        Self(stream, pool)
    }

    /// Allocates zeroed memory in the session's pool.
    pub fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> VortexResult<CudaSlice<T>> {
        let mut allocation = self.device_alloc::<T>(len)?;
        self.memset_zeros(&mut allocation)
            .map_err(VortexError::external)?;
        Ok(allocation)
    }

    /// Uploads host values to the session's pool. The source can be reused on return.
    pub fn clone_htod<T: DeviceRepr + Send + Sync + 'static>(
        &self,
        data: &[T],
    ) -> VortexResult<CudaSlice<T>> {
        let mut allocation = self.device_alloc::<T>(data.len())?;
        self.memcpy_htod_borrowed(data, &mut allocation)
            .map_err(VortexError::external)?;
        Ok(allocation)
    }

    /// Copies device values into an allocation owned by the session pool.
    pub fn clone_dtod<T: DeviceRepr + Send + Sync + 'static, Source: DevicePtr<T>>(
        &self,
        source: &Source,
    ) -> VortexResult<CudaSlice<T>> {
        let mut allocation = self.device_alloc::<T>(source.len())?;
        self.memcpy_dtod(source, &mut allocation)
            .map_err(VortexError::external)?;
        Ok(allocation)
    }

    /// Allocate buffers and initialize them through an external reader, waiting for completion.
    ///
    /// # Safety
    /// The callback must initialize every byte on success, queue all writes on this stream,
    /// keep its sources live through completion, and never unwind or retain pointers for reuse.
    pub unsafe fn read_device_buffers(
        &self,
        buffers: Vec<(usize, Arc<dyn Send + Sync>)>,
        read: impl FnOnce(&[u64]) -> VortexResult<()>,
    ) -> VortexResult<Vec<BufferHandle>> {
        let (handles, result) = self.submit_device_read(buffers, read)?;
        if let Err(error) = self.synchronize() {
            // An unconfirmed drain cannot safely return the destinations to the host pool.
            let _retained = std::mem::ManuallyDrop::new(handles);
            return Err(VortexError::external(error).with_context("device reader drain"));
        }
        result?;
        Ok(handles)
    }

    /// Initialize device buffers without blocking the submitting thread.
    ///
    /// # Safety
    /// On success the callback must submit writes for every byte on this stream. On any
    /// return, all submissions must be complete, and `keepalive` must own the sources until
    /// their pending writes finish. The callback must never unwind or retain the pointers.
    pub unsafe fn read_device_buffers_async(
        &self,
        buffers: Vec<(usize, Arc<dyn Send + Sync>)>,
        keepalive: impl Send + 'static,
        read: impl FnOnce(&[u64]) -> VortexResult<()>,
    ) -> VortexResult<Vec<BufferHandle>> {
        let (handles, result) = self.submit_device_read(buffers, read)?;
        // A failing callback can have submitted a prefix. Retire its owners on all paths.
        drop(crate::completion::Completion::record(
            Arc::clone(&self.0),
            (handles.clone(), keepalive),
        )?);
        result?;
        Ok(handles)
    }

    // Return all owners even on a callback error: the caller must retire any submitted prefix.
    fn submit_device_read(
        &self,
        buffers: Vec<(usize, Arc<dyn Send + Sync>)>,
        read: impl FnOnce(&[u64]) -> VortexResult<()>,
    ) -> VortexResult<(Vec<BufferHandle>, VortexResult<()>)> {
        let mut allocations = buffers
            .into_iter()
            .map(|(len, owner)| Ok((self.device_alloc::<u8>(len)?, owner)))
            .collect::<VortexResult<Vec<_>>>()?;
        let (pointers, guards): (Vec<_>, Vec<_>) = allocations
            .iter_mut()
            .map(|(allocation, _)| allocation.device_ptr_mut(self))
            .collect::<Result<Vec<_>, _>>()
            .map_err(VortexError::external)?
            .into_iter()
            .unzip();
        let callback = read(&pointers);
        let recorded = SyncOnDrop::finish_all(guards).map_err(VortexError::external);
        let handles: Vec<_> = allocations
            .into_iter()
            .map(|(allocation, owner)| {
                BufferHandle::new_device(Arc::new(
                    CudaDeviceBuffer::from_allocation(allocation).with_owner(owner),
                ))
            })
            .collect();
        Ok((
            handles,
            match callback {
                Ok(()) => recorded,
                Err(error) => Err(error),
            },
        ))
    }

    /// Allocates bitmap bytes with cuDF-sized padding, zeroing only the tail.
    ///
    /// The producer must initialize `byte_count` bytes on this stream and leave the padding untouched.
    pub(crate) fn device_alloc_bitmap(&self, byte_count: usize) -> VortexResult<CudaSlice<u8>> {
        let allocation_len = padded_device_allocation_len::<u8>(byte_count)?;
        let mut buffer = self.device_alloc::<u8>(allocation_len)?;
        zero_padding(self, &mut buffer, byte_count)?;
        Ok(buffer)
    }

    /// Copies host data to the device.
    ///
    /// Callers can reuse or free `data` on return: non-empty uploads wait for the payload copy
    /// (and any preceding work on this stream) to finish before returning, while tail-padding
    /// zeroing enqueued afterward on this stream may still be in flight.
    ///
    /// The returned [`BufferHandle`] keeps the source byte length, while its
    /// CUDA allocation may include zeroed tail padding for consumers such as cuDF
    /// that read validity masks through padded extents.
    /// Other streams must track reads of raw addresses from `cuda_device_address`.
    pub(crate) fn copy_to_device<T>(&self, data: &[T]) -> VortexResult<BufferHandle>
    where
        T: DeviceRepr + ValidAsZeroBits + Debug + Send + Sync + 'static,
    {
        let byte_count = size_of_val(data);
        let allocation_len = padded_device_allocation_len::<T>(byte_count)?;
        let mut cuda_slice: CudaSlice<T> = self.device_alloc(allocation_len)?;

        let mut values = cuda_slice.slice_mut(..data.len());
        self.memcpy_htod_borrowed(data, &mut values)
            .map_err(|e| vortex_err!("Failed to schedule H2D copy: {}", e))?;

        zero_padding(self, &mut cuda_slice, data.len())?;

        // `zero_padding` zeroed all allocation bytes after `byte_count`.
        let cuda_buf = CudaDeviceBuffer::new_with_zeroed_tail(cuda_slice, byte_count)?;
        Ok(BufferHandle::new_device(Arc::new(cuda_buf)).slice(0..byte_count))
    }
}

/// Returns the typed CUDA allocation length for `byte_count`.
///
/// The backing allocation is padded for consumers such as cuDF that read validity masks
/// through padded extents. The returned length is in `T` elements.
fn padded_device_allocation_len<T>(byte_count: usize) -> VortexResult<usize> {
    let element_size = size_of::<T>();
    vortex_ensure!(
        element_size != 0,
        "cannot copy zero-sized values to CUDA device"
    );
    let min_allocation_bytes = byte_count.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
    Ok(min_allocation_bytes.div_ceil(element_size))
}

/// Zeroes the allocation tail after `initialized_count` elements.
///
/// Copies or kernels must initialize the preceding elements on the same stream.
/// cuDF reads bitmaps in whole mask words, which can extend past the final logical byte.
/// Allocations include tail padding for those reads; this zeroes that padding.
pub(crate) fn zero_padding<T: DeviceRepr + ValidAsZeroBits>(
    stream: &VortexCudaStream,
    cuda_slice: &mut CudaSlice<T>,
    initialized_count: usize,
) -> VortexResult<()> {
    if initialized_count >= cuda_slice.len() {
        return Ok(());
    }

    let mut padding = cuda_slice.slice_mut(initialized_count..);
    stream
        .memset_zeros(&mut padding)
        .map_err(|e| vortex_err!("Failed to zero device buffer padding: {}", e))
}

/// Registers a callback and asynchronously waits for its completion.
///
/// This function can be used to asynchronously wait for events previously
/// submitted to the stream to complete, e.g. async buffer allocations.
///
/// Note: This is not equivalent to calling sync on a stream but only awaits
/// the registered callback to complete.
///
/// # Arguments
///
/// * `stream` - The CUDA stream to wait on
///
/// # Errors
///
/// Returns an error if registering the stream callback fails, if the preceding work failed on
/// the device, or if the callback channel closes unexpectedly.
pub(crate) async fn await_stream_callback(stream: &CudaStream) -> VortexResult<()> {
    let rx = register_stream_callback(stream)?;

    let status = rx
        .recv()
        .await
        .map_err(|e| vortex_err!("CUDA stream callback channel closed unexpectedly: {}", e))?;
    status
        .result()
        .map_err(|e| vortex_err!("CUDA stream work failed: {}", e))
}

/// Registers a callback on the stream.
///
/// The driver runs the callback exactly once, even after a device error, so the receiver always
/// gets the status of the preceding work and the sender is always freed.
///
/// # Returns
///
/// An async receiver that receives the status of all preceding work on the stream once it
/// completes.
///
/// # Errors
///
/// Returns an error if registering the callback fails.
fn register_stream_callback(stream: &CudaStream) -> VortexResult<Receiver<CUresult>> {
    // Bind before handing the sender to raw ownership, which a failed bind would leak.
    stream
        .context()
        .bind_to_thread()
        .map_err(|e| vortex_err!("Failed to bind CUDA context: {}", e))?;

    let (tx, rx) = async_channel::bounded::<CUresult>(1);
    let tx_ptr = Box::into_raw(Box::new(tx));

    /// Called from CUDA driver thread when all preceding work on the stream completes or fails.
    unsafe extern "C" fn callback(
        _stream: CUstream,
        status: CUresult,
        user_data: *mut std::ffi::c_void,
    ) {
        // SAFETY: The memory of `tx` is manually managed has not been freed
        // before. We have unique ownership and can therefore free it.
        let tx = unsafe { Box::from_raw(user_data as *mut Sender<CUresult>) };

        // The callback sends once into an empty capacity-one channel.
        // NOTE: send can fail if the CudaEvent is dropped by the caller, in which case the receiver
        //  is closed and sends will fail.
        if let Err(_e) = tx.try_send(status) {
            warn!(
                status = status.0,
                error = ?_e,
                "CUDA stream callback receiver unavailable"
            );
        }
    }

    // SAFETY:
    // 1. Valid handle from the borrowed `CudaStream`.
    // 2. Valid function pointer with the the correct signature
    // 3. Valid user data pointer which is consumed exactly once
    unsafe {
        stream::add_callback(
            stream.cu_stream(),
            callback,
            tx_ptr as *mut std::ffi::c_void,
        )
        .map_err(|err| {
            // SAFETY: Registration failed, so the callback will never run.
            // We have unique ownership and can therefore free it.
            drop(Box::from_raw(tx_ptr));
            vortex_err!("Failed to register CUDA stream callback: {}", err)
        })?;
    }

    Ok(rx)
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::sync::LazyLock;

    use vortex::array::Canonical;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::optimizer::ArrayOptimizer;
    use vortex::array::validity::Validity;
    use vortex::error::VortexError;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;

    use super::padded_device_allocation_len;
    use crate::CanonicalCudaExt;
    use crate::CudaBufferExt;
    use crate::CudaSession;
    use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
    use crate::device_buffer::test_support::cuda_backing_allocation;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_padded_device_allocation_len() -> VortexResult<()> {
        assert_eq!(padded_device_allocation_len::<u8>(0)?, 0);
        assert_eq!(
            padded_device_allocation_len::<u8>(1)?,
            CUDF_VALIDITY_BUFFER_PADDING
        );
        assert_eq!(
            padded_device_allocation_len::<u8>(4)?,
            CUDF_VALIDITY_BUFFER_PADDING
        );
        assert_eq!(
            padded_device_allocation_len::<u8>(5)?,
            CUDF_VALIDITY_BUFFER_PADDING
        );
        assert_eq!(
            padded_device_allocation_len::<u32>(1)?,
            CUDF_VALIDITY_BUFFER_PADDING / size_of::<u32>()
        );
        assert_eq!(
            padded_device_allocation_len::<u32>(5)?,
            CUDF_VALIDITY_BUFFER_PADDING / size_of::<u32>()
        );
        Ok(())
    }

    #[crate::test]
    fn test_copy_to_device_reuses_source_and_reads_on_another_stream() -> VortexResult<()> {
        let ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let reader = ctx
            .stream()
            .context()
            .new_stream()
            .map_err(VortexError::external)?;

        // An exact padding multiple leaves the upload as the last device write.
        let expected = [0x5a_u8; CUDF_VALIDITY_BUFFER_PADDING];
        let mut source = expected;
        let handle = ctx.copy_to_device(&source)?;
        source.fill(0);

        reader
            .memcpy_dtoh(&handle.cuda_view::<u8>()?, &mut source)
            .map_err(VortexError::external)?;
        assert_eq!(source, expected);
        Ok(())
    }

    #[crate::test]
    async fn test_copy_to_device_preserves_visible_len_with_padding() -> VortexResult<()> {
        let ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let handle = ctx.stream().copy_to_device(&[0xab_u8])?;

        assert_eq!(handle.len(), 1);
        let host = handle.try_to_host()?.await?;
        assert_eq!(host.as_slice(), &[0xab]);

        let backing = cuda_backing_allocation(&handle)?;
        assert_eq!(backing.len(), CUDF_VALIDITY_BUFFER_PADDING);
        let backing_host = backing.try_to_host()?.await?;
        assert_eq!(backing_host[0], 0xab);
        assert!(backing_host[1..].iter().all(|byte| *byte == 0));

        Ok(())
    }

    #[crate::test]
    async fn test_slice_device_bool_preserves_device_buffer() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let bits = ctx
            .stream()
            .copy_to_device(&[0b1010_1100_u8, 0b0110_1001, 0b1100_0011])?;
        let array = BoolArray::new_handle(bits, 3, 18, Validity::NonNullable).into_array();

        let sliced = array.slice(7..16)?.optimize_ctx(ctx.execution_ctx())?;

        assert_eq!(sliced.len(), 9);
        assert!(sliced.buffer_handles()[0].is_on_device());
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let host = sliced
            .execute::<Canonical>(&mut cpu_ctx)?
            .into_host(&mut cpu_ctx)
            .await?;
        assert_arrays_eq!(
            host.into_array(),
            BoolArray::from_iter([false, true, false, true, true, false, true, true, false]),
            &mut cpu_ctx
        );
        Ok(())
    }
}
