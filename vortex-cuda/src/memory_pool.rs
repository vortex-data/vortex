// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Borrowed host pools and allocation-lifetime accounting.

use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;

use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda_driver::sys;

use crate::DeviceAllocationFailure;

/// A host-owned CUDA pool, optionally charging each allocation to the host's memory ledger.
///
/// # Safety
/// The pool must belong to the session device/context and remain valid until the last reference
/// and all stream-ordered frees complete. Implementations must not unwind across foreign callbacks.
pub unsafe trait CudaMemoryPool: Debug + Send + Sync {
    /// CUDA driver pool handle (interoperable with `cudaMemPool_t`).
    fn handle(&self) -> sys::CUmemoryPool;

    /// Allocate from this pool and optionally charge the host ledger. The charge is released
    /// after the stream-ordered free is enqueued. Errors must leave the ledger unchanged.
    ///
    /// # Safety
    /// `stream` must be live and belong to this pool's device/context.
    unsafe fn allocate(
        &self,
        bytes: usize,
        stream: sys::CUstream,
    ) -> VortexResult<(sys::CUdeviceptr, Option<Box<dyn Any + Send + Sync>>)> {
        // SAFETY: The caller and this trait's contract guarantee valid pool/stream handles.
        let ptr =
            unsafe { vortex_cuda_driver::mem_pool::alloc_async(self.handle(), bytes, stream) }
                .map_err(|e| {
                    vortex_err!(External: DeviceAllocationFailure::new(e)).with_context(format!(
                        "Failed to allocate host-pool device memory ({bytes} bytes)"
                    ))
                })?;
        Ok((ptr, None))
    }

    /// Enqueue a free through the same host allocator. On error the caller retains the
    /// pointer, charge, stream and pool; implementations must leave accounting unchanged.
    ///
    /// # Safety
    /// The pointer/bytes/charge must be a live allocation returned by this pool and all
    /// consumers must be ordered before `stream`.
    unsafe fn deallocate(
        &self,
        ptr: sys::CUdeviceptr,
        _bytes: usize,
        stream: sys::CUstream,
        _charge: Option<&(dyn Any + Send + Sync)>,
    ) -> VortexResult<()> {
        unsafe { vortex_cuda_driver::memory::free_async(ptr, stream) }
            .map_err(|e| vortex_err!("host-pool free: {e}"))
    }
}

/// Session-owned async pool used when engine allocation sharing is disabled.
#[derive(Debug)]
pub(crate) struct PrivateMemoryPool {
    handle: sys::CUmemoryPool,
    context: Arc<vortex_cuda_driver::CudaContext>,
}
// SAFETY: The context and every allocation retain the pool through queued frees.
unsafe impl Send for PrivateMemoryPool {}
unsafe impl Sync for PrivateMemoryPool {}
unsafe impl CudaMemoryPool for PrivateMemoryPool {
    fn handle(&self) -> sys::CUmemoryPool {
        self.handle
    }
}
impl PrivateMemoryPool {
    pub(crate) fn new(context: Arc<vortex_cuda_driver::CudaContext>) -> VortexResult<Self> {
        context
            .bind_to_thread()
            .map_err(|e| vortex_err!("private pool context: {e}"))?;
        // SAFETY: CUDA defines zero for all reserved fields and no export handle types.
        let handle = unsafe { vortex_cuda_driver::mem_pool::create(context.cu_device()) }
            .map_err(|e| vortex_err!("private pool create: {e}"))?;
        let pool = Self { handle, context };
        let mut threshold = u64::MAX;
        unsafe {
            vortex_cuda_driver::mem_pool::set_attribute(
                handle,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                std::ptr::from_mut(&mut threshold).cast(),
            )
        }
        .map_err(|e| vortex_err!("private pool threshold: {e}"))?;
        Ok(pool)
    }
}
impl Drop for PrivateMemoryPool {
    fn drop(&mut self) {
        if let Err(error) = self
            .context
            .bind_to_thread()
            .and_then(|()| unsafe { vortex_cuda_driver::mem_pool::destroy(self.handle) })
        {
            tracing::error!(%error, "private pool destruction failed");
        }
    }
}
