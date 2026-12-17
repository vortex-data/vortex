// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Loaded device code.

use std::ffi::CString;
use std::sync::Arc;

use crate::DriverError;
use crate::context::CudaContext;
use crate::error::log_error;
use crate::sys;
use crate::sys::CUresult;

/// A loaded cubin, fatbin or PTX module, unloaded when the last function is dropped.
pub struct CudaModule {
    module: sys::CUmodule,
    context: Arc<CudaContext>,
}

// SAFETY: Module handles are usable from any thread.
unsafe impl Send for CudaModule {}
// SAFETY: As above.
unsafe impl Sync for CudaModule {}

impl std::fmt::Debug for CudaModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaModule")
            .field("module", &self.module)
            .finish()
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if let Err(error) = self.context.bind_to_thread() {
            log_error("binding context to unload module", error);
        }
        // SAFETY: Unloaded once, after every function referencing it was dropped.
        if let Err(error) = unsafe { sys::cuModuleUnload(self.module) }.result() {
            log_error("unloading CUDA module", error);
        }
    }
}

impl CudaModule {
    /// # Safety
    ///
    /// As for [`CudaContext::load_module`].
    pub(crate) unsafe fn load(
        context: &Arc<CudaContext>,
        image: &[u8],
    ) -> Result<Arc<Self>, DriverError> {
        context.bind_to_thread()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: The caller passes a complete image, which bounds what the driver reads.
        unsafe { sys::cuModuleLoadData(&raw mut module, image.as_ptr().cast()) }.result()?;
        Ok(Arc::new(Self {
            module,
            context: Arc::clone(context),
        }))
    }

    /// The kernel named `name`.
    pub fn load_function(self: &Arc<Self>, name: &str) -> Result<CudaFunction, DriverError> {
        let name =
            CString::new(name).map_err(|_| DriverError(CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.context.bind_to_thread()?;
        let mut function = std::ptr::null_mut();
        // SAFETY: The module is loaded; the driver writes the function handle.
        unsafe { sys::cuModuleGetFunction(&raw mut function, self.module, name.as_ptr()) }
            .result()?;
        Ok(CudaFunction {
            function,
            _module: Arc::clone(self),
        })
    }
}

/// A kernel in a loaded module, which it keeps loaded.
#[derive(Clone)]
pub struct CudaFunction {
    function: sys::CUfunction,
    _module: Arc<CudaModule>,
}

// SAFETY: Function handles are usable from any thread.
unsafe impl Send for CudaFunction {}
// SAFETY: As above.
unsafe impl Sync for CudaFunction {}

impl std::fmt::Debug for CudaFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaFunction")
            .field("function", &self.function)
            .finish()
    }
}

impl CudaFunction {
    /// Number of registers allocated per thread.
    pub fn num_regs(&self) -> Result<i32, DriverError> {
        self.attribute(4)
    }

    /// Static shared memory per block, in bytes.
    pub fn shared_size_bytes(&self) -> Result<i32, DriverError> {
        self.attribute(1)
    }

    /// Local memory per thread, in bytes.
    pub fn local_size_bytes(&self) -> Result<i32, DriverError> {
        self.attribute(3)
    }

    fn attribute(&self, attribute: i32) -> Result<i32, DriverError> {
        self._module.context.bind_to_thread()?;
        let mut value = 0;
        // SAFETY: The module owns the function and the driver writes the attribute value.
        unsafe { sys::cuFuncGetAttribute(&raw mut value, attribute, self.function) }.result()?;
        Ok(value)
    }

    /// The raw function handle.
    pub fn cu_function(&self) -> sys::CUfunction {
        self.function
    }

    /// The maximum number of blocks of `block_size` threads, each using
    /// `dynamic_shared_mem_bytes` of dynamic shared memory, that can be
    /// resident on one multiprocessor at the same time.
    pub fn max_active_blocks_per_multiprocessor(
        &self,
        block_size: u32,
        dynamic_shared_mem_bytes: u32,
    ) -> Result<u32, DriverError> {
        let block_size = i32::try_from(block_size)
            .map_err(|_| DriverError(CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self._module.context.bind_to_thread()?;
        let mut num_blocks = 0;
        // SAFETY: The function is loaded; the driver writes the block count.
        unsafe {
            sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &raw mut num_blocks,
                self.function,
                block_size,
                dynamic_shared_mem_bytes as usize,
            )
        }
        .result()?;
        Ok(num_blocks.unsigned_abs())
    }
}
