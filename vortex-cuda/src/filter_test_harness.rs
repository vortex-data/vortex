// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reference filter backed by CUB DeviceSelect::Flagged.

use std::any::TypeId;
use std::ffi::c_void;

use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cub::filter::CubFilterable;
use vortex_cub::filter::cudaStream_t;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::SyncOnDrop;

use crate::CudaExecutionCtx;

/// A fixed-width device payload supported by packed-mask filtering.
pub trait FilterElement: DeviceRepr + CubFilterable {}

impl<T: DeviceRepr + CubFilterable> FilterElement for T {}

/// The temporary storage requirements for filtering `len` input records of a given type.
pub struct FilterPlan {
    len: i64,
    ty: TypeId,
    temp_bytes: usize,
}

/// Temporary device storage, including the selected-count scalar required by CUB.
pub struct FilterScratch {
    temp: CudaSlice<u8>,
    count: CudaSlice<i64>,
}

impl FilterPlan {
    /// Queries temporary storage requirements without allocating device memory.
    pub fn new<T: FilterElement>(len: usize) -> VortexResult<Self> {
        let len = i64::try_from(len)?;
        let temp_bytes =
            T::get_temp_size(len).map_err(|e| vortex_err!("CUB filter_temp_size failed: {e}"))?;
        Ok(Self {
            len,
            ty: TypeId::of::<T>(),
            temp_bytes,
        })
    }

    /// Allocates reusable temporary storage for this filter.
    pub fn allocate(&self, ctx: &CudaExecutionCtx) -> VortexResult<FilterScratch> {
        Ok(FilterScratch {
            temp: ctx.device_alloc(self.temp_bytes.max(1))?,
            count: ctx.device_alloc(1)?,
        })
    }

    /// Copies selected records to the start of `output`, retaining input order.
    ///
    /// # Safety
    ///
    /// `output` must have room for the popcount of the device mask window. All buffers must
    /// be distinct and belong to `ctx`'s CUDA context. Any access not tracked by the driver
    /// must be ordered with respect to the enqueued work.
    pub unsafe fn enqueue<T: FilterElement>(
        &self,
        ctx: &mut CudaExecutionCtx,
        input: CudaView<'_, T>,
        mask: CudaView<'_, u8>,
        bit_offset: usize,
        output: &mut CudaSlice<T>,
        scratch: &mut FilterScratch,
    ) -> VortexResult<()> {
        vortex_ensure!(
            self.ty == TypeId::of::<T>(),
            "CUB filter payload type does not match the plan"
        );
        vortex_ensure_eq!(self.len, i64::try_from(input.len())?);
        vortex_ensure!(
            bit_offset
                .checked_add(input.len())
                .is_some_and(|end| end.div_ceil(8) <= mask.len()),
            "CUB filter mask is too short"
        );
        vortex_ensure!(
            scratch.temp.len() >= self.temp_bytes,
            "CUB filter scratch is too small"
        );
        if input.is_empty() {
            return Ok(());
        }
        let len = output.len();
        let stream = ctx.stream();
        let (src, read) = input.device_ptr(stream).map_err(VortexError::external)?;
        let (flags, read_flags) = mask.device_ptr(stream).map_err(VortexError::external)?;
        let (dst, write) = output
            .device_ptr_mut(stream)
            .map_err(VortexError::external)?;
        let alignment = size_of::<T>().min(16) as u64;
        vortex_ensure!(
            src.is_multiple_of(alignment) && dst.is_multiple_of(alignment),
            "CUB filter requires {alignment}-byte payload alignment"
        );
        let (temp, temp_guard) = scratch
            .temp
            .device_ptr_mut(stream)
            .map_err(VortexError::external)?;
        let (count, count_guard) = scratch
            .count
            .device_ptr_mut(stream)
            .map_err(VortexError::external)?;
        let launch = ctx.launch_external(len, || {
            // SAFETY: Allocation sizes and mask range were checked above. The caller guarantees
            // output capacity and residency; all five guards span the complete stream launch.
            unsafe {
                T::filter_bitmask(
                    temp as *mut c_void,
                    self.temp_bytes,
                    src as *const T,
                    flags as *const u8,
                    bit_offset as u64,
                    dst as *mut T,
                    count as *mut i64,
                    self.len,
                    stream.cu_stream() as cudaStream_t,
                )
            }
            .map_err(|e| vortex_err!("CUB filter_bitmask failed: {e}"))
        });
        let completion = SyncOnDrop::finish_all([read, read_flags, write, temp_guard, count_guard])
            .map_err(VortexError::external);
        launch.inspect_err(|_| {
            if let Err(error) = &completion {
                tracing::error!(%error, "Failed to track filter buffers after launch failure");
            }
        })?;
        completion
    }
}
