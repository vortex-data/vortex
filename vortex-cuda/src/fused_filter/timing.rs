// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! GPU kernel timing for the narrow carrier benchmark.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use vortex::error::VortexResult;
use vortex_cuda_driver::sys::CUevent_flags;

use crate::CudaKernelEvents;

#[derive(Debug)]
/// Accumulate GPU execution time for launches matching the benchmark row count.
pub struct KernelTimer(pub Arc<AtomicU64>, pub usize);
impl crate::LaunchStrategy for KernelTimer {
    fn event_flags(&self) -> Option<CUevent_flags> {
        Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC)
    }
    fn on_complete(&self, events: &CudaKernelEvents, len: usize) -> VortexResult<()> {
        if len == self.1 {
            self.0.fetch_add(
                u64::try_from(events.duration()?.as_nanos())?,
                Ordering::Relaxed,
            );
        }
        Ok(())
    }
}
