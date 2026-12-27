// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::expect_used)]

use std::env;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use vortex::error::VortexExpect;
use vortex::error::vortex_panic;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda_driver::CudaEvent;
use vortex_cuda_driver::sys::CUevent_flags;

use crate::timed_launch_strategy::TimedLaunchStrategy;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Clock {
    Historical,
    DeviceSpan,
    WallSync,
}

impl Clock {
    pub(crate) fn from_env() -> Self {
        match env::var("VORTEX_CUDA_BENCH_CLOCK").as_deref() {
            Err(env::VarError::NotPresent) | Ok("historical") => Self::Historical,
            Ok("device_span") => Self::DeviceSpan,
            Ok("wall_sync") => Self::WallSync,
            _ => vortex_panic!(
                "VORTEX_CUDA_BENCH_CLOCK must be historical, device_span or wall_sync"
            ),
        }
    }

    pub(crate) fn group(self, base: &str) -> String {
        match self {
            Self::Historical => base.to_owned(),
            Self::DeviceSpan => format!("{base}/device_span"),
            Self::WallSync => format!("{base}/wall_sync"),
        }
    }
}

pub(crate) enum OperationTimer {
    KernelSum(Arc<AtomicU64>),
    DeviceSpan(CudaEvent, CudaEvent),
    WallSync,
}

impl OperationTimer {
    pub(crate) fn new(clock: Clock, ctx: CudaExecutionCtx) -> (Self, CudaExecutionCtx) {
        match clock {
            Clock::Historical => {
                let strategy = TimedLaunchStrategy::default();
                (
                    Self::KernelSum(strategy.timer()),
                    ctx.with_launch_strategy(Arc::new(strategy)),
                )
            }
            Clock::DeviceSpan => {
                let event = || {
                    ctx.stream()
                        .context()
                        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
                        .expect("create stream timing event")
                };
                (Self::DeviceSpan(event(), event()), ctx)
            }
            Clock::WallSync => (Self::WallSync, ctx),
        }
    }

    /// Keep the result alive through completion. Do not install the per-launch synchronizing
    /// strategy for whole-operation clocks: the caller's normal stream scheduling is being timed.
    pub(crate) fn measure<T>(
        &self,
        ctx: &mut CudaExecutionCtx,
        op: impl FnOnce(&mut CudaExecutionCtx) -> T,
    ) -> (Duration, T) {
        match self {
            Self::KernelSum(timer) => {
                let out = op(ctx);
                (Duration::from_nanos(timer.swap(0, Ordering::Relaxed)), out)
            }
            Self::DeviceSpan(start, end) => {
                ctx.synchronize_stream()
                    .vortex_expect("drain setup before device timing");
                start.record(ctx.stream()).expect("record operation start");
                let out = op(ctx);
                end.record(ctx.stream()).expect("record operation end");
                let ms = start.elapsed_ms(end).expect("time completed operation");
                (Duration::from_secs_f32(ms / 1000.0), out)
            }
            Self::WallSync => {
                ctx.synchronize_stream()
                    .vortex_expect("drain setup before wall timing");
                let start = Instant::now();
                let out = op(ctx);
                ctx.synchronize_stream()
                    .vortex_expect("wait for operation output");
                (start.elapsed(), out)
            }
        }
    }
}
