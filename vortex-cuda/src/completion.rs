// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Event-backed completion without CUDA host functions or a caller-runtime worker.

use std::any::Any;
use std::mem::forget;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::mpsc;
use std::thread::ThreadId;
use std::time::Duration;

use futures::channel::oneshot;
use parking_lot::Mutex;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaEvent;
use vortex_cuda_driver::CudaStream;
use vortex_cuda_driver::DriverError;
use vortex_cuda_driver::sys;
use vortex_cuda_driver::sys::CUevent_flags;

/// Own everything a submitted transfer can touch, even before the future's first poll.
pub(crate) struct Completion {
    event: Option<CudaEvent>,
    stream: Arc<CudaStream>,
    keepalive: Option<Box<dyn Any + Send>>,
    retire_on_drop: bool,
}

impl Completion {
    pub(crate) fn record(
        stream: Arc<CudaStream>,
        keepalive: impl Any + Send,
    ) -> VortexResult<Self> {
        let mut completion = Self {
            event: None,
            stream,
            keepalive: Some(Box::new(keepalive)),
            retire_on_drop: true,
        };
        match completion
            .stream
            .record_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))
        {
            Ok(event) => completion.event = Some(event),
            Err(error) => {
                // No fence exists. Rescue inline, before submission hands off to a
                // future or worker; deferred retirement must only touch events.
                let drained = completion.stream.synchronize();
                completion.finish_result(drained)?;
                return Err(vortex_err!("completion event record: {error}"));
            }
        }
        Ok(completion)
    }

    pub(crate) async fn wait(mut self) -> VortexResult<()> {
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|e| vortex_err!("completion context: {e}"))?;
        if self
            .event
            .as_ref()
            .vortex_expect("recorded completion")
            .try_is_complete()
            .map_err(|e| vortex_err!("completion query: {e}"))?
        {
            self.keepalive = None;
            return Ok(());
        }
        let (done, result) = oneshot::channel();
        waiters().submit(Job {
            completion: self,
            done,
        })?;
        result
            .await
            .map_err(|_| vortex_err!("completion worker lost its result"))?
    }

    fn finish(&mut self) -> VortexResult<()> {
        let result = self
            .event
            .as_ref()
            .vortex_expect("recorded completion")
            .synchronize();
        self.finish_result(result)
    }

    #[expect(
        clippy::mem_forget,
        reason = "failed CUDA completion must retain the transfer generation"
    )]
    fn finish_result(&mut self, result: Result<(), DriverError>) -> VortexResult<()> {
        if let Err(error) = result {
            // Completion is unknown: neither the event generation nor transfer storage may
            // re-enter a pool. This includes cancelled futures and failed record/query paths.
            forget(self.event.take());
            forget(self.keepalive.take());
            forget(Arc::clone(&self.stream));
            return Err(vortex_err!("completion wait: {error}"));
        }
        self.keepalive = None;
        Ok(())
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if self.keepalive.is_some() {
            if self.retire_on_drop {
                let completion = Self {
                    event: self.event.take(),
                    stream: Arc::clone(&self.stream),
                    keepalive: self.keepalive.take(),
                    // Failed worker submission falls back to the checked wait, without
                    // recursively submitting during Drop. Normal cancellation never blocks.
                    retire_on_drop: false,
                };
                let (done, result) = oneshot::channel();
                drop(result);
                if let Err(error) = waiters().submit(Job { completion, done }) {
                    tracing::error!(%error, "completion retirement worker failed");
                }
                return;
            }
            if let Err(error) = self.finish() {
                tracing::error!(%error, "retaining incomplete transfer");
            }
        }
    }
}

struct Job {
    completion: Completion,
    done: oneshot::Sender<VortexResult<()>>,
}

#[derive(Default)]
struct Waiters {
    idle: Mutex<Vec<(ThreadId, mpsc::Sender<Job>)>>,
}

fn waiters() -> &'static Arc<Waiters> {
    static WAITERS: OnceLock<Arc<Waiters>> = OnceLock::new();
    WAITERS.get_or_init(|| Arc::new(Waiters::default()))
}

impl Waiters {
    fn submit(self: &Arc<Self>, mut job: Job) -> VortexResult<()> {
        let mut idle = self.idle.lock();
        while let Some((_, sender)) = idle.pop() {
            match sender.send(job) {
                Ok(()) => return Ok(()),
                Err(error) => job = error.0,
            }
        }
        drop(idle);
        let waiters = Arc::clone(self);
        // Only idle workers accept jobs. A later stream can release an earlier stream's host
        // dependency, so pending events must never share a serial completion queue.
        std::thread::Builder::new()
            .name("vortex-cuda-completion".to_owned())
            .spawn(move || waiters.run(job))
            .map(drop)
            .map_err(|e| vortex_err!("completion worker: {e}"))
    }

    fn run(&self, mut job: Job) {
        let id = std::thread::current().id();
        let (sender, receiver) = mpsc::channel();
        loop {
            job.completion.retire_on_drop = false;
            let result = job.completion.finish();
            let healthy = result.is_ok();
            // Release the event/stream before clearing this dedicated worker's context.
            drop(job.completion);
            // SAFETY: This dedicated waiter has no caller context to restore.
            let cleared = unsafe { sys::cuCtxSetCurrent(std::ptr::null_mut()).result() };
            drop(job.done.send(result));
            if !healthy || cleared.is_err() {
                return;
            }
            self.idle.lock().push((id, sender.clone()));
            job = match receiver.recv_timeout(Duration::from_secs(30)) {
                Ok(job) => job,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let mut idle = self.idle.lock();
                    if let Some(index) = idle.iter().position(|(worker, _)| *worker == id) {
                        idle.swap_remove(index);
                        return;
                    }
                    drop(idle);
                    match receiver.recv() {
                        Ok(job) => job,
                        Err(_) => return,
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            };
        }
    }
}
