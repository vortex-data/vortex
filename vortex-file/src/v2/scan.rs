// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Runs a V2 scan of one file on a runtime, for hosts that want a stream of its batches.
//!
//! The scan's workers compute on whichever task polls them and spawn nothing, so this host
//! spawns one task per worker stream and performs the reads they form through [`IoStream`].

use std::future;
use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::SinkExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::channel::mpsc;
use futures::stream;
use futures::stream::BoxStream;
use vortex_array::ArrayRef;
use vortex_error::VortexResult;
use vortex_io::request::IoScheduler;
use vortex_io::runtime::Handle;
use vortex_io::runtime::IoStream;
use vortex_scan::DataSourceScan;
use vortex_scan::PlanScan;
use vortex_scan::ScanStream;
use vortex_scan::prepare::PreparedScan;
use vortex_scan::prepare::ScanBuilder;

/// Batches each worker task may produce ahead of the consumer.
const BATCHES_AHEAD: usize = 2;

type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

/// Runs a scan of one file on `handle` with a fixed number of worker tasks.
#[derive(Clone)]
pub struct ScanRunner {
    handle: Handle,
    parallelism: NonZeroUsize,
    ordered: bool,
}

impl ScanRunner {
    /// A runner spawning `parallelism` worker tasks on `handle`, or one when it is zero. When
    /// `ordered`, the scan is split into that many contiguous pieces, each run by one worker, and
    /// the stream returns their batches in row order; otherwise the workers share the scan's work
    /// and return batches as they are produced.
    pub fn new(handle: Handle, parallelism: usize, ordered: bool) -> Self {
        Self {
            handle,
            parallelism: NonZeroUsize::new(parallelism).unwrap_or(NonZeroUsize::MIN),
            ordered,
        }
    }

    /// Prepares `builder` on the runtime and streams the scan's batches. Preparation errors are
    /// the stream's first item.
    pub fn run(
        self,
        builder: impl Into<ScanBuilder>,
    ) -> BoxStream<'static, VortexResult<ArrayRef>> {
        self.run_mapped(builder, Ok)
    }

    /// Prepares and runs a scan, applying `map_fn` to each batch on the task that produced it.
    ///
    /// Output adapters can perform per-batch work here so it runs beside the scan's other
    /// workers instead of on the task polling the output stream.
    pub fn run_mapped<A: Send + 'static>(
        self,
        builder: impl Into<ScanBuilder>,
        map_fn: impl Fn(ArrayRef) -> VortexResult<A> + Send + Sync + 'static,
    ) -> BoxStream<'static, VortexResult<A>> {
        let builder = builder.into();
        let handle = self.handle.clone();
        stream::once(async move {
            let scan = handle.spawn_cpu(move || builder.prepare()).await?;
            VortexResult::Ok(self.run_prepared(scan, map_fn))
        })
        .try_flatten()
        .boxed()
    }

    /// Runs an already prepared scan, applying `map_fn` on the task that produced each batch.
    pub fn run_prepared<A: Send + 'static>(
        self,
        scan: PreparedScan,
        map_fn: impl Fn(ArrayRef) -> VortexResult<A> + Send + Sync + 'static,
    ) -> BoxStream<'static, VortexResult<A>> {
        match self.try_run_prepared(scan, Arc::new(map_fn)) {
            Ok(stream) => stream,
            Err(error) => stream::once(future::ready(Err(error))).boxed(),
        }
    }

    /// Opens `plan` as one shared work and spawns `parallelism` worker tasks over it, whose
    /// batches are returned as they arrive, after `map_fn`. The streams of an ordered plan are
    /// each in order but not among themselves, so a host that needs order runs one.
    pub fn run_open<A: Send + 'static>(
        self,
        plan: PlanScan,
        scheduler: Arc<IoScheduler>,
        map_fn: impl Fn(ArrayRef) -> VortexResult<A> + Send + Sync + 'static,
    ) -> BoxStream<'static, VortexResult<A>> {
        match Box::new(plan).open() {
            Ok(exec) => {
                let streams = (0..self.parallelism.get()).map(|_| exec.stream()).collect();
                self.spawn_streams(streams, &scheduler, &(Arc::new(map_fn) as MapFn<A>))
            }
            Err(error) => stream::once(future::ready(Err(error))).boxed(),
        }
    }

    fn try_run_prepared<A: Send + 'static>(
        self,
        scan: PreparedScan,
        map_fn: MapFn<A>,
    ) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        let scheduler = Arc::clone(scan.scheduler());
        let plan = Box::new(PlanScan::prepared(scan)?.with_ordered(self.ordered));
        if self.ordered {
            let pieces = plan.split(self.parallelism)?;
            let streams = pieces
                .into_iter()
                .map(|piece| {
                    let stream = piece.open()?.stream();
                    Ok(self.spawn_streams(vec![stream], &scheduler, &map_fn))
                })
                .collect::<VortexResult<Vec<_>>>()?;
            return Ok(stream::iter(streams).flatten().boxed());
        }
        let exec = plan.open()?;
        let streams = (0..self.parallelism.get()).map(|_| exec.stream()).collect();
        Ok(self.spawn_streams(streams, &scheduler, &map_fn))
    }

    /// Spawns a task per stream, each performing its stream's reads and mapping its batches,
    /// and returns their batches as they arrive. A task's panic is raised once the others end.
    fn spawn_streams<A: Send + 'static>(
        &self,
        streams: Vec<ScanStream>,
        scheduler: &Arc<IoScheduler>,
        map_fn: &MapFn<A>,
    ) -> BoxStream<'static, VortexResult<A>> {
        let (send, receive) = mpsc::channel(BATCHES_AHEAD);
        let tasks: Vec<_> = streams
            .into_iter()
            .map(|stream| {
                let mut send = send.clone();
                let map_fn = Arc::clone(map_fn);
                let mut batches = IoStream::new(stream, Arc::clone(scheduler), self.handle.clone());
                self.handle.spawn(async move {
                    while let Some(batch) = batches.next().await {
                        let failed = batch.is_err();
                        if send.send(batch.and_then(&*map_fn)).await.is_err() || failed {
                            break;
                        }
                    }
                })
            })
            .collect();
        drop(send);
        receive
            .chain(
                stream::iter(tasks)
                    .then(|task| task)
                    .filter_map(|()| future::ready(None)),
            )
            .boxed()
    }
}

#[cfg(test)]
mod tests;
