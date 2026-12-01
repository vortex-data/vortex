// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Performing a scheduler's reads on a runtime [`Handle`].

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;

use futures::FutureExt;
use futures::Stream;
use futures::future::BoxFuture;
use futures::future::Shared;
use parking_lot::Mutex;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;

use super::Handle;
use crate::VortexReadAt;
use crate::request::ByteRead;
use crate::request::IoScheduler;
use crate::request::ObjectIdentity;
use crate::request::PhysicalRead;
use crate::request::PhysicalReadId;
use crate::request::ReadResult;

/// Performs the reads a scheduler forms, each on a task of `handle`.
///
/// Each task opens its object through the read's [`Openable`](crate::Openable) if no other read
/// has it open, reads, calls [`IoScheduler::complete`] and drains the scheduler again. An opened
/// object is kept while reads of it are in flight.
#[derive(Clone)]
pub struct ReadDispatcher(Arc<Dispatcher>);

struct Dispatcher {
    scheduler: Arc<IoScheduler>,
    handle: Handle,
    opened: Mutex<HashMap<Arc<ObjectIdentity>, Opened>>,
}

type OpenFuture = Shared<BoxFuture<'static, Result<Arc<dyn VortexReadAt>, Arc<VortexError>>>>;

struct Opened {
    open: OpenFuture,
    reads: usize,
}

impl ReadDispatcher {
    /// Performs `scheduler`'s reads on `handle`.
    pub fn new(scheduler: Arc<IoScheduler>, handle: Handle) -> Self {
        Self(Arc::new(Dispatcher {
            scheduler,
            handle,
            opened: Mutex::default(),
        }))
    }

    /// The scheduler whose reads this performs.
    pub fn scheduler(&self) -> &Arc<IoScheduler> {
        &self.0.scheduler
    }

    /// Spawns every read the scheduler can form now. Never blocks.
    pub fn dispatch(&self) {
        let mut reads = Vec::new();
        self.0.scheduler.take_reads(usize::MAX, &mut reads);
        for read in reads {
            self.spawn(read);
        }
    }

    fn spawn(&self, read: PhysicalRead) {
        let dispatcher = self.clone();
        let open = self.open(&read);
        let guard = CompleteOnDrop {
            scheduler: Arc::clone(&self.0.scheduler),
            read: Some(read.id),
        };
        self.0
            .handle
            .spawn(async move {
                let mut guard = guard;
                let result = match open {
                    Some(open) => match open.await {
                        Ok(object) => perform(object, read.read).await,
                        Err(error) => Err(VortexError::from(error)),
                    },
                    None => Err(vortex_err!(
                        "{:?} has no opener, so this host cannot read it",
                        read.identity
                    )),
                };
                guard.complete(result);
                dispatcher.close(&read.identity);
                dispatcher.dispatch();
            })
            .detach();
    }

    /// The open object for `read`, opening it if no read in flight has it open.
    fn open(&self, read: &PhysicalRead) -> Option<OpenFuture> {
        let openable = read.open.as_ref()?;
        let mut opened = self.0.opened.lock();
        let entry = opened
            .entry(Arc::clone(&read.identity))
            .or_insert_with(|| Opened {
                open: openable
                    .open()
                    .map(|r| r.map_err(Arc::new))
                    .boxed()
                    .shared(),
                reads: 0,
            });
        entry.reads += 1;
        Some(entry.open.clone())
    }

    fn close(&self, identity: &Arc<ObjectIdentity>) {
        let mut opened = self.0.opened.lock();
        if let Some(entry) = opened.get_mut(identity) {
            entry.reads -= 1;
            if entry.reads == 0 {
                opened.remove(identity);
            }
        }
    }
}

impl fmt::Debug for ReadDispatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadDispatcher")
            .field("scheduler", &self.0.scheduler)
            .finish_non_exhaustive()
    }
}

async fn perform(object: Arc<dyn VortexReadAt>, read: ByteRead) -> VortexResult<ReadResult> {
    match read {
        ByteRead::Range {
            offset,
            len,
            alignment,
        } => {
            let bytes = object
                .read_at(offset, usize::try_from(len)?, alignment)
                .await?;
            Ok(ReadResult::bytes(bytes))
        }
        ByteRead::Suffix { len } => object.read_suffix(len).await,
    }
}

/// Completes a read with an error if its task ends without completing it, so a dropped or
/// panicking task never leaves its fetches waiting.
struct CompleteOnDrop {
    scheduler: Arc<IoScheduler>,
    read: Option<PhysicalReadId>,
}

impl CompleteOnDrop {
    fn complete(&mut self, result: VortexResult<ReadResult>) {
        if let Some(read) = self.read.take() {
            self.scheduler.complete(read, result);
        }
    }
}

impl Drop for CompleteOnDrop {
    fn drop(&mut self) {
        self.complete(Err(vortex_err!(
            "the read's task ended before it completed"
        )));
    }
}

/// A stream that performs its scheduler's reads.
///
/// After every poll of `inner` it spawns each read the scheduler can form on its handle, and
/// each read's task does the same after it completes, so demand that the stream's own polling
/// creates is read without any other task.
pub struct IoStream<S> {
    inner: S,
    reads: ReadDispatcher,
}

impl<S> IoStream<S> {
    /// Polls `inner`, performing `scheduler`'s reads on `handle`.
    pub fn new(inner: S, scheduler: Arc<IoScheduler>, handle: Handle) -> Self {
        Self::with_dispatcher(inner, ReadDispatcher::new(scheduler, handle))
    }

    /// Polls `inner`, performing reads through `reads`.
    pub fn with_dispatcher(inner: S, reads: ReadDispatcher) -> Self {
        Self { inner, reads }
    }
}

impl<S: Stream + Unpin> Stream for IoStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = Pin::new(&mut self.inner).poll_next(cx);
        self.reads.dispatch();
        polled
    }
}

#[cfg(all(test, feature = "tokio"))]
mod tests {
    use std::future;
    use std::sync::Arc;

    use futures::StreamExt;
    use futures::stream;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use super::IoStream;
    use crate::VortexReadAt;
    use crate::request::ByteRead;
    use crate::request::IoIntent;
    use crate::request::IoOwnerId;
    use crate::request::IoRequest;
    use crate::request::IoRequestId;
    use crate::request::IoScheduler;
    use crate::request::ObjectIdentity;
    use crate::request::ObjectSpec;
    use crate::runtime::tokio::TokioRuntime;

    /// A stream whose only item waits for a fetch it submits on its first poll: the read is
    /// performed only because `IoStream` drains the scheduler after that poll.
    #[tokio::test]
    async fn reads_demand_its_inner_stream_creates() -> VortexResult<()> {
        let scheduler = IoScheduler::new();
        let bytes = ByteBuffer::from((0u8..64).collect::<Vec<_>>());
        let object = scheduler.register(ObjectSpec::read_at(
            ObjectIdentity::unique("buffer"),
            Arc::new(bytes) as Arc<dyn VortexReadAt>,
        ));
        let scope = scheduler.scope();
        let mut session = scheduler.session();
        session.submit(
            &scope,
            object,
            IoOwnerId(0),
            &mut vec![IoRequest {
                intent: IoIntent::Fetch,
                request: IoRequestId(0),
                read: ByteRead::range(8, 4, Alignment::none()),
            }],
        )?;
        let inner = stream::once(async move {
            let mut ready = Vec::new();
            future::poll_fn(|cx| session.poll_completions(cx, &mut ready)).await?;
            let completion = ready.pop().expect("one completion");
            VortexResult::Ok(completion.result?.bytes.to_host_sync().to_vec())
        })
        .boxed();
        let mut stream = IoStream::new(inner, Arc::clone(&scheduler), TokioRuntime::current());
        let read = stream.next().await.expect("one item")?;
        assert_eq!(read, vec![8, 9, 10, 11]);
        drop(scope);
        Ok(())
    }
}
