// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Performing a scan's reads as DuckDB async tasks.
//!
//! A DuckDB scan polls its worker stream once per call. When the stream is pending, the scan
//! returns `BLOCKED` with tasks, and DuckDB calls the scan again once they all finish:
//!
//! - one [`DuckDbReadTask`] per read the scheduler forms then, run on DuckDB's async pool. Each
//!   reads through DuckDB's file system, completes the read, and then performs every read that
//!   became formable, so no demand waits for a poll that may never come.
//! - with no read to form, because the reads the stream waits on are in flight on other tasks,
//!   one [`LatchTask`] that waits until the stream's waker fires. It checks the latch before it
//!   waits, so a wake between the poll and the wait is not lost, performs formable reads while
//!   it waits, and gives up after [`LATCH_WAIT`], after which DuckDB just polls again.

use std::fmt;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;
use std::task::Wake;
use std::task::Waker;
use std::thread;
use std::thread::ThreadId;
use std::time::Duration;

use futures::Stream;
use futures::StreamExt;
use parking_lot::Condvar;
use parking_lot::Mutex;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::io::request::ByteRead;
use vortex::io::request::IoScheduler;
use vortex::io::request::PhysicalRead;
use vortex::io::request::ReadResult;

pub(crate) use self::file_system::DuckDbFileSystem;

/// How many reads one blocked scan hands DuckDB at most.
const MAX_READ_TASKS: usize = 64;

/// How long a latch task waits for its stream's waker before DuckDB polls the stream again.
pub(crate) const LATCH_WAIT: Duration = Duration::from_millis(10);

/// Reads byte ranges of objects by location.
pub(crate) trait ObjectReader: Send + Sync {
    /// Performs `read` of the object at `location`. A `Suffix` result carries the object's
    /// length.
    fn read(&self, location: &str, read: ByteRead) -> VortexResult<ReadResult>;
}

/// Reads an object through positional reads of a handle that knows the object's length.
pub(crate) fn read_with(
    read: ByteRead,
    object_len: impl FnOnce() -> VortexResult<u64>,
    read_into: impl FnOnce(&mut [u8], u64) -> VortexResult<()>,
) -> VortexResult<ReadResult> {
    let (offset, len, alignment, object_len) = match read {
        ByteRead::Range {
            offset,
            len,
            alignment,
        } => (offset, len, alignment, None),
        ByteRead::Suffix { len } => {
            let object_len = object_len()?;
            let len = u64::from(len).min(object_len);
            let len = u32::try_from(len)?;
            (
                object_len - u64::from(len),
                len,
                Alignment::none(),
                Some(object_len),
            )
        }
    };
    let len = usize::try_from(len)?;
    let mut buffer = ByteBufferMut::with_capacity_aligned(len, alignment);
    // SAFETY: `read_into` initializes every byte or fails, and a failed buffer is dropped.
    unsafe { buffer.set_len(len) };
    read_into(buffer.as_mut_slice(), offset)?;
    Ok(ReadResult {
        bytes: BufferHandle::new_host(buffer.freeze()),
        object_len,
    })
}

/// Counts of what the native I/O path did in this process, for tests and diagnostics.
#[derive(Default)]
pub(crate) struct NativeIoStats {
    /// Reads performed.
    pub reads: AtomicU64,
    /// Reads performed on a thread other than the one that polled the stream, that is, by a
    /// task DuckDB scheduled rather than ran inline.
    pub reads_elsewhere: AtomicU64,
    /// Scans that returned `BLOCKED` with read tasks.
    pub blocked_on_reads: AtomicU64,
    /// Scans that returned `BLOCKED` with a latch task.
    pub blocked_on_latch: AtomicU64,
    /// Latch tasks that gave up after [`LATCH_WAIT`] without being woken.
    pub latch_timeouts: AtomicU64,
    /// Files open through DuckDB's file system now.
    pub open_files: AtomicU64,
    /// The most files open through DuckDB's file system at once.
    pub peak_open_files: AtomicU64,
}

pub(crate) static NATIVE_IO_STATS: LazyLock<NativeIoStats> = LazyLock::new(Default::default);

/// One flag a stream's waker sets, and a thread can wait on.
#[derive(Default)]
pub(crate) struct Latch {
    is_set: Mutex<bool>,
    woken: Condvar,
}

impl Latch {
    /// Clears the latch. Call it only right before polling with its waker.
    fn reset(&self) {
        *self.is_set.lock() = false;
    }

    fn set(&self) {
        *self.is_set.lock() = true;
        self.woken.notify_all();
    }

    fn is_set(&self) -> bool {
        *self.is_set.lock()
    }

    /// Waits up to `timeout` for the latch. Returns whether it is set.
    fn wait(&self, timeout: Duration) -> bool {
        let mut is_set = self.is_set.lock();
        if !*is_set {
            self.woken.wait_for(&mut is_set, timeout);
        }
        *is_set
    }
}

impl Wake for Latch {
    fn wake(self: Arc<Self>) {
        self.set();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.set();
    }
}

/// Performs a scheduler's reads through an [`ObjectReader`] on DuckDB's threads.
#[derive(Clone)]
pub(crate) struct DuckDbIo(Arc<Inner>);

struct Inner {
    scheduler: Arc<IoScheduler>,
    reader: Arc<dyn ObjectReader>,
}

/// What one poll of a stream gave.
pub(crate) enum Polled<T> {
    /// The stream's next item, or `None` at its end.
    Ready(Option<T>),
    /// The stream waits on reads: the scan returns `BLOCKED` with these tasks.
    Blocked(IoWait),
}

/// The tasks a blocked scan hands DuckDB.
pub(crate) enum IoWait {
    /// Reads to run on DuckDB's async pool.
    Reads(Vec<DuckDbReadTask>),
    /// A wait on the stream's latch, for when every read it waits on is in flight elsewhere.
    Latch(LatchTask),
}

impl DuckDbIo {
    /// Performs `scheduler`'s reads through `reader`. The scheduler must be read only through
    /// this adapter, since its objects carry no opener.
    pub(crate) fn new(scheduler: Arc<IoScheduler>, reader: Arc<dyn ObjectReader>) -> Self {
        Self(Arc::new(Inner { scheduler, reader }))
    }

    /// The scheduler whose reads this performs.
    pub(crate) fn scheduler(&self) -> &Arc<IoScheduler> {
        &self.0.scheduler
    }

    /// Polls `stream` once, with `latch` as its waker. When it is pending, returns the tasks
    /// that let it make progress.
    pub(crate) fn poll_next<S: Stream + Unpin>(
        &self,
        stream: &mut S,
        latch: &Arc<Latch>,
    ) -> Polled<S::Item> {
        latch.reset();
        let waker = Waker::from(Arc::clone(latch));
        if let Poll::Ready(item) = stream.poll_next_unpin(&mut Context::from_waker(&waker)) {
            return Polled::Ready(item);
        }
        let reads = self.take_tasks(MAX_READ_TASKS);
        if reads.is_empty() {
            NATIVE_IO_STATS
                .blocked_on_latch
                .fetch_add(1, Ordering::Relaxed);
            return Polled::Blocked(IoWait::Latch(LatchTask {
                latch: Arc::clone(latch),
                io: self.clone(),
            }));
        }
        NATIVE_IO_STATS
            .blocked_on_reads
            .fetch_add(1, Ordering::Relaxed);
        Polled::Blocked(IoWait::Reads(reads))
    }

    /// One task for each read the scheduler can form now, up to `max`. Never blocks.
    pub(crate) fn take_tasks(&self, max: usize) -> Vec<DuckDbReadTask> {
        let mut reads = Vec::new();
        self.0.scheduler.take_reads(max, &mut reads);
        let origin = thread::current().id();
        reads
            .into_iter()
            .map(|read| DuckDbReadTask {
                read: Some(read),
                io: self.clone(),
                origin,
            })
            .collect()
    }

    /// Performs the next formable read, if any. Returns whether there was one.
    fn perform_next(&self) -> bool {
        let mut reads = Vec::with_capacity(1);
        self.0.scheduler.take_reads(1, &mut reads);
        let Some(read) = reads.pop() else {
            return false;
        };
        self.perform(read);
        true
    }

    fn perform(&self, read: PhysicalRead) {
        NATIVE_IO_STATS.reads.fetch_add(1, Ordering::Relaxed);
        let result = self.0.reader.read(&read.identity.location, read.read);
        self.0.scheduler.complete(read.id, result);
    }
}

/// One read for DuckDB to run. Dropped without running, it fails the read, so no fetch of it
/// waits forever.
pub(crate) struct DuckDbReadTask {
    read: Option<PhysicalRead>,
    io: DuckDbIo,
    /// The thread that polled the stream and formed the read.
    origin: ThreadId,
}

impl DuckDbReadTask {
    /// The bytes the read fetches.
    pub(crate) fn io_size(&self) -> u64 {
        self.read
            .as_ref()
            .map_or(0, |read| u64::from(read.read.len()))
    }

    /// Performs the read, then every read that became formable meanwhile.
    pub(crate) fn execute(&mut self) {
        let Some(read) = self.read.take() else {
            return;
        };
        if thread::current().id() != self.origin {
            NATIVE_IO_STATS
                .reads_elsewhere
                .fetch_add(1, Ordering::Relaxed);
        }
        self.io.perform(read);
        while self.io.perform_next() {}
    }
}

impl Drop for DuckDbReadTask {
    fn drop(&mut self) {
        if let Some(read) = self.read.take() {
            self.io.0.scheduler.complete(
                read.id,
                Err(vortex_err!(
                    "DuckDB dropped the read's task before running it"
                )),
            );
        }
    }
}

impl fmt::Debug for DuckDbReadTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DuckDbReadTask")
            .field("read", &self.read)
            .finish_non_exhaustive()
    }
}

/// A wait until a stream's waker fires, performing formable reads meanwhile.
pub(crate) struct LatchTask {
    latch: Arc<Latch>,
    io: DuckDbIo,
}

impl LatchTask {
    /// Returns once the latch is set, or after [`LATCH_WAIT`] without a read to perform.
    pub(crate) fn execute(&self) {
        loop {
            if self.latch.is_set() {
                return;
            }
            if self.io.perform_next() {
                continue;
            }
            if !self.latch.wait(LATCH_WAIT) {
                NATIVE_IO_STATS
                    .latch_timeouts
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
    }
}

mod file_system;
#[cfg(test)]
mod tests;
