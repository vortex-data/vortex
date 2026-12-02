// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Performing a scan's reads as DuckDB async tasks.
//!
//! A DuckDB scan polls its worker stream once per call. When the stream is pending, the scan
//! returns `BLOCKED`, and DuckDB calls the scan again once the task is rescheduled:
//!
//! - with reads the scheduler can form, one [`DuckDbReadTask`] per read, run on DuckDB's async
//!   pool. Each reads through DuckDB's file system, completes the read, and then performs every
//!   read that became formable, so no demand waits for a poll that may never come. DuckDB
//!   reschedules the scan once they all finish.
//! - with no read to form, because the reads the stream waits on are in flight on other tasks,
//!   no task at all: DuckDB parks the scan's task, holding no thread, and the stream's waker
//!   reschedules it.
//!
//! DuckDB's executor waits, spinning, until a task it is asked to reschedule has parked, so a
//! park's waker reschedules exactly once, and only after the scan has committed to parking. A
//! scan that DuckDB cannot reschedule, such as one in its synchronous mode, waits for the waker
//! on its own thread instead.

use std::any::Any;
use std::fmt;
use std::mem;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::ptr::NonNull;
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

use futures::Stream;
use futures::StreamExt;
use parking_lot::Condvar;
use parking_lot::Mutex;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::io::request::ByteRead;
use vortex::io::request::IoScheduler;
use vortex::io::request::PhysicalRead;
use vortex::io::request::ReadResult;

pub(crate) use self::file_system::DuckDbFileSystem;
use crate::cpp;

/// How many reads one blocked scan hands DuckDB at most.
const MAX_READ_TASKS: usize = 64;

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
    /// Scans that parked their DuckDB task.
    pub parked: AtomicU64,
    /// Parked tasks that a stream's waker rescheduled.
    pub rescheduled: AtomicU64,
    /// Scans that waited for a stream's waker on their own thread.
    pub blocked_waits: AtomicU64,
    /// Files open through DuckDB's file system now.
    pub open_files: AtomicU64,
    /// The most files open through DuckDB's file system at once.
    pub peak_open_files: AtomicU64,
}

pub(crate) static NATIVE_IO_STATS: LazyLock<NativeIoStats> = LazyLock::new(Default::default);

/// The DuckDB task calling a scan, which can park and be rescheduled later.
pub(crate) trait ParkableTask {
    /// A callback that reschedules the task once it has parked. It must run exactly once, and
    /// only for a park.
    fn rescheduler(&self) -> Rescheduler;
}

/// Reschedules a parked task.
pub(crate) type Rescheduler = Box<dyn FnOnce() + Send>;

/// How a scan waits for a stream whose reads are all in flight on other tasks.
#[derive(Clone, Copy)]
pub(crate) enum Waiting<'a> {
    /// The scan parks this task, and the stream's waker reschedules it.
    Park(&'a dyn ParkableTask),
    /// The calling thread waits for the stream's waker, then polls again.
    Block,
}

/// A stream's waker for one poll that may end in a park.
#[derive(Default)]
struct ParkWaker(Mutex<ParkState>);

#[derive(Default)]
enum ParkState {
    /// The scan is still deciding how to wait.
    #[default]
    Polling,
    /// The waker fired before the scan parked, so the scan polls again instead.
    WokenWhilePolling,
    /// The scan parked, and the waker owns the task's rescheduler.
    Parked(Rescheduler),
    /// The waker rescheduled the task. Later wakes are for a poll that is over.
    Rescheduled,
}

impl ParkWaker {
    /// Hands the waker `task`'s rescheduler, unless the waker already fired. Returns whether the
    /// scan may park.
    fn park(&self, task: &dyn ParkableTask) -> bool {
        let mut state = self.0.lock();
        match *state {
            ParkState::Polling => {
                *state = ParkState::Parked(task.rescheduler());
                true
            }
            _ => false,
        }
    }
}

impl Wake for ParkWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let rescheduler = {
            let mut state = self.0.lock();
            match mem::take(&mut *state) {
                ParkState::Polling | ParkState::WokenWhilePolling => {
                    *state = ParkState::WokenWhilePolling;
                    None
                }
                ParkState::Parked(rescheduler) => {
                    *state = ParkState::Rescheduled;
                    Some(rescheduler)
                }
                ParkState::Rescheduled => {
                    *state = ParkState::Rescheduled;
                    None
                }
            }
        };
        if let Some(rescheduler) = rescheduler {
            NATIVE_IO_STATS.rescheduled.fetch_add(1, Ordering::Relaxed);
            rescheduler();
        }
    }
}

/// A stream's waker that a thread can wait on.
#[derive(Default)]
struct Latch {
    is_set: Mutex<bool>,
    woken: Condvar,
}

impl Latch {
    fn is_set(&self) -> bool {
        *self.is_set.lock()
    }

    fn wait(&self) {
        let mut is_set = self.is_set.lock();
        while !*is_set {
            self.woken.wait(&mut is_set);
        }
    }
}

impl Wake for Latch {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        *self.is_set.lock() = true;
        self.woken.notify_all();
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
    /// The stream waits on reads, and the scan returns `BLOCKED`.
    Blocked(IoWait),
}

/// How a blocked scan waits.
pub(crate) enum IoWait {
    /// On reads to run on DuckDB's async pool.
    Reads(Vec<DuckDbReadTask>),
    /// Parked, on reads in flight elsewhere. The stream's waker reschedules the task.
    Parked,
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

    /// Polls `stream` until it yields an item, or blocks on reads that DuckDB runs, or, waiting
    /// on reads in flight elsewhere, parks as `waiting` allows.
    pub(crate) fn poll_next<S: Stream + Unpin>(
        &self,
        stream: &mut S,
        waiting: Waiting<'_>,
    ) -> Polled<S::Item> {
        match waiting {
            Waiting::Park(task) => self.poll_or_park(stream, task),
            Waiting::Block => self.poll_or_block(stream),
        }
    }

    fn poll_or_park<S: Stream + Unpin>(
        &self,
        stream: &mut S,
        task: &dyn ParkableTask,
    ) -> Polled<S::Item> {
        loop {
            let waker = Arc::new(ParkWaker::default());
            if let Poll::Ready(item) = poll_with(stream, Arc::clone(&waker)) {
                return Polled::Ready(item);
            }
            if let Some(reads) = self.blocked_on_reads() {
                return reads;
            }
            if waker.park(task) {
                NATIVE_IO_STATS.parked.fetch_add(1, Ordering::Relaxed);
                return Polled::Blocked(IoWait::Parked);
            }
        }
    }

    fn poll_or_block<S: Stream + Unpin>(&self, stream: &mut S) -> Polled<S::Item> {
        loop {
            let latch = Arc::new(Latch::default());
            if let Poll::Ready(item) = poll_with(stream, Arc::clone(&latch)) {
                return Polled::Ready(item);
            }
            if let Some(reads) = self.blocked_on_reads() {
                return reads;
            }
            NATIVE_IO_STATS
                .blocked_waits
                .fetch_add(1, Ordering::Relaxed);
            // Reads that become formable meanwhile are this thread's to perform as well.
            while !latch.is_set() {
                if !self.perform_next() {
                    latch.wait();
                }
            }
        }
    }

    /// The read tasks of a pending stream, if the scheduler can form any.
    fn blocked_on_reads<T>(&self) -> Option<Polled<T>> {
        let reads = self.take_tasks(MAX_READ_TASKS);
        if reads.is_empty() {
            return None;
        }
        NATIVE_IO_STATS
            .blocked_on_reads
            .fetch_add(1, Ordering::Relaxed);
        Some(Polled::Blocked(IoWait::Reads(reads)))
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

    /// Performs `read` and completes it. A reader that panics fails the read.
    fn perform(&self, read: PhysicalRead) {
        NATIVE_IO_STATS.reads.fetch_add(1, Ordering::Relaxed);
        let location = &read.identity.location;
        let result = catch_unwind(AssertUnwindSafe(|| self.0.reader.read(location, read.read)))
            .unwrap_or_else(|panic| {
                Err(vortex_err!(
                    "reading {location} panicked: {}",
                    panic_message(&*panic)
                ))
            });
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

/// The message of a caught panic.
pub(crate) fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("a panic without a message")
}

fn poll_with<S: Stream + Unpin, W: Wake + Send + Sync + 'static>(
    stream: &mut S,
    waker: Arc<W>,
) -> Poll<Option<S::Item>> {
    stream.poll_next_unpin(&mut Context::from_waker(&Waker::from(waker)))
}

/// The interrupt state of the DuckDB task calling a scan, borrowed for the call.
pub(crate) struct DuckDbTask(NonNull<cpp::duckdb_vx_interrupt_>);

impl DuckDbTask {
    /// # Safety
    ///
    /// A non-null `interrupt` must be the calling task's interrupt state, valid for as long as
    /// the returned value is used.
    pub(crate) unsafe fn from_raw(interrupt: cpp::duckdb_vx_interrupt) -> Option<Self> {
        NonNull::new(interrupt).map(Self)
    }
}

impl ParkableTask for DuckDbTask {
    fn rescheduler(&self) -> Rescheduler {
        let copy = OwnedInterrupt(
            NonNull::new(unsafe { cpp::duckdb_vx_interrupt_copy(self.0.as_ptr()) })
                .vortex_expect("copied a null interrupt state"),
        );
        Box::new(move || copy.reschedule())
    }
}

/// A copy of a task's interrupt state, which holds only weak references to the task.
struct OwnedInterrupt(NonNull<cpp::duckdb_vx_interrupt_>);

// SAFETY: DuckDB reschedules tasks from any thread through their interrupt states.
unsafe impl Send for OwnedInterrupt {}

impl OwnedInterrupt {
    fn reschedule(self) {
        let interrupt = mem::ManuallyDrop::new(self);
        // SAFETY: the copy is ours, and rescheduling frees it.
        unsafe { cpp::duckdb_vx_interrupt_reschedule(interrupt.0.as_ptr()) };
    }
}

impl Drop for OwnedInterrupt {
    fn drop(&mut self) {
        // SAFETY: the copy is ours, and was not freed by rescheduling.
        unsafe { cpp::duckdb_vx_interrupt_free(self.0.as_ptr()) };
    }
}

mod file_system;
#[cfg(test)]
mod tests;
