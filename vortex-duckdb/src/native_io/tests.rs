// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::request::ByteRead;
use vortex::io::request::IoScheduler;
use vortex::io::request::ObjectIdentity;
use vortex::io::request::ObjectSpec;
use vortex::io::request::ReadResult;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::scan::v2::ScanBuilder;
use vortex::scan::DataSourceScan;
use vortex::scan::PlanScan;
use vortex::scan::ScanExec;
use vortex::scan::ScanStream;

use super::DuckDbIo;
use super::IoWait;
use super::ObjectReader;
use super::ParkableTask;
use super::Polled;
use super::Rescheduler;
use super::Waiting;
use super::read_with;
use crate::RUNTIME;
use crate::SESSION;

const LOCATION: &str = "memory://file.vortex";

/// A file's bytes, read in place, unless every read fails.
struct Memory {
    bytes: ByteBuffer,
    fault: Fault,
}

/// How every read of a [`Memory`] goes wrong.
#[derive(Clone, Copy)]
enum Fault {
    None,
    Error,
    Panic,
}

impl ObjectReader for Memory {
    fn read(&self, location: &str, read: ByteRead) -> VortexResult<ReadResult> {
        assert_eq!(location, LOCATION);
        match self.fault {
            Fault::None => {}
            Fault::Error => vortex_bail!("the disk is on fire"),
            Fault::Panic => panic!("the disk exploded"),
        }
        read_with(
            read,
            || Ok(self.bytes.len() as u64),
            |buffer, offset| {
                let offset = usize::try_from(offset)?;
                buffer.copy_from_slice(&self.bytes[offset..][..buffer.len()]);
                Ok(())
            },
        )
    }
}

/// A file of `x` = 0..rows.
fn file(rows: u64) -> VortexResult<ByteBuffer> {
    let array =
        StructArray::from_fields(&[("x", PrimitiveArray::from_iter(0..rows).into_array())])?
            .into_array();
    let mut buf = ByteBufferMut::empty();
    RUNTIME.block_on(
        SESSION
            .write_options()
            .write(&mut buf, array.to_array_stream()),
    )?;
    Ok(buf.freeze())
}

/// An opened scan of `bytes` that only `io` can read, with `concurrency` reads at a time. Each
/// worker claims one part at a time, so two workers of a multi-part file both have work.
fn scan(
    bytes: &ByteBuffer,
    concurrency: usize,
    fault: Fault,
) -> VortexResult<(DuckDbIo, ScanExec)> {
    let io = DuckDbIo::new(
        IoScheduler::new(),
        Arc::new(Memory {
            bytes: bytes.clone(),
            fault,
        }),
    );
    let mut file = SESSION
        .open_options()
        .open_buffer(bytes.clone())?
        .scan_file();
    file.source.object = ObjectSpec {
        identity: Arc::new(ObjectIdentity {
            location: Arc::from(LOCATION),
            version: None,
            scope: Arc::from([]),
        }),
        open: None,
        concurrency,
        coalesce: None,
        len: Some(bytes.len() as u64),
    };
    // Every segment is read through `io`, none from what opening the file already read.
    file.source.resident = Arc::default();
    let scan = ScanBuilder::new(SESSION.clone(), file)
        .with_io_scheduler(Arc::clone(io.scheduler()))
        .prepare()?;
    let exec = Box::new(PlanScan::prepared(scan)?.with_read_ahead(1)).open()?;
    Ok((io, exec))
}

/// A DuckDB task that counts how often it was rescheduled.
#[derive(Default)]
struct Task(Arc<AtomicUsize>);

impl Task {
    fn rescheduled(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl ParkableTask for Task {
    fn rescheduler(&self) -> Rescheduler {
        let count = Arc::clone(&self.0);
        Box::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
        })
    }
}

/// Polls `stream` to its end as DuckDB would, running the tasks of each blocked poll inline.
fn drive(io: &DuckDbIo, stream: &mut ScanStream) -> VortexResult<u64> {
    let task = Task::default();
    let mut rows = 0;
    loop {
        match io.poll_next(stream, Waiting::Park(&task)) {
            Polled::Ready(None) => return Ok(rows),
            Polled::Ready(Some(array)) => rows += array?.len() as u64,
            Polled::Blocked(IoWait::Reads(mut reads)) => {
                reads.iter_mut().for_each(|read| read.execute());
            }
            Polled::Blocked(IoWait::Parked) => {
                vortex_bail!("a lone worker parked although no read was in flight elsewhere")
            }
        }
    }
}

fn first_rows(array: Option<VortexResult<ArrayRef>>) -> VortexResult<u64> {
    match array {
        Some(array) => Ok(array?.len() as u64),
        None => vortex_bail!("the stream ended"),
    }
}

/// A poll whose reads are all in flight parks its task without a task to run, and the read
/// completing reschedules it exactly once, so DuckDB's next scan of it makes progress.
#[test]
fn a_parked_scan_is_rescheduled_once_when_its_read_completes() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, Fault::None)?;
    let mut stream = exec.stream();
    let task = Task::default();

    let Polled::Blocked(IoWait::Reads(mut reads)) = io.poll_next(&mut stream, Waiting::Park(&task))
    else {
        vortex_bail!("the first poll did not block on reads");
    };
    let Polled::Blocked(IoWait::Parked) = io.poll_next(&mut stream, Waiting::Park(&task)) else {
        vortex_bail!("a poll with every read in flight did not park");
    };
    assert_eq!(task.rescheduled(), 0);

    reads.iter_mut().for_each(|read| read.execute());
    assert_eq!(task.rescheduled(), 1);
    let Polled::Ready(first) = io.poll_next(&mut stream, Waiting::Park(&task)) else {
        vortex_bail!("the poll after the reads completed blocked again");
    };
    let rows = first_rows(first)? + drive(&io, &mut stream)?;
    assert_eq!(rows, 10_000);
    assert_eq!(task.rescheduled(), 1);
    Ok(())
}

/// A failed read fails the stream that fetches it, and so the query.
#[test]
fn a_failed_read_fails_the_stream() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, Fault::Error)?;
    let error = drive(&io, &mut exec.stream()).expect_err("a scan whose reads fail succeeded");
    assert!(error.to_string().contains("the disk is on fire"), "{error}");
    Ok(())
}

/// A reader that panics fails its read, and so the query, instead of unwinding into DuckDB.
#[test]
fn a_panicking_read_fails_the_stream() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, Fault::Panic)?;
    let error = drive(&io, &mut exec.stream()).expect_err("a scan whose reads panic succeeded");
    assert!(error.to_string().contains("the disk exploded"), "{error}");
    Ok(())
}

/// A read task DuckDB destroys without running fails its read instead of leaving the stream
/// waiting forever. The scan blocked on reads, not parked, so the wake reschedules nothing:
/// DuckDB reschedules a task once its read tasks end.
#[test]
fn a_dropped_read_task_fails_its_read() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, Fault::None)?;
    let mut stream = exec.stream();
    let task = Task::default();
    let Polled::Blocked(IoWait::Reads(reads)) = io.poll_next(&mut stream, Waiting::Park(&task))
    else {
        vortex_bail!("the first poll did not block on reads");
    };
    drop(reads);
    assert_eq!(task.rescheduled(), 0);
    let Polled::Ready(Some(Err(error))) = io.poll_next(&mut stream, Waiting::Park(&task)) else {
        vortex_bail!("the stream did not fail after its read was dropped");
    };
    assert!(error.to_string().contains("dropped"), "{error}");
    Ok(())
}

/// With one read at a time, a worker whose demand cannot form a read parks. The task of the
/// other worker's read performs its read once the slot frees, even though that worker then
/// ends and never polls again, and that reschedules the parked worker.
#[test]
fn a_parked_worker_gets_its_read_after_the_other_worker_ends() -> VortexResult<()> {
    let bytes = file(1_000_000)?;
    let (io, exec) = scan(&bytes, 1, Fault::None)?;
    let (mut first, mut second) = (exec.stream(), exec.stream());
    let (first_task, second_task) = (Task::default(), Task::default());

    let Polled::Blocked(IoWait::Reads(mut reads)) =
        io.poll_next(&mut first, Waiting::Park(&first_task))
    else {
        vortex_bail!("the first worker did not block on reads");
    };
    let Polled::Blocked(IoWait::Parked) = io.poll_next(&mut second, Waiting::Park(&second_task))
    else {
        vortex_bail!("the second worker did not park while the only slot was taken");
    };
    assert_eq!(second_task.rescheduled(), 0);
    reads.iter_mut().for_each(|read| read.execute());
    drop(first);

    assert_eq!(second_task.rescheduled(), 1);
    assert_eq!(first_task.rescheduled(), 0);
    assert!(drive(&io, &mut second)? > 0);
    Ok(())
}

/// A worker that cannot park waits on its thread, and the other worker's read wakes it.
#[test]
fn a_worker_that_cannot_park_waits_for_the_other_workers_read() -> VortexResult<()> {
    let bytes = file(1_000_000)?;
    let (io, exec) = scan(&bytes, 1, Fault::None)?;
    let (mut first, mut second) = (exec.stream(), exec.stream());
    let task = Task::default();

    let Polled::Blocked(IoWait::Reads(mut reads)) = io.poll_next(&mut first, Waiting::Park(&task))
    else {
        vortex_bail!("the first worker did not block on reads");
    };
    thread::scope(|scope| -> VortexResult<()> {
        let waiter = scope.spawn(|| match io.poll_next(&mut second, Waiting::Block) {
            Polled::Ready(item) => first_rows(item),
            Polled::Blocked(IoWait::Reads(mut reads)) => {
                reads.iter_mut().for_each(|read| read.execute());
                drive(&io, &mut second)
            }
            Polled::Blocked(IoWait::Parked) => vortex_bail!("a blocking poll parked"),
        });
        reads.iter_mut().for_each(|read| read.execute());
        let rows = waiter.join().expect("the waiting worker panicked")?;
        assert!(rows > 0);
        Ok(())
    })?;
    assert_eq!(task.rescheduled(), 0);
    Ok(())
}
