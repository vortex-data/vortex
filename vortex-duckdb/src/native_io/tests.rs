// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::Ordering;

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
use super::Latch;
use super::NATIVE_IO_STATS;
use super::ObjectReader;
use super::Polled;
use super::read_with;
use crate::RUNTIME;
use crate::SESSION;

const LOCATION: &str = "memory://file.vortex";

/// A file's bytes, read in place, or failing every read.
struct Memory {
    bytes: ByteBuffer,
    fail: bool,
}

impl ObjectReader for Memory {
    fn read(&self, location: &str, read: ByteRead) -> VortexResult<ReadResult> {
        assert_eq!(location, LOCATION);
        if self.fail {
            vortex_bail!("the disk is on fire");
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
fn scan(bytes: &ByteBuffer, concurrency: usize, fail: bool) -> VortexResult<(DuckDbIo, ScanExec)> {
    let io = DuckDbIo::new(
        IoScheduler::new(),
        Arc::new(Memory {
            bytes: bytes.clone(),
            fail,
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

/// Polls `stream` to its end as DuckDB would, running the tasks of each blocked poll inline.
fn drive(io: &DuckDbIo, stream: &mut ScanStream, latch: &Arc<Latch>) -> VortexResult<u64> {
    let mut rows = 0;
    loop {
        match io.poll_next(stream, latch) {
            Polled::Ready(None) => return Ok(rows),
            Polled::Ready(Some(array)) => rows += array?.len() as u64,
            Polled::Blocked(IoWait::Reads(mut reads)) => {
                reads.iter_mut().for_each(|read| read.execute());
            }
            Polled::Blocked(IoWait::Latch(wait)) => wait.execute(),
        }
    }
}

fn first_rows(array: Option<VortexResult<ArrayRef>>) -> VortexResult<u64> {
    match array {
        Some(array) => Ok(array?.len() as u64),
        None => vortex_bail!("the stream ended"),
    }
}

/// A poll whose reads are in flight blocks on its latch, and the read completing sets it, so
/// DuckDB's next scan of it makes progress.
#[test]
fn a_blocked_scan_resumes_when_its_read_completes() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, false)?;
    let mut stream = exec.stream();
    let latch = Arc::new(Latch::default());

    let Polled::Blocked(IoWait::Reads(mut reads)) = io.poll_next(&mut stream, &latch) else {
        vortex_bail!("the first poll did not block on reads");
    };
    let Polled::Blocked(IoWait::Latch(_wait)) = io.poll_next(&mut stream, &latch) else {
        vortex_bail!("a poll with every read in flight did not wait on its latch");
    };
    assert!(!latch.is_set());

    reads.iter_mut().for_each(|read| read.execute());
    assert!(latch.is_set());
    let Polled::Ready(first) = io.poll_next(&mut stream, &latch) else {
        vortex_bail!("the poll after the reads completed blocked again");
    };
    let rows = first_rows(first)? + drive(&io, &mut stream, &latch)?;
    assert_eq!(rows, 10_000);
    Ok(())
}

/// A failed read fails the stream that fetches it, and so the query.
#[test]
fn a_failed_read_fails_the_stream() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, true)?;
    let error = drive(&io, &mut exec.stream(), &Arc::new(Latch::default()))
        .expect_err("a scan whose reads fail succeeded");
    assert!(error.to_string().contains("the disk is on fire"), "{error}");
    Ok(())
}

/// A read task DuckDB destroys without running fails its read instead of leaving the stream
/// waiting forever.
#[test]
fn a_dropped_read_task_fails_its_read() -> VortexResult<()> {
    let bytes = file(10_000)?;
    let (io, exec) = scan(&bytes, 4, false)?;
    let mut stream = exec.stream();
    let latch = Arc::new(Latch::default());
    let Polled::Blocked(IoWait::Reads(reads)) = io.poll_next(&mut stream, &latch) else {
        vortex_bail!("the first poll did not block on reads");
    };
    drop(reads);
    assert!(latch.is_set());
    let Polled::Ready(Some(Err(error))) = io.poll_next(&mut stream, &latch) else {
        vortex_bail!("the stream did not fail after its read was dropped");
    };
    assert!(error.to_string().contains("dropped"), "{error}");
    Ok(())
}

/// With one read at a time, a worker whose demand cannot form a read waits on its latch. The
/// task of the other worker's read performs it once the slot frees, even though that worker
/// then ends and never polls again.
#[test]
fn a_waiting_worker_gets_its_read_after_the_other_worker_ends() -> VortexResult<()> {
    let bytes = file(1_000_000)?;
    let (io, exec) = scan(&bytes, 1, false)?;
    let (mut first, mut second) = (exec.stream(), exec.stream());
    let (first_latch, second_latch) = (Arc::new(Latch::default()), Arc::new(Latch::default()));

    let Polled::Blocked(IoWait::Reads(mut reads)) = io.poll_next(&mut first, &first_latch) else {
        vortex_bail!("the first worker did not block on reads");
    };
    let Polled::Blocked(IoWait::Latch(wait)) = io.poll_next(&mut second, &second_latch) else {
        vortex_bail!("the second worker did not wait while the only slot was taken");
    };
    reads.iter_mut().for_each(|read| read.execute());
    drop(first);

    let timeouts = NATIVE_IO_STATS.latch_timeouts.load(Ordering::Relaxed);
    wait.execute();
    assert!(second_latch.is_set());
    assert_eq!(
        NATIVE_IO_STATS.latch_timeouts.load(Ordering::Relaxed),
        timeouts
    );
    assert!(drive(&io, &mut second, &second_latch)? > 0);
    Ok(())
}
