// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! V2 scans whose reads run as DuckDB async tasks through DuckDB's file system.

use std::fs::OpenOptions;
use std::sync::atomic::Ordering;

use anyhow::Result;
use num_traits::AsPrimitive;
use parking_lot::Mutex;
use parking_lot::MutexGuard;
use tempfile::NamedTempFile;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;

use crate::RUNTIME;
use crate::SESSION;
use crate::duckdb::Connection;
use crate::duckdb::Database;
use crate::native_io::NATIVE_IO_STATS;

const ROWS: i64 = 4_000_000;

/// Selects the V2 scan and how it reads for one test, restoring both after it.
struct ScanMode {
    previous: (bool, bool),
    _lock: MutexGuard<'static, ()>,
}

impl ScanMode {
    fn v2(native_io: bool) -> Self {
        static LOCK: Mutex<()> = Mutex::new(());
        let lock = LOCK.lock();
        let previous = (crate::scan_v2(), crate::native_io());
        crate::set_scan_v2(true);
        crate::set_native_io(native_io);
        Self {
            previous,
            _lock: lock,
        }
    }
}

impl Drop for ScanMode {
    fn drop(&mut self) {
        crate::set_scan_v2(self.previous.0);
        crate::set_native_io(self.previous.1);
    }
}

fn connection() -> Result<Connection> {
    let db = Database::open_in_memory()?;
    db.register_vortex_scan_replacement()?;
    crate::initialize(&db)?;
    let conn = db.connect()?;
    conn.query("SET threads = 4")?;
    Ok(conn)
}

/// The value of `x` in row `row`: scattered, so the column does not compress to a few bytes.
fn value(row: i64) -> i64 {
    (row * 7919) % 1_000_003
}

/// A file of `ROWS` values of `x`, large enough that its data lies outside the footer's first
/// read.
fn file() -> Result<NamedTempFile> {
    let path = NamedTempFile::with_suffix(".vortex")?;
    let array = StructArray::try_from_iter([(
        "x",
        (0..ROWS)
            .map(value)
            .collect::<PrimitiveArray>()
            .into_array(),
    )])?;
    RUNTIME.block_on(async {
        let mut file = async_fs::File::create(&path).await?;
        SESSION
            .write_options()
            .write(&mut file, array.into_array().to_array_stream())
            .await?;
        anyhow::Ok(())
    })?;
    Ok(path)
}

fn sum(conn: &Connection, file: &NamedTempFile) -> Result<i64> {
    let path = file.path().to_string_lossy();
    let result = conn.query(&format!(
        "SELECT sum(x)::BIGINT FROM '{path}' WHERE x % 3 = 0"
    ))?;
    let mut chunk = result.into_iter().next().expect("a sum returns a chunk");
    let len: usize = chunk.len().as_();
    assert_eq!(len, 1);
    Ok(unsafe { chunk.get_vector_mut(0).as_slice_mut::<i64>(1) }[0])
}

fn expected_sum() -> i64 {
    (0..ROWS).map(value).filter(|x| x % 3 == 0).sum()
}

/// The native path reads through DuckDB's tasks: some on DuckDB's own threads, not inline on the
/// scanning thread.
#[test]
fn native_reads_run_as_scheduled_duckdb_tasks() -> Result<()> {
    let _mode = ScanMode::v2(true);
    let file = file()?;
    let conn = connection()?;
    let (reads, elsewhere) = (
        NATIVE_IO_STATS.reads.load(Ordering::Relaxed),
        NATIVE_IO_STATS.reads_elsewhere.load(Ordering::Relaxed),
    );
    assert_eq!(sum(&conn, &file)?, expected_sum());
    assert!(NATIVE_IO_STATS.reads.load(Ordering::Relaxed) > reads);
    assert!(NATIVE_IO_STATS.reads_elsewhere.load(Ordering::Relaxed) > elsewhere);
    Ok(())
}

/// With native I/O off, a V2 scan reads through `IoStream` and runs no DuckDB read task.
#[test]
fn the_stream_fallback_runs_no_duckdb_read_task() -> Result<()> {
    let _mode = ScanMode::v2(false);
    let file = file()?;
    let conn = connection()?;
    let reads = NATIVE_IO_STATS.reads.load(Ordering::Relaxed);
    assert_eq!(sum(&conn, &file)?, expected_sum());
    assert_eq!(NATIVE_IO_STATS.reads.load(Ordering::Relaxed), reads);
    Ok(())
}

/// A read that DuckDB's file system fails fails the query. The file's footer is cached by the
/// first query, so the second opens it and fails only when it reads the truncated data.
#[test]
fn a_failed_read_fails_the_query() -> Result<()> {
    let _mode = ScanMode::v2(true);
    let file = file()?;
    let conn = connection()?;
    assert_eq!(sum(&conn, &file)?, expected_sum());

    OpenOptions::new()
        .write(true)
        .open(file.path())?
        .set_len(64)?;
    let error = sum(&conn, &file).expect_err("a scan of a truncated file succeeded");
    // DuckDB's file system reports the short read.
    assert!(
        error.to_string().contains("Could not read enough bytes"),
        "{error}"
    );
    Ok(())
}
