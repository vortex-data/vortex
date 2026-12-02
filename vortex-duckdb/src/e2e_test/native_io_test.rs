// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! V2 scans whose reads run as DuckDB async tasks through DuckDB's file system.

use std::fs::OpenOptions;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::Ordering;

use anyhow::Result;
use num_traits::AsPrimitive;
use parking_lot::MutexGuard;
use tempfile::NamedTempFile;
use tempfile::TempDir;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;

use super::lock_scan_mode;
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
        let lock = lock_scan_mode();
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
    write(path.path(), 0..ROWS)?;
    Ok(path)
}

/// Writes the values of `x` for `rows` to a file at `path`.
fn write(path: &Path, rows: Range<i64>) -> Result<()> {
    let array = StructArray::try_from_iter([(
        "x",
        rows.map(value).collect::<PrimitiveArray>().into_array(),
    )])?;
    RUNTIME.block_on(async {
        let mut file = async_fs::File::create(path).await?;
        SESSION
            .write_options()
            .write(&mut file, array.into_array().to_array_stream())
            .await?;
        anyhow::Ok(())
    })
}

/// `files` files of `rows` values of `x` each, in one directory.
fn files(files: i64, rows: i64) -> Result<TempDir> {
    let dir = TempDir::new()?;
    for file in 0..files {
        write(
            &dir.path().join(format!("{file:04}.vortex")),
            file * rows..(file + 1) * rows,
        )?;
    }
    Ok(dir)
}

fn sum(conn: &Connection, file: &NamedTempFile) -> Result<i64> {
    query_one(
        conn,
        &format!(
            "SELECT sum(x)::BIGINT FROM '{}' WHERE x % 3 = 0",
            file.path().to_string_lossy()
        ),
    )
}

/// The one BIGINT that `query` returns.
fn query_one(conn: &Connection, query: &str) -> Result<i64> {
    let result = conn.query(query)?;
    let mut chunk = result
        .into_iter()
        .next()
        .expect("the query returns a chunk");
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

/// Threads whose reads are all in flight on other tasks park their DuckDB tasks, holding no
/// thread, and the reads completing reschedule each of them.
#[test]
fn waiting_scans_park_their_duckdb_tasks() -> Result<()> {
    let _mode = ScanMode::v2(true);
    let file = file()?;
    let conn = connection()?;
    let parked = NATIVE_IO_STATS.parked.load(Ordering::Relaxed);
    // Whether a thread finds every read in flight depends on timing, so the scan repeats until
    // one parks; every scan must still be correct.
    for _ in 0..20 {
        assert_eq!(sum(&conn, &file)?, expected_sum());
        if NATIVE_IO_STATS.parked.load(Ordering::Relaxed) > parked {
            return Ok(());
        }
    }
    panic!("no scan parked in 20 queries");
}

/// In DuckDB's synchronous scan mode a scan cannot park, so it waits on its own thread.
#[test]
fn a_synchronous_scan_waits_on_its_thread() -> Result<()> {
    let _mode = ScanMode::v2(true);
    let file = file()?;
    for threads in [1, 4] {
        let conn = connection()?;
        conn.query(&format!("SET threads = {threads}"))?;
        conn.query("SET debug_physical_table_scan_execution_strategy = 'SYNCHRONOUS'")?;
        assert_eq!(sum(&conn, &file)?, expected_sum());
    }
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

/// A scan of many files keeps few of them open: idle handles beyond the cap close.
#[test]
fn a_scan_of_many_files_keeps_few_open() -> Result<()> {
    const FILES: i64 = 200;
    const ROWS_PER_FILE: i64 = 100_000;
    let _mode = ScanMode::v2(true);
    let dir = files(FILES, ROWS_PER_FILE)?;
    let conn = connection()?;
    let reads = NATIVE_IO_STATS.reads.load(Ordering::Relaxed);
    let glob = dir.path().join("*.vortex");
    let sum = query_one(
        &conn,
        &format!(
            "SELECT sum(x)::BIGINT FROM '{}' WHERE x % 3 = 0",
            glob.to_string_lossy()
        ),
    )?;
    let expected: i64 = (0..FILES * ROWS_PER_FILE)
        .map(value)
        .filter(|x| x % 3 == 0)
        .sum();
    assert_eq!(sum, expected);
    assert!(NATIVE_IO_STATS.reads.load(Ordering::Relaxed) >= reads + FILES as u64);
    let peak = NATIVE_IO_STATS.peak_open_files.load(Ordering::Relaxed);
    assert!(peak < 96, "{peak} files were open at once");
    drop(conn);
    assert_eq!(NATIVE_IO_STATS.open_files.load(Ordering::Relaxed), 0);
    Ok(())
}

/// A row limit over many files ends the scan with reads in flight, and the query still
/// returns, releasing every file.
#[test]
fn a_limit_over_many_files_ends_with_reads_in_flight() -> Result<()> {
    let _mode = ScanMode::v2(true);
    let dir = files(50, 100_000)?;
    let conn = connection()?;
    let glob = dir.path().join("*.vortex");
    let rows = query_one(
        &conn,
        &format!(
            "SELECT count(*)::BIGINT FROM (SELECT x FROM '{}' LIMIT 10)",
            glob.to_string_lossy()
        ),
    )?;
    assert_eq!(rows, 10);
    drop(conn);
    assert_eq!(NATIVE_IO_STATS.open_files.load(Ordering::Relaxed), 0);
    Ok(())
}
