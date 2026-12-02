// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `vortex_table_scan`, one V2 scan over many files, against `read_vortex`.

use std::ops::Range;
use std::path::Path;
use std::sync::atomic::Ordering;

use anyhow::Result;
use num_traits::AsPrimitive;
use parking_lot::MutexGuard;
use rstest::rstest;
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
use crate::file_reader::V2_SCANS_OPENED;
use crate::native_io::NATIVE_IO_STATS;

/// More files than the connection's threads, so threads cross files.
const FILES: i64 = 7;
const ROWS_PER_FILE: i64 = 30_000;
const THREADS: usize = 3;

/// Selects the scan mode for one test, restoring it after.
struct ScanMode {
    previous: (bool, bool),
    _lock: MutexGuard<'static, ()>,
}

impl ScanMode {
    fn new(scan_v2: bool, native_io: bool) -> Self {
        let lock = lock_scan_mode();
        let previous = (crate::scan_v2(), crate::native_io());
        crate::set_scan_v2(scan_v2);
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
    crate::initialize(&db)?;
    let conn = db.connect()?;
    conn.query(&format!("SET threads = {THREADS}"))?;
    Ok(conn)
}

/// Files of rows `x`, `y = x * 7919 % 1_000_003` and `z = -x`, in one directory.
fn table() -> Result<TempDir> {
    let dir = TempDir::new()?;
    for file in 0..FILES {
        let rows = file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE;
        write(&dir.path().join(format!("{file:02}.vortex")), rows)?;
    }
    Ok(dir)
}

fn write(path: &Path, rows: Range<i64>) -> Result<()> {
    write_array(
        path,
        StructArray::try_from_iter([
            ("x", rows.clone().collect::<PrimitiveArray>().into_array()),
            (
                "y",
                rows.clone()
                    .map(|x| (x * 7919) % 1_000_003)
                    .collect::<PrimitiveArray>()
                    .into_array(),
            ),
            (
                "z",
                rows.map(|x| -x).collect::<PrimitiveArray>().into_array(),
            ),
        ])?,
    )
}

fn write_array(path: &Path, array: StructArray) -> Result<()> {
    RUNTIME.block_on(async {
        let mut file = async_fs::File::create(path).await?;
        SESSION
            .write_options()
            .write(&mut file, array.into_array().to_array_stream())
            .await?;
        anyhow::Ok(())
    })
}

/// Every row of `query`, whose columns are all BIGINT.
fn rows(conn: &Connection, query: &str) -> Result<Vec<Vec<i64>>> {
    let result = conn.query(query)?;
    let mut rows = Vec::new();
    for mut chunk in result {
        let len: usize = chunk.len().as_();
        let columns = chunk.column_count();
        let columns = (0..columns)
            .map(|column| unsafe { chunk.get_vector_mut(column).as_slice_mut::<i64>(len) }.to_vec())
            .collect::<Vec<_>>();
        rows.extend((0..len).map(|row| columns.iter().map(|column| column[row]).collect()));
    }
    Ok(rows)
}

/// The same rows from both functions, for a projection, a filter on a column the query does not
/// return, and counts that read no column; read as DuckDB tasks or through `IoStream`, and in
/// DuckDB's synchronous mode, where a scan cannot park.
#[rstest]
#[case::native_io(true, false)]
#[case::stream_io(false, false)]
#[case::native_io_synchronous(true, true)]
fn reads_the_rows_read_vortex_reads(
    #[case] native_io: bool,
    #[case] synchronous: bool,
) -> Result<()> {
    let _mode = ScanMode::new(true, native_io);
    let dir = table()?;
    let glob = dir.path().join("*.vortex");
    let glob = glob.to_string_lossy();
    let conn = connection()?;
    if synchronous {
        conn.query("SET debug_physical_table_scan_execution_strategy = 'SYNCHRONOUS'")?;
    }
    let queries = [
        "SELECT x, z FROM {scan}('{glob}') WHERE y % 3 = 0 AND x > 1000 ORDER BY x",
        "SELECT z FROM {scan}('{glob}') WHERE x BETWEEN 45000 AND 155000 ORDER BY z",
        "SELECT count(*)::BIGINT FROM {scan}('{glob}')",
        "SELECT count(*)::BIGINT FROM {scan}('{glob}') WHERE y % 5 = 1",
    ];
    let mut native_reads = 0;
    for query in queries {
        let query = |scan: &str| query.replace("{scan}", scan).replace("{glob}", &glob);
        let expected = rows(&conn, &query("read_vortex"))?;
        let reads = NATIVE_IO_STATS.reads.load(Ordering::Relaxed);
        let actual = rows(&conn, &query("vortex_table_scan"))?;
        native_reads += NATIVE_IO_STATS.reads.load(Ordering::Relaxed) - reads;
        assert!(!expected.is_empty(), "{}", query("read_vortex"));
        assert_eq!(actual, expected, "{}", query("vortex_table_scan"));
    }
    assert_eq!(native_reads > 0, native_io);
    assert_eq!(
        rows(
            &conn,
            &format!("SELECT count(*)::BIGINT FROM vortex_table_scan('{glob}')")
        )?,
        [[FILES * ROWS_PER_FILE]]
    );
    Ok(())
}

/// A file whose dtype is not the table's, found only when a worker opens it, fails the query
/// while other workers wait on files still opening.
#[rstest]
#[case::native_io(true, false)]
#[case::stream_io(false, false)]
#[case::native_io_synchronous(true, true)]
fn a_file_of_another_dtype_fails_the_query(
    #[case] native_io: bool,
    #[case] synchronous: bool,
) -> Result<()> {
    let _mode = ScanMode::new(true, native_io);
    let dir = table()?;
    let other = StructArray::try_from_iter([(
        "w",
        (0..ROWS_PER_FILE).collect::<PrimitiveArray>().into_array(),
    )])?;
    write_array(&dir.path().join("99.vortex"), other)?;
    let glob = dir.path().join("*.vortex");
    let conn = connection()?;
    if synchronous {
        conn.query("SET debug_physical_table_scan_execution_strategy = 'SYNCHRONOUS'")?;
    }
    let error = rows(
        &conn,
        &format!(
            "SELECT sum(x)::BIGINT FROM vortex_table_scan('{}')",
            glob.to_string_lossy()
        ),
    )
    .expect_err("a file of another dtype fails the scan");
    assert!(
        error
            .to_string()
            .contains("does not have the table's dtype"),
        "{error}"
    );
    Ok(())
}

/// A table scan is one `Work` for every file and thread; `read_vortex` opens one per file.
#[test]
fn opens_one_scan_for_the_table() -> Result<()> {
    let _mode = ScanMode::new(true, true);
    let dir = table()?;
    let glob = dir.path().join("*.vortex");
    let glob = glob.to_string_lossy();
    let conn = connection()?;
    let sum = |scan: &str| -> Result<(Vec<Vec<i64>>, u64)> {
        let before = V2_SCANS_OPENED.load(Ordering::Relaxed);
        let rows = rows(
            &conn,
            &format!("SELECT sum(x)::BIGINT FROM {scan}('{glob}') WHERE y % 3 = 0"),
        )?;
        Ok((rows, V2_SCANS_OPENED.load(Ordering::Relaxed) - before))
    };
    let (table_rows, table_scans) = sum("vortex_table_scan")?;
    let (file_rows, file_scans) = sum("read_vortex")?;
    assert_eq!(table_rows, file_rows);
    assert_eq!(table_scans, 1);
    assert_eq!(file_scans, FILES as u64);
    Ok(())
}
