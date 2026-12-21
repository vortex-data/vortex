// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! EXPERIMENT: compares ways of running a `LIMIT` on the V2 scan.
//!
//! Writes one file to memory and opens it through a reader that behaves like an object store:
//! it coalesces nearby reads as one does, each read waits for its first byte, and its bytes
//! then arrive no faster than one connection carries them, nor than the link all reads share.
//! Then runs each scenario (a filter selectivity and a limit) under each variant, with one or
//! many queries at once, and prints the work each did: time to the last wanted row, CPU time,
//! the chunks and rows filtered, the rows projected, and the ranged reads issued.
//!
//! Environment: `ROWS` (default 8M), `REPS` (5), `CONC` (chunks in flight per query, comma
//! list, default `32`), `SHARED` (when set, the chunks in flight all queries share instead),
//! `QUERIES` (queries run at once, comma list, default `1`), `DELAY_MS` (comma list of
//! first-byte latencies, default `30`; `0` is a local read with no waits), `MIBPS` (throughput
//! of one connection, default 100), `LINK_MIBPS` (throughput of the shared link, default
//! unlimited), `SCEN` and `ONLY` (`|`-separated scenario and variant names to run), `TAIL_PCT`
//! and `TAIL_MS` (the share of reads that take that much longer).

#![expect(clippy::unwrap_used, clippy::cast_possible_truncation)]

use std::env;
use std::fs;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::TryStreamExt;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_expr::and;
use vortex_expr::col;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::v2::ScanDriver;
use vortex_io::CoalesceConfig;
use vortex_io::VortexReadAt;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::scan::v2::ScanBuilder;
use vortex_layout::session::LayoutSession;
use vortex_scan::execution::driver::ChunkBudget;
use vortex_scan::execution::driver::RampPolicy;
use vortex_scan::execution::limit::probe;
use vortex_scan::prepare::ScanBuilder as EngineScanBuilder;
use vortex_session::VortexSession;

/// The values of the filter column are uniform in `0..FILTER_DOMAIN`.
const FILTER_DOMAIN: u32 = 1_000_000;
const WRITE_CHUNK: u64 = 65_536;

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// `id` is the row number, `r` is uniform noise no zone map can prune, and `payload` is a wide
/// column that makes projecting a row cost more than filtering it.
async fn write_file(session: &VortexSession, rows: u64) -> VortexResult<ByteBuffer> {
    let chunks = (0..rows.div_ceil(WRITE_CHUNK)).map(|chunk| {
        let range = chunk * WRITE_CHUNK..((chunk + 1) * WRITE_CHUNK).min(rows);
        let id = PrimitiveArray::from_iter(range.clone()).into_array();
        let r = PrimitiveArray::from_iter(
            range
                .clone()
                .map(|row| (mix(row) % u64::from(FILTER_DOMAIN)) as u32),
        )
        .into_array();
        let payload = VarBinViewArray::from_iter_str(
            range.map(|row| format!("{:016x}{:016x}", mix(row ^ 0xABCD), mix(row ^ 0x1234))),
        )
        .into_array();
        StructArray::from_fields(&[("id", id), ("r", r), ("payload", payload)])
            .unwrap()
            .into_array()
    });
    let array = ChunkedArray::from_iter(chunks).into_array();
    let mut buf = ByteBufferMut::empty();
    session
        .write_options()
        .disable_editions()
        .write(&mut buf, array.to_array_stream())
        .await?;
    println!("file: {rows} rows, {:.1} MiB", buf.len() as f64 / 1048576.0);
    Ok(buf.freeze())
}

/// The latency of the store, and the reads issued to it.
#[derive(Clone)]
struct Store(Arc<StoreState>);

struct StoreState {
    /// Microseconds before the first byte of a read.
    latency_us: AtomicU64,
    /// Microseconds per MiB on one connection.
    per_mib_us: AtomicU64,
    /// Microseconds per MiB on the link every read shares, or zero for no shared limit.
    link_per_mib_us: AtomicU64,
    /// When the shared link is next free.
    link_free: Mutex<Instant>,
    /// The share of reads, in percent, that take `tail_us` longer.
    tail_pct: AtomicU64,
    tail_us: AtomicU64,
    issued: AtomicU64,
    reads: AtomicU64,
    bytes: AtomicU64,
    finished: AtomicU64,
    active: AtomicU64,
}

impl Store {
    fn new() -> Self {
        Self(Arc::new(StoreState {
            latency_us: AtomicU64::new(0),
            per_mib_us: AtomicU64::new(0),
            link_per_mib_us: AtomicU64::new(0),
            link_free: Mutex::new(Instant::now()),
            tail_pct: AtomicU64::new(0),
            tail_us: AtomicU64::new(0),
            issued: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            finished: AtomicU64::new(0),
            active: AtomicU64::new(0),
        }))
    }

    fn take(&self) -> (u64, u64, u64) {
        (
            self.0.reads.swap(0, Ordering::Relaxed),
            self.0.finished.swap(0, Ordering::Relaxed),
            self.0.bytes.swap(0, Ordering::Relaxed),
        )
    }

    /// Waits for the reads a scan left behind, so they are counted against it.
    async fn drain(&self) {
        while self.0.active.load(Ordering::Relaxed) > 0 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A read in progress.
struct Active(Store);

impl Drop for Active {
    fn drop(&mut self) {
        self.0.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The bytes of one turn on the shared link.
const QUANTUM: u64 = 1 << 20;

/// Reads the file as an object store would serve it: nearby reads coalesce, many run at once,
/// each waits for its first byte, and its bytes then arrive no faster than one connection
/// carries them, nor than its turns on the link every read shares. Counts a read when it is
/// first polled, so a read the scan dropped before it was issued is not counted.
#[derive(Clone)]
struct RemoteReader {
    bytes: ByteBuffer,
    store: Store,
}

impl VortexReadAt for RemoteReader {
    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        Some(CoalesceConfig::object_storage())
    }

    fn concurrency(&self) -> usize {
        192
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.bytes.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let read = self.bytes.read_at(offset, length, alignment);
        let store = self.store.clone();
        async move {
            let state = &store.0;
            state.reads.fetch_add(1, Ordering::Relaxed);
            state.bytes.fetch_add(length as u64, Ordering::Relaxed);
            state.active.fetch_add(1, Ordering::Relaxed);
            let _active = Active(store.clone());
            let mut latency = state.latency_us.load(Ordering::Relaxed);
            if latency > 0 {
                if mix(state.issued.fetch_add(1, Ordering::Relaxed)) % 100
                    < state.tail_pct.load(Ordering::Relaxed)
                {
                    latency += state.tail_us.load(Ordering::Relaxed);
                }
                tokio::time::sleep(Duration::from_micros(latency)).await;
                let per_mib = state.per_mib_us.load(Ordering::Relaxed);
                let link_per_mib = state.link_per_mib_us.load(Ordering::Relaxed);
                let mut left = length as u64;
                while left > 0 {
                    let quantum = left.min(QUANTUM);
                    let now = Instant::now();
                    let mut done = now + Duration::from_micros(per_mib * quantum / QUANTUM);
                    if link_per_mib > 0 {
                        let mut free = state.link_free.lock().unwrap();
                        let start = (*free).max(now);
                        *free = start + Duration::from_micros(link_per_mib * quantum / QUANTUM);
                        done = done.max(*free);
                    }
                    tokio::time::sleep_until(done.into()).await;
                    left -= quantum;
                }
            }
            let bytes = read.await;
            state.finished.fetch_add(1, Ordering::Relaxed);
            bytes
        }
        .boxed()
    }
}

#[derive(Clone, Copy)]
struct Scenario {
    name: &'static str,
    /// Keeps the rows whose `r` is among `keep` values in the middle of its domain, which no
    /// zone's minimum or maximum rules out, or every row.
    keep: Option<u32>,
    limit: u64,
    /// Projects only `id`, so the filter and the projection are narrow and chunks are 1M rows,
    /// where projecting every column gives chunks of 131K rows.
    narrow: bool,
}

#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    /// Whether the scan knows the limit. Without it the consumer stops reading after its rows.
    budget: bool,
    /// Whether the driver ends the stream at the last row.
    stop: bool,
    /// Whether a chunk's filter announces its projection's segments.
    announce: bool,
    /// How a limited scan widens the chunks it has started.
    ramp: Option<RampPolicy>,
    /// Whether a limited scan starts with small chunks.
    chunk_ramp: bool,
}

const fn variant(name: &'static str) -> Variant {
    Variant {
        name,
        budget: true,
        stop: true,
        announce: true,
        ramp: None,
        chunk_ramp: false,
    }
}

const fn ramp(initial: usize, factor: usize, guided: bool) -> Option<RampPolicy> {
    Some(RampPolicy {
        initial,
        factor,
        guided,
    })
}

const VARIANTS: &[Variant] = &[
    Variant {
        budget: false,
        stop: false,
        ..variant("today")
    },
    Variant {
        budget: false,
        stop: false,
        announce: false,
        ..variant("today, no-announce")
    },
    Variant {
        stop: false,
        ..variant("budget")
    },
    variant("budget+stop"),
    Variant {
        announce: false,
        ..variant("budget+stop, no-announce")
    },
    Variant {
        ramp: ramp(1, 2, false),
        ..variant("ramp 1 x2")
    },
    Variant {
        ramp: ramp(1, 4, false),
        ..variant("ramp 1 x4")
    },
    Variant {
        ramp: ramp(2, 4, false),
        ..variant("ramp 2 x4")
    },
    Variant {
        ramp: ramp(1, 8, true),
        ..variant("guided 1")
    },
    Variant {
        ramp: ramp(2, 8, true),
        ..variant("guided 2")
    },
    Variant {
        chunk_ramp: true,
        ..variant("chunk-ramp")
    },
    Variant {
        ramp: ramp(1, 8, true),
        chunk_ramp: true,
        ..variant("chunk-ramp+guided 1")
    },
    Variant {
        ramp: ramp(1, 8, true),
        announce: false,
        ..variant("guided 1, no-announce")
    },
];

/// What one query saw.
#[derive(Clone, Copy)]
struct Query {
    /// Until the consumer held the limit's rows, or the stream ended.
    to_rows: Duration,
    rows: u64,
}

/// The work of a round of queries run at once.
#[derive(Default, Clone, Copy)]
struct Measured {
    /// The median and the slowest query's milliseconds to its rows.
    median_ms: f64,
    slowest_ms: f64,
    /// Milliseconds until every query had ended.
    wall_ms: f64,
    /// CPU milliseconds the process spent, per query.
    cpu_ms: f64,
    rows: u64,
    filter_chunks: u64,
    filter_rows: u64,
    projected_rows: u64,
    reads: u64,
    mib: f64,
}

/// How the queries of a round share the chunks in flight.
#[derive(Clone)]
enum Slots {
    /// Each query runs this many chunks at once.
    Own(usize),
    /// Every query takes its chunks from one budget, as the partitions of a DataFusion scan do.
    Shared(ChunkBudget),
}

async fn query(
    session: VortexSession,
    file: VortexFile,
    scenario: Scenario,
    variant: Variant,
    slots: Slots,
) -> VortexResult<Query> {
    let mut scan_file = file.scan_file();
    scan_file.cache = None;

    let filter = scenario
        .keep
        .map(|keep| {
            let low = FILTER_DOMAIN / 2 - keep / 2;
            and(gt_eq(col("r"), lit(low)), lt(col("r"), lit(low + keep))).bind(file.dtype())
        })
        .transpose()?;
    let mut builder = ScanBuilder::new(session, scan_file).with_some_filter(filter);
    if scenario.narrow {
        builder = builder.with_projection(col("id").bind(file.dtype())?);
    }
    let mut builder = EngineScanBuilder::from(builder).with_projection_announce(variant.announce);
    if variant.budget {
        builder = builder
            .with_limit(scenario.limit)
            .with_chunk_ramp(variant.chunk_ramp);
    }
    let start = Instant::now();
    let scan = builder.prepare_async().await?;
    let driver = match slots {
        Slots::Own(concurrency) => ScanDriver::new(TokioRuntime::current(), concurrency, false),
        Slots::Shared(budget) => ScanDriver::with_budget(TokioRuntime::current(), budget, false),
    }
    .with_limit_stop(variant.stop)
    .with_limit_ramp(variant.ramp);

    let mut stream = driver.run_prepared(scan, Ok);
    let mut rows = 0u64;
    let mut to_rows = None;
    while let Some(batch) = stream.try_next().await? {
        rows += batch.len() as u64;
        if rows >= scenario.limit && to_rows.is_none() {
            to_rows = Some(start.elapsed());
            if !variant.budget {
                break;
            }
        }
    }
    drop(stream);
    Ok(Query {
        to_rows: to_rows.unwrap_or_else(|| start.elapsed()),
        rows,
    })
}

/// The nanoseconds of CPU every thread of the process has used.
fn cpu_ns() -> u64 {
    fs::read_dir("/proc/self/task")
        .unwrap()
        .filter_map(|task| {
            let stat = fs::read_to_string(task.ok()?.path().join("schedstat")).ok()?;
            stat.split_whitespace().next()?.parse::<u64>().ok()
        })
        .sum()
}

/// Runs `files.len()` queries at once, one on each file handle.
async fn round(
    session: &VortexSession,
    files: &[VortexFile],
    store: &Store,
    scenario: Scenario,
    variant: Variant,
    slots: &Slots,
) -> VortexResult<Measured> {
    let _ = probe::take();
    let _ = store.take();
    let cpu = cpu_ns();
    let start = Instant::now();
    let tasks = files
        .iter()
        .map(|file| {
            tokio::spawn(query(
                session.clone(),
                file.clone(),
                scenario,
                variant,
                slots.clone(),
            ))
        })
        .collect::<Vec<_>>();
    let mut queries = Vec::with_capacity(tasks.len());
    for task in tasks {
        queries.push(task.await.unwrap()?);
    }
    let wall = start.elapsed();
    // Let the reads the scans left behind finish, so they are counted against this round.
    store.drain().await;
    let cpu = cpu_ns() - cpu;

    let (filter_chunks, filter_rows, projected_rows) = probe::take();
    let (reads, _, bytes) = store.take();
    let count = queries.len() as u64;
    let mut times = queries
        .iter()
        .map(|query| query.to_rows.as_secs_f64() * 1e3)
        .collect::<Vec<_>>();
    times.sort_by(f64::total_cmp);
    Ok(Measured {
        median_ms: times[times.len() / 2],
        slowest_ms: times[times.len() - 1],
        wall_ms: wall.as_secs_f64() * 1e3,
        cpu_ms: cpu as f64 / 1e6 / count as f64,
        rows: queries.iter().map(|query| query.rows).sum::<u64>() / count,
        filter_chunks: filter_chunks / count,
        filter_rows: filter_rows / count,
        projected_rows: projected_rows / count,
        reads: reads / count,
        mib: bytes as f64 / 1048576.0 / count as f64,
    })
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn summarize(runs: &[Measured]) -> Measured {
    let mean = |f: fn(&Measured) -> u64| runs.iter().map(f).sum::<u64>() / runs.len() as u64;
    let mid = |f: fn(&Measured) -> f64| median(runs.iter().map(f).collect());
    Measured {
        median_ms: mid(|run| run.median_ms),
        slowest_ms: mid(|run| run.slowest_ms),
        wall_ms: mid(|run| run.wall_ms),
        cpu_ms: mid(|run| run.cpu_ms),
        rows: mean(|run| run.rows),
        filter_chunks: mean(|run| run.filter_chunks),
        filter_rows: mean(|run| run.filter_rows),
        projected_rows: mean(|run| run.projected_rows),
        reads: mean(|run| run.reads),
        mib: mid(|run| run.mib),
    }
}

fn env_list(name: &str, default: &str) -> Vec<u64> {
    env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .map(|value| value.trim().parse().unwrap())
        .collect()
}

/// Whether `name` is one of the `|`-separated names of the variable, or it is unset.
fn selected(variable: &str, name: &str) -> bool {
    env::var(variable)
        .map(|only| only.split('|').any(|part| name == part))
        .unwrap_or(true)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> VortexResult<()> {
    let rows = env_list("ROWS", "8000000")[0];
    let reps = env_list("REPS", "5")[0] as usize;
    let concurrencies = env_list("CONC", "32");
    let delays = env_list("DELAY_MS", "30");
    let mibps = env_list("MIBPS", "100")[0];
    let link_mibps = env_list("LINK_MIBPS", "0")[0];
    let query_counts = env_list("QUERIES", "1");
    let shared = env_list("SHARED", "0")[0] as usize;
    let tail_pct = env_list("TAIL_PCT", "0")[0];
    let tail_ms = env_list("TAIL_MS", "0")[0];

    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with_tokio();
    vortex_file::register_default_encodings(&session);
    vortex_functions::initialize(&session);
    let store = Store::new();
    // One handle for each query run at once, so no two queries share a read.
    let bytes = write_file(&session, rows).await?;
    let mut files = Vec::new();
    for _ in 0..*query_counts.iter().max().unwrap() {
        let reader = RemoteReader {
            bytes: bytes.clone(),
            store: store.clone(),
        };
        files.push(session.open_options().open_read(reader).await?);
    }

    let scenario = |name, keep, limit, narrow| Scenario {
        name,
        keep,
        limit,
        narrow,
    };
    let scenarios = [
        scenario("unfiltered, limit 10", None, 10, false),
        scenario("unfiltered, limit 100k", None, 100_000, false),
        scenario("keeps 50%, limit 10", Some(FILTER_DOMAIN / 2), 10, false),
        scenario("keeps 1%, limit 10", Some(FILTER_DOMAIN / 100), 10, false),
        scenario("keeps 1%, limit 10k", Some(FILTER_DOMAIN / 100), 10_000, false),
        scenario("keeps 1e-5, limit 10", Some(10), 10, false),
        scenario("keeps 1e-6, limit 10, fills late", Some(1), 10, false),
        scenario("keeps 1e-6, limit 1000, never fills", Some(1), 1000, false),
        scenario("narrow: keeps 50%, limit 10", Some(FILTER_DOMAIN / 2), 10, true),
        scenario("narrow: keeps 1e-5, limit 10", Some(10), 10, true),
        scenario("narrow: keeps 1e-6, limit 10, fills late", Some(1), 10, true),
    ];

    for &delay_ms in &delays {
        let state = &store.0;
        let remote = delay_ms > 0;
        state.latency_us.store(delay_ms * 1000, Ordering::Relaxed);
        state
            .per_mib_us
            .store(1_000_000 / mibps, Ordering::Relaxed);
        state.link_per_mib_us.store(
            if link_mibps > 0 { 1_000_000 / link_mibps } else { 0 },
            Ordering::Relaxed,
        );
        state.tail_pct.store(tail_pct, Ordering::Relaxed);
        state.tail_us.store(tail_ms * 1000, Ordering::Relaxed);
        for &concurrency in &concurrencies {
            for &queries in &query_counts {
                let slots = match shared {
                    0 => Slots::Own(concurrency as usize),
                    chunks => Slots::Shared(ChunkBudget::new(chunks)),
                };
                let store_name = match (remote, link_mibps) {
                    (false, _) => "local reads".to_string(),
                    (true, 0) => format!("{delay_ms} ms to first byte"),
                    (true, link) => format!("{delay_ms} ms to first byte, {link} MiB/s link"),
                };
                let slots_name = match shared {
                    0 => format!("{concurrency} chunks in flight each"),
                    chunks => format!("{chunks} chunks in flight shared"),
                };
                println!("\n## {queries} queries at once, {store_name}, {slots_name}\n");
                println!(
                    "| scenario | variant | rows | median ms | slowest ms | all done ms | \
                     cpu ms | filter chunks | filter rows | projected rows | reads | MiB |"
                );
                println!("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|");
                for scenario in scenarios {
                    if !selected("SCEN", scenario.name) {
                        continue;
                    }
                    for &variant in VARIANTS {
                        if !selected("ONLY", variant.name) {
                            continue;
                        }
                        let mut runs = Vec::with_capacity(reps);
                        for _ in 0..reps {
                            runs.push(
                                round(
                                    &session,
                                    &files[..queries as usize],
                                    &store,
                                    scenario,
                                    variant,
                                    &slots,
                                )
                                .await?,
                            );
                        }
                        let run = summarize(&runs);
                        println!(
                            "| {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} | {:.1} |",
                            scenario.name,
                            variant.name,
                            run.rows,
                            run.median_ms,
                            run.slowest_ms,
                            run.wall_ms,
                            run.cpu_ms,
                            run.filter_chunks,
                            run.filter_rows,
                            run.projected_rows,
                            run.reads,
                            run.mib,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
