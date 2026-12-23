// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Multi-threaded `benchfmt` benchmarks for the global [`Id`] string interner.
//!
//! Uses `ProcessAlloc` to aggregate heap allocations across worker threads and reports inverse
//! aggregate throughput (`ns/op = wall_time / total_ops`), matching Go's `testing.B.RunParallel`
//! (lower means higher throughput). Run `IdMixedRead99Write1/*` with `-benchtime 1x -count 1`
//! (without `-benchmem`) in a fresh process per epoch; it reports `B/write` and `allocs/write`
//! because fractional `B/op` overrides truncate to integers.
//!
//! Recommended CLI invocation:
//! ```sh
//! cargo run --manifest-path benchmarks/interner-bench/Cargo.toml --release --bin interner_mt -- \
//!     -bench 'IdNewHitParallel/threads=4' --exact -benchtime 500ms -count 6 -cpu 4 -benchmem
//! cargo run --manifest-path benchmarks/interner-bench/Cargo.toml --release --bin interner_mt -- \
//!     -bench 'IdMixedRead99Write1/threads=4' --exact -benchtime 1x -count 1 -cpu 4
//! ```

#![expect(clippy::disallowed_methods, reason = "benchmarking interner directly")]

use std::hint::black_box;
use std::sync::Barrier;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use benchfmt::Bencher;
use benchfmt::ProcessAlloc;
use benchfmt::Suite;
use vortex_session::registry::Id;

#[global_allocator]
static ALLOC: ProcessAlloc = ProcessAlloc::new();

const WARM_N: usize = 300;
const BATCH: usize = 65_536;
const MIXED_ROUNDS: usize = 1_000;
const MIXED_HITS_PER_ROUND: usize = 99;
const MIXED_OPS_PER_THREAD: usize = MIXED_ROUNDS * (MIXED_HITS_PER_ROUND + 1);

struct WarmFixture {
    dyn_strings: Vec<String>,
    ids: Vec<Id>,
}

static WARM: OnceLock<WarmFixture> = OnceLock::new();

fn make_name(prefix: &str, idx: usize) -> String {
    match idx % 3 {
        0 => format!("{prefix}.enc_{idx:04}"),
        1 => format!("{prefix}.decimal_parts_{idx:04}.v2"),
        _ => format!("{prefix}.scalar.fn.compute_{idx:04}.v1"),
    }
}

fn warm_fixture() -> &'static WarmFixture {
    WARM.get_or_init(|| {
        let dyn_strings: Vec<String> = (0..WARM_N)
            .map(|idx| make_name("vortex.warm", idx))
            .collect();
        let ids: Vec<Id> = dyn_strings
            .iter()
            .map(|name| Id::new(name.as_str()))
            .collect();
        WarmFixture { dyn_strings, ids }
    })
}

fn run_parallel_batches<F>(bencher: &mut Bencher<'_>, threads: usize, op: F)
where
    F: Fn(usize) + Sync,
{
    if threads == 1 {
        let mut iters = 0u64;
        bencher.report_allocs();
        bencher.reset_timer();
        let start = Instant::now();
        while bencher.keep_running() {
            op(0);
            iters += 1;
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        let total_ops = (iters as f64) * (BATCH as f64);
        bencher.report_metric(elapsed_ns / total_ops, "ns/op");
        return;
    }

    let start_barrier = Barrier::new(threads);
    let end_barrier = Barrier::new(threads);
    let stop = AtomicBool::new(false);

    thread::scope(|scope| {
        for tid in 1..threads {
            let start_barrier = &start_barrier;
            let end_barrier = &end_barrier;
            let stop = &stop;
            let op = &op;
            scope.spawn(move || {
                loop {
                    start_barrier.wait();
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    op(tid);
                    end_barrier.wait();
                }
            });
        }

        let mut iters = 0usize;
        bencher.report_allocs();
        bencher.reset_timer();
        let start = Instant::now();
        while bencher.keep_running() {
            start_barrier.wait();
            op(0);
            end_barrier.wait();
            iters += 1;
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        stop.store(true, Ordering::Release);
        start_barrier.wait();

        let total_ops = (iters as f64) * (threads as f64) * (BATCH as f64);
        bencher.report_metric(elapsed_ns / total_ops, "ns/op");
    });
}

fn bench_new_hit_parallel(bencher: &mut Bencher<'_>, threads: usize) {
    let fix = warm_fixture();
    let len = fix.dyn_strings.len();
    run_parallel_batches(bencher, threads, |tid| {
        let mut idx = (tid * 37) % len;
        for _ in 0..BATCH {
            black_box(Id::new(black_box(fix.dyn_strings[idx].as_str())));
            idx += 1;
            if idx == len {
                idx = 0;
            }
        }
    });
}

fn bench_as_str_parallel(bencher: &mut Bencher<'_>, threads: usize) {
    let fix = warm_fixture();
    let len = fix.ids.len();
    run_parallel_batches(bencher, threads, |tid| {
        let mut idx = (tid * 37) % len;
        for _ in 0..BATCH {
            black_box(black_box(fix.ids[idx]).as_str());
            idx += 1;
            if idx == len {
                idx = 0;
            }
        }
    });
}

fn run_mixed_worker(fix: &WarmFixture, unique: &[String], tid: usize) {
    let len = fix.dyn_strings.len();
    let mut idx = (tid * 37) % len;
    for new_name in unique.iter().take(MIXED_ROUNDS) {
        for _ in 0..MIXED_HITS_PER_ROUND {
            black_box(Id::new(black_box(fix.dyn_strings[idx].as_str())));
            idx += 1;
            if idx == len {
                idx = 0;
            }
        }
        black_box(Id::new(black_box(new_name.as_str())));
    }
}

/// Must be invoked with `-benchtime 1x -count 1` in a fresh process per epoch.
fn bench_mixed_99_1(bencher: &mut Bencher<'_>, threads: usize) {
    let fix = warm_fixture();
    let unique_per_thread: Vec<Vec<String>> = (0..threads)
        .map(|tid| {
            let prefix = format!("vortex.mix.t{tid:02}");
            (0..MIXED_ROUNDS)
                .map(|round| make_name(&prefix, round))
                .collect()
        })
        .collect();
    let start_barrier = Barrier::new(threads);
    let end_barrier = Barrier::new(threads);

    thread::scope(|scope| {
        for (tid, unique) in unique_per_thread.iter().enumerate().skip(1) {
            let start_barrier = &start_barrier;
            let end_barrier = &end_barrier;
            scope.spawn(move || {
                start_barrier.wait();
                run_mixed_worker(fix, unique, tid);
                end_barrier.wait();
            });
        }

        let unique0 = &unique_per_thread[0];
        bencher.reset_timer();
        let alloc_before = ALLOC.snapshot();
        let start = Instant::now();
        while bencher.keep_running() {
            start_barrier.wait();
            run_mixed_worker(fix, unique0, 0);
            end_barrier.wait();
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        let alloc_delta = alloc_before.delta_to(ALLOC.snapshot());
        let total_ops = (threads * MIXED_OPS_PER_THREAD) as f64;
        let total_writes = (threads * MIXED_ROUNDS) as f64;
        bencher.report_metric(elapsed_ns / total_ops, "ns/op");
        bencher.report_metric((alloc_delta.bytes as f64) / total_writes, "B/write");
        bencher.report_metric((alloc_delta.allocs as f64) / total_writes, "allocs/write");
    });
}

fn main() {
    let mut suite = Suite::from_env("vortex-session").with_alloc(&ALLOC);
    for threads in [1usize, 2, 4, 8] {
        suite = suite.bench(
            format!("IdNewHitParallel/threads={threads}"),
            move |bencher| {
                bench_new_hit_parallel(bencher, threads);
            },
        );
    }
    for threads in [1usize, 2, 4, 8] {
        suite = suite.bench(
            format!("IdAsStrParallel/threads={threads}"),
            move |bencher| {
                bench_as_str_parallel(bencher, threads);
            },
        );
    }
    for threads in [2usize, 4, 8] {
        suite = suite.bench(
            format!("IdMixedRead99Write1/threads={threads}"),
            move |bencher| {
                bench_mixed_99_1(bencher, threads);
            },
        );
    }
    suite.run();
}
