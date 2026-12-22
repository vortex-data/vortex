// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

#[cfg(feature = "process-alloc")]
use benchfmt::ProcessAlloc;
use benchfmt::{BenchConfig, Bencher, Suite};
use vortex_cache_bench::{
    FOOTER_BYTES, FooterCacheBench, Impl, SegmentCacheBench, SegmentId, make_footer_keys,
    make_footer_values, make_segment_buffers, make_segment_keys, make_zipf_trace,
};
use vortex_utils::cache::EvictionPolicy;

#[cfg(feature = "process-alloc")]
#[global_allocator]
static ALLOC: ProcessAlloc = ProcessAlloc::new();

const HOT_SET: usize = 1024;
const EVICT_CAP_ENTRIES: usize = 256;
const EVICT_UNIVERSE: usize = 16_384;
const MIXED_UNIVERSE: usize = 2048;
const TRACE_LEN: usize = 65_536;
const THREADS: usize = 8;
const BATCH_PER_THREAD: usize = 4_096;

/// Runs `worker_fn(tid, batch_idx)` across `THREADS` persistent worker threads per `keep_running()`
/// iteration and overrides `ns/op` (and `B/op`, `allocs/op` when `process-alloc` is enabled) to
/// represent inverse aggregate throughput (`elapsed / total_ops`), matching Go's `b.RunParallel`.
fn run_parallel<F>(b: &mut Bencher<'_>, threads: usize, batch: usize, worker_fn: F) -> (u64, u64)
where
    F: Fn(usize, u64, &mut u64, &mut u64) + Sync,
{
    let start = Barrier::new(threads + 1);
    let end = Barrier::new(threads + 1);
    let stop = AtomicBool::new(false);
    let batch_no = AtomicU64::new(0);
    let total_gets = AtomicU64::new(0);
    let total_hits = AtomicU64::new(0);

    thread::scope(|s| {
        for tid in 0..threads {
            let start = &start;
            let end = &end;
            let stop = &stop;
            let batch_no = &batch_no;
            let total_gets = &total_gets;
            let total_hits = &total_hits;
            let worker_fn = &worker_fn;
            s.spawn(move || {
                let mut gets = 0u64;
                let mut hits = 0u64;
                loop {
                    start.wait();
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let bn = batch_no.load(Ordering::Relaxed);
                    worker_fn(tid, bn, &mut gets, &mut hits);
                    end.wait();
                }
                if gets > 0 {
                    total_gets.fetch_add(gets, Ordering::Relaxed);
                    total_hits.fetch_add(hits, Ordering::Relaxed);
                }
            });
        }

        b.reset_timer();
        let mut batches = 0u64;
        #[cfg(feature = "process-alloc")]
        let alloc_start = ALLOC.snapshot();
        let t0 = Instant::now();
        while b.keep_running() {
            batch_no.store(batches, Ordering::Relaxed);
            start.wait();
            end.wait();
            batches += 1;
        }
        let elapsed = t0.elapsed();
        #[cfg(feature = "process-alloc")]
        let alloc_delta = alloc_start.delta_to(ALLOC.snapshot());

        stop.store(true, Ordering::Release);
        start.wait();

        let total_ops = (batches as f64) * (threads as f64) * (batch as f64);
        if total_ops > 0.0 {
            b.report_metric((elapsed.as_nanos() as f64) / total_ops, "ns/op");
            #[cfg(feature = "process-alloc")]
            {
                b.report_metric((alloc_delta.bytes as f64) / total_ops, "B/op");
                b.report_metric((alloc_delta.allocs as f64) / total_ops, "allocs/op");
            }
        }
    });

    (
        total_gets.load(Ordering::Relaxed),
        total_hits.load(Ordering::Relaxed),
    )
}

fn main() {
    let mut raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut imp = Impl::Moka;
    let mut threads = THREADS;
    let mut bench_args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--impl" && i + 1 < raw_args.len() {
            imp = Impl::parse(&raw_args[i + 1]).expect("valid --impl: moka|mutex|rwlock");
            i += 2;
        } else if let Some(v) = raw_args[i].strip_prefix("--impl=") {
            imp = Impl::parse(v).expect("valid --impl: moka|mutex|rwlock");
            i += 1;
        } else if raw_args[i] == "--threads" && i + 1 < raw_args.len() {
            threads = raw_args[i + 1].parse().expect("valid --threads");
            i += 2;
        } else {
            bench_args.push(std::mem::take(&mut raw_args[i]));
            i += 1;
        }
    }

    let config = BenchConfig::from_args(bench_args).expect("parse benchfmt flags");
    let mut suite = Suite::with_config("vortex_cache", config).with_tag("impl", imp.as_str());
    #[cfg(feature = "process-alloc")]
    {
        suite = suite.with_alloc(&ALLOC);
    }

    let footer_hot_keys = Arc::new(make_footer_keys(HOT_SET, "events"));
    let footer_miss_keys = Arc::new(make_footer_keys(HOT_SET, "missing"));
    let footer_evict_keys = Arc::new(make_footer_keys(EVICT_UNIVERSE, "evict"));
    let footer_vals_meta = Arc::new(make_footer_values(HOT_SET, true));
    let footer_vals_nometa = Arc::new(make_footer_values(HOT_SET, false));
    let footer_evict_vals = Arc::new(make_footer_values(EVICT_UNIVERSE, false));
    let footer_mixed_keys = Arc::new(make_footer_keys(MIXED_UNIVERSE, "mixed"));
    let footer_mixed_vals = Arc::new(make_footer_values(MIXED_UNIVERSE, false));

    let seg_hot_keys = Arc::new(make_segment_keys(16, HOT_SET / 16));
    let seg_miss_keys = Arc::new(make_segment_keys(16, HOT_SET / 16));
    let seg_evict_keys = Arc::new(make_segment_keys(16, EVICT_UNIVERSE / 16));
    let seg_mixed_keys = Arc::new(make_segment_keys(16, MIXED_UNIVERSE / 16));
    let seg_hot_bufs = Arc::new(make_segment_buffers(HOT_SET));
    let seg_evict_bufs = Arc::new(make_segment_buffers(EVICT_UNIVERSE));
    let seg_mixed_bufs = Arc::new(make_segment_buffers(MIXED_UNIVERSE));

    let zipf = Arc::new(make_zipf_trace(MIXED_UNIVERSE, TRACE_LEN, 12345));
    let footer_big_cap = 100 * 1024 * 1024u64;
    let footer_evict_cap = (EVICT_CAP_ENTRIES * FOOTER_BYTES) as u64;
    let seg_big_cap = 100 * 1024 * 1024u64;
    let seg_entry_weight = seg_hot_bufs[0].backing_capacity() as u64;
    let seg_evict_cap = (EVICT_CAP_ENTRIES as u64) * seg_entry_weight;

    // --- FooterCache (parallel) ---
    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = Arc::clone(&footer_hot_keys);
        suite = suite.bench(
            format!("FooterCache/op=get_hit/threads={threads}"),
            move |b| {
                run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                    let mut idx = tid * 131 + (bn as usize) * BATCH_PER_THREAD;
                    for _ in 0..BATCH_PER_THREAD {
                        black_box(cache.get(&keys[idx & (HOT_SET - 1)]));
                        idx = idx.wrapping_add(1);
                    }
                });
            },
        );
    }

    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = Arc::clone(&footer_miss_keys);
        suite = suite.bench(
            format!("FooterCache/op=get_miss/threads={threads}"),
            move |b| {
                run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                    let mut idx = tid * 131 + (bn as usize) * BATCH_PER_THREAD;
                    for _ in 0..BATCH_PER_THREAD {
                        black_box(cache.get(&keys[idx & (HOT_SET - 1)]));
                        idx = idx.wrapping_add(1);
                    }
                });
            },
        );
    }

    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = Arc::clone(&footer_hot_keys);
        let vals = Arc::clone(&footer_vals_nometa);
        suite = suite.bench(
            format!("FooterCache/op=put_update/threads={threads}"),
            move |b| {
                run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                    let mut idx = tid * 131 + (bn as usize) * BATCH_PER_THREAD;
                    for _ in 0..BATCH_PER_THREAD {
                        let k = idx & (HOT_SET - 1);
                        cache.put(&keys[k], vals[k].clone());
                        idx = idx.wrapping_add(1);
                    }
                });
            },
        );
    }

    {
        let keys = Arc::clone(&footer_evict_keys);
        let vals = Arc::clone(&footer_evict_vals);
        suite = suite.bench(
            format!("FooterCache/op=put_evict/threads={threads}"),
            move |b| {
                let cache = FooterCacheBench::new(imp, footer_evict_cap);
                for i in 0..EVICT_CAP_ENTRIES {
                    cache.put(&keys[i], vals[i].clone());
                }
                cache.run_pending_tasks();
                run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                    let mut idx = EVICT_CAP_ENTRIES + tid * 2048 + (bn as usize) * BATCH_PER_THREAD;
                    for _ in 0..BATCH_PER_THREAD {
                        let k = idx & (EVICT_UNIVERSE - 1);
                        cache.put(&keys[k], vals[k].clone());
                        idx = idx.wrapping_add(1);
                    }
                });
            },
        );
    }

    {
        let keys = Arc::clone(&footer_mixed_keys);
        let vals = Arc::clone(&footer_mixed_vals);
        let trace = Arc::clone(&zipf);
        suite = suite.bench(
            format!("FooterCache/op=mixed_95r/threads={threads}"),
            move |b| {
                let cache = FooterCacheBench::new(imp, footer_evict_cap);
                for &k in trace.iter().take(4096) {
                    if cache.get(&keys[k]).is_none() {
                        cache.put(&keys[k], vals[k].clone());
                    }
                }
                cache.run_pending_tasks();
                let (gets, hits) =
                    run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, gets, hits| {
                        let mut step = tid * 8191 + (bn as usize) * BATCH_PER_THREAD;
                        for _ in 0..BATCH_PER_THREAD {
                            let k = trace[step & (TRACE_LEN - 1)];
                            if step.is_multiple_of(20) {
                                cache.put(&keys[k], vals[k].clone());
                            } else {
                                *gets += 1;
                                if black_box(cache.get(&keys[k])).is_some() {
                                    *hits += 1;
                                }
                            }
                            step = step.wrapping_add(1);
                        }
                    });
                if gets > 0 {
                    b.report_metric(100.0 * (hits as f64) / (gets as f64), "hit-%");
                }
            },
        );
    }

    // --- SegmentCache (parallel) ---
    let policies: &[(&str, EvictionPolicy)] = match imp {
        Impl::RwLock => &[("lru", EvictionPolicy::Lru)],
        Impl::Moka | Impl::Mutex | Impl::Sharded => &[
            ("lru", EvictionPolicy::Lru),
            ("tinylfu", EvictionPolicy::TinyLfu),
        ],
    };

    for &(pname, policy) in policies {
        {
            let cache = SegmentCacheBench::new(imp, seg_big_cap, policy);
            for i in 0..HOT_SET {
                cache.put(
                    &seg_hot_keys[i].0,
                    seg_hot_keys[i].1,
                    seg_hot_bufs[i].clone(),
                );
            }
            cache.run_pending_tasks();
            let keys = Arc::clone(&seg_hot_keys);
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=get_hit/threads={threads}"),
                move |b| {
                    run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                        let mut idx = tid * 131 + (bn as usize) * BATCH_PER_THREAD;
                        for _ in 0..BATCH_PER_THREAD {
                            let (ref src, id) = keys[idx & (HOT_SET - 1)];
                            black_box(cache.get(src, id));
                            idx = idx.wrapping_add(1);
                        }
                    });
                },
            );
        }

        if policy == EvictionPolicy::Lru {
            let cache = SegmentCacheBench::new(imp, seg_big_cap, policy);
            for i in 0..HOT_SET {
                let (ref src, id) = seg_hot_keys[i];
                cache.put(src, SegmentId(id.0 + 10_000), seg_hot_bufs[i].clone());
            }
            cache.run_pending_tasks();
            let keys = Arc::clone(&seg_miss_keys);
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=get_miss/threads={threads}"),
                move |b| {
                    run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                        let mut idx = tid * 131 + (bn as usize) * BATCH_PER_THREAD;
                        for _ in 0..BATCH_PER_THREAD {
                            let (ref src, id) = keys[idx & (HOT_SET - 1)];
                            black_box(cache.get(src, id));
                            idx = idx.wrapping_add(1);
                        }
                    });
                },
            );
        }

        {
            let keys = Arc::clone(&seg_evict_keys);
            let bufs = Arc::clone(&seg_evict_bufs);
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=put_evict/threads={threads}"),
                move |b| {
                    let cache = SegmentCacheBench::new(imp, seg_evict_cap, policy);
                    for i in 0..EVICT_CAP_ENTRIES {
                        cache.put(&keys[i].0, keys[i].1, bufs[i].clone());
                    }
                    cache.run_pending_tasks();
                    run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, _, _| {
                        let mut idx =
                            EVICT_CAP_ENTRIES + tid * 2048 + (bn as usize) * BATCH_PER_THREAD;
                        for _ in 0..BATCH_PER_THREAD {
                            let k = idx & (EVICT_UNIVERSE - 1);
                            cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                            idx = idx.wrapping_add(1);
                        }
                    });
                },
            );
        }

        {
            let keys = Arc::clone(&seg_mixed_keys);
            let bufs = Arc::clone(&seg_mixed_bufs);
            let trace = Arc::clone(&zipf);
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=mixed_95r/threads={threads}"),
                move |b| {
                    let cache = SegmentCacheBench::new(imp, seg_evict_cap, policy);
                    for &k in trace.iter().take(4096) {
                        if cache.get(&keys[k].0, keys[k].1).is_none() {
                            cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                        }
                    }
                    cache.run_pending_tasks();
                    let (gets, hits) =
                        run_parallel(b, threads, BATCH_PER_THREAD, |tid, bn, gets, hits| {
                            let mut step = tid * 8191 + (bn as usize) * BATCH_PER_THREAD;
                            for _ in 0..BATCH_PER_THREAD {
                                let k = trace[step & (TRACE_LEN - 1)];
                                if step.is_multiple_of(20) {
                                    cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                                } else {
                                    *gets += 1;
                                    if black_box(cache.get(&keys[k].0, keys[k].1)).is_some() {
                                        *hits += 1;
                                    }
                                }
                                step = step.wrapping_add(1);
                            }
                        });
                    if gets > 0 {
                        b.report_metric(100.0 * (hits as f64) / (gets as f64), "hit-%");
                    }
                },
            );
        }
    }

    suite.run();
}
