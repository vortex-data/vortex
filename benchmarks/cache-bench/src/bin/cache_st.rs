// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hint::black_box;

use benchfmt::{BenchConfig, CountingAlloc, Suite};
use vortex_cache_bench::{
    FOOTER_BYTES, FooterCacheBench, Impl, SegmentCacheBench, SegmentId, make_footer_keys,
    make_footer_values, make_segment_buffers, make_segment_keys, make_zipf_trace,
};
use vortex_utils::cache::EvictionPolicy;

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc::new();

const HOT_SET: usize = 1024;
const EVICT_CAP_ENTRIES: usize = 256;
const EVICT_UNIVERSE: usize = 16_384;
const MIXED_UNIVERSE: usize = 2048;
const TRACE_LEN: usize = 65_536;

fn run_hit_rate_report() {
    println!("=== Hit-rate and scan-resistance comparison ===");
    println!(
        "{:<22} {:<16} {:>9} {:>14}",
        "workload", "impl", "hit_rate", "weighted_B"
    );

    let variants: &[(&str, Impl, EvictionPolicy)] = &[
        ("moka-lru", Impl::Moka, EvictionPolicy::Lru),
        ("moka-tinylfu", Impl::Moka, EvictionPolicy::TinyLfu),
        ("mutex-lru", Impl::Mutex, EvictionPolicy::Lru),
        ("mutex-tinylfu", Impl::Mutex, EvictionPolicy::TinyLfu),
        ("rwlock-fifo", Impl::RwLock, EvictionPolicy::Lru),
        ("sharded-lru", Impl::Sharded, EvictionPolicy::Lru),
        ("sharded-tinylfu", Impl::Sharded, EvictionPolicy::TinyLfu),
    ];

    let measure_trace = |name: &str, cap_entries: usize, trace: &[usize], warmup: usize| {
        let max_key = trace.iter().copied().max().unwrap_or(0) + 1;
        let keys = make_segment_keys(1, max_key);
        let buf = make_segment_buffers(1).pop().unwrap();
        let entry_weight = buf.backing_capacity() as u64;
        let cap_bytes = (cap_entries as u64) * entry_weight;

        for &(label, imp, policy) in variants {
            let cache = SegmentCacheBench::new(imp, cap_bytes, policy);
            let mut hits = 0u64;
            let mut total = 0u64;
            for (step, &idx) in trace.iter().enumerate() {
                let (ref src, id) = keys[idx];
                if cache.get(src, id).is_some() {
                    if step >= warmup {
                        hits += 1;
                    }
                } else {
                    cache.put(src, id, buf.clone());
                }
                if step >= warmup {
                    total += 1;
                }
            }
            cache.run_pending_tasks();
            let rate = 100.0 * (hits as f64) / (total.max(1) as f64);
            println!(
                "{:<22} {:<16} {:>8.2}% {:>14} (cap={}, weight={})",
                name,
                label,
                rate,
                cache.weighted_size(),
                cap_bytes,
                entry_weight
            );
        }
    };

    // 1. Zipf s=1.0, cap=1,000, universe=10,000 (200k ops, 50k warmup).
    let zipf_small = make_zipf_trace(10_000, 200_000, 42);
    measure_trace("zipf_1k/10k", 1_000, &zipf_small, 50_000);

    // 2. Zipf s=1.0, cap=10,000, universe=100,000 (500k ops, 150k warmup) — probes fixed 1024 sketch width.
    let zipf_large = make_zipf_trace(100_000, 500_000, 43);
    measure_trace("zipf_10k/100k", 10_000, &zipf_large, 150_000);

    // 3. Scan resistance: warm 500 hot keys 5x each, stream 10,000 cold keys, then read-only probe
    //    the 500 hot keys to see how many survived (cap=500).
    {
        let keys = make_segment_keys(1, 11_000);
        let buf = make_segment_buffers(1).pop().unwrap();
        let entry_weight = buf.backing_capacity() as u64;
        let cap_bytes = 500 * entry_weight;
        for &(label, imp, policy) in variants {
            let cache = SegmentCacheBench::new(imp, cap_bytes, policy);
            for _ in 0..5 {
                for (src, id) in &keys[..500] {
                    if cache.get(src, *id).is_none() {
                        cache.put(src, *id, buf.clone());
                    }
                }
            }
            cache.run_pending_tasks();
            for (src, id) in &keys[1_000..11_000] {
                if cache.get(src, *id).is_none() {
                    cache.put(src, *id, buf.clone());
                }
            }
            cache.run_pending_tasks();
            let mut survived = 0u64;
            for (src, id) in &keys[..500] {
                if cache.get(src, *id).is_some() {
                    survived += 1;
                }
            }
            let rate = 100.0 * (survived as f64) / 500.0;
            println!(
                "{:<22} {:<16} {:>8.2}% {:>14} (cap={}, weight={})",
                "scan_resist_500",
                label,
                rate,
                cache.weighted_size(),
                cap_bytes,
                entry_weight
            );
        }
    }

    // 4. Looping sequential scan slightly larger than cache: cap=1,000, loop=1,200, 20 passes (skip 2 warmup).
    let mut loop_trace = Vec::with_capacity(20 * 1_200);
    for _ in 0..20 {
        loop_trace.extend(0..1_200);
    }
    measure_trace("loop_1200_in_1000", 1_000, &loop_trace, 2 * 1_200);

    // 5. Working-set shift: warm 500 A keys 10x each, then switch to 500 B keys for 10 passes (cap=500).
    let mut shift_trace = Vec::new();
    for _ in 0..10 {
        shift_trace.extend(0..500);
    }
    let shift_warmup = shift_trace.len();
    for _ in 0..10 {
        shift_trace.extend(500..1_000);
    }
    measure_trace("shift_500a_to_500b", 500, &shift_trace, shift_warmup);
}

fn main() {
    let mut raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.iter().any(|a| a == "--hit-rate") {
        run_hit_rate_report();
        return;
    }

    let mut imp = Impl::Moka;
    let mut bench_args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--impl" && i + 1 < raw_args.len() {
            imp = Impl::parse(&raw_args[i + 1]).expect("valid --impl: moka|mutex|rwlock");
            i += 2;
        } else if let Some(v) = raw_args[i].strip_prefix("--impl=") {
            imp = Impl::parse(v).expect("valid --impl: moka|mutex|rwlock");
            i += 1;
        } else {
            bench_args.push(std::mem::take(&mut raw_args[i]));
            i += 1;
        }
    }

    let config = BenchConfig::from_args(bench_args).expect("parse benchfmt flags");
    let mut suite = Suite::with_config("vortex_cache", config)
        .with_alloc(&ALLOC)
        .with_tag("impl", imp.as_str());

    // Pre-allocate fixtures outside benchmark loops.
    let footer_hot_keys = make_footer_keys(HOT_SET, "events");
    let footer_miss_keys = make_footer_keys(HOT_SET, "missing");
    let footer_evict_keys = make_footer_keys(EVICT_UNIVERSE, "evict");
    let footer_vals_meta = make_footer_values(HOT_SET, true);
    let footer_vals_nometa = make_footer_values(HOT_SET, false);
    let footer_evict_vals = make_footer_values(EVICT_UNIVERSE, false);
    let footer_mixed_keys = make_footer_keys(MIXED_UNIVERSE, "mixed");
    let footer_mixed_vals = make_footer_values(MIXED_UNIVERSE, false);

    let seg_hot_keys = make_segment_keys(16, HOT_SET / 16);
    let seg_miss_keys = make_segment_keys(16, HOT_SET / 16);
    let seg_evict_keys = make_segment_keys(16, EVICT_UNIVERSE / 16);
    let seg_mixed_keys = make_segment_keys(16, MIXED_UNIVERSE / 16);
    let seg_hot_bufs = make_segment_buffers(HOT_SET);
    let seg_evict_bufs = make_segment_buffers(EVICT_UNIVERSE);
    let seg_mixed_bufs = make_segment_buffers(MIXED_UNIVERSE);

    let zipf = make_zipf_trace(MIXED_UNIVERSE, TRACE_LEN, 12345);
    let footer_big_cap = 100 * 1024 * 1024u64;
    let footer_evict_cap = (EVICT_CAP_ENTRIES * FOOTER_BYTES) as u64;
    let seg_big_cap = 100 * 1024 * 1024u64;
    let seg_entry_weight = seg_hot_bufs[0].backing_capacity() as u64;
    let seg_evict_cap = (EVICT_CAP_ENTRIES as u64) * seg_entry_weight;

    // --- FooterCache (threads=1) ---
    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = footer_hot_keys.clone();
        suite = suite.bench("FooterCache/op=get_hit/threads=1", move |b| {
            let mut idx = 0usize;
            b.report_allocs();
            b.reset_timer();
            while b.keep_running() {
                black_box(cache.get(&keys[idx & (HOT_SET - 1)]));
                idx = idx.wrapping_add(1);
            }
        });
    }

    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = footer_miss_keys.clone();
        suite = suite.bench("FooterCache/op=get_miss/threads=1", move |b| {
            let mut idx = 0usize;
            b.report_allocs();
            b.reset_timer();
            while b.keep_running() {
                black_box(cache.get(&keys[idx & (HOT_SET - 1)]));
                idx = idx.wrapping_add(1);
            }
        });
    }

    {
        let cache = FooterCacheBench::new(imp, footer_big_cap);
        for i in 0..HOT_SET {
            cache.put(&footer_hot_keys[i], footer_vals_meta[i].clone());
        }
        cache.run_pending_tasks();
        let keys = footer_hot_keys.clone();
        let vals = footer_vals_nometa.clone();
        suite = suite.bench("FooterCache/op=put_update/threads=1", move |b| {
            let mut idx = 0usize;
            b.report_allocs();
            b.reset_timer();
            while b.keep_running() {
                let k = idx & (HOT_SET - 1);
                cache.put(&keys[k], vals[k].clone());
                idx = idx.wrapping_add(1);
            }
        });
    }

    {
        let keys = footer_evict_keys.clone();
        let vals = footer_evict_vals.clone();
        suite = suite.bench("FooterCache/op=put_evict/threads=1", move |b| {
            let cache = FooterCacheBench::new(imp, footer_evict_cap);
            for i in 0..EVICT_CAP_ENTRIES {
                cache.put(&keys[i], vals[i].clone());
            }
            cache.run_pending_tasks();
            let mut idx = EVICT_CAP_ENTRIES;
            b.report_allocs();
            b.reset_timer();
            while b.keep_running() {
                let k = idx & (EVICT_UNIVERSE - 1);
                cache.put(&keys[k], vals[k].clone());
                idx = idx.wrapping_add(1);
            }
        });
    }

    {
        let keys = footer_mixed_keys.clone();
        let vals = footer_mixed_vals.clone();
        let trace = zipf.clone();
        suite = suite.bench("FooterCache/op=mixed_95r/threads=1", move |b| {
            let cache = FooterCacheBench::new(imp, footer_evict_cap);
            for &k in trace.iter().take(4096) {
                if cache.get(&keys[k]).is_none() {
                    cache.put(&keys[k], vals[k].clone());
                }
            }
            cache.run_pending_tasks();
            let mut step = 0usize;
            let mut gets = 0u64;
            let mut hits = 0u64;
            b.report_allocs();
            b.reset_timer();
            while b.keep_running() {
                let k = trace[step & (TRACE_LEN - 1)];
                if step.is_multiple_of(20) {
                    cache.put(&keys[k], vals[k].clone());
                } else {
                    gets += 1;
                    if black_box(cache.get(&keys[k])).is_some() {
                        hits += 1;
                    }
                }
                step = step.wrapping_add(1);
            }
            if gets > 0 {
                b.report_metric(100.0 * (hits as f64) / (gets as f64), "hit-%");
            }
        });
    }

    // --- SegmentCache (threads=1) ---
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
            let keys = seg_hot_keys.clone();
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=get_hit/threads=1"),
                move |b| {
                    let mut idx = 0usize;
                    b.report_allocs();
                    b.reset_timer();
                    while b.keep_running() {
                        let (ref src, id) = keys[idx & (HOT_SET - 1)];
                        black_box(cache.get(src, id));
                        idx = idx.wrapping_add(1);
                    }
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
            let keys = seg_miss_keys.clone();
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=get_miss/threads=1"),
                move |b| {
                    let mut idx = 0usize;
                    b.report_allocs();
                    b.reset_timer();
                    while b.keep_running() {
                        let (ref src, id) = keys[idx & (HOT_SET - 1)];
                        black_box(cache.get(src, id));
                        idx = idx.wrapping_add(1);
                    }
                },
            );
        }

        {
            let keys = seg_evict_keys.clone();
            let bufs = seg_evict_bufs.clone();
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=put_evict/threads=1"),
                move |b| {
                    let cache = SegmentCacheBench::new(imp, seg_evict_cap, policy);
                    for i in 0..EVICT_CAP_ENTRIES {
                        cache.put(&keys[i].0, keys[i].1, bufs[i].clone());
                    }
                    cache.run_pending_tasks();
                    let mut idx = EVICT_CAP_ENTRIES;
                    b.report_allocs();
                    b.reset_timer();
                    while b.keep_running() {
                        let k = idx & (EVICT_UNIVERSE - 1);
                        cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                        idx = idx.wrapping_add(1);
                    }
                },
            );
        }

        {
            let keys = seg_mixed_keys.clone();
            let bufs = seg_mixed_bufs.clone();
            let trace = zipf.clone();
            suite = suite.bench(
                format!("SegmentCache/policy={pname}/op=mixed_95r/threads=1"),
                move |b| {
                    let cache = SegmentCacheBench::new(imp, seg_evict_cap, policy);
                    for &k in trace.iter().take(4096) {
                        if cache.get(&keys[k].0, keys[k].1).is_none() {
                            cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                        }
                    }
                    cache.run_pending_tasks();
                    let mut step = 0usize;
                    let mut gets = 0u64;
                    let mut hits = 0u64;
                    b.report_allocs();
                    b.reset_timer();
                    while b.keep_running() {
                        let k = trace[step & (TRACE_LEN - 1)];
                        if step.is_multiple_of(20) {
                            cache.put(&keys[k].0, keys[k].1, bufs[k].clone());
                        } else {
                            gets += 1;
                            if black_box(cache.get(&keys[k].0, keys[k].1)).is_some() {
                                hits += 1;
                            }
                        }
                        step = step.wrapping_add(1);
                    }
                    if gets > 0 {
                        b.report_metric(100.0 * (hits as f64) / (gets as f64), "hit-%");
                    }
                },
            );
        }
    }

    suite.run();
}
