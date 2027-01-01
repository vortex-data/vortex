// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Single-threaded `benchfmt` benchmarks for the global [`Id`] string interner.
//!
//! Covers warm lookups (300 pre-interned IDs, matching the ~301 `CachedId` statics in the
//! workspace) and cold/warm batch interning with both total allocated (`B/op`, `allocs/op`) and
//! retained (`retained-B/op`) heap bytes. Because the interner lives in a process-global
//! `LazyLock`, run each `ColdIntern*` and `WarmIntern*` benchmark with `-benchtime 1x -count 1`
//! in a fresh process per epoch; running warm benchmarks in fresh processes also samples a fresh
//! `DefaultHashBuilder` seed per epoch.
//!
//! Recommended CLI invocation:
//! ```sh
//! cargo run --manifest-path benchmarks/interner-bench/Cargo.toml --release --bin interner_st -- \
//!     -bench 'IdNewHit/n=300' --exact -benchtime 500ms -count 6 -cpu 1 -benchmem
//! cargo run --manifest-path benchmarks/interner-bench/Cargo.toml --release --bin interner_st -- \
//!     -bench 'ColdInternStatic/n=300' --exact -benchtime 1x -count 1 -cpu 1 -benchmem
//! ```

#![expect(clippy::disallowed_methods, reason = "benchmarking interner directly")]

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::cell::Cell;
use std::hint::black_box;
use std::sync::OnceLock;

use benchfmt::CountingAlloc;
use benchfmt::Suite;
use vortex_session::registry::CachedId;
use vortex_session::registry::Id;

thread_local! {
    // Const initialization avoids recursive allocations on first allocator access.
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

#[inline]
fn add_live(delta: isize) {
    let _ = LIVE_BYTES.try_with(|cell| cell.set(cell.get().wrapping_add(delta)));
}

fn live_bytes() -> isize {
    LIVE_BYTES.try_with(Cell::get).unwrap_or(0)
}

struct LiveBytesAlloc;

// SAFETY: Every call forwards directly to `System` with identical layout and pointer arguments,
// updating only a const-initialized thread-local counter on success.
unsafe impl GlobalAlloc for LiveBytesAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Upheld by the caller of `GlobalAlloc::alloc`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            add_live(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        add_live(-(layout.size() as isize));
        // SAFETY: Upheld by the caller of `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Upheld by the caller of `GlobalAlloc::alloc_zeroed`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            add_live(layout.size() as isize);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: Upheld by the caller of `GlobalAlloc::realloc`.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            add_live(new_size as isize - layout.size() as isize);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc<LiveBytesAlloc> = CountingAlloc::with_allocator(LiveBytesAlloc);

const WARM_N: usize = 300;

static CACHED: CachedId = CachedId::new("vortex.cached.benchmark");

struct WarmFixture {
    dyn_strings: Vec<String>,
    static_strings: Vec<&'static str>,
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
        let _ = *CACHED;
        let dyn_strings: Vec<String> = (0..WARM_N)
            .map(|idx| make_name("vortex.warm", idx))
            .collect();
        let static_strings: Vec<&'static str> = dyn_strings
            .iter()
            .map(|name| -> &'static str { Box::leak(name.clone().into_boxed_str()) })
            .collect();
        let ids: Vec<Id> = static_strings
            .iter()
            .map(|&name| Id::new_static(name))
            .collect();
        WarmFixture {
            dyn_strings,
            static_strings,
            ids,
        }
    })
}

fn register_warm<'a>(suite: Suite<'a>) -> Suite<'a> {
    suite
        .bench("CachedIdDeref", |bencher| {
            let _ = warm_fixture();
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(**black_box(&CACHED));
            }
        })
        .bench("IdNewHit/n=300", |bencher| {
            let fix = warm_fixture();
            let len = fix.dyn_strings.len();
            let mut idx = 0;
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(Id::new(black_box(fix.dyn_strings[idx].as_str())));
                idx += 1;
                if idx == len {
                    idx = 0;
                }
            }
        })
        .bench("IdNewStaticHit/n=300", |bencher| {
            let fix = warm_fixture();
            let len = fix.static_strings.len();
            let mut idx = 0;
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(Id::new_static(black_box(fix.static_strings[idx])));
                idx += 1;
                if idx == len {
                    idx = 0;
                }
            }
        })
        .bench("IdAsStr/n=300", |bencher| {
            let fix = warm_fixture();
            let len = fix.ids.len();
            let mut idx = 0;
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(black_box(fix.ids[idx]).as_str());
                idx += 1;
                if idx == len {
                    idx = 0;
                }
            }
        })
}

fn register_cold<'a>(suite: Suite<'a>) -> Suite<'a> {
    suite
        .bench("ColdInternStatic/n=1", |bencher| {
            bencher.report_allocs();
            bencher.reset_timer();
            let before = live_bytes();
            while bencher.keep_running() {
                black_box(Id::new_static(black_box("vortex.cold.first")));
            }
            bencher.report_metric((live_bytes() - before) as f64, "retained-B/op");
        })
        .bench("ColdInternStatic/n=300", |bencher| {
            let strings: Vec<&'static str> = (0..300)
                .map(|idx| -> &'static str {
                    Box::leak(make_name("vortex.cs300", idx).into_boxed_str())
                })
                .collect();
            bencher.report_allocs();
            bencher.reset_timer();
            let before = live_bytes();
            while bencher.keep_running() {
                for &name in &strings {
                    black_box(Id::new_static(black_box(name)));
                }
            }
            bencher.report_metric((live_bytes() - before) as f64, "retained-B/op");
        })
        .bench("ColdInternDynamic/n=300", |bencher| {
            let strings: Vec<String> = (0..300).map(|idx| make_name("vortex.cd300", idx)).collect();
            bencher.report_allocs();
            bencher.reset_timer();
            let before = live_bytes();
            while bencher.keep_running() {
                for name in &strings {
                    black_box(Id::new(black_box(name.as_str())));
                }
            }
            bencher.report_metric((live_bytes() - before) as f64, "retained-B/op");
        })
        .bench("ColdInternDynamic/n=4096", |bencher| {
            let strings: Vec<String> = (0..4096).map(|idx| make_name("vortex.cd4k", idx)).collect();
            bencher.report_allocs();
            bencher.reset_timer();
            let before = live_bytes();
            while bencher.keep_running() {
                for name in &strings {
                    black_box(Id::new(black_box(name.as_str())));
                }
            }
            bencher.report_metric((live_bytes() - before) as f64, "retained-B/op");
        })
        .bench("WarmInternDynamic/n=4096", |bencher| {
            let _ = Id::new_static("vortex.warmup");
            let strings: Vec<String> = (0..4096).map(|idx| make_name("vortex.wd4k", idx)).collect();
            bencher.report_allocs();
            bencher.reset_timer();
            let before = live_bytes();
            while bencher.keep_running() {
                for name in &strings {
                    black_box(Id::new(black_box(name.as_str())));
                }
            }
            bencher.report_metric((live_bytes() - before) as f64, "retained-B/op");
        })
}

fn main() {
    let suite = Suite::from_env("vortex-session").with_alloc(&ALLOC);
    let suite = register_warm(suite);
    let mut suite = register_cold(suite);
    suite.run();
}
