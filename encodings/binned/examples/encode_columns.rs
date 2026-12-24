// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmark only: prints name, bytes, and encode and decode speed in millions of values per second.

#![allow(clippy::all, clippy::pedantic, clippy::unwrap_used, clippy::expect_used, missing_docs)]
use std::hint::black_box;
use std::time::Instant;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use vortex_array::{ArrayRef, IntoArray, VortexSessionExecute, arrays::PrimitiveArray, session::ArraySession};
use vortex_binned::Binned;
use vortex_session::VortexSession;
const N: usize = 262_144;
fn main() {
    let session = VortexSession::empty().with::<ArraySession>();
    vortex_pivco::initialize(&session);
    vortex_binned::initialize(&session);
    let mut r = StdRng::seed_from_u64(7);
    let price: Vec<f64> = (0..N).map(|_| { let b = [5.0, 9.99, 20.0, 150.0][r.random_range(0..4usize)]; ((b + r.random::<f64>() * b) * 100.0).round() / 100.0 }).collect();
    let noise: Vec<f64> = (0..N).map(|_| r.random::<f64>() * 1000.0).collect();
    let f32s: Vec<f32> = price.iter().map(|x| *x as f32).collect();
    let clust: Vec<i64> = (0..N).map(|_| [-50_000i64, 1_000, 9_000_000][r.random_range(0..3usize)] + r.random_range(0..4096i64)).collect();
    let skew: Vec<u64> = (0..N).map(|_| { let s = r.random_range(0..40u32); r.random::<u64>() >> (63 - s) }).collect();
    let i32s: Vec<i32> = clust.iter().map(|x| *x as i32).collect();
    let u16s: Vec<u16> = skew.iter().map(|x| (*x >> 24) as u16).collect();
    let dict: Vec<i64> = (0..N).map(|_| [3i64, 700, 81_000, 5_000_000, 77][r.random_range(0..5usize)]).collect();
    let sorted: Vec<i64> = (0..N as i64).map(|i| i * i / 7 + r.random_range(0..64i64)).collect();
    let ts: Vec<i64> = (0..N as i64).map(|i| 1_600_000_000 + i * 37 + r.random_range(0..2000i64)).collect();
    let mut start = 0u64;
    let runs: Vec<u64> = (0..N).map(|_| { if r.random_range(0..50u32) == 0 { let s = r.random_range(34..64u32); start = r.random::<u64>() >> s; } start + r.random_range(0..8u64) }).collect();
    let cols: Vec<(&str, PrimitiveArray)> = vec![
        ("i64 sorted", PrimitiveArray::from_iter(sorted)), ("i64 timestamps", PrimitiveArray::from_iter(ts)), ("u64 short runs", PrimitiveArray::from_iter(runs)),
        ("f64 price", PrimitiveArray::from_iter(price)), ("f64 noise", PrimitiveArray::from_iter(noise)),
        ("f32 price", PrimitiveArray::from_iter(f32s)), ("i64 clusters", PrimitiveArray::from_iter(clust)),
        ("i64 5-value", PrimitiveArray::from_iter(dict)), ("u64 skewed", PrimitiveArray::from_iter(skew.iter().copied())),
        ("i32 clusters", PrimitiveArray::from_iter(i32s)), ("u16 skewed", PrimitiveArray::from_iter(u16s)),
    ];
    let mut ctx = session.create_execution_ctx();
    for (name, a) in &cols {
        for pow2 in [false, true] {
            if pow2 && *name != "u64 skewed" { continue; }
            let enc = |ctx: &mut _| -> ArrayRef { if pow2 { Binned::encode_pow2(a.as_view(), ctx).unwrap().into_array() } else { Binned::encode(a.as_view(), ctx).unwrap().into_array() } };
            let e = enc(&mut ctx);
            let best = |f: &mut dyn FnMut(), n: usize| { let mut v: Vec<f64> = (0..n).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).collect(); v.sort_by(f64::total_cmp); v[n / 4] };
            let enc_t = best(&mut || { black_box(enc(&mut ctx)); }, 15);
            let dec_t = best(&mut || { black_box(e.clone().execute::<PrimitiveArray>(&mut ctx).unwrap()); }, 60);
            println!("{name}{}\t{}\t{:.1}\t{:.1}", if pow2 { " pow2" } else { "" }, e.nbytes(), N as f64 / enc_t / 1e6, N as f64 / dec_t / 1e6);
        }
    }
}
