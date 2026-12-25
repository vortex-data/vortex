// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(warnings, clippy::all, clippy::pedantic)]
use std::{hint::black_box, time::Instant};
use binned::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
const N: usize = 262_144;
fn main() {
    let mut r = StdRng::seed_from_u64(7);
    let price: Vec<f64> = (0..N).map(|_| { let b = [5.0, 9.99, 20.0, 150.0][r.random_range(0..4usize)]; ((b + r.random::<f64>() * b) * 100.0).round() / 100.0 }).collect();
    let noise: Vec<f64> = (0..N).map(|_| r.random::<f64>() * 1000.0).collect();
    let clust: Vec<i64> = (0..N).map(|_| [-50_000i64, 1_000, 9_000_000][r.random_range(0..3usize)] + r.random_range(0..4096i64)).collect();
    let skew: Vec<u64> = (0..N).map(|_| { let s = r.random_range(0..40u32); r.random::<u64>() >> (63 - s) }).collect();
    let dict: Vec<i64> = (0..N).map(|_| [3i64, 700, 81_000, 5_000_000, 77][r.random_range(0..5usize)]).collect();
    let sorted: Vec<i64> = (0..N as i64).map(|i| i * i / 7 + r.random_range(0..64i64)).collect();
    let ts: Vec<i64> = (0..N as i64).map(|i| 1_600_000_000 + i * 37 + r.random_range(0..2000i64)).collect();
    let mut start = 0u64;
    let runs: Vec<u64> = (0..N).map(|_| { if r.random_range(0..50u32) == 0 { let s = r.random_range(34..64u32); start = r.random::<u64>() >> s; } start + r.random_range(0..8u64) }).collect();
    let mut swide = skew.clone(); swide.sort_unstable();
    let big: Vec<u64> = (0..N).map(|_| { let s = r.random_range(0..54u32); r.random::<u64>() >> (63 - s) }).collect();
    let cols: Vec<(&str, Box<dyn Fn(usize) -> EncodedBinned>)> = vec![
        ("f64 price", Box::new(move |b| encode_f64_learned(&price, b))), ("f64 noise", Box::new(move |b| encode_f64_learned(&noise, b))),
        ("i64 clusters", Box::new(move |b| encode_i64_learned(&clust, b))), ("u64 skewed", Box::new(move |b| encode_u64_learned(&skew, b))),
        ("i64 5-value", Box::new(move |b| encode_i64_learned(&dict, b))), ("i64 sorted", Box::new(move |b| encode_i64_learned(&sorted, b))),
        ("i64 timestamps", Box::new(move |b| encode_i64_learned(&ts, b))), ("u64 sorted wide", Box::new(move |b| encode_u64_learned(&swide, b))), ("u64 very wide", Box::new(move |b| encode_u64_learned(&big, b))), ("u64 short runs", Box::new(move |b| encode_u64_learned(&runs, b))),
    ];
    for (name, f) in &cols { for b in [2048, 8192] {
        let e = f(b); if std::env::args().nth(1).is_some() { eprintln!("{name} bins {} max_ebits {}", e.lowers.len(), e.max_ebits); }
        let mut v: Vec<f64> = (0..15).map(|_| { let t = Instant::now(); black_box(f(b)); t.elapsed().as_secs_f64() }).collect(); v.sort_by(f64::total_cmp);
        println!("{name}\t{b}\t{}\t{:.1}", e.raw_bits.len(), N as f64 / v[3] / 1e6);
    } }
}
