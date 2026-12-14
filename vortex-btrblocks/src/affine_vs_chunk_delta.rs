// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scratch comparison of `fastlanes.affine` and `fastlanes.chunk_delta`. Not for merging.

use std::hint::black_box;
use std::time::Instant;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_buffer::Buffer;
use vortex_compressor::scheme::SchemeExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::BtrBlocksCompressor;
use crate::BtrBlocksCompressorBuilder;
use crate::SESSION;
use crate::schemes::integer::AffineScheme;
use crate::schemes::integer::ChunkDeltaScheme;

const N: usize = 1 << 20;
const T0: i64 = 1_765_000_000_000;

fn datasets() -> Vec<(&'static str, Vec<i64>)> {
    let mut r = StdRng::seed_from_u64(42);
    let mut out = Vec::new();
    out.push(("ts_regular", (0..N as i64).map(|i| T0 + 15_000 * i).collect()));
    out.push((
        "ts_jitter±50ms",
        (0..N as i64)
            .map(|i| T0 + 15_000 * i + r.random_range(-50..=50))
            .collect(),
    ));
    out.push(("ts_gaps1%", {
        let mut t = T0;
        (0..N)
            .map(|_| {
                t += if r.random_range(0..100) == 0 { 30_000 } else { 15_000 };
                t
            })
            .collect()
    }));
    // Prometheus-like: series concatenated, 240 samples each, aligned grid with a per-series phase.
    out.push(("ts_multiseries", {
        let mut v = Vec::with_capacity(N);
        while v.len() < N {
            let phase = r.random_range(0..15_000i64);
            for k in 0..240i64 {
                v.push(T0 + phase + 15_000 * k);
            }
        }
        v.truncate(N);
        v
    }));
    out.push(("ts_multiseries_jit", {
        let mut v = Vec::with_capacity(N);
        while v.len() < N {
            let phase = r.random_range(0..15_000i64);
            for k in 0..240i64 {
                v.push(T0 + phase + 15_000 * k + r.random_range(-20..=20));
            }
        }
        v.truncate(N);
        v
    }));
    out.push(("counter_inc0..10k", {
        let mut c = 0i64;
        (0..N)
            .map(|_| {
                c += r.random_range(0..10_000);
                c
            })
            .collect()
    }));
    out.push(("random_walk±100", {
        let mut c = 1_000_000i64;
        (0..N)
            .map(|_| {
                c += r.random_range(-100..=100);
                c
            })
            .collect()
    }));
    out.push(("random_walk±1e6", {
        let mut c = 0i64;
        (0..N)
            .map(|_| {
                c += r.random_range(-1_000_000..=1_000_000);
                c
            })
            .collect()
    }));
    out.push((
        "linear+noise500",
        (0..N as i64)
            .map(|i| 1_000 * i + r.random_range(0..500))
            .collect(),
    ));
    out.push((
        "nickel_prices",
        (0..N)
            .map(|_| 10_000 + 5 * r.random_range(0..1000i64))
            .collect(),
    ));
    out.push(("sorted_ids_gap1..4", {
        let mut c = 0i64;
        (0..N)
            .map(|_| {
                c += r.random_range(1..=4);
                c
            })
            .collect()
    }));
    out
}

fn compressors() -> Vec<(&'static str, BtrBlocksCompressor)> {
    let b = || BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted();
    vec![
        ("base", b().exclude_schemes([AffineScheme.id()]).build()),
        ("affine", b().build()),
        (
            "chunk_delta",
            b().exclude_schemes([AffineScheme.id()])
                .with_new_scheme(&ChunkDeltaScheme)
                .build(),
        ),
        ("both", b().with_new_scheme(&ChunkDeltaScheme).build()),
    ]
}

fn best_ns<F: FnMut() -> VortexResult<()>>(iters: usize, mut f: F) -> VortexResult<f64> {
    let mut best = f64::MAX;
    for _ in 0..iters {
        let t = Instant::now();
        f()?;
        best = best.min(t.elapsed().as_nanos() as f64);
    }
    Ok(best)
}

fn encodings(a: &ArrayRef) -> String {
    let mut s = a
        .depth_first_traversal()
        .map(|c| {
            c.encoding_id()
                .to_string()
                .trim_start_matches("vortex.")
                .trim_start_matches("fastlanes.")
                .to_string()
        })
        .collect::<Vec<_>>();
    s.dedup();
    s.join(">")
}

#[test]
#[ignore = "scratch benchmark"]
fn affine_vs_chunk_delta() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut r = StdRng::seed_from_u64(7);
    let probe: Vec<usize> = (0..2_000).map(|_| r.random_range(0..N)).collect();
    let mask = Mask::from_indices(N, {
        let mut idx: Vec<usize> = (0..N / 100).map(|_| r.random_range(0..N)).collect();
        idx.sort_unstable();
        idx.dedup();
        idx
    });
    println!(
        "| dataset | config | bits/value | decode ns/val | scalar_at ns | filter1% µs | cmp ns/val | tree |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---|");
    for (name, values) in datasets() {
        let input = PrimitiveArray::new(Buffer::from(values.clone()), vortex_array::validity::Validity::NonNullable)
            .into_array();
        let mid = values[N / 2];
        for (cname, compressor) in compressors() {
            let c = compressor.compress(&input, &mut ctx)?;
            assert_arrays_eq!(c, input, &mut ctx);
            let bits = c.nbytes() as f64 * 8.0 / N as f64;
            let dec = best_ns(15, || {
                black_box(c.clone().execute::<PrimitiveArray>(&mut ctx)?);
                Ok(())
            })? / N as f64;
            let sa = best_ns(3, || {
                for &i in &probe {
                    black_box(c.execute_scalar(i, &mut ctx)?);
                }
                Ok(())
            })? / probe.len() as f64;
            let filt = best_ns(10, || {
                black_box(c.filter(mask.clone())?.execute::<PrimitiveArray>(&mut ctx)?);
                Ok(())
            })? / 1_000.0;
            let rhs = ConstantArray::new(Scalar::from(mid), N).into_array();
            let cmp = best_ns(10, || {
                black_box(
                    c.clone()
                        .compare(rhs.clone(), CompareOperator::Gt, CompareMode::TOTAL_ORDER)?
                        .execute::<BoolArray>(&mut ctx)?,
                );
                Ok(())
            })? / N as f64;
            println!(
                "| {name} | {cname} | {bits:.2} | {dec:.3} | {sa:.0} | {filt:.0} | {cmp:.3} | {} |",
                encodings(&c)
            );
        }
    }
    Ok(())
}
