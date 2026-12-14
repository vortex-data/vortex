// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scratch experiment: compress bf16 model weights with Vortex encodings.
//!
//! Input: a file of `[u32 name_len][name][u64 n][n x u16 bf16 bits]` records.

#![allow(clippy::unwrap_used, clippy::cast_possible_truncation, clippy::print_stdout)]

use std::time::Duration;
use std::time::Instant;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::session::ArraySession;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CompressionSession;
use vortex_buffer::Buffer;
use vortex_pco::Pco;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;
use vortex_session::VortexSession;
use vortex_zstd::Zstd;

struct Tensor {
    name: String,
    bits: Vec<u16>,
}

fn load(path: &str) -> Vec<Tensor> {
    let data = std::fs::read(path).unwrap();
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let nl = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        let name = String::from_utf8(data[i..i + nl].to_vec()).unwrap();
        i += nl;
        let n = u64::from_le_bytes(data[i..i + 8].try_into().unwrap()) as usize;
        i += 8;
        let bits = data[i..i + 2 * n]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        i += 2 * n;
        out.push(Tensor { name, bits });
    }
    out
}

fn prim<T: vortex_array::dtype::NativePType>(v: Vec<T>) -> PrimitiveArray {
    PrimitiveArray::new(Buffer::from(v), Validity::NonNullable)
}

fn decode_secs(arrays: &[ArrayRef], ctx: &mut ExecutionCtx) -> Duration {
    let start = Instant::now();
    for a in arrays {
        let p = a.clone().execute::<PrimitiveArray>(ctx).unwrap();
        std::hint::black_box(p);
    }
    start.elapsed()
}

/// Exponent byte of a bf16.
fn exp_of(b: u16) -> u8 {
    ((b >> 7) & 0xFF) as u8
}
/// Sign bit in bit 7, mantissa in bits 0..7.
fn sm_of(b: u16) -> u8 {
    (((b >> 8) & 0x80) | (b & 0x7F)) as u8
}

struct Row {
    name: &'static str,
    bytes: u64,
    enc: Duration,
    dec: Duration,
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let only_large = std::env::args().nth(2).is_some();
    let session = VortexSession::empty()
        .with::<ArraySession>()
        .with::<KernelSession>()
        .with::<AggregateFnSession>()
        .with::<MemorySession>()
        .with::<CompressionSession>();
    vortex_aggregates::initialize(&session);
    vortex_pivco::initialize(&session);
    let mut ctx = session.create_execution_ctx();

    let mut tensors = load(&path);
    if only_large {
        tensors.retain(|t| t.bits.len() >= 1 << 16);
    }
    let n: usize = tensors.iter().map(|t| t.bits.len()).sum();
    println!("tensors={} params={n} raw_bytes={}", tensors.len(), 2 * n);

    let default: BtrBlocksCompressor = BtrBlocksCompressorBuilder::from_session(&session)
        .unrestricted()
        .build();
    let compact: BtrBlocksCompressor = BtrBlocksCompressorBuilder::from_session(&session)
        .unrestricted()
        .with_compact()
        .build();

    let mut rows: Vec<Row> = Vec::new();

    // Strategies that produce a list of arrays per tensor. Decode reconstructs each stream.
    type Strat = dyn Fn(&Tensor, &mut ExecutionCtx) -> Vec<ArrayRef>;
    let pha = ByteOptions::pha().with_block_size(vortex_pivco::DEFAULT_BLOCK_SIZE);
    let ph = ByteOptions::ph().with_block_size(vortex_pivco::DEFAULT_BLOCK_SIZE);

    let strategies: Vec<(&'static str, Box<Strat>)> = vec![
        (
            "raw u16",
            Box::new(|t, _| vec![prim(t.bits.clone()).into_array()]),
        ),
        (
            "btrblocks(u16 bits)",
            Box::new(|t, ctx| {
                vec![default
                    .compress(&prim(t.bits.clone()).into_array(), ctx)
                    .unwrap()]
            }),
        ),
        (
            "btrblocks(f32 upcast)",
            Box::new(|t, ctx| {
                let f: Vec<f32> = t.bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
                vec![default.compress(&prim(f).into_array(), ctx).unwrap()]
            }),
        ),
        (
            "btrblocks compact(f32 upcast)",
            Box::new(|t, ctx| {
                let f: Vec<f32> = t.bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
                vec![compact.compress(&prim(f).into_array(), ctx).unwrap()]
            }),
        ),
        (
            "zstd-3(u16)",
            Box::new(|t, ctx| {
                vec![Zstd::from_primitive(&prim(t.bits.clone()), 3, 1 << 16, ctx)
                    .unwrap()
                    .into_array()]
            }),
        ),
        (
            "zstd-22(u16)",
            Box::new(|t, ctx| {
                vec![Zstd::from_primitive(&prim(t.bits.clone()), 22, 1 << 16, ctx)
                    .unwrap()
                    .into_array()]
            }),
        ),
        (
            "pco-8(u16)",
            Box::new(|t, ctx| {
                let p = prim(t.bits.clone());
                vec![Pco::from_primitive(p.as_view(), 8, 0, ctx).unwrap().into_array()]
            }),
        ),
        (
            "pco-8(f32 upcast)",
            Box::new(|t, ctx| {
                let f: Vec<f32> = t.bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
                let p = prim(f);
                vec![Pco::from_primitive(p.as_view(), 8, 0, ctx).unwrap().into_array()]
            }),
        ),
        (
            "split: pivco-PHA(exp) + raw(sign|mant)",
            Box::new(move |t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pivco::encode_with_options(e.as_view(), pha, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
        (
            "split: pivco-PH(exp) + raw(sign|mant)",
            Box::new(move |t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pivco::encode_with_options(e.as_view(), ph, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
        (
            "split: pivco(exp) + pivco(sign|mant)",
            Box::new(move |t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pivco::encode_with_options(e.as_view(), pha, ctx).unwrap().into_array(),
                    Pivco::encode_with_options(sm.as_view(), pha, ctx).unwrap().into_array(),
                ]
            }),
        ),
        (
            "split: pivco(hi byte) + pivco(lo byte)",
            Box::new(move |t, ctx| {
                let hi = prim(t.bits.iter().map(|b| (b >> 8) as u8).collect());
                let lo = prim(t.bits.iter().map(|b| (b & 0xFF) as u8).collect());
                vec![
                    Pivco::encode_with_options(hi.as_view(), pha, ctx).unwrap().into_array(),
                    Pivco::encode_with_options(lo.as_view(), pha, ctx).unwrap().into_array(),
                ]
            }),
        ),
        (
            "split: btrblocks(exp) + btrblocks(sign|mant)",
            Box::new(|t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    default.compress(&e.into_array(), ctx).unwrap(),
                    default.compress(&sm.into_array(), ctx).unwrap(),
                ]
            }),
        ),
        (
            "split: zstd-3(exp) + raw(sign|mant)",
            Box::new(|t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Zstd::from_primitive(&e, 3, 1 << 16, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
        (
            "split: pco-8(exp) + raw(sign|mant)",
            Box::new(|t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pco::from_primitive(e.as_view(), 8, 0, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
    ];

    let mut example_trees: Vec<(String, String)> = Vec::new();
    for (name, strat) in &strategies {
        let mut bytes = 0u64;
        let mut enc = Duration::ZERO;
        let mut all = Vec::new();
        for t in &tensors {
            let start = Instant::now();
            let arrays = strat(t, &mut ctx);
            enc += start.elapsed();
            bytes += arrays.iter().map(|a| a.nbytes()).sum::<u64>();
            all.extend(arrays);
        }
        if name.starts_with("btrblocks") || name.contains("btrblocks(exp)") {
            // Show what the compressor picked for the largest tensor.
            let largest = tensors.iter().max_by_key(|t| t.bits.len()).unwrap();
            let arrays = strat(largest, &mut ctx);
            for a in arrays {
                example_trees.push((name.to_string(), format!("{}", a.display_tree())));
            }
        }
        let dec = decode_secs(&all, &mut ctx);
        rows.push(Row {
            name,
            bytes,
            enc,
            dec,
        });
        println!("done {name}");
    }

    println!();
    println!(
        "| strategy | bytes | bits/param | ratio | encode MB/s | decode MB/s |\n|---|---:|---:|---:|---:|---:|"
    );
    let raw = (2 * n) as f64;
    for r in &rows {
        println!(
            "| {} | {} | {:.3} | {:.3}x | {:.0} | {:.0} |",
            r.name,
            r.bytes,
            r.bytes as f64 * 8.0 / n as f64,
            raw / r.bytes as f64,
            raw / 1e6 / r.enc.as_secs_f64(),
            raw / 1e6 / r.dec.as_secs_f64(),
        );
    }
    println!();
    for (name, tree) in example_trees {
        println!("--- {name} (largest tensor)\n{tree}");
    }
    let _ = tensors.first().map(|t| &t.name);
}
