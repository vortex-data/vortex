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
    shape: Vec<usize>,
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
        let nd = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        let shape: Vec<usize> = (0..nd)
            .map(|d| u64::from_le_bytes(data[i + 8 * d..i + 8 * d + 8].try_into().unwrap()) as usize)
            .collect();
        i += 8 * nd;
        let n = u64::from_le_bytes(data[i..i + 8].try_into().unwrap()) as usize;
        i += 8;
        let bits = data[i..i + 2 * n]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        i += 2 * n;
        out.push(Tensor { name, shape, bits });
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

/// The tensor's values in column-major order (2-D tensors only).
fn column_major(t: &Tensor) -> Vec<u16> {
    if t.shape.len() != 2 {
        return t.bits.clone();
    }
    let (r, c) = (t.shape[0], t.shape[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(t.bits[i * c + j]);
        }
    }
    out
}

/// hi = dict code of `(exp, top k mantissa bits)` coded with PIVCO;
/// lo = `sign << (7 - k) | low (7 - k) mantissa bits`, left to BtrBlocks (bit-packing).
fn joint_split(
    bits: &[u16],
    k: u32,
    opts: ByteOptions,
    compressor: &BtrBlocksCompressor,
    ctx: &mut ExecutionCtx,
) -> Vec<ArrayRef> {
    let lo_bits = 7 - k;
    let key = |b: u16| (b & 0x7FFF) >> lo_bits;
    let mut keys: Vec<u16> = bits.iter().map(|b| key(*b)).collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() > 256 {
        // Too many symbols for a u8 alphabet: take one fewer mantissa bit into the symbol.
        return joint_split(bits, k - 1, opts, compressor, ctx);
    }
    let mut rank = vec![0u8; 1 << (15 - lo_bits)];
    for (i, k) in keys.iter().enumerate() {
        rank[*k as usize] = i as u8;
    }
    let codes = prim(bits.iter().map(|b| rank[key(*b) as usize]).collect::<Vec<u8>>());
    let lo = prim(
        bits.iter()
            .map(|b| ((((b >> 15) as u8) << lo_bits) | (b & ((1 << lo_bits) - 1)) as u8))
            .collect::<Vec<u8>>(),
    );
    let codes = Pivco::encode_with_options(codes.as_view(), opts, ctx)
        .unwrap()
        .into_array();
    let hi = vortex_array::arrays::DictArray::try_new(codes, prim(keys).into_array())
        .unwrap()
        .into_array();
    vec![hi, compressor.compress(&lo.into_array(), ctx).unwrap()]
}

/// Same split as [`joint_split`], but the cascading compressor picks every encoding.
fn joint_btr(
    bits: &[u16],
    k: u32,
    compressor: &BtrBlocksCompressor,
    ctx: &mut ExecutionCtx,
) -> Vec<ArrayRef> {
    let lo_bits = 7 - k;
    let hi = prim(bits.iter().map(|b| (b & 0x7FFF) >> lo_bits).collect::<Vec<u16>>());
    let lo = prim(
        bits.iter()
            .map(|b| ((((b >> 15) as u8) << lo_bits) | (b & ((1 << lo_bits) - 1)) as u8))
            .collect::<Vec<u8>>(),
    );
    vec![
        compressor.compress(&hi.into_array(), ctx).unwrap(),
        compressor.compress(&lo.into_array(), ctx).unwrap(),
    ]
}

/// [`joint_split`] on chunks of `chunk` values, so every chunk gets its own PIVCO tree.
fn joint_split_chunked(
    bits: &[u16],
    k: u32,
    chunk: usize,
    opts: ByteOptions,
    compressor: &BtrBlocksCompressor,
    ctx: &mut ExecutionCtx,
) -> Vec<ArrayRef> {
    bits.chunks(chunk)
        .flat_map(|c| joint_split(c, k, opts, compressor, ctx))
        .collect()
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

    let default: &'static BtrBlocksCompressor = Box::leak(Box::new(
        BtrBlocksCompressorBuilder::from_session(&session)
            .unrestricted()
            .build(),
    ));
    let compact: &'static BtrBlocksCompressor = Box::leak(Box::new(
        BtrBlocksCompressorBuilder::from_session(&session)
            .unrestricted()
            .with_compact()
            .build(),
    ));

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
            Box::new(move |t, ctx| {
                vec![default
                    .compress(&prim(t.bits.clone()).into_array(), ctx)
                    .unwrap()]
            }),
        ),
        (
            "btrblocks(f32 upcast)",
            Box::new(move |t, ctx| {
                let f: Vec<f32> = t.bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
                vec![default.compress(&prim(f).into_array(), ctx).unwrap()]
            }),
        ),
        (
            "btrblocks compact(f32 upcast)",
            Box::new(move |t, ctx| {
                let f: Vec<f32> = t.bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
                vec![compact.compress(&prim(f).into_array(), ctx).unwrap()]
            }),
        ),
        (
            "zstd-3(u16)",
            Box::new(move |t, ctx| {
                vec![Zstd::from_primitive(&prim(t.bits.clone()), 3, 1 << 16, ctx)
                    .unwrap()
                    .into_array()]
            }),
        ),
        (
            "zstd-22(u16)",
            Box::new(move |t, ctx| {
                vec![Zstd::from_primitive(&prim(t.bits.clone()), 22, 1 << 16, ctx)
                    .unwrap()
                    .into_array()]
            }),
        ),
        (
            "pco-8(u16)",
            Box::new(move |t, ctx| {
                let p = prim(t.bits.clone());
                vec![Pco::from_primitive(p.as_view(), 8, 0, ctx).unwrap().into_array()]
            }),
        ),
        (
            "pco-8(f32 upcast)",
            Box::new(move |t, ctx| {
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
            Box::new(move |t, ctx| {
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
            Box::new(move |t, ctx| {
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
            Box::new(move |t, ctx| {
                let e = prim(t.bits.iter().map(|b| u16::from(exp_of(*b))).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pco::from_primitive(e.as_view(), 8, 0, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
        (
            "joint k=2: dict(exp,mant_hi2)->pivco + btrblocks(sign,mant_lo5)",
            Box::new(move |t, ctx| joint_split(&t.bits, 2, pha, default, ctx)),
        ),
        (
            "joint k=3: dict(exp,mant_hi3)->pivco + btrblocks(sign,mant_lo4)",
            Box::new(move |t, ctx| joint_split(&t.bits, 3, pha, default, ctx)),
        ),
        (
            "joint k=3, column-major",
            Box::new(move |t, ctx| joint_split(&column_major(t), 3, pha, default, ctx)),
        ),
        (
            "split: pivco(exp) + raw, column-major",
            Box::new(move |t, ctx| {
                let bits = column_major(t);
                let e = prim(bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    Pivco::encode_with_options(e.as_view(), pha, ctx).unwrap().into_array(),
                    sm.into_array(),
                ]
            }),
        ),
        (
            "joint k=3, both streams -> btrblocks (unrestricted)",
            Box::new(move |t, ctx| joint_btr(&t.bits, 3, default, ctx)),
        ),
        (
            "joint k=3, both streams -> btrblocks compact",
            Box::new(move |t, ctx| joint_btr(&t.bits, 3, compact, ctx)),
        ),
        (
            "split exp/sm, both -> btrblocks compact",
            Box::new(move |t, ctx| {
                let e = prim(t.bits.iter().map(|b| exp_of(*b)).collect());
                let sm = prim(t.bits.iter().map(|b| sm_of(*b)).collect());
                vec![
                    compact.compress(&e.into_array(), ctx).unwrap(),
                    compact.compress(&sm.into_array(), ctx).unwrap(),
                ]
            }),
        ),
        (
            "joint k=3, best orientation per tensor",
            Box::new(move |t, ctx| {
                let a = joint_split(&t.bits, 3, pha, default, ctx);
                let b = joint_split(&column_major(t), 3, pha, default, ctx);
                let size = |v: &Vec<ArrayRef>| v.iter().map(|x| x.nbytes()).sum::<u64>();
                if size(&b) < size(&a) { b } else { a }
            }),
        ),
        (
            "joint k=3, best orientation, pivco tree per 64K chunk",
            Box::new(move |t, ctx| {
                let a = joint_split_chunked(&t.bits, 3, 1 << 16, pha, default, ctx);
                let b = joint_split_chunked(&column_major(t), 3, 1 << 16, pha, default, ctx);
                let size = |v: &Vec<ArrayRef>| v.iter().map(|x| x.nbytes()).sum::<u64>();
                if size(&b) < size(&a) { b } else { a }
            }),
        ),
        (
            "split: pco-8(exp as u8) + raw(sign|mant)",
            Box::new(move |t, ctx| {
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
    let filter = std::env::var("STRATS").ok();
    for (name, strat) in &strategies {
        if let Some(f) = &filter {
            if !f.split(',').any(|x| name.contains(x)) {
                continue;
            }
        }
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
        if name.contains("btrblocks") {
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
        println!(
            "ROW | {name} | {bytes} | {:.3} | {:.3}x | {:.0} | {:.0} |",
            bytes as f64 * 8.0 / n as f64,
            (2 * n) as f64 / bytes as f64,
            (2 * n) as f64 / 1e6 / enc.as_secs_f64(),
            (2 * n) as f64 / 1e6 / dec.as_secs_f64(),
        );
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
