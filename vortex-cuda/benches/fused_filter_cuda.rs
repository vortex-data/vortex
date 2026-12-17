// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Resident two-wave decode, unfused decode/compare/packed-mask compaction, and full-width decode floor.
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation
)]

mod bench_config;

use std::time::Instant;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use futures::FutureExt;
use futures::executor::block_on;
use futures::future::BoxFuture;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Constant;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::dtype::DecimalDType;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::FoR;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::fused_filter::FusedFilterRequest;
use vortex_cuda::fused_filter::FusedMembership;
use vortex_cuda::fused_filter::FusedRange;
use vortex_cuda::fused_filter::PreparedFusedFilter;
use vortex_cuda::fused_filter::UnfusedFilterBenchmark;
use vortex_cuda::fused_filter::benchmark_export_fused;
use vortex_cuda::fused_filter::synthetic_membership_probe;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

const ROWS: usize = 16 * 1024 * 1024;
const SELECTIVITIES: &[f64] = &[0.01, 0.02, 0.10, 0.35, 0.60];

// Move encoded buffers, not decoded values, to the GPU before either timer starts.
fn resident<'a>(
    mut array: ArrayRef,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if array.is::<Constant>() {
            return Ok(array);
        }
        for i in 0..array.slots().len() {
            if let Some(child) = array.slots()[i].clone() {
                let child = resident(child, ctx).await?;
                // SAFETY: Only placement changes; every slot's values, dtype and length match.
                array = unsafe { array.with_slot(i, child)? };
            }
        }
        let mut buffers = Vec::new();
        for buffer in array.buffer_handles() {
            buffers.push(ctx.ensure_on_device(buffer)?);
        }
        // SAFETY: Uploads preserve bytes, extents and alignment.
        unsafe { array.with_buffers(buffers) }
    }
    .boxed()
}
fn request(lo: i64, hi: i64) -> FusedFilterRequest {
    FusedFilterRequest {
        ranges: vec![FusedRange {
            name: "key".to_owned(),
            lo,
            hi,
        }],
        equalities: Vec::new(),
        membership: Vec::new(),
        projected_fields: Some(vec!["payload".to_owned()]),
        filter_only_fields: Vec::new(),
        whole_filter: true,
        // Exercise the actual wave-2 primitive even at 60%. Threshold policy has separate tests.
        max_selectivity: 1.0,
        full_route_max_selectivity: 1.0,
    }
}
fn compressed_bytes(array: &ArrayRef) -> u64 {
    array
        .buffer_handles()
        .iter()
        .map(|b| b.len() as u64)
        .sum::<u64>()
        + array
            .slots()
            .iter()
            .flatten()
            .map(compressed_bytes)
            .sum::<u64>()
}
fn bench_shape(
    c: &mut Criterion,
    name: &str,
    source: ArrayRef,
    requests: Vec<(String, FusedFilterRequest)>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<()> {
    let compressed = compressed_bytes(&source);
    let source = block_on(resident(source, ctx))?;
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Bytes(compressed));
    for (label, request) in requests {
        let mut fused = block_on(PreparedFusedFilter::prepare(source.clone(), &request, ctx))?;
        let mut unfused = block_on(UnfusedFilterBenchmark::prepare(
            source.clone(),
            &request,
            ctx,
        ))?;
        // Exclude recording, lazy module loads and fixed scratch allocation from hot timings.
        let (_, outcome) = block_on(fused.execute(&request, ctx))?;
        eprintln!(
            "[fused_filter_bench] shape={name} case={label} compressed_bytes={compressed} rows={} survivors={}",
            outcome.input_rows, outcome.survivors
        );
        drop(block_on(unfused.filter(&request, ctx))?);
        block_on(unfused.decode_only(ctx))?;
        ctx.stream()
            .synchronize()
            .map_err(|e| vortex_err!("bench warmup: {e}"))?;
        for route in ["fused", "unfused_compare_packed_mask", "decode_only"] {
            let mut total_seconds = 0.0;
            let mut total_iterations = 0u64;
            group.bench_function(BenchmarkId::new(route, &label), |b| {
                b.iter_custom(|iterations| {
                    let start = Instant::now();
                    for _ in 0..iterations {
                        match route {
                            "fused" => {
                                std::hint::black_box(
                                    block_on(fused.execute(&request, ctx)).expect("fused"),
                                );
                            }
                            "unfused_compare_packed_mask" => {
                                std::hint::black_box(
                                    block_on(unfused.filter(&request, ctx)).expect("unfused"),
                                );
                            }
                            _ => {
                                block_on(unfused.decode_only(ctx)).expect("decode");
                            }
                        }
                        ctx.stream().synchronize().expect("bench completion");
                    }
                    let elapsed = start.elapsed();
                    total_seconds += elapsed.as_secs_f64();
                    total_iterations += iterations;
                    elapsed
                });
            });
            if total_seconds > 0.0 && total_iterations > 0 {
                eprintln!(
                    "[fused_filter_bench_result] shape={name} case={label} route={route} aggregate_us={:.3} compressed_GBps={:.3}",
                    total_seconds * 1e6 / total_iterations as f64,
                    compressed as f64 * total_iterations as f64 / total_seconds / 1e9
                );
            }
        }
    }
    group.finish();
    Ok(())
}

fn synthetic(c: &mut Criterion, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
    let mut cpu = VortexSession::empty().create_execution_ctx();
    for kind in ["for_i32_12bit", "dict_bp_codes", "decimal_i64_23bit"] {
        let (array, min, domain) = match kind {
            "for_i32_12bit" => {
                let input =
                    PrimitiveArray::from_iter((0..ROWS).map(|i| (i % 4096) as i32)).into_array();
                let packed = BitPacked::encode(&input, 12, &mut cpu)?.into_array();
                (
                    FoR::try_new(packed, (-2048i32).into())?.into_array(),
                    -2048,
                    4096,
                )
            }
            "dict_bp_codes" => {
                let codes =
                    PrimitiveArray::from_iter((0..ROWS).map(|i| (i % 256) as u16)).into_array();
                let codes = BitPacked::encode(&codes, 8, &mut cpu)?.into_array();
                (
                    DictArray::try_new(codes, PrimitiveArray::from_iter(0..256i32).into_array())?
                        .into_array(),
                    0,
                    256,
                )
            }
            _ => {
                let input = PrimitiveArray::from_iter((0..ROWS).map(|i| (i % (1 << 23)) as i64))
                    .into_array();
                let packed = BitPacked::encode(&input, 23, &mut cpu)?.into_array();
                (
                    DecimalByteParts::try_new(packed, DecimalDType::new(15, 2))?.into_array(),
                    0,
                    1 << 23,
                )
            }
        };
        let source =
            StructArray::from_fields(&[("key", array.clone()), ("payload", array)])?.into_array();
        let requests = SELECTIVITIES
            .iter()
            .map(|sel| {
                (
                    format!("sel_{sel:.2}"),
                    request(min, min + (f64::from(domain) * sel).ceil() as i64 - 1),
                )
            })
            .collect();
        bench_shape(c, kind, source, requests, ctx)?;
    }
    // Q6 with three predicates and the discount used by both waves.
    let day = BitPacked::encode(
        &PrimitiveArray::from_iter((0..ROWS).map(|i| (i % 2500) as i32)).into_array(),
        12,
        &mut cpu,
    )?
    .into_array();
    let discount = BitPacked::encode(
        &PrimitiveArray::from_iter((0..ROWS).map(|i| ((i / 2500) % 11) as i32)).into_array(),
        4,
        &mut cpu,
    )?
    .into_array();
    let quantity = BitPacked::encode(
        &PrimitiveArray::from_iter((0..ROWS).map(|i| ((i / 27500) % 50) as i32)).into_array(),
        6,
        &mut cpu,
    )?
    .into_array();
    let price = BitPacked::encode(
        &PrimitiveArray::from_iter((0..ROWS).map(|i| (i % (1 << 23)) as i64)).into_array(),
        23,
        &mut cpu,
    )?
    .into_array();
    let source = StructArray::from_fields(&[
        ("shipdate", day),
        ("discount", discount),
        ("quantity", quantity),
        ("extendedprice", price),
    ])?
    .into_array();
    let req = FusedFilterRequest {
        ranges: vec![
            FusedRange {
                name: "shipdate".into(),
                lo: 0,
                hi: 364,
            },
            FusedRange {
                name: "discount".into(),
                lo: 5,
                hi: 7,
            },
            FusedRange {
                name: "quantity".into(),
                lo: 0,
                hi: 23,
            },
        ],
        equalities: Vec::new(),
        membership: Vec::new(),
        projected_fields: Some(vec!["discount".into(), "extendedprice".into()]),
        filter_only_fields: Vec::new(),
        whole_filter: true,
        max_selectivity: 1.0,
        full_route_max_selectivity: 1.0,
    };
    bench_shape(
        c,
        "q6_synthetic",
        source,
        vec![("combined_about_2pct".into(), req)],
        ctx,
    )
}

fn extended_sources(c: &mut Criterion, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
    let mut cpu = VortexSession::empty().create_execution_ctx();
    let key = BitPacked::encode(
        &PrimitiveArray::from_iter((0..ROWS).map(|i| (i % 100) as i32)).into_array(),
        7,
        &mut cpu,
    )?
    .into_array();
    let text = DictArray::try_new(
        BitPacked::encode(
            &PrimitiveArray::from_iter((0..ROWS).map(|i| (i % 4) as u8)).into_array(),
            2,
            &mut cpu,
        )?
        .into_array(),
        VarBinViewArray::from_iter_str(["", "AIR", "long dictionary string payload", "RAIL"])
            .into_array(),
    )?
    .into_array();
    let mut group = c.benchmark_group("fused_extended_sources");
    for (kind, rates) in [("membership", [2, 20]), ("dict_codes", [10, 50])] {
        let source = StructArray::from_fields(&[
            ("key", key.clone()),
            (
                "payload",
                if kind == "membership" {
                    key.clone()
                } else {
                    text.clone()
                },
            ),
        ])?
        .into_array();
        let compressed = compressed_bytes(&source);
        let source = block_on(resident(source, ctx))?;
        group.throughput(Throughput::Bytes(compressed));
        for rate in rates {
            let mut req = request(0, rate - 1);
            if kind == "membership" {
                req.ranges.clear();
                req.whole_filter = false;
                req.membership.push(FusedMembership {
                    name: "key".into(),
                    selectivity_rank: 0,
                    num_keys: u64::try_from(rate)?,
                    generation: None,
                    probe: block_on(synthetic_membership_probe((0..rate).collect(), ctx))?,
                });
            }
            let mut plan = block_on(PreparedFusedFilter::prepare(source.clone(), &req, ctx))?;
            let run =
                |plan: &mut PreparedFusedFilter, ctx: &mut CudaExecutionCtx| -> VortexResult<()> {
                    let (output, outcome) = block_on(plan.execute(&req, ctx))?;
                    assert!(outcome.compacted_batches > 0);
                    // Include the survivor offsets/chars writer for dictionary outputs.
                    let mut arrow = block_on(benchmark_export_fused(output, ctx))?;
                    // SAFETY: This fresh export owns its Arrow C release callback.
                    if let Some(release) = arrow.array.release {
                        unsafe { release(&raw mut arrow.array) };
                    }
                    ctx.stream()
                        .synchronize()
                        .map_err(|e| vortex_err!("extended benchmark: {e}"))
                };
            run(&mut plan, ctx)?;
            group.bench_function(BenchmarkId::new(kind, rate), |b| {
                b.iter(|| run(&mut plan, ctx).unwrap())
            });
        }
    }
    group.finish();
    Ok(())
}

fn benchmark(c: &mut Criterion) {
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default()
        .with_handle(runtime.handle())
        .with_some(CudaSession::try_default().unwrap());
    let mut ctx = CudaSession::create_execution_ctx(&session)
        .unwrap()
        .with_require_gpu_decode(true)
        .with_dictionary_export(vortex_cuda::DictionaryExport::Decode);
    synthetic(c, &mut ctx).unwrap();
    extended_sources(c, &mut ctx).unwrap();
}
criterion::criterion_group! { name = benches; config = bench_config::cuda_bench_config(); targets = benchmark }
#[cuda_available]
criterion::criterion_main!(benches);
#[cuda_not_available]
fn main() {}
