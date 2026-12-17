// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! GPU-event A/B timings of the pinned carrier kernels, excluding child kernels.
#![expect(clippy::unwrap_used)]

mod bench_config;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use criterion::Criterion;
use criterion::Throughput;
use futures::FutureExt;
use futures::executor::block_on;
use futures::future::BoxFuture;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Constant;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::PType;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArrayExt;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::runend::RunEnd;
use vortex::error::VortexResult;
use vortex::session::VortexSession;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::fused_filter::NarrowCarrierBenchmark;
use vortex_cuda::fused_filter::timing::KernelTimer;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

const ROWS: usize = 60_000_000;

fn resident<'a>(
    mut input: ArrayRef,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if input.is::<Constant>() {
            return Ok(input);
        }
        for i in 0..input.slots().len() {
            if let Some(child) = input.slots()[i].clone() {
                let child = resident(child, ctx).await?;
                // SAFETY: Only buffer placement changes; the child is otherwise identical.
                input = unsafe { input.with_slot(i, child)? };
            }
        }
        let mut buffers = Vec::new();
        for buffer in input.buffer_handles() {
            buffers.push(ctx.ensure_on_device(buffer)?);
        }
        // SAFETY: Uploads preserve every buffer byte, extent and alignment.
        unsafe { input.with_buffers(buffers) }
    }
    .boxed()
}

fn bench(c: &mut Criterion, label: &str, input: ArrayRef) -> VortexResult<()> {
    let target = input.dtype().as_ptype();
    bench_shape(c, label, input, target, None)
}

fn bench_shape(
    c: &mut Criterion,
    label: &str,
    input: ArrayRef,
    target: PType,
    percent: Option<u32>,
) -> VortexResult<()> {
    bench_pair(c, label, input, target, percent, false)
}

fn bench_pair(
    c: &mut Criterion,
    label: &str,
    input: ArrayRef,
    target: PType,
    percent: Option<u32>,
    clustered: bool,
) -> VortexResult<()> {
    let session = vortex_cuda::cuda_session();
    let mut upload = CudaSession::create_execution_ctx(&session)?;
    let input = block_on(resident(input, &mut upload))?;
    let mut group = c.benchmark_group("narrow_cuda");
    group.throughput(Throughput::Elements(input.len() as u64));
    {
        let timer = KernelTimer(Arc::default(), input.len());
        let nanos = Arc::clone(&timer.0);
        let mut ctx = CudaSession::create_execution_ctx(&session)?
            .with_require_gpu_decode(true)
            .with_launch_strategy(Arc::new(timer));
        let mut producer = if clustered {
            block_on(NarrowCarrierBenchmark::prepare_clustered(
                input, target, &mut ctx,
            ))?
        } else {
            block_on(NarrowCarrierBenchmark::prepare(
                input, target, percent, &mut ctx,
            ))?
        };
        // Uploads, lazy kernel loading and fixed sink allocations are outside samples.
        block_on(producer.run(&mut ctx))?;
        group.bench_function(label, |b| {
            b.iter_custom(|iters| {
                nanos.store(0, Ordering::Relaxed);
                for _ in 0..iters {
                    block_on(producer.run(&mut ctx)).unwrap();
                }
                Duration::from_nanos(nanos.load(Ordering::Relaxed))
            });
        });
    }
    group.finish();
    Ok(())
}

fn benchmark(c: &mut Criterion) {
    let mut cpu = VortexSession::empty().create_execution_ctx();
    for bw in [7u8, 17, 24] {
        let mask = (1u32 << bw) - 1;
        let input =
            PrimitiveArray::from_iter((0..ROWS).map(|i| (u32::try_from(i).unwrap() * 17) & mask))
                .into_array();
        bench(
            c,
            &format!("narrow_bitpacked_u32/bw{bw}"),
            BitPacked::encode(&input, bw, &mut cpu)
                .unwrap()
                .into_array(),
        )
        .unwrap();
    }
    for bw in 2..=6u8 {
        let mask = (1u8 << bw) - 1;
        let input =
            PrimitiveArray::from_iter((0..ROWS).map(|i| u8::try_from(i % 256).unwrap() & mask))
                .into_array();
        bench(
            c,
            &format!("narrow_bitpacked_u8/bw{bw}"),
            BitPacked::encode(&input, bw, &mut cpu)
                .unwrap()
                .into_array(),
        )
        .unwrap();
    }
    // Same-width, checked stores and null validity in both full and mode-2 sinks.
    // Non-aligned starts and short final chunks exercise encoded block clipping.
    for (label, target, nullable, start, rows) in [
        ("u32_full", PType::U32, false, 0, ROWS),
        ("u32_i32_checked", PType::I32, false, 0, ROWS),
        ("u32_i16_checked", PType::I16, false, 0, ROWS),
        ("u32_nullable", PType::U32, true, 0, ROWS),
        ("u32_partial", PType::U32, false, 5, ROWS - 13),
        ("u8_partial_nullable", PType::U8, true, 1023, ROWS - 13),
    ] {
        let bw = match target {
            PType::U8 => 5,
            PType::I16 => 14,
            _ => 17,
        };
        let validity = if nullable {
            Validity::from_iter((0..rows + start).map(|i| i % 11 != 0))
        } else {
            Validity::NonNullable
        };
        let raw = if target == PType::U8 {
            PrimitiveArray::new(
                Buffer::from(
                    (0..rows + start)
                        .map(|i| u8::try_from(i % 32).unwrap())
                        .collect::<Vec<_>>(),
                ),
                validity,
            )
            .into_array()
        } else {
            let mask = (1u32 << bw) - 1;
            PrimitiveArray::new(
                Buffer::from(
                    (0..rows + start)
                        .map(|i| (u32::try_from(i).unwrap() * 17) & mask)
                        .collect::<Vec<_>>(),
                ),
                validity,
            )
            .into_array()
        };
        let input = BitPacked::encode(&raw, bw, &mut cpu)
            .unwrap()
            .into_array()
            .slice(start..start + rows)
            .unwrap();
        for percent in [None, Some(1), Some(10), Some(50)] {
            let sink = percent.map_or_else(|| "full".into(), |p| format!("mode2_{p}pct"));
            bench_shape(
                c,
                &format!("bitpacked_shapes/{label}/{sink}"),
                input.clone(),
                target,
                percent,
            )
            .unwrap();
        }
    }
    let raw = PrimitiveArray::from_iter((0u32..4096).map(|i| (i * 17) % 4096).cycle().take(ROWS))
        .into_array();
    let packed = BitPacked::encode(&raw, 12, &mut cpu).unwrap().into_array();
    let codes = PrimitiveArray::from_iter((0u8..4).cycle().take(ROWS)).into_array();
    let parts = BitPacked::into_parts(BitPacked::encode(&codes, 2, &mut cpu).unwrap());
    // Nullable-but-all-valid codes bypass the interpreter, isolating narrow_dict.
    let codes = BitPacked::try_new(
        parts.packed,
        PType::U8,
        Validity::AllValid,
        parts.patches,
        2,
        ROWS,
        0,
    )
    .unwrap()
    .into_array();
    let dict = DictArray::try_new(
        codes,
        PrimitiveArray::from_iter([100u32, 200, 300, 400]).into_array(),
    )
    .unwrap()
    .into_array();
    {
        for (label, input, target) in [
            ("bitpacked_u32_i16", packed.clone(), PType::I16),
            ("bitpacked_u32_u32", packed, PType::U32),
            ("dict_packed_u8_u32", dict, PType::U32),
        ] {
            for (percent, clustered) in [
                (1, false),
                (10, false),
                (50, false),
                (10, true),
                (100, false),
            ] {
                bench_pair(
                    c,
                    &format!("{label}/mode2_{percent}pct_clustered{clustered}"),
                    input.clone(),
                    target,
                    Some(percent),
                    clustered,
                )
                .unwrap();
            }
        }
    }
    for (label, lengths) in [("1.5", [1, 2]), ("4", [4, 4]), ("1000", [1000, 1000])] {
        let mut ends = Vec::new();
        let mut values = Vec::new();
        let mut end = 0usize;
        while end < ROWS {
            end = (end + lengths[ends.len() % 2]).min(ROWS);
            ends.push(u32::try_from(end).unwrap());
            values.push(u32::try_from(values.len()).unwrap());
        }
        let input = RunEnd::try_new(
            PrimitiveArray::from_iter(ends).into_array(),
            PrimitiveArray::from_iter(values).into_array(),
            &mut cpu,
        )
        .unwrap()
        .into_array();
        bench(c, &format!("narrow_fused_runend/avg{label}"), input).unwrap();
    }
    // Real Delta transform of a sorted key. Its transposed differences yield
    // predominantly one- and two-row code runs, plus chunk seeds.
    let keys = PrimitiveArray::from_iter((0..ROWS).map(|i| (i / 3) as u64));
    let delta = Delta::try_from_primitive_array(&keys, &mut cpu).unwrap();
    let deltas = delta
        .deltas()
        .clone()
        .execute::<PrimitiveArray>(&mut cpu)
        .unwrap();
    let mut dictionary = Vec::new();
    let mut codes = Vec::with_capacity(deltas.len());
    for value in deltas.as_slice::<u64>() {
        let code = dictionary
            .iter()
            .position(|v| v == value)
            .unwrap_or_else(|| {
                dictionary.push(*value);
                dictionary.len() - 1
            });
        codes.push(u8::try_from(code).unwrap());
    }
    let codes_bw =
        u8::try_from(8 - codes.iter().copied().max().unwrap_or(0).leading_zeros()).unwrap();
    let raw_codes = PrimitiveArray::from_iter(codes).into_array();
    let values = PrimitiveArray::from_iter(dictionary).into_array();
    for packed in [false, true] {
        let codes = if packed {
            BitPacked::encode(&raw_codes, codes_bw, &mut cpu)
                .unwrap()
                .into_array()
        } else {
            raw_codes.clone()
        };
        let child = DictArray::try_new(codes, values.clone())
            .unwrap()
            .into_array();
        let input = Delta::try_new(
            delta.bases().clone(),
            child,
            delta.validity().unwrap(),
            delta.offset(),
            ROWS,
        )
        .unwrap()
        .into_array();
        let label = if packed {
            "narrow_delta_dict_u64/packed_codes"
        } else {
            "narrow_delta_dict_u64/primitive_codes"
        };
        bench(c, label, input).unwrap();
    }
    let codes = RunEnd::encode(raw_codes, &mut cpu).unwrap().into_array();
    let child = DictArray::try_new(codes, values).unwrap().into_array();
    let input = Delta::try_new(
        delta.bases().clone(),
        child,
        delta.validity().unwrap(),
        delta.offset(),
        ROWS,
    )
    .unwrap()
    .into_array();
    bench(c, "narrow_delta_dict_u64/short_code_runs", input).unwrap();
}

criterion::criterion_group! { name = benches; config = bench_config::cuda_bench_config(); targets = benchmark }
#[cuda_available]
criterion::criterion_main!(benches);
#[cuda_not_available]
fn main() {}
