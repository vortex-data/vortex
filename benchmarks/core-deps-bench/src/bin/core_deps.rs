// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Single-threaded `benchfmt` benchmarks for PR #13612 (trimming `enum-iterator`, `rand`, and
//! `twox-hash` defaults in core crates) plus the `BitPacked` compare cases flagged by CodSpeed.
//!
//! Uses only APIs present on both the base commit (`Stat::all()`) and PR #13612 so the exact same
//! crate builds against both commits.
//!
//! Recommended CLI invocation:
//! ```sh
//! cp Cargo.lock benchmarks/core-deps-bench/Cargo.lock
//! cargo run --manifest-path benchmarks/core-deps-bench/Cargo.toml --release --bin core_deps -- \
//!     -bench '.*' -benchtime 500ms -count 6 -cpu 1 -benchmem | tee bench.txt
//! ```

#![expect(clippy::cast_possible_truncation)]
#![expect(clippy::unwrap_used)]

use std::hint::black_box;

use benchfmt::CountingAlloc;
use benchfmt::Suite;
use vortex_aggregates::approx_distinct::HyperLogLog;
use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::session::ArraySession;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsSet;
use vortex_array::stats::as_stat_bitset_bytes;
use vortex_array::test_harness::mark_optimized;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_compressor::CascadingCompressor;
use vortex_compressor::aligned_chunk_slices;
use vortex_compressor::builtins::StringDictScheme;
use vortex_compressor::sample_aligned_chunks;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::CompressorContext;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::Encoded;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_compressor::scheme::Scheme;
use vortex_compressor::stats::ArrayAndStats;
use vortex_error::VortexResult;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArray;
use vortex_fastlanes::BitPackedData;
use vortex_fastlanes::BitWidths;
use vortex_session::VortexSession;

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc::new();

fn i64_stats(offset: i64) -> StatsSet {
    StatsSet::from_iter([
        (Stat::Min, Precision::exact(ScalarValue::from(offset))),
        (Stat::Max, Precision::exact(ScalarValue::from(offset + 100))),
        (Stat::Sum, Precision::exact(ScalarValue::from(offset * 7))),
        (Stat::NullCount, Precision::exact(ScalarValue::from(3u64))),
        (Stat::IsConstant, Precision::exact(ScalarValue::from(false))),
        (Stat::IsSorted, Precision::exact(ScalarValue::from(true))),
        (
            Stat::IsStrictSorted,
            Precision::exact(ScalarValue::from(true)),
        ),
        (
            Stat::UncompressedSizeInBytes,
            Precision::exact(ScalarValue::from(800u64)),
        ),
    ])
}

fn register_stats<'a>(suite: Suite<'a>) -> Suite<'a> {
    let mut suite = suite
        .bench("StatAllIter", |bencher| {
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                let mut sum = 0usize;
                for stat in Stat::all() {
                    sum += usize::from(u8::from(stat));
                }
                black_box(sum);
            }
        })
        .bench("StatsMergeOrdered", |bencher| {
            let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
            let left = i64_stats(0);
            let right = i64_stats(1000);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(black_box(left.clone()).merge_ordered(&right, &dtype));
            }
        })
        .bench("StatsMergeUnordered", |bencher| {
            let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
            let left = i64_stats(0);
            let right = i64_stats(1000);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(black_box(left.clone()).merge_unordered(&right, &dtype));
            }
        });

    let all_stats: Vec<Stat> = Stat::all().collect();
    for count in [0usize, 3, all_stats.len()] {
        let slice = all_stats[..count].to_vec();
        suite = suite.bench(format!("AsStatBitsetBytes/n={count}"), move |bencher| {
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(as_stat_bitset_bytes(black_box(&slice)));
            }
        });
    }

    suite
}

#[derive(Debug)]
struct NoopSampleScheme;

impl Scheme for NoopSampleScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bench.noop_sample"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Ok(Encoded::leaf(
            ConstantArray::new(0u32, data.array().len()).into_array(),
        ))
    }
}

#[derive(Debug)]
struct NoopHighRatioStringScheme;

impl Scheme for NoopHighRatioStringScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bench.noop_high_ratio_string"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(1_000.0))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Ok(Encoded::leaf(
            ConstantArray::new("", data.array().len()).into_array(),
        ))
    }
}

fn register_compressor<'a>(suite: Suite<'a>) -> Suite<'a> {
    let mut suite = suite;
    for chunks in [8u32, 16, 64] {
        // 1% sampling mirrors `sample_rows`.
        let len = chunks as usize * 100 * 1024;
        suite = suite.bench(
            format!("AlignedChunkSlices/chunks={chunks}"),
            move |bencher| {
                bencher.report_allocs();
                bencher.reset_timer();
                while bencher.keep_running() {
                    black_box(aligned_chunk_slices(black_box(len), 1024, chunks));
                }
            },
        );
    }

    for chunks in [8u32, 16] {
        let len = chunks as usize * 100 * 1024;
        let array = PrimitiveArray::new(Buffer::from_iter(0..len as u32), Validity::NonNullable)
            .into_array();
        suite = suite.bench(
            format!("SampleAlignedChunks/chunks={chunks}"),
            move |bencher| {
                bencher.report_allocs();
                bencher.reset_timer();
                while bencher.keep_running() {
                    black_box(sample_aligned_chunks(black_box(&array), 1024, chunks));
                }
            },
        );
    }

    for len in [65_536usize, 1_048_576] {
        let array = PrimitiveArray::new(Buffer::from_iter(0..len as u32), Validity::NonNullable)
            .into_array();
        suite = suite.bench(format!("SampledCompress/len={len}"), move |bencher| {
            let session = VortexSession::empty();
            let mut ctx = session.create_execution_ctx();
            let compressor = CascadingCompressor::new(vec![&NoopSampleScheme]);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(compressor.compress(black_box(&array), &mut ctx).unwrap());
            }
        });
    }

    // Use a high `best_so_far` so `StringDictScheme` runs the `sample_slices`-backed probe
    // (head probe only when unique; head + full probe when repeated) without building a trial
    // dictionary.
    for (label, distinct) in [("unique", 65_536usize), ("repeated", 20_000)] {
        let rows = 65_536usize;
        let values: Vec<String> = (0..rows)
            .map(|idx| {
                let value = idx % distinct;
                format!(
                    "{:016x}-value-{value:08x}",
                    value.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                )
            })
            .collect();
        let array = VarBinViewArray::from_iter_str(values.iter().map(String::as_str)).into_array();
        suite = suite.bench(format!("StringDictProbe/kind={label}"), move |bencher| {
            let session = VortexSession::empty();
            let mut ctx = session.create_execution_ctx();
            let compressor =
                CascadingCompressor::new(vec![&NoopHighRatioStringScheme, &StringDictScheme]);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                black_box(compressor.compress(black_box(&array), &mut ctx).unwrap());
            }
        });
    }

    suite
}

fn register_hll<'a>(suite: Suite<'a>) -> Suite<'a> {
    let mut suite = suite;
    // `twox-hash` switches `XxHash3_64` to its SIMD-dispatched large-input path above 240 bytes
    // when its `std` feature is enabled.
    for len in [16usize, 64, 256, 1024, 4096, 65_536] {
        let payload: Vec<u8> = (0..len)
            .map(|idx| idx.wrapping_mul(31).wrapping_add(7) as u8)
            .collect();
        suite = suite.bench(format!("HyperLogLogInsert/len={len}"), move |bencher| {
            let mut hll = HyperLogLog::try_new(12).unwrap();
            bencher.set_bytes(len as u64);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                hll.insert(black_box(&payload));
                black_box(&hll);
            }
        });
    }
    suite
}

trait BenchInt: NativePType + Copy + Into<Scalar> {
    fn from_counter(value: u64) -> Self;
}

macro_rules! impl_bench_int {
    ($($T:ty),+) => {
        $(impl BenchInt for $T {
            #[inline]
            fn from_counter(value: u64) -> Self {
                value as $T
            }
        })+
    };
}

impl_bench_int!(u8, u16, i8, i16);

fn page_aligned(array: BitPackedArray) -> BitPackedArray {
    let ptype = array.dtype().as_ptype();
    let parts = BitPacked::into_parts(array);
    let BitWidths::Global(bit_width) = parts.bit_widths else {
        unreachable!("bitpack_encode packs every block at one bit width")
    };
    BitPacked::try_new(
        parts.packed.ensure_aligned(Alignment::new(4096)).unwrap(),
        ptype,
        parts.validity,
        parts.patches,
        bit_width,
        parts.len,
        parts.offset,
    )
    .unwrap()
}

fn register_bitpack_compare_type<'a, T: BenchInt>(suite: Suite<'a>, name: &str) -> Suite<'a> {
    const LEN: usize = 8 * 1024;
    const WIDTH: usize = 1;
    suite.bench(
        format!("BitpackCompare/type={name}/width={WIDTH}"),
        |bencher| {
            let session = VortexSession::empty()
                .with::<ArraySession>()
                .with::<KernelSession>()
                .with::<AggregateFnSession>();
            vortex_fastlanes::initialize(&session);
            let mut ctx = session.create_execution_ctx();
            let cap = 1u64 << WIDTH;
            let buf: BufferMut<T> = (0..LEN)
                .map(|idx| T::from_counter((idx as u64) % cap))
                .collect();
            let array = page_aligned(
                BitPackedData::encode(
                    &PrimitiveArray::new(buf.freeze(), Validity::NonNullable).into_array(),
                    WIDTH as u8,
                    &mut ctx,
                )
                .unwrap(),
            )
            .into_array();
            let rhs = ConstantArray::new(T::from_counter(cap / 2), LEN).into_array();
            mark_optimized(&array, &session).unwrap();
            mark_optimized(&rhs, &session).unwrap();

            bencher.set_bytes((LEN * size_of::<T>()) as u64);
            bencher.report_allocs();
            bencher.reset_timer();
            while bencher.keep_running() {
                let out = array
                    .clone()
                    .compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)
                    .unwrap()
                    .execute::<BoolArray>(&mut ctx)
                    .unwrap();
                black_box(out);
            }
        },
    )
}

fn register_bitpack_compare<'a>(suite: Suite<'a>) -> Suite<'a> {
    let suite = register_bitpack_compare_type::<i8>(suite, "i8");
    let suite = register_bitpack_compare_type::<i16>(suite, "i16");
    let suite = register_bitpack_compare_type::<u8>(suite, "u8");
    register_bitpack_compare_type::<u16>(suite, "u16")
}

fn main() {
    let suite = Suite::from_env("vortex-core-deps").with_alloc(&ALLOC);
    let suite = register_stats(suite);
    let suite = register_compressor(suite);
    let suite = register_hll(suite);
    let mut suite = register_bitpack_compare(suite);
    suite.run();
}
