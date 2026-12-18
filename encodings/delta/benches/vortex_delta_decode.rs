// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks decoding and probing a `vortex.delta` array.
//!
//! - `decode_bitpacked_d1` decodes an order-1 `vortex.delta` array whose deltas are bit-packed.
//! - `decode_zigzag_bitpacked_d2` decodes an order-2 signed `vortex.delta` array whose deltas are
//!   `vortex.zigzag(fastlanes.bitpacked)`.
//! - `decode_primitive_d2` decodes an order-2 `vortex.delta` array whose deltas are a primitive
//!   array.
//! - `probe_once_d2` and `probe_repeated_d2` read 8 single rows from an order-2
//!   `vortex.zigzag(fastlanes.bitpacked)` delta array, through a one-off probe for each row or
//!   through one repeated probe.
//!
//! Only `decode_bitpacked_d1` and `decode_zigzag_bitpacked_d2` carry `#[cpu_features]`, so they
//! are measured on each walltime CPU-feature leg. The others are measured once, in simulation, on
//! smaller arrays.
//!
//! Run with `cargo bench -p vortex-delta --bench vortex_delta_decode`.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::session::ArraySession;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_delta::Delta;
use vortex_delta::DeltaArray;
use vortex_delta::DeltaArrayExt;
use vortex_delta::DeltaArraySlotsExt;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;
use vortex_zigzag::ZigZagArraySlotsExt;
use vortex_zigzag::zigzag_encode;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<ArraySession>()
        .with::<KernelSession>()
        .with::<AggregateFnSession>()
        .with::<MemorySession>();
    vortex_delta::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_zigzag::initialize(&session);
    session
});

/// Bytes of values per input array of the walltime decode benchmarks.
const INPUT_BYTES: usize = 512 * 1024;

/// Bytes of values per input array of the simulation benchmarks, keeping each under a millisecond
/// in simulation.
const SIMULATION_BYTES: usize = 32 * 1024;

/// Enough bits for the deltas (and ZigZag-encoded second differences) between consecutive values.
const BIT_WIDTH: u8 = 4;

/// Strips per block tested for order-1 bit-packed decode.
const STRIPS_PER_BLOCK: &[usize] = &[1, 4];

/// Increasing values whose consecutive first-order deltas are below 16, wrapping around at the
/// width of `T`.
fn monotonic_values<T: NativePType + TryFrom<usize>>(len: usize) -> Buffer<T> {
    let mask = usize::MAX >> (usize::BITS as usize - 8 * size_of::<T>());
    (0..len)
        .scan(0usize, |acc, i| {
            *acc = acc.wrapping_add((i * 7919) % 16);
            Some(T::try_from(*acc & mask).ok().unwrap())
        })
        .collect()
}

/// Nearly linear signed values with small second-order deltas in `-7..=7`, so ZigZag-encoded
/// second differences fit in [`BIT_WIDTH`] bits without patches.
#[expect(clippy::cast_possible_wrap)]
fn quasi_linear_values<T: NativePType + TryFrom<i64>>(len: usize) -> Buffer<T> {
    let mut v: i64 = 0;
    let mut d1: i64 = 100;
    (0..len)
        .map(|i| {
            let d2 = ((i * 7919) % 15) as i64 - 7;
            d1 = (d1 + d2).clamp(90, 110);
            v = v.wrapping_add(d1);
            T::try_from(v).ok().unwrap()
        })
        .collect()
}

fn delta_bitpacked_d1<T: NativePType + TryFrom<usize>>(
    len: usize,
    strips_per_block: usize,
) -> DeltaArray {
    let mut ctx = SESSION.create_execution_ctx();
    let array = PrimitiveArray::new(monotonic_values::<T>(len), Validity::NonNullable);
    let delta = Delta::try_from_primitive_array(&array, 1, strips_per_block, &mut ctx).unwrap();
    let packed = BitPacked::encode(delta.deltas(), BIT_WIDTH, &mut ctx).unwrap();
    Delta::try_new(
        delta.bases().clone(),
        packed.into_array(),
        Validity::NonNullable,
        0,
        len,
        1,
        u32::try_from(delta.lanes()).unwrap(),
        u32::try_from(delta.strip_len()).unwrap(),
    )
    .unwrap()
}

fn delta_zigzag_bitpacked_d2<T: NativePType + TryFrom<i64>>(
    len: usize,
    strips_per_block: usize,
) -> DeltaArray {
    let mut ctx = SESSION.create_execution_ctx();
    let array = PrimitiveArray::new(quasi_linear_values::<T>(len), Validity::NonNullable);
    let delta = Delta::try_from_primitive_array(&array, 2, strips_per_block, &mut ctx).unwrap();
    let deltas_prim = delta
        .deltas()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let zz = zigzag_encode(deltas_prim.as_view()).unwrap();
    let zz_prim = zz
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let packed = bitpack_encode(&zz_prim, BIT_WIDTH, None, &mut ctx).unwrap();
    let zz_bp = ZigZag::try_new(packed.into_array()).unwrap().into_array();
    Delta::try_new(
        delta.bases().clone(),
        zz_bp,
        Validity::NonNullable,
        0,
        len,
        2,
        u32::try_from(delta.lanes()).unwrap(),
        u32::try_from(delta.strip_len()).unwrap(),
    )
    .unwrap()
}

#[vortex_bench_support::cpu_features]
#[divan::bench(types = [u32, u64], args = STRIPS_PER_BLOCK)]
fn decode_bitpacked_d1<T: NativePType + TryFrom<usize>>(bencher: Bencher, strips_per_block: usize) {
    let len = INPUT_BYTES / size_of::<T>();
    let array = delta_bitpacked_d1::<T>(len, strips_per_block).into_array();
    bencher
        .counter(ItemsCount::new(len))
        .with_inputs(|| (&array, SESSION.create_execution_ctx()))
        .bench_refs(|(array, ctx)| (*array).clone().execute::<PrimitiveArray>(ctx).unwrap());
}

#[vortex_bench_support::cpu_features]
#[divan::bench(types = [i32, i64])]
fn decode_zigzag_bitpacked_d2<T: NativePType + TryFrom<i64>>(bencher: Bencher) {
    let len = INPUT_BYTES / size_of::<T>();
    let array = delta_zigzag_bitpacked_d2::<T>(len, 4).into_array();
    bencher
        .counter(ItemsCount::new(len))
        .with_inputs(|| (&array, SESSION.create_execution_ctx()))
        .bench_refs(|(array, ctx)| (*array).clone().execute::<PrimitiveArray>(ctx).unwrap());
}

#[divan::bench]
fn decode_primitive_d2(bencher: Bencher) {
    let len = SIMULATION_BYTES / size_of::<i64>();
    let mut ctx = SESSION.create_execution_ctx();
    let array = PrimitiveArray::new(quasi_linear_values::<i64>(len), Validity::NonNullable);
    let array = Delta::try_from_primitive_array(&array, 2, 4, &mut ctx)
        .unwrap()
        .into_array();
    bencher
        .counter(ItemsCount::new(len))
        .with_inputs(|| (&array, SESSION.create_execution_ctx()))
        .bench_refs(|(array, ctx)| (*array).clone().execute::<PrimitiveArray>(ctx).unwrap());
}

/// Rows in the arrays the probe benchmarks read: one 4-strip block.
const PROBE_LEN: usize = 4096;

/// Probe eight different lanes of the same block. A fixed stride of 512 would only read
/// lane starts, so spread the offsets across the entire 256-row i64 lane as well.
fn probe_rows() -> impl Iterator<Item = usize> {
    [0, 36, 73, 109, 146, 182, 219, 255]
        .into_iter()
        .enumerate()
        .map(|(i, offset)| i * (PROBE_LEN / 8) + offset)
}

/// Reads each row with a one-off probe.
#[divan::bench]
fn probe_once_d2(bencher: Bencher) {
    let array = delta_zigzag_bitpacked_d2::<i64>(PROBE_LEN, 4).into_array();
    bencher
        .counter(ItemsCount::new(probe_rows().count()))
        .with_inputs(|| (&array, SESSION.create_execution_ctx()))
        .bench_refs(|(array, ctx)| {
            for index in probe_rows() {
                divan::black_box(array.probe().execute_scalar(index, ctx).unwrap());
            }
        });
}

/// Reads each row through one repeated probe.
#[divan::bench]
fn probe_repeated_d2(bencher: Bencher) {
    let array = delta_zigzag_bitpacked_d2::<i64>(PROBE_LEN, 4).into_array();
    bencher
        .counter(ItemsCount::new(probe_rows().count()))
        .with_inputs(|| (array.repeated_probe(), SESSION.create_execution_ctx()))
        .bench_refs(|(probe, ctx)| {
            for index in probe_rows() {
                divan::black_box(probe.execute_scalar(index, ctx).unwrap());
            }
        });
}
