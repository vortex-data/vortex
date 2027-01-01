// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter::Iterator;

use divan::Bencher;
use mimalloc::MiMalloc;
use num_traits::PrimInt;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::filter::Selection;
use vortex_buffer::filter::append_filtered;
use vortex_error::VortexExpect;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

const INPUT_SIZE: &[i32] = &[128, 1024, 2048, 16_384, 65_536];
const PUSH_N_INPUT_SIZE: &[usize] = &[2_048, 16_384, 65_536];

#[divan::bench(
    types = [Buffer<i32>],
    args = INPUT_SIZE,
)]
fn from_iter<B: FromIterator<i32>>(n: i32) -> B {
    B::from_iter((0..n).map(|i| i % i32::MAX))
}

/// Element-at-a-time pushes cost tens of nanoseconds each, so cap the top size to keep the
/// benchmark runtime bounded.
const PUSH_INPUT_SIZE: &[i32] = &[128, 1024, 2048, 16_384, 32_768];

#[divan::bench(args = PUSH_INPUT_SIZE)]
fn push_vortex_buffer(bencher: Bencher, length: i32) {
    bencher
        .with_inputs(|| BufferMut::<i32>::with_capacity(length as usize))
        .bench_refs(|buffer| {
            for idx in 0..length {
                buffer.push(divan::black_box(idx));
            }
        });
}

#[divan::bench(types = [u8, u16, u32, u64], args = PUSH_N_INPUT_SIZE)]
fn push_n_vortex_buffer<T: PrimInt>(bencher: Bencher, length: usize) {
    bencher
        .with_inputs(|| (BufferMut::<T>::with_capacity(length), length, T::one()))
        .bench_refs(|(buffer, length, one)| {
            for _ in 0..100 {
                unsafe { buffer.push_n_unchecked(*one, *length / 100) };
            }
        });
}

const SLICE_WINDOW: usize = 64;

#[divan::bench(args = &[65_536usize])]
fn slice_tight_loop_vortex(bencher: Bencher, len: usize) {
    let buf = Buffer::<i32>::from_iter(
        (0..i32::try_from(len).vortex_expect("len fits into i32")).map(|i| i % i32::MAX),
    );
    bencher.bench(|| {
        let mut offset = 0;
        while offset + SLICE_WINDOW <= len {
            divan::black_box(buf.slice(offset..offset + SLICE_WINDOW));
            offset += SLICE_WINDOW;
        }
    });
}

/// Loops like `slice_tight_loop_vortex` above: a single empty slice is a few nanoseconds, far
/// below the measurement noise floor, so the loop amortizes fixed overhead until the slice
/// itself dominates.
#[divan::bench]
fn slice_empty_tight_loop_vortex(bencher: Bencher) {
    let buf = Buffer::<i32>::from_iter((0..1024).map(|i| i % i32::MAX));
    bencher.bench(|| {
        for _ in 0..1024 {
            divan::black_box(buf.slice(8..8));
        }
    });
}

#[divan::bench(args = INPUT_SIZE)]
fn map_new_output(bencher: Bencher, n: i32) {
    bencher
        .with_inputs(|| {
            (
                Buffer::from_iter((0..n).map(|i| i % i32::MAX)),
                BufferMut::with_capacity(n as usize),
            )
        })
        .bench_refs(|(buffer, out)| {
            buffer
                .iter()
                .for_each(|&i| unsafe { out.push_unchecked((i as u32) + 1) })
        });
}

/// A 60% bitmap exercises the SIMD filter for all four widths on both x86 and Arm.
/// Reuse the destination so each sample measures compaction without allocation.
#[vortex_bench_support::cpu_features]
#[divan::bench(types = [u8, u16, u32, u64], sample_size = 16)]
fn append_filtered_bitmap<T: Copy + From<u8>>(bencher: Bencher) {
    const LEN: usize = 65_536;
    let values: Vec<T> = (0..=u8::MAX).cycle().take(LEN).map(T::from).collect();
    let mut rng = StdRng::seed_from_u64(42);
    let bits = BitBuffer::from_iter((0..LEN).map(|_| rng.random_bool(0.6)));
    // SAFETY: The count comes from the same immutable bitmap.
    let selection = unsafe { Selection::from_bitmap_unchecked(&bits, bits.true_count()) };
    let mut out = BufferMut::with_capacity(LEN);
    bencher.bench_local(|| {
        out.clear();
        append_filtered(&values, selection, &mut out);
        divan::black_box(out.as_slice());
    });
}
