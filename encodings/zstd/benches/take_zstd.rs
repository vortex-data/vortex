// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Take benchmarks for [`ZstdArray`].
//!
//! A frame is the smallest independently decompressible unit, so what a take costs is set by how
//! many frames the requested rows land in rather than by how many rows are asked for. The index
//! shapes below span that axis: requests that cluster into a few frames, and requests that reach
//! every frame and so cannot avoid a full decompress. The out-of-order cases ask for the
//! `TwoClusters` rows in descending order, which no mask can name, so set against
//! `TwoClusters` they show what the ordering alone costs.
//!
//! [`ZstdArray`]: vortex_zstd::ZstdArray

#![expect(clippy::unwrap_used)]

mod common;

use std::sync::LazyLock;

use common::COMPRESSED;
use common::NUM_VALUES;
use common::SESSION;
use common::SHAPES;
use common::Shape;
#[cfg(not(codspeed))]
use common::UNCOMPRESSED;
use divan::Bencher;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    LazyLock::force(&COMPRESSED);
    divan::main();
}

/// The rows `shape` selects, in ascending order.
fn rows(shape: Shape) -> Vec<u64> {
    (0..NUM_VALUES)
        .filter(|&row| common::selected(shape, row))
        .map(|row| row as u64)
        .collect()
}

/// The `TwoClusters` rows in descending order.
fn out_of_order_rows() -> Vec<u64> {
    let mut rows = rows(Shape::TwoClusters);
    rows.reverse();
    rows
}

fn bench_take(bencher: Bencher, array: &ArrayRef, rows: Vec<u64>) {
    let indices =
        PrimitiveArray::new(Buffer::<u64>::from(rows), Validity::NonNullable).into_array();
    bencher
        .counter(ItemsCount::new(indices.len()))
        .with_inputs(|| indices.clone())
        .bench_values(|indices| {
            let mut ctx = SESSION.create_execution_ctx();
            array
                .take(indices)
                .unwrap()
                .execute::<VarBinViewArray>(&mut ctx)
                .unwrap()
        });
}

#[divan::bench(args = SHAPES)]
fn zstd(bencher: Bencher, shape: Shape) {
    bench_take(bencher, &COMPRESSED, rows(shape));
}

#[divan::bench]
fn zstd_out_of_order(bencher: Bencher) {
    bench_take(bencher, &COMPRESSED, out_of_order_rows());
}

#[cfg(not(codspeed))]
#[divan::bench(args = SHAPES)]
fn varbinview(bencher: Bencher, shape: Shape) {
    bench_take(bencher, &UNCOMPRESSED, rows(shape));
}

#[cfg(not(codspeed))]
#[divan::bench]
fn varbinview_out_of_order(bencher: Bencher) {
    bench_take(bencher, &UNCOMPRESSED, out_of_order_rows());
}
