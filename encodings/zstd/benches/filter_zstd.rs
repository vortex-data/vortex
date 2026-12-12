// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Filter benchmarks for [`ZstdArray`].
//!
//! A frame is the smallest independently decompressible unit, so what a filter costs is set by how
//! many frames the surviving rows land in rather than by how many rows survive. The mask shapes
//! below span that axis: selections that cluster into a few frames, and selections that reach every
//! frame and so cannot avoid a full decompress.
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
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VarBinViewArray;
use vortex_mask::Mask;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    LazyLock::force(&COMPRESSED);
    divan::main();
}

fn mask(shape: Shape) -> Mask {
    Mask::from_iter((0..NUM_VALUES).map(|row| common::selected(shape, row)))
}

fn bench_filter(bencher: Bencher, array: &ArrayRef, shape: Shape) {
    let mask = mask(shape);
    bencher
        .counter(ItemsCount::new(mask.true_count()))
        .with_inputs(|| mask.clone())
        .bench_values(|mask| {
            let mut ctx = SESSION.create_execution_ctx();
            array
                .filter(mask)
                .unwrap()
                .execute::<VarBinViewArray>(&mut ctx)
                .unwrap()
        });
}

#[divan::bench(args = SHAPES)]
fn zstd(bencher: Bencher, shape: Shape) {
    bench_filter(bencher, &COMPRESSED, shape);
}

#[cfg(not(codspeed))]
#[divan::bench(args = SHAPES)]
fn varbinview(bencher: Bencher, shape: Shape) {
    bench_filter(bencher, &UNCOMPRESSED, shape);
}
