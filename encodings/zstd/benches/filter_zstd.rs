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

use divan::Bencher;
use divan::counter::ItemsCount;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VarBinViewArray;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_zstd::Zstd;

use common::NUM_VALUES;
use common::SHAPES;
use common::Shape;
use common::VALUES_PER_FRAME;
use common::values;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_zstd::initialize(&session);
    session
});

fn mask(shape: Shape) -> Mask {
    Mask::from_iter((0..NUM_VALUES).map(|row| common::selected(shape, row)))
}

fn compressed() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let vbv = VarBinViewArray::from_iter_str(values());
    Zstd::from_var_bin_view_without_dict(&vbv, 3, VALUES_PER_FRAME, &mut ctx)
        .unwrap()
        .into_array()
}

fn bench_filter(bencher: Bencher, array: ArrayRef, shape: Shape) {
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

#[divan::bench(args = &SHAPES[..5])]
fn zstd(bencher: Bencher, shape: Shape) {
    bench_filter(bencher, compressed(), shape);
}

/// The same rows uncompressed, so the decompression a shape drives can be told apart from the cost
/// of applying the mask.
#[divan::bench(args = &SHAPES[..5])]
fn varbinview(bencher: Bencher, shape: Shape) {
    bench_filter(
        bencher,
        VarBinViewArray::from_iter_str(values()).into_array(),
        shape,
    );
}
