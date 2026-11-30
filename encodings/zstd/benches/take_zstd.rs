// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Take benchmarks for [`ZstdArray`].
//!
//! A frame is the smallest independently decompressible unit, so what a take costs is set by how
//! many frames the requested rows land in rather than by how many rows are asked for. The index
//! shapes below span that axis: requests that cluster into a few frames, and requests that reach
//! every frame and so cannot avoid a full decompress. `OutOfOrder` covers the shape no mask can
//! name, which has to keep working through the default gather.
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
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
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

/// The rows `shape` selects, as the ascending index list a take expects.
fn indices(shape: Shape) -> ArrayRef {
    let mut rows: Vec<u64> = (0..NUM_VALUES)
        .filter(|&row| common::selected(shape, row))
        .map(|row| row as u64)
        .collect();
    if matches!(shape, Shape::OutOfOrder) {
        // Reversed, so the indices name the same rows but cannot be handed over as a mask.
        rows.reverse();
    }
    PrimitiveArray::new(Buffer::<u64>::from(rows), Validity::NonNullable).into_array()
}

fn compressed() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let vbv = VarBinViewArray::from_iter_str(values());
    Zstd::from_var_bin_view_without_dict(&vbv, 3, VALUES_PER_FRAME, &mut ctx)
        .unwrap()
        .into_array()
}

fn bench_take(bencher: Bencher, array: ArrayRef, shape: Shape) {
    let indices = indices(shape);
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
    bench_take(bencher, compressed(), shape);
}

/// The same rows uncompressed, so the decompression a shape drives can be told apart from the cost
/// of the gather.
#[divan::bench(args = SHAPES)]
fn varbinview(bencher: Bencher, shape: Shape) {
    bench_take(
        bencher,
        VarBinViewArray::from_iter_str(values()).into_array(),
        shape,
    );
}
