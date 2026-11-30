// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode signed sensor residuals stored as ZigZag over nine-bit packed integers.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::session::ArraySession;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<ArraySession>();
    vortex_fastlanes::initialize(&session);
    vortex_zigzag::initialize(&session);
    session
});

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

#[divan::bench]
fn packed_sensor_residuals(bencher: Bencher) {
    let encoded =
        PrimitiveArray::from_iter((0..65_536u32).map(|i| i.wrapping_mul(2_654_435_761) >> 23));
    let packed = bitpack_encode(&encoded, 9, None, &mut SESSION.create_execution_ctx()).unwrap();
    let array = ZigZag::try_new(packed.into_array()).unwrap().into_array();
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}
