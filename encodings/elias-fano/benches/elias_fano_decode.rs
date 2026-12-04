// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decoding Elias-Fano arrays as the compressor writes them: upper bucket counts in Unary and low
//! bits bit-packed.
//!
//! Run with `cargo bench -p vortex-elias-fano --bench elias_fano_decode`.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_elias_fano::EliasFano;
use vortex_elias_fano::EliasFanoArrayExt;
use vortex_elias_fano::EliasFanoArraySlotsExt;
use vortex_elias_fano::elias_fano_encode;
use vortex_elias_fano::unary_encode;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Rows in the posting list: eight 1,024-row blocks, enough for block fusion to apply while
/// keeping one iteration under CodSpeed's 1 ms budget.
const LEN: usize = 8_192;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_elias_fano::initialize(&session);
    vortex_fastlanes::initialize(&session);
    session
});

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

/// A posting list with varying gaps, represented as unary bucket counts and packed low bits.
#[divan::bench]
fn packed_postings(bencher: Bencher) {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(42);
    let mut id = 0u32;
    let plain = PrimitiveArray::from_iter((0..LEN).map(|_| {
        id += rng.random_range(1..32);
        id
    }));
    let ef = elias_fano_encode(plain.as_view()).unwrap().unwrap();
    let upper = unary_encode(ef.upper().as_::<Primitive>(), &mut ctx)
        .unwrap()
        .unwrap();
    let lower = ef
        .lower()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let packed = bitpack_encode(&lower, ef.lower_bits(), None, &mut ctx).unwrap();
    let encoded = EliasFano::try_new(upper.into_array(), packed.into_array(), ef.lower_bits())
        .unwrap()
        .into_array();
    assert_eq!(
        encoded
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap()
            .as_slice::<u32>(),
        plain.as_slice::<u32>()
    );
    bencher
        .with_inputs(|| (encoded.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}
