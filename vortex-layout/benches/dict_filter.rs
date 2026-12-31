// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Dictionary filter evaluation after an earlier predicate kept one row in 64.

#![expect(clippy::unwrap_used)]

use std::sync::Arc;

use divan::Bencher;
use futures::executor::block_on;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::builders::dict::dict_encode;
use vortex_array::dtype::PType;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::schemes::integer::BitPackingScheme;
use vortex_buffer::BitBuffer;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_file::register_default_encodings;
use vortex_io::runtime::single::block_on as block_on_runtime;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::compressed::CompressingStrategy;
use vortex_layout::layouts::dict::Dict;
use vortex_layout::layouts::dict::writer::DictStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::segments::TestSegments;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequentialArrayStreamExt;
use vortex_layout::session::LayoutSession;
use vortex_mask::Mask;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

const ROWS: usize = 65_536;
static BITPACKING: BitPackingScheme = BitPackingScheme::v1();

fn sparse_filter(bencher: Bencher, packed: bool) {
    let mut rng = StdRng::seed_from_u64(0);
    let values: Vec<_> = (0..ROWS).map(|_| rng.random_range(0..1024i32)).collect();
    let selected = BitBuffer::from_indices(ROWS, sample(&mut rng, ROWS, ROWS / 64));
    let expected = Mask::from_iter(
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| selected.value(i) && v < 256),
    );
    let reader = block_on_runtime(|handle| async move {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_handle(handle);
        register_default_encodings(&session);
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&BITPACKING)
            .build();
        let codes = CompressingStrategy::new(
            FlatLayoutStrategy::default(),
            move |array: &ArrayRef, ctx: &mut ExecutionCtx| {
                assert_eq!(array.dtype().as_ptype(), PType::U16);
                let codes = if packed {
                    compressor.compress(array, ctx)?
                } else {
                    array.clone()
                };
                assert_eq!(codes.is::<Primitive>(), !packed);
                Ok(codes)
            },
        );
        let strategy = DictStrategy::new(
            codes,
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            Default::default(),
            Arc::new(|array: &ArrayRef, ctx: &mut ExecutionCtx| {
                Ok(dict_encode(array, ctx)?.into_array())
            }),
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                PrimitiveArray::from_iter(values)
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                eof,
                &session,
            )
            .await
            .unwrap();
        assert!(layout.is::<Dict>());
        layout
            .new_reader("dict".into(), segments, &session, &Default::default())
            .unwrap()
    });
    let predicate = lt(root(), lit(256i32)).bind(reader.dtype()).unwrap();
    let evaluate = |mask| {
        block_on(
            reader
                .filter_evaluation(&(0..ROWS as u64), &predicate, MaskFuture::ready(mask))
                .unwrap(),
        )
        .unwrap()
    };
    // Keep the predicate warm without sharing a cached list of selected indices between calls.
    let input = || Mask::from_buffer(selected.clone());
    assert_eq!(evaluate(input()), expected);
    bencher.with_inputs(input).bench_local_values(evaluate);
}

#[divan::bench]
fn sparse_primitive_codes(bencher: Bencher) {
    sparse_filter(bencher, false);
}

#[divan::bench]
fn sparse_bitpacked_codes(bencher: Bencher) {
    sparse_filter(bencher, true);
}
