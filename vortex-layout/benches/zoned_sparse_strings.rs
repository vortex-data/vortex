// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks `ZonedStrategy` write cost on synthetic sparse nullable string columns where most
//! zones are all-null and a small fraction of zones hold populated dictionary-like string values.

#![expect(clippy::unwrap_used)]

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::Arc;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::layouts::zoned::writer::ZonedStrategy;
use vortex_layout::segments::TestSegments;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequentialArrayStreamExt;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

/// Builds a synthetic nullable string column with `num_zones` zones of `zone_len` rows each,
/// where 90% of zones are all-null and 10% are populated with short synthetic strings.
fn make_sparse_string_chunks(num_zones: usize, zone_len: usize) -> ArrayRef {
    let mut chunks = Vec::with_capacity(num_zones);
    for z in 0..num_zones {
        if z % 10 == 0 {
            let arr = VarBinViewArray::from_iter(
                (0..zone_len).map(|r| (r % 2 == 0).then(|| format!("lbl_{z:03}_{:03}", r % 64))),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            chunks.push(arr);
        } else {
            chunks.push(
                ConstantArray::new(Scalar::null(DType::Utf8(Nullability::Nullable)), zone_len)
                    .into_array(),
            );
        }
    }
    ChunkedArray::try_new(chunks, DType::Utf8(Nullability::Nullable))
        .unwrap()
        .into_array()
}

#[divan::bench(args = [16, 64])]
fn write_zoned_sparse_strings(bencher: Bencher, num_zones: usize) {
    let zone_len = 1024;
    let column = make_sparse_string_chunks(num_zones, zone_len);
    let strategy = ZonedStrategy::new(
        FlatLayoutStrategy::default(),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            block_size: NonZeroUsize::new(zone_len).unwrap(),
            ..Default::default()
        },
    );

    bencher.bench_local(|| {
        block_on(|handle| {
            let column = column.clone();
            let strategy = &strategy;
            async move {
                let session = VortexSession::empty()
                    .with::<LayoutSession>()
                    .with::<RuntimeSession>()
                    .with_handle(handle);
                vortex_file::register_default_encodings(&session);
                let segments = Arc::new(TestSegments::default());
                let (ptr, eof) = SequenceId::root().split();
                let layout = strategy
                    .write_stream(
                        LayoutWriterContext::new(ArrayContext::empty()),
                        segments,
                        column.to_array_stream().sequenced(ptr),
                        eof,
                        &session,
                    )
                    .await
                    .unwrap();
                black_box(layout)
            }
        })
    });
}
