// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks writing a wide sparse struct through `ZonedStrategy`, where most nullable string
//! columns are all-null within a single zone.

#![expect(clippy::unwrap_used)]

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::Arc;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::struct_::StructStrategy;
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

fn make_sparse_wide_struct(num_cols: usize, rows: usize) -> ArrayRef {
    let names: FieldNames = (0..num_cols).map(|i| format!("c{i:03}")).collect();
    let populated_cols = (num_cols / 20).max(1);
    let mut fields = Vec::with_capacity(num_cols);

    for col in 0..num_cols {
        if col < populated_cols {
            let arr = VarBinViewArray::from_iter(
                (0..rows).map(|r| (r % 4 == 0).then(|| format!("val_{col}_{}", r % 32))),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            fields.push(arr);
        } else {
            let arr = ConstantArray::new(Scalar::null(DType::Utf8(Nullability::Nullable)), rows)
                .into_array();
            fields.push(arr);
        }
    }

    StructArray::try_new(names, fields, rows, Validity::NonNullable)
        .unwrap()
        .into_array()
}

#[divan::bench(args = [32, 64])]
fn write_zoned_sparse_struct(bencher: Bencher, num_cols: usize) {
    let rows = 1024;
    let chunk = make_sparse_wide_struct(num_cols, rows);
    let strategy = StructStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(ZonedStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(rows).unwrap(),
                ..Default::default()
            },
        )),
    );

    bencher.bench_local(|| {
        block_on(|handle| {
            let chunk = chunk.clone();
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
                        chunk.to_array_stream().sequenced(ptr),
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
