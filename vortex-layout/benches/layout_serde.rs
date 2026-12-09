// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks layout FlatBuffer serialization and verification on wide sparse chunked struct
//! layouts with many identical all-null child subtrees.

#![expect(clippy::unwrap_used)]

use std::hint::black_box;
use std::sync::Arc;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayContext;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_layout::LayoutContext;
use vortex_layout::LayoutRef;
use vortex_layout::VerifiedLayout;
use vortex_layout::layouts::flat::FlatLayout;
use vortex_layout::layouts::struct_::StructLayout;
use vortex_layout::segments::SegmentId;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

/// Builds a synthetic `Chunked(chunks × Struct(cols))` layout where 95% of columns in each chunk
/// reference the same deduplicated all-null segment.
fn make_wide_chunked_sparse_layout(chunks: usize, cols: usize) -> LayoutRef {
    let col_dtype = DType::Utf8(Nullability::Nullable);
    let names: FieldNames = (0..cols).map(|i| format!("c{i:03}")).collect();
    let struct_fields = StructFields::new(names, vec![col_dtype.clone(); cols]);
    let struct_dtype = DType::Struct(struct_fields, Nullability::NonNullable);
    let populated_cols = (cols / 20).max(1);
    let rows_per_chunk = 131_072u64;

    let array_ctx = ReadContext::new(ArrayContext::empty().to_ids());
    let mut next_seg = 0u32;
    let mut chunk_layouts = Vec::with_capacity(chunks);
    for _ in 0..chunks {
        let shared_null_seg = SegmentId::from(next_seg);
        next_seg += 1;

        let mut children = Vec::with_capacity(cols);
        for c in 0..cols {
            let seg = if c < populated_cols {
                let s = SegmentId::from(next_seg);
                next_seg += 1;
                s
            } else {
                shared_null_seg
            };
            children.push(
                FlatLayout::new(rows_per_chunk, col_dtype.clone(), seg, array_ctx.clone())
                    .into_layout(),
            );
        }
        chunk_layouts
            .push(StructLayout::new(rows_per_chunk, struct_dtype.clone(), children).into_layout());
    }

    let outer_names: FieldNames = (0..chunks).map(|i| format!("g{i:02}")).collect();
    let outer_dtype = DType::Struct(
        StructFields::new(outer_names, vec![struct_dtype; chunks]),
        Nullability::NonNullable,
    );
    StructLayout::new(rows_per_chunk, outer_dtype, chunk_layouts).into_layout()
}

#[divan::bench(args = [(8, 128), (16, 256)])]
fn serialize_wide_sparse_layout(bencher: Bencher, (chunks, cols): (usize, usize)) {
    let session = VortexSession::empty().with::<LayoutSession>();
    let layout = make_wide_chunked_sparse_layout(chunks, cols);

    bencher.bench_local(|| {
        let ctx = LayoutContext::empty();
        let fb = layout
            .flatbuffer_writer(&ctx, &session)
            .write_flatbuffer_bytes()
            .unwrap();
        black_box(fb)
    });
}

#[divan::bench(args = [(8, 128), (16, 256)])]
fn verify_wide_sparse_layout(bencher: Bencher, (chunks, cols): (usize, usize)) {
    let session = VortexSession::empty().with::<LayoutSession>();
    let layout = make_wide_chunked_sparse_layout(chunks, cols);
    let ctx = LayoutContext::empty();
    let fb = layout
        .flatbuffer_writer(&ctx, &session)
        .write_flatbuffer_bytes()
        .unwrap();
    let read_ctx = ReadContext::new(ctx.to_ids());
    let array_ctx = ReadContext::new(ArrayContext::empty().to_ids());
    let dtype = layout.dtype().clone();

    bencher.bench_local(|| {
        let verified = VerifiedLayout::try_new(fb.clone(), read_ctx.clone()).unwrap();
        let root = verified
            .deserialize(&dtype, &array_ctx, &session, false)
            .unwrap();
        black_box(Arc::as_ptr(&root))
    });
}
