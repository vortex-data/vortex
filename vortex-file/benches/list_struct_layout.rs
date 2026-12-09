// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks writing and scanning a synthetic `List<Struct<i64, f64>>` column, including a
//! `list_length` projection that only needs list offsets when lists are decomposed into
//! `ListLayout`.

#![expect(clippy::unwrap_used)]

use std::hint::black_box;
use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::get_item;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_functions::list_length::ListLength;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

/// Builds a synthetic table `{ id: u64, points: list({ x: i64, y: f64 }) }` with `rows` series
/// and ~64 `(x, y)` pairs per row.
fn make_list_struct_table(rows: usize, ctx: &mut vortex_array::ExecutionCtx) -> ArrayRef {
    let ids = PrimitiveArray::from_iter(0..rows as u64).into_array();

    let mut offsets = Vec::with_capacity(rows + 1);
    offsets.push(0u32);
    let mut total_elems = 0u32;
    for r in 0..rows {
        total_elems += 48 + (r as u32 % 33);
        offsets.push(total_elems);
    }

    let n = total_elems as usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for r in 0..rows {
        let len = (offsets[r + 1] - offsets[r]) as usize;
        let base_x = 1_700_000_000_000_i64 + (r as i64 % 100);
        for k in 0..len {
            xs.push(base_x + (k as i64) * 60_000);
            ys.push(((r + k) % 1000) as f64 * 0.25);
        }
    }

    let elements = StructArray::from_fields(&[
        (
            "x",
            PrimitiveArray::new(Buffer::from(xs), Validity::NonNullable).into_array(),
        ),
        (
            "y",
            PrimitiveArray::new(Buffer::from(ys), Validity::NonNullable).into_array(),
        ),
    ])
    .unwrap()
    .into_array();

    let points = ListArray::try_new(
        elements,
        PrimitiveArray::new(Buffer::from(offsets), Validity::NonNullable).into_array(),
        Validity::NonNullable,
        ctx,
    )
    .unwrap()
    .into_array();

    StructArray::from_fields(&[("id", ids), ("points", points)])
        .unwrap()
        .into_array()
}

fn write_table(table: &ArrayRef, session: &VortexSession) -> ByteBuffer {
    block_on(|handle| {
        let session = session.clone().with_handle(handle);
        let table = table.clone();
        async move {
            let mut buf = ByteBufferMut::empty();
            let strategy = WriteStrategyBuilder::from_session(&session)
                .with_list_layout(true)
                .build();
            session
                .write_options()
                .with_strategy(strategy)
                .write(&mut buf, table.to_array_stream())
                .await
                .unwrap();
            buf.freeze()
        }
    })
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<RuntimeSession>();
    vortex_file::register_default_encodings(&session);
    session
});

static SYNTH_FILE: LazyLock<ByteBuffer> = LazyLock::new(|| {
    let mut ctx = SESSION.create_execution_ctx();
    let table = make_list_struct_table(512, &mut ctx);
    write_table(&table, &SESSION)
});

#[divan::bench]
fn scan_list_length_only(bencher: Bencher) {
    let bytes = SYNTH_FILE.clone();
    bencher.bench_local(|| {
        block_on(|handle| {
            let session = SESSION.clone().with_handle(handle);
            let bytes = bytes.clone();
            async move {
                let file = session.open_options().open_buffer(bytes).unwrap();
                let projection = ListLength
                    .new_expr(EmptyOptions, [get_item("points", root())])
                    .bind(file.dtype())
                    .unwrap();
                let result = file
                    .scan()
                    .unwrap()
                    .with_projection(projection)
                    .into_array_stream()
                    .unwrap()
                    .read_all()
                    .await
                    .unwrap();
                black_box(result)
            }
        })
    });
}

#[divan::bench]
fn scan_id_only(bencher: Bencher) {
    let bytes = SYNTH_FILE.clone();
    bencher.bench_local(|| {
        block_on(|handle| {
            let session = SESSION.clone().with_handle(handle);
            let bytes = bytes.clone();
            async move {
                let file = session.open_options().open_buffer(bytes).unwrap();
                let projection = get_item("id", root()).bind(file.dtype()).unwrap();
                let result = file
                    .scan()
                    .unwrap()
                    .with_projection(projection)
                    .into_array_stream()
                    .unwrap()
                    .read_all()
                    .await
                    .unwrap();
                black_box(result)
            }
        })
    });
}
