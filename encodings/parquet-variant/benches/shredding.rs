// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Schema selection on clustered input and projection from a partially shredded file.

#![expect(clippy::unwrap_used)]

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use divan::Bencher;
use mimalloc::MiMalloc;
use parquet_variant_compute::json_to_variant;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_arrow::ArrowSessionExt;
use vortex_buffer::ByteBufferMut;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::FixedShredding;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::current::CurrentThreadRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::layouts::variant::Variant;
use vortex_layout::session::LayoutSession;
use vortex_parquet_variant::InferredShredding;
use vortex_parquet_variant::ParquetVariant;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

fn input(session: &VortexSession, rows: usize) -> ArrayRef {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values((0..rows).map(|i| {
        if i < rows / 2 {
            r#"{"job":"api","region":"west"}"#
        } else if i % 25 == 0 {
            r#"{"job":"db","shard":"a","version":"v1"}"#
        } else {
            r#"{"job":"db","shard":"b"}"#
        }
    })));
    ParquetVariant::from_arrow_variant(&json_to_variant(&json).unwrap(), &session.arrow()).unwrap()
}

#[divan::bench]
fn infer_clustered(bencher: Bencher) {
    let session = VortexSession::empty();
    vortex_parquet_variant::initialize(&session);
    let rows = if cfg!(codspeed) { 32 } else { 256 };
    let array = input(&session, rows * 4);
    let policy = InferredShredding::default().with_max_sampled_rows(rows);
    bencher
        .with_inputs(|| session.create_execution_ctx())
        .bench_refs(|ctx| policy.infer_schema(&array, ctx).unwrap());
}

#[divan::bench(args = ["region", "missing"])]
fn project_residual(bencher: Bencher, key: &str) {
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with_handle(runtime.handle());
    vortex_file::register_default_encodings(&session);
    vortex_functions::initialize(&session);
    vortex_parquet_variant::initialize(&session);
    let rows = if cfg!(codspeed) { 32 } else { 1024 };
    let array = input(&session, rows);
    // Fix the schema so both projections exercise the residual lookup, independent of inference.
    let utf8 = DType::Utf8(Nullability::Nullable);
    let schema = DType::struct_([("job", utf8.clone())], Nullability::Nullable);
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(FixedShredding::new(schema))
        .build();
    let mut bytes = ByteBufferMut::empty();
    runtime
        .block_on(
            session
                .write_options()
                .disable_editions()
                .with_strategy(strategy)
                .write(&mut bytes, array.to_array_stream()),
        )
        .unwrap();
    let file = session.open_options().open_buffer(bytes).unwrap();
    assert!(file.footer().layout().is::<Variant>());
    let expr = variant_get(root(), VariantPath::field(key), Some(utf8))
        .bind(file.dtype())
        .unwrap();
    // Reuse the reader so scan planning and opening the file stay outside the measurement.
    let reader = file.layout_reader().unwrap();
    let range = 0..file.row_count();
    let mut ctx = session.create_execution_ctx();
    bencher.bench_local(|| {
        let read = reader
            .projection_evaluation(&range, &expr, MaskFuture::new_true(rows))
            .unwrap();
        runtime
            .block_on(read)
            .unwrap()
            .execute::<VarBinViewArray>(&mut ctx)
            .unwrap()
    });
}
