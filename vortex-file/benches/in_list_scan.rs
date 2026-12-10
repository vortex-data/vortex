// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks a filtered scan of `key IN (...)` over a file sorted by `key`, so that zone
//! pruning decides how much of the file is read and decoded. Each chunk of the file is one zone.
//! File-level statistics are omitted so the benchmark focuses on zone pruning.

#![expect(clippy::unwrap_used)]

use std::num::NonZeroU32;
use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBufferMut;
use vortex_expr::BoundExpression;
use vortex_expr::get_item;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_functions::expr::in_list_of;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::scan::repeated_scan::RepeatedScan;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    // Initialize the file and runtime outside the measured iterations.
    scan(&prepare(filter(MEMBERS[0])));
    divan::main();
}

const ROW_BLOCK_SIZE: NonZeroU32 = NonZeroU32::new(32).unwrap();
const ROWS_PER_CHUNK: usize = ROW_BLOCK_SIZE.get() as usize;
const ALL_CHUNKS: &[usize] = &[0, 1, 2, 3];
const ROWS: usize = ALL_CHUNKS.len() * ROWS_PER_CHUNK;

// The smaller lists leave gaps between matching chunks. The dense list hits every chunk.
const SPARSE_CHUNKS: &[usize] = &[0, 3];
const DENSE_MEMBERS: usize = 64;
// 17 is the first list size above the cutoff for per-member pruning.
const MEMBERS: &[usize] = &[4, 17, 32, DENSE_MEMBERS];

static RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
});

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let _guard = RUNTIME.enter();
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with_tokio();
    vortex_file::register_default_encodings(&session);
    vortex_functions::initialize(&session);
    session
});

/// Sorted, distinct keys with random gaps, so they are not stored as a sequence.
static KEYS: LazyLock<Buffer<i32>> = LazyLock::new(|| {
    let mut rng = StdRng::seed_from_u64(0);
    let mut key = 0i32;
    (0..ROWS)
        .map(|_| {
            key += rng.random_range(1..=4);
            key
        })
        .collect()
});

/// The sorted `key` column and a random `payload` column.
static FILE: LazyLock<VortexFile> = LazyLock::new(|| {
    let mut rng = StdRng::seed_from_u64(1);
    let array = StructArray::from_fields(&[
        ("key", KEYS.clone().into_array()),
        (
            "payload",
            (0..ROWS)
                .map(|_| rng.random::<i64>())
                .collect::<Buffer<i64>>()
                .into_array(),
        ),
    ])
    .unwrap()
    .into_array();
    let strategy = WriteStrategyBuilder::from_session(&SESSION)
        .with_row_block_size(ROW_BLOCK_SIZE)
        .with_data_block_target_bytes(None)
        .build();
    let mut buf = ByteBufferMut::empty();
    RUNTIME
        .block_on(
            SESSION
                .write_options()
                .disable_editions()
                .with_file_statistics(vec![])
                .with_strategy(strategy)
                .write(&mut buf, array.to_array_stream()),
        )
        .unwrap();
    SESSION.open_options().open_buffer(buf).unwrap()
});

/// `key IN (...)` of `members` keys, spaced evenly across the selected chunks.
fn filter(members: usize) -> BoundExpression {
    let chunks = if members == DENSE_MEMBERS {
        ALL_CHUNKS
    } else {
        SPARSE_CHUNKS
    };
    let spacing = chunks.len() * ROWS_PER_CHUNK / members;
    let values = (0..members)
        .map(|i| {
            let offset = i * spacing + spacing / 2;
            let chunk = chunks[offset / ROWS_PER_CHUNK];
            Scalar::from(KEYS[chunk * ROWS_PER_CHUNK + offset % ROWS_PER_CHUNK])
        })
        .collect();
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    in_list_of(get_item("key", root()), dtype, values)
        .and_then(|expr| expr.bind(FILE.dtype()))
        .and_then(|expr| expr.optimize_recursive())
        .unwrap()
}

static PROJECTION: LazyLock<BoundExpression> =
    LazyLock::new(|| get_item("payload", root()).bind(FILE.dtype()).unwrap());

fn prepare(filter: BoundExpression) -> RepeatedScan<ArrayRef> {
    FILE.scan()
        .unwrap()
        .with_projection(PROJECTION.clone())
        .with_filter(filter)
        .prepare()
        .unwrap()
}

fn scan(prepared: &RepeatedScan<ArrayRef>) -> ArrayRef {
    let scan = prepared.execute_array_stream(None).unwrap();
    RUNTIME.block_on(scan.read_all()).unwrap()
}

#[divan::bench(args = MEMBERS)]
fn in_list_scan(bencher: Bencher, members: usize) {
    let filter = filter(members);
    // Prepare the split ranges on a fresh reader for each sample. The timed scan still
    // evaluates the zone maps and reads the selected payload.
    bencher
        .with_inputs(|| prepare(filter.clone()))
        .bench_refs(|prepared| {
            let rows = scan(prepared);
            assert_eq!(rows.len(), members);
            rows
        });
}
