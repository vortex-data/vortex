// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks for filter evaluation on a flat layout that holds one block of strings.
//!
//! Each predicate keeps null paths and the paths inside a number of subtrees, so it references the
//! block twice per subtree (`=` for the subtree root, `LIKE` for its descendants). Zstd has no
//! kernel for either function, FSST has one for both, and `VarBinView` is already decoded.

#![expect(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use futures::executor::block_on;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_expr::Expression;
use vortex_expr::eq;
use vortex_expr::lit;
use vortex_expr::or;
use vortex_expr::or_collect;
use vortex_expr::root;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;
use vortex_functions::expr::is_null;
use vortex_functions::expr::like;
use vortex_io::runtime::single::block_on as block_on_runtime;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutReaderRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::segments::TestSegments;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequentialArrayStreamExt;
use vortex_layout::session::LayoutSession;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_zstd::Zstd;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    vortex_functions::initialize(&session);
    vortex_fsst::initialize(&session);
    vortex_zstd::initialize(&session);
    session
});

/// Small enough that the most references run in under a millisecond while each decodes the block.
const ROW_COUNT: usize = 1024;

/// Paths in the block descend from this many roots.
const ROOT_COUNT: usize = 32;

/// Subtree counts to sweep. One subtree is two references to the block.
const SUBTREE_COUNTS: &[usize] = &[1, 4];

/// Selecting every eighth row puts the selection below the reader's density threshold, where it
/// filters the predicate before executing it.
const SPARSE_SELECTED_ROW_STRIDE: usize = 8;

#[derive(Clone, Copy)]
enum StringEncoding {
    VarBinView,
    Zstd,
    Fsst,
}

/// One path component: a timestamp and an identifier, 54 bytes.
fn path_component(component_index: usize) -> String {
    format!(
        "20261127T{:012}Z{:08x}-0000-7000-8000-{:012x}",
        component_index * 7919,
        component_index,
        component_index * 104_729
    )
}

fn root_path(root_index: usize) -> String {
    path_component(root_index)
}

/// Paths one to four components deep, with a null every 16th row.
fn paths() -> Vec<Option<String>> {
    (0..ROW_COUNT)
        .map(|row| {
            if row % 16 == 15 {
                return None;
            }
            let mut path = root_path(row % ROOT_COUNT);
            for depth in 1..=(row / ROOT_COUNT) % 4 {
                path.push('.');
                path.push_str(&path_component(ROOT_COUNT * depth + row));
            }
            Some(path)
        })
        .collect()
}

fn encode_paths(encoding: StringEncoding) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let paths = VarBinViewArray::from_iter(paths(), DType::Utf8(Nullability::Nullable));
    match encoding {
        StringEncoding::VarBinView => paths.into_array(),
        StringEncoding::Zstd => Zstd::from_var_bin_view(&paths, 3, 0, &mut ctx)
            .unwrap()
            .into_array(),
        StringEncoding::Fsst => {
            let paths = paths.into_array();
            let compressor = fsst_train_compressor(&paths, &mut ctx).unwrap();
            fsst_compress(&paths, &compressor, &mut ctx)
                .unwrap()
                .into_array()
        }
    }
}

/// Writes the paths as one flat layout and returns a reader over it.
fn flat_reader(encoding: StringEncoding) -> LayoutReaderRef {
    block_on_runtime(|handle| async move {
        let session = SESSION.clone().with_handle(handle);
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                encode_paths(encoding).to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await
            .unwrap();
        layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap()
    })
}

/// Keeps null paths and the paths inside the first `subtree_count` subtrees.
fn null_or_subtrees_predicate(subtree_count: usize) -> Expression {
    let in_any_subtree = or_collect((0..subtree_count).flat_map(|root_index| {
        let root_path = root_path(root_index);
        [
            like(root(), lit(format!("{root_path}.%"))),
            eq(root(), lit(root_path)),
        ]
    }))
    .unwrap();
    or(is_null(root()), in_any_subtree)
}

fn bench_filter(
    bencher: Bencher,
    encoding: StringEncoding,
    predicate: Expression,
    selected_row_stride: usize,
) {
    let reader = flat_reader(encoding);
    let predicate = predicate.bind(reader.dtype()).unwrap();
    let selected_rows = Mask::from_iter((0..ROW_COUNT).map(|row| row % selected_row_stride == 0));

    bencher.bench_local(|| {
        block_on(
            reader
                .filter_evaluation(
                    &(0..ROW_COUNT as u64),
                    &predicate,
                    MaskFuture::ready(selected_rows.clone()),
                )
                .unwrap(),
        )
        .unwrap()
    });
}

/// Neither function has a Zstd kernel, so every reference would decompress the block.
#[divan::bench(args = SUBTREE_COUNTS)]
fn zstd_subtrees(bencher: Bencher, subtree_count: usize) {
    bench_filter(
        bencher,
        StringEncoding::Zstd,
        null_or_subtrees_predicate(subtree_count),
        1,
    );
}

/// The same predicates on a sparse selection, where the reader filters before executing.
#[divan::bench(args = SUBTREE_COUNTS)]
fn zstd_subtrees_sparse_selection(bencher: Bencher, subtree_count: usize) {
    bench_filter(
        bencher,
        StringEncoding::Zstd,
        null_or_subtrees_predicate(subtree_count),
        SPARSE_SELECTED_ROW_STRIDE,
    );
}

/// One reference: nothing is decoded more than once either way.
#[divan::bench]
fn zstd_single_comparison(bencher: Bencher) {
    bench_filter(
        bencher,
        StringEncoding::Zstd,
        eq(root(), lit(root_path(0))),
        1,
    );
}

/// Only validity is read, so the block is never decompressed.
#[divan::bench]
fn zstd_is_null(bencher: Bencher) {
    bench_filter(bencher, StringEncoding::Zstd, is_null(root()), 1);
}

/// Both functions have an FSST kernel, so the block stays compressed.
#[divan::bench(args = SUBTREE_COUNTS)]
fn fsst_subtrees(bencher: Bencher, subtree_count: usize) {
    bench_filter(
        bencher,
        StringEncoding::Fsst,
        null_or_subtrees_predicate(subtree_count),
        1,
    );
}

/// The block is already decoded.
#[divan::bench(args = SUBTREE_COUNTS)]
fn var_bin_view_subtrees(bencher: Bencher, subtree_count: usize) {
    bench_filter(
        bencher,
        StringEncoding::VarBinView,
        null_or_subtrees_predicate(subtree_count),
        1,
    );
}
