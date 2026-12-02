// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks for filter evaluation on a flat layout that holds one block of strings.
//!
//! The predicate keeps null paths and the paths inside 16 subtrees, so it references the block
//! twice per subtree (`=` for the subtree root, `LIKE` for its descendants). The block is Zstd,
//! which has no kernel for either function, so each reference needs the block decoded.

#![expect(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::LazyLock;

use divan::Bencher;
use futures::executor::block_on;
use mimalloc::MiMalloc;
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
    vortex_zstd::initialize(&session);
    session
});

const ROW_COUNT: usize = 1024;

/// Paths in the block descend from this many roots.
const ROOT_COUNT: usize = 32;

/// One subtree is two references to the block.
const SUBTREE_COUNT: usize = 16;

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

fn zstd_paths() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let paths = VarBinViewArray::from_iter(paths(), DType::Utf8(Nullability::Nullable));
    Zstd::from_var_bin_view(&paths, 3, 0, &mut ctx)
        .unwrap()
        .into_array()
}

/// Writes the paths as one flat layout and returns a reader over it.
fn flat_reader() -> LayoutReaderRef {
    block_on_runtime(|handle| async move {
        let session = SESSION.clone().with_handle(handle);
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                zstd_paths().to_array_stream().sequenced(ptr),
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

/// Keeps null paths and the paths inside the first [`SUBTREE_COUNT`] subtrees.
fn null_or_subtrees_predicate() -> Expression {
    let in_any_subtree = or_collect((0..SUBTREE_COUNT).flat_map(|root_index| {
        let root_path = root_path(root_index);
        [
            like(root(), lit(format!("{root_path}.%"))),
            eq(root(), lit(root_path)),
        ]
    }))
    .unwrap();
    or(is_null(root()), in_any_subtree)
}

/// Every row is selected, so the reader executes the predicate over the whole block.
#[divan::bench]
fn zstd_subtrees(bencher: Bencher) {
    let reader = flat_reader();
    let predicate = null_or_subtrees_predicate().bind(reader.dtype()).unwrap();
    let selected_rows = Mask::new_true(ROW_COUNT);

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
