// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use vortex_array::ArrayContext;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::assert_arrays_eq;
use vortex_btrblocks::ArrayAndStats;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::CompressionEstimate;
use vortex_btrblocks::CompressorContext;
use vortex_btrblocks::EstimateVerdict;
use vortex_btrblocks::PlanReuseOptions;
use vortex_btrblocks::Scheme;
use vortex_btrblocks::schemes::integer::BitPackingScheme;
use vortex_btrblocks::schemes::integer::IntDictScheme;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_expr::root;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use super::CompressingStrategy;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::dict::Dict;
use crate::layouts::dict::writer::DictLayoutConstraints;
use crate::layouts::dict::writer::DictLayoutOptions;
use crate::layouts::dict::writer::DictStrategy;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::test::FailingStrategy;
use crate::test::new_session;

/// Only a full selection considers the losing competitor. Replay skips it.
static SELECTIONS: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
struct CountSelections;

impl Scheme for CountSelections {
    fn scheme_name(&self) -> &'static str {
        "test.count_selections"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        SELECTIONS.fetch_add(1, Ordering::Relaxed);
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }
}

async fn read_layout(
    layout: &LayoutRef,
    segments: &Arc<TestSegments>,
    session: &VortexSession,
) -> VortexResult<ArrayRef> {
    let reader = layout.new_reader(
        "".into(),
        Arc::<TestSegments>::clone(segments),
        session,
        &Default::default(),
    )?;
    let rows = layout.row_count();
    reader
        .projection_evaluation(
            &(0..rows),
            &root().bind(reader.dtype())?,
            MaskFuture::new_true(usize::try_from(rows)?),
        )?
        .await
}

const CHUNKS_PER_RUN: usize = 18;

async fn write_runs(concurrency: usize) -> VortexResult<Vec<(ArrayId, u64)>> {
    let session = new_session().with_handle(TokioRuntime::current());
    vortex_file::register_default_encodings(&session);
    // Disjoint sets of 16 values force two dictionaries. Each codes stream crosses
    // a batch boundary, with varying bit widths so a reordering is observable.
    let chunks = (0..2 * CHUNKS_PER_RUN)
        .map(|i| {
            let base = if i < CHUNKS_PER_RUN { 0 } else { 16 };
            let distinct = [16, 4, 8][i % 3];
            let values: Buffer<i64> = (0..4096).map(|row| base + row % distinct).collect();
            values.into_array()
        })
        .collect::<Vec<_>>();
    let dtype = chunks[0].dtype().clone();
    let input = ChunkedArray::try_new(chunks, dtype)?.into_array();

    SELECTIONS.store(0, Ordering::Relaxed);
    let options = PlanReuseOptions::default()
        .with_challenge_after(None)
        .with_max_ratio_deviation(0.9)?;
    let compressor = BtrBlocksCompressor(
        CascadingCompressor::new(vec![&const { BitPackingScheme::v1() }, &CountSelections])
            .with_plan_reuse(Some(options)),
    );
    let codes = CompressingStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        compressor,
    )
    .with_concurrency(concurrency);
    let strategy = DictStrategy::new(
        codes,
        FlatLayoutStrategy::default(),
        FailingStrategy,
        DictLayoutOptions {
            probe_len: 4096,
            constraints: DictLayoutConstraints {
                max_len: 16,
                ..Default::default()
            },
        },
        Arc::new(BtrBlocksCompressor(CascadingCompressor::new(vec![
            &IntDictScheme,
        ]))),
    );
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let layout = strategy
        .write_stream(
            ArrayContext::empty().into(),
            Arc::<TestSegments>::clone(&segments),
            input.clone().to_array_stream().sequenced(ptr),
            eof,
            &session,
        )
        .await?;
    let runs = layout.children()?;
    assert_eq!(runs.len(), 2);
    // Only the first chunk of the first run needs to learn a plan.
    assert_eq!(SELECTIONS.load(Ordering::Relaxed), 1);
    let actual = read_layout(&layout, &segments, &session).await?;
    assert_arrays_eq!(actual, input, &mut session.create_execution_ctx());

    let mut choices = Vec::new();
    for run in runs {
        assert!(run.is::<Dict>());
        let codes = &run.children()?[1];
        for chunk in codes.children()? {
            if chunk.row_count() > 0 {
                let array = read_layout(&chunk, &segments, &session).await?;
                assert!(!array.is_canonical());
                choices.push((array.encoding_id(), array.nbytes()));
            }
        }
    }
    assert_eq!(choices.len(), 2 * CHUNKS_PER_RUN);
    Ok(choices)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reuses_codes_across_batches_and_dictionary_runs() -> VortexResult<()> {
    tokio::time::timeout(Duration::from_secs(30), async {
        let serial = write_runs(1).await?;
        assert_eq!(write_runs(4).await?, serial);
        VortexResult::Ok(())
    })
    .await
    .expect("dictionary runs stalled")
}
