// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use rstest::rstest;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::dict::dict_encode;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::CachedPlan;
use super::ColumnState;
use super::NodeEvent;
use super::Quote;
use super::SampleShape;
use crate::CascadingCompressor;
use crate::ChunkPlan;
use crate::PlanReuseOptions;
use crate::builtins::IntDictScheme;
use crate::scheme::Child;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::Encoded;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeState;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn low_cardinality(offset: i64, distinct: i64) -> ArrayRef {
    let values: Buffer<i64> = (0..4096i64).map(|i| offset + (i % distinct)).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// A scheme that always skips but counts how many times estimation ran.
#[derive(Debug)]
struct CountingSkipScheme {
    estimates: Arc<AtomicUsize>,
}

impl Scheme for CountingSkipScheme {
    fn scheme_name(&self) -> &'static str {
        "test.counting_skip"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if ctx.cascade_history().is_empty() {
            self.estimates.fetch_add(1, Ordering::Relaxed);
        }
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }
}

/// Dict-backed test scheme with controllable estimate and padding width.
///
/// Its state is the number of times it had trained, so that a test can tell which one was used.
#[derive(Debug)]
struct ConfigurableDictScheme {
    name: &'static str,
    ratio: f64,
    padding_width: Arc<AtomicUsize>,
    active: Arc<AtomicBool>,
    trains: Arc<AtomicUsize>,
    last_state: Arc<AtomicUsize>,
    encodes: Arc<AtomicUsize>,
}

impl ConfigurableDictScheme {
    fn new(name: &'static str, ratio: f64, padding: usize) -> Self {
        Self {
            name,
            ratio,
            padding_width: Arc::new(AtomicUsize::new(padding)),
            active: Arc::new(AtomicBool::new(true)),
            trains: Arc::new(AtomicUsize::new(0)),
            last_state: Arc::new(AtomicUsize::new(0)),
            encodes: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Scheme for ConfigurableDictScheme {
    fn scheme_name(&self) -> &'static str {
        self.name
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if self.active.load(Ordering::Relaxed) {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(self.ratio))
        } else {
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        }
    }

    fn train(
        &self,
        _data: &ArrayAndStats,
        _ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        let trained = self.trains.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(Some(SchemeState::new(trained)))
    }

    fn encode_with(
        &self,
        data: &ArrayAndStats,
        state: &SchemeState,
        _ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        self.encodes.fetch_add(1, Ordering::Relaxed);
        self.last_state
            .store(*state.get::<usize>()?, Ordering::Relaxed);
        let dict = dict_encode(data.array(), exec_ctx)?;
        let values_prim = dict.values().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let mut vals = values_prim.as_slice::<i64>().to_vec();
        let target_len = vals.len() + self.padding_width.load(Ordering::Relaxed);
        vals.resize(target_len, 0);
        let padded_values = PrimitiveArray::from_iter(vals).into_array();
        let codes = dict.codes().clone();
        Ok(Some(Encoded::new(
            Vec::new(),
            vec![
                Child::new(self, 0, padded_values),
                Child::new(self, 1, codes),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        )))
    }
}

#[test]
fn whole_input_estimate_does_not_record_child_plan() -> VortexResult<()> {
    let scheme = Arc::new(ConfigurableDictScheme::new("test.child", 10.0, 0));
    let compressor = CascadingCompressor::empty().with_scheme(Arc::clone(&scheme));
    let input = low_cardinality(0, 8);
    let mut ctx = SESSION.create_execution_ctx();
    let mut column = ColumnState::default();
    let options = PlanReuseOptions::default();

    let visit = column.plan(1);
    let parent = CompressorContext::new().with_node(Arc::clone(&visit));
    let estimated = compressor.compress_child(
        &input,
        &parent.with_estimating(),
        IntDictScheme.id(),
        0,
        &mut ctx,
    )?;
    column.observe(&visit, options);
    assert!(estimated.is::<Dict>());
    assert!(column.root().child(IntDictScheme.id(), 0).is_none());

    let visit = column.plan(1);
    let parent = CompressorContext::new().with_node(Arc::clone(&visit));
    let actual = compressor.compress_child(&input, &parent, IntDictScheme.id(), 0, &mut ctx)?;
    column.observe(&visit, options);
    assert!(actual.is::<Dict>());

    let child = column.root().child(IntDictScheme.id(), 0);
    let plan = child.and_then(|child| child.plan());
    assert!(plan.is_some_and(|plan| plan.state.is_some()));
    Ok(())
}

#[test]
fn replays_cached_winner_without_reestimating_siblings() -> VortexResult<()> {
    let sibling_estimates = Arc::new(AtomicUsize::new(0));
    let options = PlanReuseOptions::default()
        .with_challenge_after(None)
        .with_max_ratio_deviation(0.5)?;
    let compressor = CascadingCompressor::empty()
        .with_scheme(IntDictScheme)
        .with_scheme(CountingSkipScheme {
            estimates: Arc::clone(&sibling_estimates),
        })
        .with_plan_reuse(Some(options));

    let mut ctx = SESSION.create_execution_ctx();
    for i in 0..6 {
        let input = low_cardinality(i * 100, 8);
        let out = compressor.compress(&input, &mut ctx)?;
        assert!(out.is::<Dict>());
        assert_arrays_eq!(out, input, &mut ctx);
    }
    // Chunk 0 ran fresh selection; chunks 1..6 replayed IntDictScheme directly.
    assert_eq!(sibling_estimates.load(Ordering::Relaxed), 1);

    // Disabling plan reuse re-estimates every chunk.
    let stateless_estimates = Arc::new(AtomicUsize::new(0));
    let stateless = CascadingCompressor::empty()
        .with_scheme(IntDictScheme)
        .with_scheme(CountingSkipScheme {
            estimates: Arc::clone(&stateless_estimates),
        })
        .with_plan_reuse(None);
    for i in 0..4 {
        let input = low_cardinality(i * 100, 8);
        let out = stateless.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
    }
    assert_eq!(stateless_estimates.load(Ordering::Relaxed), 4);
    Ok(())
}

#[test]
fn challenges_on_ratio_drift_and_cadence_and_protects_losing_state() -> VortexResult<()> {
    // Scheme A initially wins (ratio 10.0, padding 0); Scheme B is a challenger (ratio 20.0
    // when active, but initially larger output so it loses the first challenge).
    let scheme_a = Arc::new(ConfigurableDictScheme::new("test.a", 10.0, 0));
    let scheme_b = Arc::new(ConfigurableDictScheme::new("test.b", 20.0, 200));
    scheme_b.active.store(false, Ordering::Relaxed);

    let options = PlanReuseOptions::default()
        .with_challenge_after(Some(2))
        .with_max_ratio_deviation(0.25)?;
    let compressor = CascadingCompressor::new([Arc::clone(&scheme_a), Arc::clone(&scheme_b)])
        .with_plan_reuse(Some(options));
    let mut ctx = SESSION.create_execution_ctx();

    // Chunk 0: fresh selection trains and picks A.
    let input = low_cardinality(0, 8);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_a.trains.load(Ordering::Relaxed), 1);
    assert_eq!(scheme_b.encodes.load(Ordering::Relaxed), 0);

    // Chunks 1 and 2: replay A with the state from chunk 0.
    scheme_b.active.store(true, Ordering::Relaxed);
    for _ in 0..2 {
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        assert_eq!(scheme_a.last_state.load(Ordering::Relaxed), 1);
    }
    assert_eq!(scheme_a.trains.load(Ordering::Relaxed), 1);
    assert_eq!(scheme_b.encodes.load(Ordering::Relaxed), 0);

    // Chunk 3: challenge_after == 2 fires. B is chosen by fresh estimate (20.0 > 10.0) and
    // encoded, but its padded output is larger than A's replayed output, so A keeps the win.
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_a.last_state.load(Ordering::Relaxed), 1);
    assert_eq!(scheme_b.last_state.load(Ordering::Relaxed), 1);

    // Now make A bloat (ratio drift) and B compact, so that drift triggers fresh selection. B does
    // not reuse the state of its lost challenge: it trains again, and wins.
    scheme_a.padding_width.store(1500, Ordering::Relaxed);
    scheme_b.padding_width.store(0, Ordering::Relaxed);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_b.last_state.load(Ordering::Relaxed), 2);

    // The next chunk replays B with its winning state, without encoding A.
    let a_encodes_before = scheme_a.encodes.load(Ordering::Relaxed);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_a.encodes.load(Ordering::Relaxed), a_encodes_before);
    assert_eq!(scheme_b.last_state.load(Ordering::Relaxed), 2);
    assert_eq!(scheme_b.trains.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn one_chunk_per_lag_window_rechecks_a_scheme() {
    const LAG: u64 = 4;
    let options = PlanReuseOptions::default().with_challenge_after(Some(2));
    let loser = IntDictScheme.id();
    let mut column = ColumnState::default();

    let first = column.plan(LAG);
    first.report(NodeEvent::Selected {
        plan: CachedPlan {
            dtype: low_cardinality(0, 8).dtype().clone(),
            winner: None,
            baseline_ratio: 1.0,
            state: None,
            trained_ratio: None,
            shape: SampleShape::default(),
        },
        quotes: vec![Quote {
            scheme: loser,
            ratio: None,
            skip_for: None,
        }],
        is_full: true,
    });
    column.observe(&first, options);

    // The scheme rests for chunks 1 and 2, and chunk 3 tries it. No outcome is observed, as if
    // chunk 3 were still running, so the next chunk to try it is one lag later.
    let due: Vec<bool> = (1..9).map(|_| column.plan(LAG).is_due(loser)).collect();
    assert_eq!(due, [false, false, true, false, false, false, true, false]);
}

/// Never wins, and records the chunks on which it was tried.
#[derive(Debug)]
struct RecordingLoser {
    skip_for: Option<NonZeroU32>,
    chunk: Arc<AtomicUsize>,
    tried: Arc<Mutex<Vec<usize>>>,
}

impl Scheme for RecordingLoser {
    fn scheme_name(&self) -> &'static str {
        "test.recording_loser"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if ctx.cascade_history().is_empty() {
            self.tried.lock().push(self.chunk.load(Ordering::Relaxed));
        }
        CompressionEstimate::Verdict(match self.skip_for {
            Some(chunks) => EstimateVerdict::SkipFor { chunks },
            None => EstimateVerdict::Skip,
        })
    }
}

/// Compresses `chunks` in order and returns the ones on which a [`RecordingLoser`] was tried.
fn tried_chunks(
    skip_for: Option<NonZeroU32>,
    options: PlanReuseOptions,
    chunks: impl IntoIterator<Item = ArrayRef>,
) -> VortexResult<Vec<usize>> {
    let chunk = Arc::new(AtomicUsize::new(0));
    let tried = Arc::new(Mutex::new(Vec::new()));
    let compressor = CascadingCompressor::empty()
        .with_scheme(ConfigurableDictScheme::new("test.winner", 10.0, 0))
        .with_scheme(RecordingLoser {
            skip_for,
            chunk: Arc::clone(&chunk),
            tried: Arc::clone(&tried),
        })
        .with_plan_reuse(Some(options));
    let mut ctx = SESSION.create_execution_ctx();

    for (index, input) in chunks.into_iter().enumerate() {
        chunk.store(index, Ordering::Relaxed);
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
    }
    let tried = tried.lock().clone();
    Ok(tried)
}

#[rstest]
// The rest doubles from 2 chunks up to 8.
#[case::default_delay(None, vec![0, 3, 8, 17, 26])]
// The scheme asked for more than the configured longest rest.
#[case::requested_delay(NonZeroU32::new(12), vec![0, 13, 26])]
fn losing_scheme_rests_between_tries(
    #[case] skip_for: Option<NonZeroU32>,
    #[case] expected: Vec<usize>,
) -> VortexResult<()> {
    let options = PlanReuseOptions::default()
        .with_challenge_after(Some(2))
        .with_max_rest(8);
    let chunks = (0..30).map(|_| low_cardinality(0, 8));

    assert_eq!(tried_chunks(skip_for, options, chunks)?, expected);
    Ok(())
}

#[rstest]
// The samples of two chunks are not enough to settle the contest, so the runner-up is still there.
#[case::open(2, true)]
#[case::settled(4, false)]
fn settled_contest_drops_the_losers(
    #[case] chunks: usize,
    #[case] loser_is_used: bool,
) -> VortexResult<()> {
    let winner = ConfigurableDictScheme::new("test.winner", 10.0, 0);
    let loser = ConfigurableDictScheme::new("test.loser", 5.0, 0);
    let is_winner_active = Arc::clone(&winner.active);
    let loser_encodes = Arc::clone(&loser.encodes);
    let compressor = CascadingCompressor::empty()
        .with_contest([winner.id(), loser.id()])
        .with_scheme(winner)
        .with_scheme(loser);
    let mut ctx = SESSION.create_execution_ctx();

    for _ in 0..chunks {
        compressor.compress(&low_cardinality(0, 8), &mut ctx)?;
    }
    assert_eq!(loser_encodes.load(Ordering::Relaxed), 0);

    // The data changes, so every scheme competes again, and the winner no longer applies.
    is_winner_active.store(false, Ordering::Relaxed);
    let input = low_cardinality(0, 1024);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(loser_encodes.load(Ordering::Relaxed) > 0, loser_is_used);
    Ok(())
}

#[test]
fn change_of_the_data_ends_the_rest() -> VortexResult<()> {
    let options = PlanReuseOptions::default()
        .with_challenge_after(None)
        .with_max_ratio_deviation(0.99)?;
    // The ratio stays within the allowed deviation, so only the shape of a sample can tell that
    // chunk 5 differs.
    let chunks = (0..10).map(|i| low_cardinality(0, if i < 5 { 8 } else { 1024 }));

    assert_eq!(tried_chunks(None, options, chunks)?, [0, 5]);
    Ok(())
}

#[test]
fn replay_errors_reach_the_caller() -> VortexResult<()> {
    /// Fails only on its second encode, which is the replay.
    #[derive(Debug)]
    struct FailingReplayScheme(AtomicUsize);

    impl Scheme for FailingReplayScheme {
        fn scheme_name(&self) -> &'static str {
            "test.failing_replay"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            IntDictScheme.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            vec![Dict.id()]
        }

        fn stats_options(&self) -> GenerateStatsOptions {
            IntDictScheme.stats_options()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            // The children use the same dtype, and must not count.
            if !ctx.cascade_history().is_empty() {
                return CompressionEstimate::Verdict(EstimateVerdict::Skip);
            }
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(vortex_err!("replay failed"));
            }
            IntDictScheme.encode(data, ctx, exec_ctx)
        }
    }

    let compressor = CascadingCompressor::new([FailingReplayScheme(AtomicUsize::new(0))]);
    let input = low_cardinality(0, 8);
    let mut ctx = SESSION.create_execution_ctx();

    let out = compressor.compress(&input, &mut ctx)?;
    assert!(out.is::<Dict>());
    assert!(compressor.compress(&input, &mut ctx).is_err());
    Ok(())
}

#[test]
fn losing_callback_estimate_does_not_record_child_plans() -> VortexResult<()> {
    /// Compresses a child while it estimates its ratio, then loses.
    #[derive(Debug)]
    struct LosingCallbackScheme;

    impl Scheme for LosingCallbackScheme {
        fn scheme_name(&self) -> &'static str {
            "test.losing_callback"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            IntDictScheme.matches(canonical)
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
            let id = self.id();
            CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
                move |compressor, data, _best_so_far, ctx, exec_ctx| {
                    compressor.compress_child(data.array(), &ctx, id, 0, exec_ctx)?;
                    Ok(EstimateVerdict::Skip)
                },
            )))
        }
    }

    let compressor = CascadingCompressor::empty()
        .with_scheme(ConfigurableDictScheme::new("test.winner", 10.0, 0))
        .with_scheme(LosingCallbackScheme);
    let input = low_cardinality(0, 8);
    let mut ctx = SESSION.create_execution_ctx();

    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);

    let column = compressor.column.lock().clone();
    assert!(column.root().plan().is_some());
    assert!(column.root().child(LosingCallbackScheme.id(), 0).is_none());
    Ok(())
}

/// Dictionary scheme that learns the largest value of a chunk, and cannot encode larger ones.
#[derive(Debug)]
struct BoundedScheme {
    /// Subtracted from the learned bound, so that the scheme cannot encode its own training data.
    shrink: i64,
    trains: Arc<AtomicUsize>,
}

impl Scheme for BoundedScheme {
    fn scheme_name(&self) -> &'static str {
        "test.bounded"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn stats_options(&self) -> GenerateStatsOptions {
        IntDictScheme.stats_options()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // The children use the same dtype, and must not count.
        if !ctx.cascade_history().is_empty() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
    }

    fn train(
        &self,
        data: &ArrayAndStats,
        _ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        self.trains.fetch_add(1, Ordering::Relaxed);
        Ok(Some(SchemeState::new(
            largest(data.array(), exec_ctx)? - self.shrink,
        )))
    }

    fn encode_with(
        &self,
        data: &ArrayAndStats,
        state: &SchemeState,
        ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        if largest(data.array(), exec_ctx)? > *state.get::<i64>()? {
            return Ok(None);
        }
        IntDictScheme.encode(data, ctx, exec_ctx).map(Some)
    }
}

fn largest(array: &ArrayRef, exec_ctx: &mut ExecutionCtx) -> VortexResult<i64> {
    let array = array.clone().execute::<PrimitiveArray>(exec_ctx)?;
    array
        .as_slice::<i64>()
        .iter()
        .copied()
        .max()
        .ok_or_else(|| vortex_err!("the chunk is empty"))
}

#[test]
fn state_that_does_not_cover_a_chunk_is_trained_again() -> VortexResult<()> {
    let trains = Arc::new(AtomicUsize::new(0));
    let sibling_estimates = Arc::new(AtomicUsize::new(0));
    let compressor = CascadingCompressor::empty()
        .with_scheme(BoundedScheme {
            shrink: 0,
            trains: Arc::clone(&trains),
        })
        .with_scheme(CountingSkipScheme {
            estimates: Arc::clone(&sibling_estimates),
        });
    let mut ctx = SESSION.create_execution_ctx();

    // The state from the first chunk covers the second one, but not the third. The state from the
    // third chunk replaces it, and covers the fourth.
    for (offset, expected_trains) in [(100, 1), (0, 1), (200, 2), (150, 2)] {
        let input = low_cardinality(offset, 8);
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        assert_eq!(trains.load(Ordering::Relaxed), expected_trains);
    }

    // Training again keeps the plan: only the first chunk ran a selection.
    assert_eq!(sibling_estimates.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn scheme_that_cannot_encode_its_training_data_is_an_error() {
    let compressor = CascadingCompressor::new([BoundedScheme {
        shrink: 1,
        trains: Arc::new(AtomicUsize::new(0)),
    }]);
    let mut ctx = SESSION.create_execution_ctx();

    assert!(
        compressor
            .compress(&low_cardinality(0, 8), &mut ctx)
            .is_err()
    );
}

#[test]
fn struct_sibling_fields_keep_independent_state_and_plans() -> VortexResult<()> {
    /// Pads its dictionary to a length that it learns from the first chunk.
    #[derive(Debug)]
    struct FieldTrackingScheme;

    impl Scheme for FieldTrackingScheme {
        fn scheme_name(&self) -> &'static str {
            "test.field_tracking"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            IntDictScheme.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            vec![Dict.id()]
        }

        fn stats_options(&self) -> GenerateStatsOptions {
            IntDictScheme.stats_options()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(4.0))
        }

        fn train(
            &self,
            data: &ArrayAndStats,
            _ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<SchemeState>> {
            let distinct = dict_encode(data.array(), exec_ctx)?.values().len();
            Ok(Some(SchemeState::new(2 * distinct)))
        }

        fn encode_with(
            &self,
            data: &ArrayAndStats,
            state: &SchemeState,
            _ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<Encoded>> {
            let dict = dict_encode(data.array(), exec_ctx)?;
            let values_prim = dict.values().clone().execute::<PrimitiveArray>(exec_ctx)?;
            let mut vals = values_prim.as_slice::<i64>().to_vec();
            vals.resize(*state.get::<usize>()?, 0);
            let padded_values = PrimitiveArray::from_iter(vals).into_array();
            let codes = dict.codes().clone();
            Ok(Some(Encoded::new(
                vec![Child::new(self, 1, codes)],
                vec![Child::new(self, 0, padded_values)],
                |children, _| {
                    let [values] = children.kept()?;
                    let [codes] = children.compressed()?;
                    Ok(DictArray::try_new(codes, values)?.into_array())
                },
            )))
        }
    }

    let compressor = CascadingCompressor::new([FieldTrackingScheme]);
    let mut ctx = SESSION.create_execution_ctx();

    // Two sibling integer fields with different distinct counts (8 vs 16).
    let chunk0 = StructArray::from_fields(&[
        ("a", low_cardinality(0, 8)),
        ("b", low_cardinality(1000, 16)),
    ])?
    .into_array();
    let out0 = compressor.compress(&chunk0, &mut ctx)?;
    assert_arrays_eq!(out0, chunk0, &mut ctx);
    let s0 = out0.as_::<Struct>();
    assert_eq!(s0.unmasked_field(0).as_::<Dict>().values().len(), 16);
    assert_eq!(s0.unmasked_field(1).as_::<Dict>().values().len(), 32);

    // Chunk 1 has half as many distinct values, but each field reuses the length it learned.
    let chunk1 = StructArray::from_fields(&[
        ("a", low_cardinality(0, 4)),
        ("b", low_cardinality(1000, 8)),
    ])?
    .into_array();
    let out1 = compressor.compress(&chunk1, &mut ctx)?;
    assert_arrays_eq!(out1, chunk1, &mut ctx);
    let s1 = out1.as_::<Struct>();
    assert_eq!(s1.unmasked_field(0).as_::<Dict>().values().len(), 16);
    assert_eq!(s1.unmasked_field(1).as_::<Dict>().values().len(), 32);
    Ok(())
}

#[test]
fn concurrent_shared_compressor_is_thread_safe() -> VortexResult<()> {
    let compressor = Arc::new(CascadingCompressor::new([IntDictScheme]));
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let compressor = Arc::clone(&compressor);
            std::thread::spawn(move || -> VortexResult<()> {
                let mut ctx = SESSION.create_execution_ctx();
                for chunk in 0..8i64 {
                    let input = low_cardinality(tid * 1000 + chunk * 16, 8);
                    let compressed = compressor.compress(&input, &mut ctx)?;
                    assert_arrays_eq!(compressed, input, &mut ctx);
                }
                Ok(())
            })
        })
        .collect();

    for handle in handles {
        handle
            .join()
            .map_err(|_| vortex_err!("worker thread panicked"))??;
    }
    Ok(())
}

#[test]
fn fork_column_starts_with_empty_state() -> VortexResult<()> {
    let scheme = Arc::new(ConfigurableDictScheme::new("test.fork", 10.0, 0));
    let template = CascadingCompressor::empty().with_scheme(Arc::clone(&scheme));
    let mut ctx = SESSION.create_execution_ctx();

    template.compress(&low_cardinality(0, 8), &mut ctx)?;
    assert!(template.column.lock().root().plan().is_some());

    let forked = template.fork_column();
    assert!(forked.column.lock().root().plan().is_none());
    assert_eq!(forked.plan_reuse(), template.plan_reuse());
    Ok(())
}

/// Compresses `chunks` with `in_flight` chunks planned at a time, as a writer would, and returns the
/// size of each output.
fn compress_column(
    compressor: &CascadingCompressor,
    chunks: &[ArrayRef],
    in_flight: usize,
) -> VortexResult<Vec<u64>> {
    let lag = NonZeroU64::new(4).ok_or_else(|| vortex_err!("lag is zero"))?;
    let mut column = compressor
        .column(lag)
        .ok_or_else(|| vortex_err!("plan reuse is disabled"))?;
    let mut ctx = SESSION.create_execution_ctx();
    let mut running = VecDeque::new();
    let mut outcomes = VecDeque::new();
    let mut sizes = Vec::new();

    for chunk in chunks {
        let required = column.required_outcomes();
        while running.len() >= in_flight
            || column.observed_outcomes() + (outcomes.len() as u64) < required
        {
            let (plan, chunk): (ChunkPlan, &ArrayRef) = running
                .pop_front()
                .ok_or_else(|| vortex_err!("no chunk is running"))?;
            let (compressed, outcome) = plan.compress(chunk, &mut ctx)?;
            assert_arrays_eq!(compressed, chunk, &mut ctx);
            sizes.push(compressed.nbytes());
            outcomes.push_back(outcome);
        }

        while column.observed_outcomes() < required {
            let outcome = outcomes
                .pop_front()
                .ok_or_else(|| vortex_err!("no outcome is ready"))?;
            column.observe(outcome);
        }
        running.push_back((column.plan(), chunk));
    }

    for (plan, chunk) in running {
        sizes.push(plan.compress(chunk, &mut ctx)?.0.nbytes());
    }
    Ok(sizes)
}

#[test]
fn column_output_does_not_depend_on_concurrency() -> VortexResult<()> {
    let compressor = CascadingCompressor::empty().with_scheme(BoundedScheme {
        shrink: 0,
        trains: Arc::new(AtomicUsize::new(0)),
    });
    let chunks: Vec<ArrayRef> = (0..24)
        .map(|i| low_cardinality(i * 37 % 11, 4 + i % 5 * 8))
        .collect();

    let serial = compress_column(&compressor, &chunks, 1)?;
    assert_eq!(serial.len(), chunks.len());
    for in_flight in [2, 3, 16] {
        assert_eq!(compress_column(&compressor, &chunks, in_flight)?, serial);
    }
    Ok(())
}

#[test]
fn plan_reuse_options_validate_deviation() -> VortexResult<()> {
    for invalid in [-0.01, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            PlanReuseOptions::default()
                .with_max_ratio_deviation(invalid)
                .is_err()
        );
    }

    let valid = PlanReuseOptions::default()
        .with_max_ratio_deviation(0.25)?
        .with_challenge_after(None);
    assert_eq!(valid.max_ratio_deviation(), 0.25);
    assert_eq!(valid.challenge_after(), None);
    Ok(())
}
