// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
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

use super::NodeState;
use crate::CascadingCompressor;
use crate::Compressor;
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

/// Dict-backed test scheme with controllable estimate, padding width, and per-node state tracking.
#[derive(Debug)]
struct ConfigurableDictScheme {
    name: &'static str,
    ratio: f64,
    padding_width: Arc<AtomicUsize>,
    active: Arc<AtomicBool>,
    last_observed_state: Arc<AtomicUsize>,
    encodes: Arc<AtomicUsize>,
}

impl ConfigurableDictScheme {
    fn new(name: &'static str, ratio: f64, padding: usize) -> Self {
        Self {
            name,
            ratio,
            padding_width: Arc::new(AtomicUsize::new(padding)),
            active: Arc::new(AtomicBool::new(true)),
            last_observed_state: Arc::new(AtomicUsize::new(0)),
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

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        self.encodes.fetch_add(1, Ordering::Relaxed);
        let prev = ctx.state::<usize>().copied().unwrap_or(0);
        let global_prev = ctx.global_state::<usize>().copied().unwrap_or(0);
        self.last_observed_state.store(prev, Ordering::Relaxed);
        let dict = dict_encode(data.array(), exec_ctx)?;
        let values_prim = dict.values().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let mut vals = values_prim.as_slice::<i64>().to_vec();
        let target_len = vals.len() + self.padding_width.load(Ordering::Relaxed);
        vals.resize(target_len, 0);
        let padded_values = PrimitiveArray::from_iter(vals).into_array();
        let codes = dict.codes().clone();
        Ok(Encoded::new(
            Vec::new(),
            vec![
                Child::new(self, 0, padded_values),
                Child::new(self, 1, codes),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        )
        .with_state(prev + 1)
        .with_global_state(global_prev + 1))
    }
}

#[test]
fn whole_input_estimate_does_not_commit_child_state() -> VortexResult<()> {
    let scheme = Arc::new(ConfigurableDictScheme::new("test.child", 10.0, 0));
    let compressor = CascadingCompressor::empty().with_scheme(Arc::clone(&scheme));
    let input = low_cardinality(0, 8);
    let mut ctx = SESSION.create_execution_ctx();
    let parent = CompressorContext::new()
        .with_node(Arc::clone(&compressor.root))
        .with_shared(Arc::clone(&compressor.shared));
    let child_node = compressor.root.child(IntDictScheme.id(), 0);
    let estimated = compressor.compress_child(
        &input,
        &parent.clone().with_estimating(),
        IntDictScheme.id(),
        0,
        &mut ctx,
    )?;
    assert!(estimated.is::<Dict>());
    assert!(child_node.scheme_state(scheme.id()).is_none());
    assert!(compressor.shared.scheme_state(scheme.id()).is_none());
    assert!(child_node.plan().is_none());
    let actual = compressor.compress_child(&input, &parent, IntDictScheme.id(), 0, &mut ctx)?;
    assert!(actual.is::<Dict>());
    assert_eq!(
        child_node
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );
    assert_eq!(
        compressor
            .shared
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );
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

    // Chunk 0: fresh selection picks A (observes 0, commits 1).
    let input = low_cardinality(0, 8);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_a.last_observed_state.load(Ordering::Relaxed), 0);
    assert_eq!(scheme_b.encodes.load(Ordering::Relaxed), 0);

    // Chunks 1 and 2: replay A directly (observes 1 then 2, commits 2 then 3).
    scheme_b.active.store(true, Ordering::Relaxed);
    for expected_prev in [1usize, 2] {
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        assert_eq!(
            scheme_a.last_observed_state.load(Ordering::Relaxed),
            expected_prev
        );
    }
    assert_eq!(scheme_b.encodes.load(Ordering::Relaxed), 0);

    // Chunk 3: challenge_after == 2 fires. B is chosen by fresh estimate (20.0 > 10.0) and
    // encoded, but its padded output is LARGER than A's replayed output — so A keeps the win
    // (committing 4) and B's proposed state must NOT be committed!
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_b.encodes.load(Ordering::Relaxed), 1);
    assert_eq!(scheme_b.last_observed_state.load(Ordering::Relaxed), 0);
    assert_eq!(scheme_a.last_observed_state.load(Ordering::Relaxed), 3);

    // Now make A bloat (ratio drift) and B compact so drift triggers fresh selection and B wins.
    // Because B's losing challenge on chunk 3 was NOT committed, B still observes state 0 here.
    scheme_a.padding_width.store(1500, Ordering::Relaxed);
    scheme_b.padding_width.store(0, Ordering::Relaxed);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_b.last_observed_state.load(Ordering::Relaxed), 0);

    // Next chunk replays B directly without encoding A, and B observes its committed state (1).
    let a_encodes_before = scheme_a.encodes.load(Ordering::Relaxed);
    let out = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(out, input, &mut ctx);
    assert_eq!(scheme_a.encodes.load(Ordering::Relaxed), a_encodes_before);
    assert_eq!(scheme_b.last_observed_state.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn due_challenge_is_claimed_once() {
    let node = NodeState::new();
    let dtype = low_cardinality(0, 8).dtype().clone();
    let winner = IntDictScheme.id();

    node.record_winner(dtype.clone(), winner, 2.0);
    for _ in 0..2 {
        node.record_replay(&dtype, winner);
    }

    assert!(!node.claim_challenge(&dtype, winner, None));
    assert!(!node.claim_challenge(&dtype, winner, Some(3)));
    assert!(node.claim_challenge(&dtype, winner, Some(2)));
    assert!(!node.claim_challenge(&dtype, winner, Some(2)));
}

#[test]
fn replay_errors_reach_the_caller() -> VortexResult<()> {
    #[derive(Debug)]
    struct FailingReplayScheme;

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
            _ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            if ctx.is_replay() {
                return Err(vortex_err!("replay failed"));
            }
            IntDictScheme.encode(data, ctx, exec_ctx)
        }
    }

    let compressor = CascadingCompressor::new([FailingReplayScheme]);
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
    assert!(compressor.root.plan().is_some());

    let child = compressor.root.child(LosingCallbackScheme.id(), 0);
    assert!(child.plan().is_none());
    Ok(())
}

#[test]
fn periodic_scheme_uses_chunk_index_to_run_every_n_chunks() -> VortexResult<()> {
    #[derive(Debug)]
    struct PeriodicScheme {
        period: u64,
        seen_indices: Arc<Mutex<Vec<u64>>>,
    }

    impl Scheme for PeriodicScheme {
        fn scheme_name(&self) -> &'static str {
            "test.periodic"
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
            if ctx.cascade_history().is_empty() && ctx.chunk_index().is_multiple_of(self.period) {
                self.seen_indices.lock().push(ctx.chunk_index());
                CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
            } else {
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            }
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            IntDictScheme.encode(data, ctx, exec_ctx)
        }
    }

    let seen_indices = Arc::new(Mutex::new(Vec::new()));
    let options = PlanReuseOptions::default().with_challenge_after(Some(0));
    let compressor = CascadingCompressor::empty()
        .with_scheme(PeriodicScheme {
            period: 4,
            seen_indices: Arc::clone(&seen_indices),
        })
        .with_scheme(IntDictScheme)
        .with_plan_reuse(Some(options));

    let mut ctx = SESSION.create_execution_ctx();
    let input = low_cardinality(0, 8);
    // Chunks 0..9: periodic scheme is due on chunk indices 0, 4, 8.
    for _ in 0..9 {
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
    }
    assert_eq!(*seen_indices.lock(), vec![0, 4, 8]);
    Ok(())
}

#[test]
fn struct_sibling_fields_keep_independent_state_and_plans() -> VortexResult<()> {
    /// Global-config-only scheme whose per-field generation state is owned by `NodeState` and
    /// passed through `CompressorContext::state`, plus a stateful custom child compressor.
    #[derive(Debug)]
    struct FieldTrackingScheme {
        child_comp: Arc<dyn Compressor>,
    }

    #[derive(Debug)]
    struct CountingChildCompressor(Arc<AtomicUsize>);

    impl Compressor for CountingChildCompressor {
        fn compress(&self, array: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(array.clone())
        }

        fn fork(&self) -> Option<Arc<dyn Compressor>> {
            Some(Arc::new(Self(Arc::new(AtomicUsize::new(0)))))
        }
    }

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

        fn encode(
            &self,
            data: &ArrayAndStats,
            ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            let dict = dict_encode(data.array(), exec_ctx)?;
            let values_prim = dict.values().clone().execute::<PrimitiveArray>(exec_ctx)?;
            let mut vals = values_prim.as_slice::<i64>().to_vec();
            let generation = ctx.state::<usize>().copied().unwrap_or(0);
            vals.resize(vals.len() + generation, 0);
            let padded_values = PrimitiveArray::from_iter(vals).into_array();
            let codes = dict.codes().clone();
            Ok(Encoded::new(
                vec![Child::new(self, 1, codes).with_compressor(Arc::clone(&self.child_comp))],
                vec![Child::new(self, 0, padded_values)],
                |children, _| {
                    let [values] = children.kept()?;
                    let [codes] = children.compressed()?;
                    Ok(DictArray::try_new(codes, values)?.into_array())
                },
            )
            .with_state(generation + 1))
        }
    }

    let root_child_calls = Arc::new(AtomicUsize::new(0));
    let compressor = CascadingCompressor::new([FieldTrackingScheme {
        child_comp: Arc::new(CountingChildCompressor(Arc::clone(&root_child_calls))),
    }]);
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
    assert_eq!(s0.unmasked_field(0).as_::<Dict>().values().len(), 8);
    assert_eq!(s0.unmasked_field(1).as_::<Dict>().values().len(), 16);

    // On chunk 1 each field advances its OWN generation independently (gen 0 -> gen 1),
    // never bumping the sibling's counter.
    let out1 = compressor.compress(&chunk0, &mut ctx)?;
    let s1 = out1.as_::<Struct>();
    assert_eq!(s1.unmasked_field(0).as_::<Dict>().values().len(), 9);
    assert_eq!(s1.unmasked_field(1).as_::<Dict>().values().len(), 17);

    // The template child compressor's counter was never touched because each field forked its own.
    assert_eq!(root_child_calls.load(Ordering::Relaxed), 0);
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
fn write_scoped_global_state_shared_across_columns_and_isolated_across_writes() -> VortexResult<()>
{
    let scheme = Arc::new(ConfigurableDictScheme::new("test.write_global", 10.0, 0));
    let template = CascadingCompressor::empty().with_scheme(Arc::clone(&scheme));
    let mut ctx = SESSION.create_execution_ctx();

    // Write 1: two columns forked from the same write share global state while keeping
    // independent per-column node state.
    let write1 = template.fork_fresh();
    let col_a = write1.fork_column();
    let col_b = write1.fork_column();

    col_a.compress(&low_cardinality(0, 8), &mut ctx)?;
    assert_eq!(
        col_a
            .root
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );
    assert!(col_b.root.scheme_state(scheme.id()).is_none());
    assert_eq!(
        write1
            .shared
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );

    // Column B starts with its own per-column state (0 -> 1), while advancing the shared
    // write-scoped global state (1 -> 2).
    col_b.compress(&low_cardinality(100, 8), &mut ctx)?;
    assert_eq!(
        col_b
            .root
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );
    assert_eq!(
        write1
            .shared
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(2)
    );

    // Write 2: a fresh write starts with completely empty global state and template is untouched.
    let write2 = template.fork_fresh();
    assert!(template.shared.scheme_state(scheme.id()).is_none());
    assert!(write2.shared.scheme_state(scheme.id()).is_none());
    write2
        .fork_column()
        .compress(&low_cardinality(200, 8), &mut ctx)?;
    assert_eq!(
        write2
            .shared
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(1)
    );
    assert_eq!(
        write1
            .shared
            .scheme_state(scheme.id())
            .and_then(|s| s.downcast_ref::<usize>().copied()),
        Some(2)
    );
    Ok(())
}

#[test]
fn get_or_init_global_state_shares_concurrent_resource_per_write() -> VortexResult<()> {
    #[derive(Debug, Default)]
    struct SharedBudget(AtomicUsize);

    #[derive(Debug)]
    struct BudgetedScheme {
        saw_none_in_stateless: Arc<AtomicUsize>,
    }

    impl Scheme for BudgetedScheme {
        fn scheme_name(&self) -> &'static str {
            "test.budgeted_global"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            canonical.dtype().is_int()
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
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            if let Some(budget) = ctx.get_or_init_global_state(SharedBudget::default) {
                budget.0.fetch_add(1, Ordering::Relaxed);
            } else {
                self.saw_none_in_stateless.fetch_add(1, Ordering::Relaxed);
            }
            let dict = dict_encode(data.array(), exec_ctx)?;
            let values = dict.values().clone();
            let codes = dict.codes().clone();
            Ok(Encoded::new(
                Vec::new(),
                vec![Child::new(self, 0, values), Child::new(self, 1, codes)],
                |children, _| {
                    let [values, codes] = children.kept()?;
                    Ok(DictArray::try_new(codes, values)?.into_array())
                },
            ))
        }
    }

    let stateless_hits = Arc::new(AtomicUsize::new(0));
    let scheme = Arc::new(BudgetedScheme {
        saw_none_in_stateless: Arc::clone(&stateless_hits),
    });
    let template = CascadingCompressor::empty().with_scheme(Arc::clone(&scheme));
    let mut ctx = SESSION.create_execution_ctx();

    let write1 = template.fork_fresh();
    write1
        .fork_column()
        .compress(&low_cardinality(0, 8), &mut ctx)?;
    write1
        .fork_column()
        .compress(&low_cardinality(100, 8), &mut ctx)?;
    let budget1 = write1
        .shared
        .scheme_state(scheme.id())
        .and_then(|s| s.downcast::<SharedBudget>().ok())
        .expect("shared budget should be initialized for write1");
    assert_eq!(budget1.0.load(Ordering::Relaxed), 2);

    // Separate write gets a fresh SharedBudget.
    let write2 = template.fork_fresh();
    write2
        .fork_column()
        .compress(&low_cardinality(200, 8), &mut ctx)?;
    let budget2 = write2
        .shared
        .scheme_state(scheme.id())
        .and_then(|s| s.downcast::<SharedBudget>().ok())
        .expect("shared budget should be initialized for write2");
    assert_eq!(budget2.0.load(Ordering::Relaxed), 1);
    assert_eq!(budget1.0.load(Ordering::Relaxed), 2);

    // Stateless mode (`plan_reuse = None`) does not attach a write scope.
    let stateless = template.fork_fresh().with_plan_reuse(None);
    stateless.compress(&low_cardinality(300, 8), &mut ctx)?;
    assert_eq!(stateless_hits.load(Ordering::Relaxed), 1);
    assert!(stateless.shared.scheme_state(scheme.id()).is_none());
    Ok(())
}
