// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::LazyLock;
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
use vortex_array::dtype::FieldNames;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::CascadingCompressor;
use crate::FreshSelectionPolicy;
use crate::OrderedPolicy;
use crate::PlanReuseOptions;
use crate::builtins::IntDictScheme;
use crate::compressor::ROOT_SCHEME_ID;
use crate::compressor::plan::NodeRecorder;
use crate::scheme::Child;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::Encoded;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeReusePolicy;
use crate::stats::ArrayAndStats;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Serializes tests that share global atomic counters.
static LOCK: Mutex<()> = Mutex::new(());

/// Counts evaluations of [`CountingCompetitor`].
static COMPETITOR_EVALS: AtomicUsize = AtomicUsize::new(0);

/// Counts fresh evaluations of [`PeriodicSchemeD`].
static PERIODIC_EVALS: AtomicUsize = AtomicUsize::new(0);

/// Returns 4,096 `i64` values with 8 distinct values, starting at `seed`.
fn low_cardinality(seed: i64) -> ArrayRef {
    let values: Buffer<i64> = (0..4096i64).map(|i| seed + (i * 7) % 8).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Builds a `DictArray` padded to `width` values so tests can observe which scheme and state
/// generation produced the encoding without breaking round-trip equality.
fn dict_with_padding(array: &ArrayRef, width: usize) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let encoded = dict_encode(array, &mut ctx)?;
    let values = encoded
        .values()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;
    let mut padded = values.as_slice::<i64>().to_vec();
    let filler = padded.last().copied().unwrap_or_default();
    if padded.len() < width {
        padded.resize(width, filler);
    }
    let values = PrimitiveArray::new(Buffer::from(padded), Validity::NonNullable).into_array();
    Ok(DictArray::try_new(encoded.codes().clone(), values)?.into_array())
}

/// Returns the first value of an `i64` array as a tag (`seed / 8`).
fn tag_of(data: &ArrayAndStats) -> Option<i64> {
    let prim = data.array().as_opt::<vortex_array::arrays::Primitive>()?;
    prim.as_slice::<i64>().first().map(|v| v / 8)
}

/// A scheme that counts ratio evaluations and always skips.
#[derive(Debug)]
struct CountingCompetitor;

impl Scheme for CountingCompetitor {
    fn scheme_name(&self) -> &'static str {
        "test.counting_competitor"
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
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        COMPETITOR_EVALS.fetch_add(1, Ordering::SeqCst);
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn encode(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        unreachable!("never wins")
    }
}

/// Ordered stateful test schemes A, B, C.
///
/// - A refuses tag 1 (returns unchanged input so size check rejects it) and tag 2.
/// - B refuses tag 2.
/// - C handles every tag.
///
/// Each scheme increments its own `usize` generation state whenever it wins.
#[derive(Debug)]
enum OrderedScheme {
    A,
    B,
    C,
}

impl Scheme for OrderedScheme {
    fn scheme_name(&self) -> &'static str {
        match self {
            Self::A => "test.ordered.a",
            Self::B => "test.ordered.b",
            Self::C => "test.ordered.c",
        }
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
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(2.0))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let tag = tag_of(data).unwrap_or_default();
        let reject = match self {
            Self::A => tag == 1 || tag == 2,
            Self::B => tag == 2,
            Self::C => false,
        };
        if reject {
            return Ok(Encoded::leaf(data.array().clone()));
        }

        let generation = ctx.previous_state::<usize>().copied().unwrap_or_default();
        let base_width = match self {
            Self::A => 10,
            Self::B => 30,
            Self::C => 50,
        };
        let dict = dict_with_padding(data.array(), base_width + generation)?;
        let dict = dict.as_::<Dict>();
        Ok(Encoded::new(
            vec![],
            vec![
                Child::new(self, 0, dict.values().clone()),
                Child::new(self, 1, dict.codes().clone()),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        )
        .with_state(generation + 1))
    }
}

/// An expensive scheme D that declares `evaluate_every: Some(60)`.
#[derive(Debug)]
struct PeriodicSchemeD;

impl Scheme for PeriodicSchemeD {
    fn scheme_name(&self) -> &'static str {
        "test.periodic.d"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn reuse_policy(&self) -> SchemeReusePolicy {
        let mut policy = SchemeReusePolicy::default();
        policy.evaluate_every = NonZeroU64::new(60);
        policy
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if !ctx.is_replay() {
            PERIODIC_EVALS.fetch_add(1, Ordering::SeqCst);
        }
        // Only beat the baseline scheme when tag == 9 (simulated data shift at chunk 60).
        if tag_of(data) == Some(9) {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(100.0))
        } else {
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        }
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let generation = ctx.previous_state::<usize>().copied().unwrap_or_default();
        // Compact 8-entry dict (strictly smaller than baseline's padded 64-entry dict).
        let dict = dict_with_padding(data.array(), 8 + generation)?;
        let dict = dict.as_::<Dict>();
        Ok(Encoded::new(
            vec![],
            vec![
                Child::new(self, 0, dict.values().clone()),
                Child::new(self, 1, dict.codes().clone()),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        )
        .with_state(generation + 1))
    }
}

/// A baseline scheme that produces a padded 64-entry dict so [`PeriodicSchemeD`] beats it on size.
#[derive(Debug)]
struct PaddedBaseline;

impl Scheme for PaddedBaseline {
    fn scheme_name(&self) -> &'static str {
        "test.padded_baseline"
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
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(2.0))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let dict = dict_with_padding(data.array(), 64)?;
        let dict = dict.as_::<Dict>();
        Ok(Encoded::new(
            vec![],
            vec![
                Child::new(self, 0, dict.values().clone()),
                Child::new(self, 1, dict.codes().clone()),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        ))
    }
}

/// A parent scheme that chooses an [`OrderedPolicy`] for child 0 (`values`), while leaving child 1
/// (`codes`) on the compressor's default policy.
#[derive(Debug)]
struct ParentWithChildPolicy;

impl Scheme for ParentWithChildPolicy {
    fn scheme_name(&self) -> &'static str {
        "test.parent_with_child_policy"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn num_children(&self) -> usize {
        2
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
        _ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        // Leave enough repeated values for the child scheme to shrink the dictionary.
        let dict = dict_with_padding(data.array(), 128)?;
        let dict = dict.as_::<Dict>();
        let child_policy = Arc::new(OrderedPolicy::new([OrderedScheme::A.id()]));
        Ok(Encoded::new(
            vec![Child::new(self, 0, dict.values().clone()).with_selection_policy(child_policy)],
            vec![Child::new(self, 1, dict.codes().clone())],
            |children, _| {
                let [values] = children.compressed()?;
                let [codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        ))
    }
}

#[test]
fn plan_reuse_options_validates_eagerly() {
    for invalid in [-0.01, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            SchemeReusePolicy::default()
                .with_max_ratio_deviation(invalid)
                .is_err()
        );
        assert!(
            PlanReuseOptions::default()
                .with_max_ratio_deviation(invalid)
                .is_err()
        );
    }
    let valid = PlanReuseOptions::default()
        .with_max_ratio_deviation(0.25)
        .unwrap()
        .with_challenge_after(None);
    assert_eq!(valid.max_ratio_deviation(), 0.25);
    assert_eq!(valid.challenge_after(), None);
}

#[test]
fn only_explicit_opt_out_disables_child_state() {
    let compressor = CascadingCompressor::new(vec![&IntDictScheme]).with_plan_reuse(None);
    assert!(compressor.stateful().is_none());

    let compressor = CascadingCompressor::new(vec![&IntDictScheme])
        .with_selection_policy(Arc::new(FreshSelectionPolicy));
    assert!(compressor.stateful().is_some());
}

#[test]
fn ordered_policy_tries_a_b_c_in_order_with_independent_scheme_state() -> VortexResult<()> {
    let _lock = LOCK.lock();
    COMPETITOR_EVALS.store(0, Ordering::SeqCst);

    let policy = Arc::new(OrderedPolicy::new([
        OrderedScheme::A.id(),
        OrderedScheme::B.id(),
        OrderedScheme::C.id(),
    ]));
    let compressor = CascadingCompressor::new(vec![
        &OrderedScheme::A,
        &OrderedScheme::B,
        &OrderedScheme::C,
        &CountingCompetitor,
    ])
    .with_selection_policy(policy);
    let mut stateful = compressor.stateful().expect("OrderedPolicy is stateful");
    let mut ctx = SESSION.create_execution_ctx();

    // Tag sequence exercises A -> B -> C -> A (resumes A's state!) -> B (resumes B's state!).
    let expected = [
        (0, 10), // A, gen 0 -> stores 1
        (1, 30), // A rejects, B wins, gen 0 -> stores 1
        (2, 50), // A & B reject, C wins, gen 0 -> stores 1
        (0, 11), // A is STILL tried first and resumes gen 1 -> stores 2
        (1, 31), // A rejects, B resumes gen 1 -> stores 2
    ];
    for (tag, expected_width) in expected {
        let input = low_cardinality(tag * 8);
        let output = stateful.compress(&input, &mut ctx)?;
        assert_arrays_eq!(output, input, &mut ctx);
        assert_eq!(output.as_::<Dict>().values().len(), expected_width);
    }

    // CountingCompetitor was never estimated because OrderedPolicy never falls back to estimation.
    assert_eq!(COMPETITOR_EVALS.load(Ordering::SeqCst), 0);
    Ok(())
}

#[test]
fn periodic_scheme_is_only_evaluated_every_60_chunks() -> VortexResult<()> {
    let _lock = LOCK.lock();
    PERIODIC_EVALS.store(0, Ordering::SeqCst);

    let options = PlanReuseOptions::default().with_challenge_after(None);
    let compressor = CascadingCompressor::new(vec![&PaddedBaseline, &PeriodicSchemeD])
        .with_plan_reuse(Some(options));
    let mut stateful = compressor.stateful().expect("PlanReusePolicy is stateful");
    let mut ctx = SESSION.create_execution_ctx();

    // Chunk 0: PeriodicSchemeD is evaluated (0 % 60 == 0), skips tag 0, PaddedBaseline wins.
    let out0 = stateful.compress(&low_cardinality(0), &mut ctx)?;
    assert_eq!(out0.as_::<Dict>().values().len(), 64);
    assert_eq!(PERIODIC_EVALS.load(Ordering::SeqCst), 1);

    // Chunks 1..59: even if data shifts to tag 9, PeriodicSchemeD is not evaluated until chunk 60.
    for _ in 1..60 {
        let out = stateful.compress(&low_cardinality(9 * 8), &mut ctx)?;
        assert_eq!(out.as_::<Dict>().values().len(), 64);
    }
    assert_eq!(PERIODIC_EVALS.load(Ordering::SeqCst), 1);

    // Chunk 60: 60 % 60 == 0 -> PeriodicSchemeD is evaluated, wins, and saves generation 1.
    let out60 = stateful.compress(&low_cardinality(9 * 8), &mut ctx)?;
    assert_eq!(out60.as_::<Dict>().values().len(), 8);
    assert_eq!(PERIODIC_EVALS.load(Ordering::SeqCst), 2);

    // Chunk 61: PeriodicSchemeD is now the active winner and replays with its saved state (gen 1)
    // without triggering a fresh evaluation.
    let out61 = stateful.compress(&low_cardinality(9 * 8), &mut ctx)?;
    assert_eq!(out61.as_::<Dict>().values().len(), 9);
    assert_eq!(PERIODIC_EVALS.load(Ordering::SeqCst), 2);

    Ok(())
}

#[test]
fn parent_scheme_can_choose_selection_policy_for_its_child() -> VortexResult<()> {
    let _lock = LOCK.lock();
    COMPETITOR_EVALS.store(0, Ordering::SeqCst);

    // Use a large low-cardinality primitive array so `ParentWithChildPolicy`'s dict values child
    // is compressed using `OrderedPolicy([OrderedScheme::A])` instead of estimating competitors.
    let compressor = CascadingCompressor::new(vec![
        &ParentWithChildPolicy,
        &OrderedScheme::A,
        &CountingCompetitor,
    ])
    .with_plan_reuse(None);
    let mut ctx = SESSION.create_execution_ctx();

    let values: Buffer<i64> = (0..4096i64).map(|i| (i * 7) % 16).collect();
    let input = PrimitiveArray::new(values, Validity::NonNullable).into_array();
    let compressed = compressor.compress(&input, &mut ctx)?;
    assert_arrays_eq!(compressed, input, &mut ctx);

    // Root evaluated CountingCompetitor once, while child 0 (`values`) used `OrderedPolicy([A])`
    // and never evaluated CountingCompetitor.
    assert_eq!(COMPETITOR_EVALS.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn snapshot_commit_validates_order_freshness_and_owner() -> VortexResult<()> {
    let compressor = CascadingCompressor::new(vec![&IntDictScheme]);
    let mut stateful = compressor.stateful().expect("PlanReusePolicy is stateful");
    let mut other = compressor.stateful().expect("PlanReusePolicy is stateful");
    let mut ctx = SESSION.create_execution_ctx();
    let input = PrimitiveArray::from_iter((0..1024i64).map(|i| i % 8)).into_array();

    let snap0 = stateful.snapshot();
    assert_eq!(snap0.max_chunks().get(), 1);
    let (_, u0) = snap0.compress(0, &input, &mut ctx)?;
    let (_, u1) = snap0.compress(1, &input, &mut ctx)?;

    // Out-of-order updates are rejected without advancing `stateful`.
    assert!(stateful.commit([u1]).is_err());
    assert_eq!(stateful.history().chunks_committed(), 0);

    // Committing a valid contiguous prefix succeeds.
    stateful.commit([u0])?;
    assert_eq!(stateful.history().chunks_committed(), 1);

    // Stale snapshot updates are rejected.
    let (_, stale) = snap0.compress(0, &input, &mut ctx)?;
    assert!(stateful.commit([stale]).is_err());
    assert_eq!(stateful.history().chunks_committed(), 1);

    // Updates from a different compressor are rejected.
    let (_, foreign) = other.snapshot().compress(0, &input, &mut ctx)?;
    assert!(stateful.commit([foreign]).is_err());
    assert_eq!(stateful.history().chunks_committed(), 1);
    other.commit([])?;
    Ok(())
}

#[test]
fn fresh_parent_can_reuse_child_state() -> VortexResult<()> {
    let compressor = CascadingCompressor::new(vec![&ParentWithChildPolicy, &OrderedScheme::A])
        .with_selection_policy(Arc::new(FreshSelectionPolicy));
    let mut stateful = compressor.stateful().expect("child state enabled");
    let mut ctx = SESSION.create_execution_ctx();
    let input = low_cardinality(0);

    for width in [10, 11] {
        let out = stateful.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        let parent = out.as_::<Dict>();
        let child = parent.values().as_::<Dict>();
        assert_eq!(child.values().len(), width);
    }
    Ok(())
}

#[test]
fn uncommitted_or_invalid_snapshot_leaves_state_unchanged() -> VortexResult<()> {
    let compressor = CascadingCompressor::new(vec![&OrderedScheme::A])
        .with_selection_policy(Arc::new(OrderedPolicy::new([OrderedScheme::A.id()])));
    let mut stateful = compressor.stateful().expect("stateful");
    let mut ctx = SESSION.create_execution_ctx();
    let input = low_cardinality(0);
    assert_eq!(stateful.snapshot().max_chunks().get(), 1);
    stateful.compress(&input, &mut ctx)?;

    let snapshot = stateful.snapshot();
    let (_, u0) = snapshot.compress(0, &input, &mut ctx)?;
    let (_, u2) = snapshot.compress(2, &input, &mut ctx)?;
    assert!(stateful.commit([u0, u2]).is_err());
    assert_eq!(stateful.history().chunks_committed(), 1);
    let next = stateful.compress(&input, &mut ctx)?;
    assert_eq!(next.as_::<Dict>().values().len(), 11);
    Ok(())
}

#[test]
fn structural_roots_keep_parallel_snapshots_after_child_challenges() -> VortexResult<()> {
    let options = PlanReuseOptions::default().with_challenge_after(Some(1));
    let compressor = CascadingCompressor::new(vec![&PaddedBaseline]).with_plan_reuse(Some(options));
    let mut stateful = compressor.stateful().expect("stateful");
    let mut ctx = SESSION.create_execution_ctx();
    let input = StructArray::try_new(
        FieldNames::from(["x"]),
        vec![low_cardinality(0)],
        4096,
        Validity::NonNullable,
    )?
    .into_array();

    for _ in 0..4 {
        let out = stateful.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        assert!(stateful.snapshot().max_chunks().get() > 1);
    }
    Ok(())
}

#[test]
fn parallel_snapshot_is_deterministic_across_completion_orders() -> VortexResult<()> {
    let policy = Arc::new(OrderedPolicy::new([
        OrderedScheme::A.id(),
        OrderedScheme::B.id(),
    ]));
    let compressor = CascadingCompressor::new(vec![&OrderedScheme::A, &OrderedScheme::B])
        .with_selection_policy(policy);

    let make_struct = |x: i64, y: ArrayRef| -> VortexResult<ArrayRef> {
        Ok(StructArray::try_new(
            FieldNames::from(["x", "y"]),
            vec![low_cardinality(x * 8), y],
            4096,
            Validity::NonNullable,
        )?
        .into_array())
    };

    for order in [[0usize, 1], [1, 0]] {
        let mut stateful = compressor.stateful().expect("stateful");
        let mut ctx = SESSION.create_execution_ctx();

        // Warm up chunk 0 so both fields establish state (gen 0 -> stores 1).
        stateful.compress(&make_struct(0, low_cardinality(0))?, &mut ctx)?;
        assert!(stateful.has_plan());

        // Compress 2 chunks against the same snapshot in opposite completion orders.
        // Chunk 0 replans x to B and bypasses selection for constant y.
        // Chunk 1 replays A for both. Only its y update is still current.
        let snapshot = stateful.snapshot();
        let constant = PrimitiveArray::new(Buffer::from(vec![5i64; 4096]), Validity::NonNullable);
        let inputs = [
            make_struct(1, constant.into_array())?,
            make_struct(0, low_cardinality(0))?,
        ];
        let mut updates = [None, None];
        for i in order {
            let (out, update) = snapshot.compress(i, &inputs[i], &mut ctx)?;
            assert_arrays_eq!(out, inputs[i], &mut ctx);
            updates[i] = Some(update);
        }
        stateful.commit(updates.into_iter().map(Option::unwrap))?;

        let after = stateful.compress(&make_struct(0, low_cardinality(0))?, &mut ctx)?;
        let s = after.as_::<Struct>();
        // A resumes generation 1 on x and advances to generation 2 on y.
        assert_eq!(s.unmasked_field(0).as_::<Dict>().values().len(), 11);
        assert_eq!(s.unmasked_field(1).as_::<Dict>().values().len(), 12);
    }
    Ok(())
}

#[test]
fn later_field_replacements_survive_earlier_replans() -> VortexResult<()> {
    let policy = Arc::new(OrderedPolicy::new([
        OrderedScheme::A.id(),
        OrderedScheme::B.id(),
        OrderedScheme::C.id(),
    ]));
    let compressor = CascadingCompressor::new(vec![
        &OrderedScheme::A,
        &OrderedScheme::B,
        &OrderedScheme::C,
    ])
    .with_selection_policy(policy);
    let mut stateful = compressor.stateful().expect("stateful");
    let mut ctx = SESSION.create_execution_ctx();
    let input = |tag: i64| {
        StructArray::try_new(
            FieldNames::from(["x"]),
            vec![low_cardinality(tag * 8)],
            4096,
            Validity::NonNullable,
        )
        .map(IntoArray::into_array)
    };
    stateful.compress(&input(0)?, &mut ctx)?;
    let snapshot = stateful.snapshot();
    // All chunks see A. The last B is a new selection, while the final A is a stale replay.
    let mut updates = Vec::new();
    for (offset, tag) in [1, 2, 1, 0].into_iter().enumerate() {
        let (_, update) = snapshot.compress(offset, &input(tag)?, &mut ctx)?;
        updates.push(update);
    }
    stateful.commit(updates)?;

    let root = NodeRecorder::new_root(stateful.plan.clone(), 0);
    let field = root.child(ROOT_SCHEME_ID, 0);
    let history = field.history(stateful.history().chunks_committed());
    assert_eq!(history.last_winner(), Some(OrderedScheme::B.id()));
    Ok(())
}
