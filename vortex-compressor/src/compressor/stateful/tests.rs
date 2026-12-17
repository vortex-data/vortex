// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::dict::dict_encode;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::CascadingCompressor;
use crate::FreshSelectionPolicy;
use crate::OrderedPolicy;
use crate::PlanReuseOptions;
use crate::builtins::IntDictScheme;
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

/// Serializes tests that share [`COMPETITOR_EVALS`].
static LOCK: Mutex<()> = Mutex::new(());

/// Counts evaluations of [`CountingCompetitor`].
static COMPETITOR_EVALS: AtomicUsize = AtomicUsize::new(0);

fn low_cardinality(seed: i64) -> ArrayRef {
    let values: Buffer<i64> = (0..4096i64).map(|i| seed + (i * 7) % 8).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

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

fn tag_of(data: &ArrayAndStats) -> Option<i64> {
    let prim = data.array().as_opt::<Primitive>()?;
    prim.as_slice::<i64>().first().map(|v| v / 8)
}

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
        _ctx: &CompressorContext,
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
        let width = match self {
            Self::A => 10,
            Self::B => 30,
            Self::C => 50,
        };
        let dict = dict_with_padding(data.array(), width)?;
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
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let dict = dict_encode(data.array(), exec_ctx)?;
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
fn ordered_policy_tries_schemes_in_order_without_estimating() -> VortexResult<()> {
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

    for (tag, expected_width) in [(0, 10), (1, 30), (2, 50), (0, 10)] {
        let input = low_cardinality(tag * 8);
        let output = stateful.compress(&input, &mut ctx)?;
        assert_arrays_eq!(output, input, &mut ctx);
        assert_eq!(output.as_::<Dict>().values().len(), expected_width);
    }

    assert_eq!(COMPETITOR_EVALS.load(Ordering::SeqCst), 0);
    Ok(())
}

#[test]
fn parent_scheme_can_choose_selection_policy_for_its_child() -> VortexResult<()> {
    let _lock = LOCK.lock();
    COMPETITOR_EVALS.store(0, Ordering::SeqCst);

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
