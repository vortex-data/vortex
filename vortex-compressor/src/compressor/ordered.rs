// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fixed-order stateful compressor that tries schemes in sequence without ranking candidates by ratio.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use vortex_array::ArrayRef;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use super::CascadingCompressor;
use super::Compressor;
use super::SharedState;
use super::exact_uncompressed_size;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::EstimateVerdict;
use crate::scheme::IntoScheme;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::scheme::SchemeState;
use crate::stats::ArrayAndStats;

/// A stateful [`Compressor`] that tries a fixed list of schemes in exact order, stopping at the
/// first scheme that does not skip and shrinks the array.
///
/// Each candidate can skip via its immediate estimate. The compressor ignores ratios
/// and never runs deferred estimators. Encoding errors propagate to the caller.
/// Schemes receive `is_replay() == true` together with any previously committed per-instance
/// state via [`CompressorContext::state`].
///
/// Attach a fallback compressor via [`Self::with_fallback`] to handle chunks that none of the
/// ordered schemes compress, or attach an `OrderedCompressor` to a parent scheme's
/// [`Child::with_compressor`](crate::scheme::Child::with_compressor) to control a specific child.
#[derive(Debug)]
pub struct OrderedCompressor {
    /// Schemes tried in priority order.
    schemes: Vec<Arc<dyn Scheme>>,
    /// Helper cascading compressor used for child encoding and validity resolution.
    child_compressor: CascadingCompressor,
    /// Optional fallback compressor invoked when no scheme in `schemes` shrinks the array.
    fallback: Option<Arc<dyn Compressor>>,
    /// Number of chunks compressed by this instance.
    chunks_seen: AtomicU64,
    /// Write-scoped global scheme state shared across columns forked from the same write.
    shared: Arc<SharedState>,
    /// Per-scheme state committed by winning encodes on this compressor instance.
    scheme_states: RwLock<FxHashMap<SchemeId, SchemeState>>,
}

impl OrderedCompressor {
    /// Creates an empty ordered compressor. Add schemes in priority order with
    /// [`Self::with_scheme`] or [`Self::with_schemes`].
    pub fn empty() -> Self {
        Self::new(std::iter::empty::<Arc<dyn Scheme>>())
    }

    /// Creates an ordered compressor that tries `schemes` in order and returns the array unchanged
    /// if none shrink it.
    pub fn new(schemes: impl IntoIterator<Item = impl IntoScheme>) -> Self {
        let schemes: Vec<Arc<dyn Scheme>> =
            schemes.into_iter().map(IntoScheme::into_scheme).collect();
        let shared = SharedState::new();
        Self {
            schemes,
            child_compressor: CascadingCompressor::empty().fork_with_shared(Arc::clone(&shared)),
            fallback: None,
            chunks_seen: AtomicU64::new(0),
            shared,
            scheme_states: RwLock::new(FxHashMap::default()),
        }
    }

    /// Appends a scheme to the end of the priority list.
    pub fn with_scheme(mut self, scheme: impl IntoScheme) -> Self {
        self.schemes.push(scheme.into_scheme());
        self
    }

    /// Appends multiple schemes to the end of the priority list.
    pub fn with_schemes(mut self, schemes: impl IntoIterator<Item = impl IntoScheme>) -> Self {
        for scheme in schemes {
            self = self.with_scheme(scheme);
        }
        self
    }

    /// Sets a fallback [`Compressor`] used when none of the ordered schemes shrink the array.
    pub fn with_fallback(mut self, fallback: Arc<dyn Compressor>) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Creates an independent column `OrderedCompressor` sharing this instance's write-scoped
    /// global state while starting with fresh per-column state and a forked fallback compressor.
    pub fn fork_column(&self) -> Self {
        let schemes = self.schemes.clone();
        let shared = Arc::clone(&self.shared);
        let child_compressor = self.child_compressor.fork_with_shared(Arc::clone(&shared));
        let fallback = self
            .fallback
            .as_ref()
            .map(|fb| fb.fork().unwrap_or_else(|| Arc::clone(fb)));
        Self {
            schemes,
            child_compressor,
            fallback,
            chunks_seen: AtomicU64::new(0),
            shared,
            scheme_states: RwLock::new(FxHashMap::default()),
        }
    }

    /// Creates a fresh `OrderedCompressor` for a new independent write with empty write-scoped
    /// global state, empty per-column state, and a write-forked fallback compressor.
    pub fn fork_fresh(&self) -> Self {
        let schemes = self.schemes.clone();
        let shared = SharedState::new();
        let child_compressor = self.child_compressor.fork_with_shared(Arc::clone(&shared));
        let fallback = self.fallback.as_ref().map(|fb| {
            fb.fork_write()
                .or_else(|| fb.fork())
                .unwrap_or_else(|| Arc::clone(fb))
        });
        Self {
            schemes,
            child_compressor,
            fallback,
            chunks_seen: AtomicU64::new(0),
            shared,
            scheme_states: RwLock::new(FxHashMap::default()),
        }
    }

    /// Returns the committed per-instance state for `id`, if any.
    fn scheme_state(&self, id: SchemeId) -> Option<SchemeState> {
        self.scheme_states.read().get(&id).cloned()
    }

    /// Commits updated per-instance state for `id`.
    fn set_scheme_state(&self, id: SchemeId, state: SchemeState) {
        self.scheme_states.write().insert(id, state);
    }
}

impl Compressor for OrderedCompressor {
    fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        if array.is_empty() {
            return Ok(array.clone());
        }

        let chunk_index = self.chunks_seen.fetch_add(1, Ordering::Relaxed);
        let before_nbytes = exact_uncompressed_size(array, ctx)?;
        let canonical = array.clone().execute::<CanonicalValidity>(ctx)?.0;
        let compact = canonical.compact(ctx)?;
        let compact_array: ArrayRef = compact.clone().into();

        for scheme in &self.schemes {
            if !scheme.matches(&compact) {
                continue;
            }
            let opts = scheme.stats_options();
            let data = ArrayAndStats::new(compact_array.clone(), opts);
            let attempt_ctx = CompressorContext::new()
                .with_merged_stats_options(opts)
                .with_replay(true)
                .with_chunk_index(chunk_index)
                .with_shared(Arc::clone(&self.shared))
                .with_scheme_states(
                    scheme.id(),
                    self.scheme_state(scheme.id()),
                    self.shared.scheme_state(scheme.id()),
                );

            if matches!(
                scheme.expected_compression_ratio(&data, attempt_ctx.clone(), ctx),
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            ) {
                continue;
            }

            let (compressed, next_state) = self
                .child_compressor
                .compress_with_scheme_state(scheme.as_ref(), &data, &attempt_ctx, ctx)
                .map_err(|err| {
                    err.with_context(format!("Ordered compression with {}", scheme.id()))
                })?;
            if compressed.nbytes() < before_nbytes {
                if let Some(node_state) = next_state.node {
                    self.set_scheme_state(scheme.id(), node_state);
                }
                if let Some(global_state) = next_state.global {
                    self.shared.set_scheme_state(scheme.id(), global_state);
                }
                return Ok(compressed);
            }
        }

        if let Some(fallback) = &self.fallback {
            return fallback.compress(array, ctx);
        }
        Ok(compact_array)
    }

    fn fork(&self) -> Option<Arc<dyn Compressor>> {
        Some(Arc::new(self.fork_column()))
    }

    fn fork_write(&self) -> Option<Arc<dyn Compressor>> {
        Some(Arc::new(self.fork_fresh()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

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
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::dict::dict_encode;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::CascadingCompressor;
    use crate::Compressor;
    use crate::OrderedCompressor;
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

    #[derive(Debug)]
    struct StatefulCountingScheme {
        name: &'static str,
        target_tag: i64,
        base_width: usize,
    }

    impl StatefulCountingScheme {
        fn new(name: &'static str, target_tag: i64, base_width: usize) -> Self {
            Self {
                name,
                target_tag,
                base_width,
            }
        }
    }

    impl Scheme for StatefulCountingScheme {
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
            data: &ArrayAndStats,
            _ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            let first = data
                .array()
                .execute_scalar(0, exec_ctx)
                .ok()
                .and_then(|s| s.as_primitive().as_::<i64>());
            if first == Some(self.target_tag * 8) {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(4.0))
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
            let dict = dict_encode(data.array(), exec_ctx)?;
            let generation = ctx.state::<usize>().copied().unwrap_or(0);
            let width = self.base_width + generation;
            let mut vals: Vec<i64> = (0..8).map(|i| self.target_tag * 8 + i).collect();
            vals.resize(width, 0);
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
            .with_state(generation + 1))
        }
    }

    #[derive(Debug)]
    struct ParentWithChildCompressor {
        child_compressor: Arc<dyn Compressor>,
    }

    impl Scheme for ParentWithChildCompressor {
        fn scheme_name(&self) -> &'static str {
            "test.parent_with_child_compressor"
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
            Ok(Encoded::new(
                vec![
                    Child::new(self, 0, dict.values().clone())
                        .with_compressor(Arc::clone(&self.child_compressor)),
                ],
                vec![Child::new(self, 1, dict.codes().clone())],
                |children, _| {
                    let [values] = children.compressed()?;
                    let [codes] = children.kept()?;
                    Ok(DictArray::try_new(codes, values)?.into_array())
                },
            ))
        }
    }

    fn low_cardinality(offset: i64) -> ArrayRef {
        let values: Buffer<i64> = (0..4096i64).map(|i| offset + (i % 8)).collect();
        PrimitiveArray::new(values, Validity::NonNullable).into_array()
    }

    #[test]
    fn plan_reuse_options_validates_deviation() {
        for invalid in [-0.01, 1.0, 1.5, f64::NAN, f64::INFINITY] {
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
    fn ordered_compressor_tries_in_order_and_forks_state_independently() -> VortexResult<()> {
        let ordered = OrderedCompressor::new([
            StatefulCountingScheme::new("test.a", 0, 10),
            StatefulCountingScheme::new("test.b", 1, 30),
            StatefulCountingScheme::new("test.c", 2, 50),
        ]);
        let forked = ordered.fork_fresh();
        let mut ctx = SESSION.create_execution_ctx();

        for (tag, expected_width) in [(0, 10), (1, 30), (2, 50), (0, 11), (1, 31)] {
            let input = low_cardinality(tag * 8);
            let out = ordered.compress(&input, &mut ctx)?;
            assert_arrays_eq!(out, input, &mut ctx);
            assert_eq!(out.as_::<Dict>().values().len(), expected_width);
        }

        // Forked compressor starts with fresh scheme state (gen 0 -> width 10).
        let input = low_cardinality(0);
        let out = forked.compress(&input, &mut ctx)?;
        assert_eq!(out.as_::<Dict>().values().len(), 10);
        Ok(())
    }

    #[test]
    fn parent_scheme_can_override_child_compressor() -> VortexResult<()> {
        let child_calls = Arc::new(AtomicUsize::new(0));
        #[derive(Debug)]
        struct RecordingCompressor(Arc<AtomicUsize>);
        impl Compressor for RecordingCompressor {
            fn compress(
                &self,
                array: &ArrayRef,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(array.clone())
            }
        }

        let compressor = CascadingCompressor::new([ParentWithChildCompressor {
            child_compressor: Arc::new(RecordingCompressor(Arc::clone(&child_calls))),
        }]);
        let mut ctx = SESSION.create_execution_ctx();
        let input = low_cardinality(0);
        let out = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(out, input, &mut ctx);
        assert_eq!(child_calls.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[test]
    fn ordered_compressor_reports_child_errors() {
        #[derive(Debug)]
        struct FailingChild;
        impl Compressor for FailingChild {
            fn compress(&self, _: &ArrayRef, _: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
                Err(vortex_error::vortex_err!("child failed"))
            }
        }
        let compressor = OrderedCompressor::new([ParentWithChildCompressor {
            child_compressor: Arc::new(FailingChild),
        }]);
        let error = compressor
            .compress(&low_cardinality(0), &mut SESSION.create_execution_ctx())
            .expect_err("child error must reach the caller")
            .to_string();
        assert!(
            error.contains("test.parent_with_child_compressor"),
            "{error}"
        );
        assert!(error.contains("child failed"), "{error}");
    }

    #[test]
    fn ordered_compressor_skips_deferred_estimator_callbacks() -> VortexResult<()> {
        #[derive(Debug)]
        struct PanicOnDeferredScheme;

        impl Scheme for PanicOnDeferredScheme {
            fn scheme_name(&self) -> &'static str {
                "test.panic_on_deferred"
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
                CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
                    |_, _, _, _, _| panic!("deferred estimator must not run in OrderedCompressor"),
                )))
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

        let ordered = OrderedCompressor::new([PanicOnDeferredScheme]);
        let mut ctx = SESSION.create_execution_ctx();
        let input = low_cardinality(0);
        let out = ordered.compress(&input, &mut ctx)?;
        assert!(out.is::<Dict>());
        assert_arrays_eq!(out, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn sampled_losing_parent_does_not_mutate_child_compressor() -> VortexResult<()> {
        #[derive(Debug)]
        struct SampledLosingParent {
            child_compressor: Arc<dyn Compressor>,
        }

        impl Scheme for SampledLosingParent {
            fn scheme_name(&self) -> &'static str {
                "test.sampled_losing_parent"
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
                CompressionEstimate::Deferred(DeferredEstimate::Sample)
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                _ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let dict = dict_encode(data.array(), exec_ctx)?;
                let values = dict.values().clone();
                let codes = dict.codes().clone();
                Ok(Encoded::new(
                    vec![
                        Child::new(self, 1, codes)
                            .with_compressor(Arc::clone(&self.child_compressor)),
                    ],
                    vec![Child::new(self, 0, values)],
                    |children, _| {
                        let [values] = children.kept()?;
                        let [codes] = children.compressed()?;
                        Ok(DictArray::try_new(codes, values)?.into_array())
                    },
                ))
            }
        }

        #[derive(Debug)]
        struct AlwaysBeatsParent;

        impl Scheme for AlwaysBeatsParent {
            fn scheme_name(&self) -> &'static str {
                "test.always_beats_parent"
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
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(1_000_000.0))
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                _ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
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

        let child_compressor = Arc::new(OrderedCompressor::new([StatefulCountingScheme::new(
            "test.child_state",
            0,
            10,
        )]));
        let compressor = CascadingCompressor::empty()
            .with_scheme(SampledLosingParent {
                child_compressor: Arc::clone(&child_compressor) as Arc<dyn Compressor>,
            })
            .with_scheme(AlwaysBeatsParent);

        let mut ctx = SESSION.create_execution_ctx();
        // Exercise both subsampled (> 1024 rows) and whole-input (<= 1024 rows) estimation.
        for len in [4096i64, 512] {
            let values: Buffer<i64> = (0..len).map(|i| i % 8).collect();
            let input = PrimitiveArray::new(values, Validity::NonNullable).into_array();
            let out = compressor.compress(&input, &mut ctx)?;
            assert_arrays_eq!(out, input, &mut ctx);
        }
        // Sampled parent lost on both inputs, so its stateful child compressor must remain untouched.
        assert_eq!(child_compressor.chunks_seen.load(Ordering::Relaxed), 0);
        assert!(child_compressor.scheme_states.read().is_empty());
        Ok(())
    }

    #[test]
    fn ordered_compressor_shares_write_global_state_across_columns() -> VortexResult<()> {
        #[derive(Debug)]
        struct DualStateScheme;

        impl Scheme for DualStateScheme {
            fn scheme_name(&self) -> &'static str {
                "test.ordered_dual_state"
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
                let col_gen = ctx.state::<usize>().copied().unwrap_or(0);
                let global_gen = ctx.global_state::<usize>().copied().unwrap_or(0);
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
                )
                .with_state(col_gen + 1)
                .with_global_state(global_gen + 1))
            }
        }

        let template = OrderedCompressor::new([DualStateScheme]);
        let mut ctx = SESSION.create_execution_ctx();
        let write1 = template.fork_fresh();
        let col_a = write1.fork_column();
        let col_b = write1.fork_column();

        col_a.compress(&low_cardinality(0), &mut ctx)?;
        col_b.compress(&low_cardinality(100), &mut ctx)?;
        assert_eq!(
            col_a
                .scheme_state(DualStateScheme.id())
                .and_then(|s| s.downcast_ref::<usize>().copied()),
            Some(1)
        );
        assert_eq!(
            col_b
                .scheme_state(DualStateScheme.id())
                .and_then(|s| s.downcast_ref::<usize>().copied()),
            Some(1)
        );
        assert_eq!(
            write1
                .shared
                .scheme_state(DualStateScheme.id())
                .and_then(|s| s.downcast_ref::<usize>().copied()),
            Some(2)
        );

        let write2 = template.fork_fresh();
        assert!(write2.shared.scheme_state(DualStateScheme.id()).is_none());
        Ok(())
    }
}
