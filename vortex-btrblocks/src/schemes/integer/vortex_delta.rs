// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Composable `vortex.delta` integer encoding.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PrimitiveArray;
use vortex_compressor::builtins::BinaryDictScheme;
use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::builtins::FloatDictScheme;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::builtins::StringDictScheme;
use vortex_compressor::sample_aligned_chunks;
use vortex_compressor::scheme::AncestorExclusion;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_delta::Delta as VortexDelta;
use vortex_delta::MAX_STRIPS_PER_BLOCK;
use vortex_delta::STRIP_SIZE;
use vortex_delta::delta_compress;
use vortex_error::VortexResult;

use super::DeltaScheme;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::GenerateStatsOptions;
use crate::Scheme;
use crate::SchemeExt;

/// Default [`VortexDeltaScheme`] instance registered on [`CompressionSession`](crate::CompressionSession).
///
/// `vortex.delta` is in the `unstable` edition, so the session's enabled editions decide whether
/// the compressor may use it.
pub static VORTEX_DELTA_SCHEME: VortexDeltaScheme = VortexDeltaScheme::new(1.25);

/// Composable `vortex.delta` encoding for smooth / near-monotone and polynomial integer series.
///
/// Unlike [`DeltaScheme`] (`fastlanes.delta`), `vortex.delta` partitions each block into contiguous
/// per-lane slices and supports both first-order (`order = 1`) and second-order (`order = 2`)
/// deltas with configurable `strips_per_block` (default `4` for 4,096-row blocks, falling back to
/// `1` for arrays shorter than one block).
///
/// `vortex.delta` is in the `unstable` edition, so the compressor only selects this scheme when
/// `vortex.delta` is registered and permitted by the session's enabled editions.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct VortexDeltaScheme {
    min_ratio: f64,
    strips_per_block: usize,
    max_order: u32,
}

impl VortexDeltaScheme {
    /// Creates a `vortex.delta` scheme requiring `min_ratio` after the delta penalty before it
    /// wins, using 4-strip (4,096-row) blocks and up to order-2 deltas.
    pub const fn new(min_ratio: f64) -> Self {
        Self {
            min_ratio,
            strips_per_block: 4,
            max_order: 2,
        }
    }

    /// Sets the target number of 1,024-element strips per block.
    ///
    /// # Panics
    /// Panics if the count falls outside `1..=MAX_STRIPS_PER_BLOCK`.
    pub const fn with_strips_per_block(mut self, strips_per_block: usize) -> Self {
        assert!(
            strips_per_block >= 1 && strips_per_block <= MAX_STRIPS_PER_BLOCK,
            "unsupported Delta strip count"
        );
        self.strips_per_block = strips_per_block;
        self
    }

    /// Sets the maximum delta order to consider (`1` or `2`).
    pub const fn with_max_order(mut self, max_order: u32) -> Self {
        assert!(max_order == 1 || max_order == 2, "max_order must be 1 or 2");
        self.max_order = max_order;
        self
    }

    /// Returns the `strips_per_block` to use for an array of length `len`.
    ///
    /// Arrays shorter than `self.strips_per_block * STRIP_SIZE` fall back to 1-strip (1,024-row)
    /// blocks to avoid padding overhead.
    fn effective_strips_per_block(&self, len: usize) -> usize {
        if len / STRIP_SIZE >= self.strips_per_block {
            self.strips_per_block
        } else {
            1
        }
    }

    /// Evaluates candidate `(order, strips_per_block)` configurations on an aligned sample and
    /// returns the best-scoring choice, or `None` if none meets `self.min_ratio`.
    fn select_best_params(
        &self,
        data: &ArrayAndStats,
        is_sample: bool,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SelectedParams>> {
        let len = data.array_len();
        let full_width = data.array().dtype().as_ptype().bit_width() as f64;
        let strips_per_block = self.effective_strips_per_block(len);
        let block_size = strips_per_block * STRIP_SIZE;
        let sample_blocks = if strips_per_block == 1 {
            SAMPLE_BLOCKS_SINGLE_STRIP
        } else {
            SAMPLE_BLOCKS_MULTI_STRIP
        };

        let sampled = if is_sample {
            None
        } else {
            sample_aligned_chunks(data.array(), block_size, sample_blocks)
        };
        let primitive = sampled
            .unwrap_or_else(|| data.array().clone())
            .execute::<PrimitiveArray>(exec_ctx)?;

        let mut best: Option<SelectedParams> = None;
        for order in 1..=self.max_order {
            let (_bases, deltas) = delta_compress(&primitive, order, strips_per_block, exec_ctx)?;
            let delta_stats =
                ArrayAndStats::new(deltas.into_array(), GenerateStatsOptions::default());
            let span = delta_stats.integer_stats(exec_ctx).erased().max_minus_min();

            let delta_bits = match span.checked_ilog2() {
                Some(l) => (l + 1) as f64,
                None => 0.0,
            };

            let ratio = penalized_ratio(len, full_width, delta_bits, order, strips_per_block);
            if ratio > self.min_ratio && best.is_none_or(|b| ratio > b.ratio) {
                best = Some(SelectedParams {
                    order,
                    strips_per_block,
                    ratio,
                });
            }
        }

        Ok(best)
    }
}

impl Default for VortexDeltaScheme {
    fn default() -> Self {
        Self::new(1.25)
    }
}

#[derive(Debug, Copy, Clone)]
struct SelectedParams {
    order: u32,
    strips_per_block: usize,
    ratio: f64,
}

/// Multiplicative penalty applied to `vortex.delta`'s estimated compression ratio.
///
/// Matches [`DeltaScheme`]'s delta tax so we only pick delta over FoR/BitPacking when it is
/// meaningfully smaller.
const DELTA_PENALTY: f64 = 0.95;

/// Number of whole 1,024-row blocks sampled when `strips_per_block == 1`.
const SAMPLE_BLOCKS_SINGLE_STRIP: u32 = 4;

/// Number of whole multi-strip blocks sampled when `strips_per_block > 1`.
const SAMPLE_BLOCKS_MULTI_STRIP: u32 = 2;

/// Penalized compression ratio for `len` values of `full_width` bits whose `vortex.delta`
/// residuals need `delta_bits` bits each.
///
/// Each block of `strips_per_block * STRIP_SIZE` elements stores `order * lanes` bases of width
/// `full_width`, and `lanes * full_width == STRIP_SIZE` for every FastLanes integer type, so
/// bases cost `order / strips_per_block` bits per padded element at full width (an upper bound,
/// since the cascade compresses `bases` too).
fn penalized_ratio(
    len: usize,
    full_width: f64,
    delta_bits: f64,
    order: u32,
    strips_per_block: usize,
) -> f64 {
    let block_size = strips_per_block * STRIP_SIZE;
    let padded_len = len.next_multiple_of(block_size) as f64;
    let base_bits_per_row = f64::from(order) / (strips_per_block as f64);
    (len as f64) * full_width / (padded_len * (delta_bits + base_bits_per_row)) * DELTA_PENALTY
}

impl Scheme for VortexDeltaScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.delta"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![VortexDelta.id()]
    }

    fn num_children(&self) -> usize {
        2
    }

    /// Never stack `vortex.delta` on itself or on `fastlanes.delta`.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![
            DescendantExclusion {
                excluded: self.id(),
                children: ChildSelection::All,
            },
            DescendantExclusion {
                excluded: DeltaScheme::default().id(),
                children: ChildSelection::All,
            },
        ]
    }

    /// Exclude `vortex.delta` under `fastlanes.delta` and directly over dictionary codes.
    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![
            AncestorExclusion::any_ancestor(DeltaScheme::default().id(), ChildSelection::All),
            AncestorExclusion::direct_parent(IntDictScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::direct_parent(FloatDictScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::direct_parent(StringDictScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::direct_parent(BinaryDictScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::direct_parent(DecimalDictScheme.id(), ChildSelection::One(1)),
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Delta only pays off if a later cascade layer (FoR/ZigZag/BitPacking) packs the residuals.
        if compress_ctx.finished_cascading() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let len = data.array_len();
        let full_width = data.array().dtype().as_ptype().bit_width() as f64;
        let strips_per_block = self.effective_strips_per_block(len);
        // Best possible ratio (0 delta bits, order=1): skip immediately if even that cannot clear
        // `min_ratio` (e.g. very short arrays dominated by block padding + bases).
        let upper_bound = penalized_ratio(len, full_width, 0.0, 1, strips_per_block);
        if upper_bound <= self.min_ratio {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let scheme = *self;
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |_compressor, data, best_so_far, ctx, exec_ctx| {
                let threshold = best_so_far.and_then(EstimateScore::finite_ratio);
                if threshold.is_some_and(|t| upper_bound <= t) {
                    return Ok(EstimateVerdict::Skip);
                }

                match scheme.select_best_params(data, ctx.is_sample(), exec_ctx)? {
                    Some(selected) => Ok(EstimateVerdict::Ratio(selected.ratio)),
                    None => Ok(EstimateVerdict::Skip),
                }
            },
        )))
    }

    /// Children: bases=0, deltas=1. `vortex.delta` stores the input's validity, which is
    /// registered so the compressor compresses it too.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let primitive = data.array().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let len = primitive.len();
        let params = self
            .select_best_params(data, compress_ctx.is_sample(), exec_ctx)?
            .unwrap_or_else(|| SelectedParams {
                order: 1,
                strips_per_block: self.effective_strips_per_block(len),
                ratio: 0.0,
            });
        let (bases, deltas) =
            delta_compress(&primitive, params.order, params.strips_per_block, exec_ctx)?;
        let lanes = u32::try_from(STRIP_SIZE / primitive.ptype().bit_width())?;
        let strip_len = u32::try_from((params.strips_per_block * STRIP_SIZE) / lanes as usize)?;

        Ok(Encoded::new(
            vec![
                Child::new(self, 0, bases.into_array()),
                Child::new(self, 1, deltas.into_array()),
            ],
            Vec::new(),
            move |children, _| {
                let [bases, deltas] = children.compressed()?;
                VortexDelta::try_new(
                    bases,
                    deltas,
                    children.validity()?,
                    0,
                    len,
                    params.order,
                    lanes,
                    strip_len,
                )
                .map(IntoArray::into_array)
            },
        )
        .with_validity(primitive.validity()?))
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_delta::Delta as VortexDelta;
    use vortex_delta::DeltaArrayExt;
    use vortex_edition::EDITION_DECLARATIONS;
    use vortex_edition::EDITION_FAMILIES;
    use vortex_edition::EditionSessionExt;
    use vortex_edition::declarations::core::CORE_2026_08_3;
    use vortex_edition::declarations::unstable::UNSTABLE;
    use vortex_error::VortexResult;
    use vortex_fastlanes::Delta as FastLanesDelta;
    use vortex_session::VortexSession;

    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    use crate::SchemeExt;
    use crate::schemes::integer::BITPACKING_V1;
    use crate::schemes::integer::DeltaScheme;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::integer::VORTEX_DELTA_SCHEME;
    use crate::schemes::integer::ZigZagScheme;

    static FL_DELTA: DeltaScheme = DeltaScheme::new(1.25);

    fn unstable_session() -> VortexResult<VortexSession> {
        let session = VortexSession::empty();
        vortex_aggregates::initialize(&session);
        vortex_delta::initialize(&session);
        vortex_fastlanes::initialize(&session);
        vortex_sequence::initialize(&session);
        vortex_sparse::initialize(&session);
        vortex_zigzag::initialize(&session);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        session.enable_edition(UNSTABLE)?;
        Ok(session)
    }

    #[test]
    fn test_quadratic_i64_and_u64_select_order_2_and_beat_fastlanes_delta() -> VortexResult<()> {
        let session = unstable_session()?;
        let mut ctx = session.create_execution_ctx();
        let vdelta_compressor = BtrBlocksCompressorBuilder::from_session(&session).build();
        let fl_compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FOR_V1)
            .with_new_scheme(&ZigZagScheme)
            .with_new_scheme(&BITPACKING_V1)
            .with_new_scheme(&FL_DELTA)
            .build();

        let quad_i64 =
            PrimitiveArray::from_iter((0..16_384i64).map(|i| 1_000_000 + 1_000 * i + i * i))
                .into_array();
        let vdelta_i64 = vdelta_compressor.compress(&quad_i64, &mut ctx)?;
        let fl_i64 = fl_compressor.compress(&quad_i64, &mut ctx)?;
        let vdelta_arr = vdelta_i64
            .as_opt::<VortexDelta>()
            .expect("expected vortex.delta for quadratic i64");
        assert_eq!(vdelta_arr.order(), 2);
        assert_eq!(vdelta_arr.strips_per_block(), 4);
        assert!(fl_i64.is::<FastLanesDelta>());
        assert!(
            vdelta_i64.nbytes() < fl_i64.nbytes(),
            "expected vortex.delta ({}) < fastlanes.delta ({})",
            vdelta_i64.nbytes(),
            fl_i64.nbytes()
        );
        assert_arrays_eq!(vdelta_i64, quad_i64, &mut ctx);

        let quad_u64 =
            PrimitiveArray::from_iter((0..16_384u64).map(|i| 1_000_000 + 1_000 * i + i * i))
                .into_array();
        let vdelta_u64 = vdelta_compressor.compress(&quad_u64, &mut ctx)?;
        let fl_u64 = fl_compressor.compress(&quad_u64, &mut ctx)?;
        let vdelta_arr = vdelta_u64
            .as_opt::<VortexDelta>()
            .expect("expected vortex.delta for quadratic u64");
        assert_eq!(vdelta_arr.order(), 2);
        assert_eq!(vdelta_arr.strips_per_block(), 4);
        assert!(fl_u64.is::<FastLanesDelta>());
        assert!(
            vdelta_u64.nbytes() < fl_u64.nbytes(),
            "expected vortex.delta ({}) < fastlanes.delta ({})",
            vdelta_u64.nbytes(),
            fl_u64.nbytes()
        );
        assert_arrays_eq!(vdelta_u64, quad_u64, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_linear_monotonic_nullable_and_non_nullable_roundtrip() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FOR_V1)
            .with_new_scheme(&ZigZagScheme)
            .with_new_scheme(&BITPACKING_V1)
            .with_new_scheme(&VORTEX_DELTA_SCHEME)
            .build();

        let u64_input = PrimitiveArray::from_iter(
            (0..8_192u64).map(|i| 1_700_000_000_000 + i * 1_000 + (i % 7)),
        )
        .into_array();
        let compressed = compressor.compress(&u64_input, &mut ctx)?;
        assert!(compressed.is::<VortexDelta>());
        assert_arrays_eq!(compressed, u64_input, &mut ctx);

        let i64_nullable = PrimitiveArray::from_option_iter(
            (0..8_192i64).map(|i| (i % 13 != 0).then_some(-500_000 + i * 250 + (i % 5))),
        )
        .into_array();
        let compressed = compressor.compress(&i64_nullable, &mut ctx)?;
        assert!(compressed.is::<VortexDelta>());
        assert_arrays_eq!(compressed, i64_nullable, &mut ctx);

        let u32_nullable = PrimitiveArray::from_option_iter(
            (0..8_192u32).map(|i| (i % 17 != 0).then_some(100_000 + i * 10 + (i % 3))),
        )
        .into_array();
        let compressed = compressor.compress(&u32_nullable, &mut ctx)?;
        assert!(compressed.is::<VortexDelta>());
        assert_arrays_eq!(compressed, u32_nullable, &mut ctx);

        Ok(())
    }

    #[test]
    #[should_panic(expected = "unsupported Delta strip count")]
    fn reject_oversized_strip_count() {
        let _ = VORTEX_DELTA_SCHEME.with_strips_per_block(usize::MAX);
    }

    #[test]
    fn test_short_arrays_roundtrip() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FOR_V1)
            .with_new_scheme(&ZigZagScheme)
            .with_new_scheme(&BITPACKING_V1)
            .with_new_scheme(&VORTEX_DELTA_SCHEME)
            .build();

        // < 1024 elements: falls back to strips_per_block = 1 and roundtrips bit-exactly.
        let short_lt_1024 =
            PrimitiveArray::from_iter((0..600u64).map(|i| 1_000_000 + i * 1_000 + i * i))
                .into_array();
        let compressed = compressor.compress(&short_lt_1024, &mut ctx)?;
        let arr = compressed
            .as_opt::<VortexDelta>()
            .expect("expected vortex.delta for 600-element quadratic u64");
        assert_eq!(arr.strips_per_block(), 1);
        assert_arrays_eq!(compressed, short_lt_1024, &mut ctx);

        // < 4096 elements: uses strips_per_block = 1 and roundtrips bit-exactly.
        let short_lt_4096 =
            PrimitiveArray::from_iter((0..2_500i64).map(|i| -100_000 + i * 500 + (i % 9)))
                .into_array();
        let compressed = compressor.compress(&short_lt_4096, &mut ctx)?;
        let arr = compressed
            .as_opt::<VortexDelta>()
            .expect("expected vortex.delta for 2500-element monotonic i64");
        assert_eq!(arr.strips_per_block(), 1);
        assert_arrays_eq!(compressed, short_lt_4096, &mut ctx);

        assert_eq!(VORTEX_DELTA_SCHEME.id().to_string(), "vortex.delta");
        Ok(())
    }
}
