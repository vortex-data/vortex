// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Frame of Reference integer encoding.

use parking_lot::Mutex;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::arrays::runend::compress::runend_encode;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_signed_integer_ptype;
use vortex_array::scalar::Scalar;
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
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArrayExt;
use vortex_fastlanes::FL_CHUNK_SIZE;
use vortex_fastlanes::FoR;
use vortex_fastlanes::FoRArrayExt;
use vortex_fastlanes::FoRArraySlotsExt;
use vortex_fastlanes::FoRReferences;
use vortex_fastlanes::for_v1_id;
use vortex_fastlanes::for_v2_id;
use vortex_mask::Mask;

use super::BitPackingScheme;
use super::RunEndScheme;
use super::SparseScheme;
use super::runend::RUN_END_THRESHOLD;
use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::boolean::BoolRunEndScheme;
use crate::schemes::boolean::BoolSparseScheme;
use crate::schemes::fixed_size_list::FixedSizeListSparseScheme;
use crate::schemes::float::NullDominatedSparseScheme as FloatSparseScheme;
use crate::schemes::string::NullDominatedSparseScheme as StringSparseScheme;

/// Number of whole 1,024-element FastLanes blocks sampled when evaluating blocked `FoR.v2`.
const ESTIMATE_BLOCKS: u32 = 8;

/// Default minimum relative byte savings (5%) for blocked `FoR.v2` over
/// `min(BitPacked.v1, FoR.v1, RunEnd)`, checked both before and after the patch-density penalty.
/// Because `baseline_penalized <= before_nbytes`, clearing 5% relative savings also guarantees a
/// penalized compression ratio of at least `1 / (1 - 0.05) = 1.0526x`.
const DEFAULT_MIN_V2_RELATIVE_SAVINGS: f64 = 0.05;

/// Default minimum absolute savings (0.4 bits/value) for blocked `FoR.v2` over
/// `min(BitPacked.v1, FoR.v1, RunEnd)`. Every genuine `>= 1`-bit FastLanes bit-width reduction
/// saves at least 0.75 bits/value after outlier patches, so 0.4 bits/value suppresses same-width
/// patch-churn false positives without rejecting width reductions.
const DEFAULT_MIN_V2_BITS_SAVED: f64 = 0.4;

/// Default quadratic patch-density penalty weight (`ceil(patch_count^2 * bits / (len * 8))` bytes),
/// rejecting high-patch blocks whose patch-application cost outweighs narrow residual packing.
const DEFAULT_PATCH_DENSITY_COST_BITS: u64 = 320;

/// Number of aligned FastLanes chunks sampled when estimating V1 FoR compression.
const SAMPLE_CHUNKS: u32 = 4;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum FoRSchemeMode {
    V1,
    V2,
}

/// The FoR scheme that only produces single-reference arrays.
pub(crate) static FOR_V1: FoRScheme = FoRScheme::v1();

/// The FoR scheme that may produce one reference per 1024-element chunk.
pub(crate) static FOR_V2: FoRScheme = FoRScheme::v2();

/// Frame of Reference encoding.
///
/// The v1 mode subtracts one reference, the array's minimum. The v2 mode subtracts one reference
/// per 1024-element chunk, the chunk's minimum. Arrays with a single reference, including v2
/// arrays whose references compress to a constant, serialize as `fastlanes.for`, while per-chunk
/// references serialize as `fastlanes.for.v2`.
///
/// The encoded child is always bit-packed by [`BitPackingScheme`] called directly, not chosen by
/// the compressor, so this scheme declares the child's serialized IDs as its own. Excluding the
/// BitPacking scheme does not stop FoR from bit-packing; disallowing `fastlanes.bitpacked` does.
///
/// The default uses v1. [`refine`](Scheme::refine) upgrades v1 to default v2 when
/// `fastlanes.for.v2` is allowed, preserves custom v2 thresholds on configured v2 instances, and
/// downgrades v2 back to v1 when `fastlanes.for.v2` is disallowed.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct FoRScheme {
    mode: FoRSchemeMode,
    min_relative_savings: f64,
    min_bits_saved: f64,
    patch_density_cost_bits: u64,
}

impl FoRScheme {
    /// Creates a FoR scheme configured for v1, which uses a single reference.
    pub const fn v1() -> Self {
        Self {
            mode: FoRSchemeMode::V1,
            min_relative_savings: DEFAULT_MIN_V2_RELATIVE_SAVINGS,
            min_bits_saved: DEFAULT_MIN_V2_BITS_SAVED,
            patch_density_cost_bits: DEFAULT_PATCH_DENSITY_COST_BITS,
        }
    }

    /// Creates a FoR scheme configured for v2, which may use one reference per chunk.
    pub const fn v2() -> Self {
        Self {
            mode: FoRSchemeMode::V2,
            min_relative_savings: DEFAULT_MIN_V2_RELATIVE_SAVINGS,
            min_bits_saved: DEFAULT_MIN_V2_BITS_SAVED,
            patch_density_cost_bits: DEFAULT_PATCH_DENSITY_COST_BITS,
        }
    }

    /// Configures the quadratic patch-density penalty weight (`bits`) for blocked `FoR.v2`
    /// selection (`FoRScheme::v2()` uses `320`).
    ///
    /// Enables v2 mode; [`Scheme::refine`] still downgrades to single-reference v1 whenever
    /// `fastlanes.for.v2` is disallowed.
    pub const fn with_patch_density_cost_bits(mut self, bits: u64) -> Self {
        self.mode = FoRSchemeMode::V2;
        self.patch_density_cost_bits = bits;
        self
    }

    /// Configures the minimum relative byte savings (`ratio`) required for blocked `FoR.v2` over
    /// `min(BitPacked.v1, FoR.v1, RunEnd)` (`FoRScheme::v2()` uses `0.05`).
    ///
    /// Enables v2 mode; [`Scheme::refine`] still downgrades to single-reference v1 whenever
    /// `fastlanes.for.v2` is disallowed.
    pub const fn with_min_relative_savings(mut self, ratio: f64) -> Self {
        self.mode = FoRSchemeMode::V2;
        self.min_relative_savings = ratio;
        self
    }

    /// Configures the minimum absolute savings (`bits` per value) required for blocked `FoR.v2`
    /// over `min(BitPacked.v1, FoR.v1, RunEnd)` (`FoRScheme::v2()` uses `0.4`).
    ///
    /// Enables v2 mode; [`Scheme::refine`] still downgrades to single-reference v1 whenever
    /// `fastlanes.for.v2` is disallowed.
    pub const fn with_min_bits_saved(mut self, bits: f64) -> Self {
        self.mode = FoRSchemeMode::V2;
        self.min_bits_saved = bits;
        self
    }
}

impl Default for FoRScheme {
    fn default() -> Self {
        Self::v1()
    }
}

impl Scheme for FoRScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.for"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        let mut encodings = match self.mode {
            FoRSchemeMode::V1 => vec![for_v1_id()],
            FoRSchemeMode::V2 => vec![for_v1_id(), for_v2_id()],
        };
        encodings.extend(BitPackingScheme.produced_encodings());
        encodings
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&for_v2_id()) {
            if self.mode == FoRSchemeMode::V2 {
                self
            } else {
                &FOR_V2
            }
        } else {
            &FOR_V1
        }
    }

    /// Children: references=0 in v2 mode. The encoded child is always bit-packed.
    fn num_children(&self) -> usize {
        match self.mode {
            FoRSchemeMode::V1 => 0,
            FoRSchemeMode::V2 => 1,
        }
    }

    /// Dict codes always start at 0, so FoR (which subtracts the min) is a no-op.
    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![
            AncestorExclusion {
                ancestor: IntDictScheme.id(),
                children: ChildSelection::One(1),
            },
            AncestorExclusion {
                ancestor: FloatDictScheme.id(),
                children: ChildSelection::One(1),
            },
            AncestorExclusion {
                ancestor: StringDictScheme.id(),
                children: ChildSelection::One(1),
            },
            AncestorExclusion {
                ancestor: BinaryDictScheme.id(),
                children: ChildSelection::One(1),
            },
            AncestorExclusion {
                ancestor: DecimalDictScheme.id(),
                children: ChildSelection::One(1),
            },
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let v1_eligible = v1_fast_eligible(data, exec_ctx);

        // Single-reference mode, exhausted cascade depth (where blocked references could not be
        // compressed as a child), nested 16x64 samples, single-block arrays, and binary-searched
        // position arrays (`RunEnd.ends` and `Sparse.indices`, where random `scalar_at` binary
        // search probes regress under per-chunk reference indirection) stay on single-reference
        // FoR.v1.
        let v1_only = self.mode == FoRSchemeMode::V1
            || compress_ctx.finished_cascading()
            || compress_ctx.is_sample()
            || data.array_len() <= FL_CHUNK_SIZE
            || is_binary_searched_positions(&compress_ctx);

        if v1_only && !v1_eligible {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let scheme = *self;
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, _best_so_far, compress_ctx, exec_ctx| {
                let v1_est = if v1_eligible {
                    v1_sample_compression_ratio(data, &compress_ctx, exec_ctx)?
                } else {
                    None
                };
                if v1_only {
                    return Ok(v1_est.map_or(EstimateVerdict::Skip, EstimateVerdict::Ratio));
                }

                // When the global signed span exceeds `T::MAX` (`v1_eligible == false`), verify
                // that no 1,024-element block spans `> T::MAX` before bidding `FoR.v2`: a single
                // wrapping block prevents bit-packing residuals and must skip up front so
                // ZigZag/Dict/Pco win cleanly at the current cascade depth.
                if span_exceeds_signed_max(data, exec_ctx)
                    && any_block_span_exceeds_signed_max(data, exec_ctx)?
                {
                    return Ok(EstimateVerdict::Skip);
                }

                let v2_est = cached_v2_estimate(scheme, compressor, data, &compress_ctx, exec_ctx)?;
                let use_v2 = v2_est.is_some_and(|v2| v1_est.is_none_or(|v1| v2 >= v1));
                data.get_or_insert_with(FoRUseV2Cache::new)
                    .insert(scheme, use_v2);
                // Never underbid FoR.v1 on ties: reporting `max(v1_est, v2_est)` ensures FoR
                // does not lose to Dict/RunEnd when v2 fails its margin and falls back to v1.
                let verdict = match (v1_est, v2_est) {
                    (Some(v1), Some(v2)) => EstimateVerdict::Ratio(v1.max(v2)),
                    (Some(v1), None) => EstimateVerdict::Ratio(v1),
                    (None, Some(v2)) => EstimateVerdict::Ratio(v2),
                    (None, None) => EstimateVerdict::Skip,
                };
                Ok(verdict)
            },
        )))
    }

    /// Children: references=0 in v2 mode. The encoded child is bit-packed, and its children are
    /// the bit-packing scheme's.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let primitive = data.array().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let v2_eligible = self.mode == FoRSchemeMode::V2
            && !compress_ctx.finished_cascading()
            && !compress_ctx.is_sample()
            && data.array_len() > FL_CHUNK_SIZE
            && !is_binary_searched_positions(compress_ctx);
        let use_v2 = if v2_eligible {
            let cache = data.get_or_insert_with(FoRUseV2Cache::new);
            match cache.get(*self) {
                Some(use_v2) => use_v2,
                None => {
                    let decision = should_use_v2_without_compressor(*self, data, exec_ctx)?;
                    cache.insert(*self, decision);
                    decision
                }
            }
        } else {
            false
        };

        let for_array = if use_v2 {
            FoR::encode_chunked(primitive, exec_ctx)?
        } else {
            FoR::encode(primitive, exec_ctx)?
        };
        let biased = for_array
            .encoded()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?;

        // Immediately bitpack when residuals satisfy BitPacking's non-negative precondition.
        // `expected_compression_ratio` skips up front whenever any block spans `> T::MAX`, so
        // this guard only triggers on direct `Scheme::encode` calls. Unpacked residuals are no
        // smaller than the input, so hand the input back as a leaf for the size check to reject.
        if span_exceeds_signed_max(data, exec_ctx) && has_negative_residuals(&biased, exec_ctx) {
            return Ok(Encoded::leaf(data.array().clone()));
        }
        let biased_data =
            ArrayAndStats::new(biased.into_array(), compress_ctx.merged_stats_options());
        let Some(packed) = BitPackingScheme.try_encode(&biased_data, exec_ctx)? else {
            return Ok(Encoded::leaf(data.array().clone()));
        };

        let for_stats = for_array.statistics().to_owned();
        let offset = for_array.offset();
        let (compress, reference) = match for_array.references() {
            FoRReferences::Global(reference) => (Vec::new(), Some(reference.clone())),
            FoRReferences::Blocked(references) => {
                (vec![Child::new(self, 0, references.clone())], None)
            }
        };
        Ok(
            packed.wrap(compress, Vec::new(), move |packed, children, _| {
                // TODO(connor): This should really be `new_unchecked`.
                let for_compressed = match reference {
                    Some(reference) => FoR::try_new(packed, reference)?,
                    None => {
                        let [references] = children.compressed()?;
                        FoR::try_new_chunked(packed, references, offset)?
                    }
                };
                for_compressed.as_ref().statistics().set_all(for_stats);
                Ok(for_compressed.into_array())
            }),
        )
    }

    #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unimplemented!("{} compresses through Scheme::encode", self.scheme_name())
    }
}

/// Returns true when compressing `RunEnd.ends` or `Sparse.indices`, where `scalar_at` binary
/// searches the monotonically increasing positions and would incur per-probe blocked-reference
/// lookups under `FoR.v2`.
fn is_binary_searched_positions(compress_ctx: &CompressorContext) -> bool {
    compress_ctx.cascade_history().iter().any(|&(id, child)| {
        (id == RunEndScheme.id() && child == 1)
            || (id == BoolRunEndScheme.id() && child == 0)
            || (id == SparseScheme.id() && child == 1)
            || (id == FloatSparseScheme.id() && child == FloatSparseScheme.num_children() - 1)
            || (id == StringSparseScheme.id() && child == 1)
            || (id == BoolSparseScheme.id() && child == 0)
            || (id == FixedSizeListSparseScheme.id() && child == 1)
    })
}

/// Cached decision on whether `encode` should use blocked `FoR.v2`, keyed by [`FoRScheme`] so
/// multiple `FoRScheme` configurations evaluated on the same `ArrayAndStats` keep independent
/// decisions.
struct FoRUseV2Cache(Mutex<Vec<(FoRScheme, bool)>>);

impl FoRUseV2Cache {
    fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn get(&self, scheme: FoRScheme) -> Option<bool> {
        self.0
            .lock()
            .iter()
            .find(|(s, _)| *s == scheme)
            .map(|&(_, use_v2)| use_v2)
    }

    fn insert(&self, scheme: FoRScheme, use_v2: bool) {
        let mut entries = self.0.lock();
        if let Some(entry) = entries.iter_mut().find(|(s, _)| *s == scheme) {
            entry.1 = use_v2;
        } else {
            entries.push((scheme, use_v2));
        }
    }
}

/// Fast-skip eligibility check for single-reference `FoR.v1` using global stats.
fn v1_fast_eligible(data: &ArrayAndStats, exec_ctx: &mut ExecutionCtx) -> bool {
    let stats = data.integer_stats(exec_ctx);

    // Only apply when the min is not already zero.
    if stats.erased().min_is_zero() {
        return false;
    }

    // Difference between max and min.
    let Some(for_bitwidth) = stats
        .erased()
        .max_minus_min()
        .checked_ilog2()
        .map(|l| l + 1)
    else {
        // If max-min == 0, then we should be compressing this as a constant array.
        return false;
    };

    // If BitPacking can be applied (only non-negative values) and FoR doesn't reduce bit width
    // compared to BitPacking, don't use FoR since it has a small amount of overhead (storing
    // the reference) for effectively no benefits.
    if let Some(max_log) = stats
        .erased()
        .max_ilog2()
        // Only skip FoR when min >= 0, otherwise BitPacking can't be applied without ZigZag.
        .filter(|_| !stats.erased().min_is_negative())
    {
        let bitpack_bitwidth = max_log + 1;
        if for_bitwidth >= bitpack_bitwidth {
            return false;
        }
    }

    // Signed residuals wrap negative (which BitPacking rejects) when the range reaches the
    // sign bit.
    let ptype = data.array_as_primitive().ptype();
    !(ptype.is_signed_int() && for_bitwidth as usize >= ptype.bit_width())
}

/// Sample-based compression ratio for single-reference `FoR.v1`, biasing the sample against the
/// global minimum so rare low outliers, `MIN_BITS_SAVED`, and FastLanes padding are accounted for.
fn v1_sample_compression_ratio(
    data: &ArrayAndStats,
    ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let stats = data.integer_stats(exec_ctx);
    let Some(for_bitwidth) = stats
        .erased()
        .max_minus_min()
        .checked_ilog2()
        .map(|l| l + 1)
    else {
        return Ok(None);
    };
    let global_min = stats.erased().min_scalar();
    let full_width = data.array_as_primitive().ptype().bit_width() as f64;

    let sampled = if ctx.is_sample() {
        None
    } else {
        sample_aligned_chunks(data.array(), FL_CHUNK_SIZE, SAMPLE_CHUNKS)
    };
    let sample_arr = sampled.unwrap_or_else(|| data.array().clone());
    if sample_arr.all_invalid(exec_ctx)? {
        return Ok(None);
    }

    // Measure `nbytes` after materializing the sample into a contiguous `PrimitiveArray`;
    // slices in a `ChunkedArray` still reference the full parent buffer.
    let sample_primitive = sample_arr.execute::<PrimitiveArray>(exec_ctx)?;
    let before_nbytes = sample_primitive.nbytes();
    if before_nbytes == 0 {
        return Ok(None);
    }
    let for_array = FoR::encode_with_reference(sample_primitive, global_min, exec_ctx)?;
    let biased = for_array
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)?;
    let Some(packed) = BitPackingScheme.compress_array(&biased, exec_ctx)? else {
        return Ok(None);
    };

    let after_nbytes = packed.nbytes();
    let ratio = if after_nbytes == 0 {
        // Every sampled valid value equaled `global_min` (`bit_width == 0`), while the full
        // column is non-constant; fall back to the global-range ratio instead of disqualifying
        // FoR with a zero-byte sample.
        full_width / for_bitwidth as f64
    } else {
        before_nbytes as f64 / after_nbytes as f64
    };
    Ok((ratio > 1.0).then_some(ratio))
}

/// Nonlinear patch-density penalty in bytes: quadratic in patch count to discourage high-patch
/// blocked encodings that inflate decode, filter, and random-access cost.
fn patch_density_cost_bytes(len: usize, patch_count: usize, cost_bits: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    let patch_count = u64::try_from(patch_count).unwrap_or(u64::MAX);
    let len = u64::try_from(len).unwrap_or(u64::MAX);
    patch_count
        .saturating_mul(patch_count)
        .saturating_mul(cost_bits)
        .div_ceil(len.saturating_mul(8))
}

fn extract_patch_count(array: &ArrayRef) -> usize {
    if let Some(bp) = array.as_opt::<BitPacked>() {
        bp.patches().map_or(0, |p| p.indices().len())
    } else if let Some(patched) = array.as_opt::<Patched>() {
        patched.patch_indices().len()
    } else {
        0
    }
}

fn has_zero_width_residuals(packed: &ArrayRef) -> bool {
    packed.nbytes() == 0
        || packed
            .as_opt::<BitPacked>()
            .is_some_and(|bp| bp.bit_width() == 0 && bp.patches().is_none())
}

fn beats_v2_margin(
    candidate: u64,
    baseline: u64,
    sample_len: usize,
    min_relative_savings: f64,
    min_bits_saved: f64,
) -> bool {
    if candidate >= baseline || baseline == 0 || sample_len == 0 {
        return false;
    }
    let saved = (baseline - candidate) as f64;
    let rel_savings = saved / baseline as f64;
    let bits_saved = (saved * 8.0) / sample_len as f64;
    rel_savings >= min_relative_savings && bits_saved >= min_bits_saved
}

/// Returns true when signed `residuals` contain any negative non-null value.
/// Unsigned residuals cannot be negative and skip the check without computing stats.
fn has_negative_residuals(residuals: &PrimitiveArray, exec_ctx: &mut ExecutionCtx) -> bool {
    if !residuals.ptype().is_signed_int() {
        return false;
    }
    match_each_signed_integer_ptype!(residuals.ptype(), |T| {
        has_negative_typed::<T>(residuals, exec_ctx)
    })
}

fn has_negative_typed<T>(residuals: &PrimitiveArray, exec_ctx: &mut ExecutionCtx) -> bool
where
    T: NativePType + PartialOrd + Default + for<'a> TryFrom<&'a Scalar, Error = VortexError>,
{
    residuals
        .as_ref()
        .statistics()
        .compute_min::<T>(exec_ctx)
        .is_some_and(|min| min < T::default())
}

/// Returns true when `data` is a signed integer array whose cached global span `max - min`
/// exceeds `T::MAX`, meaning FoR subtraction may wrap a residual into negative values.
fn span_exceeds_signed_max(data: &ArrayAndStats, exec_ctx: &mut ExecutionCtx) -> bool {
    let ptype = data.array_as_primitive().ptype();
    if !ptype.is_signed_int() {
        return false;
    }
    let signed_max = u64::MAX >> (u64::BITS as usize - (ptype.bit_width() - 1));
    data.integer_stats(exec_ctx).erased().max_minus_min() > signed_max
}

/// Returns true when any 1,024-element block in signed `data` spans more than `T::MAX`, meaning
/// blocked `FoR.v2` subtraction would produce negative residuals that cannot be bit-packed.
fn any_block_span_exceeds_signed_max(
    data: &ArrayAndStats,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let prim = data.array_as_primitive();
    let ptype = prim.ptype();
    if !ptype.is_signed_int() {
        return Ok(false);
    }
    let mask = prim.validity()?.execute_mask(prim.len(), exec_ctx)?;
    let signed_max = i128::from(u64::MAX >> (u64::BITS as usize - (ptype.bit_width() - 1)));
    Ok(match_each_signed_integer_ptype!(ptype, |T| {
        any_block_span_exceeds_typed::<T>(prim.as_slice::<T>(), &mask, signed_max)
    }))
}

#[inline]
fn slice_min_max<T: Ord + Copy>(slice: &[T]) -> (T, T) {
    let mut min = slice[0];
    let mut max = slice[0];
    for &v in &slice[1..] {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    (min, max)
}

fn any_block_span_exceeds_typed<T: NativePType + Ord + Into<i64>>(
    slice: &[T],
    mask: &Mask,
    signed_max: i128,
) -> bool {
    let exceeds = |min: T, max: T| i128::from(max.into()) - i128::from(min.into()) > signed_max;
    match mask {
        Mask::AllFalse(_) => false,
        Mask::AllTrue(_) => slice.chunks(FL_CHUNK_SIZE).any(|chunk| {
            if chunk.is_empty() {
                return false;
            }
            let (min, max) = slice_min_max(chunk);
            exceeds(min, max)
        }),
        Mask::Values(values) => {
            let mut cur_block: Option<(usize, T, T)> = None;
            for (start, end) in values.bit_buffer().set_slices() {
                let mut pos = start;
                while pos < end {
                    let block = pos / FL_CHUNK_SIZE;
                    let block_end = ((block + 1) * FL_CHUNK_SIZE).min(end);
                    let (seg_min, seg_max) = slice_min_max(&slice[pos..block_end]);
                    match &mut cur_block {
                        Some((b, min, max)) if *b == block => {
                            if seg_min < *min {
                                *min = seg_min;
                            }
                            if seg_max > *max {
                                *max = seg_max;
                            }
                        }
                        _ => {
                            if let Some((_, min, max)) = cur_block
                                && exceeds(min, max)
                            {
                                return true;
                            }
                            cur_block = Some((block, seg_min, seg_max));
                        }
                    }
                    pos = block_end;
                }
            }
            cur_block.is_some_and(|(_, min, max)| exceeds(min, max))
        }
    }
}

/// Computes the `FoR.v2` vs single-reference decision on the fly when [`FoRScheme::encode`] is
/// called directly without a prior [`FoRScheme::expected_compression_ratio`] pass on `data`.
fn should_use_v2_without_compressor(
    scheme: FoRScheme,
    data: &ArrayAndStats,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if span_exceeds_signed_max(data, exec_ctx) && any_block_span_exceeds_signed_max(data, exec_ctx)?
    {
        return Ok(false);
    }
    let sample = sample_aligned_chunks(data.array(), FL_CHUNK_SIZE, ESTIMATE_BLOCKS)
        .unwrap_or_else(|| data.array().clone())
        .execute::<PrimitiveArray>(exec_ctx)?;
    let before_nbytes = sample.nbytes();
    let sample_len = sample.len();
    if sample_len <= FL_CHUNK_SIZE || before_nbytes == 0 {
        return Ok(false);
    }

    let for_v2 = FoR::encode_chunked(sample.clone(), exec_ctx)?;
    let FoRReferences::Blocked(references) = for_v2.references() else {
        return Ok(false);
    };

    let might_wrap = span_exceeds_signed_max(data, exec_ctx);
    let biased_v2 = for_v2
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)?;
    if might_wrap && has_negative_residuals(&biased_v2, exec_ctx) {
        return Ok(false);
    }
    let packed_v2 = BitPackingScheme
        .compress_array(&biased_v2, exec_ctx)?
        .map(IntoArray::into_array)
        .unwrap_or_else(|| biased_v2.into_array());
    if has_zero_width_residuals(&packed_v2) {
        return Ok(false);
    }

    let cost_bits = scheme.patch_density_cost_bits;
    let v2_patches = extract_patch_count(&packed_v2);
    let v2_raw = packed_v2.nbytes().saturating_add(references.nbytes());
    let v2_penalized =
        v2_raw.saturating_add(patch_density_cost_bytes(sample_len, v2_patches, cost_bits));

    let sample_data = ArrayAndStats::new(sample.clone().into_array(), Default::default());
    let sample_stats = sample_data.integer_stats(exec_ctx);
    let mut baseline_raw = before_nbytes;
    let mut baseline_penalized = before_nbytes;

    if !sample_stats.erased().min_is_negative() {
        let bp = BitPackingScheme
            .compress_array(&sample, exec_ctx)?
            .map(IntoArray::into_array)
            .unwrap_or_else(|| sample_data.array().clone());
        let bp_raw = bp.nbytes();
        let bp_penalized = bp_raw.saturating_add(patch_density_cost_bytes(
            sample_len,
            extract_patch_count(&bp),
            cost_bits,
        ));
        baseline_raw = baseline_raw.min(bp_raw);
        baseline_penalized = baseline_penalized.min(bp_penalized);
    }

    if !sample_stats.erased().min_is_zero()
        && let Ok(for_v1) = FoR::encode(sample, exec_ctx)
    {
        let biased_v1 = for_v1
            .encoded()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?;
        if !(might_wrap && has_negative_residuals(&biased_v1, exec_ctx)) {
            let packed_v1 = BitPackingScheme
                .compress_array(&biased_v1, exec_ctx)?
                .map(IntoArray::into_array)
                .unwrap_or_else(|| biased_v1.into_array());
            let v1_patches = extract_patch_count(&packed_v1);
            let for_v1_compressed = match for_v1.references() {
                FoRReferences::Global(reference) => FoR::try_new(packed_v1, reference.clone())?,
                FoRReferences::Blocked(_) => {
                    unreachable!("FoR::encode produces a global reference")
                }
            };
            let v1_raw = for_v1_compressed.nbytes();
            let v1_penalized =
                v1_raw.saturating_add(patch_density_cost_bytes(sample_len, v1_patches, cost_bits));
            baseline_raw = baseline_raw.min(v1_raw);
            baseline_penalized = baseline_penalized.min(v1_penalized);
        }
    }

    Ok(beats_v2_margin(
        v2_raw,
        baseline_raw,
        sample_len,
        scheme.min_relative_savings,
        scheme.min_bits_saved,
    ) && beats_v2_margin(
        v2_penalized,
        baseline_penalized,
        sample_len,
        scheme.min_relative_savings,
        scheme.min_bits_saved,
    ))
}

/// Bit-packs `residuals` when they satisfy BitPacking's non-negative precondition; returns `None`
/// when signed wrapping subtraction produced negative residuals.
fn try_bitpack_residuals(
    compressor: &CascadingCompressor,
    residuals: PrimitiveArray,
    might_wrap: bool,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if might_wrap && has_negative_residuals(&residuals, exec_ctx) {
        return Ok(None);
    }
    let data = ArrayAndStats::new(residuals.into_array(), compress_ctx.merged_stats_options());
    let Some(encoded) = BitPackingScheme.try_encode(&data, exec_ctx)? else {
        return Ok(Some(data.array().clone()));
    };
    compressor
        .compress_encoded(BitPackingScheme.id(), encoded, compress_ctx, exec_ctx)
        .map(Some)
}

/// Cached result of [`evaluate_v2_on_sample`] stored in [`ArrayAndStats`], keyed by [`FoRScheme`].
struct FoRV2EstimateCache(Mutex<Vec<(FoRScheme, Option<f64>)>>);

fn cached_v2_estimate(
    scheme: FoRScheme,
    compressor: &CascadingCompressor,
    data: &ArrayAndStats,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let cache = data.get_or_insert_with(|| FoRV2EstimateCache(Mutex::new(Vec::new())));
    if let Some(&(_, cached_est)) = cache.0.lock().iter().find(|(s, _)| *s == scheme) {
        return Ok(cached_est);
    }
    let est = evaluate_v2_on_sample(scheme, compressor, data, compress_ctx, exec_ctx)?;
    let mut entries = cache.0.lock();
    if let Some(entry) = entries.iter_mut().find(|(s, _)| *s == scheme) {
        entry.1 = est;
    } else {
        entries.push((scheme, est));
    }
    Ok(est)
}

/// Evaluates blocked `FoR.v2` against `min(BitPacked.v1, FoR.v1, RunEnd)` on up to 8 aligned
/// 1,024-element blocks, returning the penalized compression ratio when `FoR.v2` clears all
/// guardrails.
fn evaluate_v2_on_sample(
    scheme: FoRScheme,
    compressor: &CascadingCompressor,
    data: &ArrayAndStats,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let sample = sample_aligned_chunks(data.array(), FL_CHUNK_SIZE, ESTIMATE_BLOCKS)
        .unwrap_or_else(|| data.array().clone())
        .execute::<PrimitiveArray>(exec_ctx)?;
    let before_nbytes = sample.nbytes();
    let sample_len = sample.len();
    if sample_len <= FL_CHUNK_SIZE || before_nbytes == 0 {
        return Ok(None);
    }

    // Mark child compressions as sample-mode when evaluating a strict sample so children do not
    // collapse sampled outliers to `ConstantArray` or trigger nested sampling.
    let sample_ctx = if data.array_len() > sample_len {
        compress_ctx.clone().with_sampling()
    } else {
        compress_ctx.clone()
    };

    let for_v2 = FoR::encode_chunked(sample.clone(), exec_ctx)?;
    let FoRReferences::Blocked(references) = for_v2.references() else {
        return Ok(None);
    };

    let might_wrap = span_exceeds_signed_max(data, exec_ctx);
    let biased_v2 = for_v2
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)?;
    let Some(packed_v2) =
        try_bitpack_residuals(compressor, biased_v2, might_wrap, &sample_ctx, exec_ctx)?
    else {
        return Ok(None);
    };
    // Reject samples where every sampled block is constant (zero-width, unpatched residuals):
    // otherwise FoR.v2 reports an arbitrarily huge ratio (`before / refs`, or `before / 1` with
    // zero-buffer Sequence refs), outbidding RunEnd/Dict/Affine even when unsampled blocks are
    // non-constant. Inspect `BitPacked` bit width directly so nullable validity bytes do not mask
    // zero-width residuals.
    if has_zero_width_residuals(&packed_v2) {
        return Ok(None);
    }
    let v2_patches = extract_patch_count(&packed_v2);
    let compressed_refs =
        compressor.compress_child(references, &sample_ctx, scheme.id(), 0, exec_ctx)?;
    let for_v2_compressed = FoR::try_new_chunked(packed_v2, compressed_refs, for_v2.offset())?;

    let cost_bits = scheme.patch_density_cost_bits;
    let v2_raw = for_v2_compressed.nbytes();
    let v2_penalized =
        v2_raw.saturating_add(patch_density_cost_bytes(sample_len, v2_patches, cost_bits));

    // Compute exact baseline `min(BitPacked.v1, FoR.v1, RunEnd)` on the same aligned sample.
    let sample_data = ArrayAndStats::new(
        sample.clone().into_array(),
        sample_ctx.merged_stats_options(),
    );
    let sample_stats = sample_data.integer_stats(exec_ctx);
    let mut baseline_raw = before_nbytes;
    let mut baseline_penalized = before_nbytes;

    if !sample_stats.erased().min_is_negative() {
        let bp = match BitPackingScheme.try_encode(&sample_data, exec_ctx)? {
            Some(encoded) => compressor.compress_encoded(
                BitPackingScheme.id(),
                encoded,
                &sample_ctx,
                exec_ctx,
            )?,
            None => sample_data.array().clone(),
        };
        let bp_raw = bp.nbytes();
        let bp_penalized = bp_raw.saturating_add(patch_density_cost_bytes(
            sample_len,
            extract_patch_count(&bp),
            cost_bits,
        ));
        baseline_raw = baseline_raw.min(bp_raw);
        baseline_penalized = baseline_penalized.min(bp_penalized);
    }

    if !sample_stats.erased().min_is_zero()
        && let Ok(for_v1) = FoR::encode(sample, exec_ctx)
    {
        let biased_v1 = for_v1
            .encoded()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?;
        if let Some(packed_v1) =
            try_bitpack_residuals(compressor, biased_v1, might_wrap, &sample_ctx, exec_ctx)?
        {
            let v1_patches = extract_patch_count(&packed_v1);
            let for_v1_compressed = match for_v1.references() {
                FoRReferences::Global(reference) => FoR::try_new(packed_v1, reference.clone())?,
                FoRReferences::Blocked(_) => {
                    unreachable!("FoR::encode produces a global reference")
                }
            };
            let v1_raw = for_v1_compressed.nbytes();
            let v1_penalized =
                v1_raw.saturating_add(patch_density_cost_bytes(sample_len, v1_patches, cost_bits));
            baseline_raw = baseline_raw.min(v1_raw);
            baseline_penalized = baseline_penalized.min(v1_penalized);
        }
    }

    // RunEnd is estimated on a 16x64 sample where FastLanes padding and slice jumps can
    // understate its compression ratio; compare against RunEnd on the same 8x1024 aligned sample
    // whenever RunEnd is eligible so FoR.v2 does not outbid it on run-structured columns.
    if compressor.is_scheme_allowed(RunEndScheme.id(), &sample_ctx)
        && data.integer_stats(exec_ctx).average_run_length() >= RUN_END_THRESHOLD
    {
        let (ends, values) = runend_encode(sample_data.array_as_primitive(), exec_ctx);
        let compressed_values =
            compressor.compress_child(&values, &sample_ctx, RunEndScheme.id(), 0, exec_ctx)?;
        let compressed_ends = compressor.compress_child(
            &ends.into_array(),
            &sample_ctx,
            RunEndScheme.id(),
            1,
            exec_ctx,
        )?;
        let runend_nbytes = compressed_values
            .nbytes()
            .saturating_add(compressed_ends.nbytes());
        baseline_raw = baseline_raw.min(runend_nbytes);
        baseline_penalized = baseline_penalized.min(runend_nbytes);
    }

    if !beats_v2_margin(
        v2_raw,
        baseline_raw,
        sample_len,
        scheme.min_relative_savings,
        scheme.min_bits_saved,
    ) || !beats_v2_margin(
        v2_penalized,
        baseline_penalized,
        sample_len,
        scheme.min_relative_savings,
        scheme.min_bits_saved,
    ) {
        return Ok(None);
    }

    let ratio = before_nbytes as f64 / v2_penalized as f64;
    Ok((ratio > 1.0).then_some(ratio))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;
    use vortex_fastlanes::FoR;
    use vortex_fastlanes::FoRArraySlotsExt;
    use vortex_fastlanes::for_v1_id;
    use vortex_fastlanes::for_v2_id;
    use vortex_sequence::Sequence;

    use super::BitPackingScheme;
    use super::FOR_V1;
    use super::FOR_V2;
    use crate::ArrayAndStats;
    use crate::CascadingCompressor;
    use crate::Child;
    use crate::CompressorContext;
    use crate::Encoded;
    use crate::SESSION;
    use crate::Scheme;
    use crate::SchemeExt;
    use crate::schemes::integer::IntDictScheme;
    use crate::schemes::integer::SequenceScheme;

    /// Pass-through test scheme that consumes one cascade level before delegating to child 0.
    #[derive(Debug)]
    struct CascadeBurner(&'static str);

    impl Scheme for CascadeBurner {
        fn scheme_name(&self) -> &'static str {
            self.0
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            canonical.dtype().is_int()
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn num_children(&self) -> usize {
            1
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            if compress_ctx.finished_cascading() {
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            } else {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(1_000_000.0))
            }
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            _compress_ctx: &CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            Ok(Encoded::new(
                vec![Child::new(self, 0, data.array().clone())],
                Vec::new(),
                |children, _| {
                    let [inner] = children.compressed()?;
                    Ok(inner)
                },
            ))
        }

        #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
        fn compress(
            &self,
            _compressor: &CascadingCompressor,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            unimplemented!()
        }
    }

    static BURN_1: CascadeBurner = CascadeBurner("vortex.test.for.burn.1");
    static BURN_2: CascadeBurner = CascadeBurner("vortex.test.for.burn.2");
    static BURN_3: CascadeBurner = CascadeBurner("vortex.test.for.burn.3");

    /// Both variants refine to v2 exactly when `fastlanes.for.v2` is allowed.
    #[rstest]
    #[case::neither(false, false, false)]
    #[case::v1(true, false, false)]
    #[case::v2(false, true, true)]
    #[case::both(true, true, true)]
    fn refine_picks_v2_when_v2_is_allowed(
        #[case] allow_v1: bool,
        #[case] allow_v2: bool,
        #[case] expect_v2: bool,
        #[values(&FOR_V1, &FOR_V2)] scheme: &'static dyn Scheme,
    ) {
        let allowed =
            |id: &ArrayId| (allow_v1 && *id == for_v1_id()) || (allow_v2 && *id == for_v2_id());
        let refined = scheme.refine(&allowed);
        assert_eq!(refined.id(), scheme.id());
        let mut expected = if expect_v2 {
            vec![for_v1_id(), for_v2_id()]
        } else {
            vec![for_v1_id()]
        };
        expected.extend(BitPackingScheme.produced_encodings());
        assert_eq!(refined.produced_encodings(), expected);
    }
    #[rstest]
    fn test_for_skips_when_saving_fewer_than_min_bits_saved(
        #[values(&FOR_V1, &FOR_V2)] for_scheme: &'static dyn Scheme,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 64 distinct u8 values split across 1..=32 and 97..=128: biased span is 127 (7 bits,
        // saving only 1 bit on u8) and half the values require bit 6, so BitPacking refuses to
        // pack (< MIN_BITS_SAVED). FoR must skip instead of outscoring IntDict (~1.12x vs 8/7)
        // and falling back to uncompressed data.
        let values: Vec<u8> = (0..4_096)
            .map(|i| {
                let idx = (i % 64) as u8;
                if idx < 32 { idx + 1 } else { idx + 65 }
            })
            .collect();
        let input = PrimitiveArray::from_iter(values).into_array();

        let compressor =
            CascadingCompressor::new(vec![for_scheme, &IntDictScheme, &BitPackingScheme]);
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            !compressed.is::<FoR>() && !compressed.is_canonical(),
            "expected IntDict rather than FoR/uncompressed, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn test_for_selected_for_negative_values_with_sparse_outliers(
        #[values(&FOR_V1, &FOR_V2)] for_scheme: &'static dyn Scheme,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Mostly -100..=-85 with sparse outliers at 15: global range is 115 (7 bits, saving only
        // 1 bit on i8), but after subtracting -100 almost all residuals fit in 4 bits and the
        // outliers move to patches. BitPacking skips negative values, so FoR must still win.
        let values: Vec<i8> = (0..4_096)
            .map(|i| {
                if i % 512 == 0 {
                    15
                } else {
                    -100 + (i % 16) as i8
                }
            })
            .collect();
        let input = PrimitiveArray::from_iter(values).into_array();

        let compressor = CascadingCompressor::new(vec![for_scheme, &BitPackingScheme]);
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<FoR>(),
            "expected FoR for negative i8 values with sparse outliers, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_for_v1_does_not_overestimate_with_rare_low_sentinel() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 100,000 i32 rows mostly in 1_000_000..1_000_016 with 10 negative sentinel rows at -5.
        // A sample that misses the sentinels would see 4-bit residuals (~8x) if biased by the
        // sample's own minimum, whereas real V1 encode subtracts -5 and packs 20 bits (~1.6x).
        // Biasing the sample by the global minimum keeps IntDict ahead of FOR_V1.
        let values: Vec<i32> = (0..100_000i32)
            .map(|i| if i < 10 { -5 } else { 1_000_000 + (i % 16) })
            .collect();
        let input = PrimitiveArray::from_iter(values).into_array();

        let compressor = CascadingCompressor::new(vec![&FOR_V1, &IntDictScheme, &BitPackingScheme]);
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            !compressed.is::<FoR>() && !compressed.is_canonical(),
            "expected IntDict rather than FoR for rare low sentinel column, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn test_for_prices_fastlanes_padding_on_short_arrays(
        #[values(&FOR_V1, &FOR_V2)] for_scheme: &'static dyn Scheme,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 10 u64 values take 80 bytes uncompressed, whereas a 1024-padded 4-bit FastLanes block
        // takes 512 + 8 bytes. Sequence must win instead of FoR outscoring it and failing size.
        let input = PrimitiveArray::from_iter(1000u64..1010).into_array();

        let compressor = CascadingCompressor::new(vec![for_scheme, &SequenceScheme]);
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<Sequence>(),
            "expected Sequence, got {}",
            compressed.encoding_id()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_for_v1_succeeds_at_exhausted_cascade_depth() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input =
            PrimitiveArray::from_iter((0..2_048u64).map(|i| 1_000_000 + (i % 16))).into_array();

        // Three burners exhaust `MAX_CASCADE` (3), leaving `allowed_cascading == 0` for FoR.
        // Use `CascadingCompressor::new` directly so `FOR_V1` is not refined to `FOR_V2`.
        let v1_compressor = CascadingCompressor::new(vec![&BURN_1, &BURN_2, &BURN_3, &FOR_V1]);
        let v1_compressed = v1_compressor.compress(&input, &mut ctx)?;
        assert!(
            v1_compressed.is::<FoR>(),
            "expected FoR v1 at exhausted cascade depth, got {}",
            v1_compressed.encoding_id()
        );
        assert!(v1_compressed.nbytes() < input.nbytes() / 4);
        assert_arrays_eq!(v1_compressed, input, &mut ctx);

        // V2 falls back to single-reference FoR.v1 at exhausted cascade depth instead of skipping.
        let v2_compressor = CascadingCompressor::new(vec![&BURN_1, &BURN_2, &BURN_3, &FOR_V2]);
        let v2_compressed = v2_compressor.compress(&input, &mut ctx)?;
        assert!(
            v2_compressed.is::<FoR>() && v2_compressed.as_::<FoR>().blocked_references().is_none(),
            "expected FoR v2 to fall back to global-reference FoR.v1 at exhausted cascade depth, got {}",
            v2_compressed.encoding_id()
        );
        assert!(v2_compressed.nbytes() < input.nbytes() / 4);
        assert_arrays_eq!(v2_compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_direct_for_v2_encode_and_multi_config_cache() -> VortexResult<()> {
        /// Calls `FOR_V2.encode` directly without a prior `FOR_V2.expected_compression_ratio`
        /// pass on the same `ArrayAndStats`.
        #[derive(Debug)]
        struct DirectForV2;

        impl Scheme for DirectForV2 {
            fn scheme_name(&self) -> &'static str {
                "vortex.test.for.direct_v2"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                FOR_V2.matches(canonical)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                FOR_V2.produced_encodings()
            }

            fn num_children(&self) -> usize {
                FOR_V2.num_children()
            }

            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(100.0))
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                compress_ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                FOR_V2.encode(data, compress_ctx, exec_ctx)
            }

            #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
            fn compress(
                &self,
                _compressor: &CascadingCompressor,
                _data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                unimplemented!()
            }
        }

        static DIRECT_FOR_V2: DirectForV2 = DirectForV2;
        static STRICT_FOR_V2: super::FoRScheme =
            super::FoRScheme::v2().with_min_relative_savings(0.99);

        let mut ctx = SESSION.create_execution_ctx();
        let drifting = PrimitiveArray::from_iter(
            (0..8_192u32).map(|i| 1_000_000_000 + (i / 1024) * 1_000_000 + i % 100),
        )
        .into_array();

        // Direct `FOR_V2.encode(...)` without `expected_compression_ratio` still emits FoR.v2.
        let direct = CascadingCompressor::new(vec![&DIRECT_FOR_V2, &BitPackingScheme])
            .compress(&drifting, &mut ctx)?;
        assert!(
            direct.is::<FoR>() && direct.as_::<FoR>().blocked_references().is_some(),
            "direct FOR_V2.encode must emit fastlanes.for.v2 on drifting data, got {}",
            direct.encoding_id()
        );
        assert_arrays_eq!(direct, drifting, &mut ctx);

        // Clustered input falls back to single-reference FoR.v1 on direct `FOR_V2.encode`.
        let clustered =
            PrimitiveArray::from_iter((0..8_192u32).map(|i| 1_000_000 + i % 100)).into_array();
        let direct_clustered = CascadingCompressor::new(vec![&DIRECT_FOR_V2, &BitPackingScheme])
            .compress(&clustered, &mut ctx)?;
        assert!(
            direct_clustered.is::<FoR>()
                && direct_clustered.as_::<FoR>().blocked_references().is_none(),
            "direct FOR_V2.encode should keep FoR.v1 on clustered data"
        );
        assert_arrays_eq!(direct_clustered, clustered, &mut ctx);

        // Evaluating two distinct `FoRScheme` configs on the same `ArrayAndStats` keeps each
        // config's `FoRUseV2Cache` entry independent (strict config's `false` must not clobber
        // `FOR_V2`'s `true`).
        let multi = CascadingCompressor::new(vec![&STRICT_FOR_V2, &FOR_V2, &BitPackingScheme])
            .compress(&drifting, &mut ctx)?;
        assert!(
            multi.is::<FoR>() && multi.as_::<FoR>().blocked_references().is_some(),
            "multi-config compressor must still emit fastlanes.for.v2 for FOR_V2"
        );
        assert_arrays_eq!(multi, drifting, &mut ctx);
        Ok(())
    }
}
