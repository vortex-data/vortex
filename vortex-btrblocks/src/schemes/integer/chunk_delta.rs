// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Composable lag-1 chunked delta integer scheme (`vortex.int.chunk_delta`).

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
use vortex_error::VortexResult;
use vortex_fastlanes::ChunkDelta;
use vortex_fastlanes::ChunkDeltaArraySlotsExt;
use vortex_fastlanes::FL_CHUNK_SIZE;

use super::DeltaScheme;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;

/// Minimum length before ChunkDelta is worth considering.
const MIN_CHUNK_DELTA_LEN: usize = 256;

/// Number of aligned 1,024-value chunks to sample for cascade estimation.
const SAMPLE_CHUNKS: u32 = 8;

/// Small multiplicative penalty (5%) so ChunkDelta only wins when it meaningfully improves
/// compression over FoR/BitPacking, paying for its lag-1 prefix-sum decode pass.
const CHUNK_DELTA_PENALTY: f64 = 0.95;

/// Composable lag-1 chunked delta scheme.
///
/// Emits raw wrapping lag-1 deltas per 1,024-value chunk and cascades both `bases` and `deltas`
/// through the full BtrBlocks compressor (`FoR.v2(BitPacked)`, `ZigZag`, `RunEnd`, `Dict`, etc.).
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct ChunkDeltaScheme;

impl Scheme for ChunkDeltaScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.chunk_delta"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![ChunkDelta.id()]
    }

    fn num_children(&self) -> usize {
        2
    }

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

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![
            AncestorExclusion {
                ancestor: IntDictScheme.id(),
                children: ChildSelection::All,
            },
            AncestorExclusion {
                ancestor: FloatDictScheme.id(),
                children: ChildSelection::All,
            },
            AncestorExclusion {
                ancestor: StringDictScheme.id(),
                children: ChildSelection::All,
            },
            AncestorExclusion {
                ancestor: BinaryDictScheme.id(),
                children: ChildSelection::All,
            },
            AncestorExclusion {
                ancestor: DecimalDictScheme.id(),
                children: ChildSelection::All,
            },
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if compress_ctx.finished_cascading() || data.array_len() < MIN_CHUNK_DELTA_LEN {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let scheme_id = self.id();
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, best_so_far, ctx, exec_ctx| {
                let sampled = if ctx.is_sample() {
                    None
                } else {
                    sample_aligned_chunks(data.array(), FL_CHUNK_SIZE, SAMPLE_CHUNKS)
                };
                let sample_arr = sampled.unwrap_or_else(|| data.array().clone());
                let raw_nbytes = sample_arr.nbytes() as f64;
                if raw_nbytes == 0.0 {
                    return Ok(EstimateVerdict::Skip);
                }

                let primitive = sample_arr.clone().execute::<PrimitiveArray>(exec_ctx)?;
                let encoded = ChunkDelta::compress(&primitive)?;

                let compressed_bases = compressor.compress_child(
                    encoded.bases(),
                    &ctx,
                    scheme_id,
                    0,
                    exec_ctx,
                )?;
                let compressed_deltas = compressor.compress_child(
                    encoded.deltas(),
                    &ctx,
                    scheme_id,
                    1,
                    exec_ctx,
                )?;

                let total_nbytes =
                    (compressed_bases.nbytes() + compressed_deltas.nbytes()).max(1) as f64;
                let baseline =
                    compressor.compress_child(&sample_arr, &ctx, scheme_id, 0, exec_ctx)?;
                let baseline_nbytes = baseline.nbytes().max(1) as f64;
                if total_nbytes >= baseline_nbytes * CHUNK_DELTA_PENALTY {
                    return Ok(EstimateVerdict::Skip);
                }
                let ratio = (raw_nbytes / total_nbytes) * CHUNK_DELTA_PENALTY;

                if best_so_far
                    .and_then(EstimateScore::finite_ratio)
                    .is_some_and(|best| ratio <= best)
                {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(ratio))
            },
        )))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let primitive = data.array().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let len = primitive.len();
        let validity = primitive.validity()?;
        let encoded = ChunkDelta::compress(&primitive)?;
        let bases = encoded.bases().clone();
        let deltas = encoded.deltas().clone();

        Ok(Encoded::new(
            vec![Child::new(self, 0, bases), Child::new(self, 1, deltas)],
            Vec::new(),
            move |children, _| {
                let [bases, deltas] = children.compressed()?;
                ChunkDelta::try_new(bases, deltas, children.validity()?, 0, len)
                    .map(IntoArray::into_array)
            },
        )
        .with_validity(validity))
    }
}
