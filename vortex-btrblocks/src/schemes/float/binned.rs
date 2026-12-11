// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DP-learned binned wavelet-tree float compression scheme (`vortex.float.binned`).

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::Binned;
use vortex_pivco::binned_id;
use vortex_pivco::estimate_learned_f32_bpv;
use vortex_pivco::estimate_learned_f64_bpv;
use vortex_pivco::pivco_id;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

const MIN_BINNED_LEN: usize = 1024;
const MIN_RATIO_DENOMINATOR_BPV: f64 = 0.05;

/// DP-learned binned wavelet-tree float compression scheme (`vortex.float.binned`).
///
/// Compresses `f32` and `f64` arrays via order-preserving float-to-uint bijection, optional
/// `FloatQuant` trailing-zero shift, a sampled DP bin table, `vortex.pivco` (`PHA` / auto-promoted
/// `OP-PHA`) bin IDs, and 4-way interleaved `raw_bits`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BinnedFloatScheme;

impl Scheme for BinnedFloatScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.binned"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![binned_id(), pivco_id()]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if data.array_len() < MIN_BINNED_LEN {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let ptype = data.array_as_primitive().ptype();
        if !matches!(ptype, PType::F32 | PType::F64) {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |_compressor, data, best_so_far, _compress_ctx, exec_ctx| {
                if matches!(best_so_far, Some(EstimateScore::ZeroBytes)) {
                    return Ok(EstimateVerdict::Skip);
                }
                let prim = data.array_as_primitive();
                let full_width = prim.ptype().bit_width() as f64;
                let validity = prim.validity()?;
                let mask = validity.execute_mask(prim.len(), exec_ctx)?;
                let est_bpv = match prim.ptype() {
                    PType::F64 => estimate_learned_f64_bpv(prim.as_slice::<f64>(), &mask),
                    PType::F32 => estimate_learned_f32_bpv(prim.as_slice::<f32>(), &mask),
                    _ => None,
                };
                let Some(bpv) = est_bpv else {
                    return Ok(EstimateVerdict::Skip);
                };
                if bpv >= full_width * 0.85 {
                    return Ok(EstimateVerdict::Skip);
                }
                let validity_bpv = if matches!(validity, Validity::Array(_)) {
                    1.0
                } else {
                    0.0
                };
                let ratio = (full_width + validity_bpv)
                    / (bpv + validity_bpv).max(MIN_RATIO_DENOMINATOR_BPV);
                if best_so_far
                    .and_then(EstimateScore::finite_ratio)
                    .is_some_and(|best| {
                        let best_bpv = (full_width + validity_bpv) / best;
                        let total_bpv = bpv + validity_bpv;
                        best_bpv - total_bpv < 1.0 || total_bpv > best_bpv * 0.85
                    })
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
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Encoded::of_leaf(data.array().clone(), |input, exec_ctx| {
            let prim = input
                .as_opt::<Primitive>()
                .vortex_expect("compressing validity keeps a primitive leaf primitive");
            Ok(Binned::encode(prim, exec_ctx)?.into_array())
        })
    }
}
