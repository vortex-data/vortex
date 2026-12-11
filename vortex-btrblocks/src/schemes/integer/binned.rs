// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Unified `Pow2` + DP-learned `Explicit` binned wavelet-tree integer compression scheme
//! (`vortex.int.binned`).

use std::cell::Cell;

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
use vortex_pivco::BinnedIntStrategy;
use vortex_pivco::binned_id;
use vortex_pivco::estimate_int_binned_bpv;
use vortex_pivco::pivco_id;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

const MIN_BINNED_LEN: usize = 1024;
const MIN_RATIO_DENOMINATOR_BPV: f64 = 0.05;

/// Unified binned wavelet-tree integer compression scheme (`vortex.int.binned`).
///
/// Evaluates both implicit `Pow2` bins (0 table bytes in metadata, non-negative values) and
/// sampled DP-learned `Explicit` bins (supporting negative values, clusters, and heavy hitters),
/// emitting a `vortex.binned` array backed by a `vortex.pivco` `bin_ids` child.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BinnedIntScheme;

impl Scheme for BinnedIntScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.binned"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        // `u8` is handled directly by `PivcoScheme` with zero remainder bits.
        canonical.dtype().is_int() && canonical.dtype().as_ptype() != PType::U8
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

        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |_compressor, data, best_so_far, _compress_ctx, exec_ctx| {
                if matches!(best_so_far, Some(EstimateScore::ZeroBytes)) {
                    return Ok(EstimateVerdict::Skip);
                }
                let prim = data.array_as_primitive();
                let full_width = prim.ptype().bit_width() as f64;
                let validity = prim.validity()?;
                let mask = validity.execute_mask(prim.len(), exec_ctx)?;
                let Some(est) = estimate_int_binned_bpv(prim, &mask) else {
                    return Ok(EstimateVerdict::Skip);
                };
                let bpv = est.bpv;
                if bpv >= full_width * 0.85 {
                    return Ok(EstimateVerdict::Skip);
                }
                if est
                    .dict_bpv
                    .is_some_and(|dict_bpv| dict_bpv - bpv < 1.0 || bpv > dict_bpv * 0.80)
                {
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
                        best_bpv - total_bpv < 1.0 || total_bpv > best_bpv * 0.80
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
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let prim = data.array_as_primitive();
        let mask = prim.validity()?.execute_mask(prim.len(), exec_ctx)?;
        let strategy = estimate_int_binned_bpv(prim, &mask)
            .map_or(BinnedIntStrategy::Explicit, |est| est.strategy);
        let chosen = Cell::new(strategy);
        Encoded::of_leaf(data.array().clone(), move |input, exec_ctx| {
            let prim = input
                .as_opt::<Primitive>()
                .vortex_expect("compressing validity keeps a primitive leaf primitive");
            let encoded = match chosen.get() {
                BinnedIntStrategy::Pow2 => Binned::encode_pow2(prim, exec_ctx)
                    .or_else(|_| Binned::encode(prim, exec_ctx))?,
                BinnedIntStrategy::Explicit => Binned::encode(prim, exec_ctx)?,
            };
            Ok(encoded.into_array())
        })
    }
}
