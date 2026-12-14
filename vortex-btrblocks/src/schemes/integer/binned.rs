// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Unified `Pow2` + DP-learned `Explicit` binned wavelet-tree integer compression scheme
//! (`vortex.int.binned`).

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_compressor::scheme::CompressionEstimate;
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
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        super::super::binned_estimate(data, compress_ctx)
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
        // A sample can miss a negative value. Check the cached column minimum
        // before choosing Pow2 so genuine encoder errors propagate.
        let pow2 = strategy == BinnedIntStrategy::Pow2
            && (!prim.ptype().is_signed_int()
                || !data.integer_stats(exec_ctx).erased().min_is_negative());
        Encoded::of_leaf(data.array().clone(), move |input, exec_ctx| {
            let prim = input
                .as_opt::<Primitive>()
                .vortex_expect("compressing validity keeps a primitive leaf primitive");
            let encoded = if pow2 {
                Binned::encode_pow2(prim, exec_ctx)?
            } else {
                Binned::encode(prim, exec_ctx)?
            };
            Ok(encoded.into_array())
        })
    }
}
