// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DP-learned binned wavelet-tree float compression scheme (`vortex.float.binned`).

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::PType;
use vortex_binned::Binned;
use vortex_binned::binned_id;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::pivco_id;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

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
        matches!(
            canonical.dtype(),
            vortex_array::dtype::DType::Primitive(PType::F32 | PType::F64, _)
        )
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
