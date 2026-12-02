// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! ALP (Adaptive Lossless floating-Point) encoding.

use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPArraySlotsExt;
use vortex_alp::alp_encode;
use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::patched::float_patches_id;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::schemes::patches::KeptPatches;

/// ALP (Adaptive Lossless floating-Point) encoding.
///
/// Values ALP cannot encode become patches. They are stored inside the ALP array, or in a
/// `vortex.patched.float` array that wraps it, which [`refine`](Scheme::refine) picks when that ID
/// is allowed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ALPScheme {
    patched: bool,
}

/// The ALP scheme with patches inside the ALP array, the default.
// A constant named like the type keeps `ALPScheme` usable as a value, as for a unit struct.
#[allow(non_upper_case_globals)]
pub const ALPScheme: ALPScheme = ALPScheme { patched: false };

/// The ALP scheme with patches in a `Patched` array around the ALP array.
static ALP_PATCHED: ALPScheme = ALPScheme { patched: true };

impl Scheme for ALPScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.alp"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        if self.patched {
            vec![ALP.id(), float_patches_id()]
        } else {
            // `compress_patches` stores constant patch values as a Constant array.
            vec![ALP.id(), Constant.id()]
        }
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&float_patches_id()) {
            &ALP_PATCHED
        } else {
            &ALPScheme
        }
    }

    /// Children: encoded_ints=0.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // ALP encodes floats as integers. Without integer compression afterward, the encoded ints
        // are the same size.
        if compress_ctx.finished_cascading() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // We don't support ALP for f16.
        if data.array_as_primitive().ptype() == PType::F16 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Children: encoded ints=0, which carry the validity; patches, kept, from 1 on.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let alp_encoded = alp_encode(data.array_as_primitive(), None, exec_ctx)?;
        let alp_stats = alp_encoded.as_array().statistics().to_owned();
        let exponents = alp_encoded.exponents();

        let (patches, keep) = KeptPatches::new(
            self,
            1,
            data.array(),
            alp_encoded.patches(),
            self.patched,
            exec_ctx,
        )?;
        Ok(Encoded::new(
            vec![Child::new(self, 0, alp_encoded.encoded().clone())],
            keep,
            move |children, _| {
                let [encoded] = children.compressed()?;
                let array = patches.build(children, |patches| {
                    Ok(ALP::new(encoded, exponents, patches).into_array())
                })?;
                array.statistics().set_all(alp_stats);
                Ok(array)
            },
        ))
    }
}
