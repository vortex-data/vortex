// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! ALP (Adaptive Lossless floating-Point) encoding.

use std::sync::Arc;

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
pub struct ALPScheme;

#[derive(Debug)]
struct PatchedALPScheme;

impl Scheme for ALPScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.alp"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        // `compress_patches` stores constant patch values as a Constant array.
        vec![ALP.id(), Constant.id()]
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> Option<Arc<dyn Scheme>> {
        Some(if allowed(&float_patches_id()) {
            Arc::new(PatchedALPScheme)
        } else {
            Arc::new(ALPScheme)
        })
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

    /// Children: encoded ints=0, which carry the validity; patches from 1 on.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        self.encode_patches(data, exec_ctx, false)
    }
}

impl ALPScheme {
    fn encode_patches(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
        patched: bool,
    ) -> VortexResult<Encoded> {
        let alp_encoded = alp_encode(data.array_as_primitive(), None, exec_ctx)?;
        let alp_stats = alp_encoded.as_array().statistics().to_owned();
        let exponents = alp_encoded.exponents();

        let (patches, children) = KeptPatches::new(
            self,
            1,
            data.array(),
            alp_encoded.patches(),
            patched,
            exec_ctx,
        )?;
        let mut compress = vec![Child::new(self, 0, alp_encoded.encoded().clone())];
        compress.extend(children.compress);
        Ok(Encoded::new(compress, children.keep, move |children, _| {
            let [encoded] = children.compressed()?;
            let array = patches.build(children, |patches| {
                Ok(ALP::new(encoded, exponents, patches).into_array())
            })?;
            array.statistics().set_all(alp_stats);
            Ok(array)
        }))
    }
}

impl Scheme for PatchedALPScheme {
    fn scheme_name(&self) -> &'static str {
        ALPScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        ALPScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> Option<Arc<dyn Scheme>> {
        ALPScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![ALP.id(), float_patches_id()]
    }
    /// Children: encoded_ints=0, patch values=1.
    fn num_children(&self) -> usize {
        2
    }
    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        ALPScheme.expected_compression_ratio(data, ctx, exec_ctx)
    }
    fn encode(
        &self,
        data: &ArrayAndStats,
        _ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        ALPScheme.encode_patches(data, exec_ctx, true)
    }
}
