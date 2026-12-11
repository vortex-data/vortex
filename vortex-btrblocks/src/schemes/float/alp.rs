// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! ALP (Adaptive Lossless floating-Point) encoding.

use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPArraySlotsExt;
use vortex_alp::alp_encode;
use vortex_alp::alp_encode_multiplier;
use vortex_alp::estimate_multiplier;
use vortex_alp::float_mult_id;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Primitive;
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
/// is allowed. When `vortex.float_mult` is allowed, non-decimal multipliers are also considered.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ALPScheme;

#[derive(Debug)]
struct PatchedALPScheme;

#[derive(Debug)]
struct FloatMultALPScheme;

#[derive(Debug)]
struct PatchedFloatMultALPScheme;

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

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        match (allowed(&float_patches_id()), allowed(&float_mult_id())) {
            (true, true) => &PatchedFloatMultALPScheme,
            (true, false) => &PatchedALPScheme,
            (false, true) => &FloatMultALPScheme,
            (false, false) => self,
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
        self.encode_patches(data, exec_ctx, false, false)
    }
}

impl ALPScheme {
    fn encode_patches(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
        patched: bool,
        allow_float_mult: bool,
    ) -> VortexResult<Encoded> {
        let primitive = data.array_as_primitive();
        let mut alp_encoded = alp_encode(primitive, None, exec_ctx)?;

        if allow_float_mult {
            let classic_patches = alp_encoded
                .patches()
                .as_ref()
                .map_or(0, |p| p.num_patches());
            let classic_bits = encoded_span_bits(alp_encoded.encoded());

            if (classic_patches > 0 || classic_bits > 0)
                && let Some(multiplier) = estimate_multiplier(primitive, exec_ctx)?
            {
                let candidate = alp_encode_multiplier(primitive, multiplier, exec_ctx)?;
                let cand_patches = candidate.patches().as_ref().map_or(0, |p| p.num_patches());
                let cand_bits = encoded_span_bits(candidate.encoded());

                // Compare total estimated bit cost (encoded integer span + patch storage) and
                // require at least a 5% win so decimal columns stay on frozen `vortex.alp` and
                // slightly fewer patches cannot hide a much wider encoded integer span.
                let classic_cost = alp_estimated_bits(
                    primitive.len(),
                    classic_bits,
                    classic_patches,
                    primitive.ptype(),
                );
                let cand_cost =
                    alp_estimated_bits(primitive.len(), cand_bits, cand_patches, primitive.ptype());
                if cand_cost.saturating_mul(100) < classic_cost.saturating_mul(95) {
                    alp_encoded = candidate;
                }
            }
        }

        let alp_stats = alp_encoded.as_array().statistics().to_owned();
        let scale = alp_encoded.scale();

        let (patches, keep) = KeptPatches::new(
            self,
            1,
            data.array(),
            alp_encoded.patches(),
            patched,
            exec_ctx,
        )?;
        Ok(Encoded::new(
            vec![Child::new(self, 0, alp_encoded.encoded().clone())],
            keep,
            move |children, _| {
                let [encoded] = children.compressed()?;
                let array = patches.build(children, |patches| {
                    Ok(ALP::new_with_scale(encoded, scale, patches).into_array())
                })?;
                array.statistics().set_all(alp_stats);
                Ok(array)
            },
        ))
    }
}

fn alp_estimated_bits(len: usize, span_bits: u32, num_patches: usize, ptype: PType) -> u128 {
    let patch_bits = (ptype.bit_width() + 16) as u128;
    (len as u128) * u128::from(span_bits) + (num_patches as u128) * patch_bits
}

fn encoded_span_bits(encoded: &ArrayRef) -> u32 {
    let Some(prim) = encoded.as_opt::<Primitive>() else {
        return u32::MAX;
    };
    match prim.ptype() {
        PType::I32 => {
            let slice = prim.as_slice::<i32>();
            let Some((&first, rest)) = slice.split_first() else {
                return 0;
            };
            let (min, max) = rest
                .iter()
                .fold((first, first), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            u32::BITS - max.abs_diff(min).leading_zeros()
        }
        PType::I64 => {
            let slice = prim.as_slice::<i64>();
            let Some((&first, rest)) = slice.split_first() else {
                return 0;
            };
            let (min, max) = rest
                .iter()
                .fold((first, first), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            u64::BITS - max.abs_diff(min).leading_zeros()
        }
        _ => u32::MAX,
    }
}

impl Scheme for PatchedALPScheme {
    fn scheme_name(&self) -> &'static str {
        ALPScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        ALPScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        ALPScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![ALP.id(), float_patches_id()]
    }
    fn num_children(&self) -> usize {
        ALPScheme.num_children()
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
        ALPScheme.encode_patches(data, exec_ctx, true, false)
    }
}

impl Scheme for FloatMultALPScheme {
    fn scheme_name(&self) -> &'static str {
        ALPScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        ALPScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        ALPScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![ALP.id(), float_mult_id(), Constant.id()]
    }
    fn num_children(&self) -> usize {
        ALPScheme.num_children()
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
        ALPScheme.encode_patches(data, exec_ctx, false, true)
    }
}

impl Scheme for PatchedFloatMultALPScheme {
    fn scheme_name(&self) -> &'static str {
        ALPScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        ALPScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        ALPScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![ALP.id(), float_mult_id(), float_patches_id()]
    }
    fn num_children(&self) -> usize {
        ALPScheme.num_children()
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
        ALPScheme.encode_patches(data, exec_ctx, true, true)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI as PI_F32;
    use std::f64::consts::PI as PI_F64;

    use rstest::rstest;
    use vortex_alp::ALP;
    use vortex_alp::ALPArrayExt;
    use vortex_alp::ALPScale;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::session::ArraySessionExt;
    use vortex_edition::EDITION_DECLARATIONS;
    use vortex_edition::EDITION_FAMILIES;
    use vortex_edition::EditionSessionExt;
    use vortex_edition::declarations::core::CORE_2026_08_3;
    use vortex_edition::declarations::preview::PREVIEW_2026_11_0;
    use vortex_edition::declarations::unstable::UNSTABLE;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BtrBlocksCompressorBuilder;
    use crate::CompressionSession;

    fn make_session(enable_preview: bool, enable_unstable: bool) -> VortexResult<VortexSession> {
        let session = VortexSession::empty().with::<CompressionSession>();
        vortex_fastlanes::initialize(&session);
        vortex_alp::initialize(&session);
        session.arrays().register(vortex_sparse::Sparse);
        session.arrays().register(Patched);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        if enable_preview {
            session.enable_edition(PREVIEW_2026_11_0)?;
        }
        if enable_unstable {
            session.enable_edition(UNSTABLE)?;
        }
        Ok(session)
    }

    #[rstest]
    #[case::f64_unrestricted(false, false, false, true, true)]
    #[case::f32_unrestricted(true, false, false, true, true)]
    #[case::f64_core(false, false, false, false, false)]
    #[case::f64_preview(false, true, false, false, false)]
    #[case::f64_unstable(false, false, true, false, false)]
    fn alp_scheme_uses_float_mult_only_when_allowed(
        #[case] single: bool,
        #[case] preview: bool,
        #[case] unstable: bool,
        #[case] unrestricted: bool,
        #[case] expect_multiplier: bool,
    ) -> VortexResult<()> {
        let session = make_session(preview, unstable)?;
        let mut ctx = session.create_execution_ctx();
        let builder = BtrBlocksCompressorBuilder::from_session(&session);
        let compressor = if unrestricted {
            builder.unrestricted().build()
        } else {
            builder.build()
        };

        let len = 4096usize;
        let input = if single {
            let mult = 1.0_f32 / 53.0;
            let values: Vec<f32> = (0..len)
                .map(|i| {
                    if i % 50 == 13 {
                        f32::NAN
                    } else if i % 50 == 29 {
                        PI_F32 * (i as f32 + 1.0)
                    } else {
                        (i as f32) * mult
                    }
                })
                .collect();
            PrimitiveArray::from_iter(values).into_array()
        } else {
            let mult = 1.0_f64 / 53.0;
            let values: Vec<f64> = (0..len)
                .map(|i| {
                    if i % 50 == 13 {
                        f64::NAN
                    } else if i % 50 == 29 {
                        PI_F64 * (i as f64 + 1.0)
                    } else {
                        (i as f64) * mult
                    }
                })
                .collect();
            PrimitiveArray::from_iter(values).into_array()
        };

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(compressed, input, &mut ctx);

        let has_multiplier_alp = compressed.depth_first_traversal().any(|node| {
            node.as_opt::<ALP>()
                .is_some_and(|alp| matches!(alp.scale(), ALPScale::Multiplier(_)))
        });
        assert_eq!(
            has_multiplier_alp,
            expect_multiplier,
            "tree:\n{}",
            compressed.display_tree()
        );
        Ok(())
    }

    #[test]
    fn cuda_excludes_float_mult() -> VortexResult<()> {
        let session = make_session(true, true)?;
        let mut ctx = session.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::from_session(&session)
            .unrestricted()
            .only_cuda_compatible()
            .build();
        let mult = 1.0_f64 / 53.0;
        let input =
            PrimitiveArray::from_iter((0..4096).map(|i| ((i % 256) as f64) * mult)).into_array();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert_arrays_eq!(compressed, input, &mut ctx);
        let has_multiplier_alp = compressed.depth_first_traversal().any(|node| {
            node.as_opt::<ALP>()
                .is_some_and(|alp| matches!(alp.scale(), ALPScale::Multiplier(_)))
        });
        assert!(!has_multiplier_alp);
        Ok(())
    }

    #[test]
    fn float_mult_cost_rejects_wider_ints_with_fewer_patches() {
        let len = 65_536;
        let classic = super::alp_estimated_bits(len, 16, 100, super::PType::F64);
        let wider_cand = super::alp_estimated_bits(len, 24, 90, super::PType::F64);
        assert!(wider_cand.saturating_mul(100) >= classic.saturating_mul(95));

        let real_win = super::alp_estimated_bits(len, 16, 2_500, super::PType::F64);
        let classic_heavy_patches = super::alp_estimated_bits(len, 16, 17_000, super::PType::F64);
        assert!(real_win.saturating_mul(100) < classic_heavy_patches.saturating_mul(95));
    }
}
