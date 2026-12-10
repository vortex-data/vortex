// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lossless FloatMult split for exact-multiple `f32` and `f64` values.

use vortex_array::ArrayId;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::PType;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_float_mult::FloatMult;
use vortex_float_mult::FloatMultArraySlotsExt;
use vortex_float_mult::estimate_float_mult_constant_base;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;

const SAMPLE_RUNS: usize = 16;
const SAMPLE_RUN_LEN: usize = 128;
const SELECTION_PENALTY: f64 = 0.85;
const MIN_ESTIMATED_RATIO: f64 = 1.50;
const MIN_WIN_OVER_INCUMBENT: f64 = 1.05;
const MAX_F32_PRIMARY_BIT_WIDTH: u32 = 17;
const MAX_F64_PRIMARY_BIT_WIDTH: u32 = 36;

/// FloatMult split with normal BtrBlocks compression for an integer latent child.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FloatMultScheme;

/// Default static instance of [`FloatMultScheme`].
pub static FLOAT_MULT_SCHEME: FloatMultScheme = FloatMultScheme;

impl Scheme for FloatMultScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.float_mult"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
            && matches!(canonical.dtype().as_ptype(), PType::F32 | PType::F64)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![FloatMult.id()]
    }

    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let primitive = data.array_as_primitive();
        if compress_ctx.finished_cascading()
            || !matches!(primitive.ptype(), PType::F32 | PType::F64)
            || primitive.len() < SAMPLE_RUN_LEN
        {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            |compressor, data, best_so_far, compress_ctx, exec_ctx| {
                let sample = sample_primitive(data.array_as_primitive(), exec_ctx)?;
                let Some(base) = estimate_float_mult_constant_base(sample.as_view()) else {
                    return Ok(EstimateVerdict::Skip);
                };
                let Some(encoded) =
                    FloatMult::from_primitive_constant_secondary(sample.as_view(), base)?
                else {
                    return Ok(EstimateVerdict::Skip);
                };
                let max_primary_bit_width = match sample.ptype() {
                    PType::F32 => MAX_F32_PRIMARY_BIT_WIDTH,
                    PType::F64 => MAX_F64_PRIMARY_BIT_WIDTH,
                    _ => return Ok(EstimateVerdict::Skip),
                };
                if primary_bit_width(encoded.primary().as_::<Primitive>()) > max_primary_bit_width {
                    return Ok(EstimateVerdict::Skip);
                }
                let compressed_primary = compressor.compress_child(
                    encoded.primary(),
                    &compress_ctx,
                    FloatMultScheme.id(),
                    0,
                    exec_ctx,
                )?;
                let candidate = FloatMult::try_new(
                    compressed_primary,
                    encoded.secondary().cloned(),
                    sample.ptype(),
                    base,
                )?;
                let after_nbytes = candidate.nbytes();
                if after_nbytes == 0 {
                    return Ok(EstimateVerdict::Skip);
                }
                let ratio = sample.nbytes() as f64 / after_nbytes as f64 * SELECTION_PENALTY;
                if ratio < MIN_ESTIMATED_RATIO {
                    return Ok(EstimateVerdict::Skip);
                }
                let incumbent = best_so_far.and_then(EstimateScore::finite_ratio);
                if incumbent.is_some_and(|best| ratio < best * MIN_WIN_OVER_INCUMBENT) {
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
        let primitive = data.array_as_primitive();
        let sample = sample_primitive(primitive, exec_ctx)?;
        let Some(base) = estimate_float_mult_constant_base(sample.as_view()) else {
            return Ok(Encoded::leaf(primitive.array().clone()));
        };
        let Some(encoded) = FloatMult::from_primitive_constant_secondary(primitive, base)? else {
            return Ok(Encoded::leaf(primitive.array().clone()));
        };
        let ptype = primitive.ptype();
        Ok(Encoded::new(
            vec![Child::new(self, 0, encoded.primary().clone())],
            Vec::new(),
            move |children, _| {
                let [compressed_primary] = children.compressed()?;
                Ok(FloatMult::try_new(compressed_primary, None, ptype, base)?.into_array())
            },
        ))
    }
}

fn primary_bit_width(primary: ArrayView<'_, Primitive>) -> u32 {
    if primary.is_empty() {
        return 0;
    }
    match primary.ptype() {
        PType::U32 => {
            let (minimum, maximum) = primary
                .as_slice::<u32>()
                .iter()
                .copied()
                .fold((u32::MAX, u32::MIN), |(minimum, maximum), value| {
                    (minimum.min(value), maximum.max(value))
                });
            u32::BITS - (maximum - minimum).leading_zeros()
        }
        PType::U64 => {
            let (minimum, maximum) = primary
                .as_slice::<u64>()
                .iter()
                .copied()
                .fold((u64::MAX, u64::MIN), |(minimum, maximum), value| {
                    (minimum.min(value), maximum.max(value))
                });
            u64::BITS - (maximum - minimum).leading_zeros()
        }
        _ => unreachable!(),
    }
}

fn sample_primitive(
    primitive: ArrayView<'_, Primitive>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let sample_len = SAMPLE_RUNS * SAMPLE_RUN_LEN;
    if primitive.len() <= sample_len {
        return primitive
            .array()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx);
    }

    let validity = primitive
        .validity()?
        .execute_mask(primitive.len(), exec_ctx)?;
    macro_rules! sample {
        ($T:ty) => {{
            let values = primitive.as_slice::<$T>();
            let mut sample = Vec::with_capacity(sample_len);
            for run_index in 0..SAMPLE_RUNS {
                let partition_start = run_index * primitive.len() / SAMPLE_RUNS;
                let next_partition = (run_index + 1) * primitive.len() / SAMPLE_RUNS;
                let start =
                    partition_start + (next_partition - partition_start - SAMPLE_RUN_LEN) / 2;
                sample.extend(
                    (start..start + SAMPLE_RUN_LEN)
                        .map(|index| validity.value(index).then_some(values[index])),
                );
            }
            PrimitiveArray::from_option_iter(sample)
        }};
    }
    Ok(match primitive.ptype() {
        PType::F32 => sample!(f32),
        PType::F64 => sample!(f64),
        _ => unreachable!(),
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_edition::EDITION_DECLARATIONS;
    use vortex_edition::EDITION_FAMILIES;
    use vortex_edition::EditionSessionExt;
    use vortex_edition::declarations::core::CORE_2026_08_3;
    use vortex_edition::declarations::preview::PREVIEW_2026_11_0;
    use vortex_edition::declarations::unstable::UNSTABLE;
    use vortex_error::VortexResult;
    use vortex_float_mult::FloatMult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::BtrBlocksCompressorBuilder;
    use crate::CompressionSession;

    fn edition_session(preview: bool, unstable: bool) -> VortexResult<VortexSession> {
        let session = VortexSession::empty().with::<CompressionSession>();
        vortex_alp::initialize(&session);
        vortex_fastlanes::initialize(&session);
        vortex_float_mult::initialize(&session);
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
        if preview {
            session.enable_edition(PREVIEW_2026_11_0)?;
        }
        if unstable {
            session.enable_edition(UNSTABLE)?;
        }
        Ok(session)
    }

    #[rstest]
    #[case::div_53(53_u16)]
    #[case::div_3(3_u16)]
    fn unstable_compresses_non_pow10_f32_and_f64(#[case] divisor: u16) -> VortexResult<()> {
        let session = edition_session(false, true)?;
        let mut ctx = session.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::from_session(&session).build();
        let f32_step = 1.0_f32 / f32::from(divisor);
        let f64_step = 1.0_f64 / f64::from(divisor);

        let f32_values: Vec<f32> = (0..4_096)
            .map(|i| ((i * 37) % 1_000) as f32 * f32_step)
            .collect();
        let f32_array = PrimitiveArray::from_iter(f32_values).into_array();
        let f32_compressed = compressor.compress(&f32_array, &mut ctx)?;
        assert!(
            f32_compressed.is::<FloatMult>(),
            "expected FloatMult for f32 k/{divisor}, got {}",
            f32_compressed.encoding_id()
        );
        assert!(f32_compressed.nbytes() < f32_array.nbytes());
        assert_arrays_eq!(f32_compressed, f32_array, &mut ctx);

        let f64_values: Vec<f64> = (0..4_096)
            .map(|i| f64::from((i * 37) % 1_000) * f64_step)
            .collect();
        let f64_array = PrimitiveArray::from_iter(f64_values).into_array();
        let f64_compressed = compressor.compress(&f64_array, &mut ctx)?;
        assert!(
            f64_compressed.is::<FloatMult>(),
            "expected FloatMult for f64 k/{divisor}, got {}",
            f64_compressed.encoding_id()
        );
        assert!(f64_compressed.nbytes() < f64_array.nbytes());
        assert_arrays_eq!(f64_compressed, f64_array, &mut ctx);

        Ok(())
    }

    #[rstest]
    #[case::core(false)]
    #[case::preview(true)]
    fn excluded_without_unstable_edition(#[case] preview: bool) -> VortexResult<()> {
        let session = edition_session(preview, false)?;
        let mut ctx = session.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::from_session(&session).build();

        let values: Vec<f64> = (0..4_096)
            .map(|i| ((i * 37) % 1_000) as f64 * (1.0 / 53.0))
            .collect();
        let array = PrimitiveArray::from_iter(values).into_array();
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(
            !compressed.is::<FloatMult>(),
            "FloatMult must not be emitted outside Edition::Unstable"
        );
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn candidate_never_increases_noisy_value_size() -> VortexResult<()> {
        let session = edition_session(false, true)?;
        let mut ctx = session.create_execution_ctx();
        let values = (0u32..65_536)
            .map(|index| f32::from_bits(0x3f80_0000 | index.wrapping_mul(7_919) & 0x007f_ffff))
            .collect::<Vec<_>>();
        let original = PrimitiveArray::from_iter(values).into_array();
        let baseline = BtrBlocksCompressorBuilder::from_session(&session)
            .exclude_schemes([FloatMultScheme.id()])
            .build()
            .compress(&original, &mut ctx)?;
        let candidate = BtrBlocksCompressorBuilder::from_session(&session)
            .build()
            .compress(&original, &mut ctx)?;
        assert!(
            candidate.nbytes() <= baseline.nbytes(),
            "FloatMult candidate uses {} bytes and baseline uses {} bytes",
            candidate.nbytes(),
            baseline.nbytes()
        );
        assert_arrays_eq!(candidate, original, &mut ctx);
        Ok(())
    }
}
