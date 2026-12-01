// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lossless floating-point width-narrowing scheme backed by [`WidenArray`].
//!
//! Narrowing an `f64` column whose valid values all round-trip bit-for-bit through `f32` (or
//! narrowing `f64`/`f32` through `f16`) halves or quarters raw storage and lets child float
//! schemes such as `ALP` and `ALPRD` operate at the narrower width without losing a single bit.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::widen::encode::narrow_float_values;
use vortex_array::arrays::widen::encode::narrowest_float_ptype;
use vortex_array::dtype::PType;
use vortex_compressor::sample_aligned_chunks;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::float::FloatDictScheme;
use crate::schemes::float::FloatRLEScheme;

/// Cached narrowest fitting width computed during estimation so [`FloatWidenScheme::compress`]
/// avoids re-scanning the full array.
#[derive(Debug, Clone, Copy)]
struct NarrowestFloatTarget(Option<PType>);

const SAMPLE_CHUNK_LEN: usize = 1024;
const SAMPLE_CHUNK_COUNT: u32 = 2;

fn candidate_targets(source: PType, narrowest: PType) -> &'static [PType] {
    // When an `f64` array fits both `f16` and `f32`, compare both compressed children because
    // `ALP` and `ALPRD` skip `f16` and may compress `f32` smaller than raw `f16`.
    match (source, narrowest) {
        (PType::F64, PType::F16) => &[PType::F16, PType::F32],
        (_, PType::F16) => &[PType::F16],
        (_, PType::F32) => &[PType::F32],
        _ => &[],
    }
}

fn compress_with_candidates(
    compressor: &CascadingCompressor,
    primitive: &PrimitiveArray,
    mask: &Mask,
    candidates: &[PType],
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut best: Option<ArrayRef> = None;
    for &target in candidates {
        let narrowed = narrow_float_values(primitive, target, mask)?;
        let logical_dtype = primitive.dtype().clone();
        let encoded = Encoded::new(
            vec![Child::new(&FloatWidenScheme, 0, narrowed.into_array())],
            Vec::new(),
            move |children, _| {
                let [values] = children.compressed()?;
                Ok(WidenArray::try_new(values, logical_dtype)?.into_array())
            },
        );
        let candidate =
            compressor.compress_encoded(FloatWidenScheme.id(), encoded, &compress_ctx, exec_ctx)?;
        if best
            .as_ref()
            .is_none_or(|current| candidate.nbytes() < current.nbytes())
        {
            best = Some(candidate);
        }
    }

    Ok(best.unwrap_or_else(|| primitive.clone().into_array()))
}

/// Lossless floating-point narrowing scheme (`f64 -> f32/f16`, `f32 -> f16`).
///
/// Produces `vortex.widen` wire nodes, which belong to the `preview2026.11.0` edition; builders
/// whose allowed encodings do not include `vortex.widen` (or CUDA presets) drop this scheme.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FloatWidenScheme;

impl Scheme for FloatWidenScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.widen"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Widen.id()]
    }

    /// Children: narrowed values = 0.
    fn num_children(&self) -> usize {
        1
    }

    /// Keep `Dict` and `RLE` at the root rather than under `Widen`.
    ///
    /// Leaving `Dict` at the root preserves DuckDB exporter and dict-layout fast paths; `Dict`
    /// and `RLE` still compress their values children through `FloatWidenScheme` when beneficial.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![
            DescendantExclusion {
                excluded: FloatDictScheme.id(),
                children: ChildSelection::All,
            },
            DescendantExclusion {
                excluded: FloatRLEScheme.id(),
                children: ChildSelection::All,
            },
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let primitive = data.array_as_primitive().into_owned();
        if primitive.ptype() == PType::F16 || primitive.is_empty() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let Ok(mask) = primitive
            .validity()
            .and_then(|v| v.execute_mask(primitive.len(), exec_ctx))
        else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };
        if matches!(mask, Mask::AllFalse(_)) {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // `narrowest_float_ptype` exits on the first non-fitting 64-element chunk for general
        // columns and confirms 100% full-array bit-exact fit before returning a target.
        let Some(narrowest) = data
            .get_or_insert_with(|| NarrowestFloatTarget(narrowest_float_ptype(&primitive, &mask)))
            .0
        else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };

        // Use a callback so the sampled estimate reuses the full-array `narrowest` target rather
        // than re-deriving a narrower target (such as `f16`) from a sample that misses an
        // `f32`-only outlier.
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, _best_so_far, compress_ctx, exec_ctx| {
                let (sample, sample_ctx) =
                    match sample_aligned_chunks(data.array(), SAMPLE_CHUNK_LEN, SAMPLE_CHUNK_COUNT)
                    {
                        Some(sample) => (sample, compress_ctx.with_sampling()),
                        None => (data.array().clone(), compress_ctx),
                    };
                let sample_before = uncompressed_size_in_bytes(&sample, exec_ctx)?;
                if sample_before == 0 {
                    return Ok(EstimateVerdict::Skip);
                }
                let sample_primitive = sample.execute::<PrimitiveArray>(exec_ctx)?;
                let sample_mask = sample_primitive
                    .validity()?
                    .execute_mask(sample_primitive.len(), exec_ctx)?;
                if matches!(sample_mask, Mask::AllFalse(_)) {
                    return Ok(EstimateVerdict::Skip);
                }
                let candidates = candidate_targets(sample_primitive.ptype(), narrowest);
                let compressed = compress_with_candidates(
                    compressor,
                    &sample_primitive,
                    &sample_mask,
                    candidates,
                    sample_ctx,
                    exec_ctx,
                )?;
                let sample_after = compressed.nbytes();
                if sample_after == 0 {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(
                    sample_before as f64 / sample_after as f64,
                ))
            },
        )))
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let primitive = data.array_as_primitive().into_owned();
        let mask = primitive
            .validity()?
            .execute_mask(primitive.len(), exec_ctx)?;
        let Some(narrowest) = data
            .get_or_insert_with(|| NarrowestFloatTarget(narrowest_float_ptype(&primitive, &mask)))
            .0
        else {
            return Ok(data.array().clone());
        };

        let candidates = candidate_targets(primitive.ptype(), narrowest);
        compress_with_candidates(
            compressor,
            &primitive,
            &mask,
            candidates,
            compress_ctx,
            exec_ctx,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Widen;
    use vortex_array::arrays::widen::WidenArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::half::f16;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::FloatWidenScheme;
    use crate::BtrBlocksCompressor;
    use crate::BtrBlocksCompressorBuilder;
    use crate::ChildDecision;
    use crate::ChildPolicy;
    use crate::ChildRequest;
    use crate::CompressionSession;
    use crate::SchemeExt;
    use crate::schemes::float::ALPRDScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty().with::<CompressionSession>();
        vortex_array::initialize(&session);
        session
    });

    fn unrestricted_compressor() -> BtrBlocksCompressor {
        BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build()
    }

    /// Deterministic pseudorandom f32-exact values widened to f64 (modeled after OpenAI embeddings
    /// stored as f64) so ALP cannot exploit small decimal scale and ALPRD+Widen wins decisively.
    fn pseudo_random_f32_in_f64(len: usize) -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5_f32;
                f64::from(u)
            })
            .collect()
    }

    /// Deterministic diverse finite f16 bit patterns.
    fn pseudo_random_f16(len: usize) -> Vec<f16> {
        let mut state = 0x1234_5678u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let exp = u16::try_from((state >> 24) % 28 + 1).unwrap_or(1);
                let mant = (state & 0x03ff) as u16;
                let sign = ((state >> 31) as u16) << 15;
                f16::from_bits(sign | (exp << 10) | mant)
            })
            .collect()
    }

    fn assert_bit_exact_f64(
        actual: &ArrayRef,
        expected: &PrimitiveArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let actual_prim = actual.clone().execute::<PrimitiveArray>(ctx)?;
        assert_arrays_eq!(actual_prim, expected, ctx);
        let mask = expected.validity()?.execute_mask(expected.len(), ctx)?;
        let actual_slice = actual_prim.as_slice::<f64>();
        let expected_slice = expected.as_slice::<f64>();
        mask.to_bit_buffer().for_each_set_index(|i| {
            assert_eq!(
                actual_slice[i].to_bits(),
                expected_slice[i].to_bits(),
                "bit mismatch at row {i}"
            );
        });
        Ok(())
    }

    #[test]
    fn compresses_f32_and_f16_exact_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // f32-exact f64 beats compressing without Widen and preserves special values bit-for-bit.
        let mut values = pseudo_random_f32_in_f64(8192);
        values[0] = -0.0_f64;
        values[1] = 0.0_f64;
        values[2] = f64::INFINITY;
        values[3] = f64::NEG_INFINITY;
        values[4] = f64::NAN;
        let input = PrimitiveArray::from_iter(values);

        let without_widen = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .exclude_schemes([FloatWidenScheme.id()])
            .build()
            .compress(&input.clone().into_array(), &mut ctx)?;
        let with_widen =
            unrestricted_compressor().compress(&input.clone().into_array(), &mut ctx)?;
        assert_eq!(
            with_widen.as_::<Widen>().values().dtype().as_ptype(),
            PType::F32
        );
        assert!(with_widen.nbytes() < without_widen.nbytes());
        assert_bit_exact_f64(&with_widen, &input, &mut ctx)?;

        // f16-exact f64 narrows to f16; an unsampled trailing f32 outlier falls back to f32.
        let f16_in_f64 =
            PrimitiveArray::from_iter(pseudo_random_f16(4096).into_iter().map(f16::to_f64));
        let compressed_f16 =
            unrestricted_compressor().compress(&f16_in_f64.clone().into_array(), &mut ctx)?;
        assert_eq!(
            compressed_f16.as_::<Widen>().values().dtype().as_ptype(),
            PType::F16
        );
        assert_bit_exact_f64(&compressed_f16, &f16_in_f64, &mut ctx)?;

        let mut trailing: Vec<f64> = pseudo_random_f16(16_384)
            .into_iter()
            .map(f16::to_f64)
            .collect();
        trailing.push(f64::from(100_000.25_f32));
        let trailing_input = PrimitiveArray::from_iter(trailing);
        let trailing_compressed =
            unrestricted_compressor().compress(&trailing_input.clone().into_array(), &mut ctx)?;
        assert_eq!(
            trailing_compressed
                .as_::<Widen>()
                .values()
                .dtype()
                .as_ptype(),
            PType::F32
        );
        assert_bit_exact_f64(&trailing_compressed, &trailing_input, &mut ctx)?;

        Ok(())
    }

    #[test]
    fn skips_unnarrowable_and_ignores_null_garbage() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        for outlier in [0.1_f64, f64::from_bits(0x7ff0_0000_2000_0000), -f64::NAN] {
            let mut values = pseudo_random_f32_in_f64(4096);
            values[77] = outlier;
            let input = PrimitiveArray::from_iter(values);
            let compressed =
                unrestricted_compressor().compress(&input.clone().into_array(), &mut ctx)?;
            assert!(!compressed.is::<Widen>());
            assert_bit_exact_f64(&compressed, &input, &mut ctx)?;
        }

        let mut values = pseudo_random_f32_in_f64(4096);
        let mut valid = vec![true; values.len()];
        for i in (0..values.len()).step_by(13) {
            values[i] = 0.1_f64;
            valid[i] = false;
        }
        let input = PrimitiveArray::new(Buffer::from(values), Validity::from_iter(valid));
        let compressed =
            unrestricted_compressor().compress(&input.clone().into_array(), &mut ctx)?;
        assert!(compressed.is::<Widen>());
        assert_bit_exact_f64(&compressed, &input, &mut ctx)?;

        Ok(())
    }

    #[test]
    fn does_not_crowd_out_better_schemes_on_uniform_or_null_samples() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let mut two_run_values = vec![1.0_f32; 11_264];
        two_run_values.extend(std::iter::repeat_n(2.0_f32, 1_023));
        let two_run = PrimitiveArray::from_iter(two_run_values);
        let compressed =
            unrestricted_compressor().compress(&two_run.clone().into_array(), &mut ctx)?;
        assert!(!compressed.is::<Widen>());
        assert_arrays_eq!(compressed, two_run, &mut ctx);

        let null_prefix = PrimitiveArray::from_option_iter(
            std::iter::repeat_n(None::<f32>, 3_072)
                .chain(std::iter::repeat_n(Some(1.0_f32), 511))
                .chain(std::iter::repeat_n(Some(2.0_f32), 512)),
        );
        let compressed =
            unrestricted_compressor().compress(&null_prefix.clone().into_array(), &mut ctx)?;
        assert!(!compressed.is::<Widen>() && !compressed.is::<Primitive>());
        assert_arrays_eq!(compressed, null_prefix, &mut ctx);

        Ok(())
    }

    #[derive(Debug)]
    struct KeepAllChildren;

    impl ChildPolicy for KeepAllChildren {
        fn decide(&self, _request: &ChildRequest<'_>) -> ChildDecision {
            ChildDecision::Keep
        }
    }

    #[test]
    fn honors_child_policy() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_iter(pseudo_random_f32_in_f64(4096));

        for keep in [false, true] {
            let mut builder = BtrBlocksCompressorBuilder::empty()
                .with_new_scheme(&FloatWidenScheme)
                .with_new_scheme(&ALPRDScheme);
            if keep {
                builder = builder.with_child_policy(Arc::new(KeepAllChildren));
            }
            let compressed = builder
                .build()
                .compress(&input.clone().into_array(), &mut ctx)?;
            assert_eq!(compressed.as_::<Widen>().values().is_canonical(), keep);
            assert_bit_exact_f64(&compressed, &input, &mut ctx)?;
        }

        Ok(())
    }
}
