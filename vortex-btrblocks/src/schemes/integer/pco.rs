// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pco (pcodec) integer compression.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Primitive;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pco::Pco;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Pco (pcodec) compression for integers.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PcoScheme;

impl Scheme for PcoScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.pco"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Pco.id()]
    }

    /// The per-chunk tANS tables and bin metadata, written once per Pco chunk of up to
    /// `pco::DEFAULT_MAX_PAGE_N` (262,144) valid values rather than growing with row count inside
    /// a sample.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed
            .as_opt::<Pco>()
            .map_or(0, |pco| pco.chunk_metas_nbytes())
    }

    /// Pco starts a new chunk every `pco::DEFAULT_MAX_PAGE_N` (262,144) valid values.
    fn fixed_nbytes_chunks(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<usize> {
        crate::schemes::pco_fixed_nbytes_chunks(data, exec_ctx)
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        use vortex_array::dtype::PType;

        // Pco does not support I8 or U8.
        if matches!(data.array_as_primitive().ptype(), PType::I8 | PType::U8) {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Pco stores the input's validity, which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Encoded::of_leaf(data.array().clone(), |input, exec_ctx| {
            let input = input
                .as_opt::<Primitive>()
                .vortex_expect("compressing the validity keeps a primitive leaf primitive");
            Ok(
                Pco::from_primitive(input, pco::DEFAULT_COMPRESSION_LEVEL, 8192, exec_ctx)?
                    .into_array(),
            )
        })
    }

    #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unimplemented!("{} compresses through Scheme::encode", self.scheme_name())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::Scheme;
    use vortex_error::VortexResult;
    use vortex_pco::Pco;
    use vortex_session::VortexSession;

    use crate::schemes::integer::IntDictScheme;
    use crate::schemes::integer::PcoScheme;
    use crate::schemes::test_utils::TargetRatioScheme;
    use crate::schemes::test_utils::UnamortizedScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_pco::initialize(&session);
        session
    });

    /// 160 distinct values across 20 irregularly spaced clusters of 8: produces a multi-bin Pco
    /// chunk_meta without periodic lookback artifacts.
    fn skewed_int_values(len: usize) -> Buffer<i32> {
        let palette: [i32; 160] = std::array::from_fn(|idx| {
            let group = i32::try_from(idx / 8).expect("group < 20");
            let member = i32::try_from(idx % 8).expect("member < 8");
            let jitter = (group * group * 7 + group * 3) % 19;
            group * 1_000 + jitter * 17 + member
        });
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                palette[((state >> 32) as usize) % palette.len()]
            })
            .collect()
    }

    #[test]
    fn test_pco_amortizes_chunk_metas_on_large_skewed_int_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(skewed_int_values(131_072), Validity::NonNullable);

        let unamortized =
            CascadingCompressor::new(vec![&UnamortizedScheme(PcoScheme), &IntDictScheme])
                .compress(&array.clone().into_array(), &mut ctx)?;
        assert!(
            unamortized.is::<Dict>(),
            "got {}",
            unamortized.encoding_id()
        );

        let compressed = CascadingCompressor::new(vec![&PcoScheme, &IntDictScheme])
            .compress(&array.clone().into_array(), &mut ctx)?;
        assert!(compressed.is::<Pco>(), "got {}", compressed.encoding_id());
        assert!(
            compressed.nbytes() < unamortized.nbytes(),
            "expected Pco ({} B) < {} ({} B)",
            compressed.nbytes(),
            unamortized.encoding_id(),
            unamortized.nbytes(),
        );
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_pco_estimate_above_chunk_len() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 300_000usize;
        let values = skewed_int_values(len);
        let half_null = Validity::from(BitBuffer::from_iter((0..len).map(|i| i % 2 == 0)));

        // Non-null (2 Pco chunks) and 50%-null (1 Pco chunk): estimate does not underestimate
        // actual full-array size and stays within 10% of the actual ratio.
        for validity in [Validity::NonNullable, half_null] {
            let array = PrimitiveArray::new(values.clone(), validity).into_array();
            let actual = CascadingCompressor::new(vec![&PcoScheme]).compress(&array, &mut ctx)?;
            assert!(actual.is::<Pco>());
            let actual_ratio = array.nbytes() as f64 / actual.nbytes() as f64;

            let exact: &'static dyn Scheme = Box::leak(Box::new(TargetRatioScheme {
                ratio: actual_ratio,
            }));
            let loose: &'static dyn Scheme = Box::leak(Box::new(TargetRatioScheme {
                ratio: actual_ratio * 0.90,
            }));

            assert!(
                !CascadingCompressor::new(vec![exact, &PcoScheme])
                    .compress(&array, &mut ctx)?
                    .is::<Pco>()
            );
            assert!(
                CascadingCompressor::new(vec![loose, &PcoScheme])
                    .compress(&array, &mut ctx)?
                    .is::<Pco>()
            );
        }
        Ok(())
    }
}
