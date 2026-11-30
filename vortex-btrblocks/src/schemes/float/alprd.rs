// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! ALPRD (ALP with Real Double) encoding variant.

use vortex_alp::ALPRDArrayExt;
use vortex_alp::ALPRDArrayOwnedExt;
use vortex_alp::ALPRDDataParts;
use vortex_alp::RDEncoder;
use vortex_alp::RDEncoderExt;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_compressor::scheme::Child;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedSlots;
use vortex_fastlanes::FL_CHUNK_SIZE;
use vortex_fastlanes::bitpack_compress::bitpack_encode_unchecked;
use vortex_fastlanes::bitpacked_v1_id;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::integer::BitPackingScheme;
use crate::schemes::integer::DeltaScheme;
use crate::schemes::integer::EliasFanoScheme;
use crate::schemes::integer::FoRScheme;
use crate::schemes::integer::IntDictScheme;
use crate::schemes::integer::IntRLEScheme;
#[cfg(feature = "pco")]
use crate::schemes::integer::PcoScheme as IntPcoScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SequenceScheme;
use crate::schemes::integer::SparseScheme;
use crate::schemes::integer::ZigZagScheme;
use crate::schemes::patches::KeptPatches;

/// Cached result of checking whether any `left_parts` cascading scheme is allowed.
#[derive(Debug, Clone, Copy)]
struct CascadeLeftParts(bool);

/// Internal sample-estimation wrapper carrying the `cascade_left` decision into
/// [`CascadingCompressor::estimate_with_sample`], which constructs a fresh [`ArrayAndStats`] for
/// the sample rows.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct ALPRDSampleScheme {
    cascade_left: bool,
}

static ALPRD_CASCADE_LEFT: ALPRDSampleScheme = ALPRDSampleScheme { cascade_left: true };
static ALPRD_PREPACKED_LEFT: ALPRDSampleScheme = ALPRDSampleScheme {
    cascade_left: false,
};

/// Returns `true` when at least one integer scheme that can beat `RDEncoder`'s fixed
/// `left_bit_width`-bit packing on `left_parts` is allowed under `compress_ctx`.
fn should_cascade_left_parts(
    compressor: &CascadingCompressor,
    compress_ctx: &CompressorContext,
) -> bool {
    let candidates = [
        RunEndScheme.id(),
        IntRLEScheme.id(),
        SparseScheme.id(),
        #[cfg(feature = "pco")]
        IntPcoScheme.id(),
    ];
    candidates
        .into_iter()
        .any(|id| compressor.is_scheme_allowed(id, compress_ctx))
}

/// Exclusions for child 0 (`left_parts`), which holds unsigned `u16` dictionary codes in `0..8`
/// with a fast `left_bit_width`-bit `BitPacked` fallback.
fn left_parts_descendant_exclusions() -> Vec<DescendantExclusion> {
    vec![
        DescendantExclusion {
            excluded: BitPackingScheme::default().id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: FoRScheme::default().id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: ZigZagScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: DeltaScheme::new(1.0).id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: SequenceScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: EliasFanoScheme.id(),
            children: ChildSelection::One(0),
        },
    ]
}

/// ALPRD (ALP with Real Double) encoding variant.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ALPRDScheme;

impl Scheme for ALPRDScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.alprd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        // ALP-RD bit-packs both children with the v1 encoding, and `compress_patches` stores
        // constant patch values as a Constant array.
        vec![vortex_alp::ALPRD.id(), bitpacked_v1_id(), Constant.id()]
    }

    /// Children: left_parts=0.
    fn num_children(&self) -> usize {
        1
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        left_parts_descendant_exclusions()
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // We don't support ALPRD for f16.
        if data.array_as_primitive().ptype() == PType::F16 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, _best_so_far, compress_ctx, exec_ctx| {
                let cascade_left = should_cascade_left_parts(compressor, &compress_ctx);
                data.get_or_insert_with(|| CascadeLeftParts(cascade_left));
                let sample_scheme: &dyn Scheme = if cascade_left {
                    &ALPRD_CASCADE_LEFT
                } else {
                    &ALPRD_PREPACKED_LEFT
                };
                let score =
                    compressor.estimate_with_sample(sample_scheme, data, compress_ctx, exec_ctx)?;
                Ok(match score {
                    EstimateScore::FiniteCompression(ratio) => EstimateVerdict::Ratio(ratio),
                    EstimateScore::ZeroBytes => EstimateVerdict::Skip,
                })
            },
        )))
    }

    /// Child 0 is `left_parts` when a cascading integer scheme is allowed (falling back to
    /// `RDEncoder`'s fixed-width bit-packing whenever cascading does not beat it); patches are
    /// kept from child 1 on. `left_parts` stores the input's validity, which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let cascade_left = data.get_or_insert_with(|| CascadeLeftParts(false)).0
            && !compress_ctx.finished_cascading();
        encode_alprd(self, data, cascade_left, exec_ctx)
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

impl Scheme for ALPRDSampleScheme {
    fn scheme_name(&self) -> &'static str {
        ALPRDScheme.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        ALPRDScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        ALPRDScheme.produced_encodings()
    }

    fn num_children(&self) -> usize {
        ALPRDScheme.num_children()
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        left_parts_descendant_exclusions()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        encode_alprd(
            self,
            data,
            self.cascade_left && !compress_ctx.finished_cascading(),
            exec_ctx,
        )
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

/// Encodes `data` with ALP-RD, cascading `left_parts` through child 0 only when `cascade_left` is
/// `true` and otherwise pre-bitpacking `left_parts` directly.
fn encode_alprd(
    scheme: &dyn Scheme,
    data: &ArrayAndStats,
    cascade_left: bool,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Encoded> {
    let primitive_array = data.array_as_primitive();
    let encoder = match primitive_array.ptype() {
        PType::F32 => RDEncoder::new(primitive_array.as_slice::<f32>()),
        PType::F64 => RDEncoder::new(primitive_array.as_slice::<f64>()),
        ptype => vortex_panic!("cannot ALPRD compress ptype {ptype}"),
    };

    if !cascade_left {
        let alp_rd = encoder.encode(primitive_array);
        let dtype = alp_rd.dtype().clone();
        let right_bit_width = alp_rd.right_bit_width();
        let ALPRDDataParts {
            left_parts,
            left_parts_patches,
            left_parts_dictionary,
            right_parts,
        } = ALPRDArrayOwnedExt::into_data_parts(alp_rd);
        vortex_ensure!(
            left_parts.is::<BitPacked>(),
            "ALP-RD left parts are {}, not bit-packed",
            left_parts.encoding_id()
        );
        let validity = left_parts.validity()?;

        // The patches are of the left parts, not of the input, so they stay inside ALP-RD.
        let (patches, keep) = KeptPatches::interior(scheme, 1, left_parts_patches, exec_ctx)?;
        return Ok(Encoded::new(Vec::new(), keep, move |children, _| {
            let left_parts = with_compressed_validity(left_parts, children.validity()?)?;
            patches.build(children, |patches| {
                Ok(vortex_alp::ALPRD::try_new(
                    dtype,
                    left_parts,
                    left_parts_dictionary,
                    right_parts,
                    right_bit_width,
                    patches,
                )?
                .into_array())
            })
        })
        .with_validity(validity));
    }

    let left_bit_width = encoder.left_bit_width();
    let alp_rd = encoder.encode_unpacked_left(primitive_array);
    let dtype = alp_rd.dtype().clone();
    let right_bit_width = alp_rd.right_bit_width();
    let ALPRDDataParts {
        left_parts,
        left_parts_patches,
        left_parts_dictionary,
        right_parts,
    } = ALPRDArrayOwnedExt::into_data_parts(alp_rd);
    vortex_ensure!(
        left_parts.is::<Primitive>(),
        "ALP-RD unpacked left parts are {}, not primitive",
        left_parts.encoding_id()
    );
    let validity = left_parts.validity()?;

    // The patches are of the left parts, not of the input, so they stay inside ALP-RD.
    let (patches, keep) = KeptPatches::interior(scheme, 1, left_parts_patches, exec_ctx)?;
    Ok(Encoded::new(
        vec![Child::new(scheme, 0, left_parts.clone())],
        keep,
        move |children, _| {
            let [compressed_left] = children.compressed::<1>()?;
            let fallback_validity = children.validity()?;

            // FastLanes packs `FL_CHUNK_SIZE` (1024) elements per chunk into `128 * bw` bytes.
            let packed_payload_bytes = (left_parts.len().div_ceil(FL_CHUNK_SIZE)
                * (FL_CHUNK_SIZE / 8)
                * usize::from(left_bit_width)) as u64;
            let fallback_validity_bytes = match &fallback_validity {
                Validity::Array(bitmap) => bitmap.nbytes(),
                _ => 0,
            };
            let fallback_nbytes = packed_payload_bytes + fallback_validity_bytes;

            let left_parts = if !compressed_left.is_canonical()
                && compressed_left.nbytes() < fallback_nbytes
                && compressed_left.dtype() == left_parts.dtype()
            {
                compressed_left
            } else {
                let primitive_left = left_parts.downcast::<Primitive>();
                let fallback_primitive =
                    PrimitiveArray::new(primitive_left.to_buffer::<u16>(), fallback_validity);
                // SAFETY: `RDEncoder` guarantees all left-part codes fit in `left_bit_width`.
                unsafe { bitpack_encode_unchecked(fallback_primitive, left_bit_width)? }
                    .into_array()
            };

            patches.build(children, |patches| {
                Ok(vortex_alp::ALPRD::try_new(
                    dtype,
                    left_parts,
                    left_parts_dictionary,
                    right_parts,
                    right_bit_width,
                    patches,
                )?
                .into_array())
            })
        },
    )
    .with_validity(validity))
}

/// Puts `validity`, the compressed form of the validity of the bit-packed `left_parts`, in place of
/// their own.
fn with_compressed_validity(left_parts: ArrayRef, validity: Validity) -> VortexResult<ArrayRef> {
    if left_parts.slots()[BitPackedSlots::VALIDITY_CHILD].is_none() {
        // An all-valid or non-nullable validity has no bitmap, so compression leaves it as it is.
        return Ok(left_parts);
    }
    let bitmap = validity.to_array(left_parts.len());
    // SAFETY: the bitmap is a compressed form of the one it replaces, which holds the same values.
    unsafe { left_parts.with_slot(BitPackedSlots::VALIDITY_CHILD, bitmap) }
}

#[cfg(test)]
mod tests {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use vortex_alp::ALPRD;
    use vortex_alp::ALPRDArrayExt;
    use vortex_alp::ALPRDArraySlotsExt;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::assert_arrays_eq;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_sparse::Sparse;

    use super::ALPRDScheme;
    use crate::SESSION;
    use crate::schemes::boolean::BoolRunEndScheme;
    use crate::schemes::integer::RunEndScheme;
    use crate::schemes::integer::SparseScheme;

    /// Full-precision f64 values grouped into long runs of shared exponent prefixes.
    fn run_clustered_floats(len: usize) -> PrimitiveArray {
        let mut rng = StdRng::seed_from_u64(42);
        let scales = [1.0f64, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
        let run_len = len / scales.len();
        let values: Buffer<f64> = (0..len)
            .map(|i| {
                let scale = scales[(i / run_len).min(scales.len() - 1)];
                scale * (1.0 + rng.random::<f64>())
            })
            .collect();
        PrimitiveArray::from_iter(values)
    }

    #[test]
    fn alprd_cascades_left_parts_to_runend_when_smaller_than_bitpacking() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = run_clustered_floats(16_384).into_array();

        let bitpacked_only =
            CascadingCompressor::new(vec![&ALPRDScheme]).compress(&input, &mut ctx)?;
        let cascaded = CascadingCompressor::new(vec![&ALPRDScheme, &RunEndScheme])
            .compress(&input, &mut ctx)?;

        let alprd = cascaded.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(
            alprd.left_parts().is::<RunEnd>(),
            "expected RunEnd left_parts, got {}",
            alprd.left_parts().encoding_id()
        );
        assert!(cascaded.nbytes() < bitpacked_only.nbytes());
        assert_arrays_eq!(cascaded, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn alprd_cascades_left_parts_to_sparse_when_smaller_than_bitpacking() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(99);
        // 95% nulls with 5% full-precision floats spanning 8 widely separated exponents:
        // RDEncoder needs 3 bits across all rows plus a validity bitmap, whereas Sparse stores
        // only the 5% valid rows with a null fill value.
        let scales = [1e-100f64, 1e-50, 1e-20, 1.0, 1e20, 1e50, 1e100, -1e50];
        let input = PrimitiveArray::from_option_iter((0..16_384).map(|i| {
            (i % 20 == 0).then(|| {
                let scale = scales[(i / 20) % scales.len()];
                scale * (1.0 + rng.random::<f64>())
            })
        }))
        .into_array();

        let bitpacked_only =
            CascadingCompressor::new(vec![&ALPRDScheme]).compress(&input, &mut ctx)?;
        let cascaded = CascadingCompressor::new(vec![&ALPRDScheme, &SparseScheme])
            .compress(&input, &mut ctx)?;

        let alprd = cascaded.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(
            alprd.left_parts().is::<Sparse>(),
            "expected Sparse left_parts, got {}",
            alprd.left_parts().encoding_id()
        );
        assert!(cascaded.nbytes() < bitpacked_only.nbytes());
        assert_arrays_eq!(cascaded, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn alprd_falls_back_to_bitpacked_left_parts_when_no_cascade_beats_it() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(110);
        let input =
            PrimitiveArray::from_iter((0..16_384).map(|_| rng.random::<f64>())).into_array();

        let compressed = CascadingCompressor::new(vec![&ALPRDScheme, &RunEndScheme, &SparseScheme])
            .compress(&input, &mut ctx)?;

        let alprd = compressed.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(
            alprd.left_parts().is::<BitPacked>(),
            "expected BitPacked fallback, got {}",
            alprd.left_parts().encoding_id()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn alprd_skips_left_parts_cascade_when_no_candidate_scheme_is_allowed() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = run_clustered_floats(8_192).into_array();

        let compressed = CascadingCompressor::new(vec![&ALPRDScheme]).compress(&input, &mut ctx)?;

        let alprd = compressed.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(
            alprd.left_parts().is::<BitPacked>(),
            "expected pre-bitpacked left_parts, got {}",
            alprd.left_parts().encoding_id()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn alprd_cascaded_left_parts_preserves_validity_and_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(77);
        // 8 widely separated scales fill all 8 dictionary slots; a 9th distinct outlier triggers
        // left_parts patches.
        let scales = [1e-100f64, 1e-50, 1e-20, 1.0, 1e20, 1e50, 1e100, -1e50];
        let len = 16_384;
        let run_len = len / scales.len();
        let input = PrimitiveArray::from_option_iter((0..len).map(|i| {
            if (4000..5000).contains(&i) {
                None
            } else if i % 2000 == 17 {
                Some(-1e200f64 * (1.0 + rng.random::<f64>()))
            } else {
                let scale = scales[(i / run_len).min(scales.len() - 1)];
                Some(scale * (1.0 + rng.random::<f64>()))
            }
        }))
        .into_array();

        let compressed =
            CascadingCompressor::new(vec![&ALPRDScheme, &RunEndScheme, &BoolRunEndScheme])
                .compress(&input, &mut ctx)?;

        let alprd = compressed.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(alprd.left_parts().is::<RunEnd>());
        assert!(alprd.left_parts_patches().is_some());
        assert!(compressed.validity()?.to_array(len).nbytes() < 100);
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }
}
