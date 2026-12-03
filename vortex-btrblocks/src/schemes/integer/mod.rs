// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integer compression schemes.

mod bitpacking;
mod delta;
mod elias_fano;
mod for_;
mod rle;
mod runend;
mod sequence;
mod sparse;
mod zigzag;

#[cfg(feature = "pco")]
mod pco;

pub(crate) use bitpacking::BITPACKING_V1;
pub use bitpacking::BitPackingScheme;
pub use delta::DeltaScheme;
pub use elias_fano::EliasFanoScheme;
pub(crate) use for_::FOR_V1;
pub use for_::FoRScheme;
#[cfg(feature = "pco")]
pub use pco::PcoScheme;
pub use rle::IntRLEScheme;
pub(crate) use rle::rle_encode;
pub use runend::RunEndScheme;
pub use sequence::SequenceScheme;
pub use sparse::SparseScheme;
// Re-export builtin schemes from vortex-compressor.
pub use vortex_compressor::builtins::IntDictScheme;
pub use vortex_compressor::stats::IntegerStats;
pub use zigzag::ZigZagScheme;

/// Threshold for the average run length in an array before we consider run-length encoding.
pub(crate) const RUN_LENGTH_THRESHOLD: u32 = 4;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::arrays::runend::RunEndArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::AncestorExclusion;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::CompressorContext;
    use vortex_compressor::scheme::DescendantExclusion;
    use vortex_compressor::scheme::Encoded;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_compressor::scheme::Scheme;
    use vortex_compressor::stats::ArrayAndStats;
    use vortex_compressor::stats::GenerateStatsOptions;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_fastlanes::BitPackedArrayExt;
    use vortex_fastlanes::BitWidthsView;
    use vortex_fastlanes::RLE;
    use vortex_fastlanes::RLEArraySlotsExt;
    use vortex_session::VortexSession;

    use crate::schemes::binary::BinaryDictScheme;
    use crate::schemes::decimal::DecimalDictScheme;
    use crate::schemes::float::FloatDictScheme;
    use crate::schemes::float::FloatRLEScheme;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::IntDictScheme;
    use crate::schemes::integer::IntRLEScheme;
    use crate::schemes::integer::RunEndScheme;
    use crate::schemes::string::StringDictScheme;

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();
    static CHILD_ONLY_INT_DICT: NonRootScheme = NonRootScheme(&IntDictScheme);
    static CHILD_ONLY_FLOAT_DICT: NonRootScheme = NonRootScheme(&FloatDictScheme);

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        session
    });

    fn assert_1bit_patched_dict(scheme: &'static dyn Scheme, array: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![scheme, &BITPACKING]);
        let compressed = compressor.compress(&array, &mut ctx)?;
        let dict = compressed.as_opt::<Dict>().expect("expected Dict");
        let packed = dict
            .codes()
            .as_opt::<BitPacked>()
            .expect("expected BitPacked codes");
        assert!(matches!(packed.bit_widths(), BitWidthsView::Global(1)));
        assert!(packed.patches().is_some());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn skewed_int_dict_compresses_to_1bit_with_patches() -> VortexResult<()> {
        let rare = [100i64, 200, 300, 400, 500, 600, 700, 800];
        let array = PrimitiveArray::from_iter((0..4096).map(|i| {
            if i % 512 == 0 {
                rare[(i / 512) % rare.len()]
            } else if i % 3 == 0 {
                10
            } else {
                25
            }
        }))
        .into_array();
        assert_1bit_patched_dict(&IntDictScheme, array)
    }

    #[test]
    fn skewed_string_and_binary_dicts_compress_to_1bit_with_patches() -> VortexResult<()> {
        let rare = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"];
        let strings: Vec<&str> = (0..4096)
            .map(|i| {
                if i % 512 == 0 {
                    rare[(i / 512) % rare.len()]
                } else if i % 3 == 0 {
                    "hot_a"
                } else {
                    "hot_b"
                }
            })
            .collect();
        let utf8 = VarBinViewArray::from_iter_str(strings.iter().copied()).into_array();
        assert_1bit_patched_dict(&StringDictScheme, utf8)?;

        let binary = VarBinViewArray::from_iter(
            strings.iter().map(|s| Some(s.as_bytes())),
            DType::Binary(Nullability::NonNullable),
        )
        .into_array();
        assert_1bit_patched_dict(&BinaryDictScheme, binary)
    }

    #[test]
    fn skewed_decimal_dict_compresses_to_1bit_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rare = [1000i128, 2000, 3000, 4000, 5000, 6000, 7000, 8000];
        let values: Buffer<i128> = (0..4096)
            .map(|i| {
                if i % 512 == 0 {
                    rare[(i / 512) % rare.len()]
                } else if i % 3 == 0 {
                    0
                } else {
                    250
                }
            })
            .collect();
        let array = DecimalArray::new(
            values,
            DecimalDType::new(38, 2),
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();
        assert_1bit_patched_dict(&DecimalDictScheme, array)
    }

    /// Skips the wrapped scheme at the root while keeping its exact `SchemeId`, exclusion rules,
    /// and child behavior intact so tests can verify whether a root scheme excludes it on children.
    #[derive(Debug)]
    struct NonRootScheme(&'static dyn Scheme);

    impl Scheme for NonRootScheme {
        fn scheme_name(&self) -> &'static str {
            self.0.scheme_name()
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            self.0.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            self.0.produced_encodings()
        }

        fn num_children(&self) -> usize {
            self.0.num_children()
        }

        fn stats_options(&self) -> GenerateStatsOptions {
            self.0.stats_options()
        }

        fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
            self.0.descendant_exclusions()
        }

        fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
            self.0.ancestor_exclusions()
        }

        fn expected_compression_ratio(
            &self,
            data: &ArrayAndStats,
            compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            if compress_ctx.cascade_history().is_empty() {
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            } else {
                self.0
                    .expected_compression_ratio(data, compress_ctx, exec_ctx)
            }
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            compress_ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            self.0.encode(data, compress_ctx, exec_ctx)
        }
    }

    #[test]
    fn rle_and_runend_do_not_cascade_dict_on_values_child() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let int_palette: Vec<i64> = (0..8).map(|k| 1_000_000_000_000i64 + k * 7919).collect();
        let float_palette: Vec<f64> = (0..8).map(|k| 1_000.5 + (k as f64) * 37.25).collect();

        let mut int_data = Vec::with_capacity(20_000);
        let mut float_data = Vec::with_capacity(20_000);
        let mut run_idx = 0usize;
        while int_data.len() < 20_000 {
            let run_len = 5 + (run_idx % 7);
            let iv = int_palette[run_idx % int_palette.len()];
            let fv = float_palette[run_idx % float_palette.len()];
            for _ in 0..run_len {
                if int_data.len() == 20_000 {
                    break;
                }
                int_data.push(iv);
                float_data.push(fv);
            }
            run_idx += 1;
        }
        let int_array = PrimitiveArray::from_iter(int_data).into_array();
        let float_array = PrimitiveArray::from_iter(float_data).into_array();

        let runend_compressor =
            CascadingCompressor::new(vec![&RunEndScheme, &CHILD_ONLY_INT_DICT, &BITPACKING]);
        let compressed = runend_compressor.compress(&int_array, &mut ctx)?;
        let runend = compressed
            .as_opt::<RunEnd>()
            .expect("expected RunEnd at root");
        assert!(
            !runend
                .values()
                .depth_first_traversal()
                .any(|node| node.is::<Dict>()),
            "RunEnd values child must not contain Dict: {}",
            runend.values().display_tree()
        );
        assert_arrays_eq!(compressed, int_array, &mut ctx);

        let int_rle_compressor =
            CascadingCompressor::new(vec![&IntRLEScheme, &CHILD_ONLY_INT_DICT, &BITPACKING]);
        let compressed = int_rle_compressor.compress(&int_array, &mut ctx)?;
        let rle = compressed.as_opt::<RLE>().expect("expected IntRLE at root");
        assert!(
            !rle.values()
                .depth_first_traversal()
                .any(|node| node.is::<Dict>()),
            "IntRLE values child must not contain Dict: {}",
            rle.values().display_tree()
        );
        assert_arrays_eq!(compressed, int_array, &mut ctx);

        let float_rle_compressor =
            CascadingCompressor::new(vec![&FloatRLEScheme, &CHILD_ONLY_FLOAT_DICT, &BITPACKING]);
        let compressed = float_rle_compressor.compress(&float_array, &mut ctx)?;
        let rle = compressed
            .as_opt::<RLE>()
            .expect("expected FloatRLE at root");
        assert!(
            !rle.values()
                .depth_first_traversal()
                .any(|node| node.is::<Dict>()),
            "FloatRLE values child must not contain Dict: {}",
            rle.values().display_tree()
        );
        assert_arrays_eq!(compressed, float_array, &mut ctx);

        Ok(())
    }
}
