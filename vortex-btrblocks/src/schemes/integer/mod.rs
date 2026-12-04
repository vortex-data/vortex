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
    use std::f64::consts::E;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_alp::ALP;
    use vortex_alp::ALPArraySlotsExt;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::Masked;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::arrays::masked::MaskedArraySlotsExt;
    use vortex_array::arrays::patched::PatchedArraySlotsExt;
    use vortex_array::arrays::widen::Widen;
    use vortex_array::arrays::widen::WidenArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::dict::dict_encode_by_frequency;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::Scheme;
    use vortex_compressor::scheme::SchemeExt;
    use vortex_decimal_byte_parts::DecimalByteParts;
    use vortex_decimal_byte_parts::DecimalBytePartsArraySlotsExt;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_fastlanes::BitPackedArrayExt;
    use vortex_fastlanes::BitWidthsView;
    use vortex_fastlanes::Delta;
    use vortex_fastlanes::RLE;
    use vortex_session::VortexSession;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt;

    use crate::BtrBlocksCompressorBuilder;
    use crate::schemes::binary::BinaryDictScheme;
    use crate::schemes::decimal::DecimalDictScheme;
    use crate::schemes::decimal::DecimalScheme;
    use crate::schemes::float::ALPScheme;
    use crate::schemes::float::FloatDictScheme;
    use crate::schemes::float::FloatRLEScheme;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::DeltaScheme;
    use crate::schemes::integer::FoRScheme;
    use crate::schemes::integer::IntDictScheme;
    use crate::schemes::integer::IntRLEScheme;
    use crate::schemes::integer::RunEndScheme;
    use crate::schemes::integer::SequenceScheme;
    use crate::schemes::integer::ZigZagScheme;
    use crate::schemes::string::StringDictScheme;

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();
    static FOR_V1: FoRScheme = FoRScheme::v1();
    static DELTA_SCHEME: DeltaScheme = DeltaScheme::new(1.25);
    static DECIMAL_V2: DecimalScheme = DecimalScheme::v2();

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_alp::initialize(&session);
        vortex_decimal_byte_parts::initialize(&session);
        vortex_sequence::initialize(&session);
        vortex_sparse::initialize(&session);
        vortex_zigzag::initialize(&session);
        #[cfg(feature = "pco")]
        vortex_pco::initialize(&session);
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

    #[test]
    fn binary_non_boolean_integers_select_one_bit_dict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            PrimitiveArray::from_iter((0..8_192i32).map(|i| if i % 3 == 0 { 3 } else { 0 }))
                .into_array();
        let compressed = CascadingCompressor::new(vec![&IntDictScheme, &BITPACKING])
            .compress(&array, &mut ctx)?;
        let dict = compressed.as_opt::<Dict>().expect("expected 1-bit IntDict");
        let packed = dict
            .codes()
            .as_opt::<BitPacked>()
            .expect("expected BitPacked codes");
        assert!(matches!(packed.bit_widths(), BitWidthsView::Global(1)));
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn skewed_medium_cardinality_selects_dict_while_dense_uniform_stays_flat() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 32,768 rows with ~2,050 distinct values (40% hot pair + 60% hashed across 2,048 wide-range
        // tail values): a 1,024-row sample sees >50% distinct, while the full chunk is ~6% distinct
        // and the bounded probe + trial selects `Dict`.
        let skewed_floats = PrimitiveArray::from_iter((0..32_768usize).map(|i| {
            if i % 5 < 3 {
                let bucket = i.wrapping_mul(2_654_435_761) & 2_047;
                1_000_000.25 + (bucket as f64) * 100_000.125
            } else if i % 2 == 0 {
                12.5
            } else {
                25.0
            }
        }))
        .into_array();
        let compressed_float =
            CascadingCompressor::new(vec![&FloatDictScheme, &ALPScheme, &BITPACKING])
                .compress(&skewed_floats, &mut ctx)?;
        assert!(compressed_float.is::<Dict>());
        assert_arrays_eq!(compressed_float, skewed_floats, &mut ctx);

        // Dense uniform integers `0..128` save 0 bits in `Dict` vs `BitPacking` and stay flat.
        let dense_uniform = PrimitiveArray::from_iter((0..16_384i32).map(|i| i % 128)).into_array();
        let compressed_dense = CascadingCompressor::new(vec![&IntDictScheme, &BITPACKING])
            .compress(&dense_uniform, &mut ctx)?;
        assert!(!compressed_dense.is::<Dict>());
        assert_arrays_eq!(compressed_dense, dense_uniform, &mut ctx);
        Ok(())
    }

    #[test]
    fn bijective_vs_decompositional_dict_nesting_for_alp_and_decimals() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let float_compressor = CascadingCompressor::new(vec![
            &FloatDictScheme,
            &ALPScheme,
            &FOR_V1,
            &BITPACKING,
            &IntDictScheme,
        ]);

        // 4 exact ALP floats (`<= 50%` distinct): patchless `ALP` excludes `IntDict` when
        // `FloatDictScheme` is a peer, so root `Dict` wins across all sizes rather than
        // `ALP(IntDict)`.
        for len in [1_024usize, 16_384, 131_072, 1_048_576] {
            let low_card_alp =
                PrimitiveArray::from_iter((0..len).map(|i| [1.25f64, 2.50, 3.75, 5.00][i % 4]))
                    .into_array();
            let comp_low = float_compressor.compress(&low_card_alp, &mut ctx)?;
            assert!(
                comp_low.is::<Dict>(),
                "expected root Dict for len={len}:\n{}",
                comp_low.display_tree()
            );
            assert_arrays_eq!(comp_low, low_card_alp, &mut ctx);
        }

        // Without `FloatDictScheme`, `ALPScheme` keeps `IntDictScheme` enabled on its encoded child.
        let low_card_no_float_dict =
            PrimitiveArray::from_iter((0..16_384usize).map(|i| [1.25f64, 2.50, 3.75, 5.00][i % 4]))
                .into_array();
        let comp_alp_only =
            CascadingCompressor::new(vec![&ALPScheme, &FOR_V1, &BITPACKING, &IntDictScheme])
                .compress(&low_card_no_float_dict, &mut ctx)?;
        let alp_only = comp_alp_only.as_opt::<ALP>().expect("expected ALP at root");
        assert!(
            alp_only.encoded().is::<Dict>(),
            "{}",
            comp_alp_only.display_tree()
        );
        assert_arrays_eq!(comp_alp_only, low_card_no_float_dict, &mut ctx);

        // Patched floats (`98%` exact decimals + `2%` unique irrational `PI`/`E` and `55%` unique
        // `PI` multiples + `45%` exact decimals) still allow `ALP(IntDict + patches)`.
        let lightly_patched_alp = PrimitiveArray::from_iter((0..8_192usize).map(|i| {
            if i % 50 == 0 {
                PI * ((i + 1) as f64) + E
            } else {
                [1.25f64, 2.50, 3.75, 5.00][i % 4]
            }
        }))
        .into_array();
        let comp_light = float_compressor.compress(&lightly_patched_alp, &mut ctx)?;
        let alp_light = comp_light.as_opt::<ALP>().expect("expected ALP at root");
        assert!(
            alp_light.encoded().is::<Dict>(),
            "{}",
            comp_light.display_tree()
        );
        assert_arrays_eq!(comp_light, lightly_patched_alp, &mut ctx);

        let patched_alp = PrimitiveArray::from_iter((0..8_192usize).map(|i| {
            if i % 20 < 11 {
                PI * ((i + 1) as f64)
            } else {
                [1.25f64, 2.50, 3.75, 5.00][i % 4]
            }
        }))
        .into_array();
        let comp_patched = float_compressor.compress(&patched_alp, &mut ctx)?;
        let alp = comp_patched.as_opt::<ALP>().expect("expected ALP at root");
        assert!(
            alp.encoded().is::<Dict>(),
            "{}",
            comp_patched.display_tree()
        );
        assert_arrays_eq!(comp_patched, patched_alp, &mut ctx);

        // Multi-part wide decimals (`i128`) with 100% unique values (`> 50%` distinct) whose upper
        // MSP repeats across 4 large prefixes: root `DecimalDict` skips, while multi-part
        // `DecimalByteParts` compresses MSP with `IntDict`.
        let msp_prefixes = [
            100_000_000_003i128 << 64,
            250_000_000_019i128 << 64,
            400_000_000_037i128 << 64,
            750_000_000_071i128 << 64,
        ];
        let wide_decimals = DecimalArray::new(
            (0..8_192usize)
                .map(|i| msp_prefixes[i % 4] + (i as i128))
                .collect::<Buffer<i128>>(),
            DecimalDType::new(38, 2),
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();
        let dec_compressor = CascadingCompressor::new(vec![
            &DecimalDictScheme,
            &DECIMAL_V2,
            &IntDictScheme,
            &FOR_V1,
            &BITPACKING,
        ]);
        let comp_dec = dec_compressor.compress(&wide_decimals, &mut ctx)?;
        let dbp = comp_dec
            .as_opt::<DecimalByteParts>()
            .expect("expected DecimalByteParts");
        let msp_inner = dbp
            .msp()
            .as_opt::<Widen>()
            .map_or_else(|| dbp.msp().clone(), |w| w.values().clone());
        assert!(msp_inner.is::<Dict>(), "{}", comp_dec.display_tree());
        assert_arrays_eq!(comp_dec, wide_decimals, &mut ctx);
        Ok(())
    }

    #[test]
    fn custom_compressors_preserve_dict_without_excluded_rivals() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Without `FloatRLEScheme`, `FloatDictScheme` + `IntRLEScheme` keeps `Dict(RLE)`.
        let run_floats = PrimitiveArray::from_iter(
            (0..4_096usize).map(|i| [1.25f64, 2.5, 3.75, 5.0][(i / 64) % 4]),
        )
        .into_array();
        let comp_run_floats = CascadingCompressor::new(vec![&FloatDictScheme, &IntRLEScheme])
            .compress(&run_floats, &mut ctx)?;
        assert!(
            comp_run_floats.is::<Dict>(),
            "{}",
            comp_run_floats.display_tree()
        );
        assert_arrays_eq!(comp_run_floats, run_floats, &mut ctx);

        // When built-in Constant or Masked encoding is disabled, `IntDictScheme` still compresses
        // one-value columns instead of skipping on `max_minus_min() == 0`.
        let repeated = PrimitiveArray::from_iter([42i64; 4_096]).into_array();
        let comp_no_const = CascadingCompressor::new(vec![&IntDictScheme])
            .with_allow_constant(false)
            .compress(&repeated, &mut ctx)?;
        assert!(
            comp_no_const.is::<Dict>(),
            "{}",
            comp_no_const.display_tree()
        );
        assert_arrays_eq!(comp_no_const, repeated, &mut ctx);

        let nullable_repeated =
            PrimitiveArray::from_option_iter((0..4_096).map(|i| (i % 8 != 0).then_some(42i64)))
                .into_array();
        let comp_no_masked = CascadingCompressor::new(vec![&IntDictScheme])
            .with_allow_masked(false)
            .compress(&nullable_repeated, &mut ctx)?;
        assert!(
            comp_no_masked.is::<Dict>(),
            "{}",
            comp_no_masked.display_tree()
        );
        assert_arrays_eq!(comp_no_masked, nullable_repeated, &mut ctx);
        Ok(())
    }

    #[test]
    fn heavily_patched_dict_rejected_by_patch_density_penalty() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // `8,192` `i16`s in `0..16` where `{14, 15}` occur on `7,642` rows (93.3%) and `550` rows
        // (~6.7%) cycle through `0..14`. Flat `BitPacking` uses unpatched 4-bit packing (4,096 B).
        // When `IntDict` encodes this column, `BitPacking` on `u8` codes picks 1-bit + 550 patches
        // (~2,720 B, >30% raw savings over flat), so without `PATCH_DENSITY_COST_BITS` `Dict`
        // would easily win, while the quadratic patch penalty pushes it past the 7% margin and
        // keeps the column flat.
        let outliers = [0i16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let array = PrimitiveArray::from_iter((0..8_192usize).map(|i| {
            if i * 550 % 8_192 < 550 {
                outliers[i % outliers.len()]
            } else if i % 2 == 0 {
                14
            } else {
                15
            }
        }))
        .into_array();

        let flat = CascadingCompressor::new(vec![&BITPACKING]).compress(&array, &mut ctx)?;
        let raw_dict = CascadingCompressor::new(vec![&IntDictScheme]).compress(&array, &mut ctx)?;
        let raw_dict = raw_dict.as_opt::<Dict>().expect("expected forced Dict");
        let bp_only = CascadingCompressor::new(vec![&BITPACKING]);
        let packed_values = bp_only.compress(raw_dict.values(), &mut ctx)?;
        let packed_codes = bp_only.compress(raw_dict.codes(), &mut ctx)?;
        let packed = packed_codes
            .as_opt::<BitPacked>()
            .expect("expected BitPacked codes");
        assert!(matches!(packed.bit_widths(), BitWidthsView::Global(1)));
        let patches = packed.patches().expect("expected patches on Dict codes");
        assert_eq!(patches.values().len(), 550);

        let forced_dict = DictArray::try_new(packed_codes, packed_values)?.into_array();
        let raw_dict_bytes = forced_dict.nbytes();
        let flat_bytes = flat.nbytes();
        // Verify raw `Dict` beats flat `BitPacking` by strictly more than 7% and 64 B so the test
        // would fail if `PATCH_DENSITY_COST_BITS` were 0.
        assert!(
            flat_bytes.saturating_sub(raw_dict_bytes) >= 64
                && raw_dict_bytes * 100 <= flat_bytes * 93,
            "expected forced Dict ({raw_dict_bytes} B) to beat flat ({flat_bytes} B) by >7% and >=64 B"
        );

        let compressed = CascadingCompressor::new(vec![&IntDictScheme, &BITPACKING])
            .compress(&array, &mut ctx)?;
        assert!(!compressed.is::<Dict>(), "{}", compressed.display_tree());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    /// Verifies end-to-end across representative distributions (with real child schemes including
    /// BitPacking, FoR, RunEnd, RLE, and Pco) that numeric dictionary screens never reject a `Dict`
    /// that beats the chosen output by more than the 7% / 64 B trial margin.
    #[test]
    fn test_numeric_dict_screens_do_not_reject_winning_dicts() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let presets = vec![
            BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted(),
            #[cfg(feature = "pco")]
            BtrBlocksCompressorBuilder::from_session(&SESSION)
                .with_compact()
                .unrestricted(),
        ];

        let distributions: Vec<(&str, ArrayRef)> = vec![
            (
                "patched_skewed_narrow",
                PrimitiveArray::from_iter((0..65_536i32).map(|i| {
                    if i % 100 == 0 {
                        (i / 100) % 14
                    } else {
                        14 + (i % 2)
                    }
                }))
                .into_array(),
            ),
            (
                "skewed_medium_card",
                PrimitiveArray::from_iter((0..65_536u32).map(|i| {
                    if i % 2 == 0 {
                        ((i & 2) as i32) * 500_000
                    } else {
                        let bucket = (i.wrapping_mul(2_654_435_761) & 1_023) as i32;
                        10_000 + bucket * 97
                    }
                }))
                .into_array(),
            ),
            (
                "hot_plus_oneoffs",
                PrimitiveArray::from_iter((0..65_536u64).map(|i| {
                    let h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    if i % 10 == 0 {
                        ((1u64 << 49) | (h >> 15)) as i64
                    } else {
                        ((1u64 << 49) | ((i % 8) * 1_000_003)) as i64
                    }
                }))
                .into_array(),
            ),
            (
                "zipf_wide_int",
                PrimitiveArray::from_iter((0..65_536u32).map(|i| {
                    // Geometric rank buckets (`1..=255`) give a Zipf-like heavy tail without floats.
                    let h = i.wrapping_mul(2_654_435_761);
                    let rank = i64::from((1u32 << (h.leading_zeros().min(7))) - 1 + (h & 7));
                    (1i64 << 48) + rank * 1_000_003
                }))
                .into_array(),
            ),
            (
                "sharded_ids",
                PrimitiveArray::from_iter((0..65_536u64).map(|i| {
                    let shard = i / 8_192;
                    let local = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 16) & 511;
                    let id = shard * 512 + local;
                    ((id.wrapping_mul(0xbf58_476d_1ce4_e5b9)) >> 16) as i64
                }))
                .into_array(),
            ),
            (
                "run_heavy_irrationals",
                PrimitiveArray::from_iter(
                    (0..65_536usize).map(|i| [PI, E, PI * 2.0, E * 3.0][(i / 16) % 4]),
                )
                .into_array(),
            ),
            (
                "skewed_wide_floats",
                PrimitiveArray::from_iter((0..65_536usize).map(|i| {
                    if i % 5 < 3 {
                        let bucket = i.wrapping_mul(2_654_435_761) & 2_047;
                        1_000_000.25 + (bucket as f64) * 100_000.125
                    } else {
                        [12.5, 25.0][i % 2]
                    }
                }))
                .into_array(),
            ),
            (
                "skewed_wide_decimals",
                DecimalArray::new(
                    (0..65_536usize)
                        .map(|i| {
                            if i % 2 == 0 {
                                ((i % 4) as i128) << 80
                            } else {
                                let bucket = (i.wrapping_mul(2_654_435_761) & 1_023) as i128;
                                (1i128 << 90) + bucket * 1_000_003
                            }
                        })
                        .collect::<Buffer<i128>>(),
                    DecimalDType::new(38, 2),
                    Validity::NonNullable,
                    &mut ctx,
                )
                .into_array(),
            ),
        ];

        for builder in presets {
            let compressor = builder.clone().build();
            let values_compressor = builder
                .clone()
                .exclude_schemes([
                    IntDictScheme.id(),
                    FloatDictScheme.id(),
                    DecimalDictScheme.id(),
                ])
                .build();
            // Respect `Dict` child 1 (`codes`) ancestor exclusions so the manual oracle cannot
            // use schemes that are forbidden under a real `Dict`.
            let codes_compressor = builder
                .exclude_schemes([
                    IntDictScheme.id(),
                    FloatDictScheme.id(),
                    DecimalDictScheme.id(),
                    DELTA_SCHEME.id(),
                    FOR_V1.id(),
                    SequenceScheme.id(),
                    ZigZagScheme.id(),
                ])
                .build();

            for (name, array) in &distributions {
                let compressed = compressor.compress(array, &mut ctx)?;
                assert_arrays_eq!(compressed, array, &mut ctx);
                if *name == "hot_plus_oneoffs" {
                    assert!(
                        compressed.is::<Dict>() && compressed.nbytes() < 200_000,
                        "expected Dict < 200,000 B on hot_plus_oneoffs, got {} B:\n{}",
                        compressed.nbytes(),
                        compressed.display_tree()
                    );
                }
                if compressed.is::<Dict>() {
                    continue;
                }
                let raw_dict = dict_encode_by_frequency(array, &mut ctx)?;
                let comp_values = values_compressor.compress(raw_dict.values(), &mut ctx)?;
                let comp_codes = codes_compressor.compress(raw_dict.codes(), &mut ctx)?;
                let patch_cost =
                    patch_density_cost_bytes(array.len(), extract_patch_count(&comp_codes));
                let manual_dict = DictArray::try_new(comp_codes, comp_values)?.into_array();
                let dict_bytes = manual_dict.nbytes().saturating_add(patch_cost);
                let chosen_bytes = compressed.nbytes();
                assert!(
                    chosen_bytes.saturating_sub(dict_bytes) <= 64
                        || dict_bytes * 100 >= chosen_bytes * 93,
                    "screen rejected winning Dict on {name}: manual Dict ({dict_bytes} B incl. {patch_cost} B patch cost) beat chosen ({chosen_bytes} B) by >7% and >64 B:\nchosen:\n{}\nmanual:\n{}",
                    compressed.display_tree(),
                    manual_dict.display_tree()
                );
            }
        }
        Ok(())
    }

    fn extract_patch_count(array: &ArrayRef) -> usize {
        if let Some(patched) = array.as_opt::<Patched>() {
            return patched.patch_indices().len();
        }
        if let Some(masked) = array.as_opt::<Masked>() {
            return extract_patch_count(masked.child());
        }
        if let Some(packed) = array.as_opt::<BitPacked>() {
            return packed.patches().map_or(0, |p| p.values().len());
        }
        if let Some(sparse) = array.as_opt::<Sparse>() {
            return sparse.patches().values().len();
        }
        0
    }

    fn patch_density_cost_bytes(len: usize, patch_count: usize) -> u64 {
        if len == 0 || patch_count == 0 {
            return 0;
        }
        let patch_count = u64::try_from(patch_count).unwrap_or(u64::MAX);
        let len = u64::try_from(len).unwrap_or(u64::MAX);
        patch_count
            .saturating_mul(patch_count)
            .saturating_mul(256)
            .div_ceil(len.saturating_mul(8))
    }

    #[vortex_hegel::test]
    fn prop_numeric_dict_selection_roundtrips_and_never_expands(tc: TestCase) {
        check_numeric_dict_selection_roundtrips_and_never_expands(tc).unwrap();
    }

    fn check_numeric_dict_selection_roundtrips_and_never_expands(tc: TestCase) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len: usize = match tc.draw(gs::integers::<u8>().min_value(0).max_value(3)) {
            0 => tc.draw(gs::integers().min_value(1).max_value(2_048)),
            1 => tc.draw(gs::integers().min_value(2_049).max_value(8_192)),
            2 => tc.draw(gs::integers().min_value(8_193).max_value(32_767)),
            _ => tc.draw(gs::integers().min_value(32_768).max_value(140_000)),
        };
        let as_float = tc.draw(gs::booleans());
        let shape: u8 = tc.draw(gs::integers().min_value(0).max_value(2));
        let hot_len: usize = tc.draw(gs::integers().min_value(1).max_value(8));
        let hot_vals: Vec<i64> = tc.draw(
            gs::vecs(
                gs::integers::<i64>()
                    .min_value(-1_000_000)
                    .max_value(1_000_000),
            )
            .min_size(hot_len)
            .max_size(hot_len),
        );
        let hot_pct: u8 = tc.draw(gs::integers().min_value(0).max_value(100));
        let tail_card: usize = tc.draw(gs::integers().min_value(1).max_value(4_096));
        let run_len: usize = tc.draw(gs::integers().min_value(1).max_value(32));
        let sorted_repeats: usize = tc.draw(gs::integers().min_value(2).max_value(6));
        let nullable = tc.draw(gs::booleans());
        let null_mod: usize = tc.draw(gs::integers().min_value(2).max_value(32));
        let prefix_split = len.saturating_mul(usize::from(hot_pct)) / 100;

        let choose_val = |idx: usize| -> i64 {
            match shape {
                0 => {
                    let step = idx / run_len;
                    let bucket = (step.wrapping_mul(2_654_435_761)) % 100;
                    if bucket < usize::from(hot_pct) {
                        hot_vals[step % hot_vals.len()]
                    } else {
                        10_000_000 + ((step % tail_card) as i64) * 977
                    }
                }
                1 => ((idx / sorted_repeats) as i64) * 10 + ((idx / 500) as i64) * (1i64 << 32),
                _ => {
                    if idx < prefix_split {
                        ((idx / run_len.clamp(1, 8)) % 8) as i64
                    } else {
                        let h = idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        ((h >> 32) & 0xffff) as i64
                    }
                }
            }
        };

        let array = if as_float {
            let to_f64 = |idx: usize| (choose_val(idx) as f64) * PI;
            if nullable {
                PrimitiveArray::from_option_iter(
                    (0..len).map(|i| (i % null_mod != 0).then(|| to_f64(i))),
                )
                .into_array()
            } else {
                PrimitiveArray::from_iter((0..len).map(to_f64)).into_array()
            }
        } else if nullable {
            PrimitiveArray::from_option_iter(
                (0..len).map(|i| (i % null_mod != 0).then(|| choose_val(i))),
            )
            .into_array()
        } else {
            PrimitiveArray::from_iter((0..len).map(choose_val)).into_array()
        };

        let builder = BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted();
        let compressor = builder.clone().build();
        let before = u64::try_from(uncompressed_size_in_bytes(&array, &mut ctx)?)?;
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(
            compressed.nbytes() <= before,
            "compressed {} B > canonical {before} B:\n{}",
            compressed.nbytes(),
            compressed.display_tree()
        );
        assert_arrays_eq!(compressed, array, &mut ctx);

        if compressed.is::<Dict>() {
            let no_dict = builder
                .clone()
                .exclude_schemes([IntDictScheme.id(), FloatDictScheme.id()])
                .build()
                .compress(&array, &mut ctx)?;
            // `ALPScheme`'s 640-row sample is `< MIN_DELTA_LEN` (1,024) and skips
            // `verify_runner_up`, and `Delta`'s estimator does not model `RunEnd` children when
            // period-8/16 runs align with FastLanes lane stride.
            let delta_with_runend =
                no_dict.is::<Delta>() && no_dict.depth_first_traversal().any(|n| n.is::<RunEnd>());
            if !no_dict.is::<ALP>() && !delta_with_runend {
                assert!(
                    compressed.nbytes() <= no_dict.nbytes() * 110 / 100 + 128,
                    "default Dict ({} B) exceeded no_dict ({} B) by >10% + 128 B:\nfull:\n{}\nno_dict:\n{}",
                    compressed.nbytes(),
                    no_dict.nbytes(),
                    compressed.display_tree(),
                    no_dict.display_tree()
                );
            }
        }

        let bare_dict = if as_float {
            CascadingCompressor::new(vec![&FloatDictScheme]).compress(&array, &mut ctx)?
        } else {
            CascadingCompressor::new(vec![&IntDictScheme]).compress(&array, &mut ctx)?
        };
        // `fastlanes.rle`'s 640-row sample can have `max(indices) <= 63` (6-bit packed) while
        // full 1,024-row chunks reach `max(indices) >= 64` (unpacked 8-bit `u8`), overstating
        // `RLE`'s (or `ALP(RLE)`'s) sample ratio to `Dict`'s pre-trial.
        if !compressed.depth_first_traversal().any(|n| n.is::<RLE>())
            && let Some(raw_dict) = bare_dict.as_opt::<Dict>()
        {
            let values_compressor = builder
                .clone()
                .exclude_schemes([
                    IntDictScheme.id(),
                    FloatDictScheme.id(),
                    RunEndScheme.id(),
                    IntRLEScheme.id(),
                    FloatRLEScheme.id(),
                ])
                .build();
            let codes_compressor = builder
                .exclude_schemes([
                    IntDictScheme.id(),
                    DELTA_SCHEME.id(),
                    FOR_V1.id(),
                    SequenceScheme.id(),
                    ZigZagScheme.id(),
                ])
                .build();
            let comp_values = values_compressor.compress(raw_dict.values(), &mut ctx)?;
            let comp_codes = codes_compressor.compress(raw_dict.codes(), &mut ctx)?;
            let patch_cost =
                patch_density_cost_bytes(array.len(), extract_patch_count(&comp_codes));
            let penalized_dict_bytes = comp_values
                .nbytes()
                .saturating_add(comp_codes.nbytes())
                .saturating_add(patch_cost);
            assert!(
                compressed.nbytes() <= penalized_dict_bytes * 110 / 100 + 128,
                "full ({} B) exceeded penalized dict ({penalized_dict_bytes} B incl. {patch_cost} B patch cost) by >10% + 128 B:\nfull:\n{}\ncomp_values:\n{}\ncomp_codes:\n{}",
                compressed.nbytes(),
                compressed.display_tree(),
                comp_values.display_tree(),
                comp_codes.display_tree()
            );
        }
        Ok(())
    }

    #[test]
    fn delta_beats_int_dict_on_sorted_and_quadratic_keys() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let default_compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();
        let reversed_delta = CascadingCompressor::new(vec![
            &IntDictScheme,
            &DELTA_SCHEME,
            &FOR_V1,
            &BITPACKING,
            &SequenceScheme,
        ]);

        for (len, repeats) in [(8_192usize, 2usize), (20_000, 2), (40_000, 3)] {
            let quadratic = PrimitiveArray::from_iter((0..len).map(|i| {
                let k = (i / repeats) as i64;
                k * k
            }))
            .into_array();
            let linear = PrimitiveArray::from_iter((0..len).map(|i| ((i / repeats) as i64) * 100))
                .into_array();
            for (kind, array) in [("quadratic", &quadratic), ("linear", &linear)] {
                for comp in [&*default_compressor, &reversed_delta] {
                    let out = comp.compress(array, &mut ctx)?;
                    assert!(
                        out.is::<Delta>(),
                        "expected Delta on {kind} len={len} repeats={repeats}, got {} ({} B):\n{}",
                        out.encoding_id(),
                        out.nbytes(),
                        out.display_tree()
                    );
                    assert_arrays_eq!(out, array, &mut ctx);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn per_block_bitpacking_beats_int_dict_on_runs_then_random() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let default_compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        for (len, prefix_len, run_len) in [
            (20_000usize, 16_000usize, 3usize),
            (20_000, 16_000, 4),
            (20_000, 16_000, 8),
            (131_072, 91_750, 4),
        ] {
            let mut state = 0x1234_5678_9abc_def0_u64;
            let runs_then_random = PrimitiveArray::from_iter((0..len).map(|i| {
                if i < prefix_len {
                    ((i / run_len) % 8) as i64
                } else {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 32) & 0xffff) as i64
                }
            }))
            .into_array();
            let rtr_out = default_compressor.compress(&runs_then_random, &mut ctx)?;
            assert!(
                rtr_out.is::<BitPacked>() || rtr_out.is::<vortex_fastlanes::FoR>(),
                "expected BitPacked/FoR on len={len} run_len={run_len}, got {} ({} B):\n{}",
                rtr_out.encoding_id(),
                rtr_out.nbytes(),
                rtr_out.display_tree()
            );
            assert_arrays_eq!(rtr_out, runs_then_random, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn run_encoded_dict_kept_when_peer_lacks_matching_encoding() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // FloatDict(codes: RunEnd) in core-edition BtrBlocks (without preview `DeltaScheme`):
        // 512 distinct non-ALP f64s in 512 runs of 128. There is no `FloatRunEndScheme` (only
        // `FloatRLEScheme`, which produces `fastlanes.rle` at ~28.8 KB), so `FloatDict` must NOT
        // defer to `FloatRLE` and instead emit `Dict(RunEnd)` (~7.2 KB).
        let core_compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .exclude_schemes([DELTA_SCHEME.id()])
            .build();
        let float_runs_512 = PrimitiveArray::from_iter(
            (0..65_536usize).map(|i| PI * ((i / 128) as f64 + 1.0) + E / ((i / 128) as f64 + 3.0)),
        )
        .into_array();
        let float_out_core = core_compressor.compress(&float_runs_512, &mut ctx)?;
        assert!(
            float_out_core.is::<Dict>() && float_out_core.nbytes() < 8_000,
            "expected FloatDict(RunEnd) < 8,000 B instead of FloatRLE (~28.8 KB), got {} ({} B):\n{}",
            float_out_core.encoding_id(),
            float_out_core.nbytes(),
            float_out_core.display_tree()
        );
        assert_arrays_eq!(float_out_core, float_runs_512, &mut ctx);
        Ok(())
    }

    #[cfg(feature = "pco")]
    #[test]
    fn compact_pretrial_widens_u8_codes_to_u16_for_pco_near_256_distinct() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compact = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .with_compact()
            .unrestricted()
            .build();

        // 131,072 non-ALP f64s over 298 distinct values: 95% drawn from 8 hot values and 5%
        // across 290 tail values so the 8,192-row pre-trial observes `dict_len = 226 <= 256`
        // (`u8` codes) while `est_entries = 260 > 256` predicts `u16` codes on the full chunk.
        // Without widening `u8 -> u16` before pre-trial compression (so `PcoScheme` prices the
        // codes) AND skipping the bit-packing step-function `extra_code_bytes` charge on
        // entropy-coded `sample_codes`, the pre-trial rejects `Dict` (~58.9 KB) and falls back
        // to `Pco` (~76.3 KB).
        let sm = |mut x: u64| -> u64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let palette: Vec<f64> = (0..298u64)
            .map(|k| 1.0 + ((sm(k + 1) & 0x0003_ffff) as f64) * 2.0f64.powi(-40))
            .collect();
        let array = PrimitiveArray::from_iter((0..131_072usize).map(|i| {
            let h = sm(i as u64);
            if i % 20 != 0 {
                palette[(h % 8) as usize]
            } else {
                palette[8 + (h % 290) as usize]
            }
        }))
        .into_array();

        let out = compact.compress(&array, &mut ctx)?;
        assert!(
            out.is::<Dict>() && out.nbytes() < 62_000,
            "expected FloatDict(Pco) < 62,000 B across u8->u16 boundary (vs Pco ~76.3 KB), got {} ({} B):\n{}",
            out.encoding_id(),
            out.nbytes(),
            out.display_tree()
        );
        assert_arrays_eq!(out, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn int_dict_defers_run_encoded_codes_to_peer_runend() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let run_vals: Vec<i64> = (0..512i64)
            .map(|k| (1i64 << 48) + k * 1_000_000_007)
            .collect();
        // Variable run lengths (`13, 17, 23, 19`, average `18`) over `512` wide values across
        // `262,144` rows: `RunEndScheme`'s 1% sample pays unamortized `Dict.values` overhead so
        // `IntDictScheme` would win selection, while full `RunEnd(ends, Dict)` and `Dict(RunEnd)`
        // tie in byte size (so `verify_runner_up`'s strict `<` for Dict-bearing rivals cannot
        // override); only run deferral in `numeric_candidate` ensures root `RunEnd` wins.
        let run_lens = [13usize, 17, 23, 19];
        let mut values = Vec::with_capacity(262_144);
        let mut run_idx = 0usize;
        while values.len() < 262_144 {
            let v = run_vals[(run_idx.wrapping_mul(73)) % run_vals.len()];
            let rlen = run_lens[run_idx % run_lens.len()].min(262_144 - values.len());
            values.resize(values.len() + rlen, v);
            run_idx += 1;
        }
        let array = PrimitiveArray::from_iter(values).into_array();

        let compressor =
            CascadingCompressor::new(vec![&IntDictScheme, &RunEndScheme, &FOR_V1, &BITPACKING]);
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(
            compressed.is::<RunEnd>(),
            "expected root RunEnd via run deferral, got {} ({} B):\n{}",
            compressed.encoding_id(),
            compressed.nbytes(),
            compressed.display_tree()
        );
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn large_hot_plus_unique_dict_keeps_bitpacked_codes_and_periodic_runs_pick_dict()
    -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let default_compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        // 1. 131,072 wide i64s: 80% drawn from 8 hot values + 20% unique (`~26,222` distinct).
        // `IntDict` preserves `BitPacked` codes (~338.8 KB) instead of bloating to raw `u16`
        // codes (~394.2 KB).
        let sm = |mut x: u64| -> u64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let wide = |k: u64| (sm(k ^ 0xabcdef) >> 14) as i64;
        let hot_plus_unique = PrimitiveArray::from_iter((0..131_072u64).map(|i| {
            if i % 5 == 0 {
                wide(8 + i / 5)
            } else {
                wide(sm(i) % 8)
            }
        }))
        .into_array();
        let hot_out = default_compressor.compress(&hot_plus_unique, &mut ctx)?;
        assert!(
            hot_out.is::<Dict>() && hot_out.nbytes() < 350_000,
            "expected Dict < 350,000 B (bit-packed codes), got {} ({} B):\n{}",
            hot_out.encoding_id(),
            hot_out.nbytes(),
            hot_out.display_tree()
        );
        assert_arrays_eq!(hot_out, hot_plus_unique, &mut ctx);

        // 2. 32,768-row periodic runs of 28 over 696 strided values (`10_000_000 + k * 977`):
        // `Dict(RunEnd)` (~4,218 B) beats root `RunEnd` (~5,580 B).
        let periodic = PrimitiveArray::from_iter(
            (0..32_768u64).map(|i| 10_000_000 + ((i / 28) % 696) as i64 * 977),
        )
        .into_array();
        let periodic_out = default_compressor.compress(&periodic, &mut ctx)?;
        assert!(
            periodic_out.nbytes() <= 4_800,
            "expected <= 4,800 B on 32,768-row periodic runs, got {} ({} B):\n{}",
            periodic_out.encoding_id(),
            periodic_out.nbytes(),
            periodic_out.display_tree()
        );
        assert_arrays_eq!(periodic_out, periodic, &mut ctx);
        Ok(())
    }
}
