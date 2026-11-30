// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression round trips and regressions involving the built-in schemes.
//!
//! These tests cover scheme composition and configuration. Individual encoding kernels and the
//! generic selection algorithm are tested in their owning crates.

use std::f64::consts::PI;
use std::iter;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use hegel::TestCase;
use hegel::generators as gs;
use rand::Rng;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPArraySlotsExt;
use vortex_array::ArrayId;
#[cfg(feature = "zstd")]
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::sum::sum;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::TemporalArray;
use vortex_array::arrays::VarBin;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::arrays::patched::use_experimental_patches;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_compressor::CascadingCompressor;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::CompressorContext;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_compressor::stats::ArrayAndStats;
use vortex_datetime_parts::DateTimeParts;
#[cfg(feature = "zstd")]
use vortex_edition::EDITION_DECLARATIONS;
#[cfg(feature = "zstd")]
use vortex_edition::EDITION_FAMILIES;
#[cfg(feature = "zstd")]
use vortex_edition::EditionId;
#[cfg(feature = "zstd")]
use vortex_edition::EditionSessionExt;
#[cfg(feature = "zstd")]
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::Delta;
use vortex_fastlanes::FoR;
use vortex_fastlanes::FoRArraySlotsExt;
use vortex_mask::Mask;
use vortex_onpair::DEFAULT_CONFIG;
use vortex_onpair::OnPair;
use vortex_pivco::Pivco;
use vortex_pivco::PivcoArrayExt;
use vortex_pivco::pivco_id;
use vortex_session::VortexSession;
use vortex_sparse::Sparse;

use crate::BtrBlocksCompressor;
use crate::BtrBlocksCompressorBuilder;
use crate::ChildDecision;
use crate::ChildPolicy;
use crate::ChildRequest;
use crate::SESSION;
use crate::Scheme;
use crate::SchemeExt;
#[cfg(feature = "zstd")]
use crate::schemes::binary;
use crate::schemes::binary::VarBinScheme;
use crate::schemes::boolean::BoolRunEndScheme;
use crate::schemes::fixed_size_list::FixedSizeListSparseScheme;
use crate::schemes::float::ALPRDScheme;
use crate::schemes::float::ALPScheme;
#[cfg(feature = "pco")]
use crate::schemes::float::PcoScheme as FloatPcoScheme;
use crate::schemes::integer::BitPackingScheme;
#[cfg(feature = "pco")]
use crate::schemes::integer::PcoScheme as IntPcoScheme;
use crate::schemes::integer::PivcoScheme;
use crate::schemes::integer::RunEndScheme;
#[cfg(feature = "zstd")]
use crate::schemes::string;
use crate::schemes::string::FSSTScheme;
use crate::schemes::string::OnPairScheme;
use crate::schemes::temporal::TemporalScheme;

#[track_caller]
fn assert_roundtrip(compressor: &BtrBlocksCompressor, input: &ArrayRef) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressed = compressor.compress(input, &mut ctx)?;
    assert_arrays_eq!(&compressed, input, &mut ctx);

    Ok(compressed)
}

#[rstest]
#[case::runs(false)]
#[case::scattered(true)]
fn test_sparse_boolean_compression(
    #[case] scattered: bool,
    #[values(false, true)] invert: bool,
    #[values(0, 5)] offset: usize,
) -> VortexResult<()> {
    let input = BoolArray::from_iter((0..100_000).map(|i| {
        let value = if scattered {
            i % 100 == 0
        } else {
            (1000..2000).contains(&i)
        };
        value ^ invert
    }))
    .into_array();
    let input = input.slice(offset..99_997)?;
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.nbytes() < input.nbytes() / 4);
    Ok(())
}

#[rstest]
fn test_container_validity_is_compressed(
    #[values("struct", "list", "listview", "fixed_size_list")] kind: &str,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validity = Validity::Array(
        BoolArray::from_iter((0..100_000).map(|i| (1000..2000).contains(&i))).into_array(),
    );
    let elements = PrimitiveArray::from_iter(0..100_000i32).into_array();
    let input = match kind {
        "struct" => {
            StructArray::try_new(["value"].into(), [elements], 100_000, validity)?.into_array()
        }
        "list" => ListArray::try_new(
            elements,
            PrimitiveArray::from_iter(0..=100_000u32).into_array(),
            validity,
            &mut ctx,
        )?
        .into_array(),
        "listview" => ListViewArray::try_new(
            elements,
            PrimitiveArray::from_iter(0..100_000u32).into_array(),
            PrimitiveArray::from_iter(iter::repeat_n(1u32, 100_000)).into_array(),
            validity,
            &mut ctx,
        )?
        .into_array(),
        "fixed_size_list" => {
            FixedSizeListArray::try_new(elements, 1, validity, 100_000)?.into_array()
        }
        _ => unreachable!(),
    };
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

#[rstest]
fn test_leaf_validity_is_compressed(
    #[values("bool", "integer", "float", "decimal", "string")] kind: &str,
) -> VortexResult<()> {
    let validity = Validity::Array(
        BoolArray::from_iter((0..100_000).map(|i| (1000..2000).contains(&i))).into_array(),
    );
    let input = match kind {
        "bool" => BoolArray::new(
            BitBuffer::from_iter((0..100_000).map(|i| i % 2 == 0)),
            validity,
        )
        .into_array(),
        "integer" => PrimitiveArray::new(Buffer::from_iter(0..100_000i64), validity).into_array(),
        "float" => PrimitiveArray::new(
            Buffer::from_iter((0..100_000).map(|i| f64::from(i) / 3.0)),
            validity,
        )
        .into_array(),
        "decimal" => DecimalArray::new(
            (0..100_000i64).collect(),
            DecimalDType::new(12, 2),
            validity,
            &mut SESSION.create_execution_ctx(),
        )
        .into_array(),
        "string" => VarBinViewArray::from_iter(
            (0..100_000).map(|i| (1000..2000).contains(&i).then(|| format!("value-{i}"))),
            DType::Utf8(Nullability::Nullable),
        )
        .into_array(),
        _ => unreachable!(),
    };
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

#[test]
fn test_default_compressor_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let integers = PrimitiveArray::from_option_iter(
        (0..2048i32).map(|i| (i % 7 != 0).then_some(1_000_000 + (i * 37) % 100)),
    );
    let floats = PrimitiveArray::from_iter((0..2048).map(|i| f64::from(i) / 100.0));
    let strings = VarBinViewArray::from_iter(
        (0..2048).map(|i| (i % 7 != 0).then(|| format!("https://example.com/products/{i}"))),
        DType::Utf8(Nullability::Nullable),
    );
    let binary = VarBinViewArray::from_iter(
        (0..2048).map(|i| (i % 7 != 0).then(|| format!("PREFIX_{i:09}").into_bytes())),
        DType::Binary(Nullability::Nullable),
    );
    let decimals = DecimalArray::new(
        (0..2048i64).map(|i| i * 123).collect(),
        DecimalDType::new(12, 2),
        Validity::NonNullable,
        &mut ctx,
    );
    let timestamps = TemporalArray::new_timestamp(
        PrimitiveArray::from_iter((0..2048i64).map(|i| 1_700_000_000_000_000 + i * 123_456))
            .into_array(),
        TimeUnit::Microseconds,
        None,
    );
    let elements = StructArray::from_fields(&[
        ("integer", integers.into_array()),     //
        ("float", floats.into_array()),         //
        ("string", strings.into_array()),       //
        ("binary", binary.into_array()),        //
        ("decimal", decimals.into_array()),     //
        ("timestamp", timestamps.into_array()), //
    ])?;
    let offsets = PrimitiveArray::from_iter((0..=2048i32).step_by(4));
    let input = ListArray::try_new(
        elements.into_array(),
        offsets.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();

    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.nbytes() < input.nbytes());

    Ok(())
}

#[rstest]
#[case::seconds(TimeUnit::Seconds)]
#[case::milliseconds(TimeUnit::Milliseconds)]
fn test_extreme_timestamps_roundtrip(#[case] unit: TimeUnit) -> VortexResult<()> {
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let input = TemporalArray::new_timestamp(
        PrimitiveArray::from_iter((0..2048i64).map(|i| match i % 3 {
            0 => i64::MAX - i,
            1 => i64::MIN + i,
            _ => 1_700_000_000 + i,
        }))
        .into_array(),
        unit,
        None,
    )
    .into_array();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.is::<DateTimeParts>());

    Ok(())
}

#[rstest]
#[case::unaligned({
    let mut rng = StdRng::seed_from_u64(7);
    let mut value = 500_000i32;
    PrimitiveArray::from_iter((0..1025).map(|_| {
        value += 1 + (rng.next_u32() % 6) as i32;
        value
    }))
})]
#[case::nullable_unaligned(
    PrimitiveArray::from_option_iter(iter::once(None).chain((1i32..=100_000).map(Some)))
)]
fn test_delta_unaligned_roundtrip(#[case] input: PrimitiveArray) -> VortexResult<()> {
    // Zero-padding the final chunk used to inflate the delta span and reject this scheme.
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let input = input.into_array();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.is::<Delta>());

    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(sum(&compressed, &mut ctx)?, sum(&input, &mut ctx)?);

    Ok(())
}

/// Series of 30-second timestamps, each with an occasional missed scrape, that restart in the
/// middle of a FastLanes chunk. Each restart leaves one large negative residual, which used to
/// inflate Delta's estimated span to the full width, although the cascade under Delta patches
/// those few outliers.
#[test]
fn test_delta_chosen_for_restarting_series() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(7);
    let mut ts = 0i64;
    let input = PrimitiveArray::from_iter((0..131_072).map(|i| {
        if i % 30_000 == 0 {
            ts = 1_700_000_000_000;
        }
        ts += if rng.next_u32() % 1000 == 0 {
            60_000
        } else {
            30_000
        };
        ts
    }))
    .into_array();

    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(compressed.is::<Delta>());
    assert!(compressed.nbytes() * 16 < input.nbytes());

    Ok(())
}

/// Fixed-size lists of random bytes, like UUIDs, with the rows `is_valid` picks valid. The null
/// rows hold zeros, as Arrow's fixed-size binary arrays do.
fn random_byte_lists(rows: usize, is_valid: impl Fn(usize) -> bool) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let elements = (0..rows * 16)
        .map(|i| {
            if is_valid(i / 16) {
                rng.next_u32().to_le_bytes()[0]
            } else {
                0
            }
        })
        .collect::<Buffer<u8>>();
    let validity = Validity::from_iter((0..rows).map(&is_valid));
    FixedSizeListArray::new(elements.into_array(), 16, validity, rows).into_array()
}

#[rstest]
#[case::mostly_null(8_000, |row| row % 20 == 0, true)]
#[case::very_sparse(100_000, |row| row % 20_000 == 1_234, true)]
#[case::half_null(8_000, |row| row % 2 == 0, true)]
// Dropping one row in twenty saves less than storing the valid rows' positions costs.
#[case::few_nulls(8_000, |row| row % 20 != 0, false)]
#[case::all_valid(8_000, |_| true, false)]
fn test_fixed_size_list_drops_null_rows(
    #[case] rows: usize,
    #[case] is_valid: fn(usize) -> bool,
    #[case] sparse: bool,
) -> VortexResult<()> {
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let input = random_byte_lists(rows, is_valid);
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert_eq!(
        compressed.is::<Sparse>(),
        sparse,
        "{}",
        compressed.display_tree()
    );

    Ok(())
}

#[test]
fn test_fixed_size_list_prefers_dense_when_elements_compress_better_than_sparse() -> VortexResult<()>
{
    static FSL_PROBE: PrimitiveProbe = PrimitiveProbe::new("test.fsl_probe", PType::U8, false);
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .with_new_scheme(&FSL_PROBE)
        .build();
    let rows = 8_000;
    let list_size: u32 = 16;

    // 50% pseudo-random nulls with constant elements: dense FixedSizeList compresses elements to a
    // constant + 1-bit/row validity (~1 KiB), far smaller than Sparse with ~4,000 random indices.
    let mut rng = StdRng::seed_from_u64(123);
    let validity = Validity::from_iter((0..rows).map(|_| rng.next_u32() % 2 == 0));
    let elements = Buffer::from_iter(iter::repeat_n(42u64, rows * list_size as usize)).into_array();
    let dense_friendly = FixedSizeListArray::new(elements, list_size, validity, rows).into_array();
    let compressed_dense = assert_roundtrip(&compressor, &dense_friendly)?;
    assert!(
        compressed_dense.is::<FixedSizeList>(),
        "expected dense FixedSizeList over Sparse:\n{}",
        compressed_dense.display_tree()
    );

    // 95% nulls with random elements still pick Sparse, and dense runs only on the sample.
    FSL_PROBE.reset();
    let mut sparse_rng = StdRng::seed_from_u64(456);
    let valid_flags: Vec<bool> = (0..rows).map(|_| sparse_rng.next_u32() % 20 == 0).collect();
    let sparse_friendly = random_byte_lists(rows, |row| valid_flags[row]);
    let compressed_sparse = assert_roundtrip(&compressor, &sparse_friendly)?;
    assert!(
        compressed_sparse.is::<Sparse>(),
        "expected Sparse for 95%-null random FixedSizeList:\n{}",
        compressed_sparse.display_tree()
    );
    let max_len = FSL_PROBE.max_len.load(Ordering::Relaxed);
    assert!(max_len > 0 && max_len < rows * 16, "saw max_len={max_len}");

    Ok(())
}

/// Records root-depth primitive evaluations and optionally compresses constant `u64` leaves.
#[derive(Debug)]
struct PrimitiveProbe {
    name: &'static str,
    ptype: PType,
    compress_constant_u64: bool,
    calls: AtomicUsize,
    max_len: AtomicUsize,
}

impl PrimitiveProbe {
    const fn new(name: &'static str, ptype: PType, compress_constant_u64: bool) -> Self {
        Self {
            name,
            ptype,
            compress_constant_u64,
            calls: AtomicUsize::new(0),
            max_len: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
        self.max_len.store(0, Ordering::Relaxed);
    }
}

impl Scheme for PrimitiveProbe {
    fn scheme_name(&self) -> &'static str {
        self.name
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Primitive(p) if p.ptype() == self.ptype)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if compress_ctx.cascade_history().is_empty() {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.max_len
                .fetch_max(data.array().len(), Ordering::Relaxed);
        }
        if self.compress_constant_u64 {
            return CompressionEstimate::Verdict(EstimateVerdict::Ratio(100.0));
        }
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        Ok(ConstantArray::new(7u64, data.array().len()).into_array())
    }
}

#[test]
fn test_nested_nullable_fsl_bounds_recursive_trials() -> VortexResult<()> {
    static LEAF: PrimitiveProbe = PrimitiveProbe::new("test.nested_leaf", PType::U64, true);
    LEAF.reset();
    let comp = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&FixedSizeListSparseScheme)
        .with_new_scheme(&LEAF)
        .build();

    let depth = 6usize;
    let rows = 4_096usize;
    let mut current = PrimitiveArray::from_iter(iter::repeat_n(7u64, rows)).into_array();
    for level in 0..depth {
        let validity = Validity::Array(
            BoolArray::from_iter((0..rows).map(|i| ((i >> level) & 1) == 0)).into_array(),
        );
        current = FixedSizeListArray::new(current, 1, validity, rows).into_array();
    }

    let result = assert_roundtrip(&comp, &current)?;
    assert!(result.is::<FixedSizeList>(), "{}", result.encoding_id());
    let calls = LEAF.calls.load(Ordering::Relaxed);
    assert!(
        calls <= 2 * depth + 1,
        "expected <= {} leaf calls, saw {calls}",
        2 * depth + 1
    );
    Ok(())
}

#[test]
fn test_temporal_avoids_full_storage_compression() -> VortexResult<()> {
    static PROBE: PrimitiveProbe = PrimitiveProbe::new("test.temporal_probe", PType::I64, false);
    PROBE.reset();
    let comp = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&TemporalScheme)
        .with_new_scheme(&RunEndScheme)
        .with_new_scheme(&PROBE)
        .build();

    let rows = 4_096;
    let storage =
        PrimitiveArray::from_iter((0..rows as i64).map(|i| 1_700_000_000_000 + i * 1_000))
            .into_array();
    let timestamps =
        TemporalArray::new_timestamp(storage, TimeUnit::Milliseconds, None).into_array();

    let result = assert_roundtrip(&comp, &timestamps)?;
    assert!(result.is::<DateTimeParts>(), "{}", result.encoding_id());
    let max_len = PROBE.max_len.load(Ordering::Relaxed);
    assert!(max_len > 0 && max_len < rows, "saw max_len={max_len}");
    Ok(())
}

#[cfg(feature = "zstd")]
#[rstest]
#[case::array_level(CORE_2026_08_3, vortex_zstd::Zstd.id())]
#[case::buffer_level(vortex_zstd::editions::ZSTD_2026_02, vortex_zstd::ZstdBuffers.id())]
fn test_cuda_binary_zstd_follows_editions(
    #[case] edition: EditionId,
    #[case] expected: ArrayId,
) -> VortexResult<()> {
    let values: Vec<_> = (0..1024u32)
        .map(|i| {
            let mut value = Vec::from(&b"common binary payload prefix "[..]);
            value.extend_from_slice(&i.to_le_bytes());
            value.extend_from_slice(&[b'x'; 96]);
            value
        })
        .collect();
    let input = VarBinViewArray::from_iter_bin(values.iter().map(Vec::as_slice)).into_array();

    // The CUDA preset enables both Zstd schemes; the edition filter must choose between them.
    let session = VortexSession::empty();
    vortex_zstd::initialize(&session);
    for family in EDITION_FAMILIES {
        session.editions().declare_family(family)?;
    }
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(edition)?;
    let compressor = BtrBlocksCompressorBuilder::from_session(&session)
        .only_cuda_compatible()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert_eq!(compressed.encoding_id(), expected);

    Ok(())
}

static BITPACKING_V1: BitPackingScheme = BitPackingScheme::v1();
static BITPACKING_V2: BitPackingScheme = BitPackingScheme::v2();

/// A scheme that stores its input's validity registers it, so it is compressed.
#[rstest]
#[case::bitpacking_v1(&BITPACKING_V1)]
#[case::bitpacking_v2(&BITPACKING_V2)]
#[cfg_attr(feature = "pco", case::pco(&IntPcoScheme))]
fn test_integer_scheme_compresses_its_validity(
    #[case] scheme: &'static dyn Scheme,
) -> VortexResult<()> {
    let input = PrimitiveArray::from_option_iter(
        (0..100_000i32).map(|i| (!(1000..2000).contains(&i)).then_some(i % 100)),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is_canonical(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

#[rstest]
#[case::saves_one_bit(64, false)]
#[case::saves_four_bits(8, true)]
fn test_bitpacking_skips_small_savings(
    #[case] min_value: u8,
    #[case] expect_packed: bool,
) -> VortexResult<()> {
    let input = PrimitiveArray::from_iter((0..7u8).cycle().take(10_000).map(|v| min_value + v))
        .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&BITPACKING_V2)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert_eq!(
        compressed.is::<BitPacked>(),
        expect_packed,
        "{}",
        compressed.encoding_id()
    );
    assert_eq!(
        compressed.is::<Primitive>(),
        !expect_packed,
        "{}",
        compressed.encoding_id()
    );
    Ok(())
}

/// A float scheme that stores its input's validity registers it, so it is compressed.
#[rstest]
#[case::alprd(&ALPRDScheme)]
#[cfg_attr(feature = "pco", case::pco(&FloatPcoScheme))]
fn test_float_scheme_compresses_its_validity(
    #[case] scheme: &'static dyn Scheme,
) -> VortexResult<()> {
    let input = PrimitiveArray::from_option_iter(
        (0..100_000).map(|i| (!(1000..2000).contains(&i)).then(|| f64::from(i).sqrt())),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is_canonical(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

/// ALP stores the values it cannot encode as patches, which it keeps as they are.
#[test]
fn test_alp_keeps_its_patches() -> VortexResult<()> {
    let input = PrimitiveArray::from_iter((0..100_000).map(|i| {
        if i % 1000 == 0 {
            PI
        } else {
            f64::from(i % 1000) / 10.0
        }
    }))
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&ALPScheme)
        .with_new_scheme(&BITPACKING_V1)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    let alp = if use_experimental_patches() {
        compressed
            .as_opt::<Patched>()
            .ok_or_else(|| vortex_err!("expected Patched, got {}", compressed.encoding_id()))?
            .inner()
            .clone()
    } else {
        compressed
    };
    let alp = alp
        .as_opt::<ALP>()
        .ok_or_else(|| vortex_err!("expected ALP, got {}", alp.encoding_id()))?;
    assert!(
        alp.encoded().is::<BitPacked>(),
        "{}",
        alp.encoded().encoding_id()
    );
    assert_eq!(
        alp.patches().is_some(),
        !use_experimental_patches(),
        "the patches are inside ALP unless a Patched array wraps it"
    );
    Ok(())
}

static ONPAIR: OnPairScheme = OnPairScheme::new(DEFAULT_CONFIG.max_dict_bits);

/// A string or binary scheme that stores its input's validity registers it, so it is compressed.
#[rstest]
#[case::fsst(&FSSTScheme, DType::Utf8(Nullability::Nullable))]
#[case::onpair(&ONPAIR, DType::Utf8(Nullability::Nullable))]
#[cfg_attr(feature = "zstd", case::string_zstd(&string::ZstdScheme, DType::Utf8(Nullability::Nullable)))]
#[cfg_attr(
    feature = "zstd",
    case::string_zstd_buffers(&string::ZstdBuffersScheme, DType::Utf8(Nullability::Nullable))
)]
#[cfg_attr(feature = "zstd", case::binary_zstd(&binary::ZstdScheme, DType::Binary(Nullability::Nullable)))]
#[cfg_attr(
    feature = "zstd",
    case::binary_zstd_buffers(&binary::ZstdBuffersScheme, DType::Binary(Nullability::Nullable))
)]
fn test_bytes_scheme_compresses_its_validity(
    #[case] scheme: &'static dyn Scheme,
    #[case] dtype: DType,
) -> VortexResult<()> {
    let input = VarBinViewArray::from_iter(
        (0..100_000).map(|i| {
            (!(1000..2000).contains(&i)).then(|| format!("value-{}", i % 100).into_bytes())
        }),
        dtype,
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is_canonical(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

/// Zstd compacts its input's buffers, which rebuilds the array, and still stores the input's
/// validity compressed.
#[cfg(feature = "zstd")]
#[rstest]
#[case::string(&string::ZstdScheme, DType::Utf8(Nullability::Nullable))]
#[case::binary(&binary::ZstdScheme, DType::Binary(Nullability::Nullable))]
fn test_zstd_compacts_and_compresses_its_validity(
    #[case] scheme: &'static dyn Scheme,
    #[case] dtype: DType,
) -> VortexResult<()> {
    // Values longer than 12 bytes live in the data buffers, and the slice references a tenth of
    // them, so compaction rewrites the array.
    let input = VarBinViewArray::from_iter(
        (0..200_000).map(|i| {
            (!(1000..2000).contains(&i))
                .then(|| format!("an outlined value {}", i % 100).into_bytes())
        }),
        dtype,
    )
    .into_array()
    .slice(0..20_000)?;
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is_canonical(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

/// The VarBin scheme rebuilds the validity bitmap, which it compresses rather than writing out
/// raw.
#[test]
fn test_varbin_validity_is_compressed() -> VortexResult<()> {
    let input = VarBinViewArray::from_iter(
        (0..100_000)
            .map(|i| (!(1000..2000).contains(&i)).then(|| format!("value-{i}").into_bytes())),
        DType::Binary(Nullability::Nullable),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&VarBinScheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(compressed.is::<VarBin>(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

/// Sparse stores each null as a patch, so a quarter of nulls among mostly-zero values must not
/// pick it. This is the shape of a genotype column: most samples are homozygous reference (0),
/// about a fifth have no call (null), and a few carry an alternate allele.
#[test]
fn test_sparse_counts_nulls_as_patches() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(0);
    let len = 131_072;
    let input = PrimitiveArray::from_option_iter((0..len).map(|_| {
        let draw = rng.next_u32() % 400;
        if draw < 100 {
            None
        } else if draw < 103 {
            Some(1u8)
        } else {
            Some(0u8)
        }
    }))
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is::<Sparse>(), "{}", compressed.display_tree());
    // A raw validity bitmap is len / 8 bytes; the values cost little beyond it.
    assert!(
        compressed.nbytes() < len / 8 + len / 16,
        "{}",
        compressed.display_tree()
    );
    Ok(())
}

/// Unique text cut at random offsets from a pool of prose, like the comment columns of TPC-H.
fn unique_prose(rows: usize, seed: u64) -> ArrayRef {
    const SYLLABLES: &[&str] = &[
        "ac", "count", "pack", "age", "re", "quest", "de", "pos", "it", "in", "struct", "ion",
        "the", "od", "ol", "ite", "pin", "to", "bean", "fox", "id", "ea", "pend", "enc", "ex",
        "cuse", "plate", "let", "asym", "ptote", "court", "dol", "phin", "mul", "ti", "pli", "er",
        "saut", "erne", "wart", "hog", "fret", "din", "os", "at", "tain", "mint", "sum", "as",
        "braid", "hock", "ey", "play", "fur", "ious", "ly", "care", "fill", "quick", "sly",
    ];

    let mut rng = StdRng::seed_from_u64(seed);
    let words: Vec<String> = (0..300)
        .map(|_| {
            (0..rng.random_range(1..4))
                .map(|_| SYLLABLES[rng.random_range(0..SYLLABLES.len())])
                .collect()
        })
        .collect();

    let mut pool = String::new();
    while pool.len() < 1 << 20 {
        pool.push_str(&words[rng.random_range(0..words.len())]);
        pool.push(' ');
    }

    let values = (0..rows).map(|_| {
        let len = rng.random_range(19..79);
        let start = rng.random_range(0..pool.len() - len);
        &pool[start..start + len]
    });
    VarBinViewArray::from_iter_str(values).into_array()
}

/// The sampled estimates used to flip between FSST and OnPair from chunk to chunk on unique text,
/// although OnPair is clearly smaller on every one of them at full size.
#[test]
fn test_unique_text_selects_onpair_on_every_chunk() -> VortexResult<()> {
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();

    for seed in 0..8 {
        let compressed = assert_roundtrip(&compressor, &unique_prose(16_384, seed))?;
        assert!(
            compressed.is::<OnPair>(),
            "chunk {seed} compressed to {}",
            compressed.encoding_id()
        );
    }

    Ok(())
}

/// Keeps every child a scheme registers.
#[derive(Debug)]
struct KeepEverything;

impl ChildPolicy for KeepEverything {
    fn decide(&self, _request: &ChildRequest<'_>) -> ChildDecision {
        ChildDecision::Keep
    }
}

#[rstest]
#[case::schemes_decide(false)]
#[case::policy_keeps(true)]
fn test_child_policy_overrides_schemes(#[case] keep: bool) -> VortexResult<()> {
    let input = PrimitiveArray::from_iter((0..1_000_000).map(|i| i / 100)).into_array();
    let mut builder = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&RunEndScheme)
        .with_new_scheme(&BITPACKING_V1);
    if keep {
        builder = builder.with_child_policy(Arc::new(KeepEverything));
    }
    let compressed = assert_roundtrip(&builder.build(), &input)?;

    assert!(compressed.is::<RunEnd>(), "{}", compressed.encoding_id());
    let children_canonical = compressed
        .slots()
        .iter()
        .flatten()
        .all(ArrayRef::is_canonical);
    assert_eq!(children_canonical, keep);
    Ok(())
}

static PIVCO_PH: PivcoScheme = PivcoScheme::ph();
static PIVCO_PHA: PivcoScheme = PivcoScheme::pha();
static PIVCO_OP_PHA: PivcoScheme = PivcoScheme::op_pha();
static PIVCO_AUTO: PivcoScheme = PivcoScheme::auto();

fn check_pivco_scheme_roundtrip<T>(tc: &TestCase) -> VortexResult<()>
where
    T: NativePType + gs::Integer + 'static,
{
    let nullable = tc.draw(gs::booleans());
    let allow_for = tc.draw(gs::booleans());
    let scheme_idx = tc.draw(gs::integers::<u8>().max_value(3));
    let len = tc.draw(gs::integers::<usize>().min_value(1_024).max_value(2_048));
    let pattern: Vec<(T, bool)> = tc.draw(
        gs::vecs(gs::tuples2(gs::integers::<T>(), gs::booleans()))
            .min_size(1)
            .max_size(16),
    );
    let (values, valid): (Vec<T>, Vec<bool>) = pattern.iter().copied().cycle().take(len).unzip();

    let validity = if nullable {
        Validity::Array(BoolArray::from_iter(valid).into_array())
    } else {
        Validity::NonNullable
    };
    let input = PrimitiveArray::new(Buffer::from_iter(values), validity).into_array();

    let base_scheme: &'static PivcoScheme = match scheme_idx {
        0 => &PIVCO_AUTO,
        1 => &PIVCO_PH,
        2 => &PIVCO_PHA,
        _ => &PIVCO_OP_PHA,
    };
    let scheme: &'static dyn Scheme = if allow_for {
        base_scheme
    } else {
        base_scheme.refine(&|id: &ArrayId| *id == pivco_id())
    };
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    assert_roundtrip(&compressor, &input)?;
    Ok(())
}

#[hegel::test(test_cases = 50, print_blob = true)]
fn test_pivco_scheme_roundtrip_property(tc: TestCase) {
    match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => check_pivco_scheme_roundtrip::<u8>(&tc),
        1 => check_pivco_scheme_roundtrip::<u16>(&tc),
        2 => check_pivco_scheme_roundtrip::<u32>(&tc),
        3 => check_pivco_scheme_roundtrip::<u64>(&tc),
        4 => check_pivco_scheme_roundtrip::<i8>(&tc),
        5 => check_pivco_scheme_roundtrip::<i16>(&tc),
        6 => check_pivco_scheme_roundtrip::<i32>(&tc),
        _ => check_pivco_scheme_roundtrip::<i64>(&tc),
    }
    .vortex_expect("PivcoScheme round-trip property");
}

#[test]
fn test_pivco_scheme_presets_encode_pivco() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(42);
    let input = PrimitiveArray::from_iter((0..4_096).map(|_| {
        let u = rng.random_range(0..1000u32);
        if u < 900 {
            0u64
        } else if u < 980 {
            1
        } else {
            rng.random_range(2..4_096)
        }
    }))
    .into_array();

    for (scheme, expect_op) in [
        (&PIVCO_AUTO, false),
        (&PIVCO_PH, false),
        (&PIVCO_PHA, false),
        (&PIVCO_OP_PHA, true),
    ] {
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(scheme)
            .build();
        let compressed = assert_roundtrip(&compressor, &input)?;
        let pivco = compressed
            .as_opt::<Pivco>()
            .vortex_expect("expected Pivco on skewed u64 input");
        if expect_op {
            assert!(pivco.is_order_preserving());
        }
    }
    Ok(())
}

#[test]
fn test_pivco_scheme_ignores_dirty_negative_null_slots() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(271828);
    let len = 16_384usize;
    let mut values = Vec::with_capacity(len);
    let mut valid = Vec::with_capacity(len);
    for i in 0..len {
        if i % 13 == 0 {
            valid.push(false);
            values.push(if i % 26 == 0 { i64::MIN } else { -999_999 });
        } else {
            valid.push(true);
            let u = rng.random_range(0..1000u32);
            let v = if u < 900 {
                0i64
            } else if u < 980 {
                1
            } else {
                rng.random_range(2..64)
            };
            values.push(v);
        }
    }
    let input = PrimitiveArray::new(
        Buffer::from_iter(values),
        Validity::Array(BoolArray::from_iter(valid).into_array()),
    )
    .into_array();

    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&PIVCO_AUTO)
        .with_new_scheme(&BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;
    assert!(
        compressed.is::<Pivco>(),
        "expected unbiased Pivco when only null slots are negative, got {}",
        compressed.encoding_id()
    );
    Ok(())
}

#[test]
fn test_pivco_for_cascade_and_op_pha_promotion() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(2026_1126);
    let len = 16_384usize;

    let shifted_u64 = PrimitiveArray::from_iter((0..len).map(|_| {
        let u = rng.random_range(0..1000u32);
        let delta = if u < 900 {
            0u64
        } else if u < 980 {
            1
        } else {
            rng.random_range(2..4_096)
        };
        1_700_000_000_000u64 + delta
    }))
    .into_array();

    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&PIVCO_AUTO)
        .build();
    let compressed_u64 = assert_roundtrip(&compressor, &shifted_u64)?;
    let for_u64 = compressed_u64
        .as_opt::<FoR>()
        .vortex_expect("expected FoR(Pivco) on shifted skewed u64");
    let child_pivco = for_u64
        .encoded()
        .as_opt::<Pivco>()
        .vortex_expect("expected Pivco child under FoR");
    assert!(
        child_pivco.is_order_preserving(),
        "expected default auto PivcoScheme to promote low-penalty histogram to OrderPreserving"
    );

    assert_eq!(
        compressed_u64.execute_scalar(1_234, &mut ctx)?,
        shifted_u64.execute_scalar(1_234, &mut ctx)?
    );
    assert_arrays_eq!(
        &compressed_u64.slice(500..9_000)?,
        &shifted_u64.slice(500..9_000)?,
        &mut ctx
    );
    let take_idx = PrimitiveArray::from_iter([0u32, 7, 4_095, 4_096, 12_345]).into_array();
    assert_arrays_eq!(
        &compressed_u64.take(take_idx.clone())?,
        &shifted_u64.take(take_idx)?,
        &mut ctx
    );
    let mask = Mask::from_buffer(BitBuffer::from_iter((0..len).map(|i| i % 97 == 1)));
    assert_arrays_eq!(
        &compressed_u64.filter(mask.clone())?,
        &shifted_u64.filter(mask)?,
        &mut ctx
    );
    let rhs = ConstantArray::new(Scalar::from(1_700_000_000_001u64), len).into_array();
    assert_arrays_eq!(
        &compressed_u64.compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)?,
        &shifted_u64.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?,
        &mut ctx
    );

    let shifted_neg = PrimitiveArray::from_option_iter((0..len).map(|i| {
        if i % 19 == 0 {
            None
        } else {
            let u = rng.random_range(0..1000u32);
            let delta = if u < 880 {
                0i32
            } else if u < 970 {
                1
            } else {
                rng.random_range(2..2_048)
            };
            Some(-5_000 + delta)
        }
    }))
    .into_array();
    let compressed_neg = assert_roundtrip(&compressor, &shifted_neg)?;
    let for_neg = compressed_neg
        .as_opt::<FoR>()
        .vortex_expect("expected FoR(Pivco) on negative-min bounded-range i32");
    assert!(for_neg.encoded().is::<Pivco>());
    Ok(())
}

#[test]
fn test_pivco_honors_child_policy_on_validity() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(99);
    let input = PrimitiveArray::from_option_iter((0..16_384).map(|i| {
        if (1000..2000).contains(&i) {
            None
        } else {
            let u = rng.random_range(0..1000u32);
            let delta = if u < 900 {
                0u64
            } else if u < 980 {
                1
            } else {
                rng.random_range(2..2_048)
            };
            Some(1_700_000_000_000u64 + delta)
        }
    }))
    .into_array();

    for keep in [false, true] {
        let mut builder = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&PIVCO_AUTO)
            .with_new_scheme(&BoolRunEndScheme);
        if keep {
            builder = builder.with_child_policy(Arc::new(KeepEverything));
        }
        let compressed = assert_roundtrip(&builder.build(), &input)?;
        assert!(compressed.is::<FoR>(), "{}", compressed.encoding_id());
        let validity_array = compressed.validity()?.to_array(input.len());
        assert_eq!(validity_array.is_canonical(), keep);
    }
    Ok(())
}

#[test]
fn test_pivco_direct_encode_negative_without_prior_estimate() -> VortexResult<()> {
    #[derive(Debug)]
    struct DirectPivcoEncode {
        allow_for: bool,
    }

    impl Scheme for DirectPivcoEncode {
        fn scheme_name(&self) -> &'static str {
            "vortex.test.direct_pivco_encode"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            canonical.dtype().is_int()
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
        }

        fn compress(
            &self,
            compressor: &CascadingCompressor,
            data: &ArrayAndStats,
            compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            let scheme: &dyn Scheme = if self.allow_for {
                &PIVCO_AUTO
            } else {
                PIVCO_AUTO.refine(&|id: &ArrayId| *id == pivco_id())
            };
            let encoded = scheme.encode(data, &compress_ctx, exec_ctx)?;
            compressor.compress_encoded(scheme.id(), encoded, &compress_ctx, exec_ctx)
        }
    }

    static DIRECT_WITH_FOR: DirectPivcoEncode = DirectPivcoEncode { allow_for: true };
    static DIRECT_NO_FOR: DirectPivcoEncode = DirectPivcoEncode { allow_for: false };

    let mut rng = StdRng::seed_from_u64(31415);
    let input = PrimitiveArray::from_iter((0..4096).map(|_| {
        let u = rng.random_range(0..1000u32);
        let delta = if u < 900 {
            0i32
        } else if u < 980 {
            1
        } else {
            rng.random_range(2..512)
        };
        -5_000 + delta
    }))
    .into_array();
    let wide =
        PrimitiveArray::from_iter((0..2048).map(|i| if i % 2 == 0 { i64::MIN } else { i64::MAX }))
            .into_array();

    for allow_for in [true, false] {
        let wrapper: &'static dyn Scheme = if allow_for {
            &DIRECT_WITH_FOR
        } else {
            &DIRECT_NO_FOR
        };
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(wrapper)
            .build();
        let compressed = assert_roundtrip(&compressor, &input)?;
        if allow_for {
            assert!(compressed.is::<FoR>(), "{}", compressed.encoding_id());
        } else {
            assert!(compressed.is::<Primitive>(), "{}", compressed.encoding_id());
        }
        let compressed_wide = assert_roundtrip(&compressor, &wide)?;
        assert!(
            compressed_wide.is::<Primitive>(),
            "{}",
            compressed_wide.encoding_id()
        );
    }
    Ok(())
}
