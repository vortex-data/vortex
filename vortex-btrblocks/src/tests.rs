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

use rand::Rng;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_aggregates::sum::sum;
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
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PiecewiseSequence;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBin;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::arrays::patched::float_patches_id;
use vortex_array::arrays::patched::integer_patches_id;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_binned::Binned;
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
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::Delta;
use vortex_fsst::FSST;
use vortex_fsst::fsst_train_compressor;
use vortex_onpair::DEFAULT_CONFIG;
use vortex_onpair::OnPair;
#[cfg(feature = "zstd")]
use vortex_session::VortexSession;
use vortex_sparse::Sparse;
use vortex_temporal::arrays::TemporalArray;
use vortex_temporal::datetime::TimeUnit;

use crate::BtrBlocksCompressor;
use crate::BtrBlocksCompressorBuilder;
use crate::ChildDecision;
use crate::ChildPolicy;
use crate::ChildRequest;
use crate::IntoScheme;
use crate::PlanReuseOptions;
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
use crate::schemes::float::BinnedFloatScheme;
#[cfg(feature = "pco")]
use crate::schemes::float::PcoScheme as FloatPcoScheme;
use crate::schemes::integer::BinnedIntScheme;
use crate::schemes::integer::BitPackingScheme;
#[cfg(feature = "pco")]
use crate::schemes::integer::PcoScheme as IntPcoScheme;
use crate::schemes::integer::PiecewiseSequenceScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme as IntSparseScheme;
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
        BoolArray::from_iter((0..4_096).map(|i| (1000..1500).contains(&i))).into_array(),
    );
    let elements = PrimitiveArray::from_iter(0..4_096i32).into_array();
    let input = match kind {
        "struct" => {
            StructArray::try_new(["value"].into(), [elements], 4_096, validity)?.into_array()
        }
        "list" => ListArray::try_new(
            elements,
            PrimitiveArray::from_iter(0..=4_096u32).into_array(),
            validity,
            &mut ctx,
        )?
        .into_array(),
        "listview" => ListViewArray::try_new(
            elements,
            PrimitiveArray::from_iter(0..4_096u32).into_array(),
            PrimitiveArray::from_iter(iter::repeat_n(1u32, 4_096)).into_array(),
            validity,
            &mut ctx,
        )?
        .into_array(),
        "fixed_size_list" => {
            FixedSizeListArray::try_new(elements, 1, validity, 4_096)?.into_array()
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
        BoolArray::from_iter((0..4_096).map(|i| (1000..1500).contains(&i))).into_array(),
    );
    let input = match kind {
        "bool" => BoolArray::new(
            BitBuffer::from_iter((0..4_096).map(|i| i % 2 == 0)),
            validity,
        )
        .into_array(),
        "integer" => PrimitiveArray::new(Buffer::from_iter(0..4_096i64), validity).into_array(),
        "float" => PrimitiveArray::new(
            Buffer::from_iter((0..4_096).map(|i| f64::from(i) / 3.0)),
            validity,
        )
        .into_array(),
        "decimal" => DecimalArray::new(
            (0..4_096i64).collect(),
            DecimalDType::new(12, 2),
            validity,
            &mut SESSION.create_execution_ctx(),
        )
        .into_array(),
        "string" => VarBinViewArray::from_iter(
            (0..4_096).map(|i| (1000..1500).contains(&i).then(|| format!("value-{i}"))),
            DType::Utf8(Nullability::Nullable),
        )
        .into_array(),
        _ => unreachable!(),
    };
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(BoolRunEndScheme)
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

    // Preserve Delta coverage when the writer cannot use the unstable wire format.
    let builder = BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted();
    let without_piecewise = builder
        .clone()
        .exclude_schemes([PiecewiseSequenceScheme.id()])
        .build();
    let delta = assert_roundtrip(&without_piecewise, &input)?;
    assert!(delta.is::<Delta>());
    assert!(delta.nbytes() * 16 < input.nbytes());

    let piecewise = assert_roundtrip(&builder.build(), &input)?;
    assert!(piecewise.is::<PiecewiseSequence>());
    assert!(piecewise.nbytes() < delta.nbytes());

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
        .with_new_scheme(&FSL_PROBE as &'static dyn Scheme)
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
        .with_new_scheme(FixedSizeListSparseScheme)
        .with_new_scheme(&LEAF as &'static dyn Scheme)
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

/// Nullable fixed-size lists nested `depth` deep over `rows` rows whose leaf values are distinct.
///
/// Each level is valid on one row in `2^valid_bits`, chosen by different bits of the row index at
/// each level.
fn nested_nullable_fsl(depth: usize, rows: usize, valid_bits: usize) -> ArrayRef {
    let mask = (1usize << valid_bits) - 1;
    let mut current = PrimitiveArray::from_iter((0..rows as u64).map(|i| i * i)).into_array();
    for level in 0..depth {
        let validity = Validity::Array(
            BoolArray::from_iter((0..rows).map(|i| ((i >> (level * valid_bits)) & mask) == 0))
                .into_array(),
        );
        current = FixedSizeListArray::new(current, 1, validity, rows).into_array();
    }
    current
}

/// An array small enough to be compressed whole during estimation must not try the sparse scheme
/// at every nesting level of every trial, which multiplies the work per level.
#[test]
fn test_small_nested_nullable_fsl_bounds_recursive_trials() -> VortexResult<()> {
    static LEAF: PrimitiveProbe = PrimitiveProbe::new("test.small_nested_leaf", PType::U64, false);
    let comp = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(FixedSizeListSparseScheme)
        .with_new_scheme(&LEAF as &'static dyn Scheme)
        .build();

    for depth in [2usize, 8] {
        LEAF.reset();
        assert_roundtrip(&comp, &nested_nullable_fsl(depth, 1_000, 1))?;
        let calls = LEAF.calls.load(Ordering::Relaxed);
        assert!(
            calls <= 2 * depth + 1,
            "expected <= {} leaf calls at depth {depth}, saw {calls}",
            2 * depth + 1
        );
    }
    Ok(())
}

/// The dense and sparse schemes must be scored with the same nested work. If only the dense trial
/// may use sparse at the inner levels, sparse looks worse than it is and loses.
#[test]
fn test_small_nested_sparse_fsl_uses_sparse() -> VortexResult<()> {
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let result = assert_roundtrip(&compressor, &nested_nullable_fsl(4, 1_000, 2))?;
    assert!(result.is::<Sparse>(), "{}", result.encoding_id());
    Ok(())
}

/// A whole-input trial that compresses to zero bytes is a real result, not a sampling artifact.
#[test]
fn test_small_runs_of_a_sequence_use_run_end() -> VortexResult<()> {
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let input = PrimitiveArray::from_iter((0..1_000u32).map(|i| i / 50)).into_array();
    let result = assert_roundtrip(&compressor, &input)?;
    assert!(result.is::<RunEnd>(), "{}", result.encoding_id());
    assert_eq!(result.nbytes(), 0);
    Ok(())
}

#[test]
fn test_temporal_avoids_full_storage_compression() -> VortexResult<()> {
    static PROBE: PrimitiveProbe = PrimitiveProbe::new("test.temporal_probe", PType::I64, false);
    PROBE.reset();
    let comp = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(TemporalScheme)
        .with_new_scheme(RunEndScheme)
        .with_new_scheme(&PROBE as &'static dyn Scheme)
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
    vortex_aggregates::initialize(&session);
    vortex_temporal::initialize(&session);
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
        (0..4_096i32).map(|i| (!(1000..1500).contains(&i)).then_some(i % 100)),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(BoolRunEndScheme)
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
        .with_new_scheme(BITPACKING_V2)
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
        (0..4_096).map(|i| (!(1000..1500).contains(&i)).then(|| f64::from(i).sqrt())),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(BoolRunEndScheme)
        .build();
    let compressed = assert_roundtrip(&compressor, &input)?;

    assert!(!compressed.is_canonical(), "{}", compressed.encoding_id());
    assert!(compressed.validity()?.to_array(input.len()).nbytes() < 100);
    Ok(())
}

/// Builds a compressor with `schemes` that produces `Patched` arrays only when `patched` is set.
fn compressor_with_patched(schemes: &[&'static dyn Scheme], patched: bool) -> BtrBlocksCompressor {
    let mut builder = BtrBlocksCompressorBuilder::empty();
    for scheme in schemes {
        builder = builder.with_new_scheme(*scheme);
    }
    if !patched {
        builder
            .allowed
            .excluded
            .extend([float_patches_id(), integer_patches_id()]);
    }
    builder.build()
}

/// ALP stores the values it cannot encode as patches, inside ALP or in a `Patched` array around it
/// when the Patched IDs are allowed. Repeated patch values are stored once, and the
/// positions are kept for lookups.
#[rstest]
fn test_alp_patches(#[values(false, true)] patched: bool) -> VortexResult<()> {
    let input = PrimitiveArray::from_iter((0..100_000).map(|i| {
        if i % 100 == 0 {
            PI
        } else {
            f64::from(i % 1000) / 10.0
        }
    }))
    .into_array();
    let compressor = compressor_with_patched(&[&ALPScheme, &BITPACKING_V1], patched);
    let compressed = assert_roundtrip(&compressor, &input)?;

    let alp = if patched {
        let patched = compressed
            .as_opt::<Patched>()
            .ok_or_else(|| vortex_err!("expected Patched, got {}", compressed.encoding_id()))?;
        // Every patch value is PI.
        assert!(
            patched.patch_values().is::<Constant>(),
            "{}",
            patched.patch_values().encoding_id()
        );
        assert!(
            patched.patch_indices().is_canonical(),
            "{}",
            patched.patch_indices().encoding_id()
        );
        patched.inner().clone()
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
        !patched,
        "the patches are inside ALP unless a Patched array wraps it"
    );
    Ok(())
}

/// Small, varying exceptions stay primitive. Larger ones can pay for run-end encoding.
#[rstest]
#[case::small(16_384, true)]
#[case::large(131_072, false)]
fn bitpacking_patch_values(#[case] len: u64, #[case] keep: bool) -> VortexResult<()> {
    let input = PrimitiveArray::from_iter((0..len).map(|i| {
        if i % 32 == 0 {
            (1 << 20) + i / 1024
        } else {
            i % 16
        }
    }))
    .into_array();
    let compressor = compressor_with_patched(&[&BITPACKING_V1, &RunEndScheme], true);
    let compressed = assert_roundtrip(&compressor, &input)?;
    let patched = compressed
        .as_opt::<Patched>()
        .ok_or_else(|| vortex_err!("expected Patched, got {}", compressed.encoding_id()))?;
    assert_eq!(patched.patch_values().is::<Primitive>(), keep);
    Ok(())
}

/// Integer Sparse stores exceptions inline or in a Patched array around a constant.
#[rstest]
fn test_sparse_patches_a_constant(#[values(false, true)] patched: bool) -> VortexResult<()> {
    let input = PrimitiveArray::from_option_iter(
        (0..10_000i32).map(|i| (i % 257 != 0).then_some(if i % 97 == 0 { i } else { 7 })),
    )
    .into_array();
    let compressor = compressor_with_patched(&[&IntSparseScheme], patched);
    let compressed = assert_roundtrip(&compressor, &input)?;

    if patched {
        let patched = compressed
            .as_opt::<Patched>()
            .ok_or_else(|| vortex_err!("expected Patched, got {}", compressed.encoding_id()))?;
        assert!(
            patched.inner().is::<Constant>(),
            "{}",
            patched.inner().encoding_id()
        );
    } else {
        assert!(compressed.is::<Sparse>(), "{}", compressed.encoding_id());
    }
    Ok(())
}

static ONPAIR: OnPairScheme = OnPairScheme::new(DEFAULT_CONFIG.max_dict_bits);

/// A string or binary scheme that stores its input's validity registers it, so it is compressed.
#[rstest]
#[case::fsst(FSSTScheme::new(), DType::Utf8(Nullability::Nullable))]
#[case::onpair(&ONPAIR as &'static dyn Scheme, DType::Utf8(Nullability::Nullable))]
#[cfg_attr(
    feature = "zstd",
    case::string_zstd(string::ZstdScheme, DType::Utf8(Nullability::Nullable))
)]
#[cfg_attr(
    feature = "zstd",
    case::string_zstd_buffers(string::ZstdBuffersScheme, DType::Utf8(Nullability::Nullable))
)]
#[cfg_attr(
    feature = "zstd",
    case::binary_zstd(binary::ZstdScheme, DType::Binary(Nullability::Nullable))
)]
#[cfg_attr(
    feature = "zstd",
    case::binary_zstd_buffers(binary::ZstdBuffersScheme, DType::Binary(Nullability::Nullable))
)]
fn test_bytes_scheme_compresses_its_validity(
    #[case] scheme: impl IntoScheme,
    #[case] dtype: DType,
) -> VortexResult<()> {
    let input = VarBinViewArray::from_iter(
        (0..4_096).map(|i| {
            (!(1000..1500).contains(&i)).then(|| format!("value-{}", i % 100).into_bytes())
        }),
        dtype,
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(BoolRunEndScheme)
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
        (0..40_960).map(|i| {
            (!(1000..1500).contains(&i))
                .then(|| format!("an outlined value {}", i % 100).into_bytes())
        }),
        dtype,
    )
    .into_array()
    .slice(0..4_096)?;
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(scheme)
        .with_new_scheme(BoolRunEndScheme)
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
        (0..4_096).map(|i| (!(1000..1500).contains(&i)).then(|| format!("value-{i}").into_bytes())),
        DType::Binary(Nullability::Nullable),
    )
    .into_array();
    let compressor = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(VarBinScheme)
        .with_new_scheme(BoolRunEndScheme)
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
    let input = PrimitiveArray::from_iter((0..8_192).map(|i| i / 8)).into_array();
    let mut builder = BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(RunEndScheme)
        .with_new_scheme(BITPACKING_V1);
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

#[test]
fn binned_numeric_selection() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = CascadingCompressor::empty()
        .with_scheme(BinnedIntScheme)
        .with_scheme(BinnedFloatScheme);
    let short = PrimitiveArray::from_iter(0..1024u32).into_array();
    assert!(compressor.compress(&short, &mut ctx)?.is::<Primitive>());

    let mut rng = StdRng::seed_from_u64(191);
    let mut values = (0..65_536)
        .map(|_| {
            if rng.random_range(0..8) == 0 {
                rng.random_range(1..1_000_000i32)
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    // Four decode blocks still fall below the 16,384-row threshold for table learning.
    let short_skewed = PrimitiveArray::from_iter(values[..8_192].iter().copied()).into_array();
    let compressed = compressor.compress(&short_skewed, &mut ctx)?;
    assert!(compressed.is::<Primitive>());
    let floats = PrimitiveArray::from_iter(values.iter().map(|&v| f64::from(v) * 0.5)).into_array();
    let positive = PrimitiveArray::from_iter(values.iter().copied()).into_array();
    // A negative outside the estimator's stride still rules out Pow2.
    values[31] = -1;
    let signed = PrimitiveArray::from_iter(values).into_array();
    for (input, pow2) in [(positive, true), (signed, false), (floats, false)] {
        let encoded = compressor.compress(&input, &mut ctx)?;
        let binned = encoded
            .as_opt::<Binned>()
            .expect("skewed column should use Binned");
        assert_eq!(binned.data().is_pow2_table(), pow2);
        assert_eq!(binned.data().block_size(), 2_048);
        assert_arrays_eq!(encoded, input, &mut ctx);
    }
    Ok(())
}

fn make_fsst_strings(prefix: &str, count: usize) -> ArrayRef {
    VarBinViewArray::from_iter_str(
        (0..count).map(|i| format!("{prefix}/service/endpoint/request-id-{i:08}-payload")),
    )
    .into_array()
}

fn fsst_table_snapshot(array: &ArrayRef) -> (Vec<u64>, Vec<u8>) {
    let fsst = array
        .as_opt::<FSST>()
        .unwrap_or_else(|| panic!("expected FSST encoding, got {}", array.encoding_id()));
    (
        fsst.symbols().iter().map(|s| s.to_u64()).collect(),
        fsst.symbol_lengths().to_vec(),
    )
}

#[test]
fn test_fsst_reuses_trained_symbol_table() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = CascadingCompressor::new([FSSTScheme::new()]).with_plan_reuse(Some(
        PlanReuseOptions::default()
            .with_challenge_after(None)
            .with_max_ratio_deviation(0.5)?,
    ));

    let chunk0 = make_fsst_strings("https://api.example.com/v1/alpha", 512);
    let chunk1 = make_fsst_strings("https://api.example.com/v1/beta", 512);
    let chunk2 = make_fsst_strings("https://api.example.com/v1/gamma", 512);

    let out0 = compressor.compress(&chunk0, &mut ctx)?;
    let out1 = compressor.compress(&chunk1, &mut ctx)?;
    let out2 = compressor.compress(&chunk2, &mut ctx)?;

    assert_arrays_eq!(out0, chunk0, &mut ctx);
    assert_arrays_eq!(out1, chunk1, &mut ctx);
    assert_arrays_eq!(out2, chunk2, &mut ctx);

    let table0 = fsst_table_snapshot(&out0);
    assert_eq!(fsst_table_snapshot(&out1), table0);
    assert_eq!(fsst_table_snapshot(&out2), table0);
    Ok(())
}

#[test]
fn test_fsst_uses_pretrained_table_on_first_chunk_and_one_shot() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let seed_data = make_fsst_strings("https://pretrained.example.org/seed-table", 512);
    let trained = fsst_train_compressor(&seed_data, &mut ctx)?;
    let expected_symbols: Vec<u64> = trained.symbol_table().iter().map(|s| s.to_u64()).collect();
    let expected_lengths = trained.symbol_lengths().to_vec();

    // Stateful compressor uses the pretrained table immediately on chunk 0.
    let stateful =
        CascadingCompressor::new([FSSTScheme::with_shared_compressor(Arc::new(trained))]);
    let chunk = make_fsst_strings("https://runtime.example.org/chunk", 512);
    let out_stateful = stateful.compress(&chunk, &mut ctx)?;
    assert_arrays_eq!(out_stateful, chunk, &mut ctx);
    assert_eq!(
        fsst_table_snapshot(&out_stateful),
        (expected_symbols.clone(), expected_lengths.clone())
    );

    // Stateless one-shot compressor (`with_plan_reuse(None)`) also uses the pretrained table.
    let stateless = stateful.fork_fresh().with_plan_reuse(None);
    let out_stateless = stateless.compress(&chunk, &mut ctx)?;
    assert_arrays_eq!(out_stateless, chunk, &mut ctx);
    assert_eq!(
        fsst_table_snapshot(&out_stateless),
        (expected_symbols, expected_lengths)
    );
    Ok(())
}

#[test]
fn test_fsst_retrains_on_drift_challenge() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = CascadingCompressor::new([FSSTScheme::new()]).with_plan_reuse(Some(
        PlanReuseOptions::default()
            .with_challenge_after(Some(0))
            .with_max_ratio_deviation(0.05)?,
    ));

    let chunk0 = make_fsst_strings("https://api.example.com/v1/alpha", 512);
    let out0 = compressor.compress(&chunk0, &mut ctx)?;
    assert_arrays_eq!(out0, chunk0, &mut ctx);
    let table0 = fsst_table_snapshot(&out0);

    // Completely disjoint vocabulary: replay with table0 is worse than freshly trained table1.
    let drifted = VarBinViewArray::from_iter_str(
        (0..512).map(|i| format!("QQQQ_ZZZZ_WWWW_YYYY_XXXX_{i:08}_MMMM_NNNN")),
    )
    .into_array();
    let out1 = compressor.compress(&drifted, &mut ctx)?;
    assert_arrays_eq!(out1, drifted, &mut ctx);
    let table1 = fsst_table_snapshot(&out1);
    assert_ne!(
        table1, table0,
        "expected drift challenge to retrain FSST table"
    );

    // Disable further challenges on a fresh chunk with the same drifted vocabulary by checking
    // that the trained table was updated (with challenge_after=None on a second run).
    let compressor_drift_only =
        CascadingCompressor::new([FSSTScheme::new()]).with_plan_reuse(Some(
            PlanReuseOptions::default()
                .with_challenge_after(None)
                .with_max_ratio_deviation(0.05)?,
        ));
    let out_a = compressor_drift_only.compress(&chunk0, &mut ctx)?;
    let out_b = compressor_drift_only.compress(&drifted, &mut ctx)?;
    let out_c = compressor_drift_only.compress(&drifted, &mut ctx)?;
    assert_arrays_eq!(out_a, chunk0, &mut ctx);
    assert_arrays_eq!(out_b, drifted, &mut ctx);
    assert_arrays_eq!(out_c, drifted, &mut ctx);
    assert_ne!(fsst_table_snapshot(&out_b), fsst_table_snapshot(&out_a));
    assert_eq!(fsst_table_snapshot(&out_c), fsst_table_snapshot(&out_b));
    Ok(())
}

#[test]
fn test_fsst_struct_fields_keep_independent_symbol_tables() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = CascadingCompressor::new([FSSTScheme::new()]).with_plan_reuse(Some(
        PlanReuseOptions::default()
            .with_challenge_after(None)
            .with_max_ratio_deviation(0.5)?,
    ));

    let col_a = make_fsst_strings("https://api.example.com/v1/alpha", 512);
    let col_b = VarBinViewArray::from_iter_str(
        (0..512).map(|i| format!("QQQQ_ZZZZ_WWWW_YYYY_XXXX_{i:08}_MMMM_NNNN")),
    )
    .into_array();
    let chunk0 =
        StructArray::from_fields(&[("a", col_a.clone()), ("b", col_b.clone())])?.into_array();
    let chunk1 = StructArray::from_fields(&[("a", col_a), ("b", col_b)])?.into_array();

    let out0 = compressor.compress(&chunk0, &mut ctx)?;
    let out1 = compressor.compress(&chunk1, &mut ctx)?;
    assert_arrays_eq!(out0, chunk0, &mut ctx);
    assert_arrays_eq!(out1, chunk1, &mut ctx);

    let s0 = out0.as_::<Struct>();
    let s1 = out1.as_::<Struct>();
    let a0 = fsst_table_snapshot(s0.unmasked_field(0));
    let b0 = fsst_table_snapshot(s0.unmasked_field(1));
    assert_ne!(
        a0, b0,
        "sibling struct fields must train independent FSST tables"
    );
    assert_eq!(fsst_table_snapshot(s1.unmasked_field(0)), a0);
    assert_eq!(fsst_table_snapshot(s1.unmasked_field(1)), b0);
    Ok(())
}
