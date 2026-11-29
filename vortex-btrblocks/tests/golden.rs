// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Golden-corpus determinism, encoding-family, and size-budget tests for the default compressor.
//!
//! Compresses a fixed, seed-generated corpus and checks four invariants per habitat:
//! 1. Logical roundtrip equality against the uncompressed input.
//! 2. Exact determinism (identical tree rendering and byte size across two compress calls).
//! 3. Expected root and key descendant encoding families.
//! 4. Compressed byte size within an explicit per-habitat budget (~5% headroom over baseline),
//!    catching size regressions without churning on 1-byte improvements or internal slot renames.
//!
//! Three variants cover the edition and feature matrix:
//!
//! - `regular`: the schemes permitted by the default `core` edition, minus OnPair.
//! - `onpair`: the structured-string entry with OnPair enabled — pins OnPair selection.
//! - `compact`: the schemes permitted by the default `core` and opt-in `zstd` editions, with
//!   the `zstd` + `pco` features and
//!   [`BtrBlocksCompressorBuilder::with_compact`] — pins Zstd / Pco selection.
//!
//! Every corpus entry is longer than 1024 values so the sampling-based estimation path is
//! exercised, and each entry is compressed twice per run to assert determinism directly.

#![allow(clippy::cast_possible_truncation, clippy::tests_outside_test_module)]

use std::fmt;
use std::sync::Arc;
use std::sync::LazyLock;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::TemporalArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::display::EncodingSummaryExtractor;
use vortex_array::display::MetadataExtractor;
use vortex_array::display::TreeContext;
use vortex_array::display::TreeExtractor;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::i256;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::string::OnPairScheme;
use vortex_buffer::Buffer;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionId;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Number of values in each numeric corpus entry: comfortably above the 1024-value sampling
/// threshold so scheme selection runs on sampled estimates, as it does for real file chunks.
const N: usize = 16_384;

/// Expected root encoding, optional key descendant encoding, and byte budget (~5% headroom over
/// baseline) for one golden corpus habitat.
struct HabitatBudget {
    name: &'static str,
    root: &'static str,
    member: Option<&'static str>,
    max_bytes: u64,
}

/// Header extractor printing exact byte counts (the built-in [`NbytesExtractor`] rounds
/// through `humansize`, which could mask small size regressions).
///
/// [`NbytesExtractor`]: vortex_array::display::NbytesExtractor
struct ExactNbytesExtractor;

impl TreeExtractor<ArrayRef, TreeContext> for ExactNbytesExtractor {
    fn write_header(
        &self,
        array: &ArrayRef,
        _ctx: &TreeContext,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, " nbytes={}", array.nbytes())
    }
}

/// Renders the full tree summary for one compressed corpus entry for determinism comparison.
fn render(input: &ArrayRef, compressed: &ArrayRef) -> String {
    format!(
        "input: {}, len={}, nbytes={}\n{}",
        input.dtype(),
        input.len(),
        input.nbytes(),
        compressed
            .tree_display_builder()
            .with(EncodingSummaryExtractor)
            .with(ExactNbytesExtractor)
            .with(MetadataExtractor)
    )
}

fn tree_contains_encoding(array: &ArrayRef, target: &str) -> bool {
    if array.encoding_id().as_ref() == target {
        return true;
    }
    array
        .children()
        .iter()
        .any(|child| tree_contains_encoding(child, target))
}

/// Compresses each entry twice and checks determinism, encoding family, byte budget, and roundtrip.
fn check_golden_entries(
    variant: &str,
    compressor: &BtrBlocksCompressor,
    entries: Vec<(&'static str, ArrayRef)>,
    budgets: &[HabitatBudget],
) -> VortexResult<()> {
    assert_eq!(
        entries.len(),
        budgets.len(),
        "{variant}: corpus/budget count mismatch"
    );
    for ((name, array), budget) in entries.into_iter().zip(budgets) {
        assert_eq!(
            name, budget.name,
            "{variant}: corpus/budget entry order mismatch"
        );
        let (rendered, compressed) = {
            let mut exec_ctx = SESSION.create_execution_ctx();
            let compressed = compressor.compress(&array, &mut exec_ctx)?;
            (render(&array, &compressed), compressed)
        };
        let (rendered_again, compressed_again) = {
            let mut exec_ctx = SESSION.create_execution_ctx();
            let compressed = compressor.compress(&array, &mut exec_ctx)?;
            (render(&array, &compressed), compressed)
        };
        assert_eq!(
            compressed.nbytes(),
            compressed_again.nbytes(),
            "{variant}__{name}: nbytes differed across repeated compress calls"
        );
        assert_eq!(
            rendered, rendered_again,
            "{variant}__{name}: compressing corpus entry twice produced different trees"
        );

        assert_eq!(
            compressed.encoding_id().as_ref(),
            budget.root,
            "{variant}__{name}: unexpected root encoding\n{rendered}"
        );
        if let Some(member) = budget.member {
            assert!(
                tree_contains_encoding(&compressed, member),
                "{variant}__{name}: expected encoding {member} in compressed tree\n{rendered}"
            );
        }
        assert!(
            compressed.nbytes() <= budget.max_bytes,
            "{variant}__{name}: compressed size {} exceeds budget {}\n{rendered}",
            compressed.nbytes(),
            budget.max_bytes,
        );

        let mut exec_ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(&compressed, &array, &mut exec_ctx);
        assert_arrays_eq!(&compressed_again, &array, &mut exec_ctx);
    }
    Ok(())
}

/// The fixed corpus: deterministic synthetic arrays covering each scheme's habitat.
fn corpus() -> VortexResult<Vec<(&'static str, ArrayRef)>> {
    Ok(vec![
        ("int_monotone_jitter", int_monotone_jitter()),
        (
            "int_monotone_jitter_nullable",
            int_monotone_jitter_nullable(),
        ),
        ("int_arithmetic_sequence", int_arithmetic_sequence()),
        ("int_low_cardinality", int_low_cardinality()),
        ("int_runs", int_runs()),
        ("int_sparse_outliers", int_sparse_outliers()),
        ("int_mostly_null", int_mostly_null()),
        ("int_negatives", int_negatives()),
        ("int_wide_random", int_wide_random()),
        ("float_alp_prices", float_alp_prices()),
        ("float_low_cardinality", float_low_cardinality()),
        ("float_full_precision", float_full_precision()),
        ("float_mostly_null", float_mostly_null()),
        ("string_fsst_structured", string_fsst_structured()),
        ("string_low_cardinality", string_low_cardinality()),
        ("binary_low_cardinality", binary_low_cardinality()),
        ("decimal_prices", decimal_prices()),
        ("decimal_negative", decimal_negative()),
        ("decimal_wide_p40", decimal_wide_p40()),
        ("decimal_null_slot_values", decimal_null_slot_values()),
        ("temporal_timestamp_micros", temporal_timestamp_micros()),
        ("bool_random", bool_random()),
        ("struct_mixed", struct_mixed()?),
        ("list_of_int_runs", list_of_int_runs()?),
    ])
}

/// Near-monotone u64 (timestamp-like): FoR/BitPacking habitat, Delta habitat when enabled.
fn int_monotone_jitter() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(101);
    let mut value = 1_700_000_000_000u64;
    let values: Buffer<u64> = (0..N)
        .map(|_| {
            value += 900 + rng.random_range(0..200);
            value
        })
        .collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// [`int_monotone_jitter`] with a tenth of the slots null: covers the nullable Delta tree, whose
/// validity is a top-level child rather than part of the deltas, once Delta rejoins
/// [`ALL_SCHEMES`](vortex_btrblocks::ALL_SCHEMES).
fn int_monotone_jitter_nullable() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(101);
    let mut value = 1_700_000_000_000u64;
    let mut validity: Vec<bool> = Vec::with_capacity(N);
    let values: Buffer<u64> = (0..N)
        .map(|_| {
            value += 900 + rng.random_range(0..200);
            validity.push(rng.random_range(0..10) != 0);
            value
        })
        .collect();
    PrimitiveArray::new(
        values,
        Validity::Array(BoolArray::from_iter(validity).into_array()),
    )
    .into_array()
}

/// Exact arithmetic sequence: Sequence habitat (distinct == len, no nulls).
fn int_arithmetic_sequence() -> ArrayRef {
    let values: Buffer<i64> = (0..N as i64).map(|i| 10_000 + 7 * i).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// A handful of widely-spaced distinct values: IntDict habitat.
fn int_low_cardinality() -> ArrayRef {
    const DISTINCT: [i64; 6] = [0, 123_400, 617_000, 1_234_000, 12_340_000, 37_020_000];
    let mut rng = StdRng::seed_from_u64(102);
    let values: Buffer<i64> = (0..N).map(|_| DISTINCT[rng.random_range(0..6)]).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Long runs over a moderate value set: RunEnd/RLE habitat.
fn int_runs() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(103);
    let mut values: Vec<i32> = Vec::with_capacity(N);
    while values.len() < N {
        let value = rng.random_range(-50_000..50_000i32);
        let run = rng.random_range(8..25);
        values.extend(std::iter::repeat_n(value, run));
    }
    values.truncate(N);
    PrimitiveArray::new(Buffer::copy_from(&values), Validity::NonNullable).into_array()
}

/// One dominant value with rare large outliers: Sparse habitat.
fn int_sparse_outliers() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(104);
    let values: Buffer<i64> = (0..N)
        .map(|_| {
            if rng.random_range(0..100) < 5 {
                rng.random_range(1_000_000_000..2_000_000_000i64)
            } else {
                1_000_000
            }
        })
        .collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// 95% nulls over small values: null-dominated integer habitat.
fn int_mostly_null() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(105);
    let mut validity: Vec<bool> = Vec::with_capacity(N);
    let values: Buffer<i32> = (0..N)
        .map(|_| {
            let valid = rng.random_range(0..100) < 5;
            validity.push(valid);
            if valid { rng.random_range(0..1000) } else { 0 }
        })
        .collect();
    PrimitiveArray::new(
        values,
        Validity::Array(BoolArray::from_iter(validity).into_array()),
    )
    .into_array()
}

/// Small values of mixed sign: ZigZag habitat.
fn int_negatives() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(106);
    let values: Buffer<i64> = (0..N).map(|_| rng.random_range(-128..128i64)).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Full-width random u64: essentially incompressible; pins the "no scheme wins" path.
fn int_wide_random() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(107);
    let values: Buffer<u64> = (0..N).map(|_| rng.random::<u64>()).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Two-decimal-digit "prices": ALP habitat.
fn float_alp_prices() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(108);
    let values: Buffer<f64> = (0..N)
        .map(|_| rng.random_range(0..10_000_000i64) as f64 / 100.0)
        .collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// A handful of distinct floats: FloatDict habitat.
fn float_low_cardinality() -> ArrayRef {
    const DISTINCT: [f64; 8] = [0.0, 0.5, 1.25, 2.75, 3.5, 10.125, 100.0625, 1000.03125];
    let mut rng = StdRng::seed_from_u64(109);
    let values: Buffer<f64> = (0..N).map(|_| DISTINCT[rng.random_range(0..8)]).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Full-precision uniform floats: ALP-RD habitat.
fn float_full_precision() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(110);
    let values: Buffer<f64> = (0..N).map(|_| rng.random::<f64>()).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// 95% nulls over floats: null-dominated sparse float habitat.
fn float_mostly_null() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(111);
    let mut validity: Vec<bool> = Vec::with_capacity(N);
    let values: Buffer<f64> = (0..N)
        .map(|_| {
            let valid = rng.random_range(0..100) < 5;
            validity.push(valid);
            if valid {
                rng.random::<f64>() * 100.0
            } else {
                0.0
            }
        })
        .collect();
    PrimitiveArray::new(
        values,
        Validity::Array(BoolArray::from_iter(validity).into_array()),
    )
    .into_array()
}

/// High-cardinality strings with shared substructure (emails): FSST habitat.
fn string_fsst_structured() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(112);
    let strings: Vec<String> = (0..N)
        .map(|_| {
            format!(
                "user{:06}@example{}.com",
                rng.random_range(0..1_000_000),
                rng.random_range(0..100)
            )
        })
        .collect();
    VarBinViewArray::from_iter_str(strings.iter().map(String::as_str)).into_array()
}

/// A dozen distinct strings: StringDict habitat.
fn string_low_cardinality() -> ArrayRef {
    const DISTINCT: [&str; 12] = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliett", "kilo", "lima",
    ];
    let mut rng = StdRng::seed_from_u64(113);
    let strings: Vec<Option<&str>> = (0..N)
        .map(|_| Some(DISTINCT[rng.random_range(0..12)]))
        .collect();
    VarBinViewArray::from_iter(strings, DType::Utf8(Nullability::NonNullable)).into_array()
}

/// Low-cardinality binary blobs: BinaryDict habitat (Zstd habitat under `compact`).
fn binary_low_cardinality() -> ArrayRef {
    const DISTINCT: [&[u8]; 5] = [
        &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08],
        &[0xDE, 0xAD, 0xBE, 0xEF],
        &[0x00; 16],
        &[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00],
        &[0x42; 12],
    ];
    let mut rng = StdRng::seed_from_u64(114);
    let blobs: Vec<Option<&[u8]>> = (0..N)
        .map(|_| Some(DISTINCT[rng.random_range(0..5)]))
        .collect();
    VarBinViewArray::from_iter(blobs, DType::Binary(Nullability::NonNullable)).into_array()
}

/// Two-decimal-place decimals: DecimalScheme (byte-parts) habitat.
fn decimal_prices() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(115);
    let values: Buffer<i64> = (0..N).map(|_| rng.random_range(0..10_000_000i64)).collect();
    DecimalArray::new(
        values,
        DecimalDType::new(12, 2),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
}

/// Prices like [`decimal_prices`], with a tenth of the rows null, whose null slots hold values
/// from 2^40 to 2^48, above `i32`: the snapshot shows whether null slots take part in choosing the
/// stored MSP width.
fn decimal_null_slot_values() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(123);
    let mut validity: Vec<bool> = Vec::with_capacity(N);
    let values: Buffer<i64> = (0..N)
        .map(|_| {
            let valid = rng.random_range(0..10) != 0;
            validity.push(valid);
            if valid {
                rng.random_range(0..10_000_000i64)
            } else {
                rng.random_range((1i64 << 40)..(1i64 << 48))
            }
        })
        .collect();
    DecimalArray::new(
        values,
        DecimalDType::new(12, 2),
        Validity::Array(BoolArray::from_iter(validity).into_array()),
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
}

/// Decimals of mixed sign: the most significant part stays signed.
fn decimal_negative() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(121);
    let values: Buffer<i64> = (0..N)
        .map(|_| rng.random_range(-100_000..=100_000i64))
        .collect();
    DecimalArray::new(
        values,
        DecimalDType::new(10, 2),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
}

/// Decimals at a precision whose canonical width is `i256`, with values from 2^64 to 2^100: they
/// need more than 64 bits but fit `i128`.
fn decimal_wide_p40() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(122);
    let values: Buffer<i256> = (0..N)
        .map(|_| i256::from_i128(rng.random_range(1i128 << 64..1i128 << 100)))
        .collect();
    DecimalArray::new(
        values,
        DecimalDType::new(40, 2),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
}

/// Near-monotone microsecond timestamps: TemporalScheme (datetime-parts) habitat.
fn temporal_timestamp_micros() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(116);
    let mut value = 1_700_000_000_000_000i64;
    let values: Buffer<i64> = (0..N)
        .map(|_| {
            value += rng.random_range(1_000..1_000_000);
            value
        })
        .collect();
    TemporalArray::new_timestamp(
        PrimitiveArray::new(values, Validity::NonNullable).into_array(),
        TimeUnit::Microseconds,
        Some(Arc::from("UTC")),
    )
    .into_array()
}

/// Random booleans: no bool scheme is registered, pinning the "stays canonical" path.
fn bool_random() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(117);
    BoolArray::from_iter((0..N).map(|_| rng.random::<bool>())).into_array()
}

/// Struct of int/string/float fields: pins the structural recursion path.
fn struct_mixed() -> VortexResult<ArrayRef> {
    Ok(StructArray::from_fields(&[
        ("id", int_arithmetic_sequence()),
        ("category", string_low_cardinality()),
        ("value", float_alp_prices()),
    ])?
    .into_array())
}

/// Variable-length lists of run-heavy ints: pins the list offsets/elements path.
fn list_of_int_runs() -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(118);
    let elements = int_runs();
    let mut offsets: Vec<i32> = Vec::with_capacity(N / 4 + 1);
    let mut offset = 0i32;
    offsets.push(offset);
    while (offset as usize) < N {
        offset = (offset + rng.random_range(1..8)).min(N as i32);
        offsets.push(offset);
    }
    let offsets = PrimitiveArray::new(Buffer::copy_from(&offsets), Validity::NonNullable);
    Ok(ListArray::try_new(
        elements,
        offsets.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array())
}

/// Excludes OnPair from the `regular` and `compact` variants: it beats FSST on
/// `string_fsst_structured`, and those variants pin the FSST selection. OnPair's own decisions
/// are pinned by [`golden_onpair`].
fn without_onpair(builder: BtrBlocksCompressorBuilder) -> BtrBlocksCompressorBuilder {
    builder.exclude_schemes([OnPairScheme::default().id()])
}

const REGULAR_BUDGETS: &[HabitatBudget] = &[
    HabitatBudget {
        name: "int_monotone_jitter",
        root: "fastlanes.for.v2",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 51_610,
    },
    HabitatBudget {
        name: "int_monotone_jitter_nullable",
        root: "fastlanes.for.v2",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 53_760,
    },
    HabitatBudget {
        name: "int_arithmetic_sequence",
        root: "vortex.sequence",
        member: None,
        max_bytes: 0,
    },
    HabitatBudget {
        name: "int_low_cardinality",
        root: "vortex.dict",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 6_502,
    },
    HabitatBudget {
        name: "int_runs",
        root: "vortex.runend",
        member: Some("vortex.zigzag"),
        max_bytes: 4_167,
    },
    HabitatBudget {
        name: "int_sparse_outliers",
        root: "vortex.sparse",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 5_817,
    },
    HabitatBudget {
        name: "int_mostly_null",
        root: "vortex.sparse",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 3_075,
    },
    HabitatBudget {
        name: "int_negatives",
        root: "vortex.zigzag",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 17_204,
    },
    HabitatBudget {
        name: "int_wide_random",
        root: "vortex.primitive",
        member: None,
        max_bytes: 131_072,
    },
    HabitatBudget {
        name: "float_alp_prices",
        root: "vortex.alp",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 51_610,
    },
    HabitatBudget {
        name: "float_low_cardinality",
        root: "vortex.alp",
        member: Some("vortex.dict"),
        max_bytes: 6_519,
    },
    HabitatBudget {
        name: "float_full_precision",
        root: "vortex.alprd",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 118_541,
    },
    HabitatBudget {
        name: "float_mostly_null",
        root: "vortex.sparse",
        member: Some("vortex.primitive"),
        max_bytes: 9_040,
    },
    HabitatBudget {
        name: "string_fsst_structured",
        root: "vortex.fsst",
        member: Some("vortex.sparse"),
        max_bytes: 158_879,
    },
    HabitatBudget {
        name: "string_low_cardinality",
        root: "vortex.dict",
        member: Some("vortex.fsst"),
        max_bytes: 8_801,
    },
    HabitatBudget {
        name: "binary_low_cardinality",
        root: "vortex.dict",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 6_506,
    },
    HabitatBudget {
        name: "decimal_prices",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 51_610,
    },
    HabitatBudget {
        name: "decimal_negative",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("vortex.zigzag"),
        max_bytes: 38_708,
    },
    HabitatBudget {
        name: "decimal_wide_p40",
        root: "vortex.decimal",
        member: None,
        max_bytes: 524_288,
    },
    HabitatBudget {
        name: "decimal_null_slot_values",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 53_760,
    },
    HabitatBudget {
        name: "temporal_timestamp_micros",
        root: "vortex.ext",
        member: Some("fastlanes.for.v2"),
        max_bytes: 70_964,
    },
    HabitatBudget {
        name: "bool_random",
        root: "vortex.bool",
        member: None,
        max_bytes: 2_048,
    },
    HabitatBudget {
        name: "struct_mixed",
        root: "vortex.struct",
        member: Some("vortex.sequence"),
        max_bytes: 60_410,
    },
    HabitatBudget {
        name: "list_of_int_runs",
        root: "vortex.list",
        member: Some("vortex.runend"),
        max_bytes: 11_704,
    },
];

const ONPAIR_BUDGETS: &[HabitatBudget] = &[HabitatBudget {
    name: "string_fsst_structured",
    root: "vortex.onpair",
    member: Some("fastlanes.bitpacked.v2"),
    max_bytes: 146_734,
}];

#[cfg(all(feature = "zstd", feature = "pco"))]
const COMPACT_BUDGETS: &[HabitatBudget] = &[
    HabitatBudget {
        name: "int_monotone_jitter",
        root: "vortex.pco",
        member: None,
        max_bytes: 16_501,
    },
    HabitatBudget {
        name: "int_monotone_jitter_nullable",
        root: "vortex.pco",
        member: Some("vortex.bool"),
        max_bytes: 18_329,
    },
    HabitatBudget {
        name: "int_arithmetic_sequence",
        root: "vortex.sequence",
        member: None,
        max_bytes: 0,
    },
    HabitatBudget {
        name: "int_low_cardinality",
        root: "vortex.pco",
        member: None,
        max_bytes: 5_640,
    },
    HabitatBudget {
        name: "int_runs",
        root: "vortex.runend",
        member: Some("vortex.pco"),
        max_bytes: 2_813,
    },
    HabitatBudget {
        name: "int_sparse_outliers",
        root: "vortex.pco",
        member: None,
        max_bytes: 4_008,
    },
    HabitatBudget {
        name: "int_mostly_null",
        root: "vortex.pco",
        member: Some("vortex.bool"),
        max_bytes: 3_241,
    },
    HabitatBudget {
        name: "int_negatives",
        root: "vortex.zigzag",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 17_204,
    },
    HabitatBudget {
        name: "int_wide_random",
        root: "vortex.primitive",
        member: None,
        max_bytes: 131_072,
    },
    HabitatBudget {
        name: "float_alp_prices",
        root: "vortex.alp",
        member: Some("vortex.pco"),
        max_bytes: 50_084,
    },
    HabitatBudget {
        name: "float_low_cardinality",
        root: "vortex.pco",
        member: None,
        max_bytes: 6_552,
    },
    HabitatBudget {
        name: "float_full_precision",
        root: "vortex.pco",
        member: None,
        max_bytes: 116_227,
    },
    HabitatBudget {
        name: "float_mostly_null",
        root: "vortex.pco",
        member: Some("vortex.bool"),
        max_bytes: 8_229,
    },
    HabitatBudget {
        name: "string_fsst_structured",
        root: "vortex.zstd",
        member: None,
        max_bytes: 114_575,
    },
    HabitatBudget {
        name: "string_low_cardinality",
        root: "vortex.dict",
        member: Some("vortex.zstd"),
        max_bytes: 8_703,
    },
    HabitatBudget {
        name: "binary_low_cardinality",
        root: "vortex.dict",
        member: Some("fastlanes.bitpacked.v2"),
        max_bytes: 6_506,
    },
    HabitatBudget {
        name: "decimal_prices",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("vortex.pco"),
        max_bytes: 50_050,
    },
    HabitatBudget {
        name: "decimal_negative",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("vortex.pco"),
        max_bytes: 37_911,
    },
    HabitatBudget {
        name: "decimal_wide_p40",
        root: "vortex.decimal",
        member: None,
        max_bytes: 524_288,
    },
    HabitatBudget {
        name: "decimal_null_slot_values",
        root: "vortex.decimal_byte_parts.v2",
        member: Some("vortex.pco"),
        max_bytes: 47_280,
    },
    HabitatBudget {
        name: "temporal_timestamp_micros",
        root: "vortex.ext",
        member: Some("vortex.pco"),
        max_bytes: 43_035,
    },
    HabitatBudget {
        name: "bool_random",
        root: "vortex.bool",
        member: None,
        max_bytes: 2_048,
    },
    HabitatBudget {
        name: "struct_mixed",
        root: "vortex.struct",
        member: Some("vortex.sequence"),
        max_bytes: 58_787,
    },
    HabitatBudget {
        name: "list_of_int_runs",
        root: "vortex.list",
        member: Some("vortex.runend"),
        max_bytes: 4_352,
    },
];

fn edition_session(editions: &[EditionId]) -> VortexResult<VortexSession> {
    let session = VortexSession::empty().with::<EditionSession>();
    // The compressor only produces encodings registered on the session.
    vortex_alp::initialize(&session);
    vortex_datetime_parts::initialize(&session);
    vortex_decimal_byte_parts::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_fsst::initialize(&session);
    vortex_onpair::initialize(&session);
    vortex_sequence::initialize(&session);
    vortex_sparse::initialize(&session);
    vortex_zigzag::initialize(&session);
    #[cfg(feature = "pco")]
    vortex_pco::initialize(&session);
    for family in EDITION_FAMILIES {
        session.editions().declare_family(family)?;
    }
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    for edition in editions {
        session.enable_edition(*edition)?;
    }
    Ok(session)
}

#[test]
fn golden_regular() -> VortexResult<()> {
    let session = edition_session(&[CORE_2026_08_3])?;
    let compressor = without_onpair(BtrBlocksCompressorBuilder::from_session(&session)).build();
    check_golden_entries("regular", &compressor, corpus()?, REGULAR_BUDGETS)
}

/// Pins OnPair's selection over FSST on the structured-string entry.
#[test]
fn golden_onpair() -> VortexResult<()> {
    let session = edition_session(&[CORE_2026_08_3])?;
    let compressor = BtrBlocksCompressorBuilder::from_session(&session).build();
    check_golden_entries(
        "onpair",
        &compressor,
        vec![("string_fsst_structured", string_fsst_structured())],
        ONPAIR_BUDGETS,
    )
}

#[cfg(all(feature = "zstd", feature = "pco"))]
#[test]
fn golden_compact() -> VortexResult<()> {
    let session = edition_session(&[CORE_2026_08_3])?;
    vortex_zstd::initialize(&session);
    session.enable_edition(vortex_zstd::editions::ZSTD_2026_02)?;
    let compressor =
        without_onpair(BtrBlocksCompressorBuilder::from_session(&session).with_compact()).build();
    check_golden_entries("compact", &compressor, corpus()?, COMPACT_BUDGETS)
}
