// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FoR scheme refinement by allowed serialized IDs, and per-chunk references.

#![cfg(test)]

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_btrblocks::ArrayAndStats;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::CompressionSession;
use vortex_btrblocks::CompressorContext;
use vortex_btrblocks::Encoded;
use vortex_btrblocks::Scheme;
use vortex_btrblocks::SchemeExt as _;
use vortex_btrblocks::schemes::boolean::BoolSparseScheme;
use vortex_btrblocks::schemes::float::NullDominatedSparseScheme as FloatSparseScheme;
use vortex_btrblocks::schemes::integer::BitPackingScheme;
use vortex_btrblocks::schemes::integer::FoRScheme;
use vortex_btrblocks::schemes::integer::IntDictScheme;
use vortex_btrblocks::schemes::integer::RunEndScheme;
use vortex_btrblocks::schemes::integer::SequenceScheme;
use vortex_btrblocks::schemes::integer::SparseScheme as IntSparseScheme;
use vortex_buffer::ByteBufferMut;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_compressor::stats::GenerateStatsOptions;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_edition::declarations::unstable::UNSTABLE;
use vortex_error::VortexResult;
use vortex_fastlanes::FoR;
use vortex_fastlanes::FoRArraySlotsExt;
use vortex_fastlanes::for_v1_id;
use vortex_fastlanes::for_v2_id;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

fn has_blocked_for(ids: &[ArrayId]) -> bool {
    ids.contains(&for_v2_id())
}

static FOR_V1: FoRScheme = FoRScheme::v1();
static STRICT_REL_FOR: FoRScheme = FoRScheme::v2().with_min_relative_savings(0.50);
static STRICT_BITS_FOR: FoRScheme = FoRScheme::v2().with_min_bits_saved(8.0);
static STRICT_PATCH_FOR: FoRScheme = FoRScheme::v2().with_patch_density_cost_bits(100_000);
static EAGER_FOR_V2: FoRScheme = FoRScheme::v1()
    .with_min_relative_savings(0.01)
    .with_min_bits_saved(0.05)
    .with_patch_density_cost_bits(0);

/// Registers the fastlanes encodings, and enables no editions.
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<CompressionSession>();
    vortex_fastlanes::initialize(&session);
    vortex_sequence::initialize(&session);
    vortex_sparse::initialize(&session);
    session
});

/// Like [`SESSION`], with the latest core edition enabled: it allows `fastlanes.for` but not
/// `fastlanes.for.v2`.
static CORE_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<CompressionSession>();
    for family in EDITION_FAMILIES {
        session
            .editions()
            .declare_family(family)
            .expect("first-party edition family");
    }
    for declaration in EDITION_DECLARATIONS {
        session
            .register_edition(declaration)
            .expect("first-party edition");
    }
    session
        .enable_edition(CORE_2026_08_3)
        .expect("core edition is registered");
    vortex_fastlanes::initialize(&session);
    vortex_sparse::initialize(&session);
    session
});

/// Core + UNSTABLE editions enabled: allows `fastlanes.for.v2`.
static UNSTABLE_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<CompressionSession>();
    for family in EDITION_FAMILIES {
        session
            .editions()
            .declare_family(family)
            .expect("first-party edition family");
    }
    for declaration in EDITION_DECLARATIONS {
        session
            .register_edition(declaration)
            .expect("first-party edition");
    }
    session
        .enable_edition(CORE_2026_08_3)
        .expect("core edition is registered");
    session
        .enable_edition(UNSTABLE)
        .expect("unstable edition is registered");
    vortex_fastlanes::initialize(&session);
    vortex_sparse::initialize(&session);
    session
});

/// Values from a billion that step up by a million every chunk. One reference needs 23 bits and
/// plain BitPacking 30, so FoR is estimated to pay off, and per-chunk references then pack to 7.
fn drifting() -> ArrayRef {
    PrimitiveArray::from_iter(
        (0..8192u32).map(|i| 1_000_000_000 + (i / 1024) * 1_000_000 + i % 100),
    )
    .into_array()
}

/// Values clustered around one base: every chunk has the same minimum, so the references compress
/// to a constant and the array serializes as `fastlanes.for`.
fn clustered() -> ArrayRef {
    PrimitiveArray::from_iter((0..8192u32).map(|i| 1_000_000 + i % 100)).into_array()
}

/// Compresses `array`, round trips it through serialization, and returns the serialized IDs.
fn compress_roundtrip(
    builder: BtrBlocksCompressorBuilder,
    array: &ArrayRef,
) -> VortexResult<Vec<ArrayId>> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressed = builder.build().compress(array, &mut ctx)?;
    assert_arrays_eq!(array, compressed, &mut ctx);

    let array_ctx = ArrayContext::empty();
    let mut bytes = ByteBufferMut::empty();
    for buffer in compressed.serialize(&array_ctx, &SESSION, &SerializeOptions::default())? {
        bytes.extend_from_slice(&buffer);
    }
    let read = SerializedArray::try_from(bytes.freeze())?.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    assert_arrays_eq!(array, read, &mut ctx);
    Ok(array_ctx.to_ids())
}

/// Only FoR and BitPacking, with every serialized ID allowed, so FoR refines to v2.
fn for_only() -> BtrBlocksCompressorBuilder {
    BtrBlocksCompressorBuilder::empty()
        .with_new_scheme(&FOR_V1)
        .with_new_scheme(&BitPackingScheme)
}

#[rstest]
#[case::drifting(drifting(), true)]
#[case::clustered(clustered(), false)]
fn v2_serializes_varying_references_as_v2(
    #[case] array: ArrayRef,
    #[case] expect_v2: bool,
) -> VortexResult<()> {
    let ids = compress_roundtrip(for_only(), &array)?;
    assert!(ids.contains(&for_v1_id()) != expect_v2);
    assert_eq!(has_blocked_for(&ids), expect_v2);
    Ok(())
}

/// With the 8x1024 locality selector, FoR v2 catches drifting arrays whose single-reference width
/// ties plain BitPacking as well as drifting arrays whose global minimum is zero.
#[rstest]
#[case::global_tie(1_000_000u32)]
#[case::min_zero(0u32)]
fn estimate_catches_drifting_arrays_only_chunk_references_narrow(
    #[case] base: u32,
) -> VortexResult<()> {
    let array =
        PrimitiveArray::from_iter((0..8192u32).map(|i| base + (i / 1024) * 1_000_000 + i % 100))
            .into_array();
    let ids = compress_roundtrip(for_only(), &array)?;
    assert!(!ids.contains(&for_v1_id()));
    assert!(has_blocked_for(&ids));
    Ok(())
}

/// When per-chunk references do not beat FoR v1 by the required margin, FoR v2 falls back to
/// FoR v1 and preserves the v1 estimate floor so Dict does not displace it on ties.
#[test]
fn v2_falls_back_to_v1_and_preserves_v1_floor() -> VortexResult<()> {
    // Values in [10_000, 14_000] uniformly spread in every chunk: global min = 10_000,
    // chunk mins are nearly identical so v2 saves < 5%, while v1 needs 12 bits (2.67x).
    let array = PrimitiveArray::from_iter(
        (0..16_384i32).map(|i| 10_000 + (i / 1024) * 3 + ((i * 37) % 3_500)),
    )
    .into_array();
    let builder = for_only().with_new_scheme(&IntDictScheme);
    let ids = compress_roundtrip(builder, &array)?;
    assert!(ids.contains(&for_v1_id()));
    assert!(!has_blocked_for(&ids));
    Ok(())
}

/// `RunEnd.ends` is excluded from `FoR.v2` so binary-search `scalar_at` probes do not incur
/// extra blocked-reference indirection.
#[test]
fn runend_ends_excludes_for_v2() -> VortexResult<()> {
    // 12,000 runs of length 16 -> `ends` has 12,000 monotonically increasing u32 values starting
    // at 16, where blocked FoR.v2 would otherwise beat BitPacked.
    let array = PrimitiveArray::from_iter((0..192_000i32).map(|i| (i / 16) % 50)).into_array();
    let builder = for_only().with_new_scheme(&RunEndScheme);
    let ids = compress_roundtrip(builder, &array)?;
    assert!(!has_blocked_for(&ids));
    Ok(())
}

#[test]
fn core_edition_keeps_single_reference() -> VortexResult<()> {
    let ids = compress_roundtrip(
        BtrBlocksCompressorBuilder::from_session(&CORE_SESSION),
        &drifting(),
    )?;
    assert!(ids.contains(&for_v1_id()));
    assert!(!has_blocked_for(&ids));
    Ok(())
}

#[test]
fn unstable_edition_enables_for_v2() -> VortexResult<()> {
    let ids = compress_roundtrip(
        BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION),
        &drifting(),
    )?;
    assert!(has_blocked_for(&ids));
    Ok(())
}

#[test]
fn nullable_drifting_roundtrip() -> VortexResult<()> {
    let array = PrimitiveArray::from_option_iter(
        (0..8192i64).map(|i| (i % 7 != 0).then_some(-5_000_000 + (i / 1024) * 1_000_000 + i % 50)),
    )
    .into_array();
    let ids = compress_roundtrip(for_only(), &array)?;
    assert!(has_blocked_for(&ids));
    Ok(())
}

#[test]
fn cuda_preset_keeps_single_reference() -> VortexResult<()> {
    let ids = compress_roundtrip(for_only().only_cuda_compatible(), &drifting())?;
    assert!(ids.contains(&for_v1_id()));
    assert!(!has_blocked_for(&ids));
    Ok(())
}

#[test]
fn v2_handles_wide_global_span_with_narrow_blocks() -> VortexResult<()> {
    let array = PrimitiveArray::from_iter((0..2048i64).map(|i| {
        if i < 1024 {
            -6_000_000_000_000_000_000 + (i % 100)
        } else {
            6_000_000_000_000_000_000 + (i % 100)
        }
    }))
    .into_array();
    let ids = compress_roundtrip(for_only(), &array)?;
    assert!(has_blocked_for(&ids));
    Ok(())
}

#[test]
fn test_v2_handles_wide_span_inside_block() -> VortexResult<()> {
    // 16 chunks: aligned 8-block sampling picks even chunks (0, 2, ..., 14) which all have narrow
    // local span so the selector picks v2, while unsampled chunk 1 spans > i64::MAX so full-array
    // signed wrapping subtraction produces negative residuals and exercises the compress fallback.
    let array = PrimitiveArray::from_iter((0..16_384i64).map(|i| {
        let chunk = i / 1024;
        if chunk == 1 {
            if i % 2 == 0 {
                -6_000_000_000_000_000_000
            } else {
                6_000_000_000_000_000_000
            }
        } else {
            chunk * 1_000_000 + (i % 50)
        }
    }))
    .into_array();
    let ids = compress_roundtrip(for_only(), &array)?;
    assert!(!has_blocked_for(&ids));
    assert!(!ids.contains(&for_v1_id()));

    // Wrap `IntDictScheme` with a low fixed estimate (1.5x) so FoR (~10x on the narrow sampled
    // chunks) is guaranteed to win selection first; the only way the column ends up compressed is
    // if FoR's encode fallback delegates back to the cascade.
    #[derive(Debug)]
    struct LowBidDict;

    impl Scheme for LowBidDict {
        fn scheme_name(&self) -> &'static str {
            "vortex.test.low_bid_dict"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            IntDictScheme.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            IntDictScheme.produced_encodings()
        }

        fn num_children(&self) -> usize {
            IntDictScheme.num_children()
        }

        fn stats_options(&self) -> GenerateStatsOptions {
            IntDictScheme.stats_options()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(1.5))
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            compress_ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            IntDictScheme.encode(data, compress_ctx, exec_ctx)
        }

        #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
        fn compress(
            &self,
            _compressor: &CascadingCompressor,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            unimplemented!()
        }
    }

    static LOW_BID_DICT: LowBidDict = LowBidDict;

    let mut ctx = UNSTABLE_SESSION.create_execution_ctx();
    let compressed = for_only()
        .with_new_scheme(&LOW_BID_DICT)
        .build()
        .compress(&array, &mut ctx)?;
    assert!(
        compressed.nbytes() < array.nbytes(),
        "runner-up scheme should compress wide-span column after FoR fallback: {} >= {}",
        compressed.nbytes(),
        array.nbytes()
    );
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn test_v2_selects_zero_buffer_sequence_references() -> VortexResult<()> {
    let array = PrimitiveArray::from_iter((0..2049i64).map(|i| {
        let block = i / 1024;
        1_000_000_000 + block * 1_000_000 + (i % 16)
    }))
    .into_array();
    let builder = for_only().with_new_scheme(&SequenceScheme);
    let ids = compress_roundtrip(builder, &array)?;
    assert!(has_blocked_for(&ids));
    Ok(())
}

#[test]
fn test_v2_does_not_outbid_runend_on_run_structured_chunks() -> VortexResult<()> {
    let mut ctx = UNSTABLE_SESSION.create_execution_ctx();
    let for_and_runend = for_only()
        .with_new_scheme(&RunEndScheme)
        .with_new_scheme(&SequenceScheme)
        .build();
    let full = BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION).build();

    let i64_chunk = PrimitiveArray::from_iter((0..122_880i64).map(|i| (i / 4) + 1)).into_array();
    assert_eq!(
        for_and_runend
            .compress(&i64_chunk, &mut ctx)?
            .encoding_id()
            .as_ref(),
        "vortex.runend"
    );
    assert!(!full.compress(&i64_chunk, &mut ctx)?.is::<FoR>());

    let i32_chunk = PrimitiveArray::from_iter((0..122_880i32).map(|i| (i / 4) + 1)).into_array();
    assert_eq!(
        for_and_runend
            .compress(&i32_chunk, &mut ctx)?
            .encoding_id()
            .as_ref(),
        "vortex.runend"
    );
    assert!(!full.compress(&i32_chunk, &mut ctx)?.is::<FoR>());
    Ok(())
}

#[test]
fn test_v2_rejects_all_constant_block_sample() -> VortexResult<()> {
    // Every sampled 1,024-element block is constant (zero residual bytes), while unsampled blocks
    // vary; FoR.v2 must not win with an inflated sample ratio over Dict/RunEnd even without RunEnd.
    let array = PrimitiveArray::from_iter((0..524_288i32).map(|i| {
        let block = i / 1024;
        if (1..=16).contains(&block) {
            block + (i % 8)
        } else {
            block
        }
    }))
    .into_array();
    let without_runend_ids = compress_roundtrip(
        for_only()
            .with_new_scheme(&IntDictScheme)
            .with_new_scheme(&SequenceScheme),
        &array,
    )?;
    assert!(!has_blocked_for(&without_runend_ids));

    let full_ids = compress_roundtrip(
        BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION),
        &array,
    )?;
    assert!(!has_blocked_for(&full_ids));

    // Same constant-block sample with a null in every block so every sampled chunk has a
    // non-empty validity bitmap.
    let nullable_array = PrimitiveArray::from_option_iter((0..524_288i32).map(|i| {
        if i % 1024 == 0 {
            None
        } else {
            let block = i / 1024;
            Some(if (1..=16).contains(&block) {
                block + (i % 8)
            } else {
                block
            })
        }
    }))
    .into_array();
    let nullable_ids = compress_roundtrip(
        for_only()
            .with_new_scheme(&IntDictScheme)
            .with_new_scheme(&SequenceScheme),
        &nullable_array,
    )?;
    assert!(!has_blocked_for(&nullable_ids));
    Ok(())
}

/// `Sparse.indices` is excluded from `FoR.v2` (binary-searched positions), while `Sparse.values`
/// remains eligible for `FoR.v2` when non-fill values drift across blocks.
#[test]
fn sparse_indices_excludes_for_v2_while_values_allow_for_v2() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = 131_072u32;
    let is_patch = |i: u32| i >= 20 && (i / 20) % 7 == (i % 20);

    // Standalone jittered positions (6,552 > 1,024 elements) DO select FoR.v2, confirming that
    // only the `Sparse.indices` cascade rule suppresses FoR.v2 below.
    let raw_positions = PrimitiveArray::from_iter((0..len).filter(|&i| is_patch(i))).into_array();
    let standalone_ids =
        compress_roundtrip(for_only().with_new_scheme(&SequenceScheme), &raw_positions)?;
    assert!(has_blocked_for(&standalone_ids));

    // Clustered non-zero values: neither `indices` nor `values` uses FoR.v2.
    let mut patch_ord = 0i64;
    let clustered_sparse = PrimitiveArray::from_iter((0..len).map(|i| {
        if is_patch(i) {
            let v = 1_000_000 + (patch_ord % 16);
            patch_ord += 1;
            v
        } else {
            0
        }
    }))
    .into_array();
    let int_sparse_builder = for_only()
        .with_new_scheme(&IntSparseScheme)
        .with_new_scheme(&SequenceScheme);
    let clustered_ids = compress_roundtrip(int_sparse_builder.clone(), &clustered_sparse)?;
    assert!(!has_blocked_for(&clustered_ids));

    // Drifting non-zero values: `Sparse.values` uses FoR.v2 while `Sparse.indices` stays off v2.
    let mut patch_ord = 0i64;
    let drifting_sparse = PrimitiveArray::from_iter((0..len).map(|i| {
        if is_patch(i) {
            let v = 1_000_000_000 + (patch_ord / 1024) * 1_000_000 + (patch_ord % 16);
            patch_ord += 1;
            v
        } else {
            0
        }
    }))
    .into_array();
    let compressed = int_sparse_builder
        .build()
        .compress(&drifting_sparse, &mut ctx)?;
    assert_arrays_eq!(drifting_sparse, compressed, &mut ctx);
    let sparse = compressed.as_::<Sparse>();
    assert!(
        !sparse.patches().indices().is::<FoR>()
            || sparse
                .patches()
                .indices()
                .as_::<FoR>()
                .blocked_references()
                .is_none(),
        "Sparse.indices must not use FoR.v2"
    );
    assert!(
        sparse.patches().values().is::<FoR>()
            && sparse
                .patches()
                .values()
                .as_::<FoR>()
                .blocked_references()
                .is_some(),
        "Sparse.values should still select FoR.v2 when drifting"
    );

    // Float null-dominated Sparse and BoolSparse also exclude FoR.v2 on their `indices` child.
    let float_sparse =
        PrimitiveArray::from_option_iter((0..len).map(|i| is_patch(i).then_some(i as f64 * 0.25)))
            .into_array();
    let float_ids = compress_roundtrip(
        for_only()
            .with_new_scheme(&FloatSparseScheme)
            .with_new_scheme(&SequenceScheme),
        &float_sparse,
    )?;
    assert!(!has_blocked_for(&float_ids));

    let bool_sparse = BoolArray::from_iter((0..len).map(is_patch)).into_array();
    let bool_ids = compress_roundtrip(
        for_only()
            .with_new_scheme(&BoolSparseScheme)
            .with_new_scheme(&SequenceScheme),
        &bool_sparse,
    )?;
    assert!(!has_blocked_for(&bool_ids));
    Ok(())
}

#[test]
fn custom_v2_thresholds_survive_refine_and_downgrade_in_core() -> VortexResult<()> {
    // Global span requires 18 bits (~200_000), local block span requires 12 bits (~4_000), saving
    // ~6 bits/value (~33% relative savings over FoR.v1). Default FoR.v2 (5% / 0.4 bits) selects
    // v2, while stricter `min_relative_savings` (50%) or `min_bits_saved` (8.0) keeps FoR.v1.
    let moderate_drift = PrimitiveArray::from_iter(
        (0..8192u32).map(|i| 1_000_000 + (i / 1024) * 25_000 + ((i * 37) % 3_500)),
    )
    .into_array();
    assert!(has_blocked_for(&compress_roundtrip(
        for_only(),
        &moderate_drift
    )?));
    assert!(!has_blocked_for(&compress_roundtrip(
        BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&STRICT_REL_FOR)
            .with_new_scheme(&BitPackingScheme),
        &moderate_drift,
    )?));
    assert!(!has_blocked_for(&compress_roundtrip(
        BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&STRICT_BITS_FOR)
            .with_new_scheme(&BitPackingScheme),
        &moderate_drift,
    )?));

    // Drifting blocks with ~1.6% local outliers (`i % 64 == 0`): FoR.v1 packs unpatched at 19 bits
    // (~19.5 KB), while FoR.v2 packs to 6 bits + 128 patches (~7.7 KB raw). Default penalty (320 ->
    // +80 B) selects FoR.v2, whereas a stricter `patch_density_cost_bits` (100_000 -> +25 KB)
    // rejects FoR.v2 due to patch density.
    let patched_drift = PrimitiveArray::from_iter((0..8192u32).map(|i| {
        let base = 1_000_000 + (i / 1024) * 50_000;
        if i % 64 == 0 {
            base + 40_000
        } else {
            base + (i % 64)
        }
    }))
    .into_array();
    assert!(has_blocked_for(&compress_roundtrip(
        for_only(),
        &patched_drift
    )?));
    assert!(!has_blocked_for(&compress_roundtrip(
        BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&STRICT_PATCH_FOR)
            .with_new_scheme(&BitPackingScheme),
        &patched_drift,
    )?));

    // Even an eager custom v2 config downgrades to single-reference FoR.v1 when `fastlanes.for.v2`
    // is disallowed by the session's editions (`CORE_SESSION`).
    let core_ids = compress_roundtrip(
        BtrBlocksCompressorBuilder::from_session(&CORE_SESSION)
            .exclude_schemes([FOR_V1.id()])
            .with_new_scheme(&EAGER_FOR_V2),
        &drifting(),
    )?;
    assert!(core_ids.contains(&for_v1_id()));
    assert!(!has_blocked_for(&core_ids));

    // And `FoRScheme::v1().with_*` enables v2 when `fastlanes.for.v2` is allowed: 30-bit local
    // span vs 31-bit global span saves ~3.0% (< 5% default, >= 1% eager).
    let marginal_drift = PrimitiveArray::from_iter((0..8192u64).map(|i| {
        (1u64 << 40)
            + (i / 1024) * (1u64 << 27)
            + ((i.wrapping_mul(2_654_435_761)) & ((1 << 30) - 1))
    }))
    .into_array();
    assert!(!has_blocked_for(&compress_roundtrip(
        for_only(),
        &marginal_drift
    )?));
    assert!(has_blocked_for(&compress_roundtrip(
        BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&EAGER_FOR_V2)
            .with_new_scheme(&BitPackingScheme),
        &marginal_drift,
    )?));
    Ok(())
}
