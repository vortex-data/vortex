// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Temporal scheme refinement by allowed serialized IDs, `Time` compression, and coarse-grained
//! subseconds scaling.

#![cfg(test)]

use std::sync::LazyLock;

use vortex_array::ArrayContext;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Extension;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::TemporalArray;
use vortex_array::assert_arrays_eq;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::session::ArraySessionExt;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::temporal::TemporalScheme;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBufferMut;
use vortex_datetime_parts::DateTimeParts;
use vortex_datetime_parts::datetime_parts_v1_id;
use vortex_datetime_parts::datetime_parts_v2_id;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_edition::declarations::unstable::UNSTABLE;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

static TEMPORAL_V2: TemporalScheme = TemporalScheme::v2();

/// Registers datetime-parts and fastlanes encodings, enabling no editions.
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_datetime_parts::initialize(&session);
    vortex_fastlanes::initialize(&session);
    session
});

fn session_with_editions(enable_unstable: bool) -> VortexSession {
    let session = VortexSession::empty().with::<EditionSession>();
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
    if enable_unstable {
        session
            .enable_edition(UNSTABLE)
            .expect("unstable edition is registered");
    }
    vortex_datetime_parts::initialize(&session);
    vortex_fastlanes::initialize(&session);
    session
}

static CORE_SESSION: LazyLock<VortexSession> = LazyLock::new(|| session_with_editions(false));
static UNSTABLE_SESSION: LazyLock<VortexSession> = LazyLock::new(|| session_with_editions(true));

fn serde_round_trip(array: &ArrayRef) -> VortexResult<(ArrayId, ArrayRef)> {
    let serialized_id = SESSION
        .array_serialize(array)?
        .ok_or_else(|| vortex_err!("expected serializable array"))?
        .serialized_id;
    let array_ctx = ArrayContext::empty();
    let mut bytes = ByteBufferMut::empty();
    for buffer in array.serialize(&array_ctx, &SESSION, &SerializeOptions::default())? {
        bytes.extend_from_slice(buffer.as_ref());
    }

    let decoded = SerializedArray::try_from(bytes.freeze())?.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    Ok((serialized_id, decoded))
}

#[derive(Debug, Clone, Copy)]
enum ExpectedMode {
    None,
    V1,
    V2,
}

fn timestamp_ms_in_us() -> ArrayRef {
    // Realistic multi-year microsecond timestamps at millisecond precision:
    // 10 distinct days across 10 years let DateTimeParts win over raw/delta storage even in v1,
    // while subseconds are all multiples of 1_000 so v2 scales them from 20 bits to 10 bits.
    let base = 1_700_000_000_000_000i64;
    let values: Buffer<i64> = (0..4096u64)
        .map(|i| {
            let mut h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            let day_offset = ((h >> 27) % 10) as i64 * 365 * 86_400 * 1_000_000;
            let sec_offset = (h % 86_400) as i64 * 1_000_000;
            let ms_offset = ((h >> 17) % 1_000) as i64 * 1_000;
            base + day_offset + sec_offset + ms_offset
        })
        .collect();
    TemporalArray::new_timestamp(
        PrimitiveArray::new(values, Validity::NonNullable).into_array(),
        TimeUnit::Microseconds,
        Some("UTC".into()),
    )
    .into_array()
}

fn time_us_whole_seconds() -> ArrayRef {
    // Whole-second times of day stored in `vortex.time[µs]` (like appian-credit-card):
    // raw storage needs 37 bits/row; DateTimeParts splits into days=Constant(0), seconds=17 bits,
    // subseconds=Constant(0) -> >2x smaller!
    let values: Buffer<i64> = (0..4096i64)
        .map(|i| ((i * 7_919) % 86_400) * 1_000_000)
        .collect();
    TemporalArray::new_time(
        PrimitiveArray::new(values, Validity::NonNullable).into_array(),
        TimeUnit::Microseconds,
    )
    .into_array()
}

type BuilderCase = (
    &'static str,
    fn() -> BtrBlocksCompressorBuilder,
    ExpectedMode,
);

fn assert_dtp_case(
    name: &str,
    array: &ArrayRef,
    compressed: &ArrayRef,
    expected_divisor: u32,
    expected_id: ArrayId,
    ctx: &mut vortex_array::ExecutionCtx,
) -> VortexResult<()> {
    let dtp = compressed.as_opt::<DateTimeParts>().ok_or_else(|| {
        vortex_err!(
            "{name}: expected DateTimeParts, got {}",
            compressed.display_tree()
        )
    })?;
    assert_eq!(dtp.subseconds_divisor(), expected_divisor, "{name}");
    let (id, decoded) = serde_round_trip(compressed)?;
    assert_eq!(id, expected_id, "{name}");
    assert_arrays_eq!(decoded, array, ctx);
    Ok(())
}

#[test]
fn temporal_scheme_follows_allowed_ids_and_compresses_smaller() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let ts_array = timestamp_ms_in_us();
    let ts_cases: &[BuilderCase] = &[
        (
            "no_editions",
            || BtrBlocksCompressorBuilder::from_session(&SESSION),
            ExpectedMode::None,
        ),
        (
            "core_edition",
            || BtrBlocksCompressorBuilder::from_session(&CORE_SESSION),
            ExpectedMode::V1,
        ),
        (
            "unstable_edition",
            || BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION),
            ExpectedMode::V2,
        ),
        (
            "editions_disabled",
            || BtrBlocksCompressorBuilder::from_session(&SESSION).disable_editions(),
            ExpectedMode::V2,
        ),
        (
            "unrestricted",
            || BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted(),
            ExpectedMode::V2,
        ),
        (
            "cuda",
            || {
                BtrBlocksCompressorBuilder::from_session(&SESSION)
                    .unrestricted()
                    .only_cuda_compatible()
            },
            ExpectedMode::V1,
        ),
    ];

    let mut ts_v1_nbytes = None;
    let mut ts_v2_nbytes = None;
    for &(name, builder, expected) in ts_cases {
        let compressed = builder().build().compress(&ts_array, &mut ctx)?;
        match expected {
            ExpectedMode::None => {
                assert!(
                    compressed.is::<Extension>(),
                    "{name}: {}",
                    compressed.display_tree()
                );
            }
            ExpectedMode::V1 => {
                assert_dtp_case(
                    name,
                    &ts_array,
                    &compressed,
                    1,
                    datetime_parts_v1_id(),
                    &mut ctx,
                )?;
                if name == "core_edition" {
                    ts_v1_nbytes = Some(compressed.nbytes());
                }
            }
            ExpectedMode::V2 => {
                assert_dtp_case(
                    name,
                    &ts_array,
                    &compressed,
                    1_000,
                    datetime_parts_v2_id(),
                    &mut ctx,
                )?;
                if name == "unstable_edition" {
                    ts_v2_nbytes = Some(compressed.nbytes());
                }
            }
        }
        assert_arrays_eq!(compressed, ts_array, &mut ctx);
    }
    // 10-bit scaled BitPacked subseconds beats both 20-bit unscaled BitPacked and IntDict.
    let (ts_v1, ts_v2) = (ts_v1_nbytes.unwrap(), ts_v2_nbytes.unwrap());
    assert!(
        ts_v2 + 2_000 < ts_v1,
        "expected v2 ({ts_v2} B) to save >2 KB vs v1 ({ts_v1} B)",
    );

    let time_array = time_us_whole_seconds();
    let time_cases: &[BuilderCase] = &[
        (
            "no_editions",
            || BtrBlocksCompressorBuilder::from_session(&SESSION),
            ExpectedMode::None,
        ),
        (
            "core_edition",
            || BtrBlocksCompressorBuilder::from_session(&CORE_SESSION),
            ExpectedMode::V1,
        ),
        (
            "unstable_edition",
            || BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION),
            ExpectedMode::V2,
        ),
        (
            "cuda",
            || {
                BtrBlocksCompressorBuilder::from_session(&SESSION)
                    .unrestricted()
                    .only_cuda_compatible()
            },
            ExpectedMode::V1,
        ),
    ];

    let mut time_v1_nbytes = None;
    let mut time_v2_nbytes = None;
    for &(name, builder, expected) in time_cases {
        let compressed = builder().build().compress(&time_array, &mut ctx)?;
        match expected {
            ExpectedMode::None | ExpectedMode::V1 => {
                assert!(
                    compressed.is::<Extension>(),
                    "{name}: {}",
                    compressed.display_tree()
                );
                if name == "core_edition" {
                    time_v1_nbytes = Some(compressed.nbytes());
                }
            }
            ExpectedMode::V2 => {
                assert_dtp_case(
                    name,
                    &time_array,
                    &compressed,
                    1,
                    datetime_parts_v2_id(),
                    &mut ctx,
                )?;
                if name == "unstable_edition" {
                    time_v2_nbytes = Some(compressed.nbytes());
                }
            }
        }
        assert_arrays_eq!(compressed, time_array, &mut ctx);
    }
    // 37 bits/row vs ~17 bits/row -> v2 must be less than half the size of v1.
    let (time_v1, time_v2) = (time_v1_nbytes.unwrap(), time_v2_nbytes.unwrap());
    assert!(
        time_v2 * 2 < time_v1,
        "expected v2 ({time_v2} B) to be < half of v1 ({time_v1} B)",
    );

    Ok(())
}

#[test]
fn nullable_time_with_dirty_null_slots_roundtrips() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validity = Validity::from_iter((0..4096).map(|i| i % 9 != 0));
    for (unit, expected_divisor) in [
        (TimeUnit::Milliseconds, 1u32),
        (TimeUnit::Microseconds, 1_000),
        (TimeUnit::Nanoseconds, 1_000_000),
        (TimeUnit::Nanoseconds, 1_000),
    ] {
        let array = match unit {
            TimeUnit::Milliseconds => {
                let values: Buffer<i32> = (0..4096i32)
                    .map(|i| {
                        if i % 9 == 0 {
                            // Dirty null slot
                            123_456_789
                        } else {
                            ((i * 7_919) % 86_400) * 1_000
                        }
                    })
                    .collect();
                TemporalArray::new_time(
                    PrimitiveArray::new(values, validity.clone()).into_array(),
                    unit,
                )
                .into_array()
            }
            TimeUnit::Microseconds => {
                let values: Buffer<i64> = (0..4096i64)
                    .map(|i| {
                        if i % 9 == 0 {
                            // Dirty non-multiple negative null slot
                            -999_123
                        } else {
                            ((i * 7_919) % 86_400) * 1_000_000 + ((i * 131) % 1_000) * 1_000
                        }
                    })
                    .collect();
                TemporalArray::new_time(
                    PrimitiveArray::new(values, validity.clone()).into_array(),
                    unit,
                )
                .into_array()
            }
            TimeUnit::Nanoseconds => {
                let step = i64::from(expected_divisor);
                let sub_mod = 1_000_000_000 / step;
                let values: Buffer<i64> = (0..4096i64)
                    .map(|i| {
                        if i % 9 == 0 {
                            -777_777_777
                        } else {
                            ((i * 7_919) % 86_400) * 1_000_000_000 + ((i * 131) % sub_mod) * step
                        }
                    })
                    .collect();
                TemporalArray::new_time(
                    PrimitiveArray::new(values, validity.clone()).into_array(),
                    unit,
                )
                .into_array()
            }
            _ => unreachable!(),
        };

        let compressed = BtrBlocksCompressorBuilder::from_session(&UNSTABLE_SESSION)
            .build()
            .compress(&array, &mut ctx)?;
        let dtp = compressed.as_opt::<DateTimeParts>().ok_or_else(|| {
            vortex_err!("expected DateTimeParts, got {}", compressed.display_tree())
        })?;
        assert_eq!(dtp.subseconds_divisor(), expected_divisor);

        let (id, decoded) = serde_round_trip(&compressed)?;
        assert_eq!(id, datetime_parts_v2_id());
        assert_arrays_eq!(decoded, array, &mut ctx);
    }
    Ok(())
}

#[test]
fn refinement_does_not_restore_excluded_temporal() -> VortexResult<()> {
    let array = timestamp_ms_in_us();
    let mut ctx = SESSION.create_execution_ctx();
    let compressed = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .exclude_schemes([TEMPORAL_V2.id()])
        .build()
        .compress(&array, &mut ctx)?;
    assert!(
        compressed.is::<Extension>(),
        "{}",
        compressed.display_tree()
    );
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}
