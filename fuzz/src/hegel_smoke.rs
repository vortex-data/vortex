// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fast property smoke tests bridging `hegeltest` to `vortex-fuzz` harnesses.
//!
//! Draws structured inputs and raw byte vectors from `hegel::generators`, exercising the fuzz
//! oracles under `cargo test` without waiting for scheduled libFuzzer workflows.

use std::sync::LazyLock;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use hegel::HealthCheck;
use hegel::TestCase;
use hegel::generators as gs;
use vortex::functions::like::Like;
use vortex::functions::like::LikeKernel;
use vortex::functions::like::LikeOptions;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use vortex_array::arrays::arbitrary::ArbitraryArray;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use vortex_expr::arbitrary::filter_expr;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use vortex_expr::arbitrary::projection_expr;
use vortex_fsst::FSST;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;
use vortex_session::VortexSession;

use crate::FuzzArrayAction;
use crate::FuzzCompressRoundtrip;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::FuzzFileAction;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::FuzzFileSession;
use crate::FuzzRowEncode;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::FuzzVariantFile;
#[cfg(feature = "native")]
use crate::FuzzWireSafety;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::WriteSettings;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::file::FileRoundTrip;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::file::VariantFileChunk;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::file::mask_without_dropping;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::has_duplicate_field_names;
use crate::run_compress_roundtrip;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::run_file_session;
use crate::run_fuzz_action;
use crate::run_row_encode;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use crate::run_variant_file_roundtrip;
#[cfg(feature = "native")]
use crate::run_wire_safety;

/// Default PR case budget per Hegel smoke test; set `VORTEX_HEGEL_SMOKE_CASES` (e.g. `200`–`500`)
/// to scale coverage up in nightly or deep fuzz runs.
const DEFAULT_SMOKE_CASES: u64 = 25;

/// Maximum raw byte-vector length drawn per smoke case to keep test execution fast.
const MAX_SMOKE_BYTES: usize = 512;

fn smoke_test_cases() -> u64 {
    std::env::var("VORTEX_HEGEL_SMOKE_CASES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_SMOKE_CASES)
}

fn draw_arbitrary<T>(tc: &TestCase, min_bytes: usize, max_bytes: usize) -> T
where
    T: for<'a> Arbitrary<'a>,
{
    let bytes = tc.draw(gs::binary().min_size(min_bytes).max_size(max_bytes));
    let mut unstructured = Unstructured::new(&bytes);
    match T::arbitrary(&mut unstructured) {
        Ok(value) => value,
        Err(_) => tc.reject(),
    }
}

#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn test_array_ops_smoke(tc: TestCase) {
    let action: FuzzArrayAction = draw_arbitrary(&tc, 16, MAX_SMOKE_BYTES);
    if let Err(err) = run_fuzz_action(action) {
        vortex_panic!("array_ops smoke test failed: {err}");
    }
}

#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn test_compress_roundtrip_smoke(tc: TestCase) {
    let case: FuzzCompressRoundtrip = draw_arbitrary(&tc, 16, MAX_SMOKE_BYTES);
    if let Err(err) = run_compress_roundtrip(case) {
        vortex_panic!("compress_roundtrip smoke test failed: {err}");
    }
}

#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn test_row_encode_smoke(tc: TestCase) {
    let case: FuzzRowEncode = draw_arbitrary(&tc, 16, MAX_SMOKE_BYTES);
    if let Err(err) = run_row_encode(case) {
        vortex_panic!("row_encode smoke test failed: {err}");
    }
}

#[cfg(feature = "native")]
#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn test_wire_safety_smoke(tc: TestCase) {
    let case: FuzzWireSafety = draw_arbitrary(&tc, 1, MAX_SMOKE_BYTES);
    run_wire_safety(case);
}

static FSST_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_fsst::initialize(&session);
    session
});

fn escape_like_literal(s: &str) -> String {
    let mut escaped = String::with_capacity(s.len());
    for ch in s.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::TooSlow]
)]
fn hegel_fsst_like(tc: TestCase) {
    const VALUE_ALPHABET: &[u8] = b"abcdef%_\\";
    const LITERAL_ATOMS: &[&str] = &["a", "b", "c", "d", "e", "f", r"\%", r"\_", r"\\"];
    const MAX_PREFIX_DFA_BYTES: usize = 253;
    const MAX_CONTAINS_DFA_BYTES: usize = 254;

    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(32));
    let nullable = tc.draw(gs::booleans());
    let use_varbin_view = tc.draw(gs::booleans());
    // Occasionally plant >=260-byte rows and draw needles across the 253/254-byte DFA limits.
    let long_needle = tc.draw(gs::booleans());
    let max_str_len = if long_needle { 260 } else { 48 };

    let start = tc.draw(gs::integers::<usize>().max_value(len));
    let end = tc.draw(gs::integers::<usize>().min_value(start).max_value(len));
    let planted_idx = (long_needle && start < end)
        .then(|| tc.draw(gs::integers::<usize>().min_value(start).max_value(end - 1)));

    let mut strings: Vec<Option<String>> = Vec::with_capacity(len);
    for idx in 0..len {
        let is_planted = planted_idx == Some(idx);
        let is_valid = is_planted || !nullable || tc.draw(gs::booleans());
        if !is_valid {
            strings.push(None);
            continue;
        }
        let raw = if is_planted {
            tc.draw(gs::binary().min_size(260).max_size(272))
        } else {
            tc.draw(gs::binary().max_size(max_str_len))
        };
        let value = raw
            .into_iter()
            .map(|b| VALUE_ALPHABET[usize::from(b) % VALUE_ALPHABET.len()] as char)
            .collect();
        strings.push(Some(value));
    }

    let dtype = DType::Utf8(Nullability::from(nullable));
    let canonical = if use_varbin_view {
        VarBinViewArray::from_iter(strings.iter().map(|s| s.as_deref()), dtype).into_array()
    } else {
        VarBinArray::from_iter(strings.iter().map(|s| s.as_deref()), dtype).into_array()
    };

    let mut ctx = FSST_SESSION.create_execution_ctx();
    let compressor = fsst_train_compressor(&canonical, &mut ctx)
        .vortex_expect("FSST training on valid Utf8 array must succeed");
    let compressed = fsst_compress(&canonical, &compressor, &mut ctx)
        .vortex_expect("FSST compression on valid Utf8 array must succeed")
        .into_array();

    let sliced_canonical = canonical
        .slice(start..end)
        .vortex_expect("valid canonical slice");
    let sliced_compressed = compressed
        .slice(start..end)
        .vortex_expect("valid FSST slice");
    let optimized_compressed = sliced_compressed
        .optimize_ctx(&FSST_SESSION)
        .vortex_expect("optimizing sliced FSST array must succeed");

    let draw_literals = |count: usize| -> String {
        tc.draw(gs::binary().min_size(count).max_size(count))
            .into_iter()
            .map(|b| LITERAL_ATOMS[usize::from(b) % LITERAL_ATOMS.len()])
            .collect()
    };

    let negated = tc.draw(gs::booleans());
    let test_pushdown = tc.draw(gs::integers::<u8>().max_value(3)) != 0;
    let (pattern, opts, expect_pushdown) = if test_pushdown {
        let is_contains = tc.draw(gs::booleans());
        let needle_len = if long_needle {
            tc.draw(gs::integers::<usize>().min_value(252).max_value(255))
        } else {
            tc.draw(gs::integers::<usize>().max_value(24))
        };

        let matching_rows: Vec<&str> = strings[start..end]
            .iter()
            .filter_map(|s| s.as_deref())
            .filter(|s| s.len() >= needle_len)
            .collect();
        let core = if !matching_rows.is_empty() && tc.draw(gs::booleans()) {
            let row =
                matching_rows[tc.draw(gs::integers::<usize>().max_value(matching_rows.len() - 1))];
            let offset = if is_contains && row.len() > needle_len {
                tc.draw(gs::integers::<usize>().max_value(row.len() - needle_len))
            } else {
                0
            };
            escape_like_literal(&row[offset..offset + needle_len])
        } else {
            draw_literals(needle_len)
        };

        let (pattern, limit) = if is_contains {
            (format!("%{core}%"), MAX_CONTAINS_DFA_BYTES)
        } else {
            (format!("{core}%"), MAX_PREFIX_DFA_BYTES)
        };
        (
            pattern,
            LikeOptions {
                negated,
                case_insensitive: false,
            },
            needle_len <= limit,
        )
    } else {
        let fallback_kind = tc.draw(gs::integers::<u8>().max_value(3));
        let (pattern, case_insensitive) = match fallback_kind {
            0 => {
                // Unescaped `_` or internal `%` forces fallback.
                let left_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(12));
                let right_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(12));
                let wildcard = if tc.draw(gs::booleans()) { "_" } else { "%" };
                let core = format!(
                    "{}{wildcard}{}",
                    draw_literals(left_len),
                    draw_literals(right_len)
                );
                let pattern = if tc.draw(gs::booleans()) {
                    format!("%{core}%")
                } else {
                    format!("{core}%")
                };
                (pattern, false)
            }
            1 => {
                // Suffix `%{core}` with non-empty literal core forces fallback.
                let core_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(24));
                (format!("%{}", draw_literals(core_len)), false)
            }
            2 => {
                // Exact match `{core}` without trailing `%` forces fallback.
                let core_len = tc.draw(gs::integers::<usize>().max_value(24));
                (draw_literals(core_len), false)
            }
            _ => {
                // Case-insensitive LIKE forces fallback even on prefix/contains shapes.
                let core_len = tc.draw(gs::integers::<usize>().max_value(24));
                let core = draw_literals(core_len);
                let pattern = if tc.draw(gs::booleans()) {
                    format!("%{core}%")
                } else {
                    format!("{core}%")
                };
                (pattern, true)
            }
        };
        (
            pattern,
            LikeOptions {
                negated,
                case_insensitive,
            },
            false,
        )
    };

    let slice_len = end - start;
    let pattern_array = ConstantArray::new(pattern.as_str(), slice_len).into_array();
    let expected = Like::try_new(sliced_canonical, pattern_array.clone(), opts)
        .vortex_expect("canonical Like construction")
        .into_array();

    if slice_len > 0 {
        let fsst_view = optimized_compressed
            .as_opt::<FSST>()
            .vortex_expect("optimized non-empty sliced FSST array must remain FSST");
        let direct = <FSST as LikeKernel>::like(fsst_view, &pattern_array, opts, &mut ctx)
            .vortex_expect("FSST LikeKernel must not error on valid pattern");
        if expect_pushdown {
            let kernel_out = direct.unwrap_or_else(|| {
                vortex_panic!(
                    "expected FSST LikeKernel pushdown for pattern={pattern:?} opts={opts:?}"
                )
            });
            assert_arrays_eq!(kernel_out, &expected, &mut ctx);
        } else {
            assert!(
                direct.is_none(),
                "expected FSST LikeKernel fallback for pattern={pattern:?} opts={opts:?}"
            );
        }
    }

    let actual = Like::try_new(sliced_compressed, pattern_array, opts)
        .vortex_expect("FSST Like construction")
        .into_array();

    assert_arrays_eq!(actual, expected, &mut ctx);
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
fn draw_file_action(tc: &TestCase) -> FuzzFileAction {
    let bytes = tc.draw(gs::binary().min_size(32).max_size(MAX_SMOKE_BYTES));
    let mut u = Unstructured::new(&bytes);
    let Ok(array) = ArbitraryArray::arbitrary_with_config(
        &mut u,
        &ArbitraryArrayConfig {
            dtype: None,
            len: 0..=48,
        },
    ) else {
        tc.reject();
    };
    let array = array.0;
    let dtype = array.dtype().clone();
    if has_duplicate_field_names(&dtype) {
        tc.reject();
    }
    let Ok(mut write_settings) = WriteSettings::arbitrary(&mut u) else {
        tc.reject();
    };
    write_settings.disable_editions = false;
    write_settings.unrestricted = false;
    let Ok(projection_expr) = projection_expr(&mut u, &dtype) else {
        tc.reject();
    };
    let Ok(filter_expr) = filter_expr(&mut u, &dtype) else {
        tc.reject();
    };
    FuzzFileAction {
        array,
        projection_expr,
        filter_expr,
        write_settings,
    }
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn hegel_file_io_roundtrip(tc: TestCase) {
    let action = draw_file_action(&tc);
    assert!(
        FileRoundTrip::File(action).check(),
        "file_io roundtrip unexpectedly rejected valid schema"
    );
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::FilterTooMuch, HealthCheck::TooSlow]
)]
fn hegel_file_session_kernel_subset(tc: TestCase) {
    let action = draw_file_action(&tc);

    let mask_bytes = tc.draw(gs::binary().min_size(40).max_size(40));
    let mut mask = [0u8; 40];
    mask.copy_from_slice(&mask_bytes);
    // TODO(#12221): Dropping `SliceReduceAdaptor` causes List/nested arrays to loop until
    // `max_iterations` is exceeded during execution. Keep it enabled in PR smoke tests until fixed.
    let mask = mask_without_dropping(mask, |name| name.contains("SliceReduceAdaptor"));

    let fuzz = FuzzFileSession {
        action,
        variants: vec![mask],
    };
    if let Err(err) = run_file_session(fuzz) {
        vortex_panic!("file_session kernel subset test failed: {err}");
    }
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
#[hegel::test(
    test_cases = smoke_test_cases(),
    print_blob = true,
    suppress_health_check = [HealthCheck::TooSlow]
)]
fn hegel_variant_file_roundtrip(tc: TestCase) {
    let block = tc.draw(gs::integers::<u8>());
    let range = [tc.draw(gs::integers::<u8>()), tc.draw(gs::integers::<u8>())];
    // TODO(#12281, #12284): Concatenating chunks with mixed shredded/unshredded Variant schemas
    // currently fails on develop; share one schema per multi-chunk file until fixed.
    let schema = tc.draw(gs::integers::<u8>().max_value(7));
    let chunk_count = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let mut chunks = Vec::with_capacity(chunk_count);
    for _ in 0..chunk_count {
        let rows = tc.draw(gs::binary().min_size(1).max_size(5));
        chunks.push(VariantFileChunk { schema, rows });
    }

    let case = FuzzVariantFile {
        block,
        chunks,
        range,
    };
    if let Err(err) = run_variant_file_roundtrip(case) {
        vortex_panic!("variant_file roundtrip test failed: {err}");
    }
}
