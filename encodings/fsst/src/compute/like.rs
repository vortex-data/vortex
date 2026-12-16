// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::varbin::VarBinArraySlotsExt;
use vortex_array::match_each_integer_ptype;
use vortex_error::VortexResult;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::FSST;
use crate::FSSTArrayExt;
use crate::dfa::FsstMatcher;
use crate::dfa::dfa_scan_to_bitbuf;

impl LikeKernel for FSST {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(pattern_scalar) = pattern.as_constant() else {
            return Ok(None);
        };

        if options.is_case_insensitive() {
            return Ok(None);
        }

        let pattern_bytes: &[u8] = if let Some(s) = pattern_scalar.as_utf8_opt() {
            let Some(v) = s.value() else {
                return Ok(None);
            };
            v.as_ref()
        } else if let Some(b) = pattern_scalar.as_binary_opt() {
            let Some(v) = b.value() else {
                return Ok(None);
            };
            v
        } else {
            return Ok(None);
        };

        let Some(matcher) =
            FsstMatcher::try_new(array.symbols(), array.symbol_lengths(), pattern_bytes)?
        else {
            return Ok(None);
        };

        let negated = options.negated;
        let codes = array.codes();
        let offsets = codes.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let all_bytes = codes.bytes();
        let all_bytes = all_bytes.as_slice();
        let n = codes.len();

        let result = match_each_integer_ptype!(offsets.ptype(), |T| {
            let off = offsets.as_slice::<T>();
            dfa_scan_to_bitbuf(n, off, all_bytes, negated, |codes| matcher.matches(codes))
        });

        // FSST delegates validity to its codes array, so we can read it
        // directly without cloning the entire FSSTArray into an ArrayRef.
        let validity = array
            .codes()
            .validity()?
            .union_nullability(pattern_scalar.dtype().nullability());

        Ok(Some(BoolArray::new(result, validity).into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use hegel::HealthCheck;
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_panic;
    use vortex_functions::like::CaseFolding;
    use vortex_functions::like::Like;
    use vortex_functions::like::LikeKernel;
    use vortex_functions::like::LikeOptions;
    use vortex_session::VortexSession;

    use crate::FSST;
    use crate::FSSTArray;
    use crate::fsst_compress;
    use crate::fsst_train_compressor;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn make_fsst(strings: &[Option<&str>], nullability: Nullability) -> FSSTArray {
        let array =
            VarBinArray::from_iter(strings.iter().copied(), DType::Utf8(nullability)).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = fsst_train_compressor(&array, &mut ctx).unwrap();
        fsst_compress(&array, &compressor, &mut ctx).unwrap()
    }

    fn run_like(array: FSSTArray, pattern: &str, opts: LikeOptions) -> VortexResult<ArrayRef> {
        let len = array.len();
        let arr = array.into_array();
        let pattern = ConstantArray::new(pattern, len).into_array();
        Ok(Like::try_new(arr, pattern, opts)?.into_array())
    }

    fn like(array: FSSTArray, pattern: &str) -> VortexResult<ArrayRef> {
        run_like(array, pattern, LikeOptions::default())
    }

    #[test]
    fn test_like_prefix() -> VortexResult<()> {
        let fsst = make_fsst(
            &[
                Some("http://example.com"),
                Some("http://test.org"),
                Some("ftp://files.net"),
                Some("http://vortex.dev"),
                Some("ssh://server.io"),
            ],
            Nullability::NonNullable,
        );
        let result = like(fsst, "http%")?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([true, true, false, true, false]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_prefix_with_nulls() -> VortexResult<()> {
        let fsst = make_fsst(
            &[Some("hello"), None, Some("help"), None, Some("goodbye")],
            Nullability::Nullable,
        );
        let result = like(fsst, "hel%")?; // spellchecker:disable-line
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([Some(true), None, Some(true), None, Some(false)]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_contains() -> VortexResult<()> {
        let fsst = make_fsst(
            &[
                Some("hello world"),
                Some("say hello"),
                Some("goodbye"),
                Some("hellooo"),
            ],
            Nullability::NonNullable,
        );
        let result = like(fsst, "%hello%")?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([true, true, false, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_contains_cross_symbol() -> VortexResult<()> {
        let fsst = make_fsst(
            &[
                Some("the quick brown fox jumps over the lazy dog"),
                Some("a short string"),
                Some("the lazy dog sleeps"),
                Some("no match"),
            ],
            Nullability::NonNullable,
        );
        let result = like(fsst, "%lazy dog%")?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([true, false, true, false]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_not_like_contains() -> VortexResult<()> {
        let fsst = make_fsst(
            &[Some("foobar_sdf"), Some("sdf_start"), Some("nothing")],
            Nullability::NonNullable,
        );
        let opts = LikeOptions {
            negated: true,
            case_folding: CaseFolding::Exact,
        };
        let result = run_like(fsst, "%sdf%", opts)?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([false, false, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_match_all() -> VortexResult<()> {
        let fsst = make_fsst(
            &[Some("abc"), Some(""), Some("xyz")],
            Nullability::NonNullable,
        );
        let result = like(fsst, "%")?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([true, true, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// Call `LikeKernel::like` directly on the FSSTArray and verify it
    /// returns `Some(...)` (i.e. the kernel handles it, rather than
    /// returning `None` which would mean "fall back to decompress").
    #[test]
    fn test_like_prefix_kernel_handles() -> VortexResult<()> {
        let fsst = make_fsst(
            &[Some("http://a.com"), Some("ftp://b.com")],
            Nullability::NonNullable,
        );
        let pattern = ConstantArray::new("http%", fsst.len()).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let fsst = fsst.as_view();
        let result = <FSST as LikeKernel>::like(fsst, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_some(), "FSST LikeKernel should handle prefix%");
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([true, false]),
            &mut ctx
        );
        Ok(())
    }

    /// Same direct-call check for the contains pattern `%needle%`.
    #[test]
    fn test_like_contains_kernel_handles() -> VortexResult<()> {
        let fsst = make_fsst(
            &[Some("hello world"), Some("goodbye")],
            Nullability::NonNullable,
        );
        let pattern = ConstantArray::new("%world%", fsst.len()).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let fsst = fsst.as_view();
        let result = <FSST as LikeKernel>::like(fsst, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_some(), "FSST LikeKernel should handle %needle%");
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([true, false]),
            &mut ctx
        );
        Ok(())
    }

    /// Patterns we can't handle should return `None` (fall back).
    #[test]
    fn test_like_kernel_falls_back_for_complex_pattern() -> VortexResult<()> {
        let fsst = make_fsst(&[Some("abc"), Some("def")], Nullability::NonNullable);
        let mut ctx = SESSION.create_execution_ctx();

        // Underscore wildcard -- not handled.
        let pattern = ConstantArray::new("a_c", fsst.len()).into_array();
        let fsst_v = fsst.as_view();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_none(), "underscore pattern should fall back");

        // Case-insensitive -- not handled.
        let pattern = ConstantArray::new("abc%", fsst.len()).into_array();
        let opts = LikeOptions {
            negated: false,
            case_folding: CaseFolding::UnicodeSimple,
        };
        let result = <FSST as LikeKernel>::like(fsst_v, &pattern, opts, &mut ctx)?;
        assert!(result.is_none(), "ilike should fall back");

        // Suffix patterns are still unsupported, even when the suffix is an escaped literal.
        let pattern = ConstantArray::new(r"%\%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_none(), "escaped suffix pattern should fall back");

        Ok(())
    }

    #[test]
    fn test_like_kernel_handles_escaped_prefix_and_contains() -> VortexResult<()> {
        let fsst = make_fsst(
            &[
                Some("%front"),
                Some("_front"),
                Some("\\front"),
                Some("middle%value"),
                Some("middle_value"),
                Some("middle\\value"),
                Some("front"),
            ],
            Nullability::NonNullable,
        );
        let fsst_v = fsst.as_view();
        let mut ctx = SESSION.create_execution_ctx();

        let pattern = ConstantArray::new(r"\%%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_some(), "escaped percent prefix should use FSST");
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([true, false, false, false, false, false, false]),
            &mut ctx
        );

        let pattern = ConstantArray::new(r"\_%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(
            result.is_some(),
            "escaped underscore prefix should use FSST"
        );
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([false, true, false, false, false, false, false]),
            &mut ctx
        );

        let pattern = ConstantArray::new(r"\\%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_some(), "escaped backslash prefix should use FSST");
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([false, false, true, false, false, false, false]),
            &mut ctx
        );

        let pattern = ConstantArray::new(r"%\%%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(result.is_some(), "escaped percent contains should use FSST");
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([true, false, false, true, false, false, false]),
            &mut ctx
        );

        let pattern = ConstantArray::new(r"%\_%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(
            result.is_some(),
            "escaped underscore contains should use FSST"
        );
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([false, true, false, false, true, false, false]),
            &mut ctx
        );

        let pattern = ConstantArray::new(r"%\\%", fsst.len()).into_array();
        let result =
            <FSST as LikeKernel>::like(fsst_v, &pattern, LikeOptions::default(), &mut ctx)?;
        assert!(
            result.is_some(),
            "escaped backslash contains should use FSST"
        );
        assert_arrays_eq!(
            result.unwrap(),
            BoolArray::from_iter([false, false, true, false, false, true, false]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_like_long_prefix_handled_by_flat_dfa() -> VortexResult<()> {
        let fsst = make_fsst(
            &[
                Some("abcdefghijklmn-tail"),
                Some("abcdefghijklmx-tail"),
                Some("abcdefghijklmn"),
            ],
            Nullability::NonNullable,
        );
        let pattern = "abcdefghijklmn%";

        let fsst = fsst.as_view();
        let direct = <FSST as LikeKernel>::like(
            fsst,
            &ConstantArray::new(pattern, fsst.len()).into_array(),
            LikeOptions::default(),
            &mut SESSION.create_execution_ctx(),
        )?;
        assert!(
            direct.is_some(),
            "14-byte prefixes are now handled by the flat prefix DFA"
        );
        assert_arrays_eq!(
            direct.unwrap(),
            BoolArray::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_long_contains_falls_back_but_still_matches() -> VortexResult<()> {
        let needle = "a".repeat(255);
        let matching = format!("xx{needle}yy");
        let non_matching = format!("xx{}byy", "a".repeat(254));
        let exact = needle.clone();
        let pattern = format!("%{needle}%");

        let fsst = make_fsst(
            &[Some(&matching), Some(&non_matching), Some(&exact)],
            Nullability::NonNullable,
        );

        let fsst_v = fsst.as_view();
        let direct = <FSST as LikeKernel>::like(
            fsst_v,
            &ConstantArray::new(pattern.as_str(), fsst.len()).into_array(),
            LikeOptions::default(),
            &mut SESSION.create_execution_ctx(),
        )?;
        assert!(
            direct.is_none(),
            "contains needles longer than 254 bytes exceed the DFA's u8 state space"
        );

        let result = like(fsst, &pattern)?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_like_contains_len_254_kernel_handles() -> VortexResult<()> {
        let needle = "a".repeat(254);
        let matching = format!("xx{needle}yy");
        let non_matching = format!("xx{}byy", "a".repeat(253));
        let pattern = format!("%{needle}%");

        let fsst = make_fsst(
            &[Some(&matching), Some(&non_matching), Some(needle.as_str())],
            Nullability::NonNullable,
        );

        let fsst = fsst.as_view();
        let direct = <FSST as LikeKernel>::like(
            fsst,
            &ConstantArray::new(pattern.as_str(), fsst.len()).into_array(),
            LikeOptions::default(),
            &mut SESSION.create_execution_ctx(),
        )?;
        assert!(
            direct.is_some(),
            "254-byte contains needle should stay on the DFA path"
        );
        assert_arrays_eq!(
            direct.unwrap(),
            BoolArray::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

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

    #[vortex_hegel::test(
        test_cases = 25,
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

        let mut ctx = SESSION.create_execution_ctx();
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
            .optimize_ctx(&SESSION)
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
                let row = matching_rows
                    [tc.draw(gs::integers::<usize>().max_value(matching_rows.len() - 1))];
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
                    case_folding: CaseFolding::Exact,
                },
                needle_len <= limit,
            )
        } else {
            let fallback_kind = tc.draw(gs::integers::<u8>().max_value(3));
            let (pattern, case_folding) = match fallback_kind {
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
                    (pattern, CaseFolding::Exact)
                }
                1 => {
                    // Suffix `%{core}` with non-empty literal core forces fallback.
                    let core_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(24));
                    (format!("%{}", draw_literals(core_len)), CaseFolding::Exact)
                }
                2 => {
                    // Exact match `{core}` without trailing `%` forces fallback.
                    let core_len = tc.draw(gs::integers::<usize>().max_value(24));
                    (draw_literals(core_len), CaseFolding::Exact)
                }
                _ => {
                    // Case-insensitive LIKE forces fallback even on prefix/contains shapes.
                    const FOLDINGS: [CaseFolding; 2] = [
                        CaseFolding::UnicodeSimple,
                        CaseFolding::UnicodeSimpleLower,
                    ];
                    let core_len = tc.draw(gs::integers::<usize>().max_value(24));
                    let core = draw_literals(core_len);
                    let pattern = if tc.draw(gs::booleans()) {
                        format!("%{core}%")
                    } else {
                        format!("{core}%")
                    };
                    (pattern, tc.draw(gs::sampled_from(&FOLDINGS)))
                }
            };
            (
                pattern,
                LikeOptions {
                    negated,
                    case_folding,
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
}
