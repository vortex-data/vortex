// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use onpair::search;
use onpair::search::ContainsScan;
use onpair::search::PrefixQuery;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::OnPair;
use crate::array::dict_view;
use crate::decode::collect_codes_window;

impl LikeKernel for OnPair {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(pattern_scalar) = pattern.as_constant() else {
            return Ok(None);
        };
        if options.case_insensitive {
            return Ok(None);
        }
        let Some(pattern) = pattern_scalar.as_utf8_opt().and_then(|s| s.value()) else {
            return Ok(None);
        };
        let Some(pattern) = Pattern::parse(pattern.as_bytes()) else {
            return Ok(None);
        };

        let len = array.len();
        let matches = match pattern {
            Pattern::Any => BitBuffer::new_set(len),
            Pattern::Equals(literal) => {
                let query = search::tokenize(&literal, dict_view(array, ctx)?);
                let window = collect_codes_window(array, ctx)?;
                BitBuffer::collect_bool(len, |i| search::equals(window.row(i), &query))
            }
            Pattern::StartsWith(literal) => {
                let query = PrefixQuery::new(&literal, dict_view(array, ctx)?);
                let window = collect_codes_window(array, ctx)?;
                BitBuffer::collect_bool(len, |i| search::starts_with(window.row(i), &query))
            }
            Pattern::Contains(literal) => {
                let window = collect_codes_window(array, ctx)?;
                // A pattern longer than the scan supports, or a dictionary it cannot
                // tokenize the pattern with, falls back to decoding.
                let Ok(scan) =
                    ContainsScan::new_sampled(&literal, dict_view(array, ctx)?, window.codes())
                else {
                    return Ok(None);
                };
                let mut rows = Vec::new();
                scan.scan(window.codes(), window.row_offsets(), &mut rows);
                BitBuffer::from_indices(len, rows)
            }
        };
        let matches = if options.negated { !matches } else { matches };

        let validity = array
            .validity()?
            .union_nullability(pattern_scalar.dtype().nullability());
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}

/// The LIKE patterns the kernel answers on the codes.
#[derive(Debug, PartialEq, Eq)]
enum Pattern {
    /// Only `%`: every value matches.
    Any,
    /// No wildcard: the value equals the literal.
    Equals(Vec<u8>),
    /// `literal%`.
    StartsWith(Vec<u8>),
    /// `%literal%`.
    Contains(Vec<u8>),
}

impl Pattern {
    /// Parses `pattern` as [`Like`](vortex_functions::like::Like) does: `%`
    /// matches any sequence, `\` escapes the next character, and a trailing `\` is a literal
    /// backslash. Returns `None` for patterns with `_`, a suffix, or more than one literal.
    fn parse(pattern: &[u8]) -> Option<Self> {
        let mut literal = Vec::with_capacity(pattern.len());
        let mut leading = false;
        let mut trailing = false;
        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'%' if literal.is_empty() => leading = true,
                b'%' => trailing = true,
                b'_' => return None,
                _ if trailing => return None,
                b'\\' => literal.push(bytes.next().unwrap_or(b'\\')),
                _ => literal.push(byte),
            }
        }
        match (leading, trailing) {
            (false, false) => Some(Self::Equals(literal)),
            (false, true) => Some(Self::StartsWith(literal)),
            (true, true) => Some(Self::Contains(literal)),
            (true, false) if literal.is_empty() => Some(Self::Any),
            (true, false) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::compute::conformance::hegel::draw_validity_for;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_functions::like::Like;
    use vortex_functions::like::LikeKernel;
    use vortex_functions::like::LikeOptions;
    use vortex_session::VortexSession;

    use super::Pattern;
    use crate::DEFAULT_CONFIG;
    use crate::OnPair;
    use crate::OnPairArray;
    use crate::compress::onpair_compress;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_functions::initialize(&session);
        crate::initialize(&session);
        session
    });

    const NEGATED: LikeOptions = LikeOptions {
        negated: true,
        case_insensitive: false,
    };

    fn values() -> VarBinArray {
        let rows = [
            Some("https://www.example.com/products/1"),
            None,
            Some("http://test.org/a%b_c\\d"),
            Some(""),
            Some("ftp://files.example.net"),
            Some("https://vortex.dev"),
            Some("https://www.example.com/users/7/profile"),
            Some("example"),
        ];
        VarBinArray::from_iter(
            rows.into_iter().cycle().take(64),
            DType::Utf8(Nullability::Nullable),
        )
    }

    fn compress(values: &VarBinArray) -> VortexResult<OnPairArray> {
        onpair_compress(
            values.as_array(),
            DEFAULT_CONFIG,
            &mut SESSION.create_execution_ctx(),
        )?
        .try_downcast::<OnPair>()
        .map_err(|array| vortex_err!("expected OnPair, got {}", array.encoding_id()))
    }

    fn kernel_like(
        array: &OnPairArray,
        pattern: &str,
        options: LikeOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        let pattern = ConstantArray::new(pattern, array.len()).into_array();
        <OnPair as LikeKernel>::like(
            array.as_view(),
            &pattern,
            options,
            &mut SESSION.create_execution_ctx(),
        )
    }

    fn decoded_like(
        values: ArrayRef,
        pattern: &str,
        options: LikeOptions,
    ) -> VortexResult<ArrayRef> {
        let pattern = ConstantArray::new(pattern, values.len()).into_array();
        Ok(Like::try_new(values, pattern, options)?.into_array())
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    fn like_matches_decoded(
        #[values(
            "https://www.example.com/products/1",
            "",
            "example",
            "missing",
            "https://%",
            "https://www.example.com/products/1%",
            "%example%",
            "%example.com/%",
            "%missing%",
            "%",
            "%%",
            "%%example%%",
            "%a\\%b\\_c\\\\d%",
            "http://test.org/a\\%b\\_c\\\\d",
            "http://test.org/a\\%b\\_c\\"
        )]
        pattern: &str,
        #[values(LikeOptions::default(), NEGATED)] options: LikeOptions,
    ) -> VortexResult<()> {
        let values = values();
        let array = compress(&values)?;
        let result = kernel_like(&array, pattern, options)?
            .ok_or_else(|| vortex_err!("the kernel declined {pattern:?}"))?;
        let expected = decoded_like(values.into_array(), pattern, options)?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case::suffix("%profile", LikeOptions::default())]
    #[case::underscore("http_%", LikeOptions::default())]
    #[case::two_literals("%example%users%", LikeOptions::default())]
    #[case::case_insensitive("example", LikeOptions { negated: false, case_insensitive: true })]
    fn like_declines(#[case] pattern: &str, #[case] options: LikeOptions) -> VortexResult<()> {
        let array = compress(&values())?;
        assert!(kernel_like(&array, pattern, options)?.is_none());
        Ok(())
    }

    /// A slice keeps the whole `codes` child, so its rows start past the first code.
    #[cfg_attr(miri, ignore)]
    #[rstest]
    fn like_on_sliced_array(
        #[values("example", "https://%", "%example%", "%")] pattern: &str,
    ) -> VortexResult<()> {
        let values = values();
        let array = compress(&values)?
            .into_array()
            .slice(5..37)?
            .optimize_ctx(&SESSION)?
            .try_downcast::<OnPair>()
            .map_err(|array| vortex_err!("expected OnPair, got {}", array.encoding_id()))?;
        let result = kernel_like(&array, pattern, LikeOptions::default())?
            .ok_or_else(|| vortex_err!("the kernel declined {pattern:?}"))?;
        let expected = decoded_like(
            values.into_array().slice(5..37)?,
            pattern,
            LikeOptions::default(),
        )?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    #[case("", Some(Pattern::Equals(b"".to_vec())))]
    #[case("a\\%", Some(Pattern::Equals(b"a%".to_vec())))]
    #[case("\\%a%", Some(Pattern::StartsWith(b"%a".to_vec())))]
    #[case("%%a\\_%%", Some(Pattern::Contains(b"a_".to_vec())))]
    #[case("%a\\", None)]
    #[case("%a\\\\%", Some(Pattern::Contains(b"a\\".to_vec())))]
    #[case("a\\", Some(Pattern::Equals(b"a\\".to_vec())))]
    #[case("%%%", Some(Pattern::Any))]
    #[case("a%b", None)]
    #[case("a\\_%", Some(Pattern::StartsWith(b"a_".to_vec())))]
    fn parse_pattern(#[case] pattern: &str, #[case] expected: Option<Pattern>) {
        assert_eq!(Pattern::parse(pattern.as_bytes()), expected);
    }

    fn escape_like_literal(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            if matches!(ch, '%' | '_' | '\\') {
                out.push('\\');
            }
            out.push(ch);
        }
        out
    }

    /// Differential property test for OnPair `Like` pushdown covering escaped `\%`/`\_`/`\\`,
    /// cross-symbol substring boundaries, 254-byte DFA state boundaries, sliced/nullable inputs,
    /// and negated/case-insensitive options against canonical `Utf8` `Like`.
    #[hegel::test(test_cases = 48, print_blob = true)]
    #[cfg_attr(miri, ignore)]
    fn test_onpair_like_hegel_differential(tc: TestCase) {
        const PIECES: [&str; 9] = [
            "",
            "https://example.com/",
            "a%b_c\\d",
            "users/42/profile",
            "%%",
            "__",
            "\\\\",
            "utf8_你好_",
            "0123456789abcdef0123456789abcdef",
        ];

        let mut ctx = SESSION.create_execution_ctx();
        let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(48));
        let nullability = if tc.draw(gs::booleans()) {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let validity = draw_validity_for(&tc, nullability, len);
        let mask = validity
            .execute_mask(len, &mut ctx)
            .vortex_expect("validity mask");

        let include_long = tc.draw(gs::integers::<u8>().max_value(3)) == 0;
        let long_base = "ab%cd_ef\\gh".repeat(26); // 286 bytes (> 254-byte DFA boundary)
        let rows: Vec<String> = (0..len)
            .map(|i| {
                if include_long && i == len / 2 {
                    format!("prefix_{long_base}_suffix")
                } else {
                    let parts = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
                    (0..parts)
                        .map(|_| tc.draw(gs::sampled_from(&PIECES)))
                        .collect()
                }
            })
            .collect();

        let canonical_raw = VarBinViewArray::from_iter(
            rows.iter()
                .enumerate()
                .map(|(i, s)| mask.value(i).then_some(s.as_str())),
            DType::Utf8(nullability),
        )
        .into_array();
        let encoded_raw = onpair_compress(&canonical_raw, DEFAULT_CONFIG, &mut ctx)
            .vortex_expect("onpair_compress");

        let (encoded, canonical) = if len > 1 && tc.draw(gs::booleans()) {
            let a = tc.draw(gs::integers::<usize>().max_value(len));
            let b = tc.draw(gs::integers::<usize>().max_value(len));
            let range = a.min(b)..a.max(b);
            (
                encoded_raw
                    .slice(range.clone())
                    .vortex_expect("slice onpair")
                    .optimize_ctx(&SESSION)
                    .vortex_expect("optimize slice"),
                canonical_raw.slice(range).vortex_expect("slice canonical"),
            )
        } else {
            (encoded_raw, canonical_raw)
        };

        // Pick a literal slice from an actual row (crossing token boundaries), an escaped
        // metacharacter sequence, or a ~254-byte boundary substring.
        let sample_row = &rows[tc.draw(gs::integers::<usize>().max_value(len - 1))];
        let pattern_branch = tc.draw(gs::integers::<u8>().max_value(6));
        let pattern_str = match pattern_branch {
            0 => "%".to_owned(),
            1 => {
                // Substring crossing arbitrary char boundaries of a corpus row.
                let chars: Vec<char> = sample_row.chars().collect();
                let sub: String = if chars.is_empty() {
                    String::new()
                } else {
                    let start = tc.draw(gs::integers::<usize>().max_value(chars.len()));
                    let end = tc.draw(
                        gs::integers::<usize>()
                            .min_value(start)
                            .max_value(chars.len()),
                    );
                    chars[start..end].iter().collect()
                };
                let escaped = escape_like_literal(&sub);
                match tc.draw(gs::integers::<u8>().max_value(3)) {
                    0 => escaped,
                    1 => format!("{escaped}%"),
                    2 => format!("%{escaped}%"),
                    _ => format!("%{escaped}"),
                }
            }
            2 => {
                // Around the 254-byte ContainsScan state limit (250..=260 bytes).
                let target_len = tc.draw(gs::integers::<usize>().min_value(250).max_value(260));
                let sub = &long_base[..target_len.min(long_base.len())];
                format!("%{}%", escape_like_literal(sub))
            }
            3 => {
                // Explicit escaped metacharacters + trailing backslash edge cases.
                tc.draw(gs::sampled_from(&[
                    "%\\%_%",
                    "%\\_%",
                    "%\\\\%",
                    "a\\%b\\_c\\\\d%",
                    "%a\\",
                    "a\\",
                ]))
                .to_owned()
            }
            4 => format!(
                "{}%{}",
                escape_like_literal("https"),
                escape_like_literal("profile")
            ),
            5 => "a_b%".to_owned(),
            _ => escape_like_literal(sample_row),
        };

        let pat_nullability = if tc.draw(gs::booleans()) {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let is_null_pat = pat_nullability == Nullability::Nullable
            && tc.draw(gs::integers::<u8>().max_value(5)) == 0;
        let pat_scalar = if is_null_pat {
            Scalar::null(DType::Utf8(Nullability::Nullable))
        } else {
            Scalar::utf8(pattern_str.clone(), pat_nullability)
        };
        let pat_arr = ConstantArray::new(pat_scalar, encoded.len()).into_array();
        let options = LikeOptions {
            negated: tc.draw(gs::booleans()),
            case_insensitive: tc.draw(gs::booleans()),
        };

        let expected = Like::try_new(canonical, pat_arr.clone(), options)
            .vortex_expect("canonical like")
            .into_array();
        let actual = Like::try_new(encoded.clone(), pat_arr.clone(), options)
            .vortex_expect("onpair like")
            .into_array();
        assert_arrays_eq!(&actual, &expected, &mut ctx);
        assert_arrays_eq!(
            actual.optimize_ctx(&SESSION).vortex_expect("optimize like"),
            &expected,
            &mut ctx
        );

        if let Some(onpair_view) = encoded.as_opt::<OnPair>() {
            let kernel_out = <OnPair as LikeKernel>::like(onpair_view, &pat_arr, options, &mut ctx)
                .vortex_expect("like kernel");
            if !options.case_insensitive && !is_null_pat {
                match Pattern::parse(pattern_str.as_bytes()) {
                    Some(Pattern::Any | Pattern::Equals(_) | Pattern::StartsWith(_)) => {
                        let kernel_out = kernel_out
                            .vortex_expect("OnPair LikeKernel should push down parsed pattern");
                        assert_arrays_eq!(kernel_out, &expected, &mut ctx);
                    }
                    Some(Pattern::Contains(lit))
                        if pattern_branch == 2
                            && include_long
                            && !lit.is_empty()
                            && lit.len() <= 254 =>
                    {
                        let kernel_out = kernel_out.vortex_expect(
                            "OnPair LikeKernel should push down <= 254-byte ContainsScan",
                        );
                        assert_arrays_eq!(kernel_out, &expected, &mut ctx);
                    }
                    Some(Pattern::Contains(_)) => {
                        if let Some(kernel_out) = kernel_out {
                            assert_arrays_eq!(kernel_out, &expected, &mut ctx);
                        }
                    }
                    None => {
                        assert!(kernel_out.is_none());
                    }
                }
            } else if let Some(kernel_out) = kernel_out {
                assert_arrays_eq!(kernel_out, &expected, &mut ctx);
            }
        }
    }
}
