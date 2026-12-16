// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compiled SQL LIKE patterns evaluated over UTF-8 byte slices.
//!
//! A [`LikePattern`] is compiled once per pattern and then evaluated per value. Patterns that
//! reduce to plain equality, prefix, suffix, or substring searches use direct byte comparisons
//! (with `memchr`'s SIMD substring search for the contains case); everything else falls back to
//! a regex translated from the LIKE pattern.
//!
//! The pattern grammar and its regex translation mirror the `arrow-string` LIKE kernels so that
//! results are identical to the previous Arrow-backed implementation: `%` matches any sequence
//! of characters (including across newlines), `_` matches exactly one character, and `\` escapes
//! the next character.

use memchr::memchr3;
use memchr::memmem::Finder;
use regex::bytes::Regex;
use regex::bytes::RegexBuilder;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::CaseFolding;

/// A LIKE pattern compiled for repeated evaluation against UTF-8 haystacks.
pub(crate) enum LikePattern {
    /// The pattern has no wildcards: plain byte equality.
    Eq(Vec<u8>),
    /// `prefix%`: byte prefix comparison.
    StartsWith(Vec<u8>),
    /// `%suffix`: byte suffix comparison.
    EndsWith(Vec<u8>),
    /// `%needle%`: SIMD substring search, along with the needle length.
    ///
    /// The searcher is boxed to keep this variant close in size to the others.
    Contains(Box<Finder<'static>>, usize),
    /// Equality ignoring ASCII case (`A..=Z` ↔ `a..=z`, non-ASCII literal).
    IEqAscii(Vec<u8>),
    /// Prefix comparison ignoring ASCII case (`A..=Z` ↔ `a..=z`, non-ASCII literal).
    IStartsWithAscii(Vec<u8>),
    /// Suffix comparison ignoring ASCII case (`A..=Z` ↔ `a..=z`, non-ASCII literal).
    IEndsWithAscii(Vec<u8>),
    /// Apply Unicode 1-to-1 `Simple_Lowercase_Mapping` (matching DuckDB's `utf8proc_tolower`)
    /// to each haystack row and match an exact pattern.
    SimpleLower(Box<LikePattern>),
    /// Everything else: the LIKE pattern translated to an anchored regex.
    Regex(Regex),
}

impl LikePattern {
    /// Compile `pattern` with `case_folding`.
    ///
    /// ASCII literals, prefixes, and suffixes that contain none of the folding mode's non-ASCII
    /// fold partners (`s`/`k` for [`CaseFolding::UnicodeSimple`], `i`/`k` for
    /// [`CaseFolding::UnicodeSimpleLower`]) use direct `eq_ignore_ascii_case` byte comparisons,
    /// which are exact on arbitrary UTF-8 haystacks without scanning or lowercasing rows.
    pub(crate) fn compile(pattern: &str, case_folding: CaseFolding) -> VortexResult<Self> {
        // A leading `%` cannot be escaped, but a trailing one is escaped by an unpaired `\`
        // before it, so prefixes and infixes must not end with one.
        let prefix = || pattern.strip_suffix('%').and_then(unescape_affix);
        let suffix = || pattern.strip_prefix('%').and_then(unescape);
        let infix = || {
            pattern
                .strip_prefix('%')
                .and_then(|pattern| pattern.strip_suffix('%'))
                .and_then(unescape_affix)
        };

        if case_folding == CaseFolding::Exact {
            return Ok(if let Some(literal) = unescape(pattern) {
                Self::Eq(literal)
            } else if let Some(prefix) = prefix() {
                Self::StartsWith(prefix)
            } else if let Some(suffix) = suffix() {
                Self::EndsWith(suffix)
            } else if let Some(infix) = infix() {
                let len = infix.len();
                Self::Contains(Box::new(Finder::new(&infix).into_owned()), len)
            } else {
                Self::Regex(regex_like(pattern, false)?)
            });
        }

        if let Some(literal) = unescape(pattern) {
            if is_alias_free_ascii(&literal, case_folding) {
                return Ok(Self::IEqAscii(literal));
            }
        } else if let Some(prefix) = prefix() {
            if is_alias_free_ascii(&prefix, case_folding) {
                return Ok(Self::IStartsWithAscii(prefix));
            }
        } else if let Some(suffix) = suffix()
            && is_alias_free_ascii(&suffix, case_folding)
        {
            return Ok(Self::IEndsWithAscii(suffix));
        }

        match case_folding {
            CaseFolding::Exact => unreachable!(),
            CaseFolding::UnicodeSimple => Ok(Self::Regex(regex_like(pattern, true)?)),
            CaseFolding::UnicodeSimpleLower => {
                // Simple lowercasing maps no character to `%`, `_`, or `\`, so lowercasing the
                // pattern preserves wildcards and escapes identically to DuckDB's `ILIKE`.
                let lowered = simple_lowercase_str(pattern);
                Ok(Self::SimpleLower(Box::new(Self::compile(
                    &lowered,
                    CaseFolding::Exact,
                )?)))
            }
        }
    }

    /// Evaluate this pattern against `haystack`, which must be valid UTF-8, using `scratch`
    /// to avoid per-row allocations when lowercasing is required.
    #[inline]
    pub(crate) fn matches(&self, haystack: &[u8], scratch: &mut Vec<u8>) -> bool {
        match self {
            Self::SimpleLower(inner) => {
                inner.matches_direct(simple_lowercase_bytes(haystack, scratch))
            }
            other => other.matches_direct(haystack),
        }
    }

    #[inline]
    fn matches_direct(&self, haystack: &[u8]) -> bool {
        match self {
            Self::Eq(needle) => needle == haystack,
            Self::StartsWith(needle) => {
                needle.len() <= haystack.len() && &haystack[..needle.len()] == needle.as_slice()
            }
            Self::EndsWith(needle) => {
                needle.len() <= haystack.len()
                    && &haystack[haystack.len() - needle.len()..] == needle.as_slice()
            }
            Self::Contains(finder, needle_len) => {
                haystack.len() >= *needle_len && finder.find(haystack).is_some()
            }
            Self::IEqAscii(needle) => haystack.eq_ignore_ascii_case(needle),
            Self::IStartsWithAscii(needle) => {
                needle.len() <= haystack.len()
                    && haystack[..needle.len()].eq_ignore_ascii_case(needle)
            }
            Self::IEndsWithAscii(needle) => {
                needle.len() <= haystack.len()
                    && haystack[haystack.len() - needle.len()..].eq_ignore_ascii_case(needle)
            }
            Self::Regex(regex) => regex.is_match(haystack),
            Self::SimpleLower(_) => unreachable!("lowered patterns wrap only exact patterns"),
        }
    }
}

/// Whether `bytes` is pure ASCII and contains none of the ASCII letters that can match a
/// non-ASCII codepoint under `case_folding` (`s`/`k` for `UnicodeSimple`, `i`/`k` for
/// `UnicodeSimpleLower`).
fn is_alias_free_ascii(bytes: &[u8], case_folding: CaseFolding) -> bool {
    let (a, b) = match case_folding {
        CaseFolding::Exact => return false,
        CaseFolding::UnicodeSimple => (b's', b'k'),
        CaseFolding::UnicodeSimpleLower => (b'i', b'k'),
    };
    bytes.iter().all(|&c| {
        c.is_ascii() && {
            let lo = c.to_ascii_lowercase();
            lo != a && lo != b
        }
    })
}

/// Unicode 1-to-1 `Simple_Lowercase_Mapping` for a single codepoint, matching `utf8proc_tolower`.
///
/// Unlike [`str::to_lowercase`], this never expands a codepoint into multiple characters (e.g.
/// `U+0130` `İ` maps to `'i'`, not `"i\u{0307}"`) and never applies context-dependent final sigma.
#[inline]
fn simple_lowercase_char(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

fn simple_lowercase_str(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(simple_lowercase_char(c));
        }
    }
    out
}

#[inline]
fn ascii_lowercase_bytes<'a>(haystack: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    if !haystack.iter().any(u8::is_ascii_uppercase) {
        return haystack;
    }
    scratch.clear();
    scratch.extend(haystack.iter().map(u8::to_ascii_lowercase));
    scratch.as_slice()
}

#[inline]
fn simple_lowercase_bytes<'a>(haystack: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    if haystack.is_ascii() {
        return ascii_lowercase_bytes(haystack, scratch);
    }
    scratch.clear();
    scratch.reserve(haystack.len());
    let mut buf = [0u8; 4];
    for chunk in haystack.utf8_chunks() {
        for c in chunk.valid().chars() {
            if c.is_ascii() {
                scratch.push((c as u8).to_ascii_lowercase());
            } else {
                let lower = simple_lowercase_char(c);
                scratch.extend_from_slice(lower.encode_utf8(&mut buf).as_bytes());
            }
        }
        scratch.extend_from_slice(chunk.invalid());
    }
    scratch.as_slice()
}

/// Returns the bytes `pattern` matches if it has no unescaped wildcards.
fn unescape(pattern: &str) -> Option<Vec<u8>> {
    unescape_with_trailing(pattern).map(|(literal, _)| literal)
}

/// Like [`unescape`], for a pattern that a `%` follows, which an unpaired trailing `\` would
/// escape.
fn unescape_affix(pattern: &str) -> Option<Vec<u8>> {
    unescape_with_trailing(pattern)
        .and_then(|(literal, trailing_backslash)| (!trailing_backslash).then_some(literal))
}

/// Resolves the escapes of a wildcard-free `pattern`, and reports whether it ends with an
/// unpaired `\`, which matches a literal backslash.
fn unescape_with_trailing(pattern: &str) -> Option<(Vec<u8>, bool)> {
    let mut remaining = pattern.as_bytes();
    let mut literal: Option<Vec<u8>> = None;
    while let Some(idx) = memchr3(b'%', b'_', b'\\', remaining) {
        if remaining[idx] != b'\\' {
            return None;
        }

        // Only escapes require rewriting; reject an earlier wildcard without allocating.
        let literal = literal.get_or_insert_with(|| Vec::with_capacity(pattern.len()));
        literal.extend_from_slice(&remaining[..idx]);
        remaining = &remaining[idx + 1..];
        let Some((&escaped, rest)) = remaining.split_first() else {
            literal.push(b'\\');
            return Some((std::mem::take(literal), true));
        };
        // Any UTF-8 continuation bytes are copied with the next literal span.
        literal.push(escaped);
        remaining = rest;
    }

    let mut literal = literal.unwrap_or_else(|| Vec::with_capacity(remaining.len()));
    literal.extend_from_slice(remaining);
    Some((literal, false))
}

/// Transforms a LIKE `pattern` into an equivalent anchored regex.
///
/// This is a port of the `arrow-string` translation so that pattern semantics are unchanged:
///
/// 1. `%` => `.*` (a leading/trailing `%` truncates the anchor instead, e.g. `%foo%` => `foo`
///    rather than `^.*foo.*$`);
/// 2. `_` => `.`;
/// 3. regex meta characters are escaped so they match literally;
/// 4. `\x` matches `x` literally (a trailing `\` matches a literal backslash).
///
/// The regex runs over the haystack bytes directly (`regex::bytes`) in Unicode mode, which
/// matches identically to a `&str` regex on valid UTF-8 input.
fn regex_like(pattern: &str, case_insensitive: bool) -> VortexResult<Regex> {
    let mut result = String::with_capacity(pattern.len() * 2);
    let mut chars_iter = pattern.chars().peekable();
    match chars_iter.peek() {
        // If the pattern starts with `%`, avoid starting the regex with a slow but
        // meaningless `^.*`.
        Some('%') => {
            chars_iter.next();
        }
        _ => result.push('^'),
    };

    while let Some(c) = chars_iter.next() {
        match c {
            '\\' => {
                match chars_iter.peek() {
                    Some(&next) => {
                        if regex_syntax::is_meta_character(next) {
                            result.push('\\');
                        }
                        result.push(next);
                        // Skip the next char as it is already appended.
                        chars_iter.next();
                    }
                    None => {
                        // A trailing backslash matches a literal backslash.
                        result.push('\\');
                        result.push('\\');
                    }
                }
            }
            '%' => result.push_str(".*"),
            '_' => result.push('.'),
            c => {
                if regex_syntax::is_meta_character(c) {
                    result.push('\\');
                }
                result.push(c);
            }
        }
    }
    // Instead of ending the regex with `.*$` and making it needlessly slow, just end it.
    if result.ends_with(".*") {
        result.pop();
        result.pop();
    } else {
        result.push('$');
    }
    RegexBuilder::new(&result)
        .case_insensitive(case_insensitive)
        .dot_matches_new_line(true)
        .build()
        .map_err(|e| vortex_err!("Unable to build regex from LIKE pattern: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn like(pattern: &str) -> LikePattern {
        LikePattern::compile(pattern, CaseFolding::Exact).unwrap()
    }

    fn matches(pattern: &LikePattern, haystack: &[u8]) -> bool {
        let mut scratch = Vec::new();
        pattern.matches(haystack, &mut scratch)
    }

    #[test]
    fn compile_fast_paths() {
        assert!(matches!(like("foo"), LikePattern::Eq(_)));
        assert!(matches!(like("foo%"), LikePattern::StartsWith(_)));
        assert!(matches!(like("%foo"), LikePattern::EndsWith(_)));
        assert!(matches!(like("%foo%"), LikePattern::Contains(..)));
        assert!(matches!(like("%"), LikePattern::StartsWith(_)));
        assert!(matches!(like("%%"), LikePattern::Contains(..)));
        assert!(matches!(like("f%o"), LikePattern::Regex(_)));
        assert!(matches!(like("f_o"), LikePattern::Regex(_)));
        for (pattern, hit, misses) in [
            ("foo", "foo", Some("foobar")),
            ("foo%", "foobar", Some("xfoo")),
            ("%foo", "xfoo", Some("foobar")),
            ("%foo%", "xfooy", Some("bar")),
            ("%", "", None),
            ("%%", "anything", None),
            ("f%o", "frodo", Some("frodo!")),
            ("f_o", "foo", Some("fooo")),
            (r"foo\%", "foo%", Some("foobar")),
        ] {
            let compiled = like(pattern);
            assert!(matches(&compiled, hit.as_bytes()), "{pattern}");
            if let Some(misses) = misses {
                assert!(!matches(&compiled, misses.as_bytes()), "{pattern}");
            }
        }
    }

    #[test]
    fn compile_escaped_fast_paths() {
        // Escaped wildcards are literal bytes, including an escaped final `%`.
        assert!(matches!(like(r"foo\%"), LikePattern::Eq(_)));
        assert!(matches!(like(r"a\_b%"), LikePattern::StartsWith(_)));
        assert!(matches!(like(r"%a\%b"), LikePattern::EndsWith(_)));
        assert!(matches!(like(r"%foo\%"), LikePattern::EndsWith(_)));
        assert!(matches!(like(r"%a\_b%"), LikePattern::Contains(..)));
    }

    #[test]
    fn fast_paths_agree_with_regex() {
        let patterns = [
            r"foo\%",
            r"a\_b%",
            r"%a\%b",
            r"%foo\%",
            r"%a\_b%",
            r"\\%",
            r"%\\",
            r"\\",
            r"\%%",
            r"%\%",
            r"\a%",
            r"%x\",
            r"\é%",
            "trailing\\",
        ];
        let haystacks = [
            "",
            "foo%",
            "foox",
            "a_b",
            "a_bc",
            "axbc",
            "xa%b",
            "xaxb",
            "xfoo%",
            "xa_by",
            "\\",
            "\\abc",
            "abc\\",
            "%",
            "%x",
            "ax",
            "x\\",
            "éa",
            "trailing\\",
        ];
        for pattern in patterns {
            let compiled = like(pattern);
            let regex = regex_like(pattern, false).unwrap();
            for haystack in haystacks {
                assert_eq!(
                    matches(&compiled, haystack.as_bytes()),
                    regex.is_match(haystack.as_bytes()),
                    "{pattern} on {haystack}"
                );
            }
        }
    }

    #[test]
    fn regex_translation() {
        let cases = [
            (r"%foobar%", "xfoobary", "foo"),
            (r"foo%bar", "foo\nbar", "xfoobar"),
            (r"foo_bar", "foo£bar", "fooxxbar"),
            (r"\%\_", "%_", "xx"),
            (r"\a", "a", "aa"),
            (r"\\%", r"\abc", "abc"),
            (r"\\a", r"\a", "a"),
            (r".", ".", "x"),
            (r"$", "$", "x"),
            (r"\\", r"\", ""),
        ];
        for (pattern, hit, misses) in cases {
            let regex = regex_like(pattern, false).unwrap();
            assert!(regex.is_match(hit.as_bytes()), "{pattern}");
            assert!(!regex.is_match(misses.as_bytes()), "{pattern}");
        }
    }

    #[test]
    fn matches_wildcards() {
        assert!(matches(&like("h_llo w%d"), b"hello world"));
        assert!(matches(&like("h_llo w%d"), "h\u{00a3}llo wd".as_bytes()));
        assert!(!matches(&like("h_llo w%d"), b"hxxllo world"));
        // `%` crosses newlines.
        assert!(matches(&like("hello%world"), b"hello\nworld"));
        // `_` matches exactly one character, of any width.
        assert!(matches(&like("_"), "\u{00a3}".as_bytes()));
        assert!(!matches(&like("_"), "\u{00a3}x".as_bytes()));
    }

    #[test]
    fn matches_escapes() {
        assert!(matches(&like(r"100\%"), b"100%"));
        assert!(!matches(&like(r"100\%"), b"100x"));
        assert!(matches(&like(r"a\_b"), b"a_b"));
        assert!(!matches(&like(r"a\_b"), b"axb"));
        // A trailing backslash matches a literal backslash.
        assert!(matches(&like("trailing\\"), b"trailing\\"));
    }

    #[test]
    fn matches_case_insensitive() {
        let unicode_simple =
            |pattern: &str| LikePattern::compile(pattern, CaseFolding::UnicodeSimple).unwrap();
        assert!(matches(&unicode_simple("hello%"), b"HELLO WORLD"));
        assert!(matches(&unicode_simple("%WORLD"), b"hello world"));
        // UnicodeSimple (DataFusion / regex): `k` matches Kelvin sign, `s` matches long s,
        // `i` does NOT match dotted capital I, and Greek sigma folds across all three forms.
        assert!(matches(&unicode_simple("k"), "\u{212a}".as_bytes()));
        assert!(matches(&unicode_simple("s"), "\u{017f}".as_bytes()));
        assert!(!matches(&unicode_simple("i"), "\u{0130}".as_bytes()));
        assert!(matches(&unicode_simple("\u{03c3}"), "\u{03a3}".as_bytes()));
        assert!(matches(&unicode_simple("\u{03c3}"), "\u{03c2}".as_bytes()));
        assert!(matches(&unicode_simple("\u{00b5}"), "\u{03bc}".as_bytes()));

        // UnicodeSimpleLower (DuckDB `utf8proc_tolower`): `k` matches Kelvin sign, `i` matches
        // dotted capital I (U+0130), `s` does NOT match long s (U+017F), and final sigma / micro
        // sign stay distinct from sigma / mu.
        let simple_lower =
            |pattern: &str| LikePattern::compile(pattern, CaseFolding::UnicodeSimpleLower).unwrap();
        assert!(matches(&simple_lower("hello%"), b"HELLO WORLD"));
        assert!(matches(&simple_lower("%WORLD%"), b"say hello world!"));
        assert!(matches(&simple_lower("k"), "\u{212a}".as_bytes()));
        assert!(matches(&simple_lower("\u{212a}"), b"K"));
        assert!(matches(&simple_lower("i"), "\u{0130}".as_bytes()));
        assert!(matches(&simple_lower("I"), "\u{0130}".as_bytes()));
        assert!(matches(&simple_lower("\u{0130}"), b"i"));
        assert!(matches(&simple_lower("_"), "\u{0130}".as_bytes()));
        assert!(!matches(&simple_lower("s"), "\u{017f}".as_bytes()));
        assert!(matches(&simple_lower("\u{03c3}"), "\u{03a3}".as_bytes()));
        assert!(!matches(&simple_lower("\u{03c3}"), "\u{03c2}".as_bytes()));
        assert!(!matches(&simple_lower("\u{00b5}"), "\u{03bc}".as_bytes()));
        assert!(matches(&simple_lower("\u{00df}"), "\u{1e9e}".as_bytes()));
        assert!(matches(&simple_lower("%caf\u{00e9}%"), "my CAF\u{00c9}!".as_bytes()));

        // Alias-free ASCII fast paths activate automatically without haystack scanning.
        for folding in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
            let compiled = |pattern: &str| LikePattern::compile(pattern, folding).unwrap();
            assert!(matches!(compiled("abc"), LikePattern::IEqAscii(_)));
            assert!(matches!(compiled("abc%"), LikePattern::IStartsWithAscii(_)));
            assert!(matches!(compiled("%abc"), LikePattern::IEndsWithAscii(_)));
            assert!(matches(&compiled("abc"), b"AbC"));
            assert!(matches(&compiled("abc%"), b"ABCDEF"));
            assert!(matches(&compiled("%def"), b"ABCDEF"));
            assert!(!matches(&compiled("abc"), b"AbCd"));
        }
        // Patterns containing alias letters avoid the ASCII-only fast path.
        assert!(!matches!(unicode_simple("ask"), LikePattern::IEqAscii(_)));
        assert!(!matches!(simple_lower("aim"), LikePattern::IEqAscii(_)));
    }
}
