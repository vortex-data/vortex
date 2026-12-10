// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use onpair::DictionaryView;
use onpair::search;
use onpair::search::ContainsScan;
use onpair::search::PrefixQuery;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::OnPair;
use crate::array::dict_parts;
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
        let Some(pattern) = pattern_scalar.as_utf8_opt().and_then(|s| s.value()) else {
            return Ok(None);
        };
        let Some(pattern) = Pattern::parse(pattern.as_bytes()) else {
            return Ok(None);
        };

        let len = array.len();
        let matches = if options.case_insensitive {
            let (dict_bytes, dict_offsets, dict) = dict_parts(array, ctx)?;
            match pattern {
                Pattern::Any => BitBuffer::new_set(len),
                Pattern::Equals(literal) => {
                    if !literal.is_ascii() {
                        return Ok(None);
                    }
                    let window = collect_codes_window(array, ctx)?;
                    let special = SpecialFoldTokens::new(&literal, dict_bytes, dict_offsets);
                    let mut out = BitBufferMut::new_unset(len);
                    for i in 0..len {
                        match row_eq_ignore_ascii_case(window.row(i), &literal, dict, &special) {
                            Some(true) => out.set(i),
                            Some(false) => {}
                            None => return Ok(None),
                        }
                    }
                    out.freeze()
                }
                Pattern::StartsWith(literal) => {
                    if !literal.is_ascii() {
                        return Ok(None);
                    }
                    let window = collect_codes_window(array, ctx)?;
                    let special = SpecialFoldTokens::new(&literal, dict_bytes, dict_offsets);
                    let mut out = BitBufferMut::new_unset(len);
                    for i in 0..len {
                        match row_starts_with_ignore_ascii_case(
                            window.row(i),
                            &literal,
                            dict,
                            &special,
                        ) {
                            Some(true) => out.set(i),
                            Some(false) => {}
                            None => return Ok(None),
                        }
                    }
                    out.freeze()
                }
                Pattern::Contains(literal) => {
                    if literal.is_empty() {
                        BitBuffer::new_set(len)
                    } else if literal.len() > 254 || !literal.is_ascii() {
                        return Ok(None);
                    } else {
                        let window = collect_codes_window(array, ctx)?;
                        let matcher =
                            AsciiIContainsMatcher::new(&literal, dict_bytes, dict_offsets);
                        let mut out = BitBufferMut::new_unset(len);
                        let mut scratch = Vec::new();
                        if !matcher.has_fallback {
                            for i in 0..len {
                                if matcher.matches_no_fallback(window.row(i), dict) {
                                    out.set(i);
                                }
                            }
                        } else {
                            for i in 0..len {
                                match matcher.matches(window.row(i), dict) {
                                    Some(true) => out.set(i),
                                    Some(false) => {}
                                    None => {
                                        // Only decode this single row to check whether it actually
                                        // contains U+017F (`C5 BF`) or U+212A (`E2 84 AA`), avoiding
                                        // a full-chunk fallback on ordinary non-ASCII UTF-8 rows.
                                        scratch.clear();
                                        for &code in window.row(i) {
                                            scratch.extend_from_slice(dict.token(code));
                                        }
                                        if (matcher.has_s
                                            && scratch.windows(2).any(|w| w == [0xC5, 0xBF]))
                                            || (matcher.has_k
                                                && scratch
                                                    .windows(3)
                                                    .any(|w| w == [0xE2, 0x84, 0xAA]))
                                        {
                                            return Ok(None);
                                        }
                                        if ascii_icontains_slice(&scratch, &matcher.lower) {
                                            out.set(i);
                                        }
                                    }
                                }
                            }
                        }
                        out.freeze()
                    }
                }
            }
        } else {
            match pattern {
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
            }
        };
        let matches = if options.negated { !matches } else { matches };

        let validity = array
            .validity()?
            .union_nullability(pattern_scalar.dtype().nullability());
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}

/// Sentinel state in `AsciiIContainsMatcher::base` marking a dictionary token that contains
/// a UTF-8 byte which could form U+017F (`ſ`, `C5 BF`) or U+212A (`K`, `E2 84 AA`).
pub(super) const FALLBACK_STATE: u8 = u8::MAX;

/// Marks dictionary tokens that may participate in a non-ASCII Unicode simple case-fold of an
/// ASCII pattern (only `'s'` -> U+017F `C5 BF` and `'k'` -> U+212A `E2 84 AA`).
struct SpecialFoldTokens {
    is_special: Vec<bool>,
}

impl SpecialFoldTokens {
    fn new(literal: &[u8], dict_bytes: &[u8], dict_offsets: &[u32]) -> Self {
        let has_s = literal.iter().any(|b| b.eq_ignore_ascii_case(&b's'));
        let has_k = literal.iter().any(|b| b.eq_ignore_ascii_case(&b'k'));
        let num_tokens = dict_offsets.len().saturating_sub(1);
        let mark_s = has_s && memchr::memchr(0xC5, dict_bytes).is_some();
        let mark_k = has_k && memchr::memchr(0x84, dict_bytes).is_some();
        if !mark_s && !mark_k {
            return Self {
                is_special: Vec::new(),
            };
        }
        let mut is_special = vec![false; num_tokens];
        let mut mark_byte = |needle: u8| {
            let mut tok_id = 0usize;
            for pos in memchr::memchr_iter(needle, dict_bytes) {
                while tok_id + 1 < num_tokens && dict_offsets[tok_id + 1] as usize <= pos {
                    tok_id += 1;
                }
                if tok_id < num_tokens {
                    is_special[tok_id] = true;
                }
            }
        };
        if mark_s {
            mark_byte(0xC5);
        }
        if mark_k {
            mark_byte(0x84);
        }
        Self { is_special }
    }

    #[inline]
    fn contains(&self, code: u16) -> bool {
        !self.is_special.is_empty() && self.is_special[code as usize]
    }
}

/// Returns `Some(matched)` when ASCII case-insensitive equality is exact for `codes`, or `None`
/// if a row contains a special Unicode fold byte requiring full regex fallback.
fn row_eq_ignore_ascii_case<D: DictionaryView>(
    codes: &[u16],
    literal: &[u8],
    dict: D,
    special: &SpecialFoldTokens,
) -> Option<bool> {
    let mut pos = 0usize;
    for &code in codes {
        if special.contains(code) {
            return None;
        }
        let tok = dict.token(code);
        let end = pos + tok.len();
        if end > literal.len() || !tok.eq_ignore_ascii_case(&literal[pos..end]) {
            return Some(false);
        }
        pos = end;
    }
    Some(pos == literal.len())
}

fn row_starts_with_ignore_ascii_case<D: DictionaryView>(
    codes: &[u16],
    prefix: &[u8],
    dict: D,
    special: &SpecialFoldTokens,
) -> Option<bool> {
    let mut pos = 0usize;
    for &code in codes {
        if pos >= prefix.len() {
            return Some(true);
        }
        if special.contains(code) {
            return None;
        }
        let tok = dict.token(code);
        let cmp_len = tok.len().min(prefix.len() - pos);
        if !tok[..cmp_len].eq_ignore_ascii_case(&prefix[pos..pos + cmp_len]) {
            return Some(false);
        }
        pos += cmp_len;
    }
    Some(pos >= prefix.len())
}

/// Sentinel in `first_lower` for a zero-length dictionary token (never matches any ASCII byte).
pub(super) const EMPTY_FIRST_BYTE: u8 = u8::MAX;

/// Token-level ASCII case-insensitive KMP matcher over compressed OnPair codes.
///
/// Precomputes `base[token]` (the KMP state reached from state 0 after scanning `token`) using
/// SIMD `memchr2` over the contiguous dictionary byte blob so only tokens containing the
/// pattern's first byte are examined. State-0 codes (>95% of all codes) execute as a 4-way
/// unrolled L1-cached byte lookup with zero decompression, and non-zero states check
/// `first_lower[token]` in L1 to skip `dict.token()` loads on ~95% of continuations.
struct AsciiIContainsMatcher {
    lower: Vec<u8>,
    fail: Vec<u8>,
    base: Vec<u8>,
    first_lower: Vec<u8>,
    accept: u8,
    has_fallback: bool,
    has_s: bool,
    has_k: bool,
}

impl AsciiIContainsMatcher {
    fn new(literal: &[u8], dict_bytes: &[u8], dict_offsets: &[u32]) -> Self {
        let lower: Vec<u8> = literal.iter().map(u8::to_ascii_lowercase).collect();
        let m = lower.len();
        let accept = m as u8;
        let has_s = lower.contains(&b's');
        let has_k = lower.contains(&b'k');

        let mut fail = vec![0u8; m];
        let mut k = 0usize;
        for i in 1..m {
            while k > 0 && lower[k] != lower[i] {
                k = fail[k - 1] as usize;
            }
            if lower[k] == lower[i] {
                k += 1;
            }
            fail[i] = k as u8;
        }

        let num_tokens = dict_offsets.len().saturating_sub(1);
        let mut base = vec![0u8; num_tokens];
        let mut first_lower = vec![EMPTY_FIRST_BYTE; num_tokens];
        for id in 0..num_tokens {
            let start = dict_offsets[id] as usize;
            let end = dict_offsets[id + 1] as usize;
            if start < end {
                first_lower[id] = dict_bytes[start].to_ascii_lowercase();
            }
        }

        let mut has_fallback = false;
        // Every UTF-8 encoding of U+017F (`C5 BF`) contains `0xBF`, and every U+212A (`E2 84 AA`)
        // contains `0xAA`. Marking only those tokens keeps false-positive per-row checks minimal.
        let mark_s = has_s && memchr::memchr(0xBF, dict_bytes).is_some();
        let mark_k = has_k && memchr::memchr(0xAA, dict_bytes).is_some();
        if mark_s || mark_k {
            has_fallback = true;
            let mut mark_byte = |needle: u8| {
                let mut tok_id = 0usize;
                for pos in memchr::memchr_iter(needle, dict_bytes) {
                    while tok_id + 1 < num_tokens && dict_offsets[tok_id + 1] as usize <= pos {
                        tok_id += 1;
                    }
                    if tok_id < num_tokens {
                        base[tok_id] = FALLBACK_STATE;
                    }
                }
            };
            if mark_s {
                mark_byte(0xBF);
            }
            if mark_k {
                mark_byte(0xAA);
            }
        }

        // Only tokens containing the pattern's first byte (case-insensitively) can transition out
        // of KMP state 0. Scan the contiguous dictionary blob with SIMD memchr2 and map hits to
        // token IDs in a single forward pass over `dict_offsets`.
        let first_lo = lower[0];
        let first_hi = first_lo.to_ascii_uppercase();
        let mut tok_id = 0usize;
        let mut last_processed = usize::MAX;
        let mut process_pos = |pos: usize| {
            while tok_id + 1 < num_tokens && dict_offsets[tok_id + 1] as usize <= pos {
                tok_id += 1;
            }
            if tok_id >= num_tokens || tok_id == last_processed || base[tok_id] == FALLBACK_STATE {
                return;
            }
            last_processed = tok_id;
            let start = dict_offsets[tok_id] as usize;
            let end = dict_offsets[tok_id + 1] as usize;
            // Start at `pos` (first occurrence of `first_lo`/`first_hi` in this token).
            let mut s = 0usize;
            for &b in &dict_bytes[pos..end] {
                let lb = b.to_ascii_lowercase();
                while s > 0 && lb != lower[s] {
                    s = fail[s - 1] as usize;
                }
                if lb == lower[s] {
                    s += 1;
                    if s == m {
                        break;
                    }
                }
            }
            debug_assert!(start <= pos && pos < end);
            base[tok_id] = s as u8;
        };

        if first_lo == first_hi {
            for pos in memchr::memchr_iter(first_lo, dict_bytes) {
                process_pos(pos);
            }
        } else {
            for pos in memchr::memchr2_iter(first_lo, first_hi, dict_bytes) {
                process_pos(pos);
            }
        }

        Self {
            lower,
            fail,
            base,
            first_lower,
            accept,
            has_fallback,
            has_s,
            has_k,
        }
    }

    /// Fast path when no dictionary token contains special Unicode fold bytes (`has_fallback == false`).
    #[inline]
    fn matches_no_fallback<D: DictionaryView>(&self, codes: &[u16], dict: D) -> bool {
        let base = self.base.as_slice();
        let first_lower = self.first_lower.as_slice();
        let lower = self.lower.as_slice();
        let fail = self.fail.as_slice();
        let accept = self.accept;

        let n = codes.len();
        let mut idx = 0usize;
        while idx < n {
            // 4-way unrolled state-0 skip: >95% of tokens have `base[code] == 0`.
            while idx + 4 <= n {
                let b0 = base[codes[idx] as usize];
                let b1 = base[codes[idx + 1] as usize];
                let b2 = base[codes[idx + 2] as usize];
                let b3 = base[codes[idx + 3] as usize];
                if (b0 | b1 | b2 | b3) == 0 {
                    idx += 4;
                    continue;
                }
                break;
            }
            let mut s = 0u8;
            while idx < n {
                s = base[codes[idx] as usize];
                idx += 1;
                if s != 0 {
                    break;
                }
            }
            if s == 0 {
                return false;
            }
            if s == accept {
                return true;
            }
            while s > 0 && idx < n {
                let code = codes[idx];
                idx += 1;
                let fl = first_lower[code as usize];
                if fail[(s - 1) as usize] == 0
                    && fl != EMPTY_FIRST_BYTE
                    && fl != lower[s as usize]
                {
                    // First byte of `code` mismatches `lower[s]` and KMP falls directly back to
                    // state 0, so scanning `code` produces `base[code]` without touching `dict`.
                    s = base[code as usize];
                    if s == accept {
                        return true;
                    }
                    continue;
                }
                let tok = dict.token(code);
                for &b in tok {
                    let lb = b.to_ascii_lowercase();
                    while s > 0 && lb != lower[s as usize] {
                        s = fail[(s - 1) as usize];
                    }
                    if lb == lower[s as usize] {
                        s += 1;
                        if s == accept {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn matches<D: DictionaryView>(&self, codes: &[u16], dict: D) -> Option<bool> {
        let base = self.base.as_slice();
        let first_lower = self.first_lower.as_slice();
        let lower = self.lower.as_slice();
        let fail = self.fail.as_slice();
        let accept = self.accept;

        let n = codes.len();
        let mut idx = 0usize;
        while idx < n {
            while idx + 4 <= n {
                let b0 = base[codes[idx] as usize];
                let b1 = base[codes[idx + 1] as usize];
                let b2 = base[codes[idx + 2] as usize];
                let b3 = base[codes[idx + 3] as usize];
                if (b0 | b1 | b2 | b3) == 0 {
                    idx += 4;
                    continue;
                }
                break;
            }
            let mut s = 0u8;
            while idx < n {
                s = base[codes[idx] as usize];
                idx += 1;
                if s != 0 {
                    break;
                }
            }
            if s == 0 {
                return Some(false);
            }
            if s == accept {
                return Some(true);
            }
            if s == FALLBACK_STATE {
                return None;
            }
            while s > 0 && idx < n {
                let code = codes[idx];
                idx += 1;
                let b = base[code as usize];
                if b == FALLBACK_STATE {
                    return None;
                }
                let fl = first_lower[code as usize];
                if fail[(s - 1) as usize] == 0
                    && fl != EMPTY_FIRST_BYTE
                    && fl != lower[s as usize]
                {
                    s = b;
                    if s == accept {
                        return Some(true);
                    }
                    continue;
                }
                let tok = dict.token(code);
                for &byte in tok {
                    let lb = byte.to_ascii_lowercase();
                    while s > 0 && lb != lower[s as usize] {
                        s = fail[(s - 1) as usize];
                    }
                    if lb == lower[s as usize] {
                        s += 1;
                        if s == accept {
                            return Some(true);
                        }
                    }
                }
            }
        }
        Some(false)
    }
}

/// Simple ASCII case-insensitive substring check used only on the rare per-row fallback path.
pub(super) fn ascii_icontains_slice(haystack: &[u8], lower_needle: &[u8]) -> bool {
    let m = lower_needle.len();
    if m == 0 {
        return true;
    }
    if haystack.len() < m {
        return false;
    }
    let first_lo = lower_needle[0];
    let first_hi = first_lo.to_ascii_uppercase();
    let last_start = haystack.len() - m;
    let mut pos = 0usize;
    while pos <= last_start {
        let found = if first_lo == first_hi {
            memchr::memchr(first_lo, &haystack[pos..=last_start])
        } else {
            memchr::memchr2(first_lo, first_hi, &haystack[pos..=last_start])
        };
        let Some(rel) = found else {
            return false;
        };
        let start = pos + rel;
        if haystack[start..start + m].eq_ignore_ascii_case(lower_needle) {
            return true;
        }
        pos = start + 1;
    }
    false
}

/// The LIKE patterns the kernel answers on the codes.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Pattern {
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
    pub(super) fn parse(pattern: &[u8]) -> Option<Self> {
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

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::optimizer::ArrayOptimizer;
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
    #[case::non_ascii_case_insensitive("%café%", LikeOptions { negated: false, case_insensitive: true })]
    fn like_declines(#[case] pattern: &str, #[case] options: LikeOptions) -> VortexResult<()> {
        let array = compress(&values())?;
        assert!(kernel_like(&array, pattern, options)?.is_none());
        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case::equals("EXAMPLE")]
    #[case::prefix("HTTPS://EXAMPLE.COM/%")]
    #[case::contains("%EXAMPLE.COM/USERS/%")]
    #[case::contains_short("%USERS%")]
    #[case::contains_missing("%NONEXISTENT%")]
    fn ilike_matches_decoded(
        #[case] pattern: &str,
        #[values(false, true)] negated: bool,
    ) -> VortexResult<()> {
        let values = values();
        let array = compress(&values)?;
        let options = LikeOptions {
            negated,
            case_insensitive: true,
        };
        let result = kernel_like(&array, pattern, options)?
            .ok_or_else(|| vortex_err!("expected OnPair ILIKE kernel to handle {pattern:?}"))?;
        let expected = decoded_like(values.into_array(), pattern, options)?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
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
}
