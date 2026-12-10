// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused multi-pattern `OR` of ASCII `ILIKE '%literal%'` predicates over compressed [`OnPair`]
//! arrays.
//!
//! Queries such as `input ILIKE p1 OR output ILIKE p1 OR input ILIKE p2 OR output ILIKE p2 ...`
//! arrive as a left-associative tree of `Boolean(Or)` nodes whose leaves are `ScalarFn(Like)`.
//! Registering an execute-parent kernel on `(Boolean.id(), Like.id())` intercepts the outermost
//! `Boolean(Or)`, groups all ASCII `ILIKE '%literal%'` leaves targeting the same `OnPair` array,
//! unpacks each column's `u16` codes once, and scans up to 6 patterns per pass using a single
//! 4 KiB L1 `any_base[token]` bitmask while skipping rows already matched by smaller columns.

use onpair::DictionaryView;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_functions::like::Like;
use vortex_functions::like::LikeOptions;

use crate::OnPair;
use crate::OnPairArraySlotsExt;
use crate::array::dict_parts;
use crate::compute::like::EMPTY_FIRST_BYTE;
use crate::compute::like::Pattern;
use crate::compute::like::ascii_icontains_slice;
use crate::decode::collect_codes_window;

/// Maximum number of patterns fused into a single 1-byte `any_base[token]` pass.
///
/// Bits `0..6` mark tokens that advance each pattern out of KMP state 0; bit 6 marks an instant
/// full-token match; bit 7 marks a Unicode fold fallback token (`0xBF` / `0xAA`).
const MAX_BATCH: usize = 6;
const PATTERN_BITS_MASK: u8 = (1u8 << MAX_BATCH) - 1;
const INSTANT_MATCH_BIT: u8 = 1u8 << 6;
const FALLBACK_BIT: u8 = 1u8 << 7;

struct OnPairGroup {
    onpair: ArrayRef,
    patterns: Vec<Vec<u8>>,
    nullable: bool,
}

/// Parent execution kernel for `(Boolean.id(), Like.id())` that fuses multi-pattern `OR` trees of
/// ASCII `ILIKE '%literal%'` over compressed [`OnPair`] columns.
pub(crate) fn onpair_multi_ilike_or(
    _child: &ArrayRef,
    parent: &ArrayRef,
    _child_idx: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(parent_fn) = parent.as_opt::<ScalarFn>() else {
        return Ok(None);
    };
    let Some(op) = parent_fn.scalar_fn().as_opt::<Boolean>() else {
        return Ok(None);
    };
    if *op != BooleanOperator::Or {
        return Ok(None);
    }

    let len = parent.len();
    if len == 0 {
        return Ok(None);
    }

    let mut leaves = Vec::new();
    flatten_or_leaves(parent, &mut leaves);
    if leaves.len() < 2 {
        return Ok(None);
    }

    let mut groups: Vec<OnPairGroup> = Vec::new();
    let mut remaining: Vec<ArrayRef> = Vec::new();

    for leaf in leaves {
        if let Some((onpair, literal, leaf_nullable)) = extract_onpair_icontains(&leaf) {
            if let Some(group) = groups
                .iter_mut()
                .find(|g| ArrayRef::ptr_eq(&g.onpair, &onpair))
            {
                if !group
                    .patterns
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&literal))
                {
                    group.patterns.push(literal);
                }
                group.nullable |= leaf_nullable;
            } else {
                groups.push(OnPairGroup {
                    onpair,
                    patterns: vec![literal],
                    nullable: leaf_nullable,
                });
            }
        } else {
            remaining.push(leaf);
        }
    }

    // Only engage when at least one OnPair column fuses >= 2 patterns; single-pattern OR trees
    // stay on the normal single-pattern kernel + Kleene short-circuit path.
    if !groups.iter().any(|g| g.patterns.len() >= 2) {
        return Ok(None);
    }

    // Scan smaller OnPair columns first (e.g., `input` before `output`) so matched rows skip
    // larger columns with zero allocation.
    groups.sort_by_key(|g| {
        g.onpair
            .as_opt::<OnPair>()
            .map_or(usize::MAX, |op| op.codes().len())
    });

    let group_nullable = groups.iter().any(|g| g.nullable);
    let mut acc_true = BitBufferMut::new_unset(len);
    let mut acc_has_null = BitBufferMut::new_unset(len);
    let mut matched_count = 0usize;
    let mut scratch = Vec::new();

    for group in &groups {
        if matched_count == len {
            break;
        }
        let Some(onpair_view) = group.onpair.as_opt::<OnPair>() else {
            return Ok(None);
        };
        let valid = onpair_view.validity()?.execute_mask(len, ctx)?;
        if valid.all_false() {
            if group_nullable {
                for row_i in 0..len {
                    if !acc_true.value(row_i) {
                        acc_has_null.set(row_i);
                    }
                }
            }
            continue;
        }

        let (dict_bytes, dict_offsets, dict) = dict_parts(onpair_view, ctx)?;
        let window = collect_codes_window(onpair_view, ctx)?;
        let first_lower = build_first_lower(dict_bytes, dict_offsets);

        for chunk in group.patterns.chunks(MAX_BATCH) {
            if matched_count == len {
                break;
            }
            let matcher = MultiAsciiIContainsMatcher::new(chunk, dict_bytes, dict_offsets);
            for row_i in 0..len {
                if acc_true.value(row_i) {
                    continue;
                }
                if !valid.value(row_i) {
                    if group_nullable {
                        acc_has_null.set(row_i);
                    }
                    continue;
                }
                let row_codes = window.row(row_i);
                match matcher.matches_row(row_codes, &first_lower, dict) {
                    Some(true) => {
                        acc_true.set(row_i);
                        matched_count += 1;
                    }
                    Some(false) => {}
                    None => {
                        // Rare per-row fallback when a token contains `0xBF` / `0xAA`.
                        scratch.clear();
                        for &code in row_codes {
                            scratch.extend_from_slice(dict.token(code));
                        }
                        if (matcher.has_s && scratch.windows(2).any(|w| w == [0xC5, 0xBF]))
                            || (matcher.has_k
                                && scratch.windows(3).any(|w| w == [0xE2, 0x84, 0xAA]))
                        {
                            return Ok(None);
                        }
                        if matcher
                            .lower
                            .iter()
                            .any(|pat| ascii_icontains_slice(&scratch, pat))
                        {
                            acc_true.set(row_i);
                            matched_count += 1;
                        }
                    }
                }
            }
        }
    }

    let parent_nullability = parent.dtype().nullability();
    if matched_count == len {
        return Ok(Some(
            ConstantArray::new(Scalar::bool(true, parent_nullability), len).into_array(),
        ));
    }

    let group_bits = acc_true.freeze();
    let group_validity = if group_nullable || (remaining.is_empty() && parent_nullability.is_nullable()) {
        let mut valid_buf = BitBufferMut::new_set(len);
        if group_nullable {
            let has_null = acc_has_null.freeze();
            for row_i in 0..len {
                if !group_bits.value(row_i) && has_null.value(row_i) {
                    valid_buf.unset(row_i);
                }
            }
        }
        Validity::from(valid_buf.freeze())
    } else {
        Validity::NonNullable
    };

    let mut result = BoolArray::new(group_bits, group_validity).into_array();
    for leaf in remaining {
        result = result.boolean(leaf, BooleanOperator::Or)?;
    }
    if result.dtype() != parent.dtype() {
        result = result.cast(parent.dtype().clone())?;
    }
    Ok(Some(result))
}

fn flatten_or_leaves(array: &ArrayRef, out: &mut Vec<ArrayRef>) {
    if let Some(sfn) = array.as_opt::<ScalarFn>()
        && sfn
            .scalar_fn()
            .as_opt::<Boolean>()
            .is_some_and(|op| *op == BooleanOperator::Or)
    {
        flatten_or_leaves(sfn.get_child(0), out);
        flatten_or_leaves(sfn.get_child(1), out);
        return;
    }
    out.push(array.clone());
}

fn extract_onpair_icontains(leaf: &ArrayRef) -> Option<(ArrayRef, Vec<u8>, bool)> {
    let sfn = leaf.as_opt::<ScalarFn>()?;
    let options = sfn.scalar_fn().as_opt::<Like>()?;
    if *options
        != (LikeOptions {
            negated: false,
            case_insensitive: true,
        })
    {
        return None;
    }
    let pattern_const = sfn.get_child(1).as_constant()?;
    let pattern_str = pattern_const.as_utf8_opt().and_then(|s| s.value())?;
    let Pattern::Contains(literal) = Pattern::parse(pattern_str.as_bytes())? else {
        return None;
    };
    if literal.is_empty() || literal.len() > 254 || !literal.is_ascii() {
        return None;
    }

    let input = sfn.get_child(0);
    let onpair = unwrap_onpair(input)?;
    Some((onpair, literal, leaf.dtype().is_nullable()))
}

/// Resolves an `OnPair` array either directly or through a single `vortex.shared` wrapper.
///
/// A `Shared` array's slot 0 is always its immutable source array with identical logical values,
/// so inspecting slot 0 directly avoids canonicalizing the shared array without needing a
/// dependency on `vortex-scan`.
fn unwrap_onpair(array: &ArrayRef) -> Option<ArrayRef> {
    if array.is::<OnPair>() {
        return Some(array.clone());
    }
    if array.encoding_id().as_ref() == "vortex.shared"
        && let Some(Some(source)) = array.slots().first()
        && source.is::<OnPair>()
    {
        return Some(source.clone());
    }
    None
}

fn build_first_lower(dict_bytes: &[u8], dict_offsets: &[u32]) -> Vec<u8> {
    let num_tokens = dict_offsets.len().saturating_sub(1);
    let mut first_lower = vec![EMPTY_FIRST_BYTE; num_tokens];
    for id in 0..num_tokens {
        let start = dict_offsets[id] as usize;
        let end = dict_offsets[id + 1] as usize;
        if start < end {
            first_lower[id] = dict_bytes[start].to_ascii_lowercase();
        }
    }
    first_lower
}

struct MultiAsciiIContainsMatcher {
    lower: Vec<Vec<u8>>,
    fail: Vec<Vec<u8>>,
    bases: Vec<Vec<u8>>,
    accept: Vec<u8>,
    any_base: Vec<u8>,
    has_s: bool,
    has_k: bool,
}

impl MultiAsciiIContainsMatcher {
    fn new(literals: &[Vec<u8>], dict_bytes: &[u8], dict_offsets: &[u32]) -> Self {
        debug_assert!(!literals.is_empty() && literals.len() <= MAX_BATCH);
        let num_tokens = dict_offsets.len().saturating_sub(1);
        let mut any_base = vec![0u8; num_tokens];
        let mut lower_all = Vec::with_capacity(literals.len());
        let mut fail_all = Vec::with_capacity(literals.len());
        let mut bases = Vec::with_capacity(literals.len());
        let mut accept_all = Vec::with_capacity(literals.len());
        let mut any_s = false;
        let mut any_k = false;

        for (p_idx, literal) in literals.iter().enumerate() {
            let lower: Vec<u8> = literal.iter().map(u8::to_ascii_lowercase).collect();
            let m = lower.len();
            let accept = m as u8;
            let has_s = lower.contains(&b's');
            let has_k = lower.contains(&b'k');
            any_s |= has_s;
            any_k |= has_k;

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

            let mut base = vec![0u8; num_tokens];
            let first_lo = lower[0];
            let first_hi = first_lo.to_ascii_uppercase();
            let bit = 1u8 << p_idx;
            let mut tok_id = 0usize;
            let mut last_processed = usize::MAX;
            let mut process_pos = |pos: usize| {
                while tok_id + 1 < num_tokens && dict_offsets[tok_id + 1] as usize <= pos {
                    tok_id += 1;
                }
                if tok_id >= num_tokens || tok_id == last_processed {
                    return;
                }
                last_processed = tok_id;
                let end = dict_offsets[tok_id + 1] as usize;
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
                if s == m {
                    any_base[tok_id] |= INSTANT_MATCH_BIT;
                } else if s > 0 {
                    base[tok_id] = s as u8;
                    any_base[tok_id] |= bit;
                }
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

            lower_all.push(lower);
            fail_all.push(fail);
            bases.push(base);
            accept_all.push(accept);
        }

        let mark_s = any_s && memchr::memchr(0xBF, dict_bytes).is_some();
        let mark_k = any_k && memchr::memchr(0xAA, dict_bytes).is_some();
        if mark_s || mark_k {
            let mut mark_byte = |needle: u8| {
                let mut tok_id = 0usize;
                for pos in memchr::memchr_iter(needle, dict_bytes) {
                    while tok_id + 1 < num_tokens && dict_offsets[tok_id + 1] as usize <= pos {
                        tok_id += 1;
                    }
                    if tok_id < num_tokens {
                        any_base[tok_id] |= FALLBACK_BIT;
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

        Self {
            lower: lower_all,
            fail: fail_all,
            bases,
            accept: accept_all,
            any_base,
            has_s: any_s,
            has_k: any_k,
        }
    }

    #[inline]
    fn matches_row<D: DictionaryView>(
        &self,
        codes: &[u16],
        first_lower: &[u8],
        dict: D,
    ) -> Option<bool> {
        let any_base = self.any_base.as_slice();
        let n = codes.len();
        let mut idx = 0usize;
        let mut active_mask = 0u8;
        let mut states = [0u8; MAX_BATCH];

        while idx < n {
            if active_mask == 0 {
                while idx + 4 <= n {
                    let m = any_base[codes[idx] as usize]
                        | any_base[codes[idx + 1] as usize]
                        | any_base[codes[idx + 2] as usize]
                        | any_base[codes[idx + 3] as usize];
                    if m == 0 {
                        idx += 4;
                        continue;
                    }
                    break;
                }
                while idx < n {
                    let code = codes[idx] as usize;
                    idx += 1;
                    let m = any_base[code];
                    if m != 0 {
                        if (m & INSTANT_MATCH_BIT) != 0 {
                            return Some(true);
                        }
                        if (m & FALLBACK_BIT) != 0 {
                            return None;
                        }
                        let mut bits = m & PATTERN_BITS_MASK;
                        active_mask = bits;
                        while bits != 0 {
                            let j = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            states[j] = self.bases[j][code];
                        }
                        break;
                    }
                }
                if active_mask == 0 {
                    return Some(false);
                }
            }

            while active_mask != 0 && idx < n {
                let code = codes[idx];
                let code_u = code as usize;
                idx += 1;
                let m = any_base[code_u];
                if (m & INSTANT_MATCH_BIT) != 0 {
                    return Some(true);
                }
                if (m & FALLBACK_BIT) != 0 {
                    return None;
                }

                let fl = first_lower[code_u];
                let mut tok_opt: Option<&[u8]> = None;

                let mut bits = active_mask;
                let mut next_active = 0u8;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let mut s = states[j];
                    let pat_lower = self.lower[j].as_slice();
                    let pat_fail = self.fail[j].as_slice();
                    if pat_fail[(s - 1) as usize] == 0
                        && fl != EMPTY_FIRST_BYTE
                        && fl != pat_lower[s as usize]
                    {
                        s = self.bases[j][code_u];
                    } else {
                        let tok = *tok_opt.get_or_insert_with(|| dict.token(code));
                        let pat_accept = self.accept[j];
                        for &b in tok {
                            let lb = b.to_ascii_lowercase();
                            while s > 0 && lb != pat_lower[s as usize] {
                                s = pat_fail[(s - 1) as usize];
                            }
                            if lb == pat_lower[s as usize] {
                                s += 1;
                                if s == pat_accept {
                                    return Some(true);
                                }
                            }
                        }
                    }
                    states[j] = s;
                    if s > 0 {
                        next_active |= 1u8 << j;
                    }
                }

                let mut newly_active = (m & PATTERN_BITS_MASK) & !active_mask;
                while newly_active != 0 {
                    let j = newly_active.trailing_zeros() as usize;
                    newly_active &= newly_active - 1;
                    states[j] = self.bases[j][code_u];
                    next_active |= 1u8 << j;
                }
                active_mask = next_active;
            }
        }
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
    use vortex_error::VortexResult;
    use vortex_functions::like::Like;
    use vortex_functions::like::LikeOptions;
    use vortex_session::VortexSession;

    use crate::DEFAULT_CONFIG;
    use crate::compress::onpair_compress;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_functions::initialize(&session);
        crate::initialize(&session);
        session
    });

    const ILIKE: LikeOptions = LikeOptions {
        negated: false,
        case_insensitive: true,
    };

    #[test]
    fn multi_ilike_or_matches_decoded_single_and_two_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input_rows = [
            Some("all systems nominal"),
            Some("upstream TIMEOUT awaiting headers"),
            None,
            Some("Retry budget depleted on node 7"),
            Some("normal response"),
            Some("unexpected ERROR code 503"),
            None,
            Some("UTF-8 dash — and kelvin K check"),
        ];
        let output_rows = [
            Some("ok"),
            Some("ignored"),
            Some("transient Error during flush"),
            None,
            Some("ok"),
            Some("ok"),
            None,
            Some("no match"),
        ];
        let n = input_rows.len();

        let input_raw = VarBinArray::from_iter(
            input_rows,
            vortex_array::dtype::DType::Utf8(vortex_array::dtype::Nullability::Nullable),
        );
        let output_raw = VarBinArray::from_iter(
            output_rows,
            vortex_array::dtype::DType::Utf8(vortex_array::dtype::Nullability::Nullable),
        );

        let input_op =
            onpair_compress(&input_raw.into_array(), DEFAULT_CONFIG, &mut ctx)?.into_array();
        let output_op =
            onpair_compress(&output_raw.into_array(), DEFAULT_CONFIG, &mut ctx)?.into_array();

        let p_err = ConstantArray::new("%error%", n).into_array();
        let p_to = ConstantArray::new("%timeout%", n).into_array();
        let p_ret = ConstantArray::new("%retry%", n).into_array();

        let fused = Like::try_new(input_op.clone(), p_err.clone(), ILIKE)?
            .into_array()
            .boolean(
                Like::try_new(output_op.clone(), p_err.clone(), ILIKE)?.into_array(),
                BooleanOperator::Or,
            )?
            .boolean(
                Like::try_new(input_op.clone(), p_to.clone(), ILIKE)?.into_array(),
                BooleanOperator::Or,
            )?
            .boolean(
                Like::try_new(output_op.clone(), p_to.clone(), ILIKE)?.into_array(),
                BooleanOperator::Or,
            )?
            .boolean(
                Like::try_new(input_op, p_ret.clone(), ILIKE)?.into_array(),
                BooleanOperator::Or,
            )?
            .boolean(
                Like::try_new(output_op, p_ret, ILIKE)?.into_array(),
                BooleanOperator::Or,
            )?;

        // Expected Kleene results:
        // 0: F OR F = F
        // 1: T OR F = T
        // 2: NULL OR T = T (Kleene!)
        // 3: T OR NULL = T (Kleene!)
        // 4: F OR F = F
        // 5: T OR F = T
        // 6: NULL OR NULL = NULL
        // 7: F OR F = F
        let expected = BoolArray::from_iter([
            Some(false),
            Some(true),
            Some(true),
            Some(true),
            Some(false),
            Some(true),
            None,
            Some(false),
        ]);

        assert_arrays_eq!(fused, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn multi_ilike_or_unicode_kelvin_fallback() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rows = [Some("rollbacK"), Some("normal"), Some("deployMENT")];
        let n = rows.len();
        let raw = VarBinArray::from_iter(
            rows,
            vortex_array::dtype::DType::Utf8(vortex_array::dtype::Nullability::Nullable),
        );
        let op = onpair_compress(&raw.into_array(), DEFAULT_CONFIG, &mut ctx)?.into_array();

        let p1 = ConstantArray::new("%rollback%", n).into_array();
        let p2 = ConstantArray::new("%deployment%", n).into_array();
        let expr = Like::try_new(op.clone(), p1, ILIKE)?
            .into_array()
            .boolean(Like::try_new(op, p2, ILIKE)?.into_array(), BooleanOperator::Or)?;

        let expected = BoolArray::from_iter([Some(true), Some(false), Some(true)]);
        assert_arrays_eq!(expr, expected, &mut ctx);
        Ok(())
    }
}
