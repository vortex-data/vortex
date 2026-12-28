// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod dict;
mod kernel;
mod pattern;

use std::fmt::Display;
use std::fmt::Formatter;

pub use kernel::*;
use pattern::LikePattern;
use memchr::memchr;
use memchr::memmem::Finder;
use prost::Message;
use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::arrays::varbinview::ResolvedViews;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::proto::expr as pb;
use vortex_array::require_input;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::session::SessionRegisterExt;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferAllocatorRef;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

/// Registers [`Like`] and its rule for dictionary-encoded arrays.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(Like);
    session
        .kernels()
        .register_reduce_parent_rule(Like, Dict, const { &LikeReduceAdaptor(Dict) });
}

/// Options for SQL LIKE function
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LikeOptions {
    pub negated: bool,
    pub case_insensitive: bool,
}

impl Display for LikeOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self.negated {
            write!(f, "NOT ")?;
        }
        if self.case_insensitive {
            write!(f, "ILIKE")
        } else {
            write!(f, "LIKE")
        }
    }
}

/// Expression that performs SQL LIKE pattern matching.
#[derive(Clone)]
pub struct Like;

impl Like {
    /// Creates a lazy SQL `LIKE` operation over `input` and `pattern`.
    ///
    /// # Errors
    ///
    /// Returns an error if the children have different lengths or are not UTF-8 arrays.
    pub fn try_new(
        input: ArrayRef,
        pattern: ArrayRef,
        options: LikeOptions,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(Like.bind(options), [input, pattern])
    }
}

impl ScalarFnVTable for Like {
    type Options = LikeOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.like");
        *ID
    }

    fn serialize(&self, instance: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::LikeOpts {
                negated: instance.negated,
                case_insensitive: instance.case_insensitive,
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let opts = pb::LikeOpts::decode(_metadata)?;
        Ok(LikeOptions {
            negated: opts.negated,
            case_insensitive: opts.case_insensitive,
        })
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _instance: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("child"),
            1 => ChildName::from("pattern"),
            _ => unreachable!("Invalid child index {} for Like expression", child_idx),
        }
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        Display::fmt(expr.display_child(0), f)?;
        if options.negated {
            write!(f, " not")?;
        }
        if options.case_insensitive {
            write!(f, " ilike ")?;
        } else {
            write!(f, " like ")?;
        }
        Display::fmt(expr.display_child(1), f)
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input = &arg_dtypes[0];
        let pattern = &arg_dtypes[1];

        if !input.is_utf8() {
            vortex_bail!("LIKE expression requires UTF8 input dtype, got {}", input);
        }
        if !pattern.is_utf8() {
            vortex_bail!(
                "LIKE expression requires UTF8 pattern dtype, got {}",
                pattern
            );
        }

        Ok(DType::Bool(
            (input.is_nullable() || pattern.is_nullable()).into(),
        ))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [DType::Utf8(_), DType::Utf8(_)])
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let child = args.get(0)?;
        let pattern = args.get(1)?;

        execute_like(&child, &pattern, *options, ctx)
    }

    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        // A null pattern decides every row without reading the input.
        if !args.input_matches(1, |pattern| {
            pattern
                .as_constant()
                .is_some_and(|pattern| pattern.is_null())
        })? {
            require_input!(args, 0 => AnyColumnar);
            require_input!(args, 1 => AnyColumnar);
        }
        self.execute(options, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn is_strict(&self, _instance: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// Native implementation of LIKE over canonical [`VarBinViewArray`]s.
///
/// Patterns are compiled once per distinct pattern (see [`LikePattern`]) and evaluated per
/// value directly on the view bytes.
pub(crate) fn execute_like(
    array: &ArrayRef,
    pattern: &ArrayRef,
    options: LikeOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    assert_eq!(
        array.len(),
        pattern.len(),
        "LIKE: length mismatch for {}",
        array.encoding_id()
    );
    let len = array.len();
    let nullability =
        Nullability::from(array.dtype().is_nullable() || pattern.dtype().is_nullable());

    if len == 0 {
        return Ok(Canonical::empty(&DType::Bool(nullability)).into_array());
    }

    if let Some(pattern_const) = pattern.as_constant() {
        let Some(pattern_str) = pattern_const.as_utf8().value() else {
            // A null pattern makes every row null.
            return Ok(
                ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), len)
                    .into_array(),
            );
        };
        let values = array.clone().execute::<VarBinViewArray>(ctx)?;
        let haystack = values.resolved_views();
        // The ASCII case-insensitive fast paths are only sound when the haystack is pure
        // ASCII; see `LikePattern::compile`.
        let ascii_haystack =
            options.case_insensitive && pattern_str.as_str().is_ascii() && is_ascii(&haystack);
        let compiled = LikePattern::compile(
            pattern_str.as_str(),
            options.case_insensitive,
            ascii_haystack,
        )?;
        let bits = eval_pattern(&haystack, &compiled, options.negated, ctx.allocator());
        let validity = values.validity()?.union_nullability(nullability);
        return Ok(BoolArray::new(bits, validity).into_array());
    }

    // Per-row patterns: compile each pattern individually.
    let values = array.clone().execute::<VarBinViewArray>(ctx)?;
    let patterns = pattern.clone().execute::<VarBinViewArray>(ctx)?;
    let haystack = values.resolved_views();
    let pattern_views = patterns.resolved_views();
    let ascii_haystack = options.case_insensitive && is_ascii(&haystack);

    // Reuse the previous row's compiled pattern while the pattern bytes repeat, so runs of
    // identical patterns (the common case for non-constant pattern children) compile once.
    let mut cached: Option<(&[u8], LikePattern)> = None;
    let mut bits = BitBufferMut::with_capacity_in(len, ctx.allocator().clone());
    for i in 0..len {
        let pattern_bytes = pattern_views.bytes(i);
        let compiled = match &cached {
            Some((bytes, compiled)) if *bytes == pattern_bytes => compiled,
            _ => {
                let pattern_str = std::str::from_utf8(pattern_bytes)
                    .map_err(|e| vortex_err!("LIKE pattern is not valid UTF-8: {e}"))?;
                let compiled = LikePattern::compile(
                    pattern_str,
                    options.case_insensitive,
                    ascii_haystack && pattern_str.is_ascii(),
                )?;
                &cached.insert((pattern_bytes, compiled)).1
            }
        };
        bits.append(compiled.matches(haystack.bytes(i)) != options.negated);
    }
    let validity = values
        .validity()?
        .and(patterns.validity()?)?
        .union_nullability(nullability);
    Ok(BoolArray::new(bits.freeze(), validity).into_array())
}

// A 16-byte SIMD search needs extra bytes for the second byte of a search pair.
const SHORT_HAYSTACK_LEN: u32 = 16;

/// Evaluate `pattern` against every element of `haystack`.
///
/// The equality, prefix, and suffix patterns exploit the view layout: a view stores the value
/// length and its first four bytes inline, which settles most elements without touching the
/// data buffers (values of up to 12 bytes are stored entirely inline).
fn eval_pattern(
    haystack: &ResolvedViews<'_>,
    pattern: &LikePattern,
    negated: bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let len = haystack.len();
    match pattern {
        LikePattern::Eq(needle) if needle.len() <= BinaryView::MAX_INLINED_SIZE => {
            // The needle fits in a view, so equality is a single 16-byte comparison: a view
            // of a different length or prefix can never share the same bit pattern.
            let needle_view = BinaryView::new_inlined(needle).as_u128();
            BitBuffer::collect_bool_in(
                len,
                |i| (haystack.views()[i].as_u128() == needle_view) != negated,
                allocator.clone(),
            )
        }
        LikePattern::Eq(needle) => {
            // Compare the view head (length plus 4-byte prefix) first; only views that agree
            // on both dereference their data buffer for the remaining bytes.
            let needle_head = BinaryView::head_of(needle);
            BitBuffer::collect_bool_in(
                len,
                |i| {
                    let view = &haystack.views()[i];
                    let matched =
                        view.head() == needle_head && haystack.bytes(i)[4..] == needle[4..];
                    matched != negated
                },
                allocator.clone(),
            )
        }
        LikePattern::StartsWith(needle) => {
            // A branch-free masked comparison of the view's inline 4-byte prefix rejects
            // almost every element without touching the data buffers; only elements whose
            // prefix matches compare the remaining needle bytes.
            let needle_len = needle.len();
            let prefix_len = needle_len.min(4);
            // Raw prefix bytes, unswapped: this is a masked equality, not an ordering.
            let needle_prefix = u32::from_le_bytes(BinaryView::prefix_of(needle));
            let prefix_mask = if prefix_len == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * prefix_len)) - 1
            };
            BitBuffer::collect_bool_in(
                len,
                |i| {
                    let view = &haystack.views()[i];
                    let matched = view.len() as usize >= needle_len
                        && (u32::from_le_bytes(view.prefix()) & prefix_mask) == needle_prefix
                        && (needle_len <= 4 || haystack.bytes(i)[4..needle_len] == needle[4..]);
                    matched != negated
                },
                allocator.clone(),
            )
        }
        LikePattern::EndsWith(needle) => {
            // Inlined values compare their suffix inside the view struct without touching the
            // data buffers; reference views slice exactly the suffix out of their buffer.
            let needle_len = needle.len();
            BitBuffer::collect_bool_in(
                len,
                |i| {
                    // SAFETY: `i` is below the array length, and the suffix length is only read
                    // once the view is known to be at least `needle_len` long.
                    let matched = unsafe {
                        let view = haystack.views().get_unchecked(i);
                        view.len() as usize >= needle_len
                            && bytes_eq(suffix_bytes_unchecked(haystack, view, needle_len), needle)
                    };
                    matched != negated
                },
                allocator.clone(),
            )
        }
        LikePattern::IEqAscii(needle) => BitBuffer::collect_bool_in(
            len,
            |i| {
                let view = &haystack.views()[i];
                let matched = view.len() as usize == needle.len()
                    && haystack.bytes(i).eq_ignore_ascii_case(needle);
                matched != negated
            },
            allocator.clone(),
        ),
        LikePattern::Contains(finder, needle_len) if use_short_contains(haystack, *needle_len) => {
            eval_contains(haystack, finder, *needle_len, negated, allocator)
        }
        LikePattern::Contains(finder, needle_len) => BitBuffer::collect_bool_in(
            len,
            |i| {
                let view = &haystack.views()[i];
                let matched =
                    view.len() as usize >= *needle_len && finder.find(haystack.bytes(i)).is_some();
                matched != negated
            },
            allocator.clone(),
        ),
        _ => BitBuffer::collect_bool_in(
            len,
            |i| pattern.matches(haystack.bytes(i)) != negated,
            allocator.clone(),
        ),
    }
}

/// Finder can fall back to a rolling hash on rows too short for SIMD. Sample the first
/// 16 views to avoid adding a per-row branch to batches of long strings. Missing a
/// short row in the sample only affects which search algorithm we use.
fn use_short_contains(haystack: &ResolvedViews<'_>, needle_len: usize) -> bool {
    (1..=8).contains(&needle_len)
        && haystack
            .views()
            .iter()
            .take(16)
            .any(|view| view.len() <= SHORT_HAYSTACK_LEN)
}

/// Like DuckDB's FindStrInStr, specialize comparisons for needles up to eight bytes.
/// A constant LIKE pattern lets us dispatch once per batch. For multi-byte needles
/// we compare fixed-width windows directly on short rows, skipping DuckDB's initial
/// memchr probe. Longer rows still use Finder's SIMD search when available.
///
/// See <https://github.com/duckdb/duckdb/blob/v2.0.0/src/function/scalar/string/contains.cpp#L132-L163>.
fn eval_contains(
    haystack: &ResolvedViews<'_>,
    finder: &Finder<'_>,
    needle_len: usize,
    negated: bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let eval = match needle_len {
        1 => eval_contains_short::<1>,
        2 => eval_contains_short::<2>,
        3 => eval_contains_short::<3>,
        4 => eval_contains_short::<4>,
        5 => eval_contains_short::<5>,
        6 => eval_contains_short::<6>,
        7 => eval_contains_short::<7>,
        8 => eval_contains_short::<8>,
        _ => unreachable!("use_short_contains limits the needle to 1..=8 bytes"),
    };
    eval(haystack, finder, negated, allocator)
}

fn eval_contains_short<const N: usize>(
    haystack: &ResolvedViews<'_>,
    finder: &Finder<'_>,
    negated: bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let needle = finder
        .needle()
        .first_chunk::<N>()
        .vortex_expect("dispatched by needle length");
    BitBuffer::collect_bool_in(
        haystack.len(),
        |i| {
            let len = haystack.views()[i].len() as usize;
            let matched = len >= N && {
                let bytes = haystack.bytes(i);
                if N == 1 {
                    memchr(needle[0], bytes).is_some()
                } else if len <= SHORT_HAYSTACK_LEN as usize {
                    bytes.array_windows::<N>().any(|w| w == needle)
                } else {
                    finder.find(bytes).is_some()
                }
            };
            matched != negated
        },
        allocator.clone(),
    )
}

/// Whether every value in `haystack` is ASCII. Validity is not consulted.
fn is_ascii(haystack: &ResolvedViews<'_>) -> bool {
    haystack
        .views()
        .iter()
        .all(|view| haystack.view_bytes(view).is_ascii())
}

/// The last `suffix_len` bytes of `view`, which must belong to `haystack`.
///
/// # Safety
///
/// `suffix_len` must be at most `view.len()`.
#[inline]
unsafe fn suffix_bytes_unchecked<'a>(
    haystack: &ResolvedViews<'a>,
    view: &'a BinaryView,
    suffix_len: usize,
) -> &'a [u8] {
    let len = view.len() as usize;
    if view.is_inlined() {
        // SAFETY: caller guarantees suffix_len <= len.
        unsafe { view.as_inlined().value().get_unchecked(len - suffix_len..) }
    } else {
        let view = view.as_view();
        let end = view.offset as usize + len;
        // SAFETY: the array validated this view's buffer index and range on construction.
        unsafe {
            haystack
                .buffers()
                .get_unchecked(view.buffer_index as usize)
                .get_unchecked(end - suffix_len..end)
        }
    }
}

/// Byte equality as an inlined loop with early exit.
///
/// Faster than slice `==` for the short, unpredictable-length comparisons in this module,
/// which otherwise lower to a `memcmp` libcall per element.
#[inline]
fn bytes_eq(lhs: &[u8], rhs: &[u8]) -> bool {
    lhs.len() == rhs.len() && std::iter::zip(lhs, rhs).all(|(l, r)| l == r)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_expr::get_item;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use crate::expr::like;
    use crate::expr::not_ilike;
    use crate::like::Like;
    use crate::like::LikeOptions;
    use crate::like::is_ascii;
    use crate::like::suffix_bytes_unchecked;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();

        vortex_array::initialize(&session);

        crate::initialize(&session);

        session
    });

    const LONG: &str = "a value far too long to live inside its own view";

    fn run_like(
        array: vortex_array::ArrayRef,
        pattern: vortex_array::ArrayRef,
        options: LikeOptions,
    ) -> vortex_array::ArrayRef {
        Like::try_new(array, pattern, options).unwrap().into_array()
    }

    #[rstest]
    // Exact, prefix, suffix, contains fast paths.
    #[case("hello", [true, false, false, false])]
    #[case("he%", [true, false, true, false])]
    #[case("%llo", [true, false, false, true])]
    #[case("%ell%", [true, false, false, true])]
    // Wildcards that require the regex path.
    #[case("h_llo", [true, false, false, false])]
    #[case("h%o", [true, false, false, false])]
    #[case("%", [true, true, true, true])]
    #[case("_____", [true, true, false, true])]
    fn test_like_patterns(#[case] pattern: &str, #[case] expected: [bool; 4]) {
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            VarBinViewArray::from_iter_str(["hello", "world", "help", "jello"]).into_array();
        let result = run_like(
            array,
            ConstantArray::new(pattern, 4).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);
    }

    #[test]
    fn contains_matches_literal_search() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rows = [
            Some(""),
            Some("aaaaaaaaaaaa"),
            Some("aaaab"),
            Some("aabaaaaab"),
            Some("é你好abc"),
            Some("0123456789abcdef"),
            Some("0123456789abcdefg"),
            Some("longer than a view, ending in aaaab"),
            Some("a_b%"),
            None,
        ];
        let array = VarBinViewArray::from_iter_nullable_str(rows).into_array();
        for needle in [
            "a", "ab", "aaa", "aaab", "aaaab", "你好", "你好a", "89abcdef", "89abcdefg", "a_b%",
        ] {
            let escaped = needle.replace('_', r"\_").replace('%', r"\%");
            let pattern = ConstantArray::new(format!("%{escaped}%"), rows.len()).into_array();
            for negated in [false, true] {
                let options = LikeOptions {
                    negated,
                    case_insensitive: false,
                };
                let actual = Like::try_new(array.clone(), pattern.clone(), options)?.into_array();
                let expected = BoolArray::from_iter(
                    rows.map(|row| row.map(|s| s.contains(needle) != negated)),
                );
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
        }
        Ok(())
    }

    #[test]
    fn test_like_escapes() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["100%", "100x", "a_b", "axb"]).into_array();

        let result = run_like(
            array.clone(),
            ConstantArray::new(r"100\%", 4).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([true, false, false, false]),
            &mut ctx
        );

        let result = run_like(
            array,
            ConstantArray::new(r"a\_b", 4).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([false, false, true, false]),
            &mut ctx
        );
    }

    #[test]
    fn test_like_regex_meta_characters_are_literal() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["a.c", "abc", "a$c"]).into_array();
        let result = run_like(
            array,
            ConstantArray::new("a.%", 3).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);
    }

    #[test]
    fn test_like_unicode() {
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            VarBinViewArray::from_iter_str(["h\u{00a3}llo", "hxllo", "h\u{00a3}xllo"]).into_array();
        // `_` matches exactly one character of any byte width.
        let result = run_like(
            array,
            ConstantArray::new("h_llo", 3).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(result, BoolArray::from_iter([true, true, false]), &mut ctx);
    }

    #[test]
    fn test_nlike() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["hello", "world"]).into_array();
        let result = run_like(
            array,
            ConstantArray::new("he%", 2).into_array(),
            LikeOptions {
                negated: true,
                case_insensitive: false,
            },
        );
        assert_arrays_eq!(result, BoolArray::from_iter([false, true]), &mut ctx);
    }

    #[test]
    fn test_ilike() {
        let mut ctx = SESSION.create_execution_ctx();
        let ilike = LikeOptions {
            negated: false,
            case_insensitive: true,
        };

        // Pure-ASCII data takes the ASCII fast paths.
        let array = VarBinViewArray::from_iter_str(["HELLO", "world", "Help"]).into_array();
        let result = run_like(array, ConstantArray::new("he%", 3).into_array(), ilike);
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);

        // Non-ASCII data requires full case folding: `k` matches U+212A KELVIN SIGN.
        let array = VarBinViewArray::from_iter_str(["\u{212a}", "k", "x"]).into_array();
        let result = run_like(array, ConstantArray::new("k", 3).into_array(), ilike);
        assert_arrays_eq!(result, BoolArray::from_iter([true, true, false]), &mut ctx);
    }

    #[test]
    fn test_nilike() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["HELLO", "world"]).into_array();
        let result = run_like(
            array,
            ConstantArray::new("he%", 2).into_array(),
            LikeOptions {
                negated: true,
                case_insensitive: true,
            },
        );
        assert_arrays_eq!(result, BoolArray::from_iter([false, true]), &mut ctx);
    }

    #[test]
    fn test_like_nullable_input() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_nullable_str([Some("hello"), None, Some("help")])
            .into_array();
        let result = run_like(
            array,
            ConstantArray::new("he%", 3).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([Some(true), None, Some(true)]),
            &mut ctx
        );
    }

    #[test]
    fn test_like_null_pattern() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["hello", "world"]).into_array();
        let result = run_like(
            array,
            ConstantArray::new(Scalar::null(DType::Utf8(Nullability::Nullable)), 2).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(result, BoolArray::from_iter([None, None]), &mut ctx);
    }

    #[test]
    fn test_like_per_row_patterns() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinViewArray::from_iter_str(["hello", "hello", "hello"]).into_array();
        let patterns = VarBinViewArray::from_iter_str(["he%", "%world", "h_llo"]).into_array();
        let result = run_like(array, patterns, LikeOptions::default());
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);
    }

    #[test]
    fn test_like_non_canonical_input() {
        let mut ctx = SESSION.create_execution_ctx();
        // VarBin (not the canonical VarBinView) is canonicalized before evaluation.
        let array = VarBinArray::from_iter(
            [Some("hello"), Some("world")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let result = run_like(
            array,
            ConstantArray::new("he%", 2).into_array(),
            LikeOptions::default(),
        );
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([Some(true), Some(false)]),
            &mut ctx
        );
    }

    #[test]
    fn dtype() {
        let dtype = DType::Utf8(Nullability::NonNullable);
        let like_expr = like(root(), lit("%test%"));
        assert_eq!(
            like_expr.return_dtype(&dtype).unwrap(),
            DType::Bool(Nullability::NonNullable)
        );
    }

    #[test]
    fn signature() {
        let like_expr = like(root(), lit("%test%"));
        assert!(
            like_expr
                .as_scalar()
                .is_some_and(|f| f.signature().is_strict())
        );
        assert!(
            like_expr
                .as_scalar()
                .is_some_and(|f| f.signature().is_infallible())
        );
    }

    #[test]
    fn test_display() {
        let expr = like(get_item("name", root()), lit("%john%"));
        assert_eq!(expr.to_string(), "$.name like \"%john%\"");

        let expr2 = not_ilike(root(), lit("test*"));
        assert_eq!(expr2.to_string(), "$ not ilike \"test*\"");
    }

    #[test]
    fn suffix_bytes_are_value_suffixes() {
        let array = VarBinViewArray::from_iter_str(["short", LONG, "another long value here"]);
        let haystack = array.resolved_views();
        for (index, view) in haystack.views().iter().enumerate() {
            let value = haystack.bytes(index);
            for suffix_len in 0..=value.len() {
                // SAFETY: suffix_len <= value.len(), which is view.len().
                let suffix = unsafe { suffix_bytes_unchecked(&haystack, view, suffix_len) };
                assert_eq!(suffix, &value[value.len() - suffix_len..]);
            }
        }
    }

    #[rstest]
    #[case::inlined(["short", "tiny"], true)]
    #[case::referenced([LONG, "another long value here"], true)]
    #[case::inlined_non_ascii(["short", "é"], false)]
    #[case::referenced_non_ascii([LONG, "a long value ending in é"], false)]
    fn detects_ascii(#[case] values: [&str; 2], #[case] expected: bool) {
        let array = VarBinViewArray::from_iter_str(values);
        assert_eq!(is_ascii(&array.resolved_views()), expected);
    }

    /// A non-columnar input is executed through the executor before the pattern is matched.
    #[test]
    fn executes_non_columnar_input_iteratively() -> vortex_error::VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunks = vec![
            VarBinViewArray::from_iter_str(["alpha", "beta"]).into_array(),
            VarBinViewArray::from_iter_str(["alphabet"]).into_array(),
        ];
        let dtype = chunks[0].dtype().clone();
        let chunked = vortex_array::arrays::ChunkedArray::try_new(chunks, dtype)?.into_array();
        let result = Like::try_new(
            chunked,
            ConstantArray::new("alpha%", 3).into_array(),
            LikeOptions::default(),
        )?
        .into_array();

        assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);
        Ok(())
    }
}
