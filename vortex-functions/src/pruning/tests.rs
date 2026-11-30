// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pruning rewrite invariants and property-based soundness oracle for zone pruning.
//!
//! For every generated multi-column zone `Z`, stat-availability mask, and compound predicate `E`:
//! 1. If `falsify(E)` evaluates to `true` on `stats(Z)`, then `E(Z)` has zero `true` rows.
//! 2. If `satisfy(E)` evaluates to `true` on `stats(Z)`, then `E(Z)` is `true` on every row.

use std::sync::Arc;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns;
use vortex_array::arrays;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ForeignExtDType;
use vortex_array::extension::datetime::Date;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::cast;
use vortex_expr::col;
use vortex_expr::compare_with_mode;
use vortex_expr::get_item;
use vortex_expr::lambda::row_count::RowCount;
use vortex_expr::lambda::row_count::substitute_row_count;
use vortex_expr::lit;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::between::BetweenOptions;
use crate::between::StrictComparison;
use crate::dynamic::DynamicComparison;
use crate::expr as fn_expr;
use crate::like::Like;
use crate::like::LikeOptions;
use crate::list_contains::ListContains;
use crate::list_contains::ListContainsOptions;
use crate::list_contains::PreparedSet;
use crate::list_contains::PreparedSetData;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});
static F64_EXT_ID: CachedId = CachedId::new("test.f64_ext");
static NESTED_EXT_ID: CachedId = CachedId::new("test.nested_f64_ext");

fn prim(pt: PType, n: Nullability) -> DType {
    DType::Primitive(pt, n)
}

fn f64_ext(n: Nullability) -> ExtDTypeRef {
    ForeignExtDType::from_parts(*F64_EXT_ID, vec![], prim(PType::F64, n))
        .vortex_expect("valid f64 ext dtype")
}

fn ext_f64(v: f64, n: Nullability) -> Scalar {
    Scalar::try_extension_ref(f64_ext(n), Scalar::primitive(v, n))
        .vortex_expect("valid f64 ext scalar")
}

fn dec_dt() -> DecimalDType {
    DecimalDType::new(9, 2)
}

/// Bitmask over `[Min, Max, NullCount, NanCount, AllNull, AllNonNull, AllNan, AllNonNan]`.
#[derive(Clone, Copy, Debug)]
struct StatMask(u8);

impl StatMask {
    const FULL: Self = Self(0xFF);

    fn draw(tc: &TestCase) -> Self {
        match draw_u8(tc, 3) {
            0 => Self::FULL,
            1 => Self(0x0F),
            2 => Self(0xF3),
            _ => Self(tc.draw(gs::integers::<u8>())),
        }
    }

    fn allows(self, a: &AggregateFnRef) -> bool {
        [
            a.is::<fns::min::Min>(),
            a.is::<fns::max::Max>(),
            a.is::<fns::null_count::NullCount>(),
            a.is::<fns::nan_count::NanCount>(),
            a.is::<fns::all_null::AllNull>(),
            a.is::<fns::all_non_null::AllNonNull>(),
            a.is::<fns::all_nan::AllNan>(),
            a.is::<fns::all_non_nan::AllNonNan>(),
        ]
        .iter()
        .enumerate()
        .any(|(i, &hit)| hit && (self.0 & (1 << i)) != 0)
    }
}

struct ZoneStatBinder<'a>(&'a ArrayRef, StatMask);

impl StatBinder for ZoneStatBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        agg: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        if !is_direct_path(input) || !self.1.allows(agg) {
            return Ok(None);
        }
        let col_arr = self.0.clone().apply_bound(input)?;
        if agg.return_dtype(col_arr.dtype()).is_none() {
            return Ok(None);
        }
        let mut ctx = SESSION.create_execution_ctx();
        let mut acc = agg.accumulator(col_arr.dtype())?;
        acc.accumulate(&col_arr, &mut ctx)?;
        let val = acc.finish()?;
        let val = if val.dtype() == stat_dtype {
            val
        } else {
            val.cast(stat_dtype)?
        };
        Ok(Some(vortex_expr::bound::lit(val)))
    }
}

fn is_direct_path(e: &BoundExpression) -> bool {
    e.is_root() || (e.is::<GetItem>() && is_direct_path(e.child(0)))
}

fn draw_u8(tc: &TestCase, max: u8) -> u8 {
    tc.draw(gs::integers::<u8>().min_value(0).max_value(max))
}

fn pick<'a, T>(tc: &TestCase, xs: &'a [T]) -> &'a T {
    &xs[tc.draw(gs::integers::<usize>().min_value(0).max_value(xs.len() - 1))]
}

fn pick_or<T: Copy>(tc: &TestCase, specials: &[T], fallback: impl FnOnce(&TestCase) -> T) -> T {
    let idx = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(specials.len()),
    );
    specials.get(idx).copied().unwrap_or_else(|| fallback(tc))
}

fn draw_f32(tc: &TestCase) -> f32 {
    const S: &[f32] = &[
        -0.0,
        0.0,
        f32::NAN,
        -f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -1.0,
        1.0,
        f32::MAX,
        f32::from_bits(0x7fc0_0001),
    ];
    pick_or(tc, S, |tc| {
        f32::from(tc.draw(gs::integers::<i16>().min_value(-20).max_value(20))) * 0.5
    })
}

fn draw_i32(tc: &TestCase) -> i32 {
    pick_or(tc, &[i32::MIN, i32::MAX, 0, -1, 1], |tc| {
        tc.draw(gs::integers::<i32>().min_value(-25).max_value(25))
    })
}

fn draw_str(tc: &TestCase) -> &'static str {
    const S: &[&str] = &[
        "",
        "A",
        "a",
        "prefix",
        "prefiy",
        "Prefix",
        "a%b",
        "a\\b",
        "\u{0130}",
        "\u{212A}",
        "\u{10FFFF}",
    ];
    pick(tc, S)
}

/// Type index: 0=f32, 1=f64, 2=i32, 3=ext(f64), 4=utf8, 5=dec(9,2), 6=bool.
fn col_dtype(ty: u8) -> DType {
    match ty {
        0 => prim(PType::F32, Nullable),
        1 => prim(PType::F64, Nullable),
        2 => prim(PType::I32, Nullable),
        3 => DType::Extension(f64_ext(Nullable)),
        4 => DType::Utf8(Nullable),
        5 => DType::Decimal(dec_dt(), Nullable),
        _ => DType::Bool(Nullable),
    }
}

fn draw_scalar(tc: &TestCase, ty: u8) -> Scalar {
    match ty {
        0 => Scalar::from(Some(draw_f32(tc))),
        1 => Scalar::from(Some(if tc.draw(gs::booleans()) {
            1.0e50
        } else {
            f64::from(draw_f32(tc))
        })),
        2 => Scalar::from(Some(draw_i32(tc))),
        3 => ext_f64(
            match draw_u8(tc, 4) {
                0 => 1.0e50,
                1 => -1.0e50,
                _ => f64::from(draw_f32(tc)),
            },
            Nullable,
        ),
        4 => Scalar::utf8(draw_str(tc), Nullable),
        5 => {
            let v = pick_or(tc, &[-999_999_999, 999_999_999, 0, -100, 100], |tc| {
                tc.draw(gs::integers::<i32>().min_value(-5000).max_value(5000))
            });
            Scalar::decimal(DecimalValue::I32(v), dec_dt(), Nullable)
        }
        _ => Scalar::from(Some(tc.draw(gs::booleans()))),
    }
}

fn draw_col(tc: &TestCase, len: usize, ty: u8) -> VortexResult<ArrayRef> {
    let dt = col_dtype(ty);
    match draw_u8(tc, 4) {
        0 => Ok(arrays::ConstantArray::new(Scalar::null(dt), len).into_array()),
        1 => Ok(arrays::ConstantArray::new(draw_scalar(tc, ty), len).into_array()),
        _ => {
            let ctx = SESSION.create_execution_ctx();
            let mut builder = builder_with_capacity_in(&dt, len, ctx.allocator());
            for _ in 0..len {
                if draw_u8(tc, 4) == 0 {
                    builder.append_null();
                } else {
                    builder.append_scalar(&draw_scalar(tc, ty))?;
                }
            }
            Ok(builder.finish())
        }
    }
}

fn draw_zone(tc: &TestCase) -> VortexResult<ArrayRef> {
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(8));
    let xy = FieldNames::from(["x", "y"]);
    let nested = arrays::StructArray::try_new(
        xy.clone(),
        vec![draw_col(tc, len, 0)?, draw_col(tc, len, 2)?],
        len,
        Validity::NonNullable,
    )?
    .into_array();
    let opt_val = match draw_u8(tc, 2) {
        0 => Validity::AllValid,
        1 => Validity::AllInvalid,
        _ => Validity::from_iter((0..len).map(|_| tc.draw(gs::booleans()))),
    };
    let opt_n = arrays::StructArray::try_new(
        xy,
        vec![draw_col(tc, len, 0)?, draw_col(tc, len, 2)?],
        len,
        opt_val,
    )?
    .into_array();
    let cols = vec![
        draw_col(tc, len, 2)?,
        draw_col(tc, len, 0)?,
        draw_col(tc, len, 6)?,
        draw_col(tc, len, 4)?,
        draw_col(tc, len, 5)?,
        draw_col(tc, len, 3)?,
        nested,
        opt_n,
    ];
    Ok(arrays::StructArray::try_new(
        FieldNames::from(["i", "f", "b", "s", "d", "e_f", "n", "opt_n"]),
        cols,
        len,
        Validity::NonNullable,
    )?
    .into_array())
}

fn draw_cmp(tc: &TestCase, lhs: Expression, rhs: Expression) -> Expression {
    const OPS: &[CompareOperator] = &[
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];
    const ORDERS: &[FloatOrder] = &[
        FloatOrder::TotalOrder,
        FloatOrder::Ieee754,
        FloatOrder::ZerosEqual,
        FloatOrder::Canonical,
    ];
    compare_with_mode(
        *pick(tc, OPS),
        CompareMode::new(*pick(tc, ORDERS)),
        lhs,
        rhs,
    )
}

fn draw_lit(tc: &TestCase, ty: u8) -> Expression {
    lit(if draw_u8(tc, 4) == 0 {
        Scalar::null(col_dtype(ty))
    } else {
        draw_scalar(tc, ty)
    })
}

fn draw_typed(tc: &TestCase, ty: u8) -> Expression {
    match ty {
        0 => match draw_u8(tc, 6) {
            0 => col("f"),
            1 => get_item("x", col("n")),
            2 => get_item("x", col("opt_n")),
            3 => cast(col("i"), prim(PType::F32, Nullable)),
            4 => cast(
                cast(col("f"), prim(PType::F64, Nullable)),
                prim(PType::F32, Nullable),
            ),
            5 => cast(fn_expr::ext_storage(col("e_f")), prim(PType::F32, Nullable)),
            _ => draw_lit(tc, 0),
        },
        1 => match draw_u8(tc, 3) {
            0 => cast(col("f"), prim(PType::F64, Nullable)),
            1 => cast(col("i"), prim(PType::F64, Nullable)),
            2 => fn_expr::ext_storage(col("e_f")),
            _ => draw_lit(tc, 1),
        },
        2 => match draw_u8(tc, 3) {
            0 => col("i"),
            1 => get_item("y", col("n")),
            2 => get_item("y", col("opt_n")),
            _ => draw_lit(tc, 2),
        },
        3 => {
            if tc.draw(gs::booleans()) {
                col("e_f")
            } else {
                draw_lit(tc, 3)
            }
        }
        4 => match draw_u8(tc, 2) {
            0 => col("s"),
            1 => fn_expr::lower(col("s")),
            _ => draw_lit(tc, 4),
        },
        _ => match draw_u8(tc, 2) {
            0 => col("d"),
            1 => cast(
                cast(col("d"), DType::Decimal(DecimalDType::new(11, 4), Nullable)),
                DType::Decimal(dec_dt(), Nullable),
            ),
            _ => draw_lit(tc, 5),
        },
    }
}

fn draw_list_contains(tc: &TestCase) -> Expression {
    let list_len = match draw_u8(tc, 2) {
        0 => 0,
        1 => tc.draw(gs::integers::<usize>().min_value(17).max_value(19)),
        _ => tc.draw(gs::integers::<usize>().min_value(1).max_value(3)),
    };
    let &(ty, name) = pick(tc, &[(2u8, "i"), (0, "f"), (4, "s"), (3, "e_f")]);
    let dt = col_dtype(ty);
    let elems = (0..list_len)
        .map(|_| {
            if draw_u8(tc, 5) == 0 {
                Scalar::null(dt.clone())
            } else {
                draw_scalar(tc, ty)
            }
        })
        .collect();
    let list = Scalar::list(Arc::new(dt), elems, NonNullable);
    if tc.draw(gs::booleans()) {
        let set = PreparedSet.new_expr(
            PreparedSetData::try_new(list).vortex_expect("valid list"),
            Vec::<Expression>::new(),
        );
        ListContains.new_expr(ListContainsOptions::default(), [set, col(name)])
    } else {
        fn_expr::list_contains(lit(list), col(name))
    }
}

fn draw_leaf(tc: &TestCase) -> Expression {
    match draw_u8(tc, 8) {
        0 | 1 => {
            let ty = draw_u8(tc, 5);
            draw_cmp(tc, draw_typed(tc, ty), draw_typed(tc, ty))
        }
        2 => {
            let rhs = if draw_u8(tc, 4) == 0 {
                Scalar::null(prim(PType::I64, Nullable))
            } else {
                Scalar::from(Some(i64::from(draw_i32(tc))))
            };
            draw_cmp(
                tc,
                cast(draw_typed(tc, 2), prim(PType::I64, Nullable)),
                lit(rhs),
            )
        }
        3 => {
            let s = |tc: &TestCase| {
                if tc.draw(gs::booleans()) {
                    StrictComparison::Strict
                } else {
                    StrictComparison::NonStrict
                }
            };
            let opts = BetweenOptions {
                lower_strict: s(tc),
                upper_strict: s(tc),
            };
            let ty = draw_u8(tc, 5);
            fn_expr::between(
                draw_typed(tc, ty),
                draw_typed(tc, ty),
                draw_typed(tc, ty),
                opts,
            )
        }
        4 => {
            const PATS: &[&str] = &[
                "",
                "prefix",
                "prefix%",
                "pref_x",
                "%suffix",
                "%",
                r"\%%",
                "trailing\\",
                "\u{10FFFF}%",
                "PREFIX%",
            ];
            let pat = lit(if draw_u8(tc, 5) == 0 {
                Scalar::null(DType::Utf8(Nullable))
            } else {
                Scalar::utf8(*pick(tc, PATS), NonNullable)
            });
            let target = if tc.draw(gs::booleans()) {
                col("s")
            } else {
                fn_expr::lower(col("s"))
            };
            Like.new_expr(
                LikeOptions {
                    negated: tc.draw(gs::booleans()),
                    case_insensitive: tc.draw(gs::booleans()),
                },
                [target, pat],
            )
        }
        5 => {
            let targets = [
                col("i"),
                col("f"),
                col("b"),
                col("s"),
                col("d"),
                col("e_f"),
                get_item("x", col("n")),
                get_item("x", col("opt_n")),
                cast(col("i"), prim(PType::I64, Nullable)),
            ];
            let t = pick(tc, &targets).clone();
            if tc.draw(gs::booleans()) {
                fn_expr::is_null(t)
            } else {
                vortex_expr::is_not_null(t)
            }
        }
        6 => {
            let targets = [
                col("f"),
                get_item("x", col("n")),
                get_item("x", col("opt_n")),
                fn_expr::ext_storage(col("e_f")),
                draw_typed(tc, 0),
            ];
            fn_expr::is_nan(pick(tc, &targets).clone())
        }
        7 => draw_list_contains(tc),
        _ => match draw_u8(tc, 2) {
            0 => col("b"),
            1 => draw_cmp(tc, col("b"), draw_lit(tc, 6)),
            _ => draw_lit(tc, 6),
        },
    }
}

fn draw_predicate(tc: &TestCase, depth: usize) -> Expression {
    if depth == 0 {
        return draw_leaf(tc);
    }
    match draw_u8(tc, 4) {
        0 | 1 => draw_leaf(tc),
        2 => vortex_expr::and(draw_predicate(tc, depth - 1), draw_predicate(tc, depth - 1)),
        3 => vortex_expr::or(draw_predicate(tc, depth - 1), draw_predicate(tc, depth - 1)),
        _ => vortex_expr::not(draw_predicate(tc, depth - 1)),
    }
}

fn eval_proof(proof: BoundExpression, zone: &ArrayRef, mask: StatMask) -> VortexResult<bool> {
    let bound = bind_stats(proof, &ZoneStatBinder(zone, mask))?;
    if let Some(res) = bound.as_opt::<Literal>() {
        return Ok(res.as_bool().value() == Some(true));
    }
    let applied = arrays::NullArray::new(1).into_array().apply_bound(&bound)?;
    let sub = substitute_row_count(
        applied,
        &arrays::ConstantArray::new(zone.len() as u64, 1).into_array(),
    )?;
    let mut ctx = SESSION.create_execution_ctx();
    let bools = sub.execute::<Canonical>(&mut ctx)?.into_bool();
    assert_eq!(bools.len(), 1);
    Ok(bools.validity()?.execute_mask(1, &mut ctx)?.value(0) && bools.to_bit_buffer().value(0))
}

fn check_soundness(expr: &BoundExpression, zone: &ArrayRef, mask: StatMask) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let bools = zone
        .clone()
        .apply_bound(expr)?
        .execute::<Canonical>(&mut ctx)?
        .into_bool();
    assert_eq!(bools.len(), zone.len());
    let val = bools.validity()?.execute_mask(bools.len(), &mut ctx)?;
    let bits = bools.to_bit_buffer();
    let rows: Vec<_> = (0..bools.len())
        .map(|r| val.value(r).then(|| bits.value(r)))
        .collect();

    if let Some(f) = expr.falsify(&SESSION)?
        && eval_proof(f.clone(), zone, mask)?
    {
        assert!(
            !rows.contains(&Some(true)),
            "UNSOUND FALSIFIER for {expr}\n{f}\n{rows:?}"
        );
    }
    if let Some(s) = expr.satisfy(&SESSION)?
        && eval_proof(s.clone(), zone, mask)?
    {
        assert!(
            rows.iter().all(|&v| v == Some(true)),
            "UNSOUND SATISFIER for {expr}\n{s}\n{rows:?}"
        );
    }
    Ok(())
}

#[hegel::test(test_cases = 30, print_blob = true)]
fn test_zone_pruning_soundness(tc: TestCase) {
    let zone = draw_zone(&tc).expect("zone construction should succeed");
    let mask = StatMask::draw(&tc);
    let bound = draw_predicate(&tc, 2)
        .bind(zone.dtype())
        .expect("expression should bind");
    check_soundness(&bound, &zone, mask).expect("soundness check should succeed");
    let optimized = bound
        .optimize_recursive()
        .expect("optimization should succeed");
    if optimized != bound {
        check_soundness(&optimized, &zone, mask).expect("optimized soundness check should succeed");
    }
}

#[test]
fn test_pruning_soundness_regressions() -> VortexResult<()> {
    let full = StatMask::FULL;
    let total = |op, l, r| compare_with_mode(op, CompareMode::TOTAL_ORDER, l, r);

    // 1. Chained float -> i32 -> i64 cast guards NaN on [1.0, NaN] and prunes [1.0, 2.0].
    let chained = cast(
        cast(col("f"), prim(PType::I32, NonNullable)),
        prim(PType::I64, NonNullable),
    );
    let (f_chain, s_chain) = (
        total(CompareOperator::Gt, chained.clone(), lit(5i64)),
        total(CompareOperator::Gte, chained, lit(1i64)),
    );
    for (vals, finite) in [([1.0_f32, f32::NAN], false), ([1.0_f32, 2.0_f32], true)] {
        let cols = vec![arrays::PrimitiveArray::from_iter(vals).into_array()];
        let zone =
            arrays::StructArray::try_new(FieldNames::from(["f"]), cols, 2, Validity::NonNullable)?
                .into_array();
        let (bf, bs) = (f_chain.bind(zone.dtype())?, s_chain.bind(zone.dtype())?);
        assert_eq!(
            eval_proof(bf.falsify(&SESSION)?.expect("falsifier"), &zone, full)?,
            finite
        );
        assert_eq!(
            eval_proof(bs.satisfy(&SESSION)?.expect("satisfier"), &zone, full)?,
            finite
        );
        if finite {
            check_soundness(&bf, &zone, full)?;
            check_soundness(&bs, &zone, full)?;
        }
    }

    // 2. Float-backed Extension [Ext(1.0), Ext(NaN)] and nested Ext(Ext(NaN)) decline pruning;
    // Date Extension, Between, PreparedSet/empty ListContains, and Lower still prune/satisfy.
    let ext_ref = f64_ext(NonNullable);
    let nested_ref =
        ForeignExtDType::from_parts(*NESTED_EXT_ID, vec![], DType::Extension(ext_ref.clone()))?;
    let date_ref = Date::new(TimeUnit::Days, NonNullable).erased();
    let ext_arr = arrays::ExtensionArray::new(
        ext_ref.clone(),
        arrays::PrimitiveArray::from_iter([1.0_f64, f64::NAN]).into_array(),
    )
    .into_array();
    let cols = vec![
        ext_arr.clone(),
        arrays::ExtensionArray::new(nested_ref.clone(), ext_arr).into_array(),
        arrays::ExtensionArray::new(
            date_ref.clone(),
            arrays::PrimitiveArray::from_iter([1i32, 2]).into_array(),
        )
        .into_array(),
        arrays::VarBinViewArray::from_iter_str(["Alpha", "Beta"]).into_array(),
    ];
    let zone = arrays::StructArray::try_new(
        FieldNames::from(["e_f", "e_nested", "e_d", "s"]),
        cols,
        2,
        Validity::NonNullable,
    )?
    .into_array();
    let opts = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::Strict,
    };
    let ext_2 = ext_f64(2.0, NonNullable);
    let ext_list = Scalar::list(
        Arc::new(DType::Extension(ext_ref)),
        vec![ext_2.clone(), ext_f64(3.0, NonNullable)],
        NonNullable,
    );
    for expr in [
        total(CompareOperator::Gt, col("e_f"), lit(ext_2.clone())),
        total(
            CompareOperator::NotEq,
            col("e_f"),
            lit(ext_f64(1.0, NonNullable)),
        ),
        compare_with_mode(
            CompareOperator::Gte,
            CompareMode::new(FloatOrder::Ieee754),
            col("e_f"),
            lit(ext_f64(0.0, NonNullable)),
        ),
        total(
            CompareOperator::Gt,
            col("e_nested"),
            lit(Scalar::try_extension_ref(nested_ref, ext_2.clone())?),
        ),
        fn_expr::between(
            col("e_f"),
            lit(ext_2),
            lit(ext_f64(5.0, NonNullable)),
            opts.clone(),
        ),
        fn_expr::list_contains(lit(ext_list), col("e_f")),
    ] {
        let b = expr.bind(zone.dtype())?;
        check_soundness(&b, &zone, full)?;
        assert!(
            b.falsify(&SESSION)?.is_none() && b.satisfy(&SESSION)?.is_none(),
            "expected no proof for {b}"
        );
    }

    let date_s = |d: i32| Scalar::try_extension_ref(date_ref.clone(), Scalar::from(d));
    let (d1, d5, d10) = (date_s(1)?, date_s(5)?, date_s(10)?);
    let dt_date = Arc::new(DType::Extension(date_ref));
    let set = PreparedSet.new_expr(
        PreparedSetData::try_new(Scalar::list(
            Arc::clone(&dt_date),
            vec![d10.clone()],
            NonNullable,
        ))?,
        Vec::<Expression>::new(),
    );
    for expr in [
        total(CompareOperator::Gt, col("e_d"), lit(d10.clone())),
        fn_expr::between(col("e_d"), lit(d10.clone()), lit(d10), opts.clone()),
        fn_expr::list_contains(lit(Scalar::list(dt_date, vec![], NonNullable)), col("e_d")),
        ListContains.new_expr(ListContainsOptions::default(), [set, col("e_d")]),
        total(CompareOperator::Gt, fn_expr::lower(col("s")), lit("z")),
    ] {
        let b = expr.bind(zone.dtype())?;
        assert!(eval_proof(
            b.falsify(&SESSION)?.expect("falsifier"),
            &zone,
            full
        )?);
        check_soundness(&b, &zone, full)?;
    }
    for expr in [
        total(CompareOperator::Gte, col("e_d"), lit(d1.clone())),
        fn_expr::between(col("e_d"), lit(d1), lit(d5), opts),
        total(CompareOperator::Gte, fn_expr::lower(col("s")), lit("a")),
    ] {
        let b = expr.bind(zone.dtype())?;
        assert!(eval_proof(
            b.satisfy(&SESSION)?.expect("satisfier"),
            &zone,
            full
        )?);
        check_soundness(&b, &zone, full)?;
    }
    Ok(())
}

#[test]
fn rewrites_pruning_structural_invariants() -> VortexResult<()> {
    let nested = DType::Struct(
        StructFields::from_iter([("x", prim(PType::F32, Nullable))]),
        NonNullable,
    );
    let scope = DType::Struct(
        StructFields::from_iter([
            ("a", prim(PType::I32, NonNullable)),
            ("f", prim(PType::F32, NonNullable)),
            ("e_f", DType::Extension(f64_ext(NonNullable))),
            ("s", DType::Utf8(NonNullable)),
            ("n", nested),
        ]),
        NonNullable,
    );
    let stat = |e, s: Stat| vortex_expr::stats::stat(e, s.aggregate_fn().expect("stat agg"));
    let falsify = |e: &Expression| e.bind(&scope)?.falsify(&SESSION);
    let satisfy = |e: &Expression| e.bind(&scope)?.satisfy(&SESSION);
    let bind = |e: Expression| e.bind(&scope);

    // >16 elements collapses to a single bounds check.
    let elems = (0..20)
        .rev()
        .map(|v| Scalar::from(Some(v)))
        .chain([Scalar::null(prim(PType::I32, Nullable))])
        .collect();
    let big_list = Scalar::list(Arc::new(prim(PType::I32, Nullable)), elems, NonNullable);
    assert_eq!(
        falsify(&fn_expr::list_contains(lit(big_list), col("a")))?,
        Some(bind(vortex_expr::or(
            vortex_expr::lt(stat(col("a"), Stat::Max), lit(Scalar::from(Some(0i32)))),
            vortex_expr::gt(stat(col("a"), Stat::Min), lit(Scalar::from(Some(19i32))))
        ))?)
    );

    // Like rewrites: prefix, escaped prefix, exact, and conservative declines.
    let (s_min, s_max) = (stat(col("s"), Stat::Min), stat(col("s"), Stat::Max));
    for (pat, exp) in [
        (
            "prefix%",
            vortex_expr::or(
                vortex_expr::gt_eq(s_min.clone(), lit("prefiy")),
                vortex_expr::lt(s_max.clone(), lit("prefix")),
            ),
        ),
        (
            r"\%%",
            vortex_expr::or(
                vortex_expr::gt_eq(s_min.clone(), lit("&")),
                vortex_expr::lt(s_max.clone(), lit("%")),
            ),
        ),
        (
            "exact",
            vortex_expr::or(
                vortex_expr::gt(s_min, lit("exact")),
                vortex_expr::lt(s_max, lit("exact")),
            ),
        ),
    ] {
        assert_eq!(
            falsify(&fn_expr::like(col("s"), lit(pat)))?,
            Some(bind(exp)?)
        );
    }
    let neg_like = Like.new_expr(
        LikeOptions {
            negated: true,
            case_insensitive: false,
        },
        [col("s"), lit("exact")],
    );
    for e in [
        fn_expr::like(col("s"), lit("%suffix")),
        neg_like,
        fn_expr::like(col("s"), col("s")),
        fn_expr::like(col("s"), lit(Scalar::null(DType::Utf8(Nullable)))),
    ] {
        assert_eq!(falsify(&e)?, None);
    }

    // IsNan falsify & satisfy on nested nullable floats and NaN literals.
    let (nf, rc) = (get_item("x", col("n")), RowCount.new_expr(EmptyOptions, []));
    assert_eq!(
        falsify(&fn_expr::is_nan(nf.clone()))?,
        Some(bind(vortex_expr::or(
            vortex_expr::eq(stat(nf.clone(), Stat::NaNCount), lit(0u64)),
            vortex_expr::stats::all_non_nan(nf)
        ))?)
    );
    assert_eq!(
        satisfy(&fn_expr::is_nan(col("f")))?,
        Some(bind(vortex_expr::or(
            vortex_expr::eq(stat(col("f"), Stat::NaNCount), rc.clone()),
            vortex_expr::stats::all_nan(col("f"))
        ))?)
    );
    assert_eq!(
        falsify(&fn_expr::is_nan(lit(f32::NAN)))?,
        Some(bind(vortex_expr::or(
            vortex_expr::eq(lit(1u64), lit(0u64)),
            lit(false)
        ))?)
    );
    assert_eq!(
        satisfy(&fn_expr::is_nan(lit(f32::NAN)))?,
        Some(bind(vortex_expr::or(
            vortex_expr::eq(lit(1u64), rc),
            lit(true)
        ))?)
    );

    // DynamicComparison: int, float (all ops), and conservative decline for float Extension.
    let dyn_gt = fn_expr::dynamic(
        CompareOperator::Gt,
        || Some(10i32.into()),
        prim(PType::I32, NonNullable),
        true,
        col("a"),
    );
    let opts = dyn_gt
        .as_::<DynamicComparison>()
        .with_operator(CompareOperator::Lte, false);
    assert_eq!(
        falsify(&dyn_gt)?,
        Some(bind(
            DynamicComparison.new_expr(opts, [stat(col("a"), Stat::Max)])
        )?)
    );
    for op in [
        CompareOperator::Gte,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Eq,
        CompareOperator::NotEq,
    ] {
        let e = fn_expr::dynamic(
            op,
            || Some(1.0f32.into()),
            prim(PType::F32, NonNullable),
            true,
            col("f"),
        );
        assert_eq!(
            falsify(&e)?.is_some(),
            !matches!(op, CompareOperator::Eq | CompareOperator::NotEq)
        );
    }
    let dyn_ext = fn_expr::dynamic(
        CompareOperator::Gt,
        || ext_f64(2.0, NonNullable).into_value(),
        DType::Extension(f64_ext(NonNullable)),
        true,
        col("e_f"),
    );
    assert_eq!(falsify(&dyn_ext)?, None);
    Ok(())
}
