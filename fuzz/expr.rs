// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis rules for the `vortex-functions` scalar functions, which `vortex-expr` cannot depend
//! on.

use arbitrary::Unstructured;
use vortex::expr::between;
use vortex::expr::byte_length;
use vortex::expr::case_when;
use vortex::expr::is_null;
use vortex::expr::like;
use vortex::expr::lit;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_expr::arbitrary::Rule;
use vortex_expr::arbitrary::Synthesizer;
use vortex_expr::arbitrary::is_comparable;
use vortex_expr::arbitrary::split_nullability;

/// A synthesizer over `scope` with the builtin rules and the `vortex-functions` rules.
pub fn synthesizer(scope: &DType) -> Synthesizer {
    function_rules()
        .into_iter()
        .fold(Synthesizer::new(scope), Synthesizer::with_rule)
}

fn strictness(u: &mut Unstructured<'_>) -> arbitrary::Result<StrictComparison> {
    Ok(*u.choose(&[StrictComparison::Strict, StrictComparison::NonStrict])?)
}

fn function_rules() -> Vec<Rule> {
    vec![
        Rule {
            name: "is_null",
            fallible: false,
            applies: |target| *target == DType::Bool(Nullability::NonNullable),
            build: |g, u, _, depth| {
                let operand = g.operand_dtype(u, |_| true)?;
                Ok(is_null(g.expr(u, &operand, depth)?))
            },
        },
        Rule {
            name: "between",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| {
                let operand = g.operand_dtype(u, is_comparable)?;
                let [value, low, high] = split_nullability(u, target.nullability())?;
                let options = BetweenOptions {
                    lower_strict: strictness(u)?,
                    upper_strict: strictness(u)?,
                };
                Ok(between(
                    g.expr(u, &operand.with_nullability(value), depth)?,
                    g.expr(u, &operand.with_nullability(low), depth)?,
                    g.expr(u, &operand.with_nullability(high), depth)?,
                    options,
                ))
            },
        },
        Rule {
            name: "like",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| {
                let [input, pattern] = split_nullability(u, target.nullability())?;
                // A constant, non-null pattern: execution reads it once.
                let mut pattern_value =
                    Scalar::utf8(u.arbitrary::<String>()?, Nullability::NonNullable);
                if pattern.is_nullable() {
                    pattern_value = pattern_value.into_nullable();
                }
                Ok(like(
                    g.expr(u, &DType::Utf8(input), depth)?,
                    lit(pattern_value),
                ))
            },
        },
        Rule {
            name: "byte_length",
            fallible: false,
            applies: |target| matches!(target, DType::Primitive(PType::U64, _)),
            build: |g, u, target, depth| {
                let input = if u.arbitrary()? {
                    DType::Utf8(target.nullability())
                } else {
                    DType::Binary(target.nullability())
                };
                Ok(byte_length(g.expr(u, &input, depth)?))
            },
        },
        Rule {
            name: "case_when",
            fallible: false,
            // Nested branches union their nullability at every level; keep to flat dtypes.
            applies: is_comparable,
            build: |g, u, target, depth| {
                let condition = DType::Bool(u.arbitrary()?);
                Ok(case_when(
                    g.expr(u, &condition, depth)?,
                    g.expr(u, target, depth)?,
                    g.expr(u, target, depth)?,
                ))
            },
        },
    ]
}
