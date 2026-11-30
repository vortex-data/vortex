// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis rules for the `vortex-functions` scalar functions, which `vortex-expr` cannot depend
//! on.

use std::ops::Range;
use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex::expr::between;
use vortex::expr::byte_length;
use vortex::expr::case_when;
use vortex::expr::is_null;
use vortex::expr::like;
use vortex::expr::list_contains;
use vortex::expr::list_length;
use vortex::expr::list_sum;
use vortex::expr::lit;
use vortex::expr::lower;
use vortex::expr::merge;
use vortex::expr::nested_case_when;
use vortex::expr::select;
use vortex::expr::strpos;
use vortex::expr::zip_expr;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_expr::arbitrary::Rule;
use vortex_expr::arbitrary::Synthesizer;
use vortex_expr::arbitrary::is_comparable;
use vortex_expr::arbitrary::random_scalar_dtype;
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
        Rule {
            name: "lower",
            fallible: false,
            applies: DType::is_utf8,
            build: |g, u, target, depth| Ok(lower(g.expr(u, target, depth)?)),
        },
        Rule {
            name: "strpos",
            fallible: false,
            applies: |target| matches!(target, DType::Primitive(PType::I64, _)),
            build: |g, u, target, depth| {
                let [input, search] = split_nullability(u, target.nullability())?;
                Ok(strpos(
                    g.expr(u, &DType::Utf8(input), depth)?,
                    g.expr(u, &DType::Utf8(search), depth)?,
                ))
            },
        },
        Rule {
            name: "list_length",
            fallible: false,
            applies: |target| matches!(target, DType::Primitive(PType::U64, _)),
            build: |g, u, target, depth| {
                let element = g.operand_dtype(u, |_| true)?;
                let list = DType::List(Arc::new(element), target.nullability());
                Ok(list_length(g.expr(u, &list, depth)?))
            },
        },
        Rule {
            name: "list_contains",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| {
                let element = g.operand_dtype(u, is_comparable)?;
                let [list, needle] = split_nullability(u, target.nullability())?;
                let list = DType::List(Arc::new(element.clone()), list);
                let expr = list_contains(
                    g.expr(u, &list, depth)?,
                    g.expr(u, &element.with_nullability(needle), depth)?,
                );
                g.checked(u, target, expr)
            },
        },
        Rule {
            // Sums can overflow.
            name: "list_sum",
            fallible: true,
            applies: |target| matches!(target, DType::Primitive(..)),
            build: |g, u, target, depth| {
                let element = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
                let list = DType::List(Arc::new(element), target.nullability());
                let expr = list_sum(g.expr(u, &list, depth)?);
                g.checked(u, target, expr)
            },
        },
        Rule {
            name: "zip",
            fallible: false,
            applies: is_comparable,
            build: |g, u, target, depth| {
                let [if_true, if_false] = split_nullability(u, target.nullability())?;
                Ok(zip_expr(
                    g.expr(u, &DType::Bool(Nullability::NonNullable), depth)?,
                    g.expr(u, &target.with_nullability(if_true), depth)?,
                    g.expr(u, &target.with_nullability(if_false), depth)?,
                ))
            },
        },
        Rule {
            name: "nested_case_when",
            fallible: false,
            applies: is_comparable,
            build: |g, u, target, depth| {
                let pairs = (0..u.int_in_range(1..=3)?)
                    .map(|_| {
                        let condition = DType::Bool(u.arbitrary()?);
                        Ok((g.expr(u, &condition, depth)?, g.expr(u, target, depth)?))
                    })
                    .collect::<arbitrary::Result<Vec<_>>>()?;
                // Without an ELSE, unmatched rows are null.
                let otherwise = if target.is_nullable() && u.arbitrary()? {
                    None
                } else {
                    Some(g.expr(u, target, depth)?)
                };
                Ok(nested_case_when(pairs, otherwise))
            },
        },
        Rule {
            name: "select",
            fallible: false,
            applies: |target| target.as_struct_fields_opt().is_some(),
            build: |g, u, target, depth| {
                let Some(fields) = target.as_struct_fields_opt() else {
                    return g.leaf(u, target);
                };
                // Select the target's fields out of a struct with an extra field.
                let mut names: Vec<FieldName> = fields.names().iter().cloned().collect();
                let mut dtypes: Vec<DType> = fields.fields().collect();
                names.push(FieldName::from("__extra"));
                dtypes.push(random_scalar_dtype(u)?);
                let child = DType::Struct(
                    StructFields::new(names.into(), dtypes),
                    target.nullability(),
                );
                let expr = select(fields.names().clone(), g.expr(u, &child, depth)?);
                g.checked(u, target, expr)
            },
        },
        Rule {
            name: "merge",
            fallible: false,
            applies: |target| !target.is_nullable() && target.as_struct_fields_opt().is_some(),
            build: |g, u, target, depth| {
                let Some(fields) = target.as_struct_fields_opt() else {
                    return g.leaf(u, target);
                };
                // Split the target's fields over two non-nullable structs.
                let split = u.int_in_range(0..=fields.nfields())?;
                let names: Vec<FieldName> = fields.names().iter().cloned().collect();
                let dtypes: Vec<DType> = fields.fields().collect();
                let part = |range: Range<usize>| {
                    DType::Struct(
                        StructFields::new(names[range.clone()].into(), dtypes[range].to_vec()),
                        Nullability::NonNullable,
                    )
                };
                let expr = merge([
                    g.expr(u, &part(0..split), depth)?,
                    g.expr(u, &part(split..names.len()), depth)?,
                ]);
                g.checked(u, target, expr)
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use arbitrary::Unstructured;
    use vortex::expr::Expression;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::arbitrary::random_scalar_dtype;

    use super::synthesizer;

    fn ar<T>(result: arbitrary::Result<T>) -> VortexResult<T> {
        result.map_err(|err| vortex_err!("{err}"))
    }

    /// Deterministic bytes from a 64-bit LCG.
    fn entropy(seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_add(1);
        (0..4096)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                state.to_le_bytes()[7]
            })
            .collect()
    }

    fn collect_ids(expr: &Expression, ids: &mut BTreeSet<String>) {
        if let Expression::Scalar { scalar_fn, .. } = expr {
            ids.insert(scalar_fn.id().to_string());
        }
        for child in expr.children() {
            collect_ids(child, ids);
        }
    }

    #[test]
    fn function_rules_typecheck_and_are_reachable() -> VortexResult<()> {
        let scope = DType::Struct(
            StructFields::new(
                ["n", "s", "l"].into(),
                vec![
                    DType::Primitive(PType::I64, Nullability::Nullable),
                    DType::Utf8(Nullability::NonNullable),
                    DType::List(
                        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
                        Nullability::Nullable,
                    ),
                ],
            ),
            Nullability::NonNullable,
        );
        let synthesizer = synthesizer(&scope).with_fallible();
        let mut ids = BTreeSet::new();
        for seed in 0..2000u64 {
            let bytes = entropy(seed);
            let mut u = Unstructured::new(&bytes);
            let target = match seed % 3 {
                0 => ar(random_scalar_dtype(&mut u))?,
                1 => DType::Primitive(PType::U64, ar(u.arbitrary())?),
                _ => ar(u.choose(synthesizer.paths()))?.1.clone(),
            };
            let expr = ar(synthesizer.synthesize(&mut u, &target))?;
            assert_eq!(expr.return_dtype(&scope)?, target, "{expr}");
            collect_ids(&expr, &mut ids);
        }
        for id in [
            "vortex.between",
            "vortex.byte_length",
            "vortex.case_when",
            "vortex.is_null",
            "vortex.like",
            "vortex.list.contains",
            "vortex.list.length",
            "vortex.list.sum",
            "vortex.lower",
            "vortex.merge",
            "vortex.select",
            "vortex.strpos",
            "vortex.zip",
        ] {
            assert!(ids.contains(id), "{id} never synthesized, got {ids:?}");
        }
        Ok(())
    }
}
