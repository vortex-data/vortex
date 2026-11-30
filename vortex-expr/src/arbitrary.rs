// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Type-directed synthesis of arbitrary, well-typed [`Expression`] trees.
//!
//! Generation runs backwards from a target [`DType`]: the [`Synthesizer`] picks a [`Rule`] that
//! can produce the target, and the rule synthesizes children of the dtypes it demands. Leaves are
//! literals and field paths of the scope. Every synthesized expression has
//! [`Expression::return_dtype`] equal to its target, so consumers can check the type inference,
//! the optimizer and execution against that target.
//!
//! The builtin rules cover the scalar functions in `vortex-array`. Crates higher in the
//! dependency graph register theirs with [`Synthesizer::with_rule`].

use arbitrary::Arbitrary;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;

use crate::Expression;
use crate::boolean;
use crate::cast;
use crate::compare;
use crate::fill_null;
use crate::get_item;
use crate::is_not_null;
use crate::lit;
use crate::mask;
use crate::not;
use crate::numeric;
use crate::pack;
use crate::root;

/// Default depth budget: the number of rule applications on any root-to-leaf path.
pub const MAX_DEPTH: usize = 4;

/// Maximum number of scope field paths available as leaves.
const MAX_PATHS: usize = 32;

/// Synthesizes an expression of exactly the target dtype. `depth` is the remaining budget to
/// pass to [`Synthesizer::expr`] for children.
pub type RuleBuild = fn(&Synthesizer, &mut Unstructured<'_>, &DType, usize) -> AResult<Expression>;

/// One production of the expression space, typically one scalar function.
pub struct Rule {
    /// Name of the production, for tests and diagnostics.
    pub name: &'static str,
    /// Whether the production may error at runtime on valid input, such as an overflowing add.
    /// Fallible rules are only used by [`Synthesizer::with_fallible`].
    pub fallible: bool,
    /// Whether the production can produce the target dtype.
    pub applies: fn(&DType) -> bool,
    /// Builds an expression whose return dtype is exactly the target dtype.
    pub build: RuleBuild,
}

/// Generates well-typed expressions over a scope dtype.
pub struct Synthesizer {
    scope: DType,
    /// Field paths of the scope with their dtypes, the root included.
    paths: Vec<(Expression, DType)>,
    rules: Vec<Rule>,
    fallible: bool,
}

impl Synthesizer {
    /// Creates a synthesizer over `scope` with the infallible builtin rules.
    pub fn new(scope: &DType) -> Self {
        let mut paths = Vec::new();
        collect_paths(root(), scope, &mut paths);
        Self {
            scope: scope.clone(),
            paths,
            rules: builtin_rules(),
            fallible: false,
        }
    }

    /// Also uses rules that may legitimately error at runtime.
    pub fn with_fallible(mut self) -> Self {
        self.fallible = true;
        self
    }

    /// Registers an additional rule.
    pub fn with_rule(mut self, rule: Rule) -> Self {
        self.rules.push(rule);
        self
    }

    /// Field paths of the scope with their dtypes.
    pub fn paths(&self) -> &[(Expression, DType)] {
        &self.paths
    }

    /// Synthesizes an expression returning exactly `target` with the default depth budget.
    pub fn synthesize(&self, u: &mut Unstructured<'_>, target: &DType) -> AResult<Expression> {
        self.expr(u, target, MAX_DEPTH)
    }

    /// Synthesizes an expression returning exactly `target` using at most `depth` rules on any
    /// path.
    pub fn expr(
        &self,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        if depth > 0 && !u.ratio(1, 4)? {
            let rules: Vec<&Rule> = self
                .rules
                .iter()
                .filter(|rule| (self.fallible || !rule.fallible) && (rule.applies)(target))
                .collect();
            if !rules.is_empty() {
                let rule = u.choose(&rules)?;
                return (rule.build)(self, u, target, depth - 1);
            }
        }
        self.leaf(u, target)
    }

    /// Returns `expr` if it returns exactly `target`, or else a leaf.
    ///
    /// Lets rules propose children forwards when inverting a function's typing is awkward, such
    /// as a sum whose result type widens its input.
    pub fn checked(
        &self,
        u: &mut Unstructured<'_>,
        target: &DType,
        expr: Expression,
    ) -> AResult<Expression> {
        if expr.return_dtype(&self.scope).ok().as_ref() == Some(target) {
            return Ok(expr);
        }
        self.leaf(u, target)
    }

    /// A scope path of exactly `target`, or else a literal.
    pub fn leaf(&self, u: &mut Unstructured<'_>, target: &DType) -> AResult<Expression> {
        let paths: Vec<&Expression> = self
            .paths
            .iter()
            .filter(|(_, dtype)| dtype == target)
            .map(|(expr, _)| expr)
            .collect();
        if !paths.is_empty() && u.ratio(3, 4)? {
            return Ok((*u.choose(&paths)?).clone());
        }
        Ok(lit(random_scalar(u, target)?))
    }

    /// A dtype for an operand whose own dtype the target does not determine, such as the input
    /// of a comparison. Prefers the dtypes of scope paths so that expressions read the data.
    pub fn operand_dtype(
        &self,
        u: &mut Unstructured<'_>,
        accept: fn(&DType) -> bool,
    ) -> AResult<DType> {
        let dtypes: Vec<&DType> = self
            .paths
            .iter()
            .map(|(_, dtype)| dtype)
            .filter(|dtype| accept(dtype))
            .collect();
        if !dtypes.is_empty() && u.ratio(3, 4)? {
            return Ok(u.choose(&dtypes)?.with_nullability(u.arbitrary()?));
        }
        Ok(random_scalar_dtype(u)?.with_nullability(u.arbitrary()?))
    }
}

/// Splits a result nullability over `N` operands whose nullabilities are OR-ed into it.
pub fn split_nullability<const N: usize>(
    u: &mut Unstructured<'_>,
    result: Nullability,
) -> AResult<[Nullability; N]> {
    let mut split = [Nullability::NonNullable; N];
    if result == Nullability::Nullable {
        for n in &mut split {
            *n = u.arbitrary()?;
        }
        split[u.choose_index(N)?] = Nullability::Nullable;
    }
    Ok(split)
}

/// A primitive, boolean or string dtype, which every comparison supports.
pub fn random_scalar_dtype(u: &mut Unstructured<'_>) -> AResult<DType> {
    let nullability = u.arbitrary()?;
    Ok(match u.int_in_range(0..=3)? {
        0 => DType::Bool(nullability),
        1 => DType::Utf8(nullability),
        _ => DType::Primitive(u.arbitrary()?, nullability),
    })
}

/// Whether comparisons can execute on `dtype`.
pub fn is_comparable(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
    )
}

fn collect_paths(expr: Expression, dtype: &DType, paths: &mut Vec<(Expression, DType)>) {
    if paths.len() >= MAX_PATHS {
        return;
    }
    if let DType::Struct(fields, nullability) = dtype {
        for (name, field) in fields.names().iter().zip(fields.fields()) {
            // A field of a nullable struct is nullable.
            let field = field.union_nullability(*nullability);
            collect_paths(get_item(name.clone(), expr.clone()), &field, paths);
        }
    }
    paths.push((expr, dtype.clone()));
}

fn builtin_rules() -> Vec<Rule> {
    vec![
        Rule {
            name: "not",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| Ok(not(g.expr(u, target, depth)?)),
        },
        Rule {
            name: "boolean",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| {
                let op = *u.choose(&[BooleanOperator::And, BooleanOperator::Or])?;
                let [l, r] = split_nullability(u, target.nullability())?;
                Ok(boolean(
                    op,
                    g.expr(u, &DType::Bool(l), depth)?,
                    g.expr(u, &DType::Bool(r), depth)?,
                ))
            },
        },
        Rule {
            name: "compare",
            fallible: false,
            applies: DType::is_boolean,
            build: |g, u, target, depth| {
                let operand = g.operand_dtype(u, is_comparable)?;
                let [l, r] = split_nullability(u, target.nullability())?;
                Ok(compare(
                    CompareOperator::arbitrary(u)?,
                    g.expr(u, &operand.with_nullability(l), depth)?,
                    g.expr(u, &operand.with_nullability(r), depth)?,
                ))
            },
        },
        Rule {
            name: "is_not_null",
            fallible: false,
            applies: |target| *target == DType::Bool(Nullability::NonNullable),
            build: |g, u, _, depth| {
                let operand = g.operand_dtype(u, |_| true)?;
                Ok(is_not_null(g.expr(u, &operand, depth)?))
            },
        },
        Rule {
            name: "pack",
            fallible: false,
            applies: |target| target.as_struct_fields_opt().is_some_and(has_unique_names),
            build: |g, u, target, depth| {
                let Some(fields) = target.as_struct_fields_opt() else {
                    return g.leaf(u, target);
                };
                let children = fields
                    .names()
                    .iter()
                    .zip(fields.fields())
                    .map(|(name, field)| Ok((name.clone(), g.expr(u, &field, depth)?)))
                    .collect::<AResult<Vec<_>>>()?;
                Ok(pack(children, target.nullability()))
            },
        },
        Rule {
            name: "fill_null",
            fallible: false,
            applies: FillNull::supports_dtype,
            build: |g, u, target, depth| {
                // Execution requires a constant, non-null fill value.
                let mut fill = random_scalar(u, &target.as_nonnullable())?;
                if target.is_nullable() {
                    fill = fill.into_nullable();
                }
                Ok(fill_null(
                    g.expr(u, &target.as_nullable(), depth)?,
                    lit(fill),
                ))
            },
        },
        Rule {
            name: "mask",
            fallible: false,
            applies: DType::is_nullable,
            build: |g, u, target, depth| {
                let input = target.with_nullability(u.arbitrary()?);
                Ok(mask(
                    g.expr(u, &input, depth)?,
                    g.expr(u, &DType::Bool(Nullability::NonNullable), depth)?,
                ))
            },
        },
        Rule {
            name: "numeric",
            fallible: true,
            applies: |target| matches!(target, DType::Primitive(..)),
            build: |g, u, target, depth| {
                let op = *u.choose(&[
                    NumericOperator::Add,
                    NumericOperator::Sub,
                    NumericOperator::Mul,
                    NumericOperator::Div,
                ])?;
                let [l, r] = split_nullability(u, target.nullability())?;
                Ok(numeric(
                    op,
                    g.expr(u, &target.with_nullability(l), depth)?,
                    g.expr(u, &target.with_nullability(r), depth)?,
                ))
            },
        },
        Rule {
            name: "cast",
            fallible: true,
            applies: |target| matches!(target, DType::Primitive(..)),
            build: |g, u, target, depth| {
                let source = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
                Ok(cast(g.expr(u, &source, depth)?, target.clone()))
            },
        },
    ]
}

fn has_unique_names(fields: &StructFields) -> bool {
    let names = fields.names();
    names
        .iter()
        .enumerate()
        .all(|(i, name)| !names.iter().skip(i + 1).any(|other| other == name))
}

/// Generates a projection packing synthesized fields, or `None` to scan with the identity
/// projection. Uses only infallible rules.
pub fn projection_expr(u: &mut Unstructured<'_>, scope: &DType) -> AResult<Option<Expression>> {
    if scope.as_struct_fields_opt().is_none() || u.ratio(1, 8)? {
        return Ok(None);
    }
    let synthesizer = Synthesizer::new(scope);
    let fields = (0..u.int_in_range(0..=4usize)?)
        .map(|i| {
            let dtype = if u.ratio(2, 3)? {
                u.choose(synthesizer.paths())?.1.clone()
            } else {
                random_scalar_dtype(u)?
            };
            Ok((FieldName::from(format!("f{i}")), dtype))
        })
        .collect::<AResult<Vec<_>>>()?;
    let (names, dtypes): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
    let target = DType::Struct(StructFields::new(names.into(), dtypes), u.arbitrary()?);
    synthesizer.synthesize(u, &target).map(Some)
}

/// Generates a boolean filter, or `None` to scan unfiltered. Uses only infallible rules.
pub fn filter_expr(u: &mut Unstructured<'_>, scope: &DType) -> AResult<Option<Expression>> {
    if scope.as_struct_fields_opt().is_none() || u.ratio(1, 8)? {
        return Ok(None);
    }
    let target = DType::Bool(u.arbitrary()?);
    Synthesizer::new(scope).synthesize(u, &target).map(Some)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use arbitrary::Unstructured;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::Synthesizer;
    use super::random_scalar_dtype;
    use crate::Expression;

    fn ar<T>(result: arbitrary::Result<T>) -> VortexResult<T> {
        result.map_err(|err| vortex_err!("{err}"))
    }

    fn scope() -> DType {
        let inner = DType::Struct(
            StructFields::new(
                ["x", "s"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Utf8(Nullability::Nullable),
                ],
            ),
            Nullability::Nullable,
        );
        DType::Struct(
            StructFields::new(
                ["a", "b", "inner"].into(),
                vec![
                    DType::Primitive(PType::I64, Nullability::Nullable),
                    DType::Bool(Nullability::NonNullable),
                    inner,
                ],
            ),
            Nullability::NonNullable,
        )
    }

    /// Deterministic bytes from a 64-bit LCG, so tests need no RNG dependency.
    fn entropy(seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_add(1);
        (0..4096)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect()
    }

    fn collect_ids(expr: &Expression, ids: &mut BTreeSet<String>) {
        if let Expression::Scalar { scalar_fn, .. } = expr {
            ids.insert(scalar_fn.id().to_string());
        }
        for child in expr.children().iter() {
            collect_ids(child, ids);
        }
    }

    #[test]
    fn synthesized_expressions_have_target_dtype() -> VortexResult<()> {
        let scope = scope();
        let synthesizer = Synthesizer::new(&scope).with_fallible();
        let mut ids = BTreeSet::new();
        for seed in 0..500usize {
            let bytes = entropy(seed as u64);
            let mut u = Unstructured::new(&bytes);
            let target = if seed % 2 == 0 {
                ar(random_scalar_dtype(&mut u))?
            } else {
                synthesizer.paths()[seed % synthesizer.paths().len()]
                    .1
                    .clone()
            };
            let expr = ar(synthesizer.synthesize(&mut u, &target))?;
            assert_eq!(expr.return_dtype(&scope)?, target, "{expr}");
            assert_eq!(expr.bind(&scope)?.dtype(), &target, "{expr}");
            collect_ids(&expr, &mut ids);
        }
        for id in [
            "vortex.not",
            "vortex.boolean",
            "vortex.compare",
            "vortex.is_not_null",
            "vortex.pack",
            "vortex.fill_null",
            "vortex.mask",
            "vortex.numeric",
            "vortex.cast",
        ] {
            assert!(ids.contains(id), "{id} never synthesized, got {ids:?}");
        }
        Ok(())
    }
}
