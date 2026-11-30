// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis hooks for the `vortex-functions` scalar functions.
//!
//! See [`vortex_expr::arbitrary`] for how the synthesizer uses them. Add a hook here, and to
//! [`register`], with every new function in this crate.

use std::ops::Range;
use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_expr::Expression;
use vortex_expr::arbitrary::SynthesizeExpr;
use vortex_expr::arbitrary::Synthesizer;
use vortex_expr::arbitrary::is_comparable;
use vortex_expr::arbitrary::random_scalar_dtype;
use vortex_expr::arbitrary::split_nullability;
use vortex_expr::lit;

use crate::between::Between;
use crate::between::BetweenOptions;
use crate::between::StrictComparison;
use crate::byte_length::ByteLength;
use crate::case_when::CaseWhen;
use crate::expr::between;
use crate::expr::byte_length;
use crate::expr::is_nan;
use crate::expr::is_null;
use crate::expr::like;
use crate::expr::list_contains;
use crate::expr::list_length;
use crate::expr::list_sum;
use crate::expr::lower;
use crate::expr::merge;
use crate::expr::nested_case_when;
use crate::expr::select;
use crate::expr::strpos;
use crate::expr::zip_expr;
use crate::is_nan::IsNan;
use crate::is_null::IsNull;
use crate::like::Like;
use crate::list_contains::ListContains;
use crate::list_length::ListLength;
use crate::list_sum::ListSum;
use crate::lower::Lower;
use crate::merge::Merge;
use crate::select::Select;
use crate::strpos::Strpos;
use crate::zip::Zip;

/// Registers the hooks of the `vortex-functions` scalar functions.
pub fn register(synthesizer: Synthesizer) -> Synthesizer {
    synthesizer
        .with(Between)
        .with(ByteLength)
        .with(CaseWhen)
        .with(IsNan)
        .with(IsNull)
        .with(Like)
        .with(ListContains)
        .with(ListLength)
        .with(ListSum)
        .with(Lower)
        .with(Merge)
        .with(Select)
        .with(Strpos)
        .with(Zip)
}

impl SynthesizeExpr for Between {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let operand = g.operand_dtype(u, is_comparable)?;
        let [value, low, high] = split_nullability(u, target.nullability())?;
        let strictness = [StrictComparison::Strict, StrictComparison::NonStrict];
        let options = BetweenOptions {
            lower_strict: *u.choose(&strictness)?,
            upper_strict: *u.choose(&strictness)?,
        };
        Ok(between(
            g.expr(u, &operand.with_nullability(value), depth)?,
            g.expr(u, &operand.with_nullability(low), depth)?,
            g.expr(u, &operand.with_nullability(high), depth)?,
            options,
        ))
    }
}

impl SynthesizeExpr for ByteLength {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::U64, _))
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let input = if u.arbitrary()? {
            DType::Utf8(target.nullability())
        } else {
            DType::Binary(target.nullability())
        };
        Ok(byte_length(g.expr(u, &input, depth)?))
    }
}

impl SynthesizeExpr for CaseWhen {
    /// Branches union their nullability at every nesting level, so only flat dtypes are
    /// synthesized.
    fn applies(&self, target: &DType) -> bool {
        is_comparable(target)
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let pairs = (0..u.int_in_range(1..=3)?)
            .map(|_| {
                let condition = DType::Bool(u.arbitrary()?);
                Ok((g.expr(u, &condition, depth)?, g.expr(u, target, depth)?))
            })
            .collect::<AResult<Vec<_>>>()?;
        // Without an ELSE, unmatched rows are null.
        let otherwise = if target.is_nullable() && u.arbitrary()? {
            None
        } else {
            Some(g.expr(u, target, depth)?)
        };
        Ok(nested_case_when(pairs, otherwise))
    }
}

impl SynthesizeExpr for IsNan {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let float = *u.choose(&[PType::F16, PType::F32, PType::F64])?;
        let input = DType::Primitive(float, target.nullability());
        Ok(is_nan(g.expr(u, &input, depth)?))
    }
}

impl SynthesizeExpr for IsNull {
    fn applies(&self, target: &DType) -> bool {
        *target == DType::Bool(Nullability::NonNullable)
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        _target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let operand = g.operand_dtype(u, |_| true)?;
        Ok(is_null(g.expr(u, &operand, depth)?))
    }
}

impl SynthesizeExpr for Like {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let [input, pattern] = split_nullability(u, target.nullability())?;
        // A constant, non-null pattern: execution reads it once.
        let mut pattern_value = Scalar::utf8(u.arbitrary::<String>()?, Nullability::NonNullable);
        if pattern.is_nullable() {
            pattern_value = pattern_value.into_nullable();
        }
        Ok(like(
            g.expr(u, &DType::Utf8(input), depth)?,
            lit(pattern_value),
        ))
    }
}

impl SynthesizeExpr for ListContains {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let element = g.operand_dtype(u, is_comparable)?;
        let [list, needle] = split_nullability(u, target.nullability())?;
        let list = DType::List(Arc::new(element.clone()), list);
        let expr = list_contains(
            g.expr(u, &list, depth)?,
            g.expr(u, &element.with_nullability(needle), depth)?,
        );
        g.checked(u, target, expr)
    }
}

impl SynthesizeExpr for ListLength {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::U64, _))
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let element = g.operand_dtype(u, |_| true)?;
        let list = DType::List(Arc::new(element), target.nullability());
        Ok(list_length(g.expr(u, &list, depth)?))
    }
}

impl SynthesizeExpr for ListSum {
    /// Sums can overflow.
    fn fallible(&self) -> bool {
        true
    }

    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(..))
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        // The sum widens its element type, so propose an element and check the result.
        let element = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
        let list = DType::List(Arc::new(element), target.nullability());
        let expr = list_sum(g.expr(u, &list, depth)?);
        g.checked(u, target, expr)
    }
}

impl SynthesizeExpr for Lower {
    fn applies(&self, target: &DType) -> bool {
        target.is_utf8()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        Ok(lower(g.expr(u, target, depth)?))
    }
}

impl SynthesizeExpr for Merge {
    fn applies(&self, target: &DType) -> bool {
        !target.is_nullable() && target.as_struct_fields_opt().is_some()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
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
    }
}

impl SynthesizeExpr for Select {
    fn applies(&self, target: &DType) -> bool {
        target.as_struct_fields_opt().is_some()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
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
    }
}

impl SynthesizeExpr for Strpos {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::I64, _))
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let [input, search] = split_nullability(u, target.nullability())?;
        Ok(strpos(
            g.expr(u, &DType::Utf8(input), depth)?,
            g.expr(u, &DType::Utf8(search), depth)?,
        ))
    }
}

impl SynthesizeExpr for Zip {
    fn applies(&self, target: &DType) -> bool {
        is_comparable(target)
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let [if_true, if_false] = split_nullability(u, target.nullability())?;
        Ok(zip_expr(
            g.expr(u, &DType::Bool(Nullability::NonNullable), depth)?,
            g.expr(u, &target.with_nullability(if_true), depth)?,
            g.expr(u, &target.with_nullability(if_false), depth)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use arbitrary::Unstructured;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::Expression;
    use vortex_expr::arbitrary::Synthesizer;
    use vortex_expr::arbitrary::random_scalar_dtype;

    use super::register;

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

    /// Every registered hook typechecks and is reachable from a scope with a list, a string and
    /// a nullable number.
    #[test]
    fn hooks_typecheck_and_are_reachable() -> VortexResult<()> {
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
        let synthesizer = register(Synthesizer::new(&scope)).with_fallible();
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
        for id in synthesizer.function_ids() {
            assert!(
                ids.contains(id.as_str()),
                "{id} never synthesized, got {ids:?}"
            );
        }
        Ok(())
    }
}
