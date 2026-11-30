// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis hooks for the scalar functions defined in `vortex-array`.
//!
//! `literal` and `get_item` are the synthesizer's leaves and have no hook.

use arbitrary::Arbitrary;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::not::Not;
use vortex_array::scalar_fn::builtin::numeric::Numeric;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::pack::Pack;

use super::SynthesizeExpr;
use super::Synthesizer;
use super::has_unique_names;
use super::is_comparable;
use super::split_nullability;
use crate::Expression;
use crate::boolean;
use crate::cast;
use crate::compare;
use crate::fill_null;
use crate::is_not_null;
use crate::lit;
use crate::mask;
use crate::not;
use crate::numeric;
use crate::pack;

/// Registers the hooks of the `vortex-array` scalar functions.
pub fn register(synthesizer: Synthesizer) -> Synthesizer {
    synthesizer
        .with(Not)
        .with(Boolean)
        .with(Compare)
        .with(IsNotNull)
        .with(Pack)
        .with(FillNull)
        .with(Mask)
        .with(Numeric)
        .with(Cast)
}

impl SynthesizeExpr for Not {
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
        Ok(not(g.expr(u, target, depth)?))
    }
}

impl SynthesizeExpr for Boolean {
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
        let op = *u.choose(&[BooleanOperator::And, BooleanOperator::Or])?;
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        Ok(boolean(
            op,
            g.expr(u, &DType::Bool(lhs), depth)?,
            g.expr(u, &DType::Bool(rhs), depth)?,
        ))
    }
}

impl SynthesizeExpr for Compare {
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
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        Ok(compare(
            CompareOperator::arbitrary(u)?,
            g.expr(u, &operand.with_nullability(lhs), depth)?,
            g.expr(u, &operand.with_nullability(rhs), depth)?,
        ))
    }
}

impl SynthesizeExpr for IsNotNull {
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
        Ok(is_not_null(g.expr(u, &operand, depth)?))
    }
}

impl SynthesizeExpr for Pack {
    fn applies(&self, target: &DType) -> bool {
        target.as_struct_fields_opt().is_some_and(has_unique_names)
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
        let children = fields
            .names()
            .iter()
            .zip(fields.fields())
            .map(|(name, field)| Ok((name.clone(), g.expr(u, &field, depth)?)))
            .collect::<AResult<Vec<_>>>()?;
        Ok(pack(children, target.nullability()))
    }
}

impl SynthesizeExpr for FillNull {
    fn applies(&self, target: &DType) -> bool {
        FillNull::supports_dtype(target)
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        // Execution requires a constant, non-null fill value.
        let mut fill = random_scalar(u, &target.as_nonnullable())?;
        if target.is_nullable() {
            fill = fill.into_nullable();
        }
        Ok(fill_null(
            g.expr(u, &target.as_nullable(), depth)?,
            lit(fill),
        ))
    }
}

impl SynthesizeExpr for Mask {
    fn applies(&self, target: &DType) -> bool {
        target.is_nullable()
    }

    fn synthesize(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
        depth: usize,
    ) -> AResult<Expression> {
        let input = target.with_nullability(u.arbitrary()?);
        Ok(mask(
            g.expr(u, &input, depth)?,
            g.expr(u, &DType::Bool(Nullability::NonNullable), depth)?,
        ))
    }
}

impl SynthesizeExpr for Numeric {
    /// Arithmetic can overflow or divide by zero.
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
        let op = *u.choose(&[
            NumericOperator::Add,
            NumericOperator::Sub,
            NumericOperator::Mul,
            NumericOperator::Div,
        ])?;
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        Ok(numeric(
            op,
            g.expr(u, &target.with_nullability(lhs), depth)?,
            g.expr(u, &target.with_nullability(rhs), depth)?,
        ))
    }
}

impl SynthesizeExpr for Cast {
    /// Casts can overflow the target type or drop nulls into a non-nullable one.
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
        let source = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
        Ok(cast(g.expr(u, &source, depth)?, target.clone()))
    }
}
