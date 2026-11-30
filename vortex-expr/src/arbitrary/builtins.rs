// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis hooks for the scalar functions defined in `vortex-array`.
//!
//! [`Literal`] is a leaf hook. Field paths of the scope are the other leaves, and the [`GetItem`]
//! hook also reads fields of synthesized structs.

use arbitrary::Arbitrary;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareOptions;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::not::Not;
use vortex_array::scalar_fn::builtin::numeric::Numeric;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_array::scalar_fn::builtin::pack::PackOptions;

use super::Arg;
use super::Call;
use super::SynthesizeExpr;
use super::Synthesizer;
use super::has_unique_names;
use super::is_comparable;
use super::random_scalar_dtype;
use super::split_nullability;

/// Registers the hooks of the `vortex-array` scalar functions.
pub fn register(synthesizer: Synthesizer) -> Synthesizer {
    synthesizer
        .with(Literal)
        .with(Not)
        .with(Boolean)
        .with(Compare)
        .with(IsNotNull)
        .with(Pack)
        .with(GetItem)
        .with(FillNull)
        .with(Mask)
        .with(Numeric)
        .with(Cast)
}

impl SynthesizeExpr for Literal {
    fn leaf(&self) -> bool {
        true
    }

    /// Every dtype the array generators produce has arbitrary scalars.
    fn applies(&self, target: &DType) -> bool {
        !matches!(
            target,
            DType::FixedSizeBinary(..) | DType::Variant(_) | DType::Extension(_)
        )
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<Scalar>>> {
        Ok(Some(Call::new(random_scalar(u, target)?, [])))
    }
}

impl SynthesizeExpr for Not {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        _u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        Ok(Some(Call::new(EmptyOptions, [Arg::Expr(target.clone())])))
    }
}

impl SynthesizeExpr for Boolean {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<BooleanOperator>>> {
        let op = *u.choose(&[BooleanOperator::And, BooleanOperator::Or])?;
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        Ok(Some(Call::new(
            op,
            [Arg::Expr(DType::Bool(lhs)), Arg::Expr(DType::Bool(rhs))],
        )))
    }
}

impl SynthesizeExpr for Compare {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<CompareOptions>>> {
        let operand = g.operand_dtype(u, is_comparable)?;
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        let float_order = *u.choose(&[
            FloatOrder::ZerosEqual,
            FloatOrder::TotalOrder,
            FloatOrder::Canonical,
            FloatOrder::Ieee754,
        ])?;
        let options = CompareOptions::new(
            CompareOperator::arbitrary(u)?,
            CompareMode::new(float_order),
        );
        Ok(Some(Call::new(
            options,
            [
                Arg::Expr(operand.with_nullability(lhs)),
                Arg::Expr(operand.with_nullability(rhs)),
            ],
        )))
    }
}

impl SynthesizeExpr for IsNotNull {
    fn applies(&self, target: &DType) -> bool {
        *target == DType::Bool(Nullability::NonNullable)
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        _target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let operand = g.operand_dtype(u, |_| true)?;
        Ok(Some(Call::new(EmptyOptions, [Arg::Expr(operand)])))
    }
}

impl SynthesizeExpr for Pack {
    fn applies(&self, target: &DType) -> bool {
        target.as_struct_fields_opt().is_some_and(has_unique_names)
    }

    fn call(
        &self,
        _g: &Synthesizer,
        _u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<PackOptions>>> {
        let Some(fields) = target.as_struct_fields_opt() else {
            return Ok(None);
        };
        let options = PackOptions {
            names: fields.names().clone(),
            nullability: target.nullability(),
        };
        Ok(Some(Call::new(options, fields.fields().map(Arg::Expr))))
    }
}

impl SynthesizeExpr for GetItem {
    fn applies(&self, _target: &DType) -> bool {
        true
    }

    /// Reads the target out of a synthesized struct, which exercises the rewrites of a field
    /// read over a pack or a mask.
    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<FieldName>>> {
        // A field of a nullable struct is nullable, so only a nullable target may come from a
        // nullable struct, and then the field itself may have either nullability.
        let struct_nullability = if target.is_nullable() {
            u.arbitrary()?
        } else {
            Nullability::NonNullable
        };
        let field = if struct_nullability.is_nullable() {
            target.with_nullability(u.arbitrary()?)
        } else {
            target.clone()
        };
        let name = FieldName::from("field");
        let extra = (FieldName::from("extra"), random_scalar_dtype(u)?);
        let (names, dtypes): (Vec<_>, Vec<_>) = if u.arbitrary()? {
            [(name.clone(), field), extra].into_iter().unzip()
        } else {
            [extra, (name.clone(), field)].into_iter().unzip()
        };
        let input = DType::Struct(StructFields::new(names.into(), dtypes), struct_nullability);
        Ok(Some(Call::new(name, [Arg::Expr(input)])))
    }
}

impl SynthesizeExpr for FillNull {
    fn applies(&self, target: &DType) -> bool {
        FillNull::supports_dtype(target)
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        // Execution requires a constant, non-null fill value.
        let mut fill = random_scalar(u, &target.as_nonnullable())?;
        if target.is_nullable() {
            fill = fill.into_nullable();
        }
        Ok(Some(Call::new(
            EmptyOptions,
            [Arg::Expr(target.as_nullable()), Arg::Literal(fill)],
        )))
    }
}

impl SynthesizeExpr for Mask {
    fn applies(&self, target: &DType) -> bool {
        target.is_nullable()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let input = target.with_nullability(u.arbitrary()?);
        Ok(Some(Call::new(
            EmptyOptions,
            [
                Arg::Expr(input),
                Arg::Expr(DType::Bool(Nullability::NonNullable)),
            ],
        )))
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

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<NumericOperator>>> {
        let op = *u.choose(&[
            NumericOperator::Add,
            NumericOperator::Sub,
            NumericOperator::Mul,
            NumericOperator::Div,
        ])?;
        let [lhs, rhs] = split_nullability(u, target.nullability())?;
        Ok(Some(Call::new(
            op,
            [
                Arg::Expr(target.with_nullability(lhs)),
                Arg::Expr(target.with_nullability(rhs)),
            ],
        )))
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

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<DType>>> {
        let source = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
        Ok(Some(Call::new(target.clone(), [Arg::Expr(source)])))
    }
}
