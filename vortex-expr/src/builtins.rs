// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Expression constructors for the scalar functions vortex-array is built on, as methods.

use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::assert_not_null::AssertNotNull;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareOptions;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::not::Not;
use vortex_array::scalar_fn::builtin::numeric::Numeric;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexResult;

use crate::Expression;
use crate::ScalarFnExprExt;

/// Builds expressions over the core scalar functions.
pub trait ExprBuiltins: Sized {
    /// Convert values while preserving outer nullability.
    fn cast(&self, dtype: DType) -> VortexResult<Expression>;

    /// Builds an expression that rejects null rows and preserves nested nullability.
    fn assert_not_null(&self) -> VortexResult<Expression>;

    /// Replace null values with a literal of the same base dtype as the input.
    fn fill_null(&self, fill_value: Expression) -> VortexResult<Expression>;

    /// Get item by field name (for struct types).
    fn get_item(&self, field_name: impl Into<FieldName>) -> VortexResult<Expression>;

    /// Is not null check.
    fn is_not_null(&self) -> VortexResult<Expression>;

    /// Mask the expression using the given boolean mask.
    /// The resulting expression's validity is the intersection of the original expression's
    /// validity.
    fn mask(&self, mask: Expression) -> VortexResult<Expression>;

    /// Boolean negation.
    fn not(&self) -> VortexResult<Expression>;

    // TODO(joe): add an `interleave` expression builtin mirroring `ArrayBuiltins::interleave`.

    /// Compare this expression with another, ordering the values of each type in `compare_mode`.
    fn compare(
        &self,
        rhs: Expression,
        op: CompareOperator,
        compare_mode: CompareMode,
    ) -> VortexResult<Expression>;

    /// Apply a Kleene boolean operator to this expression and another.
    fn boolean(&self, rhs: Expression, op: BooleanOperator) -> VortexResult<Expression>;

    /// Apply an arithmetic operator to this expression and another.
    fn numeric(&self, rhs: Expression, op: NumericOperator) -> VortexResult<Expression>;
}

impl ExprBuiltins for Expression {
    fn cast(&self, dtype: DType) -> VortexResult<Expression> {
        Cast.try_new_expr(dtype, [self.clone()])
    }

    fn assert_not_null(&self) -> VortexResult<Expression> {
        AssertNotNull.try_new_expr(EmptyOptions, [self.clone()])
    }

    fn fill_null(&self, fill_value: Expression) -> VortexResult<Expression> {
        FillNull.try_new_expr(EmptyOptions, [self.clone(), fill_value])
    }

    fn get_item(&self, field_name: impl Into<FieldName>) -> VortexResult<Expression> {
        GetItem.try_new_expr(field_name.into(), [self.clone()])
    }

    fn is_not_null(&self) -> VortexResult<Expression> {
        IsNotNull.try_new_expr(EmptyOptions, [self.clone()])
    }

    fn mask(&self, mask: Expression) -> VortexResult<Expression> {
        Mask.try_new_expr(EmptyOptions, [self.clone(), mask])
    }

    fn not(&self) -> VortexResult<Expression> {
        Not.try_new_expr(EmptyOptions, [self.clone()])
    }

    fn compare(
        &self,
        rhs: Expression,
        op: CompareOperator,
        compare_mode: CompareMode,
    ) -> VortexResult<Expression> {
        Compare.try_new_expr(CompareOptions::new(op, compare_mode), [self.clone(), rhs])
    }

    fn boolean(&self, rhs: Expression, op: BooleanOperator) -> VortexResult<Expression> {
        Boolean.try_new_expr(op, [self.clone(), rhs])
    }

    fn numeric(&self, rhs: Expression, op: NumericOperator) -> VortexResult<Expression> {
        Numeric.try_new_expr(op, [self.clone(), rhs])
    }
}
