// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::BoundExpression;
use crate::Expression;
use crate::expression::unbound_variable;
use crate::traversal::NodeExt;

/// Evaluation of expressions over arrays.
pub trait ArrayExprExt: Sized {
    /// Apply a bound expression to this array, producing a new array in constant time.
    fn apply_bound(self, expr: &BoundExpression) -> VortexResult<ArrayRef>;

    /// Apply the expression to this array, producing a new array in constant time.
    fn apply(self, expr: &Expression) -> VortexResult<ArrayRef>;
}

impl ArrayExprExt for ArrayRef {
    fn apply_bound(self, expr: &BoundExpression) -> VortexResult<ArrayRef> {
        let len = self.len();
        expr.fold_up(|node, children| {
            let Some(scalar_fn) = node.as_scalar() else {
                return Ok(self.clone());
            };

            if let Some(scalar) = scalar_fn.as_opt::<Literal>() {
                return Ok(ConstantArray::new(scalar.clone(), len).into_array());
            }

            Ok(ScalarFnArray::try_new_with_len(scalar_fn.clone(), children, len)?.into_array())
        })
    }

    fn apply(self, expr: &Expression) -> VortexResult<ArrayRef> {
        let len = self.len();
        expr.fold_up(|node, children| {
            // The scope root is the array itself.
            if node.is_root() {
                return Ok(self.clone());
            }
            if let Expression::Variable(name) = node {
                return Err(unbound_variable(name));
            }

            // Manually convert literals to ConstantArray.
            if let Some(scalar) = node.as_opt::<Literal>() {
                return Ok(ConstantArray::new(scalar.clone(), len).into_array());
            }

            // Otherwise wrap the scalar function up in an array over the child arrays.
            let scalar_fn = node
                .as_scalar()
                .vortex_expect("leaves and literals were handled above, so this is a scalar node");
            scalar_fn
                .signature()
                .validate_literals(node.children(), Expression::is::<Literal>)?;
            Ok(ScalarFnArray::try_new_with_len(scalar_fn.clone(), children, len)?.into_array())
        })
    }
}
