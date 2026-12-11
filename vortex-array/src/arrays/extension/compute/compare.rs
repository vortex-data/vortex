// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ConstantArray;
use crate::arrays::Extension;
use crate::arrays::extension::ExtensionArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;

impl CompareKernel for Extension {
    fn compare(
        lhs: ArrayView<'_, Extension>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !lhs.dtype().holds(operator.required_claim()) {
            return Ok(None);
        }

        // Storage values are only comparable when both sides share the same extension dtype.
        if !lhs.dtype().eq_ignore_nullability(rhs.dtype()) {
            return Ok(None);
        }

        // If the RHS is a constant, we can extract the storage scalar.
        if let Some(const_ext) = rhs.as_constant() {
            let storage_scalar = const_ext.as_extension().to_storage_scalar();
            return lhs
                .storage_array()
                .clone()
                .compare(
                    ConstantArray::new(storage_scalar, lhs.len()).into_array(),
                    operator,
                    CompareMode::TOTAL_ORDER,
                )
                .map(Some);
        }

        // If the RHS is an extension array matching ours, we can extract the storage.
        if let Some(rhs_ext) = rhs.as_opt::<Extension>() {
            return lhs
                .storage_array()
                .clone()
                .compare(
                    rhs_ext.storage_array().clone(),
                    operator,
                    CompareMode::TOTAL_ORDER,
                )
                .map(Some);
        }

        // Otherwise, we need the RHS to handle this comparison.
        Ok(None)
    }
}
