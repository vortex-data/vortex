// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod kernel;

pub use kernel::*;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::masked::mask_validity_canonical;
use crate::arrays::scalar_fn::ScalarFnProbe;
use crate::builtins::ArrayBuiltins;
use crate::child_to_validity;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ReduceNodeValidity;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::operators::BooleanOperator;
use crate::scalar_fn::is_not_null_node;

/// An expression that masks an input based on a boolean mask.
///
/// Where the mask is true, the input value is retained; where the mask is false, the output is
/// null. In other words, this performs an intersection of the input's validity with the mask.
#[derive(Clone)]
pub struct Mask;

impl Mask {
    /// Creates a lazy mask operation over `input`.
    ///
    /// # Errors
    ///
    /// Returns an error if the children have different lengths or `mask` is not non-nullable
    /// boolean data.
    pub fn try_new(input: ArrayRef, mask: ArrayRef) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(Mask.bind(EmptyOptions), [input, mask])
    }
}

impl ScalarFnVTable for Mask {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.mask");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![]))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            1 => ChildName::from("mask"),
            _ => unreachable!("Invalid child index {} for Mask expression", child_idx),
        }
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        vortex_ensure_eq!(
            arg_dtypes[1],
            DType::Bool(Nullability::NonNullable),
            "The mask argument to 'mask' must be a non-nullable boolean array"
        );
        Ok(arg_dtypes[0].as_nullable())
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [_, DType::Bool(Nullability::NonNullable)])
    }

    fn probe_scalar(
        &self,
        _options: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<Scalar> {
        if bool::try_from(args.get(1)?)? {
            args.branch(0)
        } else {
            Ok(Scalar::null(args.dtype().clone()))
        }
    }

    fn execute(
        &self,
        _options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let mask_array = args.get(1)?;

        if let Some(result) = execute_constant(&input, &mask_array)? {
            return Ok(result);
        }

        execute_canonical(input, mask_array, ctx)
    }

    fn reduce<T: ReduceNode>(&self, _options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        // An input of the null dtype is null in every row whatever the mask selects, so neither
        // the input nor the mask needs to be evaluated.
        let input_dtype = node.child(0).node_dtype()?;
        if input_dtype == DType::Null {
            return Ok(Some(node.new_constant(Scalar::null(input_dtype))));
        }

        let mask = node.child(1);
        let Some(mask_constant) = mask.as_constant() else {
            return Ok(None);
        };

        let mask_constant = mask_constant
            .as_bool()
            .value()
            .vortex_expect("Mask must be non-nullable");

        if mask_constant {
            // Mask is all true, so the output is just the input, widened to the nullable dtype
            // that `mask` returns.
            let input = node.child(0);
            let input_dtype = input.node_dtype()?;
            if input_dtype.is_nullable() {
                Ok(Some(input))
            } else {
                Ok(Some(input.new_node(
                    Cast.bind(input_dtype.as_nullable()),
                    std::slice::from_ref(&input),
                )?))
            }
        } else {
            // Mask is all false, so the output is all nulls.
            let input_dtype = node.child(0).node_dtype()?;
            Ok(Some(
                node.new_constant(Scalar::null(input_dtype.as_nullable())),
            ))
        }
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        let input_validity = is_not_null_node(&node.child(0))?;
        Ok(ReduceNodeValidity::Reduced(input_validity.new_node(
            Boolean.bind(BooleanOperator::And),
            &[input_validity.clone(), node.child(1)],
        )?))
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// Try to handle masking when at least one of the input or mask is a constant array.
///
/// Returns `Ok(Some(result))` if the constant case was handled, `Ok(None)` if not.
fn execute_constant(input: &ArrayRef, mask_array: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
    let len = input.len();

    if let Some(constant_mask) = mask_array.as_opt::<Constant>() {
        let mask_value = constant_mask.scalar().as_bool().value().unwrap_or(false);
        return if mask_value {
            input.cast(input.dtype().as_nullable()).map(Some)
        } else {
            Ok(Some(
                ConstantArray::new(Scalar::null(input.dtype().as_nullable()), len).into_array(),
            ))
        };
    }

    if let Some(constant_input) = input.as_opt::<Constant>()
        && constant_input.scalar().is_null()
    {
        return Ok(Some(
            ConstantArray::new(Scalar::null(input.dtype().as_nullable()), len).into_array(),
        ));
    }

    Ok(None)
}

/// Execute the mask by materializing both inputs to their canonical forms.
fn execute_canonical(
    input: ArrayRef,
    mask_array: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = child_to_validity(Some(&mask_array), Nullability::Nullable);
    let canonical = input.execute::<Canonical>(ctx)?;
    Ok(mask_validity_canonical(canonical, validity, ctx)?.into_array())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::DictArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::fill_null::FillNull;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn null_dict(len: usize) -> VortexResult<ArrayRef> {
        let codes = ConstantArray::new(0u64, len).into_array();
        Ok(DictArray::try_new(codes, NullArray::new(1).into_array())?.into_array())
    }

    /// An input of the null dtype is null whatever the mask selects, so a failing mask is never
    /// executed, whichever encoding the input uses.
    #[rstest]
    #[case::null(NullArray::new(2).into_array())]
    #[case::dict(null_dict(2)?)]
    fn null_dtype_input_skips_failing_mask(#[case] input: ArrayRef) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let failing_mask = BoolArray::from_iter([Some(true), None])
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;
        let masked = input.mask(failing_mask)?;

        assert!(masked.execute_scalar(1, &mut ctx)?.is_null());
        assert_arrays_eq!(masked, NullArray::new(2), &mut ctx);
        Ok(())
    }

    #[test]
    fn null_input_skips_fallible_mask() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let zero = buffer![0u32, 0].into_array();
        let mask = zero.numeric(zero.clone(), NumericOperator::Div)?.compare(
            zero,
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )?;
        let input = ConstantArray::new(Scalar::null_native::<i32>(), 2).into_array();
        let masked = input.clone().mask(mask)?;
        assert!(masked.execute_scalar(0, &mut ctx)?.is_null());
        assert!(
            masked
                .repeated_probe()
                .execute_scalar(1, &mut ctx)?
                .is_null()
        );
        assert_arrays_eq!(masked, input, &mut ctx);
        Ok(())
    }

    /// A comparison with an all-false mask is null without evaluating its other operand, here a
    /// cast that fails, as it is after the expression optimizer folds the mask.
    #[test]
    fn compare_with_all_false_mask_skips_other_operand() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = Validity::Array(BoolArray::from_iter([false]).into_array());
        let input = PrimitiveArray::new(buffer![0i32], validity).into_array();
        let failing_cast = input.cast(DType::Primitive(PType::I32, Nullability::NonNullable))?;
        let all_false = ConstantArray::new(false, 1).into_array();
        let masked = input.mask(FillNull::try_new(all_false.clone(), all_false)?.into_array())?;

        let result =
            failing_cast.compare(masked, CompareOperator::Gte, CompareMode::TOTAL_ORDER)?;

        let expected = ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), 1);
        assert!(result.execute_scalar(0, &mut ctx)?.is_null());
        assert!(
            result
                .repeated_probe()
                .execute_scalar(0, &mut ctx)?
                .is_null()
        );
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }
}
