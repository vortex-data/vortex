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
use crate::builtins::ArrayBuiltins;
use crate::canonical_encoding_id;
use crate::child_to_validity;
use crate::dtype::DType;
use crate::dtype::Nullability;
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

    fn supports(&self, _options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [input, DType::Bool(Nullability::NonNullable)] => mask_supported(input),
            _ => false,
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

    fn simplify<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let mask = node.child(1);
        let Some(mask_constant) = mask.as_constant() else {
            return Ok(None);
        };

        let mask_constant = mask_constant
            .as_bool()
            .value()
            .vortex_expect("Mask must be non-nullable");

        if mask_constant {
            // Mask is all true, so the output is just the input.
            Ok(Some(node.child(0)))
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

/// Whether `execute_canonical` can execute `dtype` to a [`Canonical`] array and mask it.
fn mask_supported(dtype: &DType) -> bool {
    match dtype {
        DType::Extension(ext) => mask_supported(ext.storage_dtype()),
        _ => canonical_encoding_id(dtype).is_some(),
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
    use vortex_error::VortexExpect;
    use vortex_session::VortexSession;

    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::EmptyOptions;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::mask::Mask;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<KernelSession>());

    const MASK: DType = DType::Bool(NonNullable);
    const FSB: DType = DType::FixedSizeBinary(16, NonNullable);

    fn int() -> DType {
        DType::Primitive(PType::I32, NonNullable)
    }

    fn struct_with_fsb() -> DType {
        DType::Struct([("a", FSB)].into_iter().collect::<StructFields>(), Nullable)
    }

    fn union() -> DType {
        let variants = UnionVariants::try_new(
            ["a", "b"].into(),
            vec![int(), DType::Utf8(Nullable)],
            vec![0, 1],
        )
        .vortex_expect("valid union variants");
        DType::Union(variants, NonNullable)
    }

    #[expect(clippy::disallowed_methods, reason = "test-only extension id")]
    fn extension(storage: DType) -> DType {
        DType::Extension(
            ForeignExtDType::from_parts(ExtId::new("test.foreign"), vec![], storage)
                .vortex_expect("valid foreign extension"),
        )
    }

    /// Every input with a canonical encoding is masked by `execute`; `return_dtype` also accepts
    /// `FixedSizeBinary`, which has none and fails to execute.
    #[rstest]
    #[case::primitive(vec![int(), MASK], true)]
    #[case::struct_with_fsb(vec![struct_with_fsb(), MASK], true)]
    #[case::union(vec![union(), MASK], true)]
    #[case::variant(vec![DType::Variant(Nullable), MASK], true)]
    #[case::null(vec![DType::Null, MASK], true)]
    #[case::extension(vec![extension(int()), MASK], true)]
    #[case::fixed_size_binary(vec![FSB, MASK], false)]
    #[case::extension_over_fsb(vec![extension(FSB), MASK], false)]
    #[case::nullable_mask(vec![int(), DType::Bool(Nullable)], false)]
    #[case::one_arg(vec![int()], false)]
    #[case::three_args(vec![int(), MASK, MASK], false)]
    fn mask_supports(#[case] args: Vec<DType>, #[case] supported: bool) {
        assert_eq!(
            SESSION.kernels().supports(&Mask.bind(EmptyOptions), &args),
            supported
        );
    }
}
