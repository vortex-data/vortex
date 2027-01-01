// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A shallow null check for scalars and arrays.
//!
//! A present list can contain null elements. Only a null list fails the assertion.

use std::fmt;
use std::fmt::Formatter;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::AnyColumnar;
use crate::ArrayRef;
use crate::Canonical;
use crate::CanonicalView;
use crate::ColumnarView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ConstantArray;
use crate::arrays::ExtensionArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::UnionArray;
use crate::arrays::VariantArray;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::arrays::scalar_fn::ScalarFnProbe;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_canonical;
use crate::scalar_fn::display::ExprDisplay;

/// Removes outer nullability and fails if any evaluated row is null.
///
/// Binding requires a non-nullable form of the input dtype, even for an empty array.
#[derive(Clone)]
pub struct AssertNotNull;

impl AssertNotNull {
    pub(crate) fn try_new(input: ArrayRef) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(AssertNotNull.bind(EmptyOptions), [input])
    }
}

/// Reuse the encoding's outer validity change without rebinding an ordinary cast.
#[derive(Debug)]
pub(crate) struct AssertNotNullReduce<V>(pub V);

impl<V: CastReduce> ArrayParentReduceRule<V> for AssertNotNullReduce<V> {
    type Parent = ExactScalarFn<AssertNotNull>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, AssertNotNull>,
        _: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        V::cast(array, parent.dtype())
    }
}

impl ScalarFnVTable for AssertNotNull {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.assert_not_null");
        *ID
    }

    fn serialize(&self, _: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(Vec::new()))
    }

    fn deserialize(&self, _: &[u8], _: &VortexSession) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn arity(&self, _: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _: &Self::Options, _: usize) -> ChildName {
        ChildName::from("input")
    }

    fn fmt_sql(
        &self,
        _: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "assert_not_null({})", expr.display_child(0))
    }

    fn return_dtype(&self, _: &Self::Options, args: &[DType]) -> VortexResult<DType> {
        non_nullable_dtype(&args[0])
    }

    fn supports(&self, _: SupportsFn<'_>, _: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [source] if source.has_non_nullable_form())
    }

    fn reduce<T: ReduceNode>(&self, _: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let child = node.child(0);

        Ok((!child.node_dtype()?.is_nullable()).then_some(child))
    }

    fn probe_scalar(
        &self,
        _: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<Scalar> {
        args.get(0)?.assert_not_null()
    }

    fn execute(
        &self,
        _: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        if !input.dtype().is_nullable() {
            return Ok(input);
        }

        // A child can fail even when its validity is known in advance.
        let input = input.execute_until::<AnyColumnar>(ctx)?;
        let target = non_nullable_dtype(input.dtype())?;

        if input.is_empty() {
            return Ok(Canonical::try_empty(&target)?.into_array());
        }

        match input.as_::<AnyColumnar>() {
            ColumnarView::Constant(array) => {
                let scalar = array.scalar().assert_not_null()?;

                Ok(ConstantArray::new(scalar, array.len()).into_array())
            }
            ColumnarView::Canonical(array) => assert_not_null_canonical(array, &target, ctx),
        }
    }
}

pub(crate) fn non_nullable_dtype(source: &DType) -> VortexResult<DType> {
    source.try_as_nonnullable().ok_or_else(|| {
        vortex_err!("assert_not_null requires a dtype with a non-nullable form, got {source}")
    })
}

/// Unions, extensions and variants delegate outer validity to a child. The other canonical
/// encodings can check and remove their own validity through their physical cast kernels.
fn assert_not_null_canonical(
    array: CanonicalView<'_>,
    target: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match array {
        CanonicalView::Union(array) => {
            let parts = array.into_owned().into_data_parts();
            let ids = parts
                .type_ids
                .assert_not_null()?
                .execute_until::<AnyColumnar>(ctx)?;

            Ok(UnionArray::try_new(ids, parts.variants, parts.children)?.into_array())
        }
        CanonicalView::Extension(array) => {
            let storage = array
                .storage_array()
                .assert_not_null()?
                .execute_until::<AnyColumnar>(ctx)?;

            Ok(ExtensionArray::try_new(target.as_extension().clone(), storage)?.into_array())
        }
        CanonicalView::Variant(array) => {
            // The core also has a variant dtype. Executing it here would re-enter this kernel.
            let core = array.core_storage();
            vortex_ensure!(
                core.all_valid(ctx)?,
                "Expected non-null variant rows, got a null row"
            );

            let result = VariantArray::try_new(core.assert_not_null()?, array.shredded().cloned())?;

            Ok(result.into_array())
        }
        array => cast_canonical(array, target, ctx)?.ok_or_else(|| {
            vortex_err!(
                "Cannot remove outer nullability from {}",
                array.to_array_ref().dtype()
            )
        }),
    }
}

#[cfg(test)]
mod tests {
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::EmptyMetadata;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::ExtensionArray;
    use crate::arrays::PrimitiveArray;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::extension::ExtDType;
    use crate::extension::tests::Opaque;
    use crate::extension::tests::extension_dtype;
    use crate::scalar::Scalar;
    use crate::test_harness::ExpectedOutcome;
    use crate::test_harness::assert_execution_paths;

    #[test]
    fn test_assert_not_null_preserves_null_elements() -> VortexResult<()> {
        let null = Scalar::null_native::<i32>();
        let input = Scalar::list(null.dtype().clone(), vec![null.clone()], Nullable);
        let expected = Scalar::list(null.dtype().clone(), vec![null], NonNullable);

        assert_eq!(input.assert_not_null()?, expected);
        assert_execution_paths(
            &[ConstantArray::new(input, 1).into_array()],
            |inputs| inputs[0].assert_not_null(),
            ExpectedOutcome::Array(ConstantArray::new(expected, 1).into_array()),
            &mut VortexSession::empty().create_execution_ctx(),
        );

        Ok(())
    }

    #[test]
    fn test_assert_not_null_rejects_null_rows() {
        assert_execution_paths(
            &[PrimitiveArray::from_option_iter([None::<i32>]).into_array()],
            |inputs| inputs[0].assert_not_null(),
            ExpectedOutcome::Error,
            &mut VortexSession::empty().create_execution_ctx(),
        );
    }

    #[test]
    fn test_assert_not_null_empty_constant() {
        let input = ConstantArray::new(Scalar::null_native::<i32>(), 0);

        assert_execution_paths(
            &[input.into_array()],
            |inputs| inputs[0].assert_not_null(),
            ExpectedOutcome::Array(ConstantArray::new(0i32, 0).into_array()),
            &mut VortexSession::empty().create_execution_ctx(),
        );
    }

    #[test]
    fn test_assert_not_null_checks_extension_storage() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let ext = ExtDType::<Opaque>::try_new(EmptyMetadata, Nullable)?.erased();
        let storage = PrimitiveArray::from_option_iter([Some(1i64), None]);
        let input = ExtensionArray::try_new(ext, storage.into_array())?.into_array();

        let result = input.assert_not_null()?;
        assert!(result.execute::<Canonical>(&mut ctx).is_err());

        Ok(())
    }

    #[test]
    fn test_assert_not_null_requires_a_non_nullable_form_at_binding() -> VortexResult<()> {
        let null = Scalar::null(DType::Null);
        let empty = ConstantArray::new(null.clone(), 0).into_array();

        assert!(null.assert_not_null().is_err());
        assert!(empty.assert_not_null().is_err());

        let storage = ConstantArray::new(Scalar::null_native::<i32>(), 0).into_array();
        let ext = extension_dtype(vec![], storage.dtype().clone())?;
        let input = ExtensionArray::try_new(ext, storage)?.into_array();

        assert!(input.assert_not_null().is_err());

        Ok(())
    }
}
