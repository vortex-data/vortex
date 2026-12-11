// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `vortex.ext.pack` scalar function.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ReduceNodeValidity;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::is_not_null_node;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_session::registry::CachedId;

use crate::ext_storage::ExtStorage;

/// Wraps a storage array into an [`ExtensionArray`] with the configured [`ExtDTypeRef`].
///
/// Paired with [`ExtStorage`], this lets scan plans and readers optimize away reconstruction
/// when an expression only inspects the storage or its validity.
#[derive(Clone)]
pub struct ExtPack;

impl ScalarFnVTable for ExtPack {
    type Options = ExtDTypeRef;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.ext.pack");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("storage"),
            _ => unreachable!("Invalid child index {child_idx} for ext_pack()"),
        }
    }

    fn return_dtype(&self, ext_dtype: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        vortex_ensure_eq!(&arg_dtypes[0], ext_dtype.storage_dtype());

        Ok(DType::Extension(ext_dtype.clone()))
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        Ok(ReduceNodeValidity::Reduced(is_not_null_node(
            &node.child(0),
        )?))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        ext_dtype: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [storage] if storage == ext_dtype.storage_dtype())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }

    fn execute(
        &self,
        ext_dtype: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let storage = args.get(0)?;

        if let Some(scalar) = storage.as_constant()
            && let Ok(ext_scalar) = Scalar::try_extension_ref(ext_dtype.clone(), scalar.clone())
        {
            return Ok(ConstantArray::new(ext_scalar, args.row_count()).into_array());
        }

        Ok(ExtensionArray::try_new(ext_dtype.clone(), storage)?.into_array())
    }

    fn reduce<T: ReduceNode>(
        &self,
        ext_dtype: &Self::Options,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let child = node.child(0);

        if let Some(scalar) = child.as_constant() {
            return Ok(Scalar::try_extension_ref(ext_dtype.clone(), scalar.clone())
                .ok()
                .map(|ext_scalar| node.new_constant(ext_scalar)));
        }

        if child
            .scalar_fn()
            .is_some_and(|scalar_fn| scalar_fn.is::<ExtStorage>())
            && child.child(0).node_dtype()? == DType::Extension(ext_dtype.clone())
        {
            return Ok(Some(child.child(0)));
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::scalar::Scalar;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_session::VortexSession;
    use vortex_temporal::datetime::Time;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;

    use crate::expr::ext_pack;
    use crate::expr::ext_storage;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    });

    fn ext_dtype(nullability: Nullability) -> ExtDTypeRef {
        Timestamp::new(TimeUnit::Nanoseconds, nullability).erased()
    }

    #[test]
    fn packs_nullable_storage_array() -> VortexResult<()> {
        let dtype = ext_dtype(Nullability::Nullable);
        let storage = PrimitiveArray::from_option_iter([Some(2i64), None, Some(6)]).into_array();
        let expected = ExtensionArray::new(dtype.clone(), storage.clone()).into_array();

        let result = storage.apply(&ext_pack(dtype, root()))?;

        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn rejects_mismatched_storage_dtype() {
        let dtype = ext_dtype(Nullability::NonNullable);
        let storage_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);

        assert!(ext_pack(dtype, root()).bind(&storage_dtype).is_err());
    }

    #[test]
    fn reduces_round_trips_constants_and_validity() -> VortexResult<()> {
        let dtype = ext_dtype(Nullability::Nullable);
        let storage_dtype = dtype.storage_dtype().clone();
        let ext_root_dtype = DType::Extension(dtype.clone());

        let unwrap_pack = ext_storage(ext_pack(dtype.clone(), root())).bind(&storage_dtype)?;
        assert_eq!(
            unwrap_pack.try_optimize_recursive()?,
            Some(root().bind(&storage_dtype)?)
        );

        let pack_unwrap = ext_pack(dtype.clone(), ext_storage(root())).bind(&ext_root_dtype)?;
        assert_eq!(
            pack_unwrap.try_optimize_recursive()?,
            Some(root().bind(&ext_root_dtype)?)
        );

        let validity = is_not_null(ext_pack(dtype.clone(), root())).bind(&storage_dtype)?;
        assert_eq!(
            validity.try_optimize_recursive()?,
            Some(is_not_null(root()).bind(&storage_dtype)?)
        );

        let scalar = Scalar::primitive(7i64, Nullability::Nullable);
        let constant = ConstantArray::new(scalar.clone(), 3).into_array();
        let packed = constant
            .apply(&ext_pack(dtype.clone(), root()))?
            .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(
            packed.as_constant(),
            Some(&Scalar::extension_ref(dtype.clone(), scalar.clone()))
        );

        let const_expr = ext_pack(dtype.clone(), lit(scalar.clone())).bind(&storage_dtype)?;
        assert_eq!(
            const_expr.try_optimize_recursive()?,
            Some(lit(Scalar::extension_ref(dtype, scalar)).bind(&storage_dtype)?)
        );

        Ok(())
    }

    #[test]
    fn preserves_repacking_across_distinct_extension_metadata() -> VortexResult<()> {
        let ns_dtype = Timestamp::new(TimeUnit::Nanoseconds, Nullability::NonNullable).erased();
        let ms_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased();
        let storage = PrimitiveArray::from_iter([1i64, 2, 3]).into_array();
        let input = ExtensionArray::new(ns_dtype.clone(), storage.clone()).into_array();
        let expected = ExtensionArray::new(ms_dtype.clone(), storage).into_array();

        let expr = ext_pack(ms_dtype.clone(), ext_storage(root()));
        let bound = expr.bind(&DType::Extension(ns_dtype))?;
        let optimized = bound.try_optimize_recursive()?.unwrap_or(bound);
        assert_eq!(optimized.dtype(), &DType::Extension(ms_dtype));

        let result = input.apply(&expr)?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn out_of_range_constant_storage_does_not_panic() -> VortexResult<()> {
        let time_dtype = Time::new(TimeUnit::Seconds, Nullability::NonNullable).erased();
        let storage_dtype = time_dtype.storage_dtype().clone();
        let out_of_range = Scalar::primitive(86_400i32, Nullability::NonNullable);

        let expr = ext_pack(time_dtype.clone(), lit(out_of_range.clone())).bind(&storage_dtype)?;
        assert_eq!(expr.try_optimize_recursive()?, None);

        let constant = ConstantArray::new(out_of_range, 2).into_array();
        let packed = constant
            .apply(&ext_pack(time_dtype.clone(), root()))?
            .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(packed.dtype(), &DType::Extension(time_dtype));
        assert!(packed.as_constant().is_none());

        Ok(())
    }
}
