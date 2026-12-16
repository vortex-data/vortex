// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reconstructs extension values from their storage in a scan plan.
//!
//! A scan can read the storage of an extension and use [`ExtPack`] to return whole values.
//! If the caller only asks for the storage or its validity, the optimizer can remove the pack.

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
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::registry::CachedId;

use crate::ext_storage::ExtStorage;

/// Wraps storage in an [`ExtensionArray`] without changing its values or validity.
///
/// The storage supplies the top-level nullability. The extension metadata determines the
/// storage type and the nullability of nested fields. Packing the result of [`ExtStorage`]
/// restores the original extension only when the extension type and metadata also match.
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

    fn bind_options(
        &self,
        ext_dtype: &Self::Options,
        args: &[DType],
    ) -> VortexResult<Option<Self::Options>> {
        let nullability = args[0].nullability();
        if nullability == ext_dtype.nullability() {
            return Ok(None);
        }

        if nullability.is_nullable() {
            return Ok(Some(ext_dtype.with_nullability(nullability)));
        }

        // Dictionary pushdown can replace nullable storage with non-nullable values. An opaque
        // extension cannot narrow its storage without its plugin, so decline that binding.
        let Some(DType::Extension(narrowed)) =
            DType::Extension(ext_dtype.clone()).try_as_nonnullable()
        else {
            vortex_bail!(
                "{} requires nullable storage, got {}",
                ext_dtype.id(),
                args[0]
            );
        };

        Ok(Some(narrowed))
    }

    fn return_dtype(&self, ext_dtype: &Self::Options, args: &[DType]) -> VortexResult<DType> {
        // Unbound expressions also infer their return dtype before a plan is built.
        let dtype = self
            .bind_options(ext_dtype, args)?
            .unwrap_or_else(|| ext_dtype.clone());
        vortex_ensure_eq!(&args[0], dtype.storage_dtype());

        Ok(DType::Extension(dtype))
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        let validity = is_not_null_node(&node.child(0))?;

        Ok(ReduceNodeValidity::Reduced(validity))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        ext_dtype: &Self::Options,
        args: &[DType],
    ) -> bool {
        args.len() == 1 && self.return_dtype(ext_dtype, args).is_ok()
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

        // An extension scalar may reject a value that the array can wrap, such as a time
        // outside the range of a day. In that case, keep the constant as the array's storage.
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
        {
            let extension = child.child(0);
            if extension.node_dtype()? == DType::Extension(ext_dtype.clone()) {
                return Ok(Some(extension));
            }
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_temporal::datetime::Time;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;

    use super::ExtPack;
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

    fn foreign_dtype(storage: DType) -> VortexResult<ExtDTypeRef> {
        ForeignExtDType::from_parts(*CachedId::new("test.opaque"), vec![], storage)
    }

    #[test]
    fn takes_nullability_from_storage() -> VortexResult<()> {
        let storage = PrimitiveArray::from_option_iter([Some(2i64), None, Some(6)]).into_array();
        let expected = ExtensionArray::try_new(ext_dtype(Nullability::Nullable), storage.clone())?;
        let expr = ext_pack(ext_dtype(Nullability::NonNullable), root());

        assert_eq!(expr.return_dtype(storage.dtype())?, *expected.dtype());
        let result = storage.apply(&expr)?;

        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[rstest]
    #[case::timestamp(ext_dtype(Nullability::Nullable), true)]
    #[case::opaque(foreign_dtype(DType::Primitive(PType::I64, Nullability::Nullable))?, false)]
    fn packs_dictionary_with_nullable_codes(
        #[case] dtype: ExtDTypeRef,
        #[case] can_narrow: bool,
    ) -> VortexResult<()> {
        let codes = PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array();
        let values = PrimitiveArray::from_iter([10i64, 20]).into_array();
        let values_dtype = values.dtype().clone();
        let storage = DictArray::try_new(codes, values)?.into_array();
        let decoded = PrimitiveArray::from_option_iter([Some(10i64), None, Some(20)]).into_array();
        let expected = ExtensionArray::try_new(dtype.clone(), decoded)?;

        let expr = ext_pack(dtype.clone(), root());
        assert_eq!(expr.bind(&values_dtype).is_ok(), can_narrow);
        assert_eq!(
            SESSION
                .kernels()
                .supports(&ExtPack.bind(dtype), &[values_dtype]),
            can_narrow
        );

        let result = storage.apply(&expr)?.optimize_ctx(&SESSION)?;
        if can_narrow {
            let values = result.as_::<Dict>().values();
            assert_eq!(
                values.dtype(),
                &DType::Extension(ext_dtype(Nullability::NonNullable))
            );
        }

        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn rejects_mismatched_storage_dtype() {
        let dtype = ext_dtype(Nullability::Nullable);
        let storage_dtype = DType::Primitive(PType::I32, Nullability::Nullable);

        assert!(ext_pack(dtype, root()).bind(&storage_dtype).is_err());
    }

    #[test]
    fn rejects_widened_struct_fields() -> VortexResult<()> {
        let storage = |nullability| {
            DType::struct_(
                [("x", DType::Primitive(PType::I32, nullability))],
                Nullability::Nullable,
            )
        };
        let dtype = foreign_dtype(storage(Nullability::NonNullable))?;
        let expr = ext_pack(dtype, root());

        assert!(expr.bind(&storage(Nullability::Nullable)).is_err());

        Ok(())
    }

    #[test]
    fn simplifies_round_trips_and_validity_checks() -> VortexResult<()> {
        let dtype = ext_dtype(Nullability::Nullable);
        let storage_dtype = dtype.storage_dtype().clone();
        let ext_root_dtype = DType::Extension(dtype.clone());

        let unwrap_pack = ext_storage(ext_pack(dtype.clone(), root())).bind(&storage_dtype)?;
        assert_eq!(
            unwrap_pack.try_optimize_recursive()?,
            Some(root().bind(&storage_dtype)?)
        );

        let pack_unwrap = ext_pack(ext_dtype(Nullability::NonNullable), ext_storage(root()))
            .bind(&ext_root_dtype)?;
        assert_eq!(
            pack_unwrap.try_optimize_recursive()?,
            Some(root().bind(&ext_root_dtype)?)
        );

        let validity = is_not_null(ext_pack(dtype, root())).bind(&storage_dtype)?;
        assert_eq!(
            validity.try_optimize_recursive()?,
            Some(is_not_null(root()).bind(&storage_dtype)?)
        );

        Ok(())
    }

    #[test]
    fn folds_constant_storage_into_an_extension_scalar() -> VortexResult<()> {
        let dtype = ext_dtype(Nullability::NonNullable);
        let scalar = Scalar::primitive(7i64, Nullability::Nullable);
        let constant = ConstantArray::new(scalar.clone(), 3).into_array();
        let expected = Scalar::try_extension_ref(ext_dtype(Nullability::Nullable), scalar.clone())?;

        let packed = constant
            .apply(&ext_pack(dtype.clone(), root()))?
            .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(packed.as_constant(), Some(&expected));
        assert_eq!(packed.len(), 3);

        let const_expr = ext_pack(dtype.clone(), lit(scalar)).bind(dtype.storage_dtype())?;
        assert_eq!(
            const_expr.try_optimize_recursive()?,
            Some(lit(expected).bind(dtype.storage_dtype())?)
        );

        Ok(())
    }

    #[test]
    fn preserves_repacking_across_distinct_extension_metadata() -> VortexResult<()> {
        let ns_dtype = Timestamp::new(TimeUnit::Nanoseconds, Nullability::NonNullable).erased();
        let ms_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased();
        let storage = PrimitiveArray::from_iter([1i64, 2, 3]).into_array();
        let input = ExtensionArray::try_new(ns_dtype.clone(), storage.clone())?.into_array();
        let expected = ExtensionArray::try_new(ms_dtype.clone(), storage)?;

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
