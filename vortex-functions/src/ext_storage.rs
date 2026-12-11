// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::require_input;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ext_pack::ExtPack;

/// Extracts the storage values from an extension array, undoing [`ExtPack`].
#[derive(Clone)]
pub struct ExtStorage;

impl ScalarFnVTable for ExtStorage {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.ext.storage");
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
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            _ => unreachable!("Invalid child index {child_idx} for ext_storage()"),
        }
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let DType::Extension(ext_dtype) = &arg_dtypes[0] else {
            vortex_bail!("ext_storage() requires Extension, got {}", arg_dtypes[0]);
        };

        Ok(ext_dtype.storage_dtype().clone())
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [DType::Extension(_)])
    }

    fn execute(
        &self,
        _options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;

        if !matches!(input.dtype(), DType::Extension(_)) {
            vortex_bail!("ext_storage() requires Extension, got {}", input.dtype());
        }

        if let Some(scalar) = input.as_constant() {
            let storage_scalar = scalar.as_extension().to_storage_scalar();
            return Ok(ConstantArray::new(storage_scalar, args.row_count()).into_array());
        }

        let input = input.execute::<ExtensionArray>(ctx)?;
        Ok(input.storage_array().clone())
    }

    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        // A lazy extension can evaluate to a constant, so stop before expanding its storage.
        require_input!(args, 0 => AnyColumnar);
        self.execute(options, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn reduce<T: ReduceNode>(&self, _options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let child = node.child(0);

        if let Some(scalar) = child.as_constant() {
            let storage = scalar.as_extension().to_storage_scalar();
            return Ok(Some(node.new_constant(storage)));
        }

        let Some(scalar_fn) = child.scalar_fn() else {
            return Ok(None);
        };
        if scalar_fn.is::<ExtPack>() {
            return Ok(Some(child.child(0)));
        }

        // An extension and its storage share validity. Moving the extraction below a nullable
        // parent's mask lets GetItem push the field read below the same mask.
        if scalar_fn.is::<Mask>() {
            let storage = node.new_node(self.bind(EmptyOptions), &[child.child(0)])?;
            return node
                .new_node(scalar_fn.clone(), &[storage, child.child(1)])
                .map(Some);
        }

        Ok(None)
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Columnar;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::get_item;
    use vortex_expr::root;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;

    use crate::expr::ext_storage;
    use crate::expr::select;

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
    fn extracts_extension_storage_array() -> VortexResult<()> {
        let storage = buffer![2i64, 4, 6].into_array();
        let array =
            ExtensionArray::new(ext_dtype(Nullability::NonNullable), storage.clone()).into_array();

        let result = array.apply(&ext_storage(root()))?;

        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::I64, Nullability::NonNullable)
        );
        assert_arrays_eq!(result, storage, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn extracts_nullable_extension_storage_array() -> VortexResult<()> {
        let storage = PrimitiveArray::from_option_iter([Some(2i64), None, Some(6)]).into_array();
        let array =
            ExtensionArray::new(ext_dtype(Nullability::Nullable), storage.clone()).into_array();

        let result = array.apply(&ext_storage(root()))?;

        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::I64, Nullability::Nullable)
        );
        assert_arrays_eq!(result, storage, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn extracts_constant_extension_storage_scalar() -> VortexResult<()> {
        let storage_scalar = Scalar::primitive(4i64, Nullability::NonNullable);
        let scalar =
            Scalar::extension_ref(ext_dtype(Nullability::NonNullable), storage_scalar.clone());
        let array = ConstantArray::new(scalar, 3).into_array();

        let result = array.apply(&ext_storage(root()))?;

        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::I64, Nullability::NonNullable)
        );
        assert_arrays_eq!(
            result,
            ConstantArray::new(storage_scalar, 3),
            &mut SESSION.create_execution_ctx()
        );

        Ok(())
    }

    #[rstest]
    fn constant_storage_reduces(
        #[values(false, true)] null: bool,
        #[values(0, 3)] len: usize,
    ) -> VortexResult<()> {
        let storage = if null {
            Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))
        } else {
            Scalar::primitive(4i64, Nullability::Nullable)
        };
        let scalar = Scalar::extension_ref(ext_dtype(Nullability::Nullable), storage.clone());
        let result = ConstantArray::new(scalar, len)
            .into_array()
            .apply(&ext_storage(root()))?
            .optimize_ctx(&SESSION)?;

        assert_eq!(result.as_::<Constant>().scalar(), &storage);
        assert_eq!(result.len(), len);
        Ok(())
    }

    #[test]
    fn nested_constant_field_reduces_through_select_and_storage() -> VortexResult<()> {
        static EXT_ID: CachedId = CachedId::new("test.measurement");
        let storage_array =
            StructArray::from_fields(&[("value", ConstantArray::new(42i32, 1).into_array())])?;
        let storage = Scalar::struct_(storage_array.dtype().clone(), [Scalar::from(42i32)]);
        let dtype = ForeignExtDType::from_parts(*EXT_ID, vec![], storage.dtype().clone())?;
        let measurement = Scalar::extension_ref(dtype, storage);
        let array = StructArray::from_fields(&[
            (
                "measurement",
                ConstantArray::new(measurement, 3).into_array(),
            ),
            ("other", buffer![1i32, 2, 3].into_array()),
        ])?
        .into_array();
        let expr = get_item(
            "value",
            ext_storage(get_item("measurement", select(["measurement"], root()))),
        );

        let result = array.apply(&expr)?.optimize_ctx(&SESSION)?;

        assert_eq!(result.as_::<Constant>().scalar(), &Scalar::from(42i32));
        assert_eq!(result.len(), 3);
        Ok(())
    }

    #[test]
    fn rejects_non_extension_input() {
        let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
        let err = ext_storage(root()).return_dtype(&dtype).unwrap_err();
        assert!(err.to_string().contains("requires Extension"));
    }

    #[test]
    fn lazy_constant_extension_stays_constant() -> VortexResult<()> {
        let storage_scalar = Scalar::primitive(4i64, Nullability::Nullable);
        let scalar = Scalar::extension_ref(ext_dtype(Nullability::Nullable), storage_scalar);
        let constant = ConstantArray::new(scalar, 3).into_array();
        let non_nullable_dtype = DType::Extension(ext_dtype(Nullability::NonNullable));
        let expr = ext_storage(vortex_expr::cast(root(), non_nullable_dtype));

        let result = constant.apply(&expr)?;
        let mut ctx = SESSION.create_execution_ctx();
        let columnar = result.clone().execute::<Columnar>(&mut ctx)?.into_array();

        assert!(
            columnar.is::<Constant>(),
            "expected lazy constant extension storage to stay constant, got {columnar}"
        );
        assert_arrays_eq!(
            result,
            ConstantArray::new(Scalar::primitive(4i64, Nullability::NonNullable), 3),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_display() {
        assert_eq!(ext_storage(root()).to_string(), "vortex.ext.storage($)");
    }
}
