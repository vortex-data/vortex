// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Extension;
use crate::arrays::ExtensionArray;
use crate::arrays::Filter;
use crate::arrays::Slice;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::optimizer::rules::ArrayReduceRule;
use crate::optimizer::rules::ReduceRuleSet;
use crate::scalar::Scalar;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastExecuteAdaptor;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) const RULES: ReduceRuleSet<Extension> =
    ReduceRuleSet::new(&[&ExtensionConstantRule, &ExtensionDictRule]);

/// Normalize `Extension(Constant(storage))` children to `Constant(Extension(storage))`.
#[derive(Debug)]
struct ExtensionConstantRule;

impl ArrayReduceRule<Extension> for ExtensionConstantRule {
    fn reduce(&self, array: ArrayView<'_, Extension>) -> VortexResult<Option<ArrayRef>> {
        let Some(const_array) = array.storage_array().as_opt::<Constant>() else {
            return Ok(None);
        };

        let storage_scalar = const_array.scalar().clone();
        let Ok(ext_scalar) = Scalar::try_extension_ref(array.ext_dtype().clone(), storage_scalar)
        else {
            // Invalid extension values must not prevent storage access or structural operations.
            return Ok(None);
        };

        Ok(Some(
            ConstantArray::new(ext_scalar, array.len()).into_array(),
        ))
    }
}

/// Normalize `Extension(Dict(codes, values))` to `Dict(codes, Extension(values))`.
///
/// Keeping `Dict` outside `Extension` lets scalar functions and other parent rules on `Dict`
/// push down into dictionary values without custom dictionary handling per extension type.
#[derive(Debug)]
struct ExtensionDictRule;

impl ArrayReduceRule<Extension> for ExtensionDictRule {
    fn reduce(&self, array: ArrayView<'_, Extension>) -> VortexResult<Option<ArrayRef>> {
        let Some(dict) = array.storage_array().as_opt::<Dict>() else {
            return Ok(None);
        };

        let codes = dict.codes().clone();
        let values = dict.values();
        let ext_values = ExtensionArray::new(
            array
                .ext_dtype()
                .with_nullability(values.dtype().nullability()),
            values.clone(),
        )
        .into_array();

        // SAFETY: `codes` are unchanged and `ext_values` has the same length as `dict.values()`,
        // so code bounds and `all_values_referenced` hold. The resulting dtype matches
        // `array.dtype()` because `dict`'s nullability is the union of `codes` and `values`.
        let dict_ext = unsafe {
            DictArray::new_unchecked(codes, ext_values)
                .set_all_values_referenced(dict.has_all_values_referenced())
        };

        Ok(Some(dict_ext.into_array()))
    }
}

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Filter, Extension, const { &ExtensionFilterPushDownRule });
    kernels.register_reduce_parent_rule(Cast, Extension, const { &CastReduceAdaptor(Extension) });
    kernels.register_execute_parent_kernel(Cast.id(), Extension, CastExecuteAdaptor(Extension));
    kernels.register_reduce_parent_rule(
        Filter,
        Extension,
        const { &FilterReduceAdaptor(Extension) },
    );
    kernels.register_reduce_parent_rule(MaskFn, Extension, const { &MaskReduceAdaptor(Extension) });
    kernels.register_reduce_parent_rule(Slice, Extension, const { &SliceReduceAdaptor(Extension) });
}

/// Push filter operations into the storage array of an extension array.
#[derive(Debug)]
struct ExtensionFilterPushDownRule;

impl ArrayParentReduceRule<Extension> for ExtensionFilterPushDownRule {
    type Parent = Filter;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Extension>,
        parent: ArrayView<'_, Filter>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0);
        let filtered_storage = child
            .storage_array()
            .clone()
            .filter(parent.filter_mask().clone())?;
        Ok(Some(
            ExtensionArray::new(child.ext_dtype().clone(), filtered_storage).into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::EmptyMetadata;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::Constant;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::Extension;
    use crate::arrays::ExtensionArray;
    use crate::arrays::FilterArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::dict::DictArrayExt;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::arrays::extension::ExtensionArrayExt;
    use crate::arrays::scalar_fn::ScalarFnArrayExt;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDType;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ExtVTable;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct TestExt;
    impl ExtVTable for TestExt {
        type Metadata = EmptyMetadata;
        type StoredMetadata = Self::Metadata;
        type NativeValue<'a> = &'a str;

        #[expect(clippy::disallowed_methods, reason = "test-only id")]
        fn id(&self) -> ExtId {
            ExtId::new("test_ext")
        }

        fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
            Ok(vec![])
        }

        fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
            Ok(EmptyMetadata)
        }

        fn metadata_from_storage(
            &self,
            stored_metadata: Self::StoredMetadata,
            _storage_dtype: &DType,
        ) -> VortexResult<Self::Metadata> {
            Ok(stored_metadata)
        }

        fn storage_dtype(_metadata: &Self::Metadata) -> DType {
            DType::Primitive(PType::I64, Nullability::NonNullable)
        }

        fn unpack_native<'a>(
            _extension_dtype: &'a ExtDType<Self>,
            _storage_value: &'a ScalarValue,
        ) -> VortexResult<Self::NativeValue<'a>> {
            Ok("")
        }
    }

    fn test_ext_dtype() -> ExtDTypeRef {
        ExtDType::<TestExt>::try_new(EmptyMetadata, Nullability::NonNullable)
            .unwrap()
            .erased()
    }

    #[test]
    fn test_filter_pushdown() {
        let ext_dtype = test_ext_dtype();
        let storage = buffer![1i64, 2, 3, 4, 5].into_array();
        let ext_array = ExtensionArray::new(ext_dtype.clone(), storage).into_array();

        // Create a filter that selects elements at indices 0, 2, 4
        let mask = Mask::from_iter([true, false, true, false, true]);
        let filter_array = FilterArray::new(ext_array, mask).into_array();

        // Optimize should push the filter into the storage
        let optimized = filter_array.optimize_ctx(&SESSION).unwrap();

        // The result should be an ExtensionArray, not a FilterArray
        assert!(
            optimized.as_opt::<Extension>().is_some(),
            "Expected ExtensionArray after optimization, got {}",
            optimized.encoding_id()
        );

        let ext_result = optimized.as_::<Extension>();
        assert_eq!(ext_result.len(), 3);
        assert_eq!(ext_result.ext_dtype(), &ext_dtype);

        // Check the storage values
        let storage_prim = ext_result
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        let storage_result: &[i64] = &storage_prim.to_buffer::<i64>();
        assert_eq!(storage_result, &[1, 3, 5]);
    }

    #[test]
    fn test_filter_pushdown_nullable() {
        let ext_dtype = ExtDType::<TestExt>::try_new(EmptyMetadata, Nullability::Nullable)
            .unwrap()
            .erased();
        let storage = PrimitiveArray::from_option_iter([Some(1i64), None, Some(3), Some(4), None])
            .into_array();
        let ext_array = ExtensionArray::new(ext_dtype, storage).into_array();

        let mask = Mask::from_iter([true, true, false, false, true]);
        let filter_array = FilterArray::new(ext_array, mask).into_array();

        let optimized = filter_array.optimize_ctx(&SESSION).unwrap();

        assert!(optimized.as_opt::<Extension>().is_some());
        let ext_result = optimized.as_::<Extension>();
        assert_eq!(ext_result.len(), 3);

        // Check values: should be [Some(1), None, None]
        assert_arrays_eq!(
            ext_result.storage_array(),
            PrimitiveArray::from_option_iter([Some(1i64), None, None]),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_extension_constant_child_normalizes_under_scalar_fn() {
        let ext_dtype = test_ext_dtype();

        let constant_storage = ConstantArray::new(Scalar::from(10i64), 3).into_array();
        let constant_ext = ExtensionArray::new(ext_dtype.clone(), constant_storage).into_array();

        let storage = buffer![15i64, 25, 35].into_array();
        let ext_array = ExtensionArray::new(ext_dtype, storage).into_array();

        let scalar_fn_array = Compare::try_new(
            constant_ext,
            ext_array,
            CompareOperator::Lt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap()
        .into_array();

        let optimized = scalar_fn_array.optimize_recursive(&SESSION).unwrap();
        let scalar_fn = optimized.as_opt::<ScalarFn>().unwrap();
        let children = scalar_fn.children();
        let constant = children[0]
            .as_opt::<Constant>()
            .expect("constant extension child should be normalized");

        assert_eq!(
            constant.scalar(),
            &Scalar::extension_ref(test_ext_dtype(), Scalar::from(10i64))
        );
        assert_eq!(constant.len(), 3);
    }

    #[test]
    fn test_scalar_fn_no_pushdown_non_constant_sibling() {
        let ext_dtype = test_ext_dtype();

        let storage1 = buffer![10i64, 20, 30].into_array();
        let ext_array1 = ExtensionArray::new(ext_dtype.clone(), storage1).into_array();

        let storage2 = buffer![15i64, 25, 35].into_array();
        let ext_array2 = ExtensionArray::new(ext_dtype, storage2).into_array();

        // Both children are extension arrays (not constants)
        let scalar_fn_array = Compare::try_new(
            ext_array1,
            ext_array2,
            CompareOperator::Lt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap()
        .into_array();

        let optimized = scalar_fn_array.optimize_ctx(&SESSION).unwrap();

        // No pushdown should happen because sibling is not a constant
        let scalar_fn = optimized.as_opt::<ScalarFn>().unwrap();
        assert!(
            scalar_fn.children()[0].as_opt::<Extension>().is_some(),
            "Expected first child to remain ExtensionArray when sibling is not constant"
        );
    }

    #[test]
    fn test_extension_dict_normalizes_to_dict_extension() -> VortexResult<()> {
        let codes = PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array();
        let values = buffer![10i64, 20].into_array();
        let dict = DictArray::try_new(codes, values)?;
        // SAFETY: Both dictionary entries are referenced by `codes`.
        let dict = unsafe { dict.set_all_values_referenced(true) }.into_array();

        let nullable_ext_dtype =
            ExtDType::<TestExt>::try_new(EmptyMetadata, Nullability::Nullable)?.erased();
        let ext_dict = ExtensionArray::new(nullable_ext_dtype.clone(), dict).into_array();

        let optimized = ext_dict.optimize_ctx(&SESSION)?;
        let dict_result = optimized
            .as_opt::<Dict>()
            .expect("Extension(Dict) should normalize to Dict(Extension)");

        assert_eq!(
            dict_result.dtype(),
            &DType::Extension(nullable_ext_dtype.clone())
        );
        assert!(dict_result.has_all_values_referenced());
        let ext_values = dict_result
            .values()
            .as_opt::<Extension>()
            .expect("Dict values should be Extension");
        assert_eq!(ext_values.dtype(), &DType::Extension(test_ext_dtype()));
        let expected = ExtensionArray::new(
            nullable_ext_dtype,
            PrimitiveArray::from_option_iter([Some(10i64), None, Some(20)]).into_array(),
        )
        .into_array();
        assert_arrays_eq!(optimized, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn test_dict_extension_stays_dict_extension_on_optimize() -> VortexResult<()> {
        let codes = buffer![0u8, 1, 0].into_array();
        let values =
            ExtensionArray::new(test_ext_dtype(), buffer![10i64, 20].into_array()).into_array();
        let dict_ext = DictArray::try_new(codes, values)?.into_array();

        let optimized = dict_ext.optimize_ctx(&SESSION)?;
        let dict_result = optimized
            .as_opt::<Dict>()
            .expect("Dict(Extension) should remain Dict(Extension)");

        assert!(dict_result.values().is::<Extension>());
        let expected =
            ExtensionArray::new(test_ext_dtype(), buffer![10i64, 20, 10].into_array()).into_array();
        assert_arrays_eq!(optimized, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn test_extension_dict_enables_scalar_fn_pushdown() -> VortexResult<()> {
        let codes = buffer![0u8, 1, 0, 1].into_array();
        let values = buffer![10i64, 30].into_array();
        let dict = DictArray::try_new(codes, values)?;
        // SAFETY: Both dictionary entries are referenced by `codes`.
        let dict = unsafe { dict.set_all_values_referenced(true) }.into_array();

        let ext_dict = ExtensionArray::new(test_ext_dtype(), dict).into_array();
        let rhs = ConstantArray::new(
            Scalar::extension_ref(test_ext_dtype(), Scalar::from(20i64)),
            4,
        )
        .into_array();

        let compare =
            Compare::try_new(ext_dict, rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?
                .into_array();

        let optimized = compare.optimize_recursive(&SESSION)?;
        assert!(
            optimized.is::<Dict>(),
            "expected Compare(Extension(Dict), Constant) to optimize to Dict, got {}",
            optimized.encoding_id()
        );
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([true, false, true, false]),
            &mut SESSION.create_execution_ctx()
        );

        Ok(())
    }
}
