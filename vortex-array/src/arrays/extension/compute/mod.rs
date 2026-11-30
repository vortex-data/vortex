// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod cast;
mod compare;
mod fill_null;
mod filter;
mod mask;
pub(crate) mod rules;
mod slice;
mod take;

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ExtensionArray;
    use crate::arrays::PrimitiveArray;
    use crate::compute::conformance::filter::test_filter_conformance;
    use crate::compute::conformance::take::test_take_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::extension::tests::extension_dtype as build_extension_dtype;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn extension_dtype(ptype: PType, nullability: Nullability) -> ExtDTypeRef {
        build_extension_dtype(vec![0], DType::Primitive(ptype, nullability))
            .expect("build foreign extension dtype")
    }

    #[test]
    fn test_filter_extension_array() {
        let ext_dtype = extension_dtype(PType::I32, Nullability::NonNullable);

        // Create storage array
        let storage = buffer![1i32, 2, 3, 4, 5].into_array();
        let array = ExtensionArray::new(ext_dtype.clone(), storage);
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());

        // Test with nullable extension type
        let ext_dtype_nullable = ext_dtype.with_nullability(Nullability::Nullable);
        let storage = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), Some(4), None])
            .into_array();
        let array = ExtensionArray::new(ext_dtype_nullable, storage);
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[rstest]
    #[case({
        // Simple extension type (non-nullable i64)
        let storage = buffer![1i64, 2, 3, 4, 5].into_array();
        let ext_dtype = extension_dtype(PType::I64, Nullability::NonNullable);
        ExtensionArray::new(ext_dtype, storage)
    })]
    #[case({
        // Nullable extension type
        let storage = PrimitiveArray::from_option_iter([Some(1i64), None, Some(3), Some(4), None])
            .into_array();
        let ext_dtype_nullable = extension_dtype(PType::I64, Nullability::Nullable);
        ExtensionArray::new(ext_dtype_nullable, storage)
    })]
    #[case({
        // Single element
        let storage = buffer![42i64].into_array();
        let ext_dtype_single = extension_dtype(PType::I64, Nullability::NonNullable);
        ExtensionArray::new(ext_dtype_single, storage)
    })]
    #[case({
        // Larger array for edge cases
        let storage = buffer![0i64..100].into_array();
        let ext_dtype_large = extension_dtype(PType::I64, Nullability::NonNullable);
        ExtensionArray::new(ext_dtype_large, storage)
    })]
    fn test_take_extension_array_conformance(#[case] array: ExtensionArray) {
        test_take_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ExtensionArray;
    use crate::arrays::PrimitiveArray;
    use crate::compute::conformance::consistency::test_array_consistency;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::extension::tests::extension_dtype as build_extension_dtype;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn extension_dtype(nullability: Nullability) -> ExtDTypeRef {
        build_extension_dtype(vec![0], DType::Primitive(PType::I64, nullability))
            .expect("build foreign extension dtype")
    }

    #[rstest]
    // Note: The original test_all_consistency cases for extension arrays caused errors
    // because of unsupported extension type "uuid". We'll use simpler test cases.
    #[case::extension_simple({
        let storage = buffer![1i64, 2, 3, 4, 5].into_array();
        let ext_dtype = extension_dtype(Nullability::NonNullable);
        ExtensionArray::new(ext_dtype, storage)
    })]
    #[case::extension_nullable({
        let storage = PrimitiveArray::from_option_iter([Some(1i64), None, Some(3), Some(4), None])
            .into_array();
        let ext_dtype = extension_dtype(Nullability::Nullable);
        ExtensionArray::new(ext_dtype, storage)
    })]
    #[case::extension_large({
        let storage = buffer![0..100i64].into_array();
        let ext_dtype = extension_dtype(Nullability::NonNullable);
        ExtensionArray::new(ext_dtype, storage)
    })]
    fn test_extension_consistency(#[case] array: ExtensionArray) {
        test_array_consistency(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
