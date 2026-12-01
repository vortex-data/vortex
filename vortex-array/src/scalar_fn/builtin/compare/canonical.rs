// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compare's execution over canonical inputs, registered in the session as execute-parent kernels
//! on the canonical encodings it handles.
//!
//! Registering it this way puts both how Compare executes canonical inputs and which dtypes it
//! supports in the session's kernel registry, with one call per encoding, the same way the
//! canonical cast kernels are registered. Compare's own `execute` stays as the fallback.

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::AnyColumnar;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::Bool;
use crate::arrays::Decimal;
use crate::arrays::Extension;
use crate::arrays::FixedSizeList;
use crate::arrays::ListView;
use crate::arrays::Map;
use crate::arrays::Null;
use crate::arrays::Primitive;
use crate::arrays::ScalarFn;
use crate::arrays::Struct;
use crate::arrays::VarBinView;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::matcher::Matcher;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::execute_compare;

/// Registers [`CompareCanonical`] on every canonical encoding whose values Compare handles.
pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    let id = Compare.id();
    kernels.register_execute_parent_kernel(id, Null, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Bool, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Primitive, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Decimal, CompareCanonical);
    kernels.register_execute_parent_kernel(id, VarBinView, CompareCanonical);
    kernels.register_execute_parent_kernel(id, ListView, CompareCanonical);
    kernels.register_execute_parent_kernel(id, FixedSizeList, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Map, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Struct, CompareCanonical);
    kernels.register_execute_parent_kernel(id, Extension, CompareCanonical);
}

/// Compares canonical (or constant) inputs, as Compare's own `execute` does.
#[derive(Debug)]
struct CompareCanonical;

impl<V: VTable> ExecuteParentKernel<V> for CompareCanonical {
    type Parent = ExactScalarFn<Compare>;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, Compare>,
        _child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(scalar_fn_array) = parent.as_opt::<ScalarFn>() else {
            return Ok(None);
        };
        let (lhs, rhs) = (scalar_fn_array.get_child(0), scalar_fn_array.get_child(1));
        // Wait until both sides are columnar, so that kernels on an encoded side run first.
        if !AnyColumnar::matches(lhs) || !AnyColumnar::matches(rhs) {
            return Ok(None);
        }
        execute_compare(
            lhs,
            rhs,
            parent.options.operator(),
            parent.options.compare_mode(),
            ctx,
        )
        .map(Some)
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        let is_compare = parent
            .as_opt::<ScalarFn>()
            .is_some_and(|data| data.scalar_fn().is::<Compare>());
        is_compare
            && matches!(children, [lhs, rhs] if lhs.eq_ignore_nullability(rhs) && comparable(lhs))
    }
}

/// Whether Compare's canonical path compares values of `dtype`: every dtype except
/// FixedSizeBinary, Union and Variant, at any depth.
fn comparable(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) | DType::Union(..) | DType::Variant(_) => false,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => comparable(element),
        DType::Struct(fields, _) => fields.fields().all(|field| comparable(&field)),
        DType::Map(map, _) => comparable(&map.key_dtype()) && comparable(&map.value_dtype()),
        DType::Extension(ext) => comparable(ext.storage_dtype()),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::compare::CompareOptions;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<KernelSession>());

    fn int(ptype: PType) -> DType {
        DType::Primitive(ptype, NonNullable)
    }

    fn list(element: DType) -> DType {
        DType::List(Arc::new(element), NonNullable)
    }

    #[rstest]
    #[case::same_ints(int(PType::I32), int(PType::I32), true)]
    #[case::nullability_differs(int(PType::I32), DType::Primitive(PType::I32, Nullable), true)]
    #[case::ptypes_differ(int(PType::I32), int(PType::I64), false)]
    #[case::strings(DType::Utf8(NonNullable), DType::Utf8(NonNullable), true)]
    #[case::lists(list(int(PType::I32)), list(int(PType::I32)), true)]
    #[case::fixed_size_binary(
        DType::FixedSizeBinary(4, NonNullable),
        DType::FixedSizeBinary(4, NonNullable),
        false
    )]
    #[case::nested_fixed_size_binary(
        list(DType::FixedSizeBinary(4, NonNullable)),
        list(DType::FixedSizeBinary(4, NonNullable)),
        false
    )]
    #[case::variant(DType::Variant(NonNullable), DType::Variant(NonNullable), false)]
    fn compare_supports(#[case] lhs: DType, #[case] rhs: DType, #[case] supported: bool) {
        let compare = Compare.bind(CompareOptions::from(CompareOperator::Lt));
        assert_eq!(SESSION.kernels().supports(&compare, &[lhs, rhs]), supported);
    }

    /// Canonical inputs now execute through the registered kernel, with the same result.
    #[test]
    fn canonical_inputs_compare_through_the_kernel() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let rhs = PrimitiveArray::from_iter([2i32, 2, 2]).into_array();
        let result = lhs.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);
        Ok(())
    }
}
