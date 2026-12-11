// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks how [`ArrayKernels::supports`](crate::optimizer::kernels::ArrayKernels::supports)
//! combines a scalar function's own declaration with those of its execute-parent kernels, using a
//! fake function that, like `Cast`, executes some dtypes itself and leaves others to kernels on
//! canonical encodings.

use std::sync::Arc;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::BoolArray;
use crate::arrays::Dict;
use crate::arrays::ListView;
use crate::arrays::Primitive;
use crate::arrays::ScalarFnArray;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::dtype::DType;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::PType;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::matcher::Matcher;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::KernelSession;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;

/// A unary function whose own `execute` handles booleans.
#[derive(Clone, Debug)]
struct FakeFn;

impl ScalarFnVTable for FakeFn {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("test.fake_supports");
        *ID
    }

    fn arity(&self, _options: &EmptyOptions) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &EmptyOptions, _child_idx: usize) -> ChildName {
        ChildName::from("input")
    }

    fn return_dtype(&self, _options: &EmptyOptions, args: &[DType]) -> VortexResult<DType> {
        Ok(args[0].clone())
    }

    fn execute(
        &self,
        _options: &EmptyOptions,
        _args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_bail!("FakeFn is only asked about support")
    }

    fn supports(&self, _options: &EmptyOptions, args: &[DType]) -> bool {
        matches!(args, [DType::Bool(_)])
    }
}

/// A kernel's support rule.
type Rule = for<'a> fn(SupportsFn<'a>, &ArrayDataRef, &[DType]) -> bool;

/// An execute-parent kernel for `FakeFn` that never executes and declares support by `Rule`.
#[derive(Debug)]
struct Declares(Rule);

impl<V: VTable> ExecuteParentKernel<V> for Declares {
    type Parent = ExactScalarFn<FakeFn>;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, V>,
        _parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(None)
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        (self.0)(supports, parent, children)
    }
}

/// A session that knows only `FakeFn`'s own declaration and three kernels for it:
/// - on `Primitive`, integers only;
/// - on `ListView`, a list whose elements are supported, asked through `supports`;
/// - on `Dict`, everything. `Dict` is no dtype's canonical encoding, so this must never count.
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with_some(KernelSession::empty());
    let kernels = session.kernels();
    kernels.register_scalar_fn_supports(FakeFn);
    kernels.register_execute_parent_kernel(
        FakeFn.id(),
        Primitive,
        Declares(|_, _, children| matches!(children, [child] if child.is_int())),
    );
    kernels.register_execute_parent_kernel(
        FakeFn.id(),
        ListView,
        Declares(|supports, parent, children| match children {
            [DType::List(element, _)] => supports(parent, std::slice::from_ref(&**element)),
            _ => false,
        }),
    );
    kernels.register_execute_parent_kernel(FakeFn.id(), Dict, Declares(|_, _, _| true));
    drop(kernels);
    session
});

fn list(element: DType) -> DType {
    DType::List(Arc::new(element), NonNullable)
}

const BOOL: DType = DType::Bool(NonNullable);
const INT: DType = DType::Primitive(PType::I32, NonNullable);
const FLOAT: DType = DType::Primitive(PType::F64, NonNullable);
const UTF8: DType = DType::Utf8(NonNullable);

#[rstest]
#[case::own_execute_only(BOOL, true)]
#[case::execute_parent_only(INT, true)]
#[case::kernel_declines(FLOAT, false)]
#[case::nobody_and_non_canonical_ignored(UTF8, false)]
#[case::nested_through_kernel(list(INT), true)]
#[case::nested_through_own(list(BOOL), true)]
#[case::nested_twice(list(list(INT)), true)]
#[case::nested_nobody(list(UTF8), false)]
fn supports(#[case] child: DType, #[case] expected: bool) {
    let kernels = SESSION.kernels();
    assert_eq!(
        kernels.supports(&FakeFn.bind(EmptyOptions), &[child]),
        expected
    );
}

/// An existing `ScalarFnArray` is the same parent as the bound function.
#[test]
fn an_existing_array_asks_the_same_declarations() -> VortexResult<()> {
    let input = BoolArray::from_iter([true, false]).into_array();
    let array = ScalarFnArray::try_new(FakeFn.bind(EmptyOptions), [input])?.into_array();
    let kernels = SESSION.kernels();
    for child in [BOOL, INT, FLOAT, UTF8] {
        assert_eq!(
            kernels.supports(&array, std::slice::from_ref(&child)),
            kernels.supports(&FakeFn.bind(EmptyOptions), &[child]),
        );
    }
    Ok(())
}
