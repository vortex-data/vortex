// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks how [`ArrayKernels::supports`] combines a scalar function's own declaration with the
//! declarations of its execute-parent kernels, using a fake function that, like `Cast`, executes
//! some dtypes itself and leaves others to kernels on canonical encodings.

use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::arrays::BoolArray;
use crate::arrays::Dict;
use crate::arrays::ListView;
use crate::arrays::Primitive;
use crate::arrays::ScalarFn;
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

/// A unary function whose own `execute` handles booleans. Integers and lists are left to its
/// execute-parent kernels.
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

/// Whether `parent` is the fake function, as a kernel registered under its id should find.
fn is_fake_fn(parent: &ArrayDataRef) -> bool {
    parent
        .as_opt::<ScalarFn>()
        .is_some_and(|data| data.scalar_fn().is::<FakeFn>())
}

/// Executes `FakeFn` over a canonical primitive child: integers only.
#[derive(Debug)]
struct IntKernel;

impl ExecuteParentKernel<Primitive> for IntKernel {
    type Parent = ExactScalarFn<FakeFn>;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, Primitive>,
        _parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(None)
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        is_fake_fn(parent) && matches!(children, [child] if child.is_int())
    }
}

/// Executes `FakeFn` over a canonical list child, element by element: supported when the
/// elements are, which it asks the session about.
#[derive(Debug)]
struct ListKernel;

impl ExecuteParentKernel<ListView> for ListKernel {
    type Parent = ExactScalarFn<FakeFn>;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, ListView>,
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
        match children {
            [DType::List(element, _)] => {
                is_fake_fn(parent) && supports(parent, std::slice::from_ref(&**element))
            }
            _ => false,
        }
    }
}

/// A fast path on an encoded child. `Dict` is no dtype's canonical encoding, so its claim to
/// support everything must never count.
#[derive(Debug)]
struct DictFastPath;

impl ExecuteParentKernel<Dict> for DictFastPath {
    type Parent = ExactScalarFn<FakeFn>;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, Dict>,
        _parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(None)
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _parent: &ArrayDataRef,
        _children: &[DType],
    ) -> bool {
        true
    }
}

/// A session that knows only `FakeFn`'s own declaration and its kernels.
fn session() -> VortexSession {
    let session = VortexSession::empty().with_some(KernelSession::empty());
    let kernels = session.kernels();
    kernels.register_scalar_fn_supports(FakeFn);
    kernels.register_execute_parent_kernel(FakeFn.id(), Primitive, IntKernel);
    kernels.register_execute_parent_kernel(FakeFn.id(), ListView, ListKernel);
    kernels.register_execute_parent_kernel(FakeFn.id(), Dict, DictFastPath);
    drop(kernels);
    session
}

fn int() -> DType {
    DType::Primitive(PType::I32, NonNullable)
}

fn list(element: DType) -> DType {
    DType::List(Arc::new(element), NonNullable)
}

#[test]
fn own_execute_and_execute_parent_both_declare_support() {
    let session = session();
    let kernels = session.kernels();
    let fake = FakeFn.bind(EmptyOptions);
    let supports = |child: DType| kernels.supports(&fake, &[child]);

    // Only the function's own execute handles booleans.
    assert!(supports(DType::Bool(NonNullable)));
    // Only the execute-parent kernel on `Primitive` handles integers.
    assert!(supports(int()));
    // `Primitive`'s kernel is asked about floats too, and declines them.
    assert!(!supports(DType::Primitive(PType::F64, NonNullable)));
    // Neither declares strings, and the always-yes fast path on `Dict` is never asked.
    assert!(!supports(DType::Utf8(NonNullable)));
}

#[test]
fn nested_dtypes_are_asked_of_the_same_declarations() {
    let session = session();
    let kernels = session.kernels();
    let fake = FakeFn.bind(EmptyOptions);
    let supports = |child: DType| kernels.supports(&fake, &[child]);

    // The list kernel asks about the elements: integers through the `Primitive` kernel,
    // booleans through the function's own declaration, strings through neither.
    assert!(supports(list(int())));
    assert!(supports(list(DType::Bool(NonNullable))));
    assert!(supports(list(list(int()))));
    assert!(!supports(list(DType::Utf8(NonNullable))));
}

#[test]
fn an_existing_array_asks_the_same_declarations() -> VortexResult<()> {
    let session = session();
    let kernels = session.kernels();
    let input = BoolArray::from_iter([true, false]).into_array();
    let array = ScalarFnArray::try_new(FakeFn.bind(EmptyOptions), [input])?.into_array();

    assert!(kernels.supports(&array, &[DType::Bool(NonNullable)]));
    assert!(kernels.supports(&array, &[int()]));
    assert!(!kernels.supports(&array, &[DType::Utf8(NonNullable)]));
    Ok(())
}
