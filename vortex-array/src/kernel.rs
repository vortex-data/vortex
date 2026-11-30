// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Parent kernels: child-driven fused execution of parent arrays.
//!
//! A parent kernel allows a child encoding to provide a specialized execution path for its
//! parent array. This is Layer 3 of the [execution model](https://docs.vortex.dev/developer-guide/internals/execution).
//!
//! For example, a `RunEndArray` child of a `SliceArray` can perform a binary search on its
//! run ends rather than decoding the entire array and slicing the result.
//!
//! Encodings declare their parent kernels by implementing [`ExecuteParentKernel`] and
//! registering them with the session's optimizer-kernel registry. Each kernel specifies which
//! parent types it handles via a [`Matcher`].

use std::fmt::Debug;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::scalar_fn::ScalarFnRef;
use crate::scalar_fn::ScalarFnVTable;

/// Asks whether a scalar function, with its options, supports arguments of these dtypes.
///
/// [`ExecuteParentKernel::supports`] receives one to ask about the dtypes nested in its own, such
/// as the elements of a list. It answers from the same kernel registry snapshot as the question
/// that called it.
pub type SupportsFn<'a> = &'a dyn Fn(&ScalarFnRef, &[DType]) -> bool;

/// Extracts what [`ExecuteParentKernel::supports`] reads about its parent, typed for the parent
/// it matches, from each thing a support question can start from.
pub trait SupportMetadata: Matcher {
    /// What `supports` reads: a scalar function's options, or a parent encoding's data.
    type Metadata<'a>;

    /// From a bound scalar function, such as `Cast.bind(target)` while planning. `None` if this
    /// parent is not that function.
    fn from_scalar_fn(parent: &ScalarFnRef) -> Option<Self::Metadata<'_>>;

    /// From an existing parent array. `None` if this parent does not match it.
    fn from_array(parent: &ArrayRef) -> Option<Self::Metadata<'_>>;
}

/// A scalar function parent: its options, such as the target dtype of a cast.
impl<F: ScalarFnVTable> SupportMetadata for ExactScalarFn<F> {
    type Metadata<'a> = &'a F::Options;

    fn from_scalar_fn(parent: &ScalarFnRef) -> Option<&F::Options> {
        parent.as_opt::<F>()
    }

    fn from_array(parent: &ArrayRef) -> Option<&F::Options> {
        Self::try_match(parent).map(|parent| parent.options)
    }
}

/// Any scalar function parent: the bound function itself.
impl SupportMetadata for AnyScalarFn {
    type Metadata<'a> = &'a ScalarFnRef;

    fn from_scalar_fn(parent: &ScalarFnRef) -> Option<&ScalarFnRef> {
        Some(parent)
    }

    fn from_array(parent: &ArrayRef) -> Option<&ScalarFnRef> {
        parent
            .as_opt::<ScalarFn>()
            .map(|parent| parent.data().scalar_fn())
    }
}

/// A parent encoding, such as `Filter` or `Dict`: its array data.
impl<V: VTable> SupportMetadata for V {
    type Metadata<'a> = &'a V::TypedArrayData;

    fn from_scalar_fn(_parent: &ScalarFnRef) -> Option<&V::TypedArrayData> {
        None
    }

    fn from_array(parent: &ArrayRef) -> Option<&V::TypedArrayData> {
        parent.as_opt::<V>().map(|parent| parent.data())
    }
}

/// A kernel that allows a child encoding `V` to execute its parent array in a fused manner.
///
/// This is the typed trait that encoding authors implement. The associated `Parent` type
/// specifies which parent array types this kernel can handle. When the parent matches,
/// [`execute_parent`](Self::execute_parent) is called with the strongly-typed child and parent views.
///
/// Unlike reduce rules, parent kernels may read buffers and perform real computation.
///
/// Return `Ok(None)` to decline handling (the scheduler will try the next kernel or fall
/// through to the encoding's own `execute`).
pub trait ExecuteParentKernel<V: VTable>: Debug + Send + Sync + 'static {
    /// The parent array type this kernel handles.
    type Parent: SupportMetadata;

    /// Attempt to execute the parent array fused with the child array.
    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether this kernel executes a parent with this `metadata` for children of these
    /// dtypes, one per slot.
    ///
    /// This is the one place support is declared.
    /// [`ArrayKernels::supports`](crate::optimizer::kernels::ArrayKernels::supports) asks it
    /// only when `V` is the canonical encoding of `children[0]`, and a parent is supported if
    /// any kernel registered there says so. A kernel on any other encoding is a fast path, and
    /// reduce rules are optional rewrites: neither changes what a parent supports. `supports`
    /// answers for the dtypes nested in these, such as the elements of a list.
    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _metadata: <Self::Parent as SupportMetadata>::Metadata<'_>,
        _children: &[DType],
    ) -> bool {
        false
    }
}
