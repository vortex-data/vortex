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

use std::any::Any;
use std::fmt::Debug;

use vortex_error::VortexResult;
use vortex_session::registry::Id;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::scalar_fn::ScalarFnRef;
use crate::scalar_fn::ScalarFnVTable;

/// What a support question is about: a parent's id and its metadata, without any children.
///
/// A scalar function's metadata is its options, so a [`ScalarFnRef`] is a parent, such as
/// `Cast.bind(target)`. An encoding's metadata is its `TypedArrayData`, so an
/// [`EncodingParent`] is one.
pub trait SupportParent {
    /// The id that kernels for this parent are registered under.
    fn id(&self) -> Id;

    /// The parent's metadata, erased. Read it with [`metadata`](Self::metadata); a kernel's
    /// [`supports`](ExecuteParentKernel::supports) receives it typed.
    #[doc(hidden)]
    fn metadata_any(&self) -> &dyn Any;
}

impl dyn SupportParent + '_ {
    /// The parent's metadata, if it has type `M`: a scalar function's options or an encoding's
    /// data.
    pub fn metadata<M: 'static>(&self) -> Option<&M> {
        self.metadata_any().downcast_ref()
    }
}

impl SupportParent for ScalarFnRef {
    fn id(&self) -> Id {
        ScalarFnRef::id(self)
    }

    fn metadata_any(&self) -> &dyn Any {
        self.options().as_any()
    }
}

/// An encoding with its data and no children, as a parent that a support question is about.
pub struct EncodingParent<'a, V: VTable> {
    pub vtable: &'a V,
    pub data: &'a V::TypedArrayData,
}

impl<V: VTable> SupportParent for EncodingParent<'_, V> {
    fn id(&self) -> Id {
        self.vtable.id()
    }

    fn metadata_any(&self) -> &dyn Any {
        self.data
    }
}

/// Asks whether a parent supports children of these dtypes.
///
/// [`ExecuteParentKernel::supports`] receives one to ask about the dtypes nested in its own, such
/// as the elements of a list. It answers from the same snapshot of the kernel registry as the
/// question that called it.
pub type SupportsFn<'a> = &'a dyn Fn(&dyn SupportParent, &[DType]) -> bool;

/// The type of metadata that kernels for a parent receive in
/// [`ExecuteParentKernel::supports`].
pub trait ParentMetadata: Matcher {
    /// A scalar function's options, or an encoding's `TypedArrayData`.
    type Metadata: 'static;
}

/// A scalar function parent: its options, such as the target dtype of a cast.
impl<F: ScalarFnVTable> ParentMetadata for ExactScalarFn<F> {
    type Metadata = F::Options;
}

/// A parent encoding, such as `Interleave` or `Filter`: its array data.
impl<V: VTable> ParentMetadata for V {
    type Metadata = V::TypedArrayData;
}

/// Any scalar function parent. A support question carries the function's options, not the
/// function, so kernels for any scalar function are never asked.
impl ParentMetadata for AnyScalarFn {
    type Metadata = ScalarFnRef;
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
    type Parent: ParentMetadata;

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
    /// only when `V` is the canonical encoding of one of the `children`, and a parent is
    /// supported if any kernel registered there says so. A kernel on any other encoding is a fast path, and
    /// reduce rules are optional rewrites: neither changes what a parent supports. `supports`
    /// answers for the dtypes nested in these, such as the elements of a list.
    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _metadata: &<Self::Parent as ParentMetadata>::Metadata,
        _children: &[DType],
    ) -> bool {
        false
    }
}
