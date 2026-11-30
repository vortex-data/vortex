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
use vortex_session::registry::Id;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayId;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::scalar_fn::ScalarFnRef;

/// A parent described without an array: what an execute-parent kernel is registered under, and
/// the options that decide which child dtypes it supports.
#[derive(Clone, Copy, Debug)]
pub enum ParentDesc<'a> {
    /// A `ScalarFnArray` parent, identified by its bound function and options, such as `Cast` to
    /// a target dtype.
    ScalarFn(&'a ScalarFnRef),
    /// A parent encoding, such as `Filter` or `Slice`, whose support depends only on the dtypes
    /// of its children.
    Encoding(ArrayId),
}

impl ParentDesc<'_> {
    /// The id that kernels for this parent are registered under.
    pub fn id(&self) -> Id {
        match self {
            ParentDesc::ScalarFn(scalar_fn) => scalar_fn.id(),
            ParentDesc::Encoding(id) => *id,
        }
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
    type Parent: Matcher;

    /// Attempt to execute the parent array fused with the child array.
    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether this kernel executes `parent` for children of these dtypes.
    ///
    /// The registry asks this only when `V` is the canonical encoding of `children[0]`, so the
    /// answer says whether the parent is defined for these dtypes at all. A kernel on any other
    /// encoding is a fast path: it never changes what a parent supports, and keeps the default.
    ///
    /// Returns `None` when the kernel does not declare its support. Failures that depend on
    /// values, such as overflow or a null written to a non-nullable dtype, do not make a dtype
    /// unsupported.
    fn supports(&self, _parent: &ParentDesc<'_>, _children: &[DType]) -> Option<bool> {
        None
    }
}
