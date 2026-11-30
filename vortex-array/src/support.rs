// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Declarations of which child dtypes an array can execute.
//!
//! A parent is an array: its id and its metadata. A `ScalarFnArray` is an array too, whose id is
//! the function's id and whose metadata is the function's options, so a cast to `u32` is asked
//! as `(Cast.id(), &target_dtype, [source_dtype])`.
//!
//! Support is declared in three places, and the session's
//! [`ArrayKernels`](crate::optimizer::kernels::ArrayKernels) registry collects them all as
//! [`DeclareSupport`] objects under the parent id:
//!
//! - an array encoding, with [`VTable::supports`], for encodings that execute themselves, such as
//!   `Patched` or `Interleave`;
//! - a scalar function, with [`ScalarFnVTable::supports`];
//! - an execute-parent kernel, with
//!   [`ExecuteParentKernel::supports`](crate::kernel::ExecuteParentKernel::supports), when it is
//!   registered on the canonical encoding of the parent's first child. A plugin adds support for
//!   a parent this way, for example `fill_null` over lists.
//!
//! Anything else registers a [`DeclareSupport`] directly with
//! [`ArrayKernels::register_support`](crate::optimizer::kernels::ArrayKernels::register_support),
//! for example the casts an extension type supports. A declaration only adds support: dtypes that
//! nothing declares are unsupported.
//!
//! [`ArrayKernels::explain_supports`](crate::optimizer::kernels::ArrayKernels::explain_supports)
//! lists every declaration consulted and its answer.

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::Arc;

use crate::array::VTable;
use crate::dtype::DType;
use crate::scalar_fn::ScalarFnVTable;

/// One declaration of which child dtypes a parent supports, as the registry stores it.
pub trait DeclareSupport: Debug + Send + Sync + 'static {
    /// Returns whether a parent with this `metadata` can execute children of these dtypes, one
    /// per slot, or `None` if this declaration says nothing about them.
    ///
    /// `metadata` is the parent's `TypedArrayData`, or for a scalar function its options.
    fn supports(&self, metadata: &dyn Any, children: &[DType]) -> Option<bool>;
}

/// Every declaration consulted for a support question, and the combined answer.
#[derive(Clone, Debug, Default)]
pub struct SupportExplanation {
    /// `Some(true)` if any declaration supports the dtypes, `Some(false)` if those that answer
    /// all decline, `None` if none answers.
    pub answer: Option<bool>,
    /// Each declaration consulted, in registration order, with its answer. Its `Debug` output
    /// says where it was declared.
    pub declarations: Vec<(Arc<dyn DeclareSupport>, Option<bool>)>,
}

impl SupportExplanation {
    pub(crate) fn push(&mut self, declaration: Arc<dyn DeclareSupport>, answer: Option<bool>) {
        self.answer = match (self.answer, answer) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), _) | (_, Some(false)) => Some(false),
            (None, None) => None,
        };
        self.declarations.push((declaration, answer));
    }
}

/// Erases [`VTable::supports`] of the encoding `V`.
#[derive(Debug)]
pub(crate) struct ArraySupport<V>(pub V);

impl<V: VTable> DeclareSupport for ArraySupport<V> {
    fn supports(&self, metadata: &dyn Any, children: &[DType]) -> Option<bool> {
        self.0
            .supports(metadata.downcast_ref::<V::TypedArrayData>()?, children)
    }
}

/// Erases [`ScalarFnVTable::supports`] of the function `F`.
pub(crate) struct ScalarFnSupport<F>(pub F);

impl<F: ScalarFnVTable> Debug for ScalarFnSupport<F> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ScalarFnSupport").field(&self.0.id()).finish()
    }
}

impl<F: ScalarFnVTable> DeclareSupport for ScalarFnSupport<F> {
    fn supports(&self, metadata: &dyn Any, children: &[DType]) -> Option<bool> {
        self.0
            .supports(metadata.downcast_ref::<F::Options>()?, children)
    }
}
