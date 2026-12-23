// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Type-erased scalar function ([`ScalarFnRef`]).

use std::any::type_name;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_utils::debug_with::DebugWith;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::arrays::scalar_fn::ScalarFnProbe;
use crate::dtype::DType;
use crate::scalar::Scalar;
use crate::scalar_fn::ArrayReduceNode;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ExpressionReduceNode;
use crate::scalar_fn::ReduceNodeValidity;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::cast_is_infallible;
use crate::scalar_fn::display::ExprDisplay;
use crate::scalar_fn::options::ScalarFnOptions;
use crate::scalar_fn::signature::ScalarFnSignature;
use crate::scalar_fn::typed::DynScalarFn;
use crate::scalar_fn::typed::TypedScalarFnInstance;

/// A type-erased scalar function, pairing a vtable with bound options behind a trait object.
///
/// This stores a [`ScalarFnVTable`] and its options behind an `Arc<dyn DynScalarFn>`, allowing
/// heterogeneous storage inside [`crate::arrays::ScalarFnArray`].
///
/// Use [`super::TypedScalarFnInstance::new()`] to construct, and [`super::TypedScalarFnInstance::erased()`] to
/// obtain a [`ScalarFnRef`].
#[derive(Clone)]
pub struct ScalarFnRef(pub(super) Arc<dyn DynScalarFn>);

impl ScalarFnRef {
    /// Returns the ID of this scalar function.
    pub fn id(&self) -> ScalarFnId {
        self.0.id()
    }

    /// Checks this call for value-dependent errors. The caller must check its children separately.
    ///
    /// Only a [`Cast`] needs the input dtype. Request it lazily because a function with no arguments
    /// has no first child.
    pub(crate) fn is_infallible_for<'a>(
        &self,
        first_child_dtype: impl FnOnce() -> &'a DType,
    ) -> bool {
        if self.signature().is_infallible() {
            return true;
        }

        self.as_opt::<Cast>()
            .is_some_and(|target| cast_is_infallible(first_child_dtype(), target))
    }

    /// Returns whether the scalar function is of the given vtable type.
    pub fn is<V: ScalarFnVTable>(&self) -> bool {
        self.0.as_any().is::<TypedScalarFnInstance<V>>()
    }

    /// Returns the typed options for this scalar function if it matches the given vtable type.
    pub fn as_opt<V: ScalarFnVTable>(&self) -> Option<&V::Options> {
        self.0
            .as_any()
            .downcast_ref::<TypedScalarFnInstance<V>>()
            .map(|sf| sf.options())
    }

    /// Returns the typed options for this scalar function if it matches the given vtable type.
    ///
    /// # Panics
    ///
    /// Panics if the vtable type does not match.
    pub fn as_<V: ScalarFnVTable>(&self) -> &V::Options {
        self.as_opt::<V>()
            .vortex_expect("Expression options type mismatch")
    }

    /// Downcast to the concrete [`TypedScalarFnInstance`].
    ///
    /// Returns `Err(self)` if the downcast fails.
    pub fn try_downcast<V: ScalarFnVTable>(
        self,
    ) -> Result<Arc<TypedScalarFnInstance<V>>, ScalarFnRef> {
        if self.0.as_any().is::<TypedScalarFnInstance<V>>() {
            let ptr = Arc::into_raw(self.0) as *const TypedScalarFnInstance<V>;
            Ok(unsafe { Arc::from_raw(ptr) })
        } else {
            Err(self)
        }
    }

    /// Downcast to the concrete [`TypedScalarFnInstance`].
    ///
    /// # Panics
    ///
    /// Panics if the downcast fails.
    pub fn downcast<V: ScalarFnVTable>(self) -> Arc<TypedScalarFnInstance<V>> {
        self.try_downcast::<V>()
            .map_err(|this| {
                vortex_err!(
                    "Failed to downcast ScalarFnRef {} to {}",
                    this.0.id(),
                    type_name::<V>(),
                )
            })
            .vortex_expect("Failed to downcast ScalarFnRef")
    }

    /// Try to downcast into a typed [`TypedScalarFnInstance`].
    pub fn downcast_ref<V: ScalarFnVTable>(&self) -> Option<&TypedScalarFnInstance<V>> {
        self.0.as_any().downcast_ref::<TypedScalarFnInstance<V>>()
    }

    /// The type-erased options for this scalar function.
    pub fn options(&self) -> ScalarFnOptions<'_> {
        ScalarFnOptions { inner: &*self.0 }
    }

    /// Signature information for this scalar function.
    pub fn signature(&self) -> ScalarFnSignature<'_> {
        ScalarFnSignature { inner: &*self.0 }
    }

    /// Infers the return [`DType`] from the argument types and bound options.
    ///
    /// Does not check execution support; use [`ArrayKernels::supports`] during planning (for
    /// example, casting `I32` to `Utf8` infers `Utf8` even without a registered kernel).
    ///
    /// [`ArrayKernels::supports`]: crate::optimizer::kernels::ArrayKernels::supports
    pub fn return_dtype(&self, arg_types: &[DType]) -> VortexResult<DType> {
        self.0.return_dtype(arg_types)
    }

    /// Bind whatever in the options depends on the argument types, or keep this function if
    /// nothing does. See [`ScalarFnVTable::bind_options`].
    pub fn bind_options(self, arg_types: &[DType]) -> VortexResult<ScalarFnRef> {
        Ok(self.0.bind_options(arg_types)?.unwrap_or(self))
    }

    /// Symbolic validity of this node in an expression tree
    pub(crate) fn validity_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ExpressionReduceNode<'a>>> {
        self.0.validity_expression(node)
    }

    /// Symbolic validity of this in an array tree
    pub(crate) fn validity_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ArrayReduceNode<'a>>> {
        self.0.validity_array(node)
    }

    pub(crate) fn probe_scalar(&self, args: &mut ScalarFnProbe<'_, '_>) -> VortexResult<Scalar> {
        self.0.probe_scalar(args)
    }

    /// Execute the expression given the input arguments.
    pub fn execute(
        &self,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.0.execute(args, ctx)
    }

    /// Perform a single step of execution given the input arguments.
    ///
    /// See [`ScalarFnVTable::execute_step`].
    pub fn execute_step(
        &self,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        self.0.execute_step(args, ctx)
    }

    /// Perform abstract reduction on this scalar function node in an expression tree.
    pub fn reduce_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<Option<ExpressionReduceNode<'a>>> {
        self.0.reduce_expression(node)
    }

    /// Perform abstract reduction on this scalar function node in an array tree.
    pub fn reduce_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<Option<ArrayReduceNode<'a>>> {
        self.0.reduce_array(node)
    }

    // ------------------------------------------------------------------
    // Expression-taking methods — used by expr/ module via pub(crate)
    // ------------------------------------------------------------------

    /// Format an expression tree in SQL-style format.
    pub fn fmt_sql(&self, expr: &dyn ExprDisplay, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt_sql(expr, f)
    }

    /// Simplify this scalar function node in an expression tree. See
    /// [`ScalarFnVTable::simplify`].
    pub fn simplify_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<Option<ExpressionReduceNode<'a>>> {
        self.0.simplify_expression(node)
    }
}

impl Debug for ScalarFnRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScalarFnRef")
            .field("vtable", &self.0.id())
            .field("options", &DebugWith(|fmt| self.0.options_debug(fmt)))
            .finish()
    }
}

impl Display for ScalarFnRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}(", self.0.id())?;
        self.0.options_display(f)?;
        write!(f, ")")
    }
}

impl PartialEq for ScalarFnRef {
    fn eq(&self, other: &Self) -> bool {
        self.0.id() == other.0.id() && self.0.options_eq(other.0.options_any())
    }
}
impl Eq for ScalarFnRef {}

impl Hash for ScalarFnRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.id().hash(state);
        self.0.options_hash(state);
    }
}
