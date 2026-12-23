// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed and inner representations of scalar functions.
//!
//! - [`ScalarFn<V>`]: The public typed wrapper, parameterized by a concrete [`ScalarFnVTable`].
//! - [`TypedScalarFnInstance<V>`]: The inner struct that holds the vtable + options.
//! - [`DynScalarFn`]: The private sealed trait for type-erased dispatch (bound, options in self).
//!
//! [`ScalarFn<V>`]: crate::arrays::scalar_fn::ScalarFn

use std::any::Any;
use std::any::TypeId;
use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::scalar_fn::ScalarFnProbe;
use crate::dtype::DType;
use crate::dtype::FieldName;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ArrayReduceNode;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ExpressionReduceNode;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ReduceNodeValidity;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnExecutionStep;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnRef;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::display::ExprDisplay;

/// A typed scalar function instance, parameterized by a concrete [`ScalarFnVTable`].
///
/// You can construct one via [`new()`], and erase the type with [`erased()`] to obtain a
/// [`ScalarFnRef`].
///
/// [`new()`]: TypedScalarFnInstance::new
/// [`erased()`]: TypedScalarFnInstance::erased
pub struct TypedScalarFnInstance<V: ScalarFnVTable> {
    vtable: V,
    options: V::Options,
}

impl<V: ScalarFnVTable> TypedScalarFnInstance<V> {
    /// Create a new typed scalar function instance.
    pub fn new(vtable: V, options: V::Options) -> Self {
        Self { vtable, options }
    }

    /// Returns a reference to the vtable.
    pub fn vtable(&self) -> &V {
        &self.vtable
    }

    /// Returns a reference to the options.
    pub fn options(&self) -> &V::Options {
        &self.options
    }

    /// Erase the concrete type information, returning a type-erased [`ScalarFnRef`].
    pub fn erased(self) -> ScalarFnRef {
        ScalarFnRef(Arc::new(self))
    }

    fn check_result(&self, args: &dyn ExecutionArgs, result: &ArrayRef) -> VortexResult<()> {
        assert_eq!(
            result.len(),
            args.row_count(),
            "Expression execution {} returned vector of length {}, but expected {}",
            self.vtable.id(),
            result.len(),
            args.row_count(),
        );

        if cfg!(debug_assertions) {
            let args_dtypes: Vec<DType> = (0..args.num_inputs())
                .map(|i| args.get(i).map(|a| a.dtype().clone()))
                .collect::<VortexResult<_>>()?;
            let expected_dtype = V::return_dtype(&self.vtable, &self.options, &args_dtypes)?;
            vortex_error::vortex_ensure_eq!(
                result.dtype(),
                &expected_dtype,
                "Expression execution {} returned vector of invalid dtype",
                self.vtable.id(),
            );
        }

        Ok(())
    }

    fn reduce_node<T: ReduceNode>(&self, node: &T) -> VortexResult<Option<T>> {
        if let Some(reduced) = self.reduce_strict_null(node)? {
            return Ok(Some(reduced));
        }
        V::reduce(&self.vtable, &self.options, node)
    }

    /// Folds any strict scalar function to a null constant when any input is unconditionally null
    /// (`DType::Null` or a null constant).
    ///
    /// [`Cast`] is excluded because casting a null to a nullable target still validates structural
    /// compatibility (such as struct fields and sorted map keys) and folds constants in its own
    /// `reduce`.
    fn reduce_strict_null<T: ReduceNode>(&self, node: &T) -> VortexResult<Option<T>> {
        if TypeId::of::<V>() == TypeId::of::<Cast>() || !V::is_strict(&self.vtable, &self.options) {
            return Ok(None);
        }

        let mut has_null_child = false;
        for i in 0..node.child_count() {
            let child = node.child(i);
            if child.node_dtype()? == DType::Null
                || child.as_constant().is_some_and(Scalar::is_null)
            {
                has_null_child = true;
                break;
            }
        }
        if !has_null_child {
            return Ok(None);
        }

        let node_dtype = node.node_dtype()?;
        if !node_dtype.is_nullable() {
            return Ok(None);
        }

        Ok(Some(node.new_constant(Scalar::null(node_dtype))))
    }
}

/// An object-safe, sealed trait for bound scalar function dispatch.
///
/// Options are stored inside the implementing [`ScalarFn<V>`](crate::arrays::scalar_fn::ScalarFn), not passed externally.
/// This is the sole trait behind [`ScalarFnRef`]'s `Arc<dyn DynScalarFn>`.
pub(super) trait DynScalarFn: 'static + Send + Sync + super::sealed::Sealed {
    fn as_any(&self) -> &dyn Any;
    fn id(&self) -> ScalarFnId;
    fn options_any(&self) -> &dyn Any;

    // Bound methods — options accessed from self
    fn probe_scalar(&self, args: &mut ScalarFnProbe<'_, '_>) -> VortexResult<Scalar>;
    fn execute(&self, args: &dyn ExecutionArgs, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;
    fn execute_step(
        &self,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult>;
    fn return_dtype(&self, arg_types: &[DType]) -> VortexResult<DType>;
    fn bind_options(&self, arg_types: &[DType]) -> VortexResult<Option<ScalarFnRef>>;
    fn reduce_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<Option<ExpressionReduceNode<'a>>>;
    fn reduce_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<Option<ArrayReduceNode<'a>>>;
    fn arity(&self) -> Arity;
    fn child_name(&self, child_idx: usize) -> ChildName;
    fn literal_indices(&self) -> &'static [usize];
    fn is_strict(&self) -> bool;
    fn is_infallible(&self) -> bool;
    fn forwarded_field(&self, field: &FieldName) -> Option<usize>;

    // Expression methods — take expressions for tree traversal
    fn fmt_sql(&self, expression: &dyn ExprDisplay, f: &mut Formatter<'_>) -> fmt::Result;
    fn validity_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ExpressionReduceNode<'a>>>;
    fn validity_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ArrayReduceNode<'a>>>;

    // Options operations — self-contained
    fn options_serialize(&self) -> VortexResult<Option<Vec<u8>>>;
    fn options_eq(&self, other_options: &dyn Any) -> bool;
    fn options_hash(&self, hasher: &mut dyn Hasher);
    fn options_display(&self, f: &mut Formatter<'_>) -> fmt::Result;
    fn options_debug(&self, f: &mut Formatter<'_>) -> fmt::Result;
}

impl<V: ScalarFnVTable> DynScalarFn for TypedScalarFnInstance<V> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn id(&self) -> ScalarFnId {
        V::id(&self.vtable)
    }

    fn options_any(&self) -> &dyn Any {
        &self.options
    }

    fn probe_scalar(&self, args: &mut ScalarFnProbe<'_, '_>) -> VortexResult<Scalar> {
        self.vtable.probe_scalar(&self.options, args)
    }

    fn execute(&self, args: &dyn ExecutionArgs, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        match self.execute_step(args, ctx)?.into_step() {
            ScalarFnExecutionStep::Done(result) => Ok(result),
            // Take one executor step on the requested input and return this function lazily
            // over it, leaving the rest of the work to whoever executes the result.
            ScalarFnExecutionStep::ExecuteInput(idx, _) => {
                let mut inputs = (0..args.num_inputs())
                    .map(|i| args.get(i))
                    .collect::<VortexResult<Vec<_>>>()?;
                inputs[idx] = inputs[idx].clone().execute::<ArrayRef>(ctx)?;
                let scalar_fn =
                    TypedScalarFnInstance::new(self.vtable.clone(), self.options.clone()).erased();
                let array = ScalarFnArray::try_new_with_len(scalar_fn, inputs, args.row_count())?;
                Ok(array.into_array())
            }
        }
    }

    fn execute_step(
        &self,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        let result = V::execute_step(&self.vtable, &self.options, args, ctx)?;
        match result.step() {
            ScalarFnExecutionStep::Done(array) => self.check_result(args, array)?,
            ScalarFnExecutionStep::ExecuteInput(idx, done) => {
                vortex_ensure!(
                    *idx < args.num_inputs(),
                    "Scalar function {} requested input {idx}, but has {} inputs",
                    self.vtable.id(),
                    args.num_inputs(),
                );
                // Requesting an input that already matches would loop without progress.
                vortex_ensure!(
                    !done(&args.get(*idx)?),
                    "Scalar function {} requested execution of input {idx}, which is already done",
                    self.vtable.id(),
                );
            }
        }
        Ok(result)
    }

    fn return_dtype(&self, arg_dtypes: &[DType]) -> VortexResult<DType> {
        V::return_dtype(&self.vtable, &self.options, arg_dtypes)
    }

    fn bind_options(&self, arg_dtypes: &[DType]) -> VortexResult<Option<ScalarFnRef>> {
        Ok(V::bind_options(&self.vtable, &self.options, arg_dtypes)?
            .map(|options| TypedScalarFnInstance::new(self.vtable.clone(), options).erased()))
    }

    fn reduce_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<Option<ExpressionReduceNode<'a>>> {
        self.reduce_node(node)
    }

    fn reduce_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<Option<ArrayReduceNode<'a>>> {
        self.reduce_node(node)
    }

    fn arity(&self) -> Arity {
        V::arity(&self.vtable, &self.options)
    }

    fn child_name(&self, child_idx: usize) -> ChildName {
        V::child_name(&self.vtable, &self.options, child_idx)
    }

    fn literal_indices(&self) -> &'static [usize] {
        V::literal_indices(&self.vtable, &self.options)
    }

    fn is_strict(&self) -> bool {
        V::is_strict(&self.vtable, &self.options)
    }

    fn is_infallible(&self) -> bool {
        V::is_infallible(&self.vtable, &self.options)
    }

    fn forwarded_field(&self, field: &FieldName) -> Option<usize> {
        V::forwarded_field(&self.vtable, &self.options, field)
    }

    fn fmt_sql(&self, expression: &dyn ExprDisplay, f: &mut Formatter<'_>) -> fmt::Result {
        V::fmt_sql(&self.vtable, &self.options, expression, f)
    }

    fn validity_expression<'a>(
        &self,
        node: &ExpressionReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ExpressionReduceNode<'a>>> {
        V::validity(&self.vtable, &self.options, node)
    }

    fn validity_array<'a>(
        &self,
        node: &ArrayReduceNode<'a>,
    ) -> VortexResult<ReduceNodeValidity<ArrayReduceNode<'a>>> {
        V::validity(&self.vtable, &self.options, node)
    }

    fn options_serialize(&self) -> VortexResult<Option<Vec<u8>>> {
        V::serialize(&self.vtable, &self.options)
    }

    fn options_eq(&self, other_options: &dyn Any) -> bool {
        other_options
            .downcast_ref::<V::Options>()
            .is_some_and(|o| self.options == *o)
    }

    fn options_hash(&self, mut hasher: &mut dyn Hasher) {
        self.options.hash(&mut hasher);
    }

    fn options_display(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.options, f)
    }

    fn options_debug(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.options, f)
    }
}
