// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::dtype::FieldName;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::typed::DynScalarFn;

/// Information about the signature of an expression.
pub struct ScalarFnSignature<'a> {
    pub(super) inner: &'a dyn DynScalarFn,
}

impl ScalarFnSignature<'_> {
    /// Returns the arity of this expression.
    pub fn arity(&self) -> Arity {
        self.inner.arity()
    }

    /// Returns the name of the nth child of this expression.
    pub fn child_name(&self, index: usize) -> ChildName {
        self.inner.child_name(index)
    }

    /// Zero-based indices of arguments that must be literals in an expression.
    pub fn literal_indices(&self) -> &'static [usize] {
        self.inner.literal_indices()
    }

    /// Checks literal arguments before evaluation or optimization can turn a column into a constant.
    pub fn validate_literals<T: Display>(
        &self,
        children: &[T],
        is_literal: impl Fn(&T) -> bool,
    ) -> VortexResult<()> {
        for &index in self.literal_indices() {
            let child = children.get(index).ok_or_else(|| {
                vortex_err!("{} is missing argument at index {index}", self.inner.id())
            })?;
            vortex_ensure!(
                is_literal(child),
                "{} requires a literal for {}, got {child}",
                self.inner.id(),
                self.child_name(index)
            );
        }
        Ok(())
    }

    /// Returns whether this expression itself is strict.
    /// See [`crate::scalar_fn::ScalarFnVTable::is_strict`].
    pub fn is_strict(&self) -> bool {
        self.inner.is_strict()
    }

    /// Returns whether this expression itself is infallible.
    /// See [`crate::scalar_fn::ScalarFnVTable::is_infallible`].
    pub fn is_infallible(&self) -> bool {
        self.inner.is_infallible()
    }

    /// Returns the child whose field `field` this expression passes through unchanged.
    /// See [`crate::scalar_fn::ScalarFnVTable::forwarded_field`].
    pub fn forwarded_field(&self, field: &FieldName) -> Option<usize> {
        self.inner.forwarded_field(field)
    }
}
