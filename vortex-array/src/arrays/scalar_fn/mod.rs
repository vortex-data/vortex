// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub mod plugin;
mod rules;
mod vtable;

pub use array::ScalarFnArrayExt;
pub(crate) use array::contains_fallible_scalar_fn;
pub(crate) use array::scalar_fn_is_infallible;
pub use vtable::*;

use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::get_item::GetItem;
use crate::scalar_fn::builtin::is_not_null::IsNotNull;
use crate::scalar_fn::builtin::literal::Literal;
use crate::scalar_fn::builtin::mask::Mask;
use crate::scalar_fn::builtin::not::Not;
use crate::scalar_fn::builtin::numeric::Numeric;
use crate::scalar_fn::builtin::pack::Pack;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    rules::register_parent_rules(session);
    // Each built-in function's execution and its own `supports`, through one registration.
    let kernels = session.kernels();
    // The array a `ScalarFnArray` exposes as its validity.
    kernels.register_execute(ScalarFnValidity);
    kernels.register_scalar_fn(AssertNotNull);
    kernels.register_scalar_fn(Boolean);
    kernels.register_scalar_fn(Cast);
    kernels.register_scalar_fn(Compare);
    kernels.register_scalar_fn(FillNull);
    kernels.register_scalar_fn(GetItem);
    kernels.register_scalar_fn(IsNotNull);
    kernels.register_scalar_fn(Literal);
    kernels.register_scalar_fn(Mask);
    kernels.register_scalar_fn(Not);
    kernels.register_scalar_fn(Numeric);
    kernels.register_scalar_fn(Pack);
}
