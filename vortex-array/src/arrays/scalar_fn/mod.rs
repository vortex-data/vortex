// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub mod plugin;
mod rules;
mod vtable;

pub use array::ScalarFnArrayExt;
pub use vtable::*;

use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::is_not_null::IsNotNull;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    rules::register_parent_rules(session);
    session.kernels().register_scalar_fn_supports(Cast);
    session.kernels().register_scalar_fn_supports(IsNotNull);
}
