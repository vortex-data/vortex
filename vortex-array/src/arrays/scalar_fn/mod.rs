// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub mod plugin;
mod rules;
mod vtable;

pub use array::ScalarFnArrayExt;
pub use vtable::*;

use crate::install::Function;
use crate::install::InstallExt;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::TemporalCastSupport;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    rules::register_parent_rules(session);
    session.install(Function::new(Cast).support(TemporalCastSupport));
}
