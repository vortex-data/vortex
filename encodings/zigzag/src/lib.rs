// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub use array::*;
pub use compress::*;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

mod array;
mod codec;
mod compress;
mod compute;
mod kernel;
mod rules;
mod slice;

/// Initialize zigzag encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(ZigZag, ZigZag);
    kernel::initialize(session);
    rules::register_parent_rules(session);
}
