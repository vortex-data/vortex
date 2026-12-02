// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub mod plugin;
mod rules;
mod vtable;

pub use array::ScalarFnArrayExt;
pub use vtable::*;

use crate::optimizer::kernels::ArrayKernelsExt;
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
    session.kernels().register_scalar_fn_supports(Boolean);
    session.kernels().register_scalar_fn_supports(Cast);
    session.kernels().register_scalar_fn_supports(Compare);
    session.kernels().register_scalar_fn_supports(FillNull);
    session.kernels().register_scalar_fn_supports(GetItem);
    session.kernels().register_scalar_fn_supports(IsNotNull);
    session.kernels().register_scalar_fn_supports(Literal);
    session.kernels().register_scalar_fn_supports(Mask);
    session.kernels().register_scalar_fn_supports(Not);
    session.kernels().register_scalar_fn_supports(Numeric);
    session.kernels().register_scalar_fn_supports(Pack);
}
