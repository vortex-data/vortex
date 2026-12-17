// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::array::VTable;
use crate::arrays::Dict;
use crate::arrays::Filter;
use crate::arrays::Slice;
use crate::arrays::Variant;
use crate::arrays::dict::TakeReduceAdaptor;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastExecuteAdaptor;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, Variant, const { &CastReduceAdaptor(Variant) });
    kernels.register_execute_parent_kernel(Cast.id(), Variant, CastExecuteAdaptor(Variant));
    kernels.register_reduce_parent_rule(Slice, Variant, const { &SliceReduceAdaptor(Variant) });
    kernels.register_reduce_parent_rule(Filter, Variant, const { &FilterReduceAdaptor(Variant) });
    kernels.register_reduce_parent_rule(Dict, Variant, const { &TakeReduceAdaptor(Variant) });
    kernels.register_execute_parent_kernel(Dict.id(), Variant, TakeReduceAdaptor(Variant));
}
