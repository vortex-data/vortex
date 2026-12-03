// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::arrays::Filter;
use crate::arrays::Null;
use crate::arrays::Slice;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastExecuteAdaptor;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Filter, Null, const { &FilterReduceAdaptor(Null) });
    kernels.register_reduce_parent_rule(Cast, Null, const { &CastReduceAdaptor(Null) });
    kernels.register_execute_parent_kernel(Cast.id(), Null, CastExecuteAdaptor(Null));
    kernels.register_reduce_parent_rule(MaskFn, Null, const { &MaskReduceAdaptor(Null) });
    kernels.register_reduce_parent_rule(Slice, Null, const { &SliceReduceAdaptor(Null) });
}
