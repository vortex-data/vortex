// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::array::VTable;
use crate::arrays::Dict;
use crate::arrays::Slice;
use crate::arrays::Union;
use crate::arrays::dict::TakeReduceAdaptor;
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
    kernels.register_reduce_parent_rule(Cast, Union, const { &CastReduceAdaptor(Union) });
    kernels.register_execute_parent_kernel(Cast.id(), Union, CastExecuteAdaptor(Union));
    kernels.register_reduce_parent_rule(MaskFn, Union, const { &MaskReduceAdaptor(Union) });
    kernels.register_reduce_parent_rule(Slice, Union, const { &SliceReduceAdaptor(Union) });
    kernels.register_reduce_parent_rule(Dict, Union, const { &TakeReduceAdaptor(Union) });
    kernels.register_execute_parent_kernel(Dict.id(), Union, TakeReduceAdaptor(Union));
}
