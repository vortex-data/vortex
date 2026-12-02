// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::ArrayVTable;
use crate::arrays::Dict;
use crate::arrays::Filter;
use crate::arrays::Slice;
use crate::arrays::dict::TakeExecuteAdaptor;
use crate::arrays::filter::FilterExecuteAdaptor;
use crate::arrays::patched::Patched;
use crate::arrays::slice::SliceExecuteAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::fill_null::FillNullReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask;
use crate::scalar_fn::builtin::mask::MaskExecuteAdaptor;
use crate::scalar_fn::builtin::not::Not;
use crate::scalar_fn::builtin::not::NotReduceAdaptor;

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Slice.id(), Patched, SliceExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Filter.id(), Patched, FilterExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Dict.id(), Patched, TakeExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Compare.id(), Patched, CompareExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Mask.id(), Patched, MaskExecuteAdaptor(Patched));
    kernels.register_reduce_parent_rule(Cast, Patched, const { &CastReduceAdaptor(Patched) });
    kernels.register_reduce_parent_rule(
        FillNull,
        Patched,
        const { &FillNullReduceAdaptor(Patched) },
    );
    kernels.register_reduce_parent_rule(Not, Patched, const { &NotReduceAdaptor(Patched) });
}
