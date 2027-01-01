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
use crate::arrays::patched::compute::PatchedCodes;
use crate::arrays::patched::compute::SlicedPatchedCodes;
use crate::arrays::slice::SliceExecuteAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::CompareExecuteAdaptor;

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Slice.id(), Patched, SliceExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Filter.id(), Patched, FilterExecuteAdaptor(Patched));
    // Dictionary values take; dictionary codes move the lookup into the base and the patches.
    kernels.register_execute_parent_kernel(Dict.id(), Patched, TakeExecuteAdaptor(Patched));
    kernels.register_execute_parent_kernel(Dict.id(), Patched, PatchedCodes);
    kernels.register_execute_parent_kernel(Dict.id(), Slice, SlicedPatchedCodes);
    kernels.register_reduce_parent_rule(Dict, Patched, const { &PatchedCodes });
    kernels.register_execute_parent_kernel(Compare.id(), Patched, CompareExecuteAdaptor(Patched));
}
