// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::ArrayVTable;
use crate::arrays::Chunked;
use crate::arrays::Constant;
use crate::arrays::Dict;
use crate::arrays::Filter;
use crate::arrays::Slice;
use crate::arrays::dict::TakeExecuteAdaptor;
use crate::arrays::dict::compute::rules::DictSparseScalarFnKernel;
use crate::arrays::dict::take::DictConstantCodesKernel;
use crate::arrays::filter::FilterExecuteAdaptor;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::arrays::slice::SliceExecuteAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::fill_null::FillNullExecuteAdaptor;
use crate::scalar_fn::builtin::mask::Mask;
use crate::scalar_fn::builtin::mask::MaskExecuteAdaptor;

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(AnyScalarFn.id(), Dict, DictSparseScalarFnKernel);
    kernels.register_execute_parent_kernel(Compare.id(), Dict, CompareExecuteAdaptor(Dict));
    kernels.register_execute_parent_kernel(Dict.id(), Chunked, TakeExecuteAdaptor(Chunked));
    kernels.register_execute_parent_kernel(Dict.id(), Constant, DictConstantCodesKernel);
    kernels.register_execute_parent_kernel(Dict.id(), Dict, TakeExecuteAdaptor(Dict));
    kernels.register_execute_parent_kernel(Filter.id(), Dict, FilterExecuteAdaptor(Dict));
    kernels.register_execute_parent_kernel(Slice.id(), Dict, SliceExecuteAdaptor(Dict));
    kernels.register_execute_parent_kernel(FillNull.id(), Dict, FillNullExecuteAdaptor(Dict));
    kernels.register_execute_parent_kernel(Mask.id(), Dict, MaskExecuteAdaptor(Dict));
}
