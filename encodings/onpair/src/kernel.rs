// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_functions::byte_length::ByteLength;
use vortex_functions::byte_length::ByteLengthExecuteAdaptor;
use vortex_functions::like::Like;
use vortex_functions::like::LikeExecuteAdaptor;
use vortex_session::VortexSession;

use crate::OnPair;

pub(super) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Cast.id(), OnPair, CastExecuteAdaptor(OnPair));
    kernels.register_execute_parent_kernel(Filter.id(), OnPair, FilterExecuteAdaptor(OnPair));
    kernels.register_execute_parent_kernel(Dict.id(), OnPair, TakeExecuteAdaptor(OnPair));
    kernels.register_execute_parent_kernel(Compare.id(), OnPair, CompareExecuteAdaptor(OnPair));
    kernels.register_execute_parent_kernel(Like.id(), OnPair, LikeExecuteAdaptor(OnPair));
    kernels.register_execute_parent(
        Boolean.id(),
        Like.id(),
        &[crate::compute::multi_like::onpair_multi_ilike_or],
    );
    kernels.register_execute_parent_kernel(
        ByteLength.id(),
        OnPair,
        ByteLengthExecuteAdaptor(OnPair),
    );
}
