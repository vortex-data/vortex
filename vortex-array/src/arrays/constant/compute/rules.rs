// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::Filter;
use crate::arrays::Slice;
use crate::arrays::dict::TakeReduceAdaptor;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNullReduce;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::fill_null::FillNullReduceAdaptor;
use crate::scalar_fn::builtin::not::Not;
use crate::scalar_fn::builtin::not::NotReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, Constant, const { &CastReduceAdaptor(Constant) });
    kernels.register_reduce_parent_rule(
        AssertNotNull,
        Constant,
        const { &AssertNotNullReduce(Constant) },
    );
    kernels.register_reduce_parent_rule(Filter, Constant, const { &ConstantFilterRule });
    kernels.register_reduce_parent_rule(
        FillNull,
        Constant,
        const { &FillNullReduceAdaptor(Constant) },
    );
    kernels.register_reduce_parent_rule(Filter, Constant, const { &FilterReduceAdaptor(Constant) });
    kernels.register_reduce_parent_rule(Not, Constant, const { &NotReduceAdaptor(Constant) });
    kernels.register_reduce_parent_rule(Slice, Constant, const { &SliceReduceAdaptor(Constant) });
    kernels.register_reduce_parent_rule(Dict, Constant, const { &TakeReduceAdaptor(Constant) });
    kernels.register_execute_parent_kernel(Dict.id(), Constant, TakeReduceAdaptor(Constant));
}

#[derive(Debug)]
struct ConstantFilterRule;

impl ArrayParentReduceRule<Constant> for ConstantFilterRule {
    type Parent = Filter;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Constant>,
        parent: ArrayView<'_, Filter>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            ConstantArray::new(child.scalar.clone(), parent.len()).into_array(),
        ))
    }
}
