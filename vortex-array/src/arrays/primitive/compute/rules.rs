// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::arrays::Masked;
use crate::arrays::Primitive;
use crate::arrays::Slice;
use crate::arrays::fixed_width::FixedWidthMaskedValidityRule;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNullReduce;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Masked, Primitive, const { &FixedWidthMaskedValidityRule });
    kernels.register_reduce_parent_rule(Cast, Primitive, const { &CastReduceAdaptor(Primitive) });
    kernels.register_reduce_parent_rule(
        AssertNotNull,
        Primitive,
        const { &AssertNotNullReduce(Primitive) },
    );
    kernels.register_reduce_parent_rule(MaskFn, Primitive, const { &MaskReduceAdaptor(Primitive) });
    kernels.register_reduce_parent_rule(Slice, Primitive, const { &SliceReduceAdaptor(Primitive) });
}
