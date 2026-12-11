// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::arrays::FixedSizeBinary;
use crate::arrays::Masked;
use crate::arrays::Slice;
use crate::arrays::fixed_width::FixedWidthMaskedValidityRule;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Masked,
        FixedSizeBinary,
        const { &FixedWidthMaskedValidityRule },
    );
    kernels.register_reduce_parent_rule(
        Cast,
        FixedSizeBinary,
        const { &CastReduceAdaptor(FixedSizeBinary) },
    );
    kernels.register_reduce_parent_rule(
        MaskFn,
        FixedSizeBinary,
        const { &MaskReduceAdaptor(FixedSizeBinary) },
    );
    kernels.register_reduce_parent_rule(
        Slice,
        FixedSizeBinary,
        const { &SliceReduceAdaptor(FixedSizeBinary) },
    );
}
