// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::Masked;
use crate::arrays::Slice;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::arrays::slice::SliceReduce;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Masked,
        FixedSizeBinary,
        const { &FixedSizeBinaryMaskedValidityRule },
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

/// Rule to push down validity masking from a [`Masked`] parent into a fixed-size binary child.
///
/// The parent's validity is merged with the child's validity, removing the `Masked` wrapper.
#[derive(Default, Debug)]
pub struct FixedSizeBinaryMaskedValidityRule;

impl ArrayParentReduceRule<FixedSizeBinary> for FixedSizeBinaryMaskedValidityRule {
    type Parent = Masked;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, FixedSizeBinary>,
        parent: ArrayView<'_, Masked>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let masked = FixedSizeBinaryArray::try_new_handle(
            array.buffer_handle().clone(),
            array.byte_width(),
            array.validity()?.and(parent.validity()?)?,
            array.len(),
        )?;
        Ok(Some(masked.into_array()))
    }
}

impl SliceReduce for FixedSizeBinary {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let byte_width = array.byte_width();
        let byte_range = range.start * byte_width as usize..range.end * byte_width as usize;

        // NB: `BufferHandle::slice` panics if the byte range endpoints are not multiples of the
        // buffer's declared alignment. An array may hold an over-aligned buffer (such as
        // `DEFAULT_ALIGNMENT`), so relax the declared alignment to `required` (zero-copy) before
        // slicing on row boundaries.
        let required = FixedSizeBinaryArray::required_alignment(byte_width);
        let values = if array.buffer_handle().alignment() > required {
            array
                .buffer_handle()
                .clone()
                .ensure_aligned(required)?
                .slice(byte_range)
        } else {
            array.buffer_handle().slice(byte_range)
        };

        let validity = array.validity()?.slice(range.clone())?;

        let sliced =
            FixedSizeBinaryArray::try_new_handle(values, byte_width, validity, range.len())?;
        Ok(Some(sliced.into_array()))
    }
}
