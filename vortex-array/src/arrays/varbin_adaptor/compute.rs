// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Generic compute rules for [`VarBinAdaptor`]: slicing narrows only the `offsets` and `validity`
//! children, and nullability casts update the dtype and validity in place.

use std::ops::Range;

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::VarBinAdaptor;
use super::VarBinAdaptorArrayExt;
use super::VarBinAdaptorArraySlotsExt;
use crate::ArrayRef;
use crate::ArrayView;
use crate::IntoArray;
use crate::arrays::Slice;
use crate::arrays::slice::SliceReduce;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::dtype::DType;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;

pub(super) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Slice,
        VarBinAdaptor,
        const { &SliceReduceAdaptor(VarBinAdaptor) },
    );
    kernels.register_reduce_parent_rule(
        Cast,
        VarBinAdaptor,
        const { &CastReduceAdaptor(VarBinAdaptor) },
    );
}

impl SliceReduce for VarBinAdaptor {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let offsets = array.offsets().slice(range.start..range.end + 1)?;
        let validity = array.varbin_adaptor_validity().slice(range)?;
        Ok(Some(
            Self::try_new(
                array.dtype().clone(),
                array.bytes().clone(),
                offsets,
                validity,
            )?
            .into_array(),
        ))
    }
}

impl CastReduce for VarBinAdaptor {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }
        let Some(validity) = array
            .varbin_adaptor_validity()
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        Ok(Some(
            Self::try_new(
                dtype.clone(),
                array.bytes().clone(),
                array.offsets().clone(),
                validity,
            )?
            .into_array(),
        ))
    }
}
