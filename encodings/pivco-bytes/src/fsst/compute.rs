// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Kernels for [`PivcoFsst`]. Slices narrow the children alone, sparse filters and takes decode
//! only the code bytes of the rows they keep, and filter, compare and `LIKE` run FSST's kernels on
//! the decoded codes, so that none of them decompresses strings it does not return.

use std::ops::Range;

use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::dtype::DType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_fsst::FSST;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;
use vortex_mask::Mask;

use crate::PivcoFsst;
use crate::PivcoFsstArrayExt;

/// A filter or take of more than one row in this many decodes all the code bytes instead.
const SPARSE_RATIO: usize = 8;

fn validity_of(array: ArrayView<'_, PivcoFsst>) -> Validity {
    child_to_validity(array.validity_child(), array.dtype().nullability())
}

/// Slicing narrows the offsets, lengths and validity; the code bytes stay whole and the decode
/// reads only the ones the slice spans.
impl SliceReduce for PivcoFsst {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            PivcoFsst::try_new(
                array.dtype().clone(),
                array.data().clone(),
                array.codes_bytes().clone(),
                array.codes_offsets().slice(range.start..range.end + 1)?,
                array.uncompressed_lengths().slice(range.clone())?,
                validity_of(array).slice(range)?,
            )?
            .into_array(),
        ))
    }
}

/// A cast that only changes nullability keeps the children.
impl CastReduce for PivcoFsst {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }
        let Some(validity) =
            validity_of(array).trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        Ok(Some(
            PivcoFsst::try_new(
                dtype.clone(),
                array.data().clone(),
                array.codes_bytes().clone(),
                array.codes_offsets().clone(),
                array.uncompressed_lengths().clone(),
                validity,
            )?
            .into_array(),
        ))
    }
}

impl TakeExecute for PivcoFsst {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let len = array.len();
        if indices.len().saturating_mul(SPARSE_RATIO) > len {
            let fsst = Self::to_fsst(array, ctx)?;
            return <FSST as TakeExecute>::take(fsst.as_view(), indices, ctx);
        }
        let idx = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let valid = idx.validity()?.execute_mask(idx.len(), ctx)?;
        // A null index reads row 0, which its null validity hides.
        let rows: Vec<usize> = match_each_integer_ptype!(idx.ptype(), |P| {
            idx.as_slice::<P>()
                .iter()
                .enumerate()
                .map(|(i, &index)| {
                    if !valid.value(i) {
                        return Ok(0);
                    }
                    let index: i128 = index.as_();
                    match usize::try_from(index) {
                        Ok(row) if row < len => Ok(row),
                        _ => vortex_bail!("Take index {index} out of bounds for length {len}"),
                    }
                })
                .collect::<VortexResult<_>>()?
        });
        let rows_array = PrimitiveArray::from_iter(rows.iter().map(|&r| r as u64)).into_array();
        let lengths = array.uncompressed_lengths().take(rows_array)?;
        let validity = validity_of(array).take(indices)?;
        Ok(Some(
            Self::gather_fsst(array, &rows, lengths, validity, ctx)?.into_array(),
        ))
    }
}

impl FilterKernel for PivcoFsst {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if let Mask::Values(values) = mask {
            let lengths = array.uncompressed_lengths().filter(mask.clone())?;
            let validity = validity_of(array).filter(mask)?;
            return Ok(Some(
                Self::gather_fsst(array, values.indices(), lengths, validity, ctx)?.into_array(),
            ));
        }
        let fsst = Self::to_fsst(array, ctx)?;
        <FSST as FilterKernel>::filter(fsst.as_view(), mask, ctx)
    }
}

impl CompareKernel for PivcoFsst {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if rhs.as_constant().is_none() {
            return Ok(None);
        }
        let fsst = Self::to_fsst(lhs, ctx)?;
        <FSST as CompareKernel>::compare(fsst.as_view(), rhs, operator, ctx)
    }
}

impl LikeKernel for PivcoFsst {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if pattern.as_constant().is_none() || options.case_insensitive {
            return Ok(None);
        }
        let fsst = Self::to_fsst(array, ctx)?;
        <FSST as LikeKernel>::like(fsst.as_view(), pattern, options, ctx)
    }
}
