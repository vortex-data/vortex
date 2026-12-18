// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Byte-wise extrema for extensions over fixed-size lists of bytes, such as UUID.
//!
//! Lists have no min/max kernel. An extension that claims [`Claim::Ord`] promises that its values
//! order like their storage, so its byte storage can still be compared.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use super::MinMaxResult;
use super::byte_extrema;
use crate::fixed_size_bytes::FixedSizeBytes;
use crate::fixed_size_bytes::is_fixed_size_bytes;

/// Whether `dtype` is an extension whose values order like its fixed-size byte storage.
pub(super) fn is_ordered_bytes(dtype: &DType) -> bool {
    matches!(dtype, DType::Extension(ext) if is_fixed_size_bytes(ext.storage_dtype()))
        && dtype.holds(Claim::Ord)
}

/// The byte-wise extrema of the fixed-size byte `storage`, or `None` if every value is null.
pub(super) fn byte_storage_extrema(
    storage: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<MinMaxResult>> {
    let storage = storage.clone().execute::<FixedSizeListArray>(ctx)?;
    let mask = storage
        .as_ref()
        .validity()?
        .execute_mask(storage.len(), ctx)?;
    let bytes = FixedSizeBytes::try_new(&storage, ctx)?;
    let Some((min, max)) = byte_extrema(|rows| bytes.values(rows), &mask) else {
        return Ok(None);
    };

    let (element_dtype, ..) = storage.dtype_parts();
    let make_scalar = |value: &[u8]| {
        Scalar::fixed_size_list(
            element_dtype.clone(),
            value
                .iter()
                .map(|&byte| Scalar::primitive(byte, NonNullable))
                .collect(),
            NonNullable,
        )
    };

    Ok(Some(MinMaxResult {
        min: make_scalar(min),
        max: make_scalar(max),
    }))
}
