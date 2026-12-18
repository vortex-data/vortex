// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Byte-wise extrema for UUID, whose storage is a fixed-size list of 16 bytes.
//!
//! Lists have no min/max kernel, so this is a temporary special case until UUID moves to
//! `FixedSizeBinary` storage, which has one.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_session::registry::CachedId;

use super::MinMaxResult;
use super::byte_extrema;
use crate::fixed_size_bytes::FixedSizeBytes;
use crate::fixed_size_bytes::is_fixed_size_bytes;

/// Whether `ext` is the `vortex.uuid` extension, whose big-endian storage bytes order like the
/// UUIDs they encode.
pub(super) fn is_uuid(ext: &ExtDTypeRef) -> bool {
    static UUID: CachedId = CachedId::new("vortex.uuid");

    ext.id() == *UUID && is_fixed_size_bytes(ext.storage_dtype())
}

/// The byte-wise extrema of the UUID `storage`, or `None` if every UUID is null.
pub(super) fn uuid_storage_extrema(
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
