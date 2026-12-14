// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Replaces values and validity in arrays with one fixed-width byte record per row.

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use super::FixedWidthArray;
use crate::Executable;
use crate::ExecutionCtx;
use crate::array::Array;
use crate::arrays::PrimitiveArray;
use crate::dtype::UnsignedPType;
use crate::match_each_power_of_two_width;
use crate::match_each_unsigned_integer_ptype;
use crate::patches::Patches;

pub(crate) fn patch<V: FixedWidthArray>(
    array: Array<V>,
    patches: &Patches,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Array<V>>
where
    Array<V>: Executable,
{
    let dtype = array.dtype().clone();
    vortex_ensure!(
        dtype.eq_ignore_nullability(patches.dtype()),
        "Fixed-width patch values must have dtype {dtype}, got {}",
        patches.dtype(),
    );

    let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let patch_values = patches.values().clone().execute::<Array<V>>(ctx)?;
    vortex_ensure_eq!(indices.len(), patch_values.len());
    vortex_ensure!(
        indices.ptype().is_unsigned_int(),
        "Patch indices must be unsigned integers, got {}",
        indices.dtype(),
    );

    let len = array.len();
    let byte_width = V::byte_width(array.as_view());
    let offset = patches.offset();
    let validity = array.validity()?.patch(
        len,
        offset,
        indices.as_array(),
        &patch_values.validity()?,
        ctx,
    )?;

    let patch_values = V::values(patch_values.as_view());
    let mut values = V::into_values(array).into_mut();
    match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
        patch_records(
            values.as_mut_slice(),
            byte_width,
            len,
            indices.as_slice::<I>(),
            offset,
            patch_values.as_slice(),
        )
    })?;

    V::with_values(&dtype, values.freeze(), len, validity)
}

fn patch_records<I: UnsignedPType>(
    values: &mut [u8],
    byte_width: usize,
    len: usize,
    indices: &[I],
    offset: usize,
    patch_values: &[u8],
) -> VortexResult<()> {
    match_each_power_of_two_width!(
        byte_width,
        |W| { patch_fixed_chunks::<W, I>(values, len, indices, offset, patch_values) },
        _ => { patch_variable_records(values, byte_width, len, indices, offset, patch_values) }
    )
}

fn patch_fixed_chunks<const W: usize, I: UnsignedPType>(
    values: &mut [u8],
    len: usize,
    indices: &[I],
    offset: usize,
    patch_values: &[u8],
) -> VortexResult<()> {
    let (values, values_rem) = values.as_chunks_mut::<W>();
    debug_assert!(values_rem.is_empty());
    debug_assert_eq!(values.len(), len);
    let (patch_values, patch_rem) = patch_values.as_chunks::<W>();
    debug_assert!(patch_rem.is_empty());

    for (index, patch_value) in indices.iter().zip(patch_values) {
        let row = patch_row(*index, offset, len)?;
        values[row] = *patch_value;
    }
    Ok(())
}

fn patch_variable_records<I: UnsignedPType>(
    values: &mut [u8],
    byte_width: usize,
    len: usize,
    indices: &[I],
    offset: usize,
    patch_values: &[u8],
) -> VortexResult<()> {
    for (patch_idx, index) in indices.iter().enumerate() {
        let row = patch_row(*index, offset, len)?;
        let target = row * byte_width;
        let source = patch_idx * byte_width;
        values[target..target + byte_width]
            .copy_from_slice(&patch_values[source..source + byte_width]);
    }
    Ok(())
}

#[inline]
fn patch_row<I: UnsignedPType>(index: I, offset: usize, len: usize) -> VortexResult<usize> {
    index
        .to_usize()
        .and_then(|index| index.checked_sub(offset))
        .filter(|&row| row < len)
        .ok_or_else(|| {
            vortex_err!("Patch index {index} is out of bounds for length {len} at offset {offset}")
        })
}
