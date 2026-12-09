// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Built-in constant detection and encoding.
//!
//! Constant arrays are not compressed through a pluggable [`Scheme`]: the compressor always
//! detects constant leaf and nested arrays itself, before evaluating any registered scheme.
//! Detection is skipped while compressing samples, since a constant sample does not imply that
//! the full array is constant.
//!
//! [`Scheme`]: crate::scheme::Scheme

use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::is_constant::supports_is_constant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::varbinview::Ref;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_decimal_value_type;
use vortex_array::match_each_native_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::validity::Validity;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::scheme::SchemeId;
use crate::trace;

/// Synthetic scheme ID reported in traces when the compressor's built-in constant encoding wins.
const CONSTANT_SCHEME_ID: SchemeId = SchemeId {
    name: "vortex.compressor.constant",
};

/// Checks for equal valid values without generating compression statistics.
///
/// The caller has already handled empty and all-null arrays. All-valid arrays reuse the ordinary
/// constant check when [`supports_is_constant`] allows their dtype. Arrays that neither check
/// supports conservatively return false, so that the compressor keeps them as they are.
pub(crate) fn is_constant_for_compression(
    array: &ArrayRef,
    allow_masked: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let mask = array.validity()?.execute_mask(array.len(), ctx)?;
    let Some(first) = mask.first() else {
        return Ok(!array.is_empty());
    };
    if !allow_masked && !mask.all_true() {
        return Ok(false);
    }

    Ok(match array.clone().execute::<Columnar>(ctx)? {
        Columnar::Constant(_) => true,
        Columnar::Canonical(Canonical::Extension(array)) => {
            // Compare storage before consulting extension min/max, which can hide NaNs.
            is_constant_for_compression(array.storage_array(), allow_masked, ctx)?
        }
        Columnar::Canonical(_) if mask.all_true() && supports_is_constant(array.dtype()) => {
            is_constant(array, ctx)?
        }
        Columnar::Canonical(Canonical::Primitive(array)) => {
            match_each_native_ptype!(array.ptype(), |T| {
                let values = array.as_slice::<T>();
                let first = values[first];
                all_valid_match(&mask, |i| values[i].is_eq(first))
            })
        }
        Columnar::Canonical(Canonical::Bool(array)) => {
            let Mask::Values(valid) = &mask else {
                unreachable!("all-valid and all-null masks handled above");
            };
            let values = array.bit_buffer_view();
            let expected = if values.value(first) { u64::MAX } else { 0 };
            values
                .chunks()
                .iter_padded()
                .zip(valid.bit_buffer().chunks().iter_padded())
                .all(|(values, valid)| ((values ^ expected) & valid) == 0)
        }
        Columnar::Canonical(Canonical::Decimal(array)) => {
            match_each_decimal_value_type!(array.values_type(), |T| {
                let values = array.buffer::<T>();
                let first = values[first];
                all_valid_match(&mask, |i| values[i] == first)
            })
        }
        Columnar::Canonical(Canonical::VarBinView(array)) => {
            is_constant_varbinview(array.as_view(), &mask, first)
        }
        Columnar::Canonical(_)
            if array.dtype().is_nested() && supports_is_constant(array.dtype()) =>
        {
            is_partially_valid_nested_constant(array, &mask, ctx)?
        }
        _ => false,
    })
}

/// Checks whether all valid rows of a partially valid nested array are equal.
///
/// Compares the first two valid rows before filtering so non-constant arrays fail without copying.
fn is_partially_valid_nested_constant(
    array: &ArrayRef,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let Mask::Values(valid) = mask else {
        return Ok(true);
    };
    let mut indices = valid.bit_buffer().set_indices();
    let Some(first) = indices.next() else {
        return Ok(true);
    };
    let Some(second) = indices.next() else {
        return Ok(true);
    };

    if !all_non_distinct(
        &array.slice(first..first + 1)?,
        &array.slice(second..second + 1)?,
        ctx,
    )? {
        return Ok(false);
    }

    is_constant(&array.filter(mask.clone())?, ctx)
}

/// Returns `true` if `matches` holds for every valid index in `mask`, stopping at the first index
/// where it does not.
fn all_valid_match(mask: &Mask, mut matches: impl FnMut(usize) -> bool) -> bool {
    match mask {
        Mask::AllTrue(len) => (0..*len).all(matches),
        Mask::AllFalse(_) => true,
        Mask::Values(valid) => valid
            .bit_buffer()
            .try_for_each_set_index(|i| if matches(i) { Ok(()) } else { Err(()) })
            .is_ok(),
    }
}

/// Returns `true` if every valid value equals the value at `first`, the first valid index.
///
/// Views are compared before bytes: identical views, then lengths and prefixes, and for
/// out-of-line values the buffer location, so the data buffers are only read to confirm values
/// that share a length and prefix but live at different locations.
fn is_constant_varbinview(array: ArrayView<'_, VarBinView>, mask: &Mask, first: usize) -> bool {
    let views = array.views();
    let first = &views[first];
    if first.is_inlined() {
        return all_valid_match(mask, |i| {
            let view = &views[i];
            view == first
                || (view.is_inlined() && view.as_inlined().value() == first.as_inlined().value())
        });
    }

    let first = first.as_view();
    let buffers = array
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host())
        .collect::<Vec<_>>();
    let bytes = |view: &Ref| &buffers[view.buffer_index as usize][view.as_range()];
    let first_bytes = bytes(first);
    all_valid_match(mask, |i| {
        let view = &views[i];
        if view.len() != first.size {
            return false;
        }
        let view = view.as_view();
        view.prefix == first.prefix
            && ((view.buffer_index == first.buffer_index && view.offset == first.offset)
                || bytes(view) == first_bytes)
    })
}

/// Encodes an array whose valid values are all equal as the winning "scheme", recording the result
/// in the trace.
///
/// Returns the original array if the constant encoding is not smaller.
///
/// # Errors
///
/// Returns an error if [`compress_constant`] fails.
pub(crate) fn compress_as_constant(
    array: ArrayRef,
    compress_validity: impl FnOnce(Validity, &mut ExecutionCtx) -> VortexResult<Validity>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let before_nbytes = array.nbytes();
    let _winner_span = trace::winner_compress_span(CONSTANT_SCHEME_ID, before_nbytes).entered();
    let compressed = compress_constant(&array, compress_validity, exec_ctx)?;

    let after_nbytes = compressed.nbytes();
    let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);
    let accepted = after_nbytes < before_nbytes;
    trace::record_winner_compress_result(after_nbytes, None, actual_ratio, accepted);

    Ok(if accepted { compressed } else { array })
}

/// Encodes a nested array whose valid rows are all equal as the winning "scheme", recording the
/// result in the trace.
///
/// Returns `None` if the encoded output is not smaller than `before_nbytes`.
///
/// # Errors
///
/// Returns an error if [`compress_nested_constant`] fails.
pub(crate) fn compress_nested_as_constant(
    array: &ArrayRef,
    before_nbytes: u64,
    compress_row: impl FnOnce(ArrayRef, &mut ExecutionCtx) -> VortexResult<ArrayRef>,
    compress_validity: impl FnOnce(Validity, &mut ExecutionCtx) -> VortexResult<Validity>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let _winner_span = trace::winner_compress_span(CONSTANT_SCHEME_ID, before_nbytes).entered();
    let compressed = compress_nested_constant(array, compress_row, compress_validity, exec_ctx)?;

    let after_nbytes = compressed.nbytes();
    let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);
    let accepted = after_nbytes < before_nbytes;
    trace::record_winner_compress_result(after_nbytes, None, actual_ratio, accepted);

    Ok(accepted.then_some(compressed))
}

/// Encodes a nested array whose valid rows are all equal as a single-run [`RunEnd`] array wrapping
/// one compressed row, wrapped in a [`MaskedArray`] when the array is partially valid, or a null
/// [`ConstantArray`] when all rows are null.
///
/// # Errors
///
/// Returns an error if computing validity, compressing the single row, or building the output
/// fails.
fn compress_nested_constant(
    source: &ArrayRef,
    compress_row: impl FnOnce(ArrayRef, &mut ExecutionCtx) -> VortexResult<ArrayRef>,
    compress_validity: impl FnOnce(Validity, &mut ExecutionCtx) -> VortexResult<Validity>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = source.validity()?;
    let mask = validity.execute_mask(source.len(), ctx)?;

    let Some(first_valid) = mask.first() else {
        return Ok(
            ConstantArray::new(Scalar::null(source.dtype().clone()), source.len()).into_array(),
        );
    };

    let row = compress_row(source.slice(first_valid..first_valid + 1)?, ctx)?;
    let repeated =
        RunEnd::try_new(buffer![source.len() as u64].into_array(), row, ctx)?.into_array();

    if mask.all_true() {
        Ok(repeated)
    } else {
        let validity = compress_validity(validity, ctx)?;
        Ok(MaskedArray::try_new(repeated, validity, ctx)?.into_array())
    }
}

/// Encodes an array whose valid values are all equal.
///
/// Returns a [`ConstantArray`], wrapped in a [`MaskedArray`] with the validity compressed by
/// `compress_validity` when the array has some nulls, or a null [`ConstantArray`] when the array
/// is all-null.
///
/// # Errors
///
/// Returns an error if computing validity or extracting the constant scalar fails.
fn compress_constant(
    source: &ArrayRef,
    compress_validity: impl FnOnce(Validity, &mut ExecutionCtx) -> VortexResult<Validity>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = source.validity()?;
    let mask = validity.execute_mask(source.len(), ctx)?;

    let Some(first_valid) = mask.first() else {
        return Ok(
            ConstantArray::new(Scalar::null(source.dtype().clone()), source.len()).into_array(),
        );
    };

    let scalar = detach_scalar(source.execute_scalar(first_valid, ctx)?);
    let const_arr = ConstantArray::new(scalar, source.len()).into_array();

    if mask.all_true() {
        Ok(const_arr)
    } else {
        let validity = compress_validity(validity, ctx)?;
        Ok(MaskedArray::try_new(const_arr, validity, ctx)?.into_array())
    }
}

/// Copies the string and binary bytes of `scalar` out of the buffers of the array it came from.
///
/// `execute_scalar` returns a zero-copy slice of the source buffer for these types. A constant
/// holding that slice would keep the whole buffer alive, and `nbytes` would not account for it.
fn detach_scalar(scalar: Scalar) -> Scalar {
    let (dtype, value) = scalar.into_parts();

    // SAFETY: `detach_value` copies the bytes of a value but keeps its variant and shape, so the
    // value stays valid for the dtype of the scalar it came from.
    unsafe { Scalar::new_unchecked(dtype, value.map(detach_value)) }
}

/// Copies the string and binary bytes of `value`, including the elements of a fixed-size list or
/// of an extension's storage. Union and variant values are left as they are: `is_constant` does
/// not support those arrays beyond length one.
fn detach_value(value: ScalarValue) -> ScalarValue {
    match value {
        ScalarValue::Utf8(value) => ScalarValue::Utf8(BufferString::from(value.as_str())),
        ScalarValue::Binary(value) => ScalarValue::Binary(ByteBuffer::copy_from(&value)),
        ScalarValue::Tuple(values) => ScalarValue::Tuple(
            values
                .into_iter()
                .map(|value| value.map(detach_value))
                .collect(),
        ),
        value => value,
    }
}

#[cfg(test)]
mod tests;
