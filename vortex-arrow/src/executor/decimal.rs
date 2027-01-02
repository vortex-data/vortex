// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decimal export from stored values with the logical precision and scale.
//!
//! Exporting a `Widen` child directly avoids an intermediate widening copy. Narrowing conversions
//! ignore null payloads because those bytes do not constrain the Arrow value width.

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Decimal32Array as ArrowDecimal32Array;
use arrow_array::Decimal64Array as ArrowDecimal64Array;
use arrow_array::Decimal128Array as ArrowDecimal128Array;
use arrow_array::Decimal256Array as ArrowDecimal256Array;
use arrow_buffer::i256;
use arrow_schema::DataType;
use itertools::Itertools;
use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::dtype::BigCast;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::executor::fused_dict::flatten_non_empty_leaves;
use crate::executor::fused_dict::gather_map_unchecked;
use crate::executor::fused_dict::gather_unchecked;
use crate::executor::fused_dict::is_host_all_valid_int_codes;
use crate::executor::fused_dict::is_trivially_all_valid;
use crate::executor::fused_dict::validate_dict_codes;
use crate::null_buffer::to_null_buffer;

pub(super) fn to_arrow_decimal(
    array: ArrayRef,
    data_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let decimal_dtype = *array.dtype().as_decimal_opt().ok_or_else(|| {
        vortex_err!(
            "Cannot convert Vortex array with dtype {} to an Arrow {} array",
            array.dtype(),
            data_type
        )
    })?;

    // Unwrap an already-materialized `Widen` before checking for `Dict`/`Chunked`, so a
    // `Widen(Dict(..))` or `Widen(Chunked(..))` can take the fused path without executing into a
    // flat `DecimalArray` first.
    let unwrapped = match array.as_opt::<Widen>() {
        Some(widen) => widen.values().clone(),
        None => array,
    };
    if (unwrapped.is::<Dict>() || unwrapped.is::<Chunked>())
        && let Some(exported) =
            try_fused_decimal_to_arrow(&unwrapped, decimal_dtype, data_type, ctx)?
    {
        return Ok(exported);
    }

    // A `Widen` holds the same values in a narrower child. Exporting the child copies each value
    // once, into the Arrow width. Executing the `Widen` first would also copy each value into the
    // canonical width of `decimal_dtype`.
    let array = unwrapped.execute_until::<Widen>(ctx)?;
    let values = match array.as_opt::<Widen>() {
        Some(widen) => widen.values().clone(),
        None => array,
    };
    let values = values.execute::<DecimalArray>(ctx)?;

    match data_type {
        DataType::Decimal32(..) => to_arrow_decimal32(values, decimal_dtype, ctx),
        DataType::Decimal64(..) => to_arrow_decimal64(values, decimal_dtype, ctx),
        DataType::Decimal128(..) => to_arrow_decimal128(values, decimal_dtype, ctx),
        DataType::Decimal256(..) => to_arrow_decimal256(values, decimal_dtype, ctx),
        _ => unreachable!("to_arrow_decimal called with non-decimal type"),
    }
}

/// Widens `values` into an output buffer allocated from `ctx.allocator()`.
fn widen_buffer<S: Copy, T>(
    values: &[S],
    ctx: &ExecutionCtx,
    convert: impl Fn(S) -> T,
) -> Buffer<T> {
    let mut out = ctx.allocator().with_capacity::<T>(values.len());
    append_widened(values, &mut out, convert);
    out.freeze()
}

fn append_widened<S: Copy, T>(values: &[S], out: &mut BufferMut<T>, convert: impl Fn(S) -> T) {
    out.reserve(values.len());
    let spare = out.spare_capacity_mut();
    for (dst, &v) in spare.iter_mut().zip(values) {
        dst.write(convert(v));
    }
    // SAFETY: the loop initialized `values.len()` elements in `spare`.
    unsafe { out.set_len(out.len() + values.len()) };
}

enum DecimalLeaf {
    Plain(DecimalArray),
    Dict {
        codes: PrimitiveArray,
        values: DecimalArray,
    },
}

trait FusedDecimalTarget: Copy + 'static {
    fn supports_lossless(src: DecimalType) -> bool;

    fn append_plain(dec: &DecimalArray, out: &mut BufferMut<Self>);

    /// Gathers dictionary entries into `out` without per-element bounds checks.
    ///
    /// # Safety
    /// Every code in `codes` must satisfy `0 <= code < values.len()`.
    unsafe fn append_dict(
        codes: &PrimitiveArray,
        values: &DecimalArray,
        out: &mut BufferMut<Self>,
        ctx: &ExecutionCtx,
    );

    fn finish(buffer: Buffer<Self>, decimal_dtype: DecimalDType) -> VortexResult<ArrowArrayRef>;
}

/// Gathers and widens `entries[code]` into `out` without per-element bounds checks.
///
/// # Safety
/// Every code in `codes` must satisfy `0 <= code < entries.len()`.
unsafe fn append_dict_widened<S: Copy, T: Copy>(
    codes: &PrimitiveArray,
    entries: &[S],
    out: &mut BufferMut<T>,
    ctx: &ExecutionCtx,
    convert: impl Fn(S) -> T,
) {
    if entries.len() < codes.len() {
        let widened = widen_buffer(entries, ctx, convert);
        match_each_integer_ptype!(codes.ptype(), |C| {
            // SAFETY: caller validated every code is in `0..entries.len()`.
            unsafe { gather_unchecked(codes.as_slice::<C>(), widened.as_slice(), out) };
        });
    } else {
        match_each_integer_ptype!(codes.ptype(), |C| {
            // SAFETY: caller validated every code is in `0..entries.len()`.
            unsafe { gather_map_unchecked(codes.as_slice::<C>(), entries, out, &convert) };
        });
    }
}

/// Gathers `entries[code]` into `out` without per-element bounds checks.
///
/// # Safety
/// Every code in `codes` must satisfy `0 <= code < entries.len()`.
unsafe fn append_dict_same<T: Copy>(codes: &PrimitiveArray, entries: &[T], out: &mut BufferMut<T>) {
    match_each_integer_ptype!(codes.ptype(), |C| {
        // SAFETY: caller validated every code is in `0..entries.len()`.
        unsafe { gather_unchecked(codes.as_slice::<C>(), entries, out) };
    });
}

impl FusedDecimalTarget for i32 {
    fn supports_lossless(src: DecimalType) -> bool {
        matches!(src, DecimalType::I8 | DecimalType::I16 | DecimalType::I32)
    }

    fn append_plain(dec: &DecimalArray, out: &mut BufferMut<Self>) {
        match dec.values_type() {
            DecimalType::I8 => append_widened(dec.buffer::<i8>().as_slice(), out, AsPrimitive::as_),
            DecimalType::I16 => {
                append_widened(dec.buffer::<i16>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I32 => out.extend_from_slice(dec.buffer::<i32>().as_slice()),
            _ => unreachable!("supports_lossless checked before append_plain"),
        }
    }

    unsafe fn append_dict(
        codes: &PrimitiveArray,
        values: &DecimalArray,
        out: &mut BufferMut<Self>,
        ctx: &ExecutionCtx,
    ) {
        match values.values_type() {
            DecimalType::I8 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i8>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I16 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i16>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I32 => unsafe {
                append_dict_same(codes, values.buffer::<i32>().as_slice(), out);
            },
            _ => unreachable!("supports_lossless checked before append_dict"),
        }
    }

    fn finish(buffer: Buffer<Self>, decimal_dtype: DecimalDType) -> VortexResult<ArrowArrayRef> {
        Ok(Arc::new(
            ArrowDecimal32Array::new(buffer.into_arrow_scalar_buffer(), None)
                .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
        ))
    }
}

impl FusedDecimalTarget for i64 {
    fn supports_lossless(src: DecimalType) -> bool {
        matches!(
            src,
            DecimalType::I8 | DecimalType::I16 | DecimalType::I32 | DecimalType::I64
        )
    }

    fn append_plain(dec: &DecimalArray, out: &mut BufferMut<Self>) {
        match dec.values_type() {
            DecimalType::I8 => append_widened(dec.buffer::<i8>().as_slice(), out, AsPrimitive::as_),
            DecimalType::I16 => {
                append_widened(dec.buffer::<i16>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I32 => {
                append_widened(dec.buffer::<i32>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I64 => out.extend_from_slice(dec.buffer::<i64>().as_slice()),
            _ => unreachable!("supports_lossless checked before append_plain"),
        }
    }

    unsafe fn append_dict(
        codes: &PrimitiveArray,
        values: &DecimalArray,
        out: &mut BufferMut<Self>,
        ctx: &ExecutionCtx,
    ) {
        match values.values_type() {
            DecimalType::I8 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i8>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I16 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i16>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I32 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i32>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I64 => unsafe {
                append_dict_same(codes, values.buffer::<i64>().as_slice(), out);
            },
            _ => unreachable!("supports_lossless checked before append_dict"),
        }
    }

    fn finish(buffer: Buffer<Self>, decimal_dtype: DecimalDType) -> VortexResult<ArrowArrayRef> {
        Ok(Arc::new(
            ArrowDecimal64Array::new(buffer.into_arrow_scalar_buffer(), None)
                .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
        ))
    }
}

impl FusedDecimalTarget for i128 {
    fn supports_lossless(src: DecimalType) -> bool {
        matches!(
            src,
            DecimalType::I8
                | DecimalType::I16
                | DecimalType::I32
                | DecimalType::I64
                | DecimalType::I128
        )
    }

    fn append_plain(dec: &DecimalArray, out: &mut BufferMut<Self>) {
        match dec.values_type() {
            DecimalType::I8 => append_widened(dec.buffer::<i8>().as_slice(), out, AsPrimitive::as_),
            DecimalType::I16 => {
                append_widened(dec.buffer::<i16>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I32 => {
                append_widened(dec.buffer::<i32>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I64 => {
                append_widened(dec.buffer::<i64>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I128 => out.extend_from_slice(dec.buffer::<i128>().as_slice()),
            _ => unreachable!("supports_lossless checked before append_plain"),
        }
    }

    unsafe fn append_dict(
        codes: &PrimitiveArray,
        values: &DecimalArray,
        out: &mut BufferMut<Self>,
        ctx: &ExecutionCtx,
    ) {
        match values.values_type() {
            DecimalType::I8 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i8>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I16 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i16>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I32 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i32>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I64 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i64>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I128 => unsafe {
                append_dict_same(codes, values.buffer::<i128>().as_slice(), out);
            },
            _ => unreachable!("supports_lossless checked before append_dict"),
        }
    }

    fn finish(buffer: Buffer<Self>, decimal_dtype: DecimalDType) -> VortexResult<ArrowArrayRef> {
        Ok(Arc::new(
            ArrowDecimal128Array::new(buffer.into_arrow_scalar_buffer(), None)
                .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
        ))
    }
}

impl FusedDecimalTarget for i256 {
    fn supports_lossless(_src: DecimalType) -> bool {
        true
    }

    fn append_plain(dec: &DecimalArray, out: &mut BufferMut<Self>) {
        match dec.values_type() {
            DecimalType::I8 => append_widened(dec.buffer::<i8>().as_slice(), out, AsPrimitive::as_),
            DecimalType::I16 => {
                append_widened(dec.buffer::<i16>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I32 => {
                append_widened(dec.buffer::<i32>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I64 => {
                append_widened(dec.buffer::<i64>().as_slice(), out, AsPrimitive::as_)
            }
            DecimalType::I128 => {
                append_widened(dec.buffer::<i128>().as_slice(), out, i256::from_i128)
            }
            DecimalType::I256 => {
                let buf = Buffer::<i256>::from_byte_buffer(dec.buffer_handle().as_host().clone());
                out.extend_from_slice(buf.as_slice());
            }
        }
    }

    unsafe fn append_dict(
        codes: &PrimitiveArray,
        values: &DecimalArray,
        out: &mut BufferMut<Self>,
        ctx: &ExecutionCtx,
    ) {
        match values.values_type() {
            DecimalType::I8 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i8>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I16 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i16>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I32 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i32>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I64 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i64>().as_slice(),
                    out,
                    ctx,
                    AsPrimitive::as_,
                );
            },
            DecimalType::I128 => unsafe {
                append_dict_widened(
                    codes,
                    values.buffer::<i128>().as_slice(),
                    out,
                    ctx,
                    i256::from_i128,
                );
            },
            DecimalType::I256 => {
                let buf =
                    Buffer::<i256>::from_byte_buffer(values.buffer_handle().as_host().clone());
                // SAFETY: caller validated every code is in `0..values.len()`.
                unsafe { append_dict_same(codes, buf.as_slice(), out) };
            }
        }
    }

    fn finish(buffer: Buffer<Self>, decimal_dtype: DecimalDType) -> VortexResult<ArrowArrayRef> {
        Ok(Arc::new(
            ArrowDecimal256Array::new(buffer.into_arrow_scalar_buffer(), None)
                .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
        ))
    }
}

fn try_fused_decimal_to_arrow(
    array: &ArrayRef,
    decimal_dtype: DecimalDType,
    data_type: &DataType,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    match data_type {
        DataType::Decimal32(..) => try_fused_decimal_typed::<i32>(array, decimal_dtype, ctx),
        DataType::Decimal64(..) => try_fused_decimal_typed::<i64>(array, decimal_dtype, ctx),
        DataType::Decimal128(..) => try_fused_decimal_typed::<i128>(array, decimal_dtype, ctx),
        DataType::Decimal256(..) => try_fused_decimal_typed::<i256>(array, decimal_dtype, ctx),
        _ => unreachable!("to_arrow_decimal called with non-decimal type"),
    }
}

fn try_fused_decimal_typed<T: FusedDecimalTarget>(
    array: &ArrayRef,
    decimal_dtype: DecimalDType,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    let leaves = flatten_non_empty_leaves(array);
    let mut parsed = Vec::with_capacity(leaves.len());

    for leaf in leaves {
        let leaf = match leaf.as_opt::<Widen>() {
            Some(widen) => widen.values().clone(),
            None => leaf,
        };
        if let Some(dec) = leaf.as_opt::<Decimal>() {
            if !T::supports_lossless(dec.values_type())
                || !dec.buffer_handle().is_on_host()
                || !is_trivially_all_valid(dec.array())?
            {
                return Ok(None);
            }
            parsed.push(DecimalLeaf::Plain(dec.into_owned()));
        } else if let Some(dict) = leaf.as_opt::<Dict>() {
            let Some(codes) = dict.codes().as_opt::<Primitive>() else {
                return Ok(None);
            };
            let values_arr = match dict.values().as_opt::<Widen>() {
                Some(widen) => widen.values().clone(),
                None => dict.values().clone(),
            };
            let Some(values) = values_arr.as_opt::<Decimal>() else {
                return Ok(None);
            };
            if !is_host_all_valid_int_codes(codes)?
                || !T::supports_lossless(values.values_type())
                || !values.buffer_handle().is_on_host()
                || !is_trivially_all_valid(values.array())?
            {
                return Ok(None);
            }
            parsed.push(DecimalLeaf::Dict {
                codes: codes.into_owned(),
                values: values.into_owned(),
            });
        } else {
            return Ok(None);
        }
    }

    let mut out = ctx.allocator().with_capacity::<T>(array.len());
    for leaf in parsed {
        match leaf {
            DecimalLeaf::Plain(dec) => T::append_plain(&dec, &mut out),
            DecimalLeaf::Dict { codes, values } => {
                validate_dict_codes(&codes, values.len())?;
                // SAFETY: `validate_dict_codes` verified every code is in `0..values.len()`.
                unsafe { T::append_dict(&codes, &values, &mut out, ctx) };
            }
        }
    }

    T::finish(out.freeze(), decimal_dtype).map(Some)
}

/// Exports `values` as an Arrow `Decimal32` with the precision and scale of `decimal_dtype`.
///
/// `values` can be the narrower child of a [`Widen`], whose own decimal dtype has a smaller
/// precision. The Arrow precision and scale therefore come from `decimal_dtype`, never from
/// `values`.
fn to_arrow_decimal32(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i32> = match values.values_type() {
        DecimalType::I8 => widen_buffer(values.buffer::<i8>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I16 => widen_buffer(values.buffer::<i16>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I32 => values.buffer::<i32>(),
        DecimalType::I64 => narrow_values::<i64, i32>(values.buffer::<i64>(), &validity)?,
        DecimalType::I128 => narrow_values::<i128, i32>(values.buffer::<i128>(), &validity)?,
        DecimalType::I256 => narrow_values::<vortex_array::dtype::i256, i32>(
            values.buffer::<vortex_array::dtype::i256>(),
            &validity,
        )?,
    };

    Ok(Arc::new(
        ArrowDecimal32Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal64`.
fn to_arrow_decimal64(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i64> = match values.values_type() {
        DecimalType::I8 => widen_buffer(values.buffer::<i8>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I16 => widen_buffer(values.buffer::<i16>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I32 => widen_buffer(values.buffer::<i32>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I64 => values.buffer::<i64>(),
        DecimalType::I128 => narrow_values::<i128, i64>(values.buffer::<i128>(), &validity)?,
        DecimalType::I256 => narrow_values::<vortex_array::dtype::i256, i64>(
            values.buffer::<vortex_array::dtype::i256>(),
            &validity,
        )?,
    };

    Ok(Arc::new(
        ArrowDecimal64Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal128`.
fn to_arrow_decimal128(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i128> = match values.values_type() {
        DecimalType::I8 => widen_buffer(values.buffer::<i8>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I16 => widen_buffer(values.buffer::<i16>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I32 => widen_buffer(values.buffer::<i32>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I64 => widen_buffer(values.buffer::<i64>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I128 => values.buffer::<i128>(),
        DecimalType::I256 => narrow_values::<vortex_array::dtype::i256, i128>(
            values.buffer::<vortex_array::dtype::i256>(),
            &validity,
        )?,
    };

    Ok(Arc::new(
        ArrowDecimal128Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal256`.
fn to_arrow_decimal256(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i256> = match values.values_type() {
        DecimalType::I8 => widen_buffer(values.buffer::<i8>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I16 => widen_buffer(values.buffer::<i16>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I32 => widen_buffer(values.buffer::<i32>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I64 => widen_buffer(values.buffer::<i64>().as_slice(), ctx, AsPrimitive::as_),
        DecimalType::I128 => widen_buffer(values.buffer::<i128>().as_slice(), ctx, i256::from_i128),
        DecimalType::I256 => {
            Buffer::<i256>::from_byte_buffer(values.buffer_handle().clone().into_host_sync())
        }
    };

    Ok(Arc::new(
        ArrowDecimal256Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Narrows the decimal `values` to `T`, and writes zero into every null row.
///
/// Every valid value **must** fit in `T`, or this returns an error. A null row can hold any value,
/// including one that does not fit in `T`, so this never converts it. The zeroed null rows match
/// [`copy_to_canonical_width`], but unlike it, this checks only that each valid value fits in `T`,
/// not that it fits the precision.
///
/// [`copy_to_canonical_width`]: vortex_array::arrays::decimal::copy_to_canonical_width
fn narrow_values<S: NativeDecimalType, T: NativeDecimalType>(
    values: Buffer<S>,
    validity: &Mask,
) -> VortexResult<Buffer<T>> {
    let narrow = |value: S| {
        <T as BigCast>::from(value).ok_or_else(|| {
            vortex_err!(
                "every valid {} value must fit in {} to narrow, got {value}",
                S::DECIMAL_TYPE,
                T::DECIMAL_TYPE,
            )
        })
    };

    match validity.bit_buffer() {
        AllOr::All => values
            .into_iter()
            .map(narrow)
            .process_results(|iter| Buffer::from_trusted_len_iter(iter)),
        AllOr::None => Ok(Buffer::zeroed(values.len())),
        AllOr::Some(is_valid) => values
            .into_iter()
            .zip(is_valid.iter())
            .map(|(value, is_valid)| {
                if is_valid {
                    narrow(value)
                } else {
                    Ok(T::default())
                }
            })
            .process_results(|iter| Buffer::from_trusted_len_iter(iter)),
    }
}

#[cfg(test)]
mod tests {
    //! Decimal export equivalence and width checks for canonical arrays and `Widen` children.

    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array;
    use arrow_array::Decimal128Array;
    use arrow_array::Decimal256Array;
    use arrow_array::StructArray as ArrowStructArray;
    use arrow_buffer::i256;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::WidenArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::DecimalType;
    use vortex_array::dtype::NativeDecimalType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::narrow_values;
    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Checks the concrete Arrow array type and compares its dtype, values, and nulls.
    #[track_caller]
    fn assert_arrow_eq<T: Array + 'static>(actual: &arrow_array::ArrayRef, expected: T) {
        assert!(actual.as_any().is::<T>());
        let expected: arrow_array::ArrayRef = Arc::new(expected);
        assert_eq!(actual, &expected);
    }

    /// Presents `values` as a `Widen` with the logical `precision`, and the scale and nullability
    /// of `values`.
    fn widen(values: DecimalArray, precision: u8) -> VortexResult<ArrayRef> {
        let decimal_dtype = DecimalDType::new(precision, values.decimal_dtype().scale());
        let dtype = DType::Decimal(decimal_dtype, values.dtype().nullability());

        Ok(WidenArray::try_new(values.into_array(), dtype)?.into_array())
    }

    /// A child at the largest precision that `T` holds, with the smallest and largest values of
    /// that precision in its valid rows.
    ///
    /// A nullable child holds `garbage` in its null rows. Arrow equality ignores null rows, so the
    /// export must match the canonical export whatever the null rows hold.
    fn widen_child<T: NativeDecimalType>(garbage: T, nullable: bool) -> DecimalArray {
        let decimal_dtype = DecimalDType::new(T::MAX_PRECISION, 1);
        let min = T::MIN_BY_PRECISION[usize::from(T::MAX_PRECISION)];
        let max = T::MAX_BY_PRECISION[usize::from(T::MAX_PRECISION)];

        if nullable {
            DecimalArray::new(
                Buffer::from_iter([min, garbage, max, min, garbage]),
                decimal_dtype,
                Validity::from_iter([true, false, true, true, false]),
                &mut SESSION.create_execution_ctx(),
            )
        } else {
            DecimalArray::new(
                Buffer::from_iter([min, max, max, min, max]),
                decimal_dtype,
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
        }
    }

    #[test]
    fn decimal_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal_vortex = DecimalArray::new(
            buffer![1i128, 2i128, 3i128, 4i128, 5i128],
            DecimalDType::new(19, 2),
            Validity::NonNullable,
            &mut ctx,
        );
        let arrow = decimal_vortex.into_array().execute_arrow(
            Some(&Field::new("", DataType::Decimal128(19, 2), false)),
            &mut ctx,
        )?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![1, 2, 3, 4, 5]).with_precision_and_scale(19, 2)?,
        );

        Ok(())
    }

    #[rstest]
    #[case::decimal32(DataType::Decimal32, 9)]
    #[case::decimal64(DataType::Decimal64, 18)]
    #[case::decimal128(DataType::Decimal128, 38)]
    #[case::decimal256(DataType::Decimal256, 76)]
    fn test_to_arrow_decimal(
        #[case] arrow_type: fn(u8, i8) -> DataType,
        #[case] max_precision: u8,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = [-12, 0, 11];
        let reference = Decimal256Array::from_iter_values(values.map(i256::from_i128))
            .with_precision_and_scale(76, 1)?;

        for (precision, values_type) in [
            (2, DecimalType::I8),
            (4, DecimalType::I16),
            (9, DecimalType::I32),
            (18, DecimalType::I64),
            (38, DecimalType::I128),
            (76, DecimalType::I256),
        ] {
            if precision > max_precision {
                break;
            }

            let decimal = DecimalArray::from_iter(values, DecimalDType::new(precision, 1));
            assert_eq!(decimal.values_type(), values_type);

            let field = Field::new("", arrow_type(precision, 1), false);
            let actual = decimal.execute_arrow(Some(&field), &mut ctx)?;
            let expected = arrow_cast::cast(&reference, field.data_type())?;
            assert_eq!(&actual, &expected, "exporting {values_type} to {field}");
        }

        Ok(())
    }

    #[rstest]
    #[case::i8_p4_decimal32(i8::MAX, 4, DataType::Decimal32(4, 1))]
    #[case::i8_p4_decimal64(i8::MAX, 4, DataType::Decimal64(4, 1))]
    #[case::i8_p4_decimal128(i8::MAX, 4, DataType::Decimal128(4, 1))]
    #[case::i8_p4_decimal256(i8::MAX, 4, DataType::Decimal256(4, 1))]
    #[case::i32_p18_decimal64(i32::MAX, 18, DataType::Decimal64(18, 1))]
    #[case::i32_p18_decimal128(i32::MAX, 18, DataType::Decimal128(18, 1))]
    #[case::i32_p18_decimal256(i32::MAX, 18, DataType::Decimal256(18, 1))]
    #[case::i64_p38_decimal128(i64::MAX, 38, DataType::Decimal128(38, 1))]
    #[case::i64_p38_decimal256(i64::MAX, 38, DataType::Decimal256(38, 1))]
    #[case::i128_p76_decimal256(i128::MAX, 76, DataType::Decimal256(76, 1))]
    fn test_widen_to_arrow_matches_canonical<T: NativeDecimalType>(
        #[case] garbage: T,
        #[case] precision: u8,
        #[case] data_type: DataType,
        #[values(false, true)] nullable: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = widen(widen_child(garbage, nullable), precision)?;
        let canonical = array
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();

        let field = Field::new("", data_type.clone(), nullable);
        let actual = array.execute_arrow(Some(&field), &mut ctx)?;
        let expected = canonical.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(actual.data_type(), &data_type);
        assert_eq!(&actual, &expected);

        Ok(())
    }

    #[test]
    fn test_widen_to_arrow_uses_logical_precision() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![-99i8, 0, 99],
            DecimalDType::new(2, 1),
            Validity::NonNullable,
            &mut ctx,
        );

        let arrow = widen(values, 4)?.execute_arrow(None, &mut ctx)?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![-99, 0, 99]).with_precision_and_scale(4, 1)?,
        );

        Ok(())
    }

    #[test]
    fn test_sliced_widen_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![10i32, i32::MAX, 30, 40, 50],
            DecimalDType::new(9, 2),
            Validity::from_iter([true, false, true, true, true]),
            &mut ctx,
        );

        let sliced = widen(values, 18)?.slice(1..4)?;
        let field = Field::new("", DataType::Decimal128(18, 2), true);
        let arrow = sliced.execute_arrow(Some(&field), &mut ctx)?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![None, Some(30), Some(40)])
                .with_precision_and_scale(18, 2)?,
        );

        Ok(())
    }

    #[test]
    fn test_struct_with_widen_field_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![1i32, 2, 3],
            DecimalDType::new(9, 2),
            Validity::NonNullable,
            &mut ctx,
        );
        let array = StructArray::from_fields(&[("price", widen(values, 18)?)])?.into_array();

        let arrow = array.execute_arrow(None, &mut ctx)?;
        let arrow = arrow
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .vortex_expect("the requested Arrow type fixes the concrete array type");
        assert_arrow_eq(
            arrow.column(0),
            Decimal128Array::from(vec![1, 2, 3]).with_precision_and_scale(18, 2)?,
        );

        Ok(())
    }

    #[rstest]
    #[case::partially_null(Mask::from_iter([true, false]), [1, 0])]
    #[case::all_null(Mask::new_false(2), [0, 0])]
    fn test_narrow_values_skips_null_rows(
        #[case] validity: Mask,
        #[case] expected: [i64; 2],
    ) -> VortexResult<()> {
        let values = narrow_values::<i128, i64>(buffer![1i128, i128::MAX], &validity)?;
        assert_eq!(values.as_slice(), &expected);

        Ok(())
    }

    #[rstest]
    #[case::all_valid(Validity::NonNullable)]
    #[case::partially_valid(Validity::from_iter([true, false]))]
    fn test_to_arrow_rejects_valid_value_that_does_not_fit(
        #[case] validity: Validity,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![i128::from(i64::MAX) + 1, 0],
            DecimalDType::new(19, 2),
            validity,
            &mut ctx,
        );
        let field = Field::new("", DataType::Decimal64(18, 2), values.dtype().is_nullable());

        let err = values
            .into_array()
            .execute_arrow(Some(&field), &mut ctx)
            .expect_err("a valid value outside the target width must fail");
        assert!(
            err.to_string()
                .contains("every valid i128 value must fit in i64 to narrow")
        );

        Ok(())
    }
}
