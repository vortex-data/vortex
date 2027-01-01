// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared bounds-checking helpers for take indices.

use std::ops::Range;

use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::dtype::IntegerPType;
use crate::dtype::PType;
use crate::dtype::UnsignedPType;

/// Maximum exclusive unsigned value allowed when take indices of `index_ptype` have been
/// bit-reinterpreted to their unsigned counterpart.
///
/// Reinterpreted negative signed indices have their sign bit set (`>= I::MAX + 1`), so capping the
/// unsigned upper bound at `I::MAX + 1` rejects negative indices even when `array_len > I::MAX`.
/// Comparing in `u64` also avoids truncating `u64` indices on 32-bit targets.
#[inline]
pub fn take_index_limit(array_len: usize, index_ptype: PType) -> u64 {
    let limit = array_len as u64;
    if index_ptype.is_signed_int() {
        limit.min(index_ptype.max_value_as_u64() + 1)
    } else {
        limit
    }
}

/// Formats an out-of-bounds take index error, recovering the original signed value when
/// `raw_index` came from a bit-reinterpreted signed index of `index_ptype`.
#[cold]
pub fn out_of_bounds_index_err(raw_index: u64, index_ptype: PType, len: usize) -> VortexError {
    let bytes = raw_index.to_le_bytes();
    let index: i128 = match index_ptype {
        PType::I8 => i8::from_le_bytes([bytes[0]]).into(),
        PType::I16 => i16::from_le_bytes([bytes[0], bytes[1]]).into(),
        PType::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).into(),
        PType::I64 => i64::from_le_bytes(bytes).into(),
        _ => raw_index.into(),
    };
    vortex_err!("index {index} out of bounds from 0 to {len}")
}

/// Returns `true` when every possible value of `index_ptype` is guaranteed to be a valid index
/// into an array of length `len` (i.e. `index_ptype` is unsigned and its maximum value is `< len`).
#[inline]
pub fn all_take_indices_in_bounds(index_ptype: PType, len: usize) -> bool {
    !index_ptype.is_signed_int() && index_ptype.max_value_as_u64() < len as u64
}

/// Computes the maximum element of an unsigned integer slice using native-width SIMD for narrow
/// widths and 4-way unrolled independent accumulators for 64-bit integers.
#[inline]
pub(crate) fn max_unsigned_slice<T: UnsignedPType>(indices: &[T]) -> Option<T> {
    if indices.is_empty() {
        return None;
    }
    if const { size_of::<T>() == 8 } {
        // 64-bit unsigned max has no native vector instruction on ARM64 NEON or x86 AVX2,
        // so unroll into 4 independent accumulators to break the serial dependency chain.
        let (chunks, remainder) = indices.as_chunks::<4>();
        let mut max0 = T::zero();
        let mut max1 = T::zero();
        let mut max2 = T::zero();
        let mut max3 = T::zero();
        for &[v0, v1, v2, v3] in chunks {
            max0 = max0.max(v0);
            max1 = max1.max(v1);
            max2 = max2.max(v2);
            max3 = max3.max(v3);
        }
        let mut max = max0.max(max1).max(max2.max(max3));
        for &val in remainder {
            max = max.max(val);
        }
        Some(max)
    } else {
        indices.iter().copied().max()
    }
}

/// Checks that every valid unsigned (possibly bit-reinterpreted from `index_ptype`) take index is
/// non-negative in `index_ptype` and strictly less than `len`.
///
/// Null positions (where `mask` is false) are ignored and may hold arbitrary payloads.
pub fn validate_unsigned_take_indices<T: UnsignedPType + Into<u64>>(
    indices: &[T],
    index_ptype: PType,
    mask: &Mask,
    len: usize,
) -> VortexResult<()> {
    if all_take_indices_in_bounds(index_ptype, len) {
        return Ok(());
    }
    let limit = take_index_limit(len, index_ptype);
    match mask {
        // A plain native-width maximum vectorizes cleanly, whereas early-exit loops do not.
        Mask::AllTrue(_) => {
            if let Some(max) = max_unsigned_slice(indices) {
                let raw: u64 = max.into();
                if raw >= limit {
                    return Err(out_of_bounds_index_err(raw, index_ptype, len));
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(values) => {
            if limit == 0 {
                if let Some(first) = values.bit_buffer().set_indices().next() {
                    return Err(out_of_bounds_index_err(
                        indices[first].into(),
                        index_ptype,
                        len,
                    ));
                }
                return Ok(());
            }
            // Since `limit > 0`, `T::zero() < limit`, so tracking the native-width max across
            // set indices without an inner early-exit branch detects any out-of-bounds value.
            let mut max = T::zero();
            values.bit_buffer().for_each_set_index(|idx| {
                // SAFETY: `mask.len() == indices.len()`.
                max = max.max(unsafe { *indices.get_unchecked(idx) });
            });
            let raw: u64 = max.into();
            if raw >= limit {
                return Err(out_of_bounds_index_err(raw, index_ptype, len));
            }
        }
    }
    Ok(())
}

/// Checks that every valid take index of integer type `I` is non-negative and strictly less than
/// `len`.
///
/// Null positions (where `mask` is false) are ignored and may hold arbitrary payloads.
pub fn validate_take_indices<I: IntegerPType>(
    indices: &[I],
    mask: &Mask,
    len: usize,
) -> VortexResult<()> {
    if all_take_indices_in_bounds(I::PTYPE, len) {
        return Ok(());
    }
    let ptr = indices.as_ptr();
    let count = indices.len();
    // SAFETY: every `IntegerPType` has the same size and alignment as its unsigned counterpart
    // and every bit pattern is a valid unsigned integer. Reinterpreting lets both signed and
    // unsigned indices validate in a single unsigned `max < take_index_limit` pass.
    match I::PTYPE.to_unsigned() {
        PType::U8 => validate_unsigned_take_indices(
            unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), count) },
            I::PTYPE,
            mask,
            len,
        ),
        PType::U16 => validate_unsigned_take_indices(
            unsafe { std::slice::from_raw_parts(ptr.cast::<u16>(), count) },
            I::PTYPE,
            mask,
            len,
        ),
        PType::U32 => validate_unsigned_take_indices(
            unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), count) },
            I::PTYPE,
            mask,
            len,
        ),
        PType::U64 => validate_unsigned_take_indices(
            unsafe { std::slice::from_raw_parts(ptr.cast::<u64>(), count) },
            I::PTYPE,
            mask,
            len,
        ),
        _ => unreachable!("IntegerPType::to_unsigned always returns U8/U16/U32/U64"),
    }
}

/// Validates a single integer take index against `len` without 32-bit `usize` truncation.
#[inline]
pub fn validate_take_index<I: IntegerPType>(index: I, len: usize) -> VortexResult<usize> {
    match index.to_usize() {
        Some(idx) if idx < len => Ok(idx),
        _ => Err(vortex_err!("index {index} out of bounds from 0 to {len}")),
    }
}

/// Validates a contiguous piece `start..start + length` against `array_len` without overflow or
/// 32-bit truncation.
#[inline]
pub fn try_piece_range(start: u64, length: u64, array_len: usize) -> VortexResult<Range<usize>> {
    if length == 0 {
        return Ok(0..0);
    }
    let end = start
        .checked_add(length)
        .ok_or_else(|| vortex_err!("PiecewiseSequenceArray range overflows u64"))?;
    if end > array_len as u64 {
        return Err(vortex_err!(
            "index {} out of bounds from 0 to {array_len}",
            end - 1
        ));
    }
    let start = usize::try_from(start)?;
    let end = usize::try_from(end)?;
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::DictArray;
    use crate::arrays::FilterArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::ListArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::RunEnd;
    use crate::arrays::VarBinArray;
    use crate::arrays::VarBinViewArray;
    use crate::compute::conformance::take::test_take_out_of_bounds;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::patches::Patches;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn core_arrays_reject_out_of_bounds_and_wrapped_signed_take_indices() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 300usize;

        // Bool (all-true, all-false, and mixed).
        test_take_out_of_bounds(
            &BoolArray::from_iter(vec![true; len]).into_array(),
            &mut ctx,
        );
        test_take_out_of_bounds(
            &BoolArray::from_iter(vec![false; len]).into_array(),
            &mut ctx,
        );
        test_take_out_of_bounds(
            &BoolArray::from_iter((0..len).map(|i| i % 2 == 0)).into_array(),
            &mut ctx,
        );

        // Null.
        test_take_out_of_bounds(&NullArray::new(len).into_array(), &mut ctx);

        // RunEnd (uses unsigned reinterpret).
        let ree = RunEnd::encode(
            PrimitiveArray::from_iter((0..300i32).map(|i| i / 10)).into_array(),
            &mut ctx,
        )?;
        test_take_out_of_bounds(&ree.into_array(), &mut ctx);

        // List (uses unsigned reinterpret).
        let elements = PrimitiveArray::from_iter(0..300i32).into_array();
        let offsets = PrimitiveArray::from_iter(0..=300u32).into_array();
        let list = ListArray::try_new(elements, offsets, Validity::NonNullable, &mut ctx)?;
        test_take_out_of_bounds(&list.into_array(), &mut ctx);

        // VarBin & VarBinView.
        let strings: Vec<Option<String>> = (0..len).map(|i| Some(format!("row-{i}"))).collect();
        let varbin = VarBinArray::from_iter(strings.clone(), DType::Utf8(Nullability::NonNullable));
        test_take_out_of_bounds(&varbin.into_array(), &mut ctx);
        let varbinview = VarBinViewArray::from_iter(strings, DType::Utf8(Nullability::NonNullable));
        test_take_out_of_bounds(&varbinview.into_array(), &mut ctx);

        // FixedSizeList.
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(0..600i32).into_array(),
            2,
            Validity::NonNullable,
            len,
        )?;
        test_take_out_of_bounds(&fsl.into_array(), &mut ctx);

        // Filter.
        let filtered = FilterArray::new(
            PrimitiveArray::from_iter(0..600i32).into_array(),
            Mask::from_iter((0..len * 2).map(|i| i % 2 == 0)),
        );
        test_take_out_of_bounds(&filtered.into_array(), &mut ctx);

        Ok(())
    }

    #[test]
    fn dict_probe_scalar_rejects_negative_code() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            buffer![-1i8, 0].into_array(),
            buffer![10i32, 20].into_array(),
        )?
        .into_array();
        assert!(dict.execute_scalar(0, &mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn patches_take_rejects_out_of_bounds_and_wrapped_signed_indices() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            300,
            0,
            buffer![10u32, 200, 255].into_array(),
            buffer![1i32, 2, 3].into_array(),
            None,
            &mut ctx,
        )?;

        // Small take (take_search) and larger take (take_map) with negative `i8` on len 300.
        let neg_small = buffer![0i8, -1i8].into_array();
        assert!(patches.take(&neg_small, &mut ctx).is_err());

        let neg_large =
            PrimitiveArray::from_iter((0..64).map(|i| if i == 63 { -1i8 } else { 0 })).into_array();
        assert!(patches.take(&neg_large, &mut ctx).is_err());

        // Positive out-of-bounds index.
        let pos_oob = buffer![0u32, 300].into_array();
        assert!(patches.take(&pos_oob, &mut ctx).is_err());

        // Null-slot OOB payload must still succeed.
        let null_oob = PrimitiveArray::new(buffer![10i8, -1i8], Validity::from_iter([true, false]))
            .into_array();
        assert!(patches.take(&null_oob, &mut ctx)?.is_some());

        Ok(())
    }
}
