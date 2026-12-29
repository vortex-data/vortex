// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`BitSplit`](crate::BitSplit)'s op for a [`BlockProgram`](vortex_array::block::BlockProgram):
//! combines each block of `first_part` with the matching rows of `remaining_parts` and rotates
//! right into the target primitive type.

use std::marker::PhantomData;
use std::mem::MaybeUninit;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::arrays::Primitive;
use vortex_array::block::Block;
use vortex_array::block::BlockOp;
use vortex_array::block::BlockValidity;
use vortex_array::block::BlockValue;
use vortex_array::block::Values;
use vortex_array::block::Written;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::BitSplitLayout;
use crate::layout::low_bit_mask_u64;
use crate::layout::ptype_bit_width;
use crate::split::BitSplittable;
use crate::split::BitWord;
use crate::split::extract_scalar_part;
use crate::split::part_pvalue;

/// Builds a [`BlockOp`] streaming `first_part` (slot 0) once every remaining part is columnar
/// (`Primitive` or `Constant`).
///
/// Returns `Ok(None)` when any remaining part is not columnar or holds an out-of-range constant
/// value (so level-wise execution applies full validity-aware validation).
pub(crate) fn first_part_block_op<'a>(
    dtype: &DType,
    first_dtype: &DType,
    layout: &BitSplitLayout,
    remaining: impl ExactSizeIterator<Item = &'a ArrayRef>,
) -> VortexResult<Option<Box<dyn BlockOp>>> {
    let DType::Primitive(out_ptype, _) = dtype else {
        return Ok(None);
    };
    let DType::Primitive(first_ptype, _) = first_dtype else {
        return Ok(None);
    };
    if !first_ptype.is_unsigned_int() {
        return Ok(None);
    }

    let widths = layout.part_bit_widths();
    let shifts = layout.shifts();
    let rot = u32::from(layout.rotate_left());

    let mut parsed = Vec::with_capacity(remaining.len());
    for (idx, part) in remaining.enumerate() {
        let part_idx = idx + 1;
        let width = widths[part_idx];
        let shift = shifts[part_idx];
        let Some(column) = RemainingColumn::from_array(part, part_idx, width, shift) else {
            return Ok(None);
        };
        parsed.push(column);
    }

    let op = match_each_native_ptype!(*out_ptype, |T| {
        match_each_unsigned_integer_ptype!(*first_ptype, |H| {
            build_typed_op::<T, H>(widths[0], shifts[0], rot, parsed)
        })
    });
    Ok(Some(op))
}

fn build_typed_op<T, H>(
    first_width: u8,
    first_shift: u8,
    rot: u32,
    mut remaining: Vec<RemainingColumn>,
) -> Box<dyn BlockOp>
where
    T: BitSplittable + BlockValue,
    H: BitWord + NativePType + BlockValue,
{
    if remaining.len() == 1
        && let Some(only) = remaining.pop()
    {
        return match only {
            RemainingColumn::Constant { shifted_bits } => Box::new(CombineTwoConst::<T, H> {
                first_width,
                first_shift,
                lo_bits: shifted_bits,
                rot,
                _types: PhantomData,
            }),
            RemainingColumn::Values {
                buffer,
                width: lo_width,
                ..
            } => match buffer {
                UnsignedBuffer::U8(lo) => Box::new(CombineTwoSlices::<T, H, u8> {
                    first_width,
                    first_shift,
                    lo_width,
                    lo,
                    rot,
                    _types: PhantomData,
                }),
                UnsignedBuffer::U16(lo) => Box::new(CombineTwoSlices::<T, H, u16> {
                    first_width,
                    first_shift,
                    lo_width,
                    lo,
                    rot,
                    _types: PhantomData,
                }),
                UnsignedBuffer::U32(lo) => Box::new(CombineTwoSlices::<T, H, u32> {
                    first_width,
                    first_shift,
                    lo_width,
                    lo,
                    rot,
                    _types: PhantomData,
                }),
                UnsignedBuffer::U64(lo) => Box::new(CombineTwoSlices::<T, H, u64> {
                    first_width,
                    first_shift,
                    lo_width,
                    lo,
                    rot,
                    _types: PhantomData,
                }),
            },
        };
    }

    Box::new(CombineMany::<T, H> {
        first_width,
        first_shift,
        rot,
        remaining,
        _types: PhantomData,
    })
}

enum UnsignedBuffer {
    U8(Buffer<u8>),
    U16(Buffer<u16>),
    U32(Buffer<u32>),
    U64(Buffer<u64>),
}

impl UnsignedBuffer {
    fn from_primitive(prim: ArrayView<'_, Primitive>) -> Option<Self> {
        Some(match prim.ptype() {
            PType::U8 => Self::U8(prim.to_buffer::<u8>()),
            PType::U16 => Self::U16(prim.to_buffer::<u16>()),
            PType::U32 => Self::U32(prim.to_buffer::<u32>()),
            PType::U64 => Self::U64(prim.to_buffer::<u64>()),
            _ => return None,
        })
    }

    #[inline]
    fn get_u64(&self, idx: usize) -> u64 {
        match self {
            Self::U8(b) => u64::from(b[idx]),
            Self::U16(b) => u64::from(b[idx]),
            Self::U32(b) => u64::from(b[idx]),
            Self::U64(b) => b[idx],
        }
    }

    #[inline]
    fn full_bit_width(&self) -> u8 {
        match self {
            Self::U8(_) => 8,
            Self::U16(_) => 16,
            Self::U32(_) => 32,
            Self::U64(_) => 64,
        }
    }
}

enum RemainingColumn {
    Constant {
        shifted_bits: u64,
    },
    Values {
        part_idx: usize,
        width: u8,
        shift: u8,
        buffer: UnsignedBuffer,
    },
}

impl RemainingColumn {
    fn from_array(part: &ArrayRef, part_idx: usize, width: u8, shift: u8) -> Option<Self> {
        if let Some(constant) = part.as_constant() {
            let bits = extract_scalar_part(part_pvalue(constant), part_idx, width).ok()?;
            return Some(Self::Constant {
                shifted_bits: bits << shift,
            });
        }
        let prim = part.as_opt::<Primitive>()?;
        let buffer = UnsignedBuffer::from_primitive(prim)?;
        Some(Self::Values {
            part_idx,
            width,
            shift,
            buffer,
        })
    }
}

#[inline]
fn validate_slice_range<P: BitWord + NativePType>(
    slice: &[P],
    width: u8,
    part_idx: usize,
    validity: &BlockValidity<'_>,
) -> VortexResult<()> {
    if width == ptype_bit_width(P::PTYPE) {
        return Ok(());
    }
    let mut overflow = 0u64;
    for (idx, &v) in slice.iter().enumerate() {
        if validity.is_valid(idx) {
            overflow |= v.to_bits_u64();
        }
    }
    vortex_ensure!(
        overflow >> width == 0,
        "bit_split part {part_idx} contains a value exceeding its {width}-bit width"
    );
    Ok(())
}

/// Fused 2-part op when the lower part is constant.
struct CombineTwoConst<T, H> {
    first_width: u8,
    first_shift: u8,
    lo_bits: u64,
    rot: u32,
    _types: PhantomData<fn(H) -> T>,
}

impl<T, H> BlockOp for CombineTwoConst<T, H>
where
    T: BitSplittable + BlockValue,
    H: BitWord + NativePType + BlockValue,
{
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let first_mask = low_bit_mask_u64(self.first_width);
        let first_shift = self.first_shift;
        let lo = T::Word::from_bits_u64(self.lo_bits);
        let rot = self.rot;

        if self.first_width == ptype_bit_width(H::PTYPE) {
            return Ok(block.map(move |h: H| {
                let hi = T::Word::from_bits_u64(h.to_bits_u64()).shl_bits(first_shift);
                T::from_word(hi.bit_or(lo).rotate_right(rot))
            }));
        }

        let Values::Copy { input, out } = block.values else {
            vortex_bail!("BitSplit requires separate input/output buffers when validating widths");
        };
        let hi_slice = input.as_slice::<H>();
        validate_slice_range(hi_slice, self.first_width, 0, &block.validity)?;

        // SAFETY: the loop initializes every element of `values`.
        let written = unsafe {
            out.fill_with(|values: &mut [MaybeUninit<T>]| {
                for (dst, &h) in values.iter_mut().zip(hi_slice) {
                    let hi =
                        T::Word::from_bits_u64(h.to_bits_u64() & first_mask).shl_bits(first_shift);
                    dst.write(T::from_word(hi.bit_or(lo).rotate_right(rot)));
                }
            })
        };
        Ok(written)
    }

    fn supports_in_place(&self) -> bool {
        self.first_width == ptype_bit_width(H::PTYPE)
    }
}

/// Fused 2-part op combining streamed `first_part` blocks with canonical `lo` values.
struct CombineTwoSlices<T, H, L> {
    first_width: u8,
    first_shift: u8,
    lo_width: u8,
    lo: Buffer<L>,
    rot: u32,
    _types: PhantomData<fn(H) -> T>,
}

impl<T, H, L> BlockOp for CombineTwoSlices<T, H, L>
where
    T: BitSplittable + BlockValue,
    H: BitWord + NativePType + BlockValue,
    L: BitWord + NativePType,
{
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let start = block.start();
        let Values::Copy { input, out } = block.values else {
            vortex_bail!("BitSplit combines parts into a block of its own");
        };
        let hi_slice = input.as_slice::<H>();
        let lo_slice = &self.lo[start..start + hi_slice.len()];

        validate_slice_range(hi_slice, self.first_width, 0, &block.validity)?;
        validate_slice_range(lo_slice, self.lo_width, 1, &block.validity)?;

        let first_mask = low_bit_mask_u64(self.first_width);
        let lo_mask = low_bit_mask_u64(self.lo_width);
        let first_shift = self.first_shift;
        let rot = self.rot;

        // SAFETY: the loop initializes every element of `values`.
        let written = unsafe {
            out.fill_with(|values: &mut [MaybeUninit<T>]| {
                for ((dst, &h), &l) in values.iter_mut().zip(hi_slice).zip(lo_slice) {
                    let hi =
                        T::Word::from_bits_u64(h.to_bits_u64() & first_mask).shl_bits(first_shift);
                    let lo = T::Word::from_bits_u64(l.to_bits_u64() & lo_mask);
                    dst.write(T::from_word(hi.bit_or(lo).rotate_right(rot)));
                }
            })
        };
        Ok(written)
    }

    fn supports_in_place(&self) -> bool {
        false
    }
}

/// Fused N-part (`N >= 3`) op combining streamed `first_part` blocks with remaining columnar parts.
struct CombineMany<T, H> {
    first_width: u8,
    first_shift: u8,
    rot: u32,
    remaining: Vec<RemainingColumn>,
    _types: PhantomData<fn(H) -> T>,
}

impl<T, H> BlockOp for CombineMany<T, H>
where
    T: BitSplittable + BlockValue,
    H: BitWord + NativePType + BlockValue,
{
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let start = block.start();
        let Values::Copy { input, out } = block.values else {
            vortex_bail!("BitSplit combines parts into a block of its own");
        };
        let hi_slice = input.as_slice::<H>();
        let len = hi_slice.len();

        validate_slice_range(hi_slice, self.first_width, 0, &block.validity)?;
        for col in &self.remaining {
            if let RemainingColumn::Values {
                part_idx,
                width,
                buffer,
                ..
            } = col
                && *width < buffer.full_bit_width()
            {
                let mut overflow = 0u64;
                for row in 0..len {
                    if block.validity.is_valid(row) {
                        overflow |= buffer.get_u64(start + row);
                    }
                }
                vortex_ensure!(
                    overflow >> *width == 0,
                    "bit_split part {part_idx} contains a value exceeding its {width}-bit width"
                );
            }
        }

        let first_mask = low_bit_mask_u64(self.first_width);
        let first_shift = self.first_shift;
        let rot = self.rot;
        let remaining = &self.remaining;

        // SAFETY: the loop initializes every element of `values`.
        let written = unsafe {
            out.fill_with(|values: &mut [MaybeUninit<T>]| {
                for (row, (dst, &h)) in values.iter_mut().zip(hi_slice).enumerate() {
                    let mut word =
                        T::Word::from_bits_u64(h.to_bits_u64() & first_mask).shl_bits(first_shift);
                    for col in remaining {
                        match col {
                            RemainingColumn::Constant { shifted_bits } => {
                                word = word.bit_or(T::Word::from_bits_u64(*shifted_bits));
                            }
                            RemainingColumn::Values {
                                width,
                                shift,
                                buffer,
                                ..
                            } => {
                                let part = buffer.get_u64(start + row) & low_bit_mask_u64(*width);
                                word = word.bit_or(T::Word::from_bits_u64(part).shl_bits(*shift));
                            }
                        }
                    }
                    dst.write(T::from_word(word.rotate_right(rot)));
                }
            })
        };
        Ok(written)
    }

    fn supports_in_place(&self) -> bool {
        false
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_array::test_harness::fusion::fusion_trace;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_fastlanes::FoR;
    use vortex_fastlanes::bitpack_compress::bitpack_encode;
    use vortex_session::VortexSession;

    use crate::BitSplit;
    use crate::BitSplitArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        crate::initialize(&session);
        session
    });

    const LEN: usize = 4096;

    #[test]
    fn bit_split_over_bitpacked_fuses() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let baseline = PrimitiveArray::from_iter((0..LEN).map(|i| {
            let exp = ((i % 7) as u32 + 120) << 23;
            let mant = (i as u32).wrapping_mul(2_654_435_761) & 0x007F_FFFF;
            let sign = u32::from(i % 3 == 0) << 31;
            f32::from_bits(sign | exp | mant)
        }));
        let split = BitSplit::split_float_exponent(&baseline, &mut ctx)?;
        let exp = split
            .first_part()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let exp_for = FoR::encode(exp, &mut ctx)?.into_array();

        let fused = BitSplit::try_new(
            baseline.dtype().clone(),
            1,
            [8, 24],
            vec![exp_for, split.remaining_parts()[0].clone()],
        )?
        .into_array();

        let trace = fusion_trace(fused.clone(), &SESSION)?;
        assert!(
            trace.contains("fuse extend parent=vortex.bit_split"),
            "expected BitSplit to fuse over FoR(BitPacked): {trace}"
        );
        assert_arrays_eq!(fused, baseline, &mut ctx);
        Ok(())
    }

    #[test]
    fn bit_split_with_constant_lower_part_fuses() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let hi_vals = PrimitiveArray::from_iter((0..LEN).map(|i| (i % 13) as u8));
        let hi_bp = bitpack_encode(&hi_vals, 4, None, &mut ctx)?.into_array();
        let lo_const = ConstantArray::new(Scalar::primitive(0xA5u8, Nullability::NonNullable), LEN)
            .into_array();

        let fused = BitSplit::try_new(
            DType::Primitive(PType::U16, Nullability::NonNullable),
            0,
            [8, 8],
            vec![hi_bp, lo_const],
        )?
        .into_array();

        let trace = fusion_trace(fused.clone(), &SESSION)?;
        assert!(
            trace.contains("fuse start array=fastlanes.bitpacked")
                && trace.contains("fuse extend parent=vortex.bit_split"),
            "expected BitSplit with constant lower part to fuse: {trace}"
        );

        let expected = PrimitiveArray::from_iter((0..LEN).map(|i| (((i % 13) as u16) << 8) | 0xA5));
        assert_arrays_eq!(fused, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn patched_bit_split_fuses_end_to_end() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let base_vals: Vec<u16> = (0..LEN)
            .map(|i| ((((i % 15) as u16) << 8) | ((i * 37) as u8 as u16)).rotate_right(1))
            .collect();
        let baseline_prim = PrimitiveArray::from_iter(base_vals.clone());
        let split = BitSplit::split(&baseline_prim, 1, [8, 8], &mut ctx)?;
        let exp = split
            .first_part()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let exp_bp = bitpack_encode(&exp, 4, None, &mut ctx)?.into_array();
        let inner = BitSplit::try_new(
            baseline_prim.dtype().clone(),
            1,
            [8, 8],
            vec![exp_bp, split.remaining_parts()[0].clone()],
        )?
        .into_array();

        let patch_positions = vec![7u64, 513, 1024, 2049, 4095];
        let patch_values = vec![0xFFFFu16, 0x1234, 0xBEEF, 0x0001, 0x8000];
        let mut expected = base_vals;
        for (&pos, &val) in patch_positions.iter().zip(&patch_values) {
            expected[usize::try_from(pos)?] = val;
        }
        let patches = Patches::new(
            LEN,
            0,
            PrimitiveArray::from_iter(patch_positions).into_array(),
            PrimitiveArray::from_iter(patch_values).into_array(),
            None,
            &mut ctx,
        )?;
        let patched = Patched::from_array_and_patches(inner, &patches, &mut ctx)?.into_array();

        let trace = fusion_trace(patched.clone(), &SESSION)?;
        assert!(
            trace.contains("fuse extend parent=vortex.bit_split")
                && trace.contains("fuse extend parent=vortex.patches"),
            "expected Patched(BitSplit(BitPacked, Primitive)) to fuse end-to-end: {trace}"
        );
        assert_arrays_eq!(patched, PrimitiveArray::from_iter(expected), &mut ctx);
        Ok(())
    }

    #[test]
    fn sliced_bit_split_fuses() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let baseline = PrimitiveArray::from_iter((0..LEN).map(|i| {
            let hi = (i % 16) as u16;
            let lo = (i * 19) as u8 as u16;
            (hi << 8) | lo
        }));
        let split = BitSplit::split(&baseline, 0, [8, 8], &mut ctx)?;
        let hi = split
            .first_part()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let hi_bp = bitpack_encode(&hi, 4, None, &mut ctx)?.into_array();
        let array = BitSplit::try_new(
            baseline.dtype().clone(),
            0,
            [8, 8],
            vec![hi_bp, split.remaining_parts()[0].clone()],
        )?
        .into_array();

        let rows = 517..2900;
        let sliced = array.slice(rows.clone())?;
        let trace = fusion_trace(sliced.clone(), &SESSION)?;
        assert!(
            trace.contains("fuse extend parent=vortex.bit_split"),
            "{trace}"
        );
        assert_arrays_eq!(sliced, baseline.into_array().slice(rows)?, &mut ctx);
        Ok(())
    }

    #[test]
    fn fused_out_of_range_errors_on_valid_row_and_ignores_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bad_idx = 1500usize;
        // Widths [4, 12] on u16: part 0 must be < 16.
        let hi_valid_err = PrimitiveArray::from_iter((0..LEN).map(|i| {
            if i == bad_idx {
                31u8 // exceeds 4-bit width
            } else {
                (i % 16) as u8
            }
        }));
        let hi_bp = bitpack_encode(&hi_valid_err, 5, None, &mut ctx)?.into_array();
        let lo = PrimitiveArray::from_iter((0..LEN).map(|i| (i % 4096) as u16)).into_array();

        let bad_array = BitSplit::try_new(
            DType::Primitive(PType::U16, Nullability::NonNullable),
            0,
            [4, 12],
            vec![hi_bp, lo.clone()],
        )?
        .into_array();
        let err = bad_array
            .execute::<PrimitiveArray>(&mut ctx)
            .expect_err("valid out-of-range row must fail during fused decode");
        assert!(
            err.to_string().contains("exceeding its 4-bit width"),
            "{err}"
        );

        // Same out-of-range bit pattern in a null row must succeed.
        let hi_nullable = PrimitiveArray::new(
            Buffer::from_iter((0..LEN).map(|i| if i == bad_idx { 31u8 } else { (i % 16) as u8 })),
            Validity::from_iter((0..LEN).map(|i| i != bad_idx)),
        );
        let hi_null_bp = bitpack_encode(&hi_nullable, 5, None, &mut ctx)?.into_array();
        let ok_array = BitSplit::try_new(
            DType::Primitive(PType::U16, Nullability::Nullable),
            0,
            [4, 12],
            vec![hi_null_bp, lo],
        )?
        .into_array();
        let expected =
            PrimitiveArray::from_option_iter((0..LEN).map(|i| {
                (i != bad_idx).then_some((((i % 16) as u16) << 12) | ((i % 4096) as u16))
            }));
        assert_arrays_eq!(ok_array, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn three_part_bit_split_fuses() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let baseline = PrimitiveArray::from_iter((0..LEN).map(|i| {
            let exp = ((i % 15) as u32 + 120) << 23;
            let mant = (i as u32).wrapping_mul(2_654_435_761) & 0x007F_FFFF;
            let sign = u32::from(i % 5 == 0) << 31;
            f32::from_bits(sign | exp | mant)
        }));
        let split = BitSplit::split(&baseline, 1, [8, 8, 16], &mut ctx)?;
        let exp = split
            .first_part()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let exp_for = FoR::encode(exp, &mut ctx)?.into_array();

        let fused = BitSplit::try_new(
            baseline.dtype().clone(),
            1,
            [8, 8, 16],
            vec![
                exp_for,
                split.remaining_parts()[0].clone(),
                split.remaining_parts()[1].clone(),
            ],
        )?
        .into_array();

        let trace = fusion_trace(fused.clone(), &SESSION)?;
        assert!(
            trace.contains("fuse extend parent=vortex.bit_split"),
            "expected 3-part BitSplit to fuse: {trace}"
        );
        assert_arrays_eq!(fused, baseline, &mut ctx);
        Ok(())
    }
}
