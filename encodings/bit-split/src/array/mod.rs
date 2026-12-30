// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The [`BitSplit`] encoding and its validated part layout.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use vortex_array::AnyColumnar;
use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::ProbeState;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Widen;
use vortex_array::block::BlockOp;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::require_child;
use vortex_array::require_spine;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityFromSlot;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;

use crate::BitSplitLayout;
use crate::bit_split_id;
use crate::decimal::assemble_decimal;
use crate::decimal::assemble_decimal_scalar;
use crate::decimal::decimal_lower_u64;
use crate::decimal::decimal_msp_i64;
use crate::layout::MAX_DECIMAL_LOWER_PARTS;
use crate::layout::part_ptype;
use crate::layout::ptype_bit_width;
use crate::layout::rotate_right_u64;
use crate::split::assemble_primitive;
use crate::split::bits_to_pvalue;
use crate::split::byte_split_widths;
use crate::split::extract_scalar_part;
use crate::split::float_exponent_split;
use crate::split::part_pvalue;
use crate::split::split_primitive;

/// A [`BitSplit`]-encoded Vortex array.
pub type BitSplitArray = Array<BitSplit>;

/// Scalar metadata held by a [`BitSplitArray`].
///
/// All part data lives in child slots; the node carries zero buffers. Valid rows in part `i`
/// must hold values strictly below `2^part_bit_widths[i]`. Construction checks the layout and
/// child dtypes, while execution and scalar access validate the bit range of valid rows.
#[derive(Clone, Debug)]
pub struct BitSplitData {
    layout: BitSplitLayout,
}

impl BitSplitData {
    /// Returns the validated bit-split partition layout.
    #[inline]
    pub fn layout(&self) -> &BitSplitLayout {
        &self.layout
    }

    /// Validate that `dtype`, `len`, and the child part arrays satisfy this layout.
    pub fn validate<'a>(
        &self,
        first_part: &ArrayRef,
        remaining_parts: impl ExactSizeIterator<Item = &'a ArrayRef>,
        dtype: &DType,
        len: usize,
    ) -> VortexResult<()> {
        // Re-validate the layout against the array's dtype in case of mismatched construction.
        let expected_layout = BitSplitLayout::try_new_for_dtype(
            dtype,
            self.layout.rotate_left(),
            self.layout.part_bit_widths(),
        )?;
        vortex_ensure_eq!(expected_layout, self.layout);

        let part_count = 1 + remaining_parts.len();
        vortex_ensure_eq!(
            part_count,
            self.layout.part_count(),
            "bit_split child count must match part_bit_widths length"
        );

        let widths = self.layout.part_bit_widths();
        let expected_first = match dtype {
            DType::Primitive(_, nullability) => {
                DType::Primitive(part_ptype(widths[0])?, *nullability)
            }
            DType::Decimal(_, nullability) => DType::Primitive(PType::I64, *nullability),
            _ => vortex_bail!("bit_split requires a primitive or wide decimal dtype, got {dtype}"),
        };
        vortex_ensure_eq!(
            first_part.dtype(),
            &expected_first,
            "bit_split part 0 dtype mismatch"
        );
        vortex_ensure_eq!(first_part.len(), len, "bit_split part 0 length mismatch");

        for (offset, part) in remaining_parts.enumerate() {
            let idx = offset + 1;
            let expected = match dtype {
                DType::Primitive(..) => {
                    DType::Primitive(part_ptype(widths[idx])?, Nullability::NonNullable)
                }
                DType::Decimal(..) => DType::Primitive(PType::U64, Nullability::NonNullable),
                _ => {
                    vortex_bail!(
                        "bit_split requires a primitive or wide decimal dtype, got {dtype}"
                    )
                }
            };
            vortex_ensure_eq!(
                part.dtype(),
                &expected,
                "bit_split part {idx} dtype mismatch"
            );
            vortex_ensure_eq!(part.len(), len, "bit_split part {idx} length mismatch");
        }

        Ok(())
    }
}

impl Display for BitSplitData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.layout, f)
    }
}

impl ArrayHash for BitSplitData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.layout.hash(state);
    }
}

impl ArrayEq for BitSplitData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.layout == other.layout
    }
}

/// The encoding vtable for generic bit-splitting with optional cyclic rotation.
#[derive(Clone, Debug)]
pub struct BitSplit;

impl BitSplit {
    /// Construct a [`BitSplitArray`] from pre-split child arrays, ordered most significant first.
    ///
    /// Slot 0 must carry `dtype.nullability()` and every subsequent slot must be non-nullable.
    /// For primitive dtypes, each slot's ptype must equal [`part_ptype`] for its width. For wide
    /// decimal dtypes, slot 0 must be signed `i64` (optionally wrapped in
    /// [`Widen`](vortex_array::arrays::Widen)) and every subsequent slot must be non-nullable `u64`.
    pub fn try_new(
        dtype: DType,
        rotate_left: u8,
        part_bit_widths: impl AsRef<[u8]>,
        parts: Vec<ArrayRef>,
    ) -> VortexResult<BitSplitArray> {
        let layout = BitSplitLayout::try_new_for_dtype(&dtype, rotate_left, part_bit_widths)?;
        Self::try_new_with_layout(dtype, layout, parts)
    }

    /// Construct a wide decimal [`BitSplitArray`] from a signed `i64` MSP (optionally narrowed via
    /// [`Widen`](vortex_array::arrays::Widen)) and one to three non-nullable `u64` lower parts,
    /// ordered most significant first.
    ///
    /// # Errors
    ///
    /// Returns an error if `decimal_dtype` does not support lower parts, if `lower_parts` is empty
    /// or exceeds the precision bound, or if any part's dtype or length is invalid.
    pub fn try_new_decimal(
        msp: ArrayRef,
        lower_parts: Vec<ArrayRef>,
        decimal_dtype: DecimalDType,
    ) -> VortexResult<BitSplitArray> {
        let layout = BitSplitLayout::try_new_decimal(decimal_dtype, lower_parts.len())?;
        let dtype = DType::Decimal(decimal_dtype, msp.dtype().nullability());
        let mut parts = Vec::with_capacity(1 + lower_parts.len());
        parts.push(msp);
        parts.extend(lower_parts);
        Self::try_new_with_layout(dtype, layout, parts)
    }

    /// Construct a [`BitSplitArray`] from a validated [`BitSplitLayout`] and part arrays.
    pub fn try_new_with_layout(
        dtype: DType,
        layout: BitSplitLayout,
        mut parts: Vec<ArrayRef>,
    ) -> VortexResult<BitSplitArray> {
        vortex_ensure!(
            parts.len() >= 2,
            "bit_split requires at least 2 parts, got {}",
            parts.len()
        );
        let first_part = parts.remove(0);
        let len = first_part.len();
        let slots = BitSplitSlots {
            first_part,
            remaining_parts: parts,
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(
            BitSplit,
            dtype,
            len,
            BitSplitData { layout },
            slots,
        ))
    }

    /// Split a [`PrimitiveArray`] into a [`BitSplitArray`] with the given rotation and bit widths.
    pub fn split(
        array: &PrimitiveArray,
        rotate_left: u8,
        part_bit_widths: impl AsRef<[u8]>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BitSplitArray> {
        let layout = BitSplitLayout::try_new(array.ptype(), rotate_left, part_bit_widths)?;
        split_primitive(array, &layout, ctx)
    }

    /// Split a multi-byte [`PrimitiveArray`] into byte-wide parts (`rotate_left = 0`, `[8, ...]`).
    pub fn split_bytes(
        array: &PrimitiveArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BitSplitArray> {
        let widths = byte_split_widths(array.ptype())?;
        Self::split(array, 0, widths, ctx)
    }

    /// Split a floating-point [`PrimitiveArray`] (`f16`, `f32`, or `f64`) into `[exponent,
    /// mantissa|sign]` with `rotate_left = 1`.
    pub fn split_float_exponent(
        array: &PrimitiveArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BitSplitArray> {
        let (rotate_left, widths) = float_exponent_split(array.ptype())?;
        Self::split(array, rotate_left, widths, ctx)
    }
}

/// The child slots of a [`BitSplitArray`].
#[array_slots(BitSplit)]
pub struct BitSplitSlots {
    /// Most significant part (after optional left rotation); carries the array's validity.
    #[slot(0)]
    pub first_part: ArrayRef,
    /// Remaining less significant parts, ordered most significant first, all non-nullable.
    #[slot(1..)]
    pub remaining_parts: Vec<ArrayRef>,
}

/// Accessors and part-transforming builders for [`BitSplitArray`].
pub trait BitSplitArrayExt: TypedArrayRef<BitSplit> {
    /// Returns the validated partition layout.
    fn layout(&self) -> &BitSplitLayout {
        self.as_ref().as_::<BitSplit>().data().layout()
    }

    /// Number of bits the raw unsigned bit pattern was rotated left before splitting.
    fn rotate_left(&self) -> u8 {
        self.layout().rotate_left()
    }

    /// Bit widths of the child parts, ordered most significant first.
    fn part_bit_widths(&self) -> &[u8] {
        self.layout().part_bit_widths()
    }

    /// Number of child parts.
    fn part_count(&self) -> usize {
        self.layout().part_count()
    }

    /// Returns child part `idx`, ordered most significant first.
    fn part(&self, idx: usize) -> Option<&ArrayRef> {
        let view = self.as_ref().as_::<BitSplit>();
        if idx == 0 {
            Some(view.first_part())
        } else {
            view.remaining_parts().get(idx - 1)
        }
    }

    /// Iterates over all child parts, ordered most significant first.
    fn parts(&self) -> impl Iterator<Item = &ArrayRef> {
        let view = self.as_ref().as_::<BitSplit>();
        std::iter::once(view.first_part()).chain(view.remaining_parts().iter())
    }

    /// Rebuilds the array by applying `f` to every part in slot order.
    fn map_parts(
        &self,
        mut f: impl FnMut(&ArrayRef) -> VortexResult<ArrayRef>,
    ) -> VortexResult<BitSplitArray> {
        let view = self.as_ref().as_::<BitSplit>();
        let mut parts = Vec::with_capacity(view.part_count());
        parts.push(f(view.first_part())?);
        for part in view.remaining_parts().iter() {
            parts.push(f(part)?);
        }
        let nullability = parts[0].dtype().nullability();
        let dtype = view.dtype().with_nullability(nullability);
        BitSplit::try_new_with_layout(dtype, view.layout().clone(), parts)
    }

    /// Rebuilds the array with a replacement first part, preserving all remaining parts and
    /// adopting the replacement's nullability.
    fn with_first_part(&self, first_part: ArrayRef) -> VortexResult<BitSplitArray> {
        let view = self.as_ref().as_::<BitSplit>();
        let dtype = view
            .dtype()
            .with_nullability(first_part.dtype().nullability());
        let mut parts = Vec::with_capacity(view.part_count());
        parts.push(first_part);
        parts.extend(view.remaining_parts().iter().cloned());
        BitSplit::try_new_with_layout(dtype, view.layout().clone(), parts)
    }
}

impl<T: TypedArrayRef<BitSplit>> BitSplitArrayExt for T {}

impl VTable for BitSplit {
    type TypedArrayData = BitSplitData;
    type OperationsVTable = Self;
    type ValidityVTable = ValidityFromSlot<{ BitSplitSlots::FIRST_PART }>;

    fn id(&self) -> ArrayId {
        bit_split_id()
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            slots.len() >= 2,
            "bit_split requires at least 2 slots, got {}",
            slots.len()
        );
        for (idx, slot) in slots.iter().enumerate() {
            vortex_ensure!(slot.is_some(), "bit_split missing required slot {idx}");
        }
        let view = BitSplitSlotsView::from_slots(slots);
        data.validate(view.first_part, view.remaining_parts.iter(), dtype, len)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("BitSplitArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        vortex_panic!("BitSplitArray buffer_name index {idx} out of bounds")
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_array::vtable::with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        BitSplitSlots::slot_name(idx)
    }

    fn reduce(array: ArrayView<'_, Self>) -> VortexResult<Option<ArrayRef>> {
        crate::rules::RULES.evaluate(array)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        // Execute remaining parts first, preserving Constant parts without expanding them.
        let mut array = array;
        for idx in 0..array.remaining_parts().len() {
            array = require_child!(
                array,
                array.remaining_parts()[idx],
                BitSplitSlots::REMAINING_PARTS_OFFSET + idx => AnyColumnar
            );
        }

        if let DType::Decimal(decimal_dtype, _) = *array.dtype() {
            if !array.first_part().is::<Widen>() {
                // Keep a Widen MSP intact so `assemble_decimal` can read its narrow child directly
                // without an intermediate widening copy.
                array = require_child!(
                    array,
                    array.first_part(),
                    BitSplitSlots::FIRST_PART => Primitive
                );
            }
            let assembled = assemble_decimal(
                array.first_part(),
                array.remaining_parts().iter(),
                decimal_dtype,
                ctx,
            )?;
            return Ok(ExecutionResult::done(assembled.into_array()));
        }

        // Request first_part last as the spine so encoded first parts (e.g. BitPacked, FoR) fuse
        // through BitSplit and any outer block op (e.g. Patched) in L1-resident blocks.
        let array =
            require_spine!(array, array.first_part(), BitSplitSlots::FIRST_PART => Primitive);

        let ptype = array.dtype().as_ptype();
        let layout = array.layout().clone();
        let BitSplitSlots {
            first_part,
            remaining_parts,
        } = BitSplitSlots::from_slots(array.slots().into());
        // Drop the parent `BitSplit` handle before assembly so uniquely owned child buffers can
        // be mutated in-place instead of cloned.
        drop(array);
        let first_prim = first_part.downcast::<Primitive>();
        let validity = first_prim.as_ref().validity()?;
        let assembled =
            assemble_primitive(&first_prim, remaining_parts, ptype, &layout, validity, ctx)?;
        Ok(ExecutionResult::done(assembled.into_array()))
    }

    fn block_op(
        array: ArrayView<'_, Self>,
        slot_idx: usize,
        child_dtype: &DType,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockOp>>> {
        if slot_idx != BitSplitSlots::FIRST_PART {
            return Ok(None);
        }
        crate::block::first_part_block_op(
            array.dtype(),
            child_dtype,
            array.layout(),
            array.remaining_parts().iter(),
        )
    }
}

impl OperationsVTable<BitSplit> for BitSplit {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, BitSplit>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let first_scalar = state
            .slot(BitSplitSlots::FIRST_PART)?
            .vortex_expect("validated BitSplit first_part slot")
            .execute_scalar(index, ctx)?;
        if first_scalar.is_null() {
            return Ok(Scalar::null(array.dtype().clone()));
        }

        if let DType::Decimal(decimal_dtype, nullability) = *array.dtype() {
            let msp = decimal_msp_i64(&first_scalar);
            let lower_count = array.layout().part_count() - 1;
            let mut lower = [0u64; MAX_DECIMAL_LOWER_PARTS];
            for (idx, word) in lower.iter_mut().take(lower_count).enumerate() {
                let scalar = state
                    .slot(BitSplitSlots::REMAINING_PARTS_OFFSET + idx)?
                    .vortex_expect("validated BitSplit remaining_parts slot")
                    .execute_scalar(index, ctx)?;
                *word = decimal_lower_u64(&scalar);
            }
            return assemble_decimal_scalar(msp, &lower[..lower_count], decimal_dtype, nullability);
        }

        let layout = array.layout();
        let widths = layout.part_bit_widths();
        let shifts = layout.shifts();
        let ptype = array.dtype().as_ptype();

        let first_bits = extract_scalar_part(part_pvalue(&first_scalar), 0, widths[0])?;
        let mut rotated = first_bits << shifts[0];

        for idx in 1..widths.len() {
            let scalar = state
                .slot(BitSplitSlots::REMAINING_PARTS_OFFSET + (idx - 1))?
                .vortex_expect("validated BitSplit remaining_parts slot")
                .execute_scalar(index, ctx)?;
            let part_bits = extract_scalar_part(part_pvalue(&scalar), idx, widths[idx])?;
            rotated |= part_bits << shifts[idx];
        }

        let raw_bits = rotate_right_u64(rotated, layout.rotate_left(), ptype_bit_width(ptype));
        Ok(Scalar::primitive_value(
            bits_to_pvalue(raw_bits, ptype),
            ptype,
            array.dtype().nullability(),
        ))
    }

    fn scalar_at(
        array: ArrayView<'_, BitSplit>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

#[cfg(test)]
mod tests;
