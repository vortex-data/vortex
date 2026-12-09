// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`PivcoTokens`]: `u16` arrays coded as a high-byte and a low-byte [`Pivco`] child.
//!
//! A `u16` column with a large alphabet, such as the token codes of a substring dictionary, has
//! more distinct values than the 256-symbol PIVCO byte codec can code directly. [`PivcoTokens`]
//! splits every value into its high and low byte and codes each byte stream as a [`Pivco`]
//! child, in row order.
//!
//! Coding the low bytes conditioned on the high byte would approach `H(high) + H(low | high)`,
//! but merging the per-high-byte groups back into row order costs a dependent gather per row,
//! several times the cost of decoding both streams. Row-order children decode with two byte
//! decodes and an interleave, and let slices, filters, takes and comparisons work on the
//! children.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hasher;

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
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ByteOptions;
use crate::Pivco;

mod compute;
mod plugin;
#[cfg(test)]
mod tests;

/// The serialized and in-memory [`ArrayId`] of [`PivcoTokens`] (`"vortex.pivco_tokens"`).
pub fn pivco_tokens_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.pivco_tokens");
    *ID
}

/// Index of the high-byte slot.
const HI_SLOT: usize = 0;
/// Index of the low-byte slot.
const LO_SLOT: usize = 1;
/// Index of the optional validity slot.
const VALIDITY_SLOT: usize = 2;
/// Number of slots.
const NUM_SLOTS: usize = 3;

/// Serialized protobuf metadata for a [`PivcoTokensArray`].
///
/// Children are, in order, the `u8` high bytes, the `u8` low bytes, and the validity when
/// `has_validity` is set.
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct PivcoTokensMetadata {
    /// Whether a validity child follows the byte children.
    #[prost(bool, tag = "1")]
    pub has_validity: bool,
}

/// A [`PivcoTokens`]-encoded Vortex array.
pub type PivcoTokensArray = Array<PivcoTokens>;

/// Marker struct for the `vortex.pivco_tokens` encoding.
#[derive(Clone, Debug)]
pub struct PivcoTokens;

/// [`PivcoTokens`] keeps everything in its children.
#[derive(Clone, Debug, Default)]
pub struct PivcoTokensData;

impl Display for PivcoTokensData {
    fn fmt(&self, _f: &mut Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl ArrayHash for PivcoTokensData {
    fn array_hash<H: Hasher>(&self, _state: &mut H, _accuracy: EqMode) {}
}

impl ArrayEq for PivcoTokensData {
    fn array_eq(&self, _other: &Self, _accuracy: EqMode) -> bool {
        true
    }
}

/// Typed accessors for [`PivcoTokensArray`] and `ArrayView<'_, PivcoTokens>`.
pub trait PivcoTokensArrayExt {
    /// The `u8` high bytes.
    fn hi(&self) -> &ArrayRef;
    /// The `u8` low bytes.
    fn lo(&self) -> &ArrayRef;
    /// The validity child, if any.
    fn validity_child(&self) -> Option<&ArrayRef>;
}

impl PivcoTokensArrayExt for ArrayView<'_, PivcoTokens> {
    fn hi(&self) -> &ArrayRef {
        self.slots()[HI_SLOT]
            .as_ref()
            .unwrap_or_else(|| vortex_panic!("PivcoTokensArray hi slot is empty"))
    }

    fn lo(&self) -> &ArrayRef {
        self.slots()[LO_SLOT]
            .as_ref()
            .unwrap_or_else(|| vortex_panic!("PivcoTokensArray lo slot is empty"))
    }

    fn validity_child(&self) -> Option<&ArrayRef> {
        self.slots()[VALIDITY_SLOT].as_ref()
    }
}

impl PivcoTokens {
    /// Constructs a validated [`PivcoTokensArray`] from its children.
    pub fn try_new(
        nullability: Nullability,
        hi: ArrayRef,
        lo: ArrayRef,
        validity: Validity,
    ) -> VortexResult<PivcoTokensArray> {
        let len = hi.len();
        let validity = validity_to_child(&validity, len);
        Array::try_from_parts(ArrayParts::new(
            PivcoTokens,
            DType::Primitive(PType::U16, nullability),
            len,
            PivcoTokensData,
            vec![Some(hi), Some(lo), validity].into(),
        ))
    }

    /// Splits a `u16` array into its high and low bytes, in row order. Null values are split as
    /// zero.
    pub fn split(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoTokensParts> {
        let dtype = array.dtype();
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U16, _)),
            "PivcoTokens can only encode u16 arrays, got {dtype}"
        );
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let values = array.as_slice::<u16>();

        let mut his = BufferMut::<u8>::with_capacity(values.len());
        let mut los = BufferMut::<u8>::with_capacity(values.len());
        for (i, &value) in values.iter().enumerate() {
            let value = if mask.value(i) { value } else { 0 };
            let [lo, hi] = value.to_le_bytes();
            his.push(hi);
            los.push(lo);
        }
        Ok(PivcoTokensParts {
            nullability: dtype.nullability(),
            hi: PrimitiveArray::new(his.freeze(), Validity::NonNullable),
            lo: PrimitiveArray::new(los.freeze(), Validity::NonNullable),
            validity,
        })
    }

    /// Encodes a `u16` array, coding its high and low bytes with [`Pivco`]. Null values are
    /// coded as zero.
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoTokensArray> {
        let parts = Self::split(array, ctx)?;
        let hi = Pivco::encode_with_options(parts.hi.as_view(), opts, ctx)?.into_array();
        let lo = Pivco::encode_with_options(parts.lo.as_view(), opts, ctx)?.into_array();
        Self::try_new(parts.nullability, hi, lo, parts.validity)
    }
}

/// A `u16` array split by [`PivcoTokens::split`], before its children are coded.
#[derive(Debug)]
pub struct PivcoTokensParts {
    /// The nullability of the array.
    pub nullability: Nullability,
    /// The high byte of every value.
    pub hi: PrimitiveArray,
    /// The low byte of every value.
    pub lo: PrimitiveArray,
    /// The validity of the array.
    pub validity: Validity,
}

impl VTable for PivcoTokens {
    type TypedArrayData = PivcoTokensData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        pivco_tokens_id()
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U16, _)),
            "PivcoTokensArray requires a u16 dtype, got {dtype}"
        );
        vortex_ensure_eq!(slots.len(), NUM_SLOTS, "PivcoTokensArray slot count");
        let u8_dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        for (slot, name) in [(HI_SLOT, "hi"), (LO_SLOT, "lo")] {
            let child = slots[slot]
                .as_ref()
                .ok_or_else(|| vortex_err!("PivcoTokensArray is missing its {name} child"))?;
            vortex_ensure_eq!(
                child.dtype(),
                &u8_dtype,
                "PivcoTokensArray {name} must be non-nullable u8"
            );
            vortex_ensure_eq!(child.len(), len, "PivcoTokensArray {name} length");
        }
        let validity = child_to_validity(slots[VALIDITY_SLOT].as_ref(), dtype.nullability());
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(validity_len, len, "PivcoTokensArray validity length");
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("PivcoTokensArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure!(buffers.is_empty(), "PivcoTokensArray has no buffers");
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            PivcoTokensData,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        match idx {
            HI_SLOT => "hi",
            LO_SLOT => "lo",
            VALIDITY_SLOT => "validity",
            _ => vortex_panic!("PivcoTokensArray slot index {idx} out of bounds"),
        }
        .to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let view = array.as_view();
        if let (Some(hi_pivco), Some(lo_pivco)) =
            (view.hi().as_opt::<Pivco>(), view.lo().as_opt::<Pivco>())
            && hi_pivco.data().is_on_host()
            && lo_pivco.data().is_on_host()
        {
            let len = view.len();
            let mut out = BufferMut::<u16>::with_capacity_in(len, ctx.allocator().clone());
            const CHUNK: usize = 4096;
            let mut hi_buf = vec![0u8; CHUNK.min(len)];
            let mut lo_buf = vec![0u8; CHUNK.min(len)];
            let hi_data = hi_pivco.data();
            let lo_data = lo_pivco.data();
            hi_data.with_view(|hi_view| {
                lo_data.with_view(|lo_view| {
                    let mut hi_dec =
                        pivco::ByteDecoder::for_tree(hi_data.tree(), hi_data.block_size());
                    let mut lo_dec =
                        pivco::ByteDecoder::for_tree(lo_data.tree(), lo_data.block_size());
                    let mut pos = 0;
                    while pos < len {
                        let n = (len - pos).min(CHUNK);
                        hi_view
                            .decode_range_into(
                                hi_data.offset() + pos,
                                hi_data.offset() + pos + n,
                                &mut hi_dec,
                                &mut hi_buf[..n],
                            )
                            .map_err(|e| vortex_error::vortex_err!("PIVCO decode: {e}"))?;
                        lo_view
                            .decode_range_into(
                                lo_data.offset() + pos,
                                lo_data.offset() + pos + n,
                                &mut lo_dec,
                                &mut lo_buf[..n],
                            )
                            .map_err(|e| vortex_error::vortex_err!("PIVCO decode: {e}"))?;
                        out.extend(
                            hi_buf[..n]
                                .iter()
                                .zip(&lo_buf[..n])
                                .map(|(&hi, &lo)| u16::from_le_bytes([lo, hi])),
                        );
                        pos += n;
                    }
                    Ok(())
                })
            })?;
            return Ok(ExecutionResult::done(
                PrimitiveArray::new(out.freeze(), view.pivco_tokens_validity()).into_array(),
            ));
        }

        let his = view.hi().clone().execute::<PrimitiveArray>(ctx)?;
        let los = view.lo().clone().execute::<PrimitiveArray>(ctx)?;
        let values: BufferMut<u16> = his
            .as_slice::<u8>()
            .iter()
            .zip(los.as_slice::<u8>())
            .map(|(&hi, &lo)| u16::from_le_bytes([lo, hi]))
            .collect();
        Ok(ExecutionResult::done(
            PrimitiveArray::new(values.freeze(), view.pivco_tokens_validity()).into_array(),
        ))
    }
}

/// The array's [`Validity`], read from its validity slot.
trait PivcoTokensValidity {
    fn pivco_tokens_validity(&self) -> Validity;
}

impl PivcoTokensValidity for ArrayView<'_, PivcoTokens> {
    fn pivco_tokens_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl ValidityVTable<PivcoTokens> for PivcoTokens {
    fn validity(array: ArrayView<'_, PivcoTokens>) -> VortexResult<Validity> {
        Ok(array.pivco_tokens_validity())
    }
}

impl OperationsVTable<PivcoTokens> for PivcoTokens {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, PivcoTokens>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        if index >= array.len() {
            vortex_bail!(
                "PivcoTokensArray index {index} out of bounds for len {}",
                array.len()
            );
        }
        if !array.array().is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let byte = |child: &ArrayRef, ctx: &mut ExecutionCtx| {
            child
                .execute_scalar(index, ctx)?
                .as_primitive()
                .as_opt::<u8>()
                .flatten()
                .ok_or_else(|| vortex_err!("PivcoTokensArray byte child is null at {index}"))
        };
        let hi = byte(array.hi(), ctx)?;
        let lo = byte(array.lo(), ctx)?;
        Ok(Scalar::primitive(
            u16::from_le_bytes([lo, hi]),
            array.dtype().nullability(),
        ))
    }
}
