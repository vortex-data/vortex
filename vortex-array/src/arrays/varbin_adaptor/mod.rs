// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`VarBinAdaptor`]: `Utf8` and `Binary` arrays whose row bytes are stored in a `u8` child array.
//!
//! The rows' bytes are stored back to back in an arbitrary `u8` child (for example a compressed
//! byte encoding such as `vortex.pivco` or `vortex.zstd`), and the row boundaries in an integer
//! `offsets` child, which the cascading compressor compresses further. Null rows store no bytes.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hasher;
use std::ops::Range;

use num_traits::AsPrimitive;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Array;
use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayRef;
use crate::ArrayView;
use crate::EqMode;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::IntoArray;
use crate::TypedArrayRef;
use crate::array_slots;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinViewArray;
use crate::buffer::BufferHandle;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_integer_ptype;
use crate::require_child;
use crate::require_validity;
use crate::scalar::Scalar;
use crate::validity::Validity;
use crate::vtable::OperationsVTable;
use crate::vtable::VTable;
use crate::vtable::ValidityVTable;
use crate::vtable::child_to_validity;
use crate::vtable::validity_to_child;

mod compute;
mod plugin;
#[cfg(test)]
mod tests;

pub(crate) fn initialize(session: &VortexSession) {
    compute::register_parent_rules(session);
}

/// The serialized and in-memory [`ArrayId`] of [`VarBinAdaptor`] (`"vortex.varbin_adaptor"`).
pub fn varbin_adaptor_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.varbin_adaptor");
    *ID
}

/// Serialized protobuf metadata for a [`VarBinAdaptorArray`].
///
/// Children are, in order, the `u8` bytes, the offsets and, when `has_validity` is set, the
/// validity.
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct VarBinAdaptorMetadata {
    /// Length of the `bytes` child.
    #[prost(uint64, tag = "1")]
    pub bytes_len: u64,
    /// PType of the `offsets` child.
    #[prost(enumeration = "PType", tag = "2")]
    pub offsets_ptype: i32,
    /// Whether a validity child follows the offsets.
    #[prost(bool, tag = "3")]
    pub has_validity: bool,
}

/// A [`VarBinAdaptor`]-encoded Vortex array.
pub type VarBinAdaptorArray = Array<VarBinAdaptor>;

/// Child slots of a [`VarBinAdaptorArray`].
#[array_slots(VarBinAdaptor)]
pub struct VarBinAdaptorSlots {
    /// The rows' bytes back to back: a non-nullable `u8` array (e.g. `vortex.pivco`, `vortex.zstd`).
    #[slot(0)]
    pub bytes: ArrayRef,
    /// `len + 1` non-nullable integer row boundaries into `bytes`.
    #[slot(1)]
    pub offsets: ArrayRef,
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(2)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.varbin_adaptor` encoding.
#[derive(Clone, Debug)]
pub struct VarBinAdaptor;

/// A [`VarBinAdaptorArray`] keeps everything in its children.
#[derive(Clone, Debug, Default)]
pub struct VarBinAdaptorData;

impl Display for VarBinAdaptorData {
    fn fmt(&self, _f: &mut Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl ArrayHash for VarBinAdaptorData {
    fn array_hash<H: Hasher>(&self, _state: &mut H, _accuracy: EqMode) {}
}

impl ArrayEq for VarBinAdaptorData {
    fn array_eq(&self, _other: &Self, _accuracy: EqMode) -> bool {
        true
    }
}

/// Typed accessors for [`VarBinAdaptorArray`] and `ArrayView<'_, VarBinAdaptor>`.
pub trait VarBinAdaptorArrayExt: TypedArrayRef<VarBinAdaptor> {
    /// The array's [`Validity`], read from its validity slot.
    #[inline]
    fn varbin_adaptor_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<VarBinAdaptor>> VarBinAdaptorArrayExt for T {}

impl VarBinAdaptor {
    /// Constructs a validated [`VarBinAdaptorArray`] from its children.
    pub fn try_new(
        dtype: DType,
        bytes: ArrayRef,
        offsets: ArrayRef,
        validity: Validity,
    ) -> VortexResult<VarBinAdaptorArray> {
        let len = offsets.len().saturating_sub(1);
        let slots = VarBinAdaptorSlots {
            bytes,
            offsets,
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(
            VarBinAdaptor,
            dtype,
            len,
            VarBinAdaptorData,
            slots,
        ))
    }

    /// Flattens a `VarBinViewArray` into contiguous non-nullable `u8` bytes, row boundary offsets,
    /// and validity so any `u8` codec can compress `bytes` before wrapping in [`Self::try_new`].
    pub fn flatten_varbin_view(
        array: &VarBinViewArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(PrimitiveArray, PrimitiveArray, Validity)> {
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(array.len() + 1);
        ends.push(0usize);
        for i in 0..array.len() {
            if mask.value(i) {
                bytes.extend_from_slice(array.bytes_at(i).as_slice());
            }
            ends.push(bytes.len());
        }
        let offsets = if u32::try_from(bytes.len()).is_ok() {
            PrimitiveArray::new(
                ends.iter()
                    .map(|&e| u32::try_from(e))
                    .collect::<Result<Buffer<u32>, _>>()?,
                Validity::NonNullable,
            )
        } else {
            PrimitiveArray::new(
                ends.iter().map(|&e| e as u64).collect::<Buffer<u64>>(),
                Validity::NonNullable,
            )
        };
        let bytes = PrimitiveArray::new(Buffer::from(bytes), Validity::NonNullable);
        Ok((bytes, offsets, validity))
    }
}

fn validate_parts(
    dtype: &DType,
    len: usize,
    slots: &VarBinAdaptorSlotsView<'_>,
) -> VortexResult<()> {
    vortex_ensure!(
        matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
        "VarBinAdaptorArray requires a Utf8 or Binary dtype, got {dtype}"
    );
    vortex_ensure_eq!(
        slots.bytes.dtype(),
        &DType::Primitive(PType::U8, Nullability::NonNullable),
        "VarBinAdaptorArray bytes must be non-nullable u8"
    );
    vortex_ensure!(
        slots.offsets.dtype().is_int() && !slots.offsets.dtype().is_nullable(),
        "VarBinAdaptorArray offsets must be non-nullable integers, got {}",
        slots.offsets.dtype()
    );
    vortex_ensure_eq!(
        slots.offsets.len(),
        len + 1,
        "VarBinAdaptorArray offsets must hold len + 1 entries"
    );
    vortex_ensure!(
        dtype.is_nullable() || slots.validity_child.is_none(),
        "Non-nullable VarBinAdaptorArray cannot have a validity child"
    );
    let validity = child_to_validity(slots.validity_child, dtype.nullability());
    vortex_ensure_eq!(
        dtype.nullability(),
        validity.nullability(),
        "VarBinAdaptorArray validity nullability must match dtype"
    );
    if let Some(validity_len) = validity.maybe_len() {
        vortex_ensure_eq!(validity_len, len, "VarBinAdaptorArray validity length");
    }
    Ok(())
}

impl VTable for VarBinAdaptor {
    type TypedArrayData = VarBinAdaptorData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        varbin_adaptor_id()
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), VarBinAdaptorSlots::COUNT);
        validate_parts(dtype, len, &VarBinAdaptorSlotsView::from_slots(slots))
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("VarBinAdaptorArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure!(buffers.is_empty(), "VarBinAdaptorArray has no buffers");
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            VarBinAdaptorData,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        VarBinAdaptorSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array =
            require_child!(array, array.offsets(), VarBinAdaptorSlots::OFFSETS => Primitive);
        require_validity!(array, VarBinAdaptorSlots::VALIDITY_CHILD);
        let view = array.as_view();
        let (first, last, rebased) =
            widen_and_rebase_offsets(view.offsets(), view.bytes().len(), ctx)?;
        // Block-sliceable byte children (such as `vortex.pivco`) decode only the spanned blocks.
        let bytes = view
            .bytes()
            .slice(first..last)?
            .execute::<PrimitiveArray>(ctx)?
            .into_buffer::<u8>();
        let mask = view
            .varbin_adaptor_validity()
            .execute_mask(view.len(), ctx)?;
        if view.dtype().is_utf8() {
            validate_utf8_rows(
                &bytes,
                view.len(),
                |i| rebased[i].as_()..rebased[i + 1].as_(),
                &mask,
            )?;
        }
        let mut builder = VarBinViewBuilder::with_capacity_in(
            view.dtype().clone(),
            view.len(),
            ctx.allocator().clone(),
        );
        builder.append_buffer_with_offsets(bytes, &rebased, &mask);
        Ok(ExecutionResult::done(
            builder.finish_into_varbinview().into_array(),
        ))
    }
}

impl ValidityVTable<VarBinAdaptor> for VarBinAdaptor {
    fn validity(array: ArrayView<'_, VarBinAdaptor>) -> VortexResult<Validity> {
        Ok(array.varbin_adaptor_validity())
    }
}

impl OperationsVTable<VarBinAdaptor> for VarBinAdaptor {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, VarBinAdaptor>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let start = offset_at(array.offsets(), index, ctx)?;
        let end = offset_at(array.offsets(), index + 1, ctx)?;
        vortex_ensure!(
            start <= end && end <= array.bytes().len(),
            "VarBinAdaptorArray row {index} spans {start}..{end}, outside {} bytes",
            array.bytes().len()
        );
        // Slicing a block-sliceable bytes child (such as `vortex.pivco`) keeps only the blocks
        // the row spans, so only they decode.
        let bytes = array
            .bytes()
            .slice(start..end)?
            .execute::<PrimitiveArray>(ctx)?
            .into_buffer::<u8>();
        varbin_scalar(bytes, array.dtype())
    }
}

/// Reads one entry of the `offsets` child.
fn offset_at(offsets: &ArrayRef, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
    offsets
        .execute_scalar(index, ctx)?
        .as_primitive()
        .as_opt::<usize>()
        .flatten()
        .ok_or_else(|| vortex_err!("VarBinAdaptor offsets[{index}] is null, negative or too large"))
}

/// A `Utf8` or `Binary` scalar, rejecting bytes that are not UTF-8 for a `Utf8` dtype.
fn varbin_scalar(bytes: ByteBuffer, dtype: &DType) -> VortexResult<Scalar> {
    match dtype {
        DType::Utf8(nullability) => Scalar::try_utf8(bytes, *nullability)
            .map_err(|e| vortex_err!("VarBinAdaptor row is not UTF-8: {e}")),
        DType::Binary(nullability) => Ok(Scalar::binary(bytes, *nullability)),
        _ => vortex_bail!("VarBinAdaptor scalar of dtype {dtype}"),
    }
}

/// Checks that every valid row of a `Utf8` array, `row(i)` of `bytes`, is valid UTF-8.
///
/// The bytes come from a file, so decoding them must not trust that they are UTF-8. When the
/// whole buffer is UTF-8, each valid row only has to start and end on a character boundary.
pub fn validate_utf8_rows(
    bytes: &[u8],
    len: usize,
    row: impl Fn(usize) -> Range<usize>,
    mask: &Mask,
) -> VortexResult<()> {
    if mask.all_false() || bytes.is_ascii() {
        return Ok(());
    }
    let is_boundary = |at: usize| at == bytes.len() || (bytes[at] as i8) >= -0x40;
    let whole = simdutf8::basic::from_utf8(bytes).is_ok();
    for i in 0..len {
        if !mask.value(i) {
            continue;
        }
        let range = row(i);
        let valid = if whole {
            is_boundary(range.start) && is_boundary(range.end)
        } else {
            simdutf8::basic::from_utf8(&bytes[range]).is_ok()
        };
        vortex_ensure!(valid, "VarBinAdaptorArray row {i} is not valid UTF-8");
    }
    Ok(())
}

/// Executes the `offsets` child, validates monotonicity and bounds, and returns
/// `(first, last, rebased_u64)` in a single pass and allocation.
fn widen_and_rebase_offsets(
    offsets: &ArrayRef,
    bytes_len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(usize, usize, Vec<u64>)> {
    let offsets = offsets.clone().execute::<PrimitiveArray>(ctx)?;
    let (first, last, rebased) = match_each_integer_ptype!(offsets.ptype(), |P| {
        let slice = offsets.as_slice::<P>();
        let Some(&first_raw) = slice.first() else {
            vortex_bail!("VarBinAdaptor offsets must not be empty");
        };
        let first_i128: i128 = first_raw.as_();
        let first = usize::try_from(first_i128)
            .map_err(|_| vortex_err!("VarBinAdaptor offset {first_i128} out of range"))?;
        let mut prev = first;
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            let vi: i128 = v.as_();
            let cur = usize::try_from(vi)
                .map_err(|_| vortex_err!("VarBinAdaptor offset {vi} out of range"))?;
            vortex_ensure!(cur >= prev, "VarBinAdaptor offsets must not decrease");
            prev = cur;
            out.push((cur - first) as u64);
        }
        (first, prev, out)
    });
    vortex_ensure!(
        first <= last && last <= bytes_len,
        "VarBinAdaptor offset {last} exceeds the {bytes_len} bytes of its bytes child"
    );
    Ok((first, last, rebased))
}

/// Executes the `offsets` child and widens it, checking that the offsets do not decrease and stay
/// within the `bytes_len` bytes of the `bytes` child.
pub fn widen_offsets(
    offsets: &ArrayRef,
    bytes_len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<usize>> {
    let offsets = offsets.clone().execute::<PrimitiveArray>(ctx)?;
    let widened: Vec<usize> = match_each_integer_ptype!(offsets.ptype(), |P| {
        offsets
            .as_slice::<P>()
            .iter()
            .map(|&v| {
                let v: i128 = v.as_();
                usize::try_from(v).map_err(|_| vortex_err!("VarBinAdaptor offset {v} out of range"))
            })
            .collect::<VortexResult<_>>()?
    });
    let (Some(&first), Some(&last)) = (widened.first(), widened.last()) else {
        vortex_bail!("VarBinAdaptor offsets must not be empty");
    };
    vortex_ensure!(
        widened.is_sorted(),
        "VarBinAdaptor offsets must not decrease"
    );
    vortex_ensure!(
        first <= last && last <= bytes_len,
        "VarBinAdaptor offset {last} exceeds the {bytes_len} bytes of its bytes child"
    );
    Ok(widened)
}

/// The byte range of every row.
pub fn row_ranges(offsets: &[usize]) -> impl Iterator<Item = Range<usize>> + '_ {
    offsets.windows(2).map(|w| w[0]..w[1])
}
