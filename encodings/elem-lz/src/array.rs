// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ElemLZ`] array definition, [`ElemLZData`], [`VTable`], [`ValidityVTable`], and
//! [`OperationsVTable`].

use std::cell::RefCell;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;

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
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_native_ptype;
use vortex_array::require_validity;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

use crate::codec::CompressedSequences;
use crate::codec::SequenceBuffers;
use crate::codec::ToRawBits;
use crate::codec::compress_elem_lz;
use crate::codec::decompress_elem_lz_into;

/// The serialized and in-memory [`ArrayId`] of [`ElemLZ`] (`"vortex.elem_lz"`).
pub fn elem_lz_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.elem_lz");
    *ID
}

/// Serialized protobuf metadata for an [`ElemLZArray`].
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct ElemLZMetadata {
    /// Total number of elements in the encoded LZ77 stream (`>= offset + len`).
    #[prost(uint64, tag = "1")]
    pub encoded_len: u64,
    /// Slice start offset into the decoded LZ77 stream.
    #[prost(uint64, tag = "2")]
    pub offset: u64,
    /// Number of literal elements stored in child 0 (`literals`).
    #[prost(uint64, tag = "3")]
    pub num_literals: u64,
    /// Whether child 1 is a serialized validity bitmap array.
    #[prost(bool, tag = "4")]
    pub has_validity: bool,
    /// 5-bit mask indicating which of the 5 sequence buffers (`0: tokens`, `1: extra_ll`,
    /// `2: extra_ml`, `3: off_kinds`, `4: off_bytes`) are PIVCO-compressed.
    #[prost(uint32, tag = "5")]
    pub compressed_buffers_mask: u32,
}

/// Minimum sequence buffer byte length before attempting PIVCO entropy compression.
const MIN_PIVCO_SEQ_BYTES: usize = 128;

/// Fixed block size for PIVCO-compressed sequence buffers so encoding is identical across platforms.
const SEQ_PIVCO_BLOCK_SIZE: usize = 16_384;

/// Valid 5-bit mask for `compressed_buffers_mask` (`tokens..=off_bytes`).
pub(crate) const ALL_SEQ_BUFFERS_MASK: u8 = 0b1_1111;

thread_local! {
    static PIVCO_ENCODER: RefCell<ByteEncoder> = RefCell::new(ByteEncoder::new());
    static PIVCO_DECODER: RefCell<ByteDecoder> = RefCell::new(ByteDecoder::new());
}

fn maybe_compress_seq_buf(raw: Vec<u8>) -> (BufferHandle, bool) {
    if raw.len() >= MIN_PIVCO_SEQ_BYTES {
        let opts = ByteOptions::pha()
            .with_block_size(SEQ_PIVCO_BLOCK_SIZE)
            .with_segment_blocks(0);
        let mut compressed = Vec::new();
        let ok = PIVCO_ENCODER
            .with_borrow_mut(|enc| enc.compress_into(&raw, opts, &mut compressed))
            .is_ok();
        if ok && compressed.len() * 10 <= raw.len() * 9 {
            return (BufferHandle::new_host(ByteBuffer::from(compressed)), true);
        }
    }
    (BufferHandle::new_host(ByteBuffer::from(raw)), false)
}

fn decompress_seq_buf(buf: &BufferHandle, is_compressed: bool) -> VortexResult<ByteBuffer> {
    let raw = buf.to_host_sync();
    if !is_compressed {
        return Ok(raw);
    }
    let decoded_len = pivco::decompressed_len(raw.as_ref())
        .map_err(|e| vortex_err!("ElemLZ PIVCO sequence header error: {e}"))?;
    let mut out = vec![0u8; decoded_len];
    let written = PIVCO_DECODER
        .with_borrow_mut(|dec| dec.decompress_into(raw.as_ref(), &mut out))
        .map_err(|e| vortex_err!("ElemLZ PIVCO sequence decode error: {e}"))?;
    vortex_ensure_eq!(
        written,
        decoded_len,
        "ElemLZ PIVCO sequence decoded length mismatch"
    );
    Ok(ByteBuffer::from(out))
}

/// An [`ElemLZ`]-encoded Vortex array.
pub type ElemLZArray = Array<ElemLZ>;

/// Child slots of an [`ElemLZArray`].
#[array_slots(ElemLZ)]
pub struct ElemLZSlots {
    /// Non-nullable literal elements stream, recursively compressible by any Vortex encoding.
    #[slot(0)]
    pub literals: ArrayRef,
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(1)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.elem_lz` encoding.
#[derive(Clone, Debug)]
pub struct ElemLZ;

/// Encoding-specific state and sequence buffers for an [`ElemLZArray`].
#[derive(Clone, Debug)]
pub struct ElemLZData {
    encoded_len: usize,
    offset: usize,
    compressed_buffers_mask: u8,
    tokens: BufferHandle,
    extra_ll: BufferHandle,
    extra_ml: BufferHandle,
    off_kinds: BufferHandle,
    off_bytes: BufferHandle,
}

impl ElemLZData {
    /// Constructs validated [`ElemLZData`] from sequence buffers and a 5-bit PIVCO compression mask.
    #[expect(clippy::too_many_arguments)]
    pub fn try_new(
        encoded_len: usize,
        offset: usize,
        compressed_buffers_mask: u8,
        tokens: BufferHandle,
        extra_ll: BufferHandle,
        extra_ml: BufferHandle,
        off_kinds: BufferHandle,
        off_bytes: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            offset <= encoded_len,
            "ElemLZ offset {offset} exceeds encoded_len {encoded_len}"
        );
        vortex_ensure!(
            compressed_buffers_mask & !ALL_SEQ_BUFFERS_MASK == 0,
            "ElemLZ compressed_buffers_mask {compressed_buffers_mask:#x} has invalid high bits"
        );
        Ok(Self {
            encoded_len,
            offset,
            compressed_buffers_mask,
            tokens,
            extra_ll,
            extra_ml,
            off_kinds,
            off_bytes,
        })
    }

    /// Creates [`ElemLZData`] from newly compressed sequence buffers, optionally compressing each
    /// buffer independently with PIVCO when `len >= 128` and PIVCO shrinks it by at least 10%.
    pub fn from_sequences(encoded_len: usize, seq: CompressedSequences) -> Self {
        let mut mask = 0u8;
        let (tokens, c0) = maybe_compress_seq_buf(seq.tokens);
        let (extra_ll, c1) = maybe_compress_seq_buf(seq.extra_ll);
        let (extra_ml, c2) = maybe_compress_seq_buf(seq.extra_ml);
        let (off_kinds, c3) = maybe_compress_seq_buf(seq.off_kinds);
        let (off_bytes, c4) = maybe_compress_seq_buf(seq.off_bytes);
        if c0 {
            mask |= 1 << 0;
        }
        if c1 {
            mask |= 1 << 1;
        }
        if c2 {
            mask |= 1 << 2;
        }
        if c3 {
            mask |= 1 << 3;
        }
        if c4 {
            mask |= 1 << 4;
        }
        Self {
            encoded_len,
            offset: 0,
            compressed_buffers_mask: mask,
            tokens,
            extra_ll,
            extra_ml,
            off_kinds,
            off_bytes,
        }
    }

    /// 5-bit mask indicating which sequence buffers are PIVCO-compressed.
    #[inline]
    pub fn compressed_buffers_mask(&self) -> u8 {
        self.compressed_buffers_mask
    }

    /// Total element length of the underlying LZ77 stream.
    #[inline]
    pub fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    /// Slice start offset within the decoded LZ77 stream.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Sequence token buffer.
    #[inline]
    pub fn tokens(&self) -> &BufferHandle {
        &self.tokens
    }

    /// Extended literal length buffer.
    #[inline]
    pub fn extra_ll(&self) -> &BufferHandle {
        &self.extra_ll
    }

    /// Extended match length buffer.
    #[inline]
    pub fn extra_ml(&self) -> &BufferHandle {
        &self.extra_ml
    }

    /// 2-bit packed offset kind buffer.
    #[inline]
    pub fn off_kinds(&self) -> &BufferHandle {
        &self.off_kinds
    }

    /// Raw `u8`/`u16` offset payload buffer.
    #[inline]
    pub fn off_bytes(&self) -> &BufferHandle {
        &self.off_bytes
    }

    /// Total byte length across all 5 sequence buffers.
    #[inline]
    pub fn sequence_bytes(&self) -> usize {
        self.tokens.len()
            + self.extra_ll.len()
            + self.extra_ml.len()
            + self.off_kinds.len()
            + self.off_bytes.len()
    }

    /// Returns `true` when all 5 sequence buffers reside on the host.
    #[inline]
    pub fn is_on_host(&self) -> bool {
        self.tokens.is_on_host()
            && self.extra_ll.is_on_host()
            && self.extra_ml.is_on_host()
            && self.off_kinds.is_on_host()
            && self.off_bytes.is_on_host()
    }

    /// Returns a host-resident view over all 5 decoded sequence buffers.
    pub(crate) fn host_sequences(&self) -> VortexResult<HostSequences> {
        let mask = self.compressed_buffers_mask;
        Ok(HostSequences {
            tokens: decompress_seq_buf(&self.tokens, (mask & (1 << 0)) != 0)?,
            extra_ll: decompress_seq_buf(&self.extra_ll, (mask & (1 << 1)) != 0)?,
            extra_ml: decompress_seq_buf(&self.extra_ml, (mask & (1 << 2)) != 0)?,
            off_kinds: decompress_seq_buf(&self.off_kinds, (mask & (1 << 3)) != 0)?,
            off_bytes: decompress_seq_buf(&self.off_bytes, (mask & (1 << 4)) != 0)?,
        })
    }

    /// Returns a sliced copy of [`ElemLZData`] for `range` within `0..len`.
    pub(crate) fn slice(&self, len: usize, range: Range<usize>) -> VortexResult<Self> {
        vortex_ensure!(
            range.end <= len,
            "ElemLZ slice range {:?} out of bounds for len {len}",
            range
        );
        let new_offset = self
            .offset
            .checked_add(range.start)
            .ok_or_else(|| vortex_err!("ElemLZ slice offset overflow"))?;
        Ok(Self {
            encoded_len: self.encoded_len,
            offset: new_offset,
            compressed_buffers_mask: self.compressed_buffers_mask,
            tokens: self.tokens.clone(),
            extra_ll: self.extra_ll.clone(),
            extra_ml: self.extra_ml.clone(),
            off_kinds: self.off_kinds.clone(),
            off_bytes: self.off_bytes.clone(),
        })
    }

    pub(crate) fn buffer(&self, idx: usize) -> BufferHandle {
        match idx {
            0 => self.tokens.clone(),
            1 => self.extra_ll.clone(),
            2 => self.extra_ml.clone(),
            3 => self.off_kinds.clone(),
            4 => self.off_bytes.clone(),
            _ => unreachable!("ElemLZ has 5 buffers, got index {idx}"),
        }
    }

    pub(crate) fn with_buffers(&self, buffers: &[BufferHandle]) -> VortexResult<Self> {
        vortex_ensure_eq!(
            buffers.len(),
            5,
            "ElemLZ expects 5 buffers, got {}",
            buffers.len()
        );
        Ok(Self {
            encoded_len: self.encoded_len,
            offset: self.offset,
            compressed_buffers_mask: self.compressed_buffers_mask,
            tokens: buffers[0].clone(),
            extra_ll: buffers[1].clone(),
            extra_ml: buffers[2].clone(),
            off_kinds: buffers[3].clone(),
            off_bytes: buffers[4].clone(),
        })
    }

    pub(crate) fn to_metadata(&self, num_literals: usize, has_validity: bool) -> ElemLZMetadata {
        ElemLZMetadata {
            encoded_len: self.encoded_len as u64,
            offset: self.offset as u64,
            num_literals: num_literals as u64,
            has_validity,
            compressed_buffers_mask: u32::from(self.compressed_buffers_mask),
        }
    }

    pub(crate) fn validate(
        &self,
        dtype: &DType,
        len: usize,
        literals: &ArrayRef,
        validity: &Validity,
    ) -> VortexResult<()> {
        vortex_ensure!(
            dtype.is_primitive(),
            "ElemLZArray requires a primitive dtype, got {dtype}"
        );
        let expected_lit_dtype = DType::Primitive(dtype.as_ptype(), Nullability::NonNullable);
        vortex_ensure_eq!(
            literals.dtype(),
            &expected_lit_dtype,
            "ElemLZArray literals child must have dtype {expected_lit_dtype}, got {}",
            literals.dtype()
        );
        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| vortex_err!("ElemLZ offset + len overflow"))?;
        vortex_ensure!(
            end <= self.encoded_len,
            "ElemLZ offset ({}) + len ({len}) exceeds encoded_len ({})",
            self.offset,
            self.encoded_len
        );
        if let Some(vlen) = validity.maybe_len() {
            vortex_ensure_eq!(
                vlen,
                len,
                "ElemLZArray validity length {vlen} does not match array len {len}"
            );
        }
        Ok(())
    }

    pub(crate) fn decompress(
        &self,
        literals: &PrimitiveArray,
        ptype: PType,
        len: usize,
        validity: Validity,
    ) -> VortexResult<PrimitiveArray> {
        let host = self.host_sequences()?;
        let seqs = host.as_view();
        let offset = self.offset;
        let target_len = offset + len;

        match_each_native_ptype!(ptype, |T| {
            let mut decoded = Vec::new();
            decompress_elem_lz_into::<T>(
                literals.as_slice::<T>(),
                &seqs,
                target_len,
                &mut decoded,
            )?;
            let slice_vec = if offset == 0 {
                decoded
            } else {
                decoded[offset..target_len].to_vec()
            };
            Ok(PrimitiveArray::new(Buffer::from(slice_vec), validity))
        })
    }

    pub(crate) fn scalar_at(
        &self,
        literals: &PrimitiveArray,
        dtype: &DType,
        index: usize,
    ) -> VortexResult<Scalar> {
        let host = self.host_sequences()?;
        let seqs = host.as_view();
        let target_len = self.offset + index + 1;
        let nullability = dtype.nullability();

        match_each_native_ptype!(dtype.as_ptype(), |T| {
            let mut decoded = Vec::new();
            decompress_elem_lz_into::<T>(
                literals.as_slice::<T>(),
                &seqs,
                target_len,
                &mut decoded,
            )?;
            let val: T = decoded[self.offset + index];
            Ok(Scalar::primitive::<T>(val, nullability))
        })
    }
}

pub(crate) struct HostSequences {
    tokens: ByteBuffer,
    extra_ll: ByteBuffer,
    extra_ml: ByteBuffer,
    off_kinds: ByteBuffer,
    off_bytes: ByteBuffer,
}

impl HostSequences {
    #[inline]
    pub(crate) fn as_view(&self) -> SequenceBuffers<'_> {
        SequenceBuffers {
            tokens: self.tokens.as_ref(),
            extra_ll: self.extra_ll.as_ref(),
            extra_ml: self.extra_ml.as_ref(),
            off_kinds: self.off_kinds.as_ref(),
            off_bytes: self.off_bytes.as_ref(),
        }
    }
}

impl Display for ElemLZData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "encoded_len: {}, offset: {}, compressed_mask: {:#07b}, seq_bytes: {}",
            self.encoded_len,
            self.offset,
            self.compressed_buffers_mask,
            self.sequence_bytes()
        )
    }
}

impl ArrayHash for ElemLZData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.encoded_len.hash(state);
        self.offset.hash(state);
        self.compressed_buffers_mask.hash(state);
        self.tokens.array_hash(state, accuracy);
        self.extra_ll.array_hash(state, accuracy);
        self.extra_ml.array_hash(state, accuracy);
        self.off_kinds.array_hash(state, accuracy);
        self.off_bytes.array_hash(state, accuracy);
    }
}

impl ArrayEq for ElemLZData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.encoded_len == other.encoded_len
            && self.offset == other.offset
            && self.compressed_buffers_mask == other.compressed_buffers_mask
            && self.tokens.array_eq(&other.tokens, accuracy)
            && self.extra_ll.array_eq(&other.extra_ll, accuracy)
            && self.extra_ml.array_eq(&other.extra_ml, accuracy)
            && self.off_kinds.array_eq(&other.off_kinds, accuracy)
            && self.off_bytes.array_eq(&other.off_bytes, accuracy)
    }
}

/// Extension methods on [`ElemLZArray`] and [`ArrayView<'_, ElemLZ>`].
pub trait ElemLZArrayExt: TypedArrayRef<ElemLZ> {
    /// Total element length of the underlying LZ77 stream.
    #[inline]
    fn encoded_len(&self) -> usize {
        ElemLZData::encoded_len(self)
    }

    /// Slice start offset within the decoded LZ77 stream.
    #[inline]
    fn offset(&self) -> usize {
        ElemLZData::offset(self)
    }

    /// Total byte length across all 5 sequence buffers.
    #[inline]
    fn sequence_bytes(&self) -> usize {
        ElemLZData::sequence_bytes(self)
    }

    /// Returns the validity of this array.
    #[inline]
    fn elem_lz_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<ElemLZ>> ElemLZArrayExt for T {}

fn encode_typed_with_mask<T: ToRawBits + Default>(
    slice: &[T],
    mask: &Mask,
) -> (Vec<T>, CompressedSequences) {
    match mask {
        Mask::AllTrue(_) => compress_elem_lz(slice),
        Mask::AllFalse(_) => {
            let zeros = vec![T::default(); slice.len()];
            compress_elem_lz(&zeros)
        }
        Mask::Values(mv) => {
            // Fill null slots with the preceding element so nulls extend RLE1 runs at zero
            // literal cost while preserving exact validity separately.
            let bits = mv.bit_buffer();
            let mut filled = Vec::with_capacity(slice.len());
            let mut prev = T::default();
            for (idx, &val) in slice.iter().enumerate() {
                if bits.value(idx) {
                    prev = val;
                    filled.push(val);
                } else {
                    filled.push(prev);
                }
            }
            compress_elem_lz(&filled)
        }
    }
}

impl ElemLZ {
    /// Constructs a validated [`ElemLZArray`] from its parts.
    pub fn try_new(
        dtype: DType,
        len: usize,
        data: ElemLZData,
        literals: ArrayRef,
        validity: Validity,
    ) -> VortexResult<ElemLZArray> {
        let slots = ElemLZSlots {
            literals,
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(ElemLZ, dtype, len, data, slots))
    }

    /// Encodes a [`PrimitiveArray`] into an [`ElemLZArray`] with uncompressed primitive literals.
    ///
    /// Callers (such as BtrBlocks) can recursively compress the `literals` child into any Vortex
    /// encoding (`PivcoArray`, `PivcoBytesArray`, `FoRArray`, `BitPackedArray`, etc.) and wrap
    /// with [`ElemLZ::try_new`].
    pub fn encode(array: &PrimitiveArray, ctx: &mut ExecutionCtx) -> VortexResult<ElemLZArray> {
        let dtype = array.dtype().clone();
        let len = array.len();
        let validity = array.validity()?;
        let (literals, data) = Self::encode_parts(array.as_view(), &validity, ctx)?;
        let out = Self::try_new(dtype, len, data, literals.into_array(), validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }

    /// Encodes a [`PrimitiveArray`] into `(literals_primitive, ElemLZData)` without wrapping into
    /// an [`ElemLZArray`], for cascading compressors that compress `literals` before assembly.
    pub fn encode_parts(
        array: ArrayView<'_, Primitive>,
        validity: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(PrimitiveArray, ElemLZData)> {
        let ptype = array.ptype();
        let len = array.len();
        let mask = validity.execute_mask(len, ctx)?;

        let (literals_prim, seq) = match_each_native_ptype!(ptype, |T| {
            let (lits, seq) = encode_typed_with_mask::<T>(array.as_slice::<T>(), &mask);
            let lit_arr = PrimitiveArray::new(Buffer::from(lits), Validity::NonNullable);
            (lit_arr, seq)
        });

        let data = ElemLZData::from_sequences(len, seq);
        Ok((literals_prim, data))
    }
}

impl VTable for ElemLZ {
    type TypedArrayData = ElemLZData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        elem_lz_id()
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), ElemLZSlots::COUNT);
        let view = ElemLZSlotsView::from_slots(slots);
        let validity = child_to_validity(view.validity_child, dtype.nullability());
        data.validate(dtype, len, view.literals, &validity)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        5
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        array.data().buffer(idx)
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("tokens".to_string()),
            1 => Some("extra_ll".to_string()),
            2 => Some("extra_ml".to_string()),
            3 => Some("off_kinds".to_string()),
            4 => Some("off_bytes".to_string()),
            _ => None,
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        let data = array.data().with_buffers(buffers)?;
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        ElemLZSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(array, ElemLZSlots::VALIDITY_CHILD);
        let view = array.as_view();
        let validity = Self::validity(view)?;
        let literals = view.literals().clone().execute::<PrimitiveArray>(ctx)?;
        let decoded =
            view.data()
                .decompress(&literals, view.dtype().as_ptype(), view.len(), validity)?;
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

impl ValidityVTable<ElemLZ> for ElemLZ {
    fn validity(array: ArrayView<'_, ElemLZ>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.slots()[ElemLZSlots::VALIDITY_CHILD].as_ref(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<ElemLZ> for ElemLZ {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, ElemLZ>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let literals = array.literals().clone().execute::<PrimitiveArray>(ctx)?;
        array.data().scalar_at(&literals, array.dtype(), index)
    }
}

// Keep unused import check clean when `PValue` is not needed directly.
const _: fn() -> Option<PValue> = || None;
