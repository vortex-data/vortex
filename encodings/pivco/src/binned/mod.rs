// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`Binned`]: DP-learned binned wavelet-tree float encoding (`vortex.binned`).
//!
//! Stores each float (`f16`, `f32`, `f64`) as a `u8` bin symbol in a [`Pivco`] child
//! (`bin_ids`, carrying the array's validity) plus 4-way interleaved per-block `raw_bits`
//! remainder streams. Uses an order-preserving float-to-uint bijection with optional
//! `FloatQuant` trailing-zero shift (`tz`), supporting zero-patch lossless compression,
//! fast branchless 4-way decode, block-skipping `Take`/`Filter`, and `OP-PHA` range `Compare`.

#![expect(clippy::cast_possible_truncation)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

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
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::scalar::Scalar;
use vortex_array::smallvec::smallvec;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ByteOptions;
use crate::Pivco;

pub mod codec;
mod compute;
mod plugin;
#[cfg(test)]
mod tests;

pub use codec::DEFAULT_BINNED_BLOCK_SIZE;
pub use codec::estimate_learned_f32_bpv;
pub use codec::estimate_learned_f64_bpv;

/// The serialized and in-memory [`ArrayId`] of [`Binned`] (`"vortex.binned"`).
pub fn binned_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.binned");
    *ID
}

/// Serialized protobuf metadata for a [`BinnedArray`].
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct BinnedMetadata {
    /// Element offset within the first block (`0..block_size`, `0` when empty).
    #[prost(uint32, tag = "1")]
    pub offset: u32,
    /// Rows per independently decodable block (`DEFAULT_BINNED_BLOCK_SIZE` = 8192).
    #[prost(uint32, tag = "2")]
    pub block_size: u32,
    /// `FloatQuant` trailing-zero shift (`0..=52` for f64, `0..=23` for f32, `0..=10` for f16).
    #[prost(uint32, tag = "3")]
    pub tz: u32,
    /// Sorted bin lower bounds in quantized ordered-uint space (`1..=128` entries).
    #[prost(fixed64, repeated, tag = "4")]
    pub lowers: Vec<u64>,
    /// Per-bin extra bit widths (`0..=64`, same length as `lowers`).
    #[prost(bytes = "vec", tag = "5")]
    pub ebits: Vec<u8>,
    /// Whether child 1 is a serialized validity bitmap array.
    #[prost(bool, tag = "6")]
    pub has_validity: bool,
    /// Forward-compatibility feature bitmask (unknown bits are rejected on read).
    #[prost(uint64, tag = "7")]
    pub features: u64,
}

/// A [`Binned`]-encoded Vortex array.
pub type BinnedArray = Array<Binned>;

/// Child slots of a [`BinnedArray`].
#[array_slots(Binned)]
pub struct BinnedSlots {
    /// Non-nullable `u8` bin symbol child (typically [`Pivco`]).
    #[slot(0)]
    pub bin_ids: ArrayRef,
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(1)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.binned` encoding.
#[derive(Clone, Debug)]
pub struct Binned;

/// Encoding-specific state and buffers for a [`BinnedArray`].
#[derive(Clone, Debug)]
pub struct BinnedData {
    offset: usize,
    block_size: usize,
    tz: u8,
    max_ebits: u8,
    lowers: Arc<[u64]>,
    ebits: Arc<[u8]>,
    raw_lane_offsets: BufferHandle,
    raw_bits: BufferHandle,
}

impl Display for BinnedData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "block_size: {}, offset: {}, tz: {}, bins: {}, max_ebits: {}",
            self.block_size,
            self.offset,
            self.tz,
            self.lowers.len(),
            self.max_ebits,
        )
    }
}

impl ArrayHash for BinnedData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.offset.hash(state);
        self.block_size.hash(state);
        self.tz.hash(state);
        self.lowers.hash(state);
        self.ebits.hash(state);
        self.raw_lane_offsets.array_hash(state, accuracy);
        self.raw_bits.array_hash(state, accuracy);
    }
}

impl ArrayEq for BinnedData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.offset == other.offset
            && self.block_size == other.block_size
            && self.tz == other.tz
            && self.lowers == other.lowers
            && self.ebits == other.ebits
            && self
                .raw_lane_offsets
                .array_eq(&other.raw_lane_offsets, accuracy)
            && self.raw_bits.array_eq(&other.raw_bits, accuracy)
    }
}

fn empty_aligned_u32() -> BufferHandle {
    BufferHandle::new_host(ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze())
}

impl BinnedData {
    /// Constructs [`BinnedData`] after checking basic metadata invariants.
    pub fn try_new(
        offset: usize,
        block_size: usize,
        tz: u8,
        lowers: Arc<[u64]>,
        ebits: Arc<[u8]>,
        raw_lane_offsets: BufferHandle,
        raw_bits: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(block_size > 0, "Binned block_size must be > 0");
        vortex_ensure!(
            offset < block_size,
            "Binned offset {offset} must be < block_size {block_size}"
        );
        vortex_ensure!(
            !lowers.is_empty() && lowers.len() <= 256,
            "Binned lowers len {} must be in 1..=256",
            lowers.len()
        );
        vortex_ensure_eq!(
            lowers.len(),
            ebits.len(),
            "Binned lowers and ebits lengths must match"
        );
        vortex_ensure!(
            lowers.windows(2).all(|w| w[0] < w[1]),
            "Binned lowers must be strictly increasing"
        );
        let mut max_ebits = 0u8;
        for &eb in ebits.iter() {
            vortex_ensure!(eb <= 64, "Binned ebits {eb} must be <= 64");
            max_ebits = max_ebits.max(eb);
        }
        Ok(Self {
            offset,
            block_size,
            tz,
            max_ebits,
            lowers,
            ebits,
            raw_lane_offsets,
            raw_bits,
        })
    }

    /// Element offset within the first block.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Rows per block.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// `FloatQuant` trailing-zero shift.
    #[inline]
    pub fn tz(&self) -> u8 {
        self.tz
    }

    /// Maximum extra bit width across all bins.
    #[inline]
    pub fn max_ebits(&self) -> u8 {
        self.max_ebits
    }

    /// Sorted bin lower bounds.
    #[inline]
    pub fn lowers(&self) -> &[u64] {
        &self.lowers
    }

    /// Per-bin extra bit widths.
    #[inline]
    pub fn ebits(&self) -> &[u8] {
        &self.ebits
    }

    /// Per-block `[u32; 4]` little-endian lane byte offsets into `raw_bits`.
    #[inline]
    pub fn raw_lane_offsets(&self) -> &BufferHandle {
        &self.raw_lane_offsets
    }

    /// Concatenated 4-way interleaved packed extra bits.
    #[inline]
    pub fn raw_bits(&self) -> &BufferHandle {
        &self.raw_bits
    }

    #[inline]
    pub(crate) fn is_on_host(&self) -> bool {
        self.raw_lane_offsets.is_on_host() && self.raw_bits.is_on_host()
    }

    pub(crate) fn build_luts(&self) -> ([u64; 256], [u8; 256], [u64; 256]) {
        let mut lo_lut = [0u64; 256];
        let mut eb_lut = [0u8; 256];
        let mut mask_lut = [0u64; 256];
        for i in 0..self.lowers.len() {
            lo_lut[i] = self.lowers[i];
            eb_lut[i] = self.ebits[i];
            mask_lut[i] = if self.ebits[i] == 64 {
                u64::MAX
            } else {
                (1u64 << self.ebits[i]) - 1
            };
        }
        (lo_lut, eb_lut, mask_lut)
    }

    pub(crate) fn to_metadata(&self, has_validity: bool) -> BinnedMetadata {
        BinnedMetadata {
            offset: self.offset as u32,
            block_size: self.block_size as u32,
            tz: u32::from(self.tz),
            lowers: self.lowers.to_vec(),
            ebits: self.ebits.to_vec(),
            has_validity,
            features: 0,
        }
    }
}

impl ValidityVTable<Binned> for Binned {
    fn validity(array: ArrayView<'_, Binned>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

impl VTable for Binned {
    type TypedArrayData = BinnedData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        binned_id()
    }

    fn validate(
        &self,
        data: &BinnedData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(
                dtype,
                DType::Primitive(
                    PType::F16 | PType::F32 | PType::F64 | PType::I64 | PType::U64,
                    _
                )
            ),
            "BinnedArray requires f16/f32/f64/i64/u64 dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            slots.len(),
            BinnedSlots::COUNT,
            "BinnedArray expects {} slots, got {}",
            BinnedSlots::COUNT,
            slots.len()
        );
        let ptype = dtype.as_ptype();
        vortex_ensure!(
            data.tz <= codec::max_tz_for(ptype),
            "Binned tz {} exceeds max {} for {ptype}",
            data.tz,
            codec::max_tz_for(ptype)
        );
        let slots_view = BinnedSlotsView::from_slots(slots);
        vortex_ensure_eq!(
            slots_view.bin_ids.dtype(),
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            "BinnedArray bin_ids must be non-nullable u8"
        );
        vortex_ensure_eq!(
            slots_view.bin_ids.len(),
            len,
            "BinnedArray bin_ids length must match array length"
        );
        if let Some(validity_child) = slots_view.validity_child {
            vortex_ensure!(
                dtype.is_nullable(),
                "Non-nullable BinnedArray cannot have a validity child"
            );
            vortex_ensure_eq!(validity_child.len(), len);
        }
        if let Some(pb) = slots_view.bin_ids.as_opt::<Pivco>()
            && len > 0
        {
            vortex_ensure_eq!(
                pb.data().block_size(),
                data.block_size,
                "BinnedArray block_size mismatch with Pivco child"
            );
            vortex_ensure_eq!(
                pb.data().offset(),
                data.offset,
                "BinnedArray offset mismatch with Pivco child"
            );
        }
        if len == 0 || data.max_ebits == 0 {
            vortex_ensure!(
                data.raw_lane_offsets.is_empty(),
                "BinnedArray raw_lane_offsets must be empty when len == 0 or max_ebits == 0"
            );
            vortex_ensure!(
                data.raw_bits.is_empty(),
                "BinnedArray raw_bits must be empty when len == 0 or max_ebits == 0"
            );
        } else {
            let end = data
                .offset
                .checked_add(len)
                .ok_or_else(|| vortex_err!("BinnedArray offset + len overflows usize"))?;
            let expected_blocks = end.div_ceil(data.block_size);
            let expected_entries = expected_blocks * 4 + 1;
            vortex_ensure_eq!(
                data.raw_lane_offsets.len(),
                expected_entries * 4,
                "BinnedArray raw_lane_offsets byte len mismatch"
            );
            vortex_ensure!(
                data.raw_bits.len() >= 16,
                "BinnedArray raw_bits must include 16B trailing slack"
            );
            if data.is_on_host() {
                let offs_bytes = data.raw_lane_offsets.as_host().as_ref();
                let max_valid_end = data.raw_bits.len() - 16;
                let mut prev = 0usize;
                for idx in 0..expected_entries {
                    let o = u32::from_le_bytes([
                        offs_bytes[idx * 4],
                        offs_bytes[idx * 4 + 1],
                        offs_bytes[idx * 4 + 2],
                        offs_bytes[idx * 4 + 3],
                    ]) as usize;
                    vortex_ensure!(
                        o >= prev && o <= max_valid_end,
                        "BinnedArray raw_lane_offsets[{idx}]={o} out of bounds (prev={prev}, max={max_valid_end})"
                    );
                    prev = o;
                }
            }
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        2
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => array.data().raw_lane_offsets.clone(),
            1 => array.data().raw_bits.clone(),
            _ => vortex_panic!("BinnedArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("raw_lane_offsets".to_string()),
            1 => Some("raw_bits".to_string()),
            _ => None,
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure_eq!(buffers.len(), 2);
        let mut data = array.data().clone();
        data.raw_lane_offsets = buffers[0].clone();
        data.raw_bits = buffers[1].clone();
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            smallvec![
                Some(array.bin_ids().clone()),
                array.validity_child().cloned(),
            ],
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        BinnedSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let decoded = decode_binned(array.as_view(), ctx)?;
        Ok(ExecutionResult::done(decoded))
    }
}

impl OperationsVTable<Binned> for Binned {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let len = array.len();
        vortex_ensure!(index < len, "Binned index {index} out of bounds for {len}");
        let dtype = array.dtype();
        let validity = Binned::validity(array)?;
        if !validity.execute_is_valid(index, ctx)? {
            return Ok(Scalar::null(dtype.clone()));
        }
        let data = array.data();
        let ptype = dtype.as_ptype();
        let nullability = dtype.nullability();

        if data.max_ebits == 0 {
            let sym_scalar = array.bin_ids().execute_scalar(index, ctx)?;
            let sym = sym_scalar
                .as_primitive()
                .typed_value::<u8>()
                .ok_or_else(|| vortex_err!("Binned bin_ids scalar unexpectedly null"))?;
            let q = data.lowers[usize::from(sym)];
            return Ok(ordered_to_scalar(q, ptype, data.tz, nullability));
        }

        // Decode only the single block containing `offset + index`.
        let abs_pos = data.offset + index;
        let target_block = abs_pos / data.block_size;
        let in_block_pos = abs_pos % data.block_size;

        let (lo_lut, eb_lut, mask_lut) = data.build_luts();
        let lane_offs_host = data.raw_lane_offsets.try_to_host_sync()?;
        let raw_bits_host = data.raw_bits.try_to_host_sync()?;

        let mut found_q: Option<u64> = None;
        if let Some(pb) = array.bin_ids().as_opt::<Pivco>() {
            pb.data().for_each_selected_block(
                len,
                |b, _, _| b == target_block,
                |b, _, syms| {
                    let offs = codec::read_lane_offsets(lane_offs_host.as_slice(), b);
                    let mut scratch = vec![0u64; syms.len()];
                    codec::unpack_block_4way_u64(
                        syms,
                        offs,
                        raw_bits_host.as_slice(),
                        &lo_lut,
                        &eb_lut,
                        &mask_lut,
                        data.max_ebits,
                        &mut scratch,
                    );
                    found_q = Some(scratch[in_block_pos]);
                },
            )?;
        } else {
            let prim = decode_binned(array, ctx)?;
            return prim.as_array().execute_scalar(index, ctx);
        }
        let q = found_q.ok_or_else(|| vortex_err!("Binned block {target_block} not found"))?;
        Ok(ordered_to_scalar(q, ptype, data.tz, nullability))
    }
}

pub(crate) fn ordered_to_scalar(q: u64, ptype: PType, tz: u8, nullability: Nullability) -> Scalar {
    match ptype {
        PType::F64 => {
            let width_mask = u64::MAX >> tz;
            let top_bit = 1u64 << (63 - tz);
            let v = if tz == 0 {
                codec::ordered_to_f64_tz0(q)
            } else {
                codec::ordered_quant_to_f64(q, tz, width_mask, top_bit)
            };
            Scalar::primitive(v, nullability)
        }
        PType::F32 => {
            let width_mask = u32::MAX >> tz;
            let top_bit = 1u32 << (31 - tz);
            let v = codec::ordered_quant_to_f32(q, tz, width_mask, top_bit);
            Scalar::primitive(v, nullability)
        }
        PType::F16 => {
            let width_mask = u16::MAX >> tz;
            let top_bit = 1u16 << (15 - tz);
            let v = codec::ordered_quant_to_f16(q, tz, width_mask, top_bit);
            Scalar::primitive(v, nullability)
        }
        PType::I64 => Scalar::primitive((q ^ (1u64 << 63)) as i64, nullability),
        PType::U64 => Scalar::primitive(q, nullability),
        other => vortex_panic!("Binned unsupported ptype {other}"),
    }
}

/// Decodes a [`BinnedArray`] into a canonical [`PrimitiveArray`].
pub(crate) fn decode_binned(
    array: ArrayView<'_, Binned>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let len = array.len();
    let ptype = array.dtype().as_ptype();
    let validity = Binned::validity(array)?;
    if len == 0 {
        return Ok(match ptype {
            PType::F64 => PrimitiveArray::new(Buffer::<f64>::empty(), validity),
            PType::F32 => PrimitiveArray::new(Buffer::<f32>::empty(), validity),
            PType::F16 => PrimitiveArray::new(Buffer::<f16>::empty(), validity),
            PType::I64 => PrimitiveArray::new(Buffer::<i64>::empty(), validity),
            PType::U64 => PrimitiveArray::new(Buffer::<u64>::empty(), validity),
            other => vortex_bail!("Binned unsupported ptype {other}"),
        });
    }

    let data = array.data();
    let (lo_lut, eb_lut, mask_lut) = data.build_luts();
    let lane_offs_host = data.raw_lane_offsets.try_to_host_sync()?;
    let raw_bits_host = data.raw_bits.try_to_host_sync()?;
    let lane_offs = lane_offs_host.as_slice();
    let raw_bits = raw_bits_host.as_slice();
    let offset = data.offset;
    let max_ebits = data.max_ebits;
    let tz = data.tz;

    // Fast path: `bin_ids` is a `PivcoArray` -> L1-resident block-by-block fused decode!
    if let Some(pb) = array.bin_ids().as_opt::<Pivco>() {
        match ptype {
            PType::F64 => {
                let mut out = BufferMut::<f64>::with_capacity_in(len, ctx.allocator().clone());
                // SAFETY: Every element in `0..len` is written below before `freeze()`.
                unsafe { out.set_len(len) };
                let out_slice = out.as_mut_slice();
                let mut written = 0usize;
                let mut block_scratch = Vec::new();

                pb.data().for_each_block(len, |b, syms| {
                    let blen = syms.len();
                    let in_start = if b == 0 { offset } else { 0 };
                    let remaining = len - written;
                    let in_end = (in_start + remaining).min(blen);
                    let copy_len = in_end - in_start;
                    let offs = if max_ebits == 0 {
                        [0; 4]
                    } else {
                        codec::read_lane_offsets(lane_offs, b)
                    };

                    if in_start == 0 && copy_len == blen {
                        codec::unpack_block_4way_f64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            tz,
                            &mut out_slice[written..written + blen],
                        );
                    } else {
                        block_scratch.resize(blen, 0.0f64);
                        codec::unpack_block_4way_f64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            tz,
                            &mut block_scratch[..blen],
                        );
                        out_slice[written..written + copy_len]
                            .copy_from_slice(&block_scratch[in_start..in_end]);
                    }
                    written += copy_len;
                })?;
                return Ok(PrimitiveArray::new(out.freeze(), validity));
            }
            PType::F32 => {
                let width_mask = u32::MAX >> tz;
                let top_bit = 1u32 << (31 - tz);
                let mut out = BufferMut::<f32>::with_capacity_in(len, ctx.allocator().clone());
                unsafe { out.set_len(len) };
                let out_slice = out.as_mut_slice();
                let mut written = 0usize;
                let mut scratch_u64 = Vec::new();

                pb.data().for_each_block(len, |b, syms| {
                    let blen = syms.len();
                    let in_start = if b == 0 { offset } else { 0 };
                    let remaining = len - written;
                    let in_end = (in_start + remaining).min(blen);
                    let copy_len = in_end - in_start;
                    let offs = if max_ebits == 0 {
                        [0; 4]
                    } else {
                        codec::read_lane_offsets(lane_offs, b)
                    };
                    scratch_u64.resize(blen, 0);
                    codec::unpack_block_4way_u64(
                        syms,
                        offs,
                        raw_bits,
                        &lo_lut,
                        &eb_lut,
                        &mask_lut,
                        max_ebits,
                        &mut scratch_u64[..blen],
                    );
                    for (dst, &q) in out_slice[written..written + copy_len]
                        .iter_mut()
                        .zip(&scratch_u64[in_start..in_end])
                    {
                        *dst = codec::ordered_quant_to_f32(q, tz, width_mask, top_bit);
                    }
                    written += copy_len;
                })?;
                return Ok(PrimitiveArray::new(out.freeze(), validity));
            }
            PType::F16 => {
                let width_mask = u16::MAX >> tz;
                let top_bit = 1u16 << (15 - tz);
                let mut out = BufferMut::<f16>::with_capacity_in(len, ctx.allocator().clone());
                unsafe { out.set_len(len) };
                let out_slice = out.as_mut_slice();
                let mut written = 0usize;
                let mut scratch_u64 = Vec::new();

                pb.data().for_each_block(len, |b, syms| {
                    let blen = syms.len();
                    let in_start = if b == 0 { offset } else { 0 };
                    let remaining = len - written;
                    let in_end = (in_start + remaining).min(blen);
                    let copy_len = in_end - in_start;
                    let offs = if max_ebits == 0 {
                        [0; 4]
                    } else {
                        codec::read_lane_offsets(lane_offs, b)
                    };
                    scratch_u64.resize(blen, 0);
                    codec::unpack_block_4way_u64(
                        syms,
                        offs,
                        raw_bits,
                        &lo_lut,
                        &eb_lut,
                        &mask_lut,
                        max_ebits,
                        &mut scratch_u64[..blen],
                    );
                    for (dst, &q) in out_slice[written..written + copy_len]
                        .iter_mut()
                        .zip(&scratch_u64[in_start..in_end])
                    {
                        *dst = codec::ordered_quant_to_f16(q, tz, width_mask, top_bit);
                    }
                    written += copy_len;
                })?;
                return Ok(PrimitiveArray::new(out.freeze(), validity));
            }
            PType::I64 => {
                let mut out = BufferMut::<i64>::with_capacity_in(len, ctx.allocator().clone());
                unsafe { out.set_len(len) };
                let out_slice = out.as_mut_slice();
                let mut written = 0usize;
                let mut block_scratch = Vec::new();
                pb.data().for_each_block(len, |b, syms| {
                    let blen = syms.len();
                    let in_start = if b == 0 { offset } else { 0 };
                    let remaining = len - written;
                    let in_end = (in_start + remaining).min(blen);
                    let copy_len = in_end - in_start;
                    let offs = if max_ebits == 0 {
                        [0; 4]
                    } else {
                        codec::read_lane_offsets(lane_offs, b)
                    };
                    if in_start == 0 && copy_len == blen {
                        codec::unpack_block_4way_i64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            &mut out_slice[written..written + blen],
                        );
                    } else {
                        block_scratch.resize(blen, 0i64);
                        codec::unpack_block_4way_i64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            &mut block_scratch[..blen],
                        );
                        out_slice[written..written + copy_len]
                            .copy_from_slice(&block_scratch[in_start..in_end]);
                    }
                    written += copy_len;
                })?;
                return Ok(PrimitiveArray::new(out.freeze(), validity));
            }
            PType::U64 => {
                let mut out = BufferMut::<u64>::with_capacity_in(len, ctx.allocator().clone());
                unsafe { out.set_len(len) };
                let out_slice = out.as_mut_slice();
                let mut written = 0usize;
                let mut block_scratch = Vec::new();
                pb.data().for_each_block(len, |b, syms| {
                    let blen = syms.len();
                    let in_start = if b == 0 { offset } else { 0 };
                    let remaining = len - written;
                    let in_end = (in_start + remaining).min(blen);
                    let copy_len = in_end - in_start;
                    let offs = if max_ebits == 0 {
                        [0; 4]
                    } else {
                        codec::read_lane_offsets(lane_offs, b)
                    };
                    if in_start == 0 && copy_len == blen {
                        codec::unpack_block_4way_u64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            &mut out_slice[written..written + blen],
                        );
                    } else {
                        block_scratch.resize(blen, 0u64);
                        codec::unpack_block_4way_u64(
                            syms,
                            offs,
                            raw_bits,
                            &lo_lut,
                            &eb_lut,
                            &mask_lut,
                            max_ebits,
                            &mut block_scratch[..blen],
                        );
                        out_slice[written..written + copy_len]
                            .copy_from_slice(&block_scratch[in_start..in_end]);
                    }
                    written += copy_len;
                })?;
                return Ok(PrimitiveArray::new(out.freeze(), validity));
            }
            other => vortex_bail!("Binned unsupported ptype {other}"),
        }
    }

    // Generic fallback when `bin_ids` is any other `u8` Vortex array (requires offset == 0).
    vortex_ensure!(
        offset == 0 || max_ebits == 0,
        "Binned with non-Pivco bin_ids and non-zero offset is unsupported"
    );
    let sym_prim = array.bin_ids().clone().execute::<PrimitiveArray>(ctx)?;
    let syms_all = sym_prim.as_slice::<u8>();
    let block_size = data.block_size;

    match ptype {
        PType::F64 => {
            let mut out = vec![0.0f64; len];
            for (b, (syms, dst)) in syms_all
                .chunks(block_size)
                .zip(out.chunks_mut(block_size))
                .enumerate()
            {
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                codec::unpack_block_4way_f64(
                    syms, offs, raw_bits, &lo_lut, &eb_lut, &mask_lut, max_ebits, tz, dst,
                );
            }
            Ok(PrimitiveArray::new(Buffer::from(out), validity))
        }
        PType::F32 => {
            let width_mask = u32::MAX >> tz;
            let top_bit = 1u32 << (31 - tz);
            let mut out = vec![0.0f32; len];
            let mut scratch = vec![0u64; block_size];
            for (b, (syms, dst)) in syms_all
                .chunks(block_size)
                .zip(out.chunks_mut(block_size))
                .enumerate()
            {
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..syms.len()],
                );
                for (d, &q) in dst.iter_mut().zip(&scratch[..syms.len()]) {
                    *d = codec::ordered_quant_to_f32(q, tz, width_mask, top_bit);
                }
            }
            Ok(PrimitiveArray::new(Buffer::from(out), validity))
        }
        PType::F16 => {
            let width_mask = u16::MAX >> tz;
            let top_bit = 1u16 << (15 - tz);
            let mut out = vec![f16::ZERO; len];
            let mut scratch = vec![0u64; block_size];
            for (b, (syms, dst)) in syms_all
                .chunks(block_size)
                .zip(out.chunks_mut(block_size))
                .enumerate()
            {
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..syms.len()],
                );
                for (d, &q) in dst.iter_mut().zip(&scratch[..syms.len()]) {
                    *d = codec::ordered_quant_to_f16(q, tz, width_mask, top_bit);
                }
            }
            Ok(PrimitiveArray::new(Buffer::from(out), validity))
        }
        PType::I64 => {
            let mut out = vec![0i64; len];
            for (b, (syms, dst)) in syms_all
                .chunks(block_size)
                .zip(out.chunks_mut(block_size))
                .enumerate()
            {
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                codec::unpack_block_4way_i64(
                    syms, offs, raw_bits, &lo_lut, &eb_lut, &mask_lut, max_ebits, dst,
                );
            }
            Ok(PrimitiveArray::new(Buffer::from(out), validity))
        }
        PType::U64 => {
            let mut out = vec![0u64; len];
            for (b, (syms, dst)) in syms_all
                .chunks(block_size)
                .zip(out.chunks_mut(block_size))
                .enumerate()
            {
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                codec::unpack_block_4way_u64(
                    syms, offs, raw_bits, &lo_lut, &eb_lut, &mask_lut, max_ebits, dst,
                );
            }
            Ok(PrimitiveArray::new(Buffer::from(out), validity))
        }
        other => vortex_bail!("Binned unsupported ptype {other}"),
    }
}

impl Binned {
    /// Constructs a validated [`BinnedArray`].
    pub fn try_new(
        dtype: DType,
        len: usize,
        data: BinnedData,
        bin_ids: ArrayRef,
        validity: Validity,
    ) -> VortexResult<BinnedArray> {
        Array::try_from_parts(ArrayParts::new(
            Binned,
            dtype,
            len,
            data,
            smallvec![Some(bin_ids), validity_to_child(&validity, len)],
        ))
    }

    /// Encodes a float [`PrimitiveArray`] (`f16`, `f32`, or `f64`) using DP-learned bins +
    /// 4-way interleaved `raw_bits` + [`Pivco`] wavelet-tree `bin_ids` (auto-selecting
    /// `OP-PHA` when within `0.02 bpv` of `PHA`, otherwise `PHA`).
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_inner(array, None, ctx)
    }

    /// Encodes a float [`PrimitiveArray`] with explicit [`ByteOptions`] for the `bin_ids` child.
    pub fn encode_with_options(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_inner(array, Some(opts), ctx)
    }

    fn encode_inner(
        array: ArrayView<'_, Primitive>,
        explicit_opts: Option<ByteOptions>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        let block_size = explicit_opts
            .map(|o| o.block_size)
            .filter(|&bs| bs > 0)
            .unwrap_or(DEFAULT_BINNED_BLOCK_SIZE);
        let dtype = array.dtype().clone();
        let len = array.len();
        let validity = array.validity()?;
        let mask = validity.execute_mask(len, ctx)?;

        let parts = match array.ptype() {
            PType::F64 => codec::encode_f64_learned(array.as_slice::<f64>(), &mask, block_size),
            PType::F32 => codec::encode_f32_learned(array.as_slice::<f32>(), &mask, block_size),
            PType::F16 => codec::encode_f16_learned(array.as_slice::<f16>(), &mask, block_size),
            PType::I64 => codec::encode_i64_learned(array.as_slice::<i64>(), &mask, block_size),
            PType::U64 => codec::encode_u64_learned(array.as_slice::<u64>(), &mask, block_size),
            other => vortex_bail!("Binned::encode requires f16/f32/f64/i64/u64 ptype, got {other}"),
        };

        let opts = match explicit_opts {
            Some(o) if o.block_size > 0 => o,
            Some(o) => o.with_block_size(block_size),
            None => codec::choose_auto_byte_options(&parts.syms, block_size),
        };

        // `bin_ids` is always NonNullable so `Pivco::fill_nulls` never rewrites null symbols
        // (which would desync `raw_bits` bit offsets when modal `ebits != ebits[0]`).
        let sym_prim = PrimitiveArray::new(Buffer::from(parts.syms), Validity::NonNullable);
        let bin_ids = Pivco::encode_with_options(sym_prim.as_view(), opts, ctx)?.into_array();

        let raw_lane_offsets = if parts.raw_lane_offsets.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                &parts.raw_lane_offsets,
                Alignment::of::<u32>(),
            ))
        };
        let raw_bits = if parts.raw_bits.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::from(parts.raw_bits))
        };

        let data = BinnedData::try_new(
            0,
            block_size,
            parts.tz,
            Arc::from(parts.lowers),
            Arc::from(parts.ebits),
            raw_lane_offsets,
            raw_bits,
        )?;
        let out = Self::try_new(dtype, len, data, bin_ids, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }
}

/// Registers the `vortex.binned` encoding plugin, slice rule, and filter/take/compare kernels.
pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    use vortex_array::ArrayVTable as _;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::Filter;
    use vortex_array::arrays::Slice;
    use vortex_array::arrays::dict::TakeExecuteAdaptor;
    use vortex_array::arrays::filter::FilterExecuteAdaptor;
    use vortex_array::arrays::slice::SliceReduceAdaptor;
    use vortex_array::optimizer::kernels::ArrayKernelsExt as _;
    use vortex_array::scalar_fn::ScalarFnVTable as _;
    use vortex_array::scalar_fn::builtin::compare::Compare;
    use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
    use vortex_array::session::SessionRegisterExt as _;

    session.register_array(Binned, Binned);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Binned, const { &SliceReduceAdaptor(Binned) });
    kernels.register_execute_parent_kernel(Filter.id(), Binned, FilterExecuteAdaptor(Binned));
    kernels.register_execute_parent_kernel(Dict.id(), Binned, TakeExecuteAdaptor(Binned));
    kernels.register_execute_parent_kernel(Compare.id(), Binned, CompareExecuteAdaptor(Binned));
}
