// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`Pow2Bin`] array definition, [`Pow2BinData`] encapsulated operations, [`VTable`],
//! [`ValidityVTable`], and [`OperationsVTable`].

#![expect(clippy::cast_possible_truncation)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;

use num_traits::AsPrimitive;
use pivco::BlockReader;
use pivco::DEFAULT_BLOCK_SHIFT;
use pivco::DecodeWorkspace;
use pivco::EMPTY_TREE_BYTES;
use pivco::IntTree;
use pivco::MAX_BLOCK_SHIFT;
use pivco::MIN_BLOCK_SHIFT;
use pivco::PivcoBlockOffset;
use pivco::PivcoOptions;
use pivco::PivcoTree;
use pivco::RankPredicate;
use pivco::block_header_stride;
use pivco::compute_tree_max_ebits;
use pivco::encode_pow2_bin;
use pivco::encode_primitive_slice;
use pivco::max_nonneg_u64;
use pivco::sym_max_value;
use pivco::validate_block_headers;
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
use vortex_array::arrays::PrimitiveArray;
use vortex_array::block::BlockBuf;
use vortex_array::block::BlockOut;
use vortex_array::block::BlockSource;
use vortex_array::block::BlockValidity;
use vortex_array::block::BlockValue;
use vortex_array::block::OutputBlockSource;
use vortex_array::block::SourceBlock;
use vortex_array::block::Written;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::require_validity;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Alignment;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

fn map_pivco_err(e: pivco::Error) -> vortex_error::VortexError {
    vortex_err!("{e}")
}

/// The serialized and in-memory [`ArrayId`] of [`Pow2Bin`] (`"vortex.pow2bin"`).
pub fn pow2bin_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.pow2bin");
    *ID
}

/// Serialized protobuf metadata for a [`Pow2BinArray`].
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct Pow2BinMetadata {
    /// Element offset within the first block (`0..block_values`, or `0` when empty).
    #[prost(uint32, tag = "1")]
    pub offset: u32,
    /// Encoded element count of the final block (`1..=block_values`, or `0` when empty).
    #[prost(uint32, tag = "2")]
    pub last_block_len: u32,
    /// `log2(block_values)` in `10..=13` (`1,024..=8,192`); values outside this range (including `0`) are rejected on read.
    #[prost(uint32, tag = "3")]
    pub block_shift: u32,
    /// Compact serialized `PivcoTree` pre-order opcodes.
    #[prost(bytes, tag = "4")]
    pub tree_bytes: Vec<u8>,
    /// Whether child 0 is a serialized validity bitmap array.
    #[prost(bool, tag = "5")]
    pub has_validity: bool,
}

/// A [`Pow2Bin`]-encoded Vortex array.
pub type Pow2BinArray = Array<Pow2Bin>;

/// Child slots of a [`Pow2BinArray`].
#[array_slots(Pow2Bin)]
pub struct Pow2BinSlots {
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.pow2bin` encoding.
#[derive(Clone, Debug)]
pub struct Pow2Bin;

/// Encoding-specific state and buffers for a [`Pow2BinArray`].
#[derive(Clone, Debug)]
pub struct Pow2BinData {
    block_shift: u8,
    offset: u16,
    last_block_len: u16,
    tree_base_offset: u32,
    raw_base_word_offset: u32,
    has_extra_bits: bool,
    max_ebits: u8,
    tree: Arc<IntTree>,
    tree_bytes: Arc<[u8]>,
    block_headers: BufferHandle,
    tree_payload: BufferHandle,
    raw_bits: BufferHandle,
}

/// Result of evaluating a direct spine-walking constant comparison on [`Pow2BinData`].
pub(crate) enum ConstantCompareResult {
    /// Constant boolean result for all valid elements.
    Constant(bool),
    /// Per-element packed bitmap result.
    Bits(BitBuffer),
}

/// Host-pinned reusable multi-block decoder for a [`Pow2BinData`] chunk.
pub(crate) struct PivcoBlockDecoder<'a> {
    reader: BlockReader<'a>,
    ws: DecodeWorkspace,
}

impl<'a> PivcoBlockDecoder<'a> {
    fn new(reader: BlockReader<'a>) -> Self {
        let ws = DecodeWorkspace::for_tree(reader.tree, reader.block_values());
        Self { reader, ws }
    }

    /// Decodes elements `[in_block_start..in_block_end)` of `block_idx` directly into `dst_slice`,
    /// applying `map_out` to each reconstructed `u64` value in register.
    #[inline]
    pub(crate) fn decode_range_into<Out, F>(
        &mut self,
        block_idx: usize,
        in_block_start: usize,
        in_block_end: usize,
        dst_slice: &mut [MaybeUninit<Out>],
        map_out: F,
    ) -> VortexResult<()>
    where
        Out: Copy,
        F: Copy + Fn(u64) -> Out,
    {
        self.reader
            .decode_range_into(
                block_idx,
                in_block_start,
                in_block_end,
                &mut self.ws,
                dst_slice,
                map_out,
            )
            .map_err(map_pivco_err)
    }

    /// Decodes a single element `(block_idx, pos_in_block)` via top-down `O(depth)` point access.
    #[inline]
    pub(crate) fn decode_value_at(
        &self,
        block_idx: usize,
        pos_in_block: usize,
    ) -> VortexResult<u64> {
        self.reader
            .decode_value_at(block_idx, pos_in_block)
            .map_err(map_pivco_err)
    }
}

impl Display for Pow2BinData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "order_preserving: {}, block_shift: {}, offset: {}, last_block_len: {}, extra_bits: {}, leaves: {}",
            self.tree.is_order_preserving(),
            self.block_shift,
            self.offset,
            self.last_block_len,
            self.has_extra_bits,
            self.tree.rank_to_sym().len()
        )
    }
}

impl ArrayHash for Pow2BinData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.block_shift.hash(state);
        self.offset.hash(state);
        self.last_block_len.hash(state);
        self.tree_base_offset.hash(state);
        self.raw_base_word_offset.hash(state);
        self.has_extra_bits.hash(state);
        self.tree_bytes.hash(state);
        self.block_headers.array_hash(state, accuracy);
        self.tree_payload.array_hash(state, accuracy);
        self.raw_bits.array_hash(state, accuracy);
    }
}

impl ArrayEq for Pow2BinData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.block_shift == other.block_shift
            && self.offset == other.offset
            && self.last_block_len == other.last_block_len
            && self.tree_base_offset == other.tree_base_offset
            && self.raw_base_word_offset == other.raw_base_word_offset
            && self.has_extra_bits == other.has_extra_bits
            && self.tree_bytes == other.tree_bytes
            && self.block_headers.array_eq(&other.block_headers, accuracy)
            && self.tree_payload.array_eq(&other.tree_payload, accuracy)
            && self.raw_bits.array_eq(&other.raw_bits, accuracy)
    }
}

/// Number of `2^block_shift`-element blocks spanned by `offset + len` elements (`0` when `len == 0`),
/// rejecting `offset + len` overflow on malformed inputs.
#[inline]
pub(crate) fn checked_num_blocks_for(
    block_shift: u8,
    offset: u16,
    len: usize,
) -> VortexResult<usize> {
    if len == 0 {
        Ok(0)
    } else {
        let total = usize::from(offset).checked_add(len).ok_or_else(|| {
            vortex_err!("Pow2Bin offset ({offset}) + len ({len}) overflows usize")
        })?;
        Ok(total.div_ceil(1usize << block_shift))
    }
}

/// Number of `2^block_shift`-element blocks spanned by `offset + len` elements (`0` when `len == 0`).
#[inline]
pub(crate) fn num_blocks_for(block_shift: u8, offset: u16, len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (usize::from(offset) + len).div_ceil(1usize << block_shift)
    }
}

impl Pow2BinData {
    /// Constructs [`Pow2BinData`] from validated components and a compiled [`PivcoTree`].
    ///
    /// `has_extra_bits`, `max_ebits`, and `tree_bytes` are derived directly from `tree` so
    /// in-memory state and wire metadata can never disagree.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        block_shift: u8,
        offset: u16,
        last_block_len: u16,
        tree_base_offset: u32,
        raw_base_word_offset: u32,
        tree: Arc<IntTree>,
        block_headers: BufferHandle,
        tree_payload: BufferHandle,
        raw_bits: BufferHandle,
    ) -> VortexResult<Self> {
        let tree_bytes: Arc<[u8]> = Arc::from(tree.to_bytes());
        Self::try_new_with_cached_tree_bytes(
            block_shift,
            offset,
            last_block_len,
            tree_base_offset,
            raw_base_word_offset,
            tree,
            tree_bytes,
            block_headers,
            tree_payload,
            raw_bits,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn try_new_with_cached_tree_bytes(
        block_shift: u8,
        offset: u16,
        last_block_len: u16,
        tree_base_offset: u32,
        raw_base_word_offset: u32,
        tree: Arc<IntTree>,
        tree_bytes: Arc<[u8]>,
        block_headers: BufferHandle,
        tree_payload: BufferHandle,
        raw_bits: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
            "Pow2Bin block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
        );
        let block_values = 1usize << block_shift;
        vortex_ensure!(
            usize::from(offset) < block_values,
            "Pow2Bin offset must be < {block_values}, got {offset}"
        );
        vortex_ensure!(
            usize::from(last_block_len) <= block_values,
            "Pow2Bin last_block_len must be <= {block_values}, got {last_block_len}"
        );
        let max_ebits = compute_tree_max_ebits(&tree);
        let has_extra_bits = max_ebits > 0;
        Ok(Self {
            block_shift,
            offset,
            last_block_len,
            tree_base_offset,
            raw_base_word_offset,
            has_extra_bits,
            max_ebits,
            tree,
            tree_bytes,
            block_headers,
            tree_payload,
            raw_bits,
        })
    }

    /// Returns `true` iff all three payload buffers (`block_headers`, `tree_payload`, `raw_bits`)
    /// are currently resident on host memory.
    #[inline]
    pub(crate) fn is_on_host(&self) -> bool {
        self.block_headers.is_on_host()
            && self.tree_payload.is_on_host()
            && self.raw_bits.is_on_host()
    }

    pub(crate) fn validate(
        &self,
        dtype: &DType,
        len: usize,
        validity: &Validity,
    ) -> VortexResult<()> {
        vortex_ensure!(
            dtype.is_int(),
            "Pow2BinArray requires an integer dtype, got {dtype}"
        );
        let ptype = dtype.as_ptype();
        let max_val = max_nonneg_u64((ptype.byte_width() * 8) as u8, ptype.is_signed_int())
            .ok_or_else(|| vortex_err!("Pow2BinArray requires an integer dtype, got {dtype}"))?;
        for &sym in self.tree.rank_to_sym() {
            let sym_max = sym_max_value(sym);
            vortex_ensure!(
                sym_max <= max_val,
                "PivcoTree symbol {sym} (max value {sym_max}) exceeds {dtype} non-negative bound {max_val}"
            );
        }

        vortex_ensure_eq!(dtype.nullability(), validity.nullability());
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(
                validity_len,
                len,
                "Pow2BinArray validity length must match array length"
            );
        }
        let block_values = 1usize << self.block_shift;
        vortex_ensure!(
            usize::from(self.offset) < block_values,
            "Pow2BinArray offset {} must be < {block_values}",
            self.offset
        );

        let expected_blocks = checked_num_blocks_for(self.block_shift, self.offset, len)?;
        if len == 0 {
            vortex_ensure_eq!(self.offset, 0, "Empty Pow2BinArray must have offset 0");
            vortex_ensure_eq!(
                self.last_block_len,
                0,
                "Empty Pow2BinArray must have last_block_len 0"
            );
            vortex_ensure_eq!(
                self.tree_base_offset,
                0,
                "Empty Pow2BinArray must have tree_base_offset 0"
            );
            vortex_ensure_eq!(
                self.raw_base_word_offset,
                0,
                "Empty Pow2BinArray must have raw_base_word_offset 0"
            );
            vortex_ensure!(
                self.block_headers.is_empty(),
                "Empty Pow2BinArray must have empty block_headers"
            );
            vortex_ensure!(
                self.tree_payload.is_empty(),
                "Empty Pow2BinArray must have empty tree_payload"
            );
            vortex_ensure!(
                self.raw_bits.is_empty(),
                "Empty Pow2BinArray must have empty raw_bits"
            );
            return Ok(());
        }

        vortex_ensure!(
            self.last_block_len >= 1 && usize::from(self.last_block_len) <= block_values,
            "Pow2BinArray last_block_len {} must be in 1..={block_values}",
            self.last_block_len
        );
        let total_end = usize::from(self.offset).checked_add(len).ok_or_else(|| {
            vortex_err!(
                "Pow2BinArray offset ({}) + len ({len}) overflows usize",
                self.offset
            )
        })?;
        let last_block_start = (expected_blocks - 1) * block_values;
        vortex_ensure!(
            last_block_start < total_end
                && total_end - last_block_start <= usize::from(self.last_block_len),
            "Pow2BinArray offset ({}) + len ({len}) out of bounds for {expected_blocks} blocks with last_block_len {}",
            self.offset,
            self.last_block_len
        );

        let stride = block_header_stride(self.has_extra_bits);
        vortex_ensure_eq!(
            self.block_headers.len(),
            (expected_blocks + 1) * stride,
            "Pow2BinArray block_headers buffer size mismatch"
        );
        if self.block_headers.is_on_host() {
            vortex_ensure!(
                self.block_headers.is_aligned_to(Alignment::of::<u32>()),
                "Pow2BinArray block_headers buffer must be 4-byte aligned on host"
            );
        }
        if self.tree_payload.is_on_host() && !self.tree_payload.is_empty() {
            vortex_ensure!(
                self.tree_payload.is_aligned_to(Alignment::of::<u32>()),
                "Pow2BinArray tree_payload buffer must be 4-byte aligned on host"
            );
        }

        if !self.has_extra_bits {
            vortex_ensure_eq!(
                self.raw_base_word_offset,
                0,
                "Pow2BinArray raw_base_word_offset must be 0 when !has_extra_bits"
            );
            vortex_ensure!(
                self.raw_bits.is_empty(),
                "Pow2BinArray raw_bits must be empty when !has_extra_bits"
            );
        } else {
            vortex_ensure!(
                self.raw_bits.len().is_multiple_of(8),
                "Pow2BinArray raw_bits byte length {} must be a multiple of 8",
                self.raw_bits.len()
            );
            if self.raw_bits.is_on_host() && !self.raw_bits.is_empty() {
                vortex_ensure!(
                    self.raw_bits.is_aligned_to(Alignment::of::<u64>()),
                    "Pow2BinArray raw_bits buffer must be 8-byte aligned on host"
                );
            }
        }

        if self.block_headers.is_on_host() {
            validate_block_headers(
                self.block_headers.as_host().as_ref(),
                self.tree_payload.len(),
                self.raw_bits.len(),
                self.tree_base_offset,
                self.raw_base_word_offset,
                expected_blocks,
                self.has_extra_bits,
            )
            .map_err(map_pivco_err)?;
        }
        Ok(())
    }

    pub(crate) fn buffer(&self, idx: usize) -> BufferHandle {
        match idx {
            0 => self.block_headers.clone(),
            1 => self.tree_payload.clone(),
            2 => self.raw_bits.clone(),
            _ => vortex_panic!("Pow2BinArray buffer index {idx} out of bounds"),
        }
    }

    pub(crate) fn with_buffers(&self, buffers: &[BufferHandle]) -> VortexResult<Self> {
        vortex_ensure_eq!(buffers.len(), 3);
        let mut data = self.clone();
        data.block_headers = buffers[0].clone();
        data.tree_payload = buffers[1].clone();
        data.raw_bits = buffers[2].clone();
        Ok(data)
    }

    pub(crate) fn to_metadata(&self, has_validity: bool) -> Pow2BinMetadata {
        Pow2BinMetadata {
            offset: u32::from(self.offset),
            last_block_len: u32::from(self.last_block_len),
            block_shift: u32::from(self.block_shift),
            tree_bytes: self.tree_bytes.to_vec(),
            has_validity,
        }
    }

    /// Rebases `block_headers` to zero and trims `tree_payload` and `raw_bits` to the exact live
    /// block range before wire serialization.
    ///
    /// Returns a shallow clone with zero buffer copies when the array is already trimmed and
    /// zero-based (the common unsliced case).
    pub(crate) fn host_trim(&self, len: usize) -> VortexResult<Self> {
        if len == 0 {
            if self.block_shift == DEFAULT_BLOCK_SHIFT
                && self.tree_bytes.as_ref() == EMPTY_TREE_BYTES
                && self.tree_base_offset == 0
                && self.raw_base_word_offset == 0
                && self.block_headers.is_empty()
                && self.tree_payload.is_empty()
                && self.raw_bits.is_empty()
            {
                return Ok(self.clone());
            }
            return Self::try_new_with_cached_tree_bytes(
                DEFAULT_BLOCK_SHIFT,
                0,
                0,
                0,
                0,
                Arc::new(IntTree::new(PivcoTree::single_symbol(0))),
                Arc::from(EMPTY_TREE_BYTES),
                BufferHandle::new_host(
                    ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze(),
                ),
                BufferHandle::new_host(
                    ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze(),
                ),
                BufferHandle::new_host(
                    ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u64>()).freeze(),
                ),
            );
        }

        let num_blocks = num_blocks_for(self.block_shift, self.offset, len);
        let hdr_host = self.block_headers.to_host_sync();
        let first_hdr = PivcoBlockOffset::read_at(hdr_host.as_ref(), 0, self.has_extra_bits);
        let end_hdr = PivcoBlockOffset::read_at(hdr_host.as_ref(), num_blocks, self.has_extra_bits);

        let tree_end_rel = (end_hdr.tree_byte_offset - self.tree_base_offset) as usize;
        let raw_end_rel = if self.has_extra_bits {
            ((end_hdr.raw_word_offset - self.raw_base_word_offset) as usize) * 8
        } else {
            0
        };
        if self.tree_base_offset == 0
            && self.raw_base_word_offset == 0
            && first_hdr.tree_byte_offset == 0
            && first_hdr.raw_word_offset == 0
            && tree_end_rel == self.tree_payload.len()
            && raw_end_rel == self.raw_bits.len()
        {
            return Ok(self.clone());
        }

        let stride = block_header_stride(self.has_extra_bits);
        let mut rebased =
            ByteBufferMut::with_capacity_aligned((num_blocks + 1) * stride, Alignment::of::<u32>());
        for b in 0..=num_blocks {
            let entry = PivcoBlockOffset::read_at(hdr_host.as_ref(), b, self.has_extra_bits);
            let tree_off = entry.tree_byte_offset - first_hdr.tree_byte_offset;
            rebased.extend_from_slice(&tree_off.to_le_bytes());
            if self.has_extra_bits {
                let raw_off = entry.raw_word_offset - first_hdr.raw_word_offset;
                rebased.extend_from_slice(&raw_off.to_le_bytes());
            }
        }

        let tree_start_rel = (first_hdr.tree_byte_offset - self.tree_base_offset) as usize;
        let tree_host = self.tree_payload.to_host_sync();
        let trimmed_tree = BufferHandle::new_host(
            tree_host.slice_with_alignment(tree_start_rel..tree_end_rel, Alignment::of::<u32>()),
        );

        let trimmed_raw = if self.has_extra_bits {
            let raw_start_rel =
                ((first_hdr.raw_word_offset - self.raw_base_word_offset) as usize) * 8;
            let raw_host = self.raw_bits.to_host_sync();
            BufferHandle::new_host(
                raw_host.slice_with_alignment(raw_start_rel..raw_end_rel, Alignment::of::<u64>()),
            )
        } else {
            BufferHandle::new_host(
                ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u64>()).freeze(),
            )
        };

        Self::try_new_with_cached_tree_bytes(
            self.block_shift,
            self.offset,
            self.last_block_len,
            0,
            0,
            Arc::clone(&self.tree),
            Arc::clone(&self.tree_bytes),
            BufferHandle::new_host(rebased.freeze()),
            trimmed_tree,
            trimmed_raw,
        )
    }

    pub(crate) fn block_reader(&self, array_len: usize) -> VortexResult<BlockReader<'_>> {
        vortex_ensure!(
            self.is_on_host(),
            "Pow2BinArray buffers must be host-resident for CPU access"
        );
        Ok(BlockReader {
            tree: &self.tree,
            headers_bytes: self.block_headers.as_host().as_ref(),
            tree_payload: self.tree_payload.as_host().as_ref(),
            raw_bits: self.raw_bits.as_host().as_ref(),
            tree_base_offset: self.tree_base_offset,
            raw_base_word_offset: self.raw_base_word_offset,
            block_shift: self.block_shift,
            offset: self.offset,
            len: array_len,
            last_block_len: self.last_block_len,
        })
    }

    pub(crate) fn block_decoder(&self, array_len: usize) -> VortexResult<PivcoBlockDecoder<'_>> {
        Ok(PivcoBlockDecoder::new(self.block_reader(array_len)?))
    }

    pub(crate) fn decode_value_at_index(&self, len: usize, index: usize) -> VortexResult<u64> {
        let reader = self.block_reader(len)?;
        let pos = usize::from(self.offset) + index;
        let block_idx = pos >> self.block_shift;
        let pos_in_block = pos & (reader.block_values() - 1);
        reader
            .decode_value_at(block_idx, pos_in_block)
            .map_err(map_pivco_err)
    }

    pub(crate) fn scalar_at(
        &self,
        dtype: &DType,
        len: usize,
        index: usize,
    ) -> VortexResult<Scalar> {
        let ptype = dtype.as_ptype();
        let nullability = dtype.nullability();
        match_each_integer_ptype!(ptype, |T| {
            self.scalar_at_typed::<T>(len, index, nullability)
        })
    }

    fn scalar_at_typed<T>(
        &self,
        len: usize,
        index: usize,
        nullability: Nullability,
    ) -> VortexResult<Scalar>
    where
        T: NativePType + Into<PValue>,
        u64: AsPrimitive<T>,
    {
        let raw_u64 = self.decode_value_at_index(len, index)?;
        Ok(Scalar::primitive::<T>(raw_u64.as_(), nullability))
    }

    pub(crate) fn decompress(
        &self,
        ptype: PType,
        len: usize,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PrimitiveArray> {
        match_each_integer_ptype!(ptype, |T| {
            self.decompress_mapped::<T, _>(len, validity, ctx, |u| u.as_())
        })
    }

    pub(crate) fn decompress_mapped<Out, F>(
        &self,
        len: usize,
        validity: Validity,
        ctx: &mut ExecutionCtx,
        map_out: F,
    ) -> VortexResult<PrimitiveArray>
    where
        Out: NativePType,
        F: Copy + Fn(u64) -> Out,
    {
        if len == 0 {
            return Ok(PrimitiveArray::new(
                BufferMut::<Out>::with_capacity(0).freeze(),
                validity,
            ));
        }

        let block_values = 1usize << self.block_shift;
        let offset = usize::from(self.offset);
        let total_end = offset + len;
        let num_blocks = total_end.div_ceil(block_values);

        let mut out = BufferMut::<Out>::with_capacity_in(len, ctx.allocator().clone());
        let out_uninit = &mut out.spare_capacity_mut()[..len];

        let mut decoder = self.block_decoder(len)?;
        let mut written = 0usize;

        for block_idx in 0..num_blocks {
            let block_abs_start = block_idx * block_values;
            let in_block_start = if block_idx == 0 { offset } else { 0 };
            let in_block_end = (total_end - block_abs_start).min(block_values);
            let copy_len = in_block_end - in_block_start;

            decoder.decode_range_into(
                block_idx,
                in_block_start,
                in_block_end,
                &mut out_uninit[written..written + copy_len],
                map_out,
            )?;
            written += copy_len;
        }

        debug_assert_eq!(written, len);
        // SAFETY: Every element in `0..len` of `out` was initialized above.
        unsafe { out.set_len(len) };

        Ok(PrimitiveArray::new(out.freeze(), validity))
    }

    pub(crate) fn slice(&self, len: usize, range: Range<usize>) -> VortexResult<Self> {
        let block_shift = self.block_shift;
        let block_values = 1usize << block_shift;
        let has_extra_bits = self.has_extra_bits;

        if range.is_empty() {
            return Self::try_new_with_cached_tree_bytes(
                block_shift,
                0,
                0,
                0,
                0,
                Arc::new(IntTree::new(PivcoTree::single_symbol(0))),
                Arc::from(EMPTY_TREE_BYTES),
                self.block_headers.slice(0..0),
                self.tree_payload.slice(0..0),
                self.raw_bits.slice(0..0),
            );
        }

        let old_num_blocks = num_blocks_for(block_shift, self.offset, len);
        let abs_start = usize::from(self.offset) + range.start;
        let abs_stop = usize::from(self.offset) + range.end;
        let first_block = abs_start >> block_shift;
        let end_block = abs_stop.div_ceil(block_values);
        let new_offset = (abs_start & (block_values - 1)) as u16;
        let new_last_block_len = if end_block < old_num_blocks {
            block_values as u16
        } else {
            self.last_block_len
        };

        // Metadata-only `SliceReduce`: trim only `block_headers` in O(1) without reading
        // `block_headers` or touching `tree_payload` / `raw_bits`. `Pow2BinPlugin::serialize`
        // trims and rebases payloads via `host_trim`.
        let stride = block_header_stride(has_extra_bits);
        let new_headers = self
            .block_headers
            .slice(first_block * stride..(end_block + 1) * stride);

        Self::try_new_with_cached_tree_bytes(
            block_shift,
            new_offset,
            new_last_block_len,
            self.tree_base_offset,
            self.raw_base_word_offset,
            Arc::clone(&self.tree),
            Arc::clone(&self.tree_bytes),
            new_headers,
            self.tree_payload.clone(),
            self.raw_bits.clone(),
        )
    }

    pub(crate) fn compare_constant_u64(
        &self,
        len: usize,
        rhs_u64: u64,
        operator: CompareOperator,
    ) -> VortexResult<Option<ConstantCompareResult>> {
        if !self.is_on_host() {
            return Ok(None);
        }
        let tree = &self.tree;
        match operator {
            CompareOperator::Eq | CompareOperator::NotEq => {
                let negate = operator == CompareOperator::NotEq;
                let (sym, ebits, _) = encode_pow2_bin(rhs_u64);
                let rank = tree.sym_to_rank()[usize::from(sym)];
                let sym_present = tree
                    .rank_to_sym()
                    .get(usize::from(rank))
                    .is_some_and(|&s| s == sym);

                if !sym_present {
                    // Even for `rhs_u64 >= 32` (`ebits > 0`), if its `Pow2-Bin` bucket is completely
                    // absent from the chunk's tree, `Eq` is 100% `false` in `O(1)`.
                    return Ok(Some(ConstantCompareResult::Constant(negate)));
                }

                // Direct spine-walking equality when `ebits == 0` (`rhs_u64 < 32`).
                if ebits == 0 {
                    if tree.rank_to_sym().len() == 1 {
                        return Ok(Some(ConstantCompareResult::Constant(!negate)));
                    }
                    let reader = self.block_reader(len)?;
                    let bits = reader
                        .evaluate_spine_predicate(RankPredicate::Eq(rank), negate)
                        .map_err(map_pivco_err)?;
                    return Ok(Some(ConstantCompareResult::Bits(BitBuffer::new(
                        ByteBuffer::from(bits),
                        len,
                    ))));
                }

                Ok(None)
            }
            CompareOperator::Lt
            | CompareOperator::Lte
            | CompareOperator::Gt
            | CompareOperator::Gte => {
                // Normalize all 4 ordering ops on `u >= 0` to `(u < threshold) ^ negate`.
                let (threshold, negate) = match operator {
                    CompareOperator::Lt => {
                        if rhs_u64 == 0 {
                            return Ok(Some(ConstantCompareResult::Constant(false)));
                        }
                        (rhs_u64, false)
                    }
                    CompareOperator::Gte => {
                        if rhs_u64 == 0 {
                            return Ok(Some(ConstantCompareResult::Constant(true)));
                        }
                        (rhs_u64, true)
                    }
                    CompareOperator::Lte => {
                        if rhs_u64 == u64::MAX {
                            return Ok(Some(ConstantCompareResult::Constant(true)));
                        }
                        (rhs_u64 + 1, false)
                    }
                    CompareOperator::Gt => {
                        if rhs_u64 == u64::MAX {
                            return Ok(Some(ConstantCompareResult::Constant(false)));
                        }
                        (rhs_u64 + 1, true)
                    }
                    _ => unreachable!(),
                };

                if !tree.is_order_preserving() {
                    // Even in `Huffman` mode, `u < 1` (`u == 0`) or `u >= 1` (`u != 0`) is an exact
                    // `sym == 0` spine query.
                    if threshold == 1 {
                        let rank0 = tree.sym_to_rank()[0];
                        let has_zero = tree
                            .rank_to_sym()
                            .get(usize::from(rank0))
                            .is_some_and(|&s| s == 0);
                        if !has_zero {
                            return Ok(Some(ConstantCompareResult::Constant(negate)));
                        }
                        if tree.rank_to_sym().len() == 1 {
                            return Ok(Some(ConstantCompareResult::Constant(!negate)));
                        }
                        let reader = self.block_reader(len)?;
                        let bits = reader
                            .evaluate_spine_predicate(RankPredicate::Eq(rank0), negate)
                            .map_err(map_pivco_err)?;
                        return Ok(Some(ConstantCompareResult::Bits(BitBuffer::new(
                            ByteBuffer::from(bits),
                            len,
                        ))));
                    }
                    return Ok(None);
                }

                // In `OrderPreserving` mode (`rank_to_sym` strictly sorted):
                let (target_sym, _ebits, target_raw) = encode_pow2_bin(threshold);
                let split_rank = tree.rank_to_sym().partition_point(|&s| s < target_sym) as u8;
                let target_sym_present = tree
                    .rank_to_sym()
                    .get(usize::from(split_rank))
                    .is_some_and(|&s| s == target_sym);

                // `u < threshold` is 100% decided by `rank < split_rank` whenever EITHER:
                // 1. `target_raw == 0` (every `threshold <= 32` AND every Pow2-Bin boundary), OR
                // 2. `target_sym` is absent from this chunk's active alphabet.
                if target_raw == 0 || !target_sym_present {
                    if split_rank == 0 {
                        return Ok(Some(ConstantCompareResult::Constant(negate)));
                    }
                    if usize::from(split_rank) == tree.rank_to_sym().len() {
                        return Ok(Some(ConstantCompareResult::Constant(!negate)));
                    }
                    let reader = self.block_reader(len)?;
                    let bits = reader
                        .evaluate_spine_predicate(RankPredicate::Lt(split_rank), negate)
                        .map_err(map_pivco_err)?;
                    return Ok(Some(ConstantCompareResult::Bits(BitBuffer::new(
                        ByteBuffer::from(bits),
                        len,
                    ))));
                }

                Ok(None)
            }
        }
    }

    /// `log2(block_values)` in `10..=13`.
    #[inline]
    pub fn block_shift(&self) -> u8 {
        self.block_shift
    }

    /// Number of elements per full block (`1 << block_shift`).
    #[inline]
    pub fn block_values(&self) -> usize {
        1usize << self.block_shift
    }

    /// Element offset (`0..block_values`) within the first block.
    #[inline]
    pub fn offset(&self) -> u16 {
        self.offset
    }

    /// Encoded element count of the final block (`1..=block_values`, or `0` when empty).
    #[inline]
    pub fn last_block_len(&self) -> u16 {
        self.last_block_len
    }

    /// Base byte offset subtracted from `block_headers` `tree_byte_offset` into `tree_payload`.
    #[inline]
    pub fn tree_base_offset(&self) -> u32 {
        self.tree_base_offset
    }

    /// Base `u64`-word offset subtracted from `block_headers` `raw_word_offset` into `raw_bits`.
    #[inline]
    pub fn raw_base_word_offset(&self) -> u32 {
        self.raw_base_word_offset
    }

    /// Whether any active symbol in the chunk has `ebits > 0`.
    #[inline]
    pub fn has_extra_bits(&self) -> bool {
        self.has_extra_bits
    }

    /// Maximum `ebits` across all active symbols (`0..=62`).
    #[inline]
    pub fn max_ebits(&self) -> u8 {
        self.max_ebits
    }

    /// Whether the chunk's wavelet tree is order-preserving (supports direct range comparisons).
    #[inline]
    pub fn is_order_preserving(&self) -> bool {
        self.tree.is_order_preserving()
    }

    /// Shared chunk-level wavelet tree.
    #[cfg(test)]
    #[inline]
    pub(crate) fn tree(&self) -> &Arc<IntTree> {
        &self.tree
    }

    /// Serialized `PivcoTree` metadata bytes.
    #[inline]
    pub fn tree_bytes(&self) -> &Arc<[u8]> {
        &self.tree_bytes
    }

    /// Sentinel offset table buffer (`(num_blocks + 1)` entries of `4` or `8` bytes).
    #[inline]
    pub fn block_headers(&self) -> &BufferHandle {
        &self.block_headers
    }

    /// Contiguous byte-packed pre-order wavelet-tree node streams buffer.
    #[inline]
    pub fn tree_payload(&self) -> &BufferHandle {
        &self.tree_payload
    }

    /// Contiguous `u64`-word verbatim extra-bits buffer (`0` bytes when `!has_extra_bits`).
    #[inline]
    pub fn raw_bits(&self) -> &BufferHandle {
        &self.raw_bits
    }
}

/// Typed extension accessors for [`Pow2BinArray`] and `ArrayView<'_, Pow2Bin>`.
pub trait Pow2BinArrayExt: TypedArrayRef<Pow2Bin> {
    #[inline]
    fn block_shift(&self) -> u8 {
        Pow2BinData::block_shift(self)
    }

    #[inline]
    fn block_values(&self) -> usize {
        Pow2BinData::block_values(self)
    }

    #[inline]
    fn offset(&self) -> u16 {
        Pow2BinData::offset(self)
    }

    #[inline]
    fn last_block_len(&self) -> u16 {
        Pow2BinData::last_block_len(self)
    }

    #[inline]
    fn tree_base_offset(&self) -> u32 {
        Pow2BinData::tree_base_offset(self)
    }

    #[inline]
    fn raw_base_word_offset(&self) -> u32 {
        Pow2BinData::raw_base_word_offset(self)
    }

    #[inline]
    fn has_extra_bits(&self) -> bool {
        Pow2BinData::has_extra_bits(self)
    }

    #[inline]
    fn max_ebits(&self) -> u8 {
        Pow2BinData::max_ebits(self)
    }

    #[inline]
    fn is_order_preserving(&self) -> bool {
        Pow2BinData::is_order_preserving(self)
    }

    #[inline]
    fn tree_bytes(&self) -> &Arc<[u8]> {
        Pow2BinData::tree_bytes(self)
    }

    #[inline]
    fn block_headers(&self) -> &BufferHandle {
        Pow2BinData::block_headers(self)
    }

    #[inline]
    fn tree_payload(&self) -> &BufferHandle {
        Pow2BinData::tree_payload(self)
    }

    #[inline]
    fn raw_bits(&self) -> &BufferHandle {
        Pow2BinData::raw_bits(self)
    }

    #[inline]
    fn pivco_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<Pow2Bin>> Pow2BinArrayExt for T {}

impl Pow2Bin {
    /// Constructs a validated [`Pow2BinArray`] from its parts.
    pub fn try_new(
        dtype: DType,
        len: usize,
        data: Pow2BinData,
        validity: Validity,
    ) -> VortexResult<Pow2BinArray> {
        let slots = Pow2BinSlots {
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(Pow2Bin, dtype, len, data, slots))
    }

    /// Encodes a non-negative integer [`PrimitiveArray`] using [`PivcoOptions::default()`] (`PHA`).
    pub fn encode(array: &PrimitiveArray, ctx: &mut ExecutionCtx) -> VortexResult<Pow2BinArray> {
        Self::encode_with_options(array, PivcoOptions::default(), ctx)
    }

    /// Encodes a non-negative integer [`PrimitiveArray`] with explicit [`PivcoOptions`].
    pub fn encode_with_options(
        array: &PrimitiveArray,
        opts: PivcoOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Pow2BinArray> {
        let dtype = array.dtype().clone();
        vortex_ensure!(
            dtype.is_int(),
            "Pow2Bin::encode requires an integer PrimitiveArray, got {dtype}"
        );
        let ptype = array.ptype();
        let len = array.len();
        let validity = array.validity()?;
        let mask = validity.execute_mask(len, ctx)?;

        let pivco_validity = match &mask {
            Mask::AllTrue(_) => pivco::Validity::AllValid,
            Mask::AllFalse(_) => pivco::Validity::AllInvalid,
            Mask::Values(mv) => {
                let bb = mv.bit_buffer();
                pivco::Validity::Bitmask {
                    bytes: bb.inner().as_ref(),
                    bit_offset: bb.offset(),
                }
            }
        };

        let encoded = match_each_integer_ptype!(ptype, |T| {
            encode_primitive_slice::<T>(
                array.as_slice::<T>(),
                ptype.is_signed_int(),
                pivco_validity,
                opts,
            )
            .map_err(map_pivco_err)?
        });

        let data = Pow2BinData::try_new(
            encoded.block_shift,
            0,
            encoded.last_block_len,
            0,
            0,
            Arc::new(encoded.tree),
            BufferHandle::new_host(
                vortex_buffer::Buffer::from(encoded.block_headers)
                    .into_byte_buffer()
                    .aligned(Alignment::of::<u32>()),
            ),
            BufferHandle::new_host(
                ByteBuffer::from(encoded.tree_payload).aligned(Alignment::of::<u32>()),
            ),
            BufferHandle::new_host(
                vortex_buffer::Buffer::from(encoded.raw_bits)
                    .into_byte_buffer()
                    .aligned(Alignment::of::<u64>()),
            ),
        )?;
        let out = Self::try_new(dtype, len, data, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }
}

impl VTable for Pow2Bin {
    type TypedArrayData = Pow2BinData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        pow2bin_id()
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), Pow2BinSlots::COUNT);
        let validity = child_to_validity(
            Pow2BinSlotsView::from_slots(slots).validity_child,
            dtype.nullability(),
        );
        data.validate(dtype, len, &validity)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        3
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        array.data().buffer(idx)
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("block_headers".to_string()),
            1 => Some("tree_payload".to_string()),
            2 => Some("raw_bits".to_string()),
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
        Pow2BinSlots::NAMES[idx].to_string()
    }

    fn block_source(
        array: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        pow2bin_block_source(array, ctx)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(array, Pow2BinSlots::VALIDITY_CHILD);
        let view = array.as_view();
        let validity = Self::validity(view)?;
        let decoded = view
            .data()
            .decompress(view.dtype().as_ptype(), view.len(), validity, ctx)?;
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

impl ValidityVTable<Pow2Bin> for Pow2Bin {
    fn validity(array: ArrayView<'_, Pow2Bin>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.slots()[Pow2BinSlots::VALIDITY_CHILD].as_ref(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<Pow2Bin> for Pow2Bin {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Pow2Bin>,
        index: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        array.data().scalar_at(array.dtype(), array.len(), index)
    }
}

fn pow2bin_block_source(
    array: ArrayView<'_, Pow2Bin>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>> {
    let data = array.data();
    if !data.is_on_host() {
        return Ok(None);
    }
    let validity = Pow2Bin::validity(array)?.execute_mask(array.len(), ctx)?;
    let len = array.len();
    let block_values = 1usize << data.block_shift;
    let ws = DecodeWorkspace::for_tree(&data.tree, block_values);
    let data = data.clone();
    Ok(Some(match_each_integer_ptype!(
        array.dtype().as_ptype(),
        |T| {
            Box::new(Pow2BinBlockSource::<T> {
                data,
                len,
                ws,
                decoded_block: Vec::with_capacity(block_values),
                cached_block: usize::MAX,
                validity,
            }) as Box<dyn BlockSource>
        }
    )))
}

struct Pow2BinBlockSource<T: NativePType> {
    data: Pow2BinData,
    len: usize,
    ws: DecodeWorkspace,
    decoded_block: Vec<T>,
    cached_block: usize,
    validity: Mask,
}

impl<T: NativePType + BlockValue> Pow2BinBlockSource<T>
where
    u64: AsPrimitive<T>,
{
    fn decode_direct_into(
        &mut self,
        rows: Range<usize>,
        dst: &mut [MaybeUninit<T>],
    ) -> VortexResult<()> {
        let block_values = 1usize << self.data.block_shift;
        let mask = block_values - 1;
        let total_end = usize::from(self.data.offset) + self.len;
        let mut pos = usize::from(self.data.offset) + rows.start;
        let mut written = 0usize;
        let reader = self.data.block_reader(self.len)?;
        while written < rows.len() {
            let block_idx = pos >> self.data.block_shift;
            let in_block = pos & mask;
            let block_len = (total_end - block_idx * block_values).min(block_values);
            let avail = (block_len - in_block).min(rows.len() - written);
            reader
                .decode_range_into(
                    block_idx,
                    in_block,
                    in_block + avail,
                    &mut self.ws,
                    &mut dst[written..written + avail],
                    |u| u.as_(),
                )
                .map_err(map_pivco_err)?;
            pos += avail;
            written += avail;
        }
        Ok(())
    }

    fn ensure_block(&mut self, block_idx: usize) -> VortexResult<()> {
        if self.cached_block == block_idx {
            return Ok(());
        }
        let block_values = 1usize << self.data.block_shift;
        let total_end = usize::from(self.data.offset) + self.len;
        let block_len = (total_end - block_idx * block_values).min(block_values);
        let reader = self.data.block_reader(self.len)?;
        self.decoded_block.clear();
        self.decoded_block.reserve(block_len);
        let dst = &mut self.decoded_block.spare_capacity_mut()[..block_len];
        reader
            .decode_range_into(block_idx, 0, block_len, &mut self.ws, dst, |u| u.as_())
            .map_err(map_pivco_err)?;
        // SAFETY: `decode_range_into` initialized all `block_len` elements.
        unsafe { self.decoded_block.set_len(block_len) };
        self.cached_block = block_idx;
        Ok(())
    }

    fn copy_rows_into(
        &mut self,
        rows: Range<usize>,
        dst: &mut [MaybeUninit<T>],
    ) -> VortexResult<()> {
        let block_values = 1usize << self.data.block_shift;
        let mask = block_values - 1;
        let mut pos = usize::from(self.data.offset) + rows.start;
        let mut written = 0usize;
        while written < rows.len() {
            let block_idx = pos >> self.data.block_shift;
            let in_block = pos & mask;
            self.ensure_block(block_idx)?;
            let avail = (self.decoded_block.len() - in_block).min(rows.len() - written);
            let src = &self.decoded_block[in_block..in_block + avail];
            // SAFETY: `src` is valid for `avail` elements and does not alias `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst[written..written + avail].as_mut_ptr().cast::<T>(),
                    avail,
                );
            }
            pos += avail;
            written += avail;
        }
        Ok(())
    }
}

impl<T: NativePType + BlockValue> OutputBlockSource for Pow2BinBlockSource<T>
where
    u64: AsPrimitive<T>,
{
    fn fill_output<'a>(
        &mut self,
        rows: Range<usize>,
        output: BlockOut<'a>,
        _validity: &mut BlockValidity<'_>,
    ) -> VortexResult<Written<'a>> {
        let mut err = None;
        // SAFETY: `decode_direct_into` initializes all `rows.len()` elements on `Ok(())`.
        let written = unsafe {
            output.fill_with::<T>(|dst| {
                if let Err(e) = self.decode_direct_into(rows, dst) {
                    err = Some(e);
                }
            })
        };
        if let Some(e) = err {
            return Err(e);
        }
        Ok(written)
    }
}

impl<T: NativePType + BlockValue> BlockSource for Pow2BinBlockSource<T>
where
    u64: AsPrimitive<T>,
{
    fn output_source(&mut self) -> Option<&mut dyn OutputBlockSource> {
        Some(self)
    }

    fn validity(&self) -> &Mask {
        &self.validity
    }

    fn block_offset(&self) -> usize {
        usize::from(self.data.offset)
    }

    fn output_block_len(&self) -> usize {
        1usize << self.data.block_shift
    }

    fn fill<'s>(
        &'s mut self,
        rows: Range<usize>,
        scratch: &mut BlockBuf,
        _validity: &mut BlockValidity<'_>,
    ) -> VortexResult<SourceBlock<'s>> {
        let len = rows.len();
        let out = scratch.values_mut::<T>(len);
        // SAFETY: `&mut [T]` has identical layout to `&mut [MaybeUninit<T>]`.
        let out_uninit = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<T>>(), len)
        };
        self.copy_rows_into(rows, out_uninit)?;
        Ok(SourceBlock::Scratch { offset: 0, len })
    }
}
