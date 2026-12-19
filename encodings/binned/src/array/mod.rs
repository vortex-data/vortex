// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;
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
use vortex_array::array_slots;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::smallvec::smallvec;
use vortex_array::validity::Validity;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::decompress::decode_binned;

mod plugin;

pub use plugin::BinnedMetadata;

#[cfg(test)]
mod tests;

/// The serialized and in-memory [`ArrayId`] of [`Binned`] (`"vortex.binned"`).
pub fn binned_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.binned");
    *ID
}

/// Bin table representation for a numeric array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinTable {
    /// Implicit power-of-2 bins anchored at `0` (`0, 1, 2..3, 4..7, ...`), 0 bytes in metadata.
    Pow2 {
        /// Maximum extra bit width (`0` when `raw_bits` is empty, otherwise `<= 63`).
        max_ebits: u8,
    },
    /// Explicit DP-learned contiguous bin table stored in protobuf metadata.
    Explicit {
        /// Sorted bin lower bounds in ordered-`u64` space (`1..=256` entries).
        lowers: Arc<[u64]>,
        /// Per-bin extra bit widths (`0..=64`, same length as `lowers`).
        ebits: Arc<[u8]>,
        /// Cached maximum of `ebits`.
        max_ebits: u8,
    },
}

/// A [`Binned`]-encoded Vortex array.
pub type BinnedArray = Array<Binned>;

/// Child slots of a [`BinnedArray`].
#[array_slots(Binned)]
pub struct BinnedSlots {
    /// Non-nullable byte IDs for the complete blocks covering the logical rows.
    #[slot(0)]
    pub bin_ids: ArrayRef,
    /// Non-nullable `u8` bytes of the 4-way interleaved remainders, plus 16 bytes of zero
    /// slack. Empty when no row has remainder bits. Kept as a child so it can be compressed.
    #[slot(1)]
    pub raw_bits: ArrayRef,
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(2)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.binned` encoding.
#[derive(Clone, Debug)]
pub struct Binned;

/// Encoding-specific state and buffers for a numeric array.
#[derive(Clone, Debug)]
pub struct BinnedData {
    offset: usize,
    block_size: usize,
    tz: u8,
    bin_table: BinTable,
    raw_lane_offsets: BufferHandle,
}

impl Display for BinnedData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "block_size: {}, offset: {}, tz: {}, table: {}, bins: {}, max_ebits: {}",
            self.block_size,
            self.offset,
            self.tz,
            if self.is_pow2_table() {
                "pow2"
            } else {
                "explicit"
            },
            self.lowers().len(),
            self.max_ebits(),
        )
    }
}

impl ArrayHash for BinnedData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.offset.hash(state);
        self.block_size.hash(state);
        self.tz.hash(state);
        self.bin_table.hash(state);
        self.raw_lane_offsets.array_hash(state, accuracy);
    }
}

impl ArrayEq for BinnedData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.offset == other.offset
            && self.block_size == other.block_size
            && self.tz == other.tz
            && self.bin_table == other.bin_table
            && self
                .raw_lane_offsets
                .array_eq(&other.raw_lane_offsets, accuracy)
    }
}

impl BinnedData {
    /// Constructs [`BinnedData`] with an explicit bin table after checking basic metadata invariants.
    pub fn try_new(
        offset: usize,
        block_size: usize,
        tz: u8,
        lowers: Arc<[u64]>,
        ebits: Arc<[u8]>,
        raw_lane_offsets: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            (1..=vortex_pivco::MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Binned block_size {block_size} must be in 1..={}",
            vortex_pivco::MAX_BYTE_BLOCK_SIZE
        );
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
            bin_table: BinTable::Explicit {
                lowers,
                ebits,
                max_ebits,
            },
            raw_lane_offsets,
        })
    }

    /// Constructs [`BinnedData`] using the implicit `Pow2` bin table (`0, 1, 2..3, 4..7, ...`).
    pub fn try_new_pow2(
        offset: usize,
        block_size: usize,
        max_ebits: u8,
        raw_lane_offsets: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            (1..=vortex_pivco::MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Binned block_size {block_size} must be in 1..={}",
            vortex_pivco::MAX_BYTE_BLOCK_SIZE
        );
        vortex_ensure!(
            offset < block_size,
            "Binned offset {offset} must be < block_size {block_size}"
        );
        vortex_ensure!(
            max_ebits <= 63,
            "Binned pow2 max_ebits {max_ebits} must be <= 63"
        );
        Ok(Self {
            offset,
            block_size,
            tz: 0,
            bin_table: BinTable::Pow2 { max_ebits },
            raw_lane_offsets,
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

    /// The bin table representation (`Pow2` or `Explicit`).
    #[inline]
    pub fn bin_table(&self) -> &BinTable {
        &self.bin_table
    }

    /// Returns `true` when this array uses the implicit `Pow2` bin table.
    #[inline]
    pub fn is_pow2_table(&self) -> bool {
        matches!(self.bin_table, BinTable::Pow2 { .. })
    }

    /// Maximum extra bit width across all bins.
    #[inline]
    pub fn max_ebits(&self) -> u8 {
        match &self.bin_table {
            BinTable::Pow2 { max_ebits } | BinTable::Explicit { max_ebits, .. } => *max_ebits,
        }
    }

    /// Sorted bin lower bounds.
    #[inline]
    pub fn lowers(&self) -> &[u64] {
        match &self.bin_table {
            BinTable::Pow2 { .. } => &binned::POW2_LOWERS,
            BinTable::Explicit { lowers, .. } => lowers,
        }
    }

    /// Per-bin extra bit widths.
    #[inline]
    pub fn ebits(&self) -> &[u8] {
        match &self.bin_table {
            BinTable::Pow2 { .. } => &binned::POW2_EBITS,
            BinTable::Explicit { ebits, .. } => ebits,
        }
    }

    /// Per-block `[u32; 4]` little-endian lane byte offsets into `raw_bits`.
    #[inline]
    pub fn raw_lane_offsets(&self) -> &BufferHandle {
        &self.raw_lane_offsets
    }

    pub(crate) fn is_on_host(&self) -> bool {
        self.raw_lane_offsets.is_on_host()
    }

    /// Checks that the offsets and the `raw_bits` child length cover the blocks of a view.
    ///
    /// Only the lengths are checked here. The lane offsets are checked per block as each
    /// one is decoded, against the residual bits its bin IDs need.
    pub fn validate_buffers(&self, len: usize, raw_bits_len: usize) -> VortexResult<()> {
        if len == 0 || self.max_ebits() == 0 {
            vortex_ensure!(
                self.raw_lane_offsets.is_empty(),
                "BinnedArray raw_lane_offsets must be empty when len == 0 or max_ebits == 0"
            );
            vortex_ensure!(
                raw_bits_len == 0,
                "BinnedArray raw_bits must be empty when len == 0 or max_ebits == 0"
            );
        } else {
            let end = self
                .offset
                .checked_add(len)
                .ok_or_else(|| vortex_err!("BinnedArray offset + len overflows usize"))?;
            let expected_blocks = end.div_ceil(self.block_size);
            let expected_bytes = expected_blocks
                .checked_mul(16)
                .and_then(|bytes| bytes.checked_add(4))
                .ok_or_else(|| vortex_err!("Binned lane offset length overflow"))?;
            vortex_ensure_eq!(
                self.raw_lane_offsets.len(),
                expected_bytes,
                "BinnedArray raw_lane_offsets byte len mismatch"
            );
            vortex_ensure!(
                raw_bits_len >= 16,
                "BinnedArray raw_bits must include 16B trailing slack"
            );
        }
        Ok(())
    }

    pub(crate) fn bin_count(&self) -> usize {
        match &self.bin_table {
            // Symbols 0 and 1 have no residual bits. Each subsequent symbol adds one.
            BinTable::Pow2 { max_ebits } => usize::from(*max_ebits) + 2,
            BinTable::Explicit { lowers, .. } => lowers.len(),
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
            matches!(dtype, DType::Primitive(..)),
            "BinnedArray requires a primitive dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            slots.len(),
            BinnedSlots::COUNT,
            "BinnedArray expects {} slots, got {}",
            BinnedSlots::COUNT,
            slots.len()
        );
        let ptype = dtype.as_ptype();
        if data.is_pow2_table() {
            vortex_ensure!(
                ptype.is_int(),
                "BinnedArray with pow2_table requires an integer dtype, got {dtype}"
            );
            vortex_ensure_eq!(data.tz, 0, "BinnedArray with pow2_table must have tz == 0");
        }
        vortex_ensure!(
            data.tz <= max_tz_for(ptype),
            "Binned tz {} exceeds max {} for {ptype}",
            data.tz,
            max_tz_for(ptype)
        );
        let slots_view = BinnedSlotsView::from_slots(slots);
        vortex_ensure_eq!(
            slots_view.bin_ids.dtype(),
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            "BinnedArray bin_ids must be non-nullable u8"
        );
        vortex_ensure_eq!(
            slots_view.raw_bits.dtype(),
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            "BinnedArray raw_bits must be non-nullable u8"
        );
        let ids_len = slots_view.bin_ids.len();
        let end = data
            .offset
            .checked_add(len)
            .ok_or_else(|| vortex_err!("Binned row range overflow"))?;
        vortex_ensure!(
            end <= ids_len
                && ids_len.div_ceil(data.block_size) == end.div_ceil(data.block_size)
                && (len != 0 || ids_len == 0),
            "Binned IDs must cover the logical rows without extra blocks"
        );
        if let Some(validity_child) = slots_view.validity_child {
            vortex_ensure!(
                dtype.is_nullable(),
                "Non-nullable BinnedArray cannot have a validity child"
            );
            vortex_ensure_eq!(validity_child.len(), len);
        }
        data.validate_buffers(len, slots_view.raw_bits.len())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        1
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => array.data().raw_lane_offsets.clone(),
            _ => vortex_panic!("BinnedArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("raw_lane_offsets".to_string()),
            _ => None,
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure_eq!(buffers.len(), 1);
        let mut data = array.data().clone();
        data.raw_lane_offsets = buffers[0].clone();
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            smallvec![
                Some(array.bin_ids().clone()),
                Some(array.raw_bits().clone()),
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

#[inline]
const fn max_tz_for(ptype: PType) -> u8 {
    match ptype {
        PType::F64 => binned::MAX_TZ_F64,
        PType::F32 => binned::MAX_TZ_F32,
        PType::F16 => binned::MAX_TZ_F16,
        _ => 0,
    }
}

impl Binned {
    /// Constructs a validated [`BinnedArray`].
    pub fn try_new(
        dtype: DType,
        len: usize,
        data: BinnedData,
        bin_ids: ArrayRef,
        raw_bits: ArrayRef,
        validity: Validity,
    ) -> VortexResult<BinnedArray> {
        Array::try_from_parts(ArrayParts::new(
            Binned,
            dtype,
            len,
            data,
            smallvec![
                Some(bin_ids),
                Some(raw_bits),
                validity_to_child(&validity, len)
            ],
        ))
    }
}

impl BinnedData {
    /// Slice the lane offsets and return the matching range of physical IDs.
    /// The `raw_bits` child is kept whole, since lane offsets index it absolutely,
    /// except that an empty slice must drop it.
    /// The first and last blocks must keep every ID, including the final partial quad.
    pub(crate) fn sliced(&self, range: Range<usize>, ids_len: usize) -> (Self, Range<usize>) {
        let mut data = self.clone();
        if range.is_empty() {
            data.offset = 0;
            data.raw_lane_offsets = data.raw_lane_offsets.slice(0..0);
            return (data, 0..0);
        }
        let start = self.offset + range.start;
        let first = start / self.block_size;
        let end = (self.offset + range.end).div_ceil(self.block_size);
        if self.max_ebits() > 0 {
            let range = first * 16..end * 16 + 4;
            // The next block begins 16 bytes later, even in a more strongly aligned buffer.
            data.raw_lane_offsets = match self.raw_lane_offsets.as_host_opt() {
                Some(host) => {
                    let alignment = host.alignment().min(Alignment::new(16));
                    BufferHandle::new_host(host.slice_with_alignment(range, alignment))
                }
                None => self.raw_lane_offsets.slice(range),
            };
        }
        data.offset = start % self.block_size;
        let ids = first * self.block_size..end.saturating_mul(self.block_size).min(ids_len);
        (data, ids)
    }
}
