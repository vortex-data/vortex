// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`Pivco`] array definition, [`PivcoData`] operations, [`VTable`],
//! [`ValidityVTable`], and [`OperationsVTable`].

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;
use std::slice;
use std::sync::Arc;

use pivco::ByteDecoder;
use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::BytesView;
use pivco::DecodeWorkspace;
use pivco::EncodedBytes;
use pivco::MAX_BYTE_BLOCK_SIZE;
use pivco::PivcoTree;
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
use vortex_array::arrays::Bool;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::require_validity;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Alignment;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

/// Bytes per independently decodable block written by [`Pivco::encode`] (`16,384`).
///
/// Fixed rather than [`pivco::DEFAULT_BYTE_BLOCK_SIZE`], which differs by target, so that a column
/// encodes to the same bytes on every machine.
pub const DEFAULT_BLOCK_SIZE: usize = 16_384;

pub(crate) fn map_pivco_err(e: pivco::Error) -> VortexError {
    vortex_err!("PIVCO: {e}")
}

/// The serialized and in-memory [`ArrayId`] of [`Pivco`] (`"vortex.pivco"`).
pub fn pivco_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.pivco");
    *ID
}

/// Serialized protobuf metadata for a [`PivcoArray`].
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct PivcoMetadata {
    /// Element offset within the first block (`0..block_size`, `0` when empty).
    #[prost(uint32, tag = "1")]
    pub offset: u32,
    /// Byte count of the final encoded block (`1..=block_size`, `0` when empty).
    #[prost(uint32, tag = "2")]
    pub last_block_len: u32,
    /// Bytes per block, in `1..=pivco::MAX_BYTE_BLOCK_SIZE`.
    #[prost(uint32, tag = "3")]
    pub block_size: u32,
    /// The serialized `PivcoTree` every block is coded with.
    #[prost(bytes = "vec", tag = "4")]
    pub tree_bytes: Vec<u8>,
    /// Whether child 0 is a serialized validity bitmap.
    #[prost(bool, tag = "5")]
    pub has_validity: bool,
    /// `pivco` wire-format feature bits (`pivco::FormatFeatures`) the buffers depend on.
    ///
    /// Readers reject any bit they do not support before reading a buffer. Writers set none: an
    /// array is coded with a single tree, so it never needs `SEGMENT_TREES`.
    #[prost(uint64, tag = "6")]
    pub features: u64,
}

/// A [`Pivco`]-encoded Vortex array.
pub type PivcoArray = Array<Pivco>;

/// Child slots of a [`PivcoArray`].
#[array_slots(Pivco)]
pub struct PivcoSlots {
    /// Optional validity bitmap child (`None` for `NonNullable` and `AllValid`).
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// Marker struct for the `vortex.pivco` encoding.
#[derive(Clone, Debug)]
pub struct Pivco;

/// Encoding-specific state and buffers for a [`PivcoArray`].
///
/// The blocks cover `offset..offset + len` of a run of `num_blocks` blocks: block `b` holds bytes
/// `b * block_size..` of the run, and every block but the last holds `block_size` bytes. Block `b`
/// has a header span and a body span. The directory indexes each buffer independently.
/// Slices keep both buffers and share the relevant directory entries.
#[derive(Clone, Debug)]
pub struct PivcoData {
    block_size: usize,
    offset: usize,
    last_block_len: usize,
    tree: Arc<PivcoTree>,
    tree_bytes: Arc<[u8]>,
    block_offsets: BufferHandle,
    headers: BufferHandle,
    bodies: BufferHandle,
}

impl Display for PivcoData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "order_preserving: {}, block_size: {}, offset: {}, last_block_len: {}, leaves: {}",
            self.tree.is_order_preserving(),
            self.block_size,
            self.offset,
            self.last_block_len,
            self.tree.rank_to_sym().len()
        )
    }
}

impl ArrayHash for PivcoData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.block_size.hash(state);
        self.offset.hash(state);
        self.last_block_len.hash(state);
        self.tree_bytes.hash(state);
        self.block_offsets.array_hash(state, accuracy);
        self.headers.array_hash(state, accuracy);
        self.bodies.array_hash(state, accuracy);
    }
}

impl ArrayEq for PivcoData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.block_size == other.block_size
            && self.offset == other.offset
            && self.last_block_len == other.last_block_len
            && self.tree_bytes == other.tree_bytes
            && self.block_offsets.array_eq(&other.block_offsets, accuracy)
            && self.headers.array_eq(&other.headers, accuracy)
            && self.bodies.array_eq(&other.bodies, accuracy)
    }
}

const ENTRY_SIZE: usize = 8;
const RAW_BLOCK_BIT: u32 = 1 << 31;

fn directory_pair(entry: &[u8; ENTRY_SIZE]) -> (u32, u32) {
    let words = entry.as_chunks::<4>().0;
    (u32::from_le_bytes(words[0]), u32::from_le_bytes(words[1]))
}

fn empty_aligned_buffer() -> BufferHandle {
    BufferHandle::new_host(ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze())
}

/// Decoder working memory that [`PivcoData`] decodes keep in the [`ExecutionCtx`] with
/// [`ExecutionCtx::with_scratch`], so a context that decodes many arrays allocates it once. It
/// grows to the largest block and tree it has decoded, and every decode overwrites what it reads.
pub(crate) struct PivcoScratch {
    /// Decodes single blocks and ranges.
    pub(crate) decoder: ByteDecoder,
    /// Decodes whole arrays, which take a workspace rather than a decoder.
    workspace: DecodeWorkspace,
}

impl Default for PivcoScratch {
    fn default() -> Self {
        Self {
            decoder: ByteDecoder::new(),
            workspace: DecodeWorkspace::empty(),
        }
    }
}

impl PivcoData {
    /// Adopts the three buffers of a single-tree Pivco stream without copying them.
    pub fn try_from_encoded(encoded: EncodedBytes) -> VortexResult<Self> {
        let mut parts = encoded.into_parts();
        let tree = parts
            .trees
            .pop()
            .ok_or_else(|| vortex_err!("Missing Pivco tree"))?;
        vortex_ensure!(parts.trees.is_empty(), "PivcoArray requires a single tree");
        let last_block_len = parts
            .len
            .checked_sub(1)
            .map_or(0, |n| n % parts.block_size + 1);
        Self::try_new(
            parts.block_size,
            0,
            last_block_len,
            Arc::new(tree),
            BufferHandle::new_host(ByteBuffer::from(parts.offsets)),
            BufferHandle::new_host(ByteBuffer::from(parts.headers)),
            BufferHandle::new_host(ByteBuffer::from(parts.bodies)),
        )
    }

    /// Constructs [`PivcoData`] from its parts, checking the block geometry.
    ///
    /// The buffers are checked against the array length by `validate`, which every array
    /// construction runs.
    pub fn try_new(
        block_size: usize,
        offset: usize,
        last_block_len: usize,
        tree: Arc<PivcoTree>,
        block_offsets: BufferHandle,
        headers: BufferHandle,
        bodies: BufferHandle,
    ) -> VortexResult<Self> {
        let tree_bytes: Arc<[u8]> = Arc::from(tree.to_bytes());
        Self::try_new_with_tree_bytes(
            block_size,
            offset,
            last_block_len,
            tree,
            tree_bytes,
            [block_offsets, headers, bodies],
        )
    }

    pub(crate) fn try_new_with_tree_bytes(
        block_size: usize,
        offset: usize,
        last_block_len: usize,
        tree: Arc<PivcoTree>,
        tree_bytes: Arc<[u8]>,
        [block_offsets, headers, bodies]: [BufferHandle; 3],
    ) -> VortexResult<Self> {
        vortex_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Pivco block_size {block_size} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        vortex_ensure!(
            offset < block_size,
            "Pivco offset {offset} must be < block_size {block_size}"
        );
        vortex_ensure!(
            last_block_len <= block_size,
            "Pivco last_block_len {last_block_len} must be <= block_size {block_size}"
        );
        Ok(Self {
            block_size,
            offset,
            last_block_len,
            tree,
            tree_bytes,
            block_offsets,
            headers,
            bodies,
        })
    }

    /// Data for an empty array coded with `tree`.
    fn empty(block_size: usize, tree: Arc<PivcoTree>, tree_bytes: Arc<[u8]>) -> Self {
        Self {
            block_size,
            offset: 0,
            last_block_len: 0,
            tree,
            tree_bytes,
            block_offsets: empty_aligned_buffer(),
            headers: BufferHandle::new_host(ByteBuffer::empty()),
            bodies: empty_aligned_buffer(),
        }
    }

    /// Bytes per block.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Element offset within the first block.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Byte count of the final encoded block (`0` when there are no blocks).
    #[inline]
    pub fn last_block_len(&self) -> usize {
        self.last_block_len
    }

    /// Number of encoded blocks the array spans.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        (self.block_offsets.len() / ENTRY_SIZE).saturating_sub(1)
    }

    /// Bytes the spanned blocks decode to, at least `offset + len`.
    #[inline]
    pub fn encoded_len(&self) -> usize {
        match self.num_blocks() {
            0 => 0,
            n => (n - 1) * self.block_size + self.last_block_len,
        }
    }

    /// Whether the tree orders its leaves by byte value, so `<`, `<=`, `>` and `>=` push down.
    #[inline]
    pub fn is_order_preserving(&self) -> bool {
        self.tree.is_order_preserving()
    }

    /// The tree every block is coded with.
    #[inline]
    pub fn tree(&self) -> &Arc<PivcoTree> {
        &self.tree
    }

    /// The serialized tree.
    #[inline]
    pub fn tree_bytes(&self) -> &Arc<[u8]> {
        &self.tree_bytes
    }

    /// Pairs of little-endian `u32` offsets into [`Self::headers`] and [`Self::bodies`].
    #[inline]
    pub fn block_offsets(&self) -> &BufferHandle {
        &self.block_offsets
    }

    /// Unpadded node headers in block order.
    pub fn headers(&self) -> &BufferHandle {
        &self.headers
    }

    /// Bitmap and flat-code data in block order.
    pub fn bodies(&self) -> &BufferHandle {
        &self.bodies
    }

    /// Whether all three buffers reside in host memory.
    #[inline]
    pub(crate) fn is_on_host(&self) -> bool {
        self.block_offsets.is_on_host() && self.headers.is_on_host() && self.bodies.is_on_host()
    }

    pub(crate) fn validate(
        &self,
        dtype: &DType,
        len: usize,
        validity: &Validity,
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U8, _) | DType::Bool(_)),
            "PivcoArray requires a u8 or bool dtype, got {dtype}"
        );
        if matches!(dtype, DType::Bool(_)) {
            vortex_ensure!(
                self.tree.rank_to_sym().iter().all(|&s| s <= 1),
                "Bool PivcoArray tree must only contain symbols 0 and 1"
            );
        }
        vortex_ensure_eq!(dtype.nullability(), validity.nullability());
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(
                validity_len,
                len,
                "PivcoArray validity length must match array length"
            );
        }
        vortex_ensure!(
            self.block_offsets.len().is_multiple_of(ENTRY_SIZE),
            "PivcoArray block_offsets byte length {} must be a multiple of {ENTRY_SIZE}",
            self.block_offsets.len()
        );
        let num_blocks = self.num_blocks();
        if len == 0 {
            vortex_ensure_eq!(self.offset, 0, "Empty PivcoArray must have offset 0");
            vortex_ensure_eq!(
                self.last_block_len,
                0,
                "Empty PivcoArray must have last_block_len 0"
            );
            vortex_ensure_eq!(num_blocks, 0, "Empty PivcoArray must have no blocks");
            return Ok(());
        }

        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| vortex_err!("PivcoArray offset + len overflows usize"))?;
        let expected_blocks = end.div_ceil(self.block_size);
        vortex_ensure_eq!(
            num_blocks,
            expected_blocks,
            "PivcoArray has {num_blocks} blocks, expected {expected_blocks} for offset {} + len {len}",
            self.offset
        );
        vortex_ensure!(
            self.last_block_len >= 1,
            "PivcoArray last_block_len must be >= 1 when non-empty"
        );
        vortex_ensure!(
            end <= self.encoded_len(),
            "PivcoArray offset {} + len {len} exceeds the {} bytes its blocks hold",
            self.offset,
            self.encoded_len()
        );
        if self.is_on_host() {
            self.with_view(|_| Ok(()))?;
        }
        Ok(())
    }

    /// Runs `f` on a [`BytesView`] over the blocks, copying the buffers to host memory first if
    /// they live on a device.
    pub(crate) fn with_view<R>(
        &self,
        f: impl FnOnce(BytesView<'_>) -> VortexResult<R>,
    ) -> VortexResult<R> {
        self.with_block_range(0..self.num_blocks(), self.encoded_len(), f)
    }

    // Point reads validate only two adjacent entries. The offsets still refer to
    // the original buffers, even when this array is itself a slice.
    fn with_block_range<R>(
        &self,
        blocks: Range<usize>,
        len: usize,
        f: impl FnOnce(BytesView<'_>) -> VortexResult<R>,
    ) -> VortexResult<R> {
        let offsets = self.block_offsets.try_to_host_sync()?;
        let headers = self.headers.try_to_host_sync()?;
        let bodies = self.bodies.try_to_host_sync()?;
        let directory = if blocks.is_empty() {
            &[]
        } else {
            offsets
                .as_slice()
                .get(blocks.start * ENTRY_SIZE..(blocks.end + 1) * ENTRY_SIZE)
                .ok_or_else(|| vortex_err!("PivcoArray directory is truncated"))?
        };
        let view = BytesView::try_new(
            len,
            self.block_size,
            slice::from_ref(self.tree.as_ref()),
            &[],
            directory,
            headers.as_slice(),
            bodies.as_slice(),
        )
        .map_err(map_pivco_err)?;
        f(view)
    }

    pub(crate) fn buffer(&self, idx: usize) -> BufferHandle {
        match idx {
            0 => self.block_offsets.clone(),
            1 => self.headers.clone(),
            2 => self.bodies.clone(),
            _ => vortex_panic!("PivcoArray buffer index {idx} out of bounds"),
        }
    }

    pub(crate) fn with_buffers(&self, buffers: &[BufferHandle]) -> VortexResult<Self> {
        vortex_ensure_eq!(buffers.len(), 3);
        let mut data = self.clone();
        data.block_offsets = buffers[0].clone();
        data.headers = buffers[1].clone();
        data.bodies = buffers[2].clone();
        Ok(data)
    }

    pub(crate) fn to_metadata(&self, has_validity: bool) -> VortexResult<PivcoMetadata> {
        Ok(PivcoMetadata {
            offset: u32::try_from(self.offset)?,
            last_block_len: u32::try_from(self.last_block_len)?,
            block_size: u32::try_from(self.block_size)?,
            tree_bytes: self.tree_bytes.to_vec(),
            has_validity,
            features: 0,
        })
    }

    /// Rebase the directory for serialization and borrow both spans of the slice.
    pub(crate) fn host_trim(&self) -> VortexResult<Self> {
        let num_blocks = self.num_blocks();
        if num_blocks == 0 {
            return Ok(Self::empty(
                self.block_size,
                Arc::clone(&self.tree),
                Arc::clone(&self.tree_bytes),
            ));
        }
        let offsets = self.block_offsets.try_to_host_sync()?;
        let entries = offsets.as_slice().as_chunks::<ENTRY_SIZE>().0;
        let (h0, first) = directory_pair(&entries[0]);
        let (h1, last) = directory_pair(&entries[num_blocks]);
        let b0 = first & !RAW_BLOCK_BIT;
        let b1 = last & !RAW_BLOCK_BIT;
        if h0 == 0
            && first == 0
            && h1 as usize == self.headers.len()
            && b1 as usize == self.bodies.len()
        {
            return Ok(self.clone());
        }
        let headers = self.headers.try_to_host_sync()?;
        let bodies = self.bodies.try_to_host_sync()?;
        vortex_ensure!(
            h0 <= h1 && h1 as usize <= headers.len(),
            "PivcoArray header span out of bounds"
        );
        vortex_ensure!(
            b0 <= b1 && b1 as usize <= bodies.len(),
            "PivcoArray body span out of bounds"
        );
        let mut rebased =
            ByteBufferMut::with_capacity_aligned(offsets.len(), Alignment::of::<u32>());
        rebased.extend_from_slice(&[0; ENTRY_SIZE]);
        for entry in &entries[1..] {
            let (header, body) = directory_pair(entry);
            let h = header
                .checked_sub(h0)
                .ok_or_else(|| vortex_err!("Invalid Pivco header offset"))?;
            let b = (body & !RAW_BLOCK_BIT)
                .checked_sub(b0)
                .ok_or_else(|| vortex_err!("Invalid Pivco body offset"))?;
            rebased.extend_from_slice(&h.to_le_bytes());
            rebased.extend_from_slice(&(b | (body & RAW_BLOCK_BIT)).to_le_bytes());
        }
        Self::try_new_with_tree_bytes(
            self.block_size,
            self.offset,
            self.last_block_len,
            Arc::clone(&self.tree),
            Arc::clone(&self.tree_bytes),
            [
                BufferHandle::new_host(rebased.freeze()),
                BufferHandle::new_host(headers.slice_unaligned(h0 as usize..h1 as usize)),
                BufferHandle::new_host(bodies.slice_unaligned(b0 as usize..b1 as usize)),
            ],
        )
    }

    /// Decodes byte `index` of the array (`< len`) in `O(depth)` without decoding its block.
    pub(crate) fn get(&self, index: usize) -> VortexResult<u8> {
        let pos = self.offset + index;
        let block = pos / self.block_size;
        self.with_block(block, |view| {
            view.get(pos % self.block_size).map_err(map_pivco_err)
        })
    }

    /// Visit one physical block without scanning offsets for the rest of the column.
    pub fn with_decoded_block<R>(
        &self,
        block: usize,
        f: impl FnOnce(&[u8]) -> VortexResult<R>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<R> {
        self.with_block(block, |view| {
            let wire = view.block(0);
            if view.block_is_raw(0) {
                return f(&wire.body[..view.len()]);
            }
            ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
                f(scratch
                    .decoder
                    .decode_block_slice(&self.tree, wire, view.len())
                    .map_err(map_pivco_err)?)
            })
        })
    }

    fn with_block<R>(
        &self,
        block: usize,
        f: impl FnOnce(BytesView<'_>) -> VortexResult<R>,
    ) -> VortexResult<R> {
        let num_blocks = self.num_blocks();
        vortex_ensure!(block < num_blocks, "PivcoArray block {block} out of bounds");
        let len = if block + 1 == num_blocks {
            self.last_block_len
        } else {
            self.block_size
        };
        self.with_block_range(block..block + 1, len, f)
    }

    /// Decodes the array's `len` bytes.
    pub(crate) fn decompress(
        &self,
        len: usize,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PrimitiveArray> {
        if len == 0 {
            return Ok(PrimitiveArray::new(Buffer::<u8>::empty(), validity));
        }
        let mut out = BufferMut::<u8>::zeroed_in(len, ctx.allocator().clone());
        ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
            self.with_view(|view| {
                if self.offset == 0 && len == view.len() {
                    view.decode_into_with_workspace(&mut scratch.workspace, out.as_mut_slice())
                } else {
                    view.decode_range_into(
                        self.offset,
                        self.offset + len,
                        &mut scratch.decoder,
                        out.as_mut_slice(),
                    )
                }
                .map_err(map_pivco_err)
            })
        })?;
        Ok(PrimitiveArray::new(out.freeze(), validity))
    }

    /// Decodes a `DType::Bool` array straight into a packed [`BitBuffer`] via `Eq(1)` spine
    /// evaluation, avoiding an intermediate 1-byte-per-bool buffer.
    pub(crate) fn decompress_bool(
        &self,
        len: usize,
        validity: Validity,
    ) -> VortexResult<BoolArray> {
        let bits = self
            .evaluate_predicate(len, BytePredicate::Eq(1))?
            .ok_or_else(|| vortex_err!("PivcoArray failed to evaluate bool Eq(1) predicate"))?;
        Ok(BoolArray::new(bits, validity))
    }

    /// Decodes the array's `len` bytes block by block and maps each byte through `map` straight
    /// into a `Buffer<T>`, avoiding a full-length intermediate `u8` buffer.
    pub(crate) fn decompress_mapped<T: vortex_array::dtype::NativePType>(
        &self,
        len: usize,
        validity: Validity,
        ctx: &mut ExecutionCtx,
        mut map: impl FnMut(u8) -> T,
    ) -> VortexResult<PrimitiveArray> {
        if len == 0 {
            return Ok(PrimitiveArray::new(Buffer::<T>::empty(), validity));
        }
        let mut out = BufferMut::<T>::with_capacity_in(len, ctx.allocator().clone());
        let start = self.offset;
        let end = self.offset + len;
        ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
            self.with_view(|view| {
                let block_size = view.block_size();
                let first_block = start / block_size;
                let end_block = end.div_ceil(block_size);
                let decoder = &mut scratch.decoder;
                for block in first_block..end_block {
                    let block_start = block * block_size;
                    let block_len = view.block_len(block);
                    let lo = start.saturating_sub(block_start);
                    let hi = (end - block_start).min(block_len);
                    let slice = if view.block_is_raw(block) {
                        &view.block(block).body[lo..hi]
                    } else {
                        let decoded = decoder
                            .decode_block_slice(
                                view.block_tree(block),
                                view.block(block),
                                block_len,
                            )
                            .map_err(map_pivco_err)?;
                        &decoded[lo..hi]
                    };
                    out.extend(slice.iter().map(|&b| map(b)));
                }
                Ok(())
            })
        })?;
        Ok(PrimitiveArray::new(out.freeze(), validity))
    }

    /// Metadata-only slice: keeps the blocks overlapping `range` by slicing the block offsets,
    /// without reading or copying headers or bodies.
    pub(crate) fn slice(&self, len: usize, range: Range<usize>) -> VortexResult<Self> {
        if range.is_empty() {
            return Ok(Self::empty(
                self.block_size,
                Arc::clone(&self.tree),
                Arc::clone(&self.tree_bytes),
            ));
        }
        vortex_ensure!(
            range.end <= len,
            "PivcoArray slice {range:?} out of bounds for len {len}"
        );
        let start = self.offset + range.start;
        let end = self.offset + range.end;
        let first_block = start / self.block_size;
        let end_block = end.div_ceil(self.block_size);
        let last_block_len = if end_block < self.num_blocks() {
            self.block_size
        } else {
            self.last_block_len
        };
        Self::try_new_with_tree_bytes(
            self.block_size,
            start % self.block_size,
            last_block_len,
            Arc::clone(&self.tree),
            Arc::clone(&self.tree_bytes),
            [
                self.block_offsets
                    .slice(ENTRY_SIZE * first_block..ENTRY_SIZE * (end_block + 1)),
                self.headers.clone(),
                self.bodies.clone(),
            ],
        )
    }

    /// Decodes each block into a reusable L1-resident scratch slice and invokes `f(block_idx, bytes)`.
    pub fn for_each_block<F>(
        &self,
        len: usize,
        mut f: F,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()>
    where
        F: FnMut(usize, &[u8]),
    {
        self.for_each_selected_block(len, |_, _, _| true, |b, _, bytes| f(b, bytes), ctx)
    }

    /// Decodes only blocks for which `should_decode(block_idx, elem_start, block_len)` returns
    /// `true`, passing the reusable L1-resident scratch slice to `f(block_idx, elem_start, bytes)`.
    pub fn for_each_selected_block<P, F>(
        &self,
        len: usize,
        should_decode: P,
        mut f: F,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()>
    where
        P: FnMut(usize, usize, usize) -> bool,
        F: FnMut(usize, usize, &[u8]),
    {
        self.try_for_each_selected_block(
            len,
            should_decode,
            |block, start, bytes| {
                f(block, start, bytes);
                Ok(())
            },
            ctx,
        )
    }

    /// Visits selected physical blocks, stopping at the first callback or decoding error.
    /// The predicate receives the block index, physical start and row count. The callback
    /// receives the same index and start with all bytes of the block, including sliced edges.
    pub fn try_for_each_selected_block<P, F>(
        &self,
        len: usize,
        mut should_decode: P,
        mut f: F,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()>
    where
        P: FnMut(usize, usize, usize) -> bool,
        F: FnMut(usize, usize, &[u8]) -> VortexResult<()>,
    {
        if len == 0 {
            return Ok(());
        }
        ctx.with_scratch(|scratch: &mut PivcoScratch, _| {
            self.with_view(|view| {
                let num_blocks = view.num_blocks();
                let mut elem_start = 0usize;
                for block in 0..num_blocks {
                    let blen = view.block_len(block);
                    if should_decode(block, elem_start, blen) {
                        let slice = if view.block_is_raw(block) {
                            &view.block(block).body[..blen]
                        } else {
                            scratch
                                .decoder
                                .decode_block_slice(view.block_tree(block), view.block(block), blen)
                                .map_err(map_pivco_err)?
                        };
                        f(block, elem_start, slice)?;
                    }
                    elem_start += blen;
                }
                Ok(())
            })
        })
    }

    /// Evaluates `(Lt(target), Eq(target))` via spine-walking on an order-preserving tree.
    pub fn eval_lt_eq(
        &self,
        len: usize,
        target: u8,
    ) -> VortexResult<Option<(BitBuffer, BitBuffer)>> {
        if !self.tree.is_order_preserving() {
            return Ok(None);
        }
        let lt = self.evaluate_predicate(len, BytePredicate::Lt(target))?;
        let eq = self.evaluate_predicate(len, BytePredicate::Eq(target))?;
        Ok(lt.zip(eq))
    }

    /// Evaluates `pred` over the array's `len` bytes by walking only each block's tree spine,
    /// returning `None` when the tree cannot answer it (an ordering predicate on a Huffman tree).
    pub fn evaluate_predicate(
        &self,
        len: usize,
        pred: BytePredicate,
    ) -> VortexResult<Option<BitBuffer>> {
        vortex_ensure!(
            len <= self.encoded_len().saturating_sub(self.offset),
            "Pivco predicate length exceeds the encoded rows"
        );
        let ordering = !matches!(pred, BytePredicate::Eq(_) | BytePredicate::NotEq(_));
        if ordering && !self.tree.is_order_preserving() {
            return Ok(None);
        }
        if len == 0 {
            return Ok(Some(BitBuffer::new(ByteBuffer::empty(), 0)));
        }
        let bits = self.with_view(|view| view.evaluate_predicate(pred).map_err(map_pivco_err))?;
        Ok(Some(BitBuffer::new_with_offset(
            ByteBuffer::from(bits),
            len,
            self.offset,
        )))
    }
}

/// Typed accessors for [`PivcoArray`] and `ArrayView<'_, Pivco>`.
pub trait PivcoArrayExt: TypedArrayRef<Pivco> {
    /// The array's [`Validity`], read from its validity slot.
    #[inline]
    fn pivco_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<Pivco>> PivcoArrayExt for T {}

impl Pivco {
    /// Constructs a validated [`PivcoArray`] from its parts.
    pub fn try_new(
        dtype: DType,
        len: usize,
        data: PivcoData,
        validity: Validity,
    ) -> VortexResult<PivcoArray> {
        let slots = PivcoSlots {
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(Pivco, dtype, len, data, slots))
    }

    /// Encodes a `u8` [`PrimitiveArray`] with adaptive skewed-bitmap coding (`PHA`).
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoArray> {
        Self::encode_with_options(
            array,
            ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE),
            ctx,
        )
    }

    /// Encodes a `u8` [`PrimitiveArray`] with explicit [`ByteOptions`].
    ///
    /// A `block_size` of `0` selects [`DEFAULT_BLOCK_SIZE`]. `segment_blocks` is ignored: the
    /// array is always coded with a single tree, which its metadata holds. Null slots are coded
    /// as the most common valid byte, the cheapest symbol to store.
    pub fn encode_with_options(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoArray> {
        let dtype = array.dtype().clone();
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U8, _)),
            "Pivco can only encode u8 arrays, got {dtype}"
        );
        let block_size = if opts.block_size == 0 {
            DEFAULT_BLOCK_SIZE
        } else {
            opts.block_size
        };
        let opts = opts.with_block_size(block_size).with_segment_blocks(0);
        let len = array.len();
        let validity = array.validity()?;
        let values = array.as_slice::<u8>();

        let filled;
        let input: &[u8] = match validity.execute_mask(len, ctx)? {
            Mask::AllTrue(_) => values,
            Mask::AllFalse(_) => {
                filled = vec![0u8; len];
                &filled
            }
            Mask::Values(mask) => {
                filled = fill_nulls(values, mask.bit_buffer());
                &filled
            }
        };

        let encoded = EncodedBytes::encode(input, opts).map_err(map_pivco_err)?;
        let data = PivcoData::try_from_encoded(encoded)?;
        let out = Self::try_new(dtype, len, data, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }

    /// Encodes a [`BoolArray`] with adaptive skewed-bitmap coding (`PHA`).
    pub fn encode_bool(
        array: ArrayView<'_, Bool>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoArray> {
        Self::encode_bool_with_options(
            array,
            ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE),
            ctx,
        )
    }

    /// Encodes a [`BoolArray`] with explicit [`ByteOptions`].
    ///
    /// A `block_size` of `0` selects [`DEFAULT_BLOCK_SIZE`]. `segment_blocks` is ignored: the
    /// array is always coded with a single tree. Null slots are filled with the majority valid bit.
    pub fn encode_bool_with_options(
        array: ArrayView<'_, Bool>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoArray> {
        let dtype = array.dtype().clone();
        vortex_ensure!(
            matches!(dtype, DType::Bool(_)),
            "Pivco::encode_bool requires a bool dtype, got {dtype}"
        );
        let block_size = if opts.block_size == 0 {
            DEFAULT_BLOCK_SIZE
        } else {
            opts.block_size
        };
        let opts = opts.with_block_size(block_size).with_segment_blocks(0);
        let len = array.len();
        let validity = array.validity()?;
        let bits = array.to_bit_buffer();

        let input: Vec<u8> = match validity.execute_mask(len, ctx)? {
            Mask::AllTrue(_) => unpack_bits_to_bytes(&bits),
            Mask::AllFalse(_) => vec![0u8; len],
            Mask::Values(mask) => {
                let valid = mask.bit_buffer();
                let mut bytes = unpack_bits_to_bytes(&bits);
                let valid_true = (&bits & valid).true_count();
                let fill = u8::from(valid_true > valid.true_count() / 2);
                select_valid(&mut bytes, valid, fill);
                bytes
            }
        };

        let encoded = EncodedBytes::encode(&input, opts).map_err(map_pivco_err)?;
        let data = PivcoData::try_from_encoded(encoded)?;
        let out = Self::try_new(dtype, len, data, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }
}

/// Unpacks a [`BitBuffer`] into `{0, 1}` bytes, 64 bits per word using [`BYTE_MASKS`].
fn unpack_bits_to_bytes(bits: &BitBuffer) -> Vec<u8> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let mut out = vec![0u8; bits.len()];
    let mut words = bits.chunks().iter_padded();
    let (chunks, tail) = out.as_chunks_mut::<64>();
    for (chunk, word) in chunks.iter_mut().zip(&mut words) {
        if word == 0 {
            continue;
        }
        let (groups, _) = chunk.as_chunks_mut::<8>();
        for (k, group) in groups.iter_mut().enumerate() {
            *group = (BYTE_MASKS[((word >> (8 * k)) & 0xFF) as usize] & ONES).to_le_bytes();
        }
    }
    if let Some(word) = words.next() {
        for (k, group) in tail.chunks_mut(8).enumerate() {
            let bytes = (BYTE_MASKS[((word >> (8 * k)) & 0xFF) as usize] & ONES).to_le_bytes();
            group.copy_from_slice(&bytes[..group.len()]);
        }
    }
    out
}

/// Spreads each bit of a byte over a whole byte of a `u64`: bit `i` set gives byte `i` all ones.
const BYTE_MASKS: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let mut i = 0;
        while i < 8 {
            if (b >> i) & 1 == 1 {
                table[b] |= 0xFF << (8 * i);
            }
            i += 1;
        }
        b += 1;
    }
    table
};

/// Replaces every null slot of `out` with `fill`, eight bytes at a time.
fn select_valid(out: &mut [u8], valid: &BitBuffer, fill: u8) {
    let fill = u64::from_le_bytes([fill; 8]);
    let select = |group: [u8; 8], keep: u64| {
        ((u64::from_le_bytes(group) & keep) | (fill & !keep)).to_le_bytes()
    };
    let mut words = valid.chunks().iter_padded();
    let (chunks, tail) = out.as_chunks_mut::<64>();
    for (chunk, word) in chunks.iter_mut().zip(&mut words) {
        if word == u64::MAX {
            continue;
        }
        let (groups, _) = chunk.as_chunks_mut::<8>();
        for (k, group) in groups.iter_mut().enumerate() {
            let keep = BYTE_MASKS[((word >> (8 * k)) & 0xFF) as usize];
            *group = select(*group, keep);
        }
    }
    if let Some(word) = words.next() {
        for (k, group) in tail.chunks_mut(8).enumerate() {
            let keep = BYTE_MASKS[((word >> (8 * k)) & 0xFF) as usize];
            let mut bytes = [0u8; 8];
            bytes[..group.len()].copy_from_slice(group);
            let len = group.len();
            group.copy_from_slice(&select(bytes, keep)[..len]);
        }
    }
}

/// Copies `values`, replacing every null slot with the most common valid byte.
///
/// Zeroes the nulls first, eight bytes at a time, so the histogram can run over every byte
/// without looking at validity: the zeroed nulls are then taken back off the count of `0`.
fn fill_nulls(values: &[u8], valid: &BitBuffer) -> Vec<u8> {
    debug_assert_eq!(values.len(), valid.len());
    let null_count = (valid.len() - valid.true_count()) as u64;
    let mut out = values.to_vec();
    if null_count == 0 {
        return out;
    }
    select_valid(&mut out, valid, 0);

    // Four interleaved histograms break the store-to-load dependency on repeated bytes.
    let mut counts = [[0u64; 256]; 4];
    let (quads, rest) = out.as_chunks::<4>();
    for q in quads {
        counts[0][usize::from(q[0])] += 1;
        counts[1][usize::from(q[1])] += 1;
        counts[2][usize::from(q[2])] += 1;
        counts[3][usize::from(q[3])] += 1;
    }
    for &v in rest {
        counts[0][usize::from(v)] += 1;
    }
    let fill = (0..=u8::MAX)
        .max_by_key(|&b| {
            let b = usize::from(b);
            let total = counts[0][b] + counts[1][b] + counts[2][b] + counts[3][b];
            if b == 0 { total - null_count } else { total }
        })
        .unwrap_or_default();

    if fill != 0 {
        select_valid(&mut out, valid, fill);
    }
    out
}

impl VTable for Pivco {
    type TypedArrayData = PivcoData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        pivco_id()
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), PivcoSlots::COUNT);
        let validity = child_to_validity(
            PivcoSlotsView::from_slots(slots).validity_child,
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
            0 => Some("block_offsets".to_string()),
            1 => Some("headers".to_string()),
            2 => Some("bodies".to_string()),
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
        PivcoSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(array, PivcoSlots::VALIDITY_CHILD);
        let view = array.as_view();
        let validity = Self::validity(view)?;
        if matches!(view.dtype(), DType::Bool(_)) {
            let decoded = view.data().decompress_bool(view.len(), validity)?;
            return Ok(ExecutionResult::done(decoded.into_array()));
        }
        let decoded = view.data().decompress(view.len(), validity, ctx)?;
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

impl ValidityVTable<Pivco> for Pivco {
    fn validity(array: ArrayView<'_, Pivco>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.slots()[PivcoSlots::VALIDITY_CHILD].as_ref(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<Pivco> for Pivco {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Pivco>,
        index: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        if index >= array.len() {
            vortex_bail!(
                "PivcoArray index {index} out of bounds for len {}",
                array.len()
            );
        }
        let value = array.data().get(index)?;
        if matches!(array.dtype(), DType::Bool(_)) {
            return Ok(Scalar::bool(value != 0, array.dtype().nullability()));
        }
        Ok(Scalar::primitive(value, array.dtype().nullability()))
    }
}

#[cfg(test)]
mod fill_nulls_tests {
    use vortex_buffer::BitBuffer;

    use super::fill_nulls;

    /// Fills by the per-bit definition, to check the word-at-a-time version against.
    fn reference(values: &[u8], valid: &BitBuffer) -> Vec<u8> {
        let mut counts = [0u64; 256];
        for (&v, ok) in values.iter().zip(valid.iter()) {
            counts[usize::from(v)] += u64::from(ok);
        }
        let fill = (0..=u8::MAX)
            .max_by_key(|&b| counts[usize::from(b)])
            .unwrap_or_default();
        values
            .iter()
            .zip(valid.iter())
            .map(|(&v, ok)| if ok { v } else { fill })
            .collect()
    }

    #[test]
    fn matches_per_bit_fill() {
        let len = 1000;
        let values: Vec<u8> = (0..len + 13)
            .map(|i| u8::try_from((i * 7) % 11).unwrap_or_default())
            .collect();
        let patterns: [fn(usize) -> bool; 4] = [
            |i| i % 3 != 0,
            |i| !(64..200).contains(&i),
            |i| (64..128).contains(&i),
            |_| true,
        ];
        for pattern in patterns {
            let full = BitBuffer::from_iter((0..len + 13).map(pattern));
            // A sliced buffer starts at a bit offset that is not a word boundary.
            let sliced = full.slice(13..len + 13);
            assert_eq!(fill_nulls(&values, &full), reference(&values, &full));
            assert_eq!(
                fill_nulls(&values[13..], &sliced),
                reference(&values[13..], &sliced)
            );
        }
    }
}
