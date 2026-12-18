// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Random-access decoding of the chunks of a Delta array.

use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::ops::Range;

use fastlanes::BitPacking;
use fastlanes::Delta;
use itertools::Itertools;
use num_traits::AsPrimitive;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::filter::ChunkDecoder;
use vortex_buffer::simd_level;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::bitpack_decompress::execute_block_offsets;
use crate::delta::array::DeltaArraySlotsExt;
use crate::delta::array::delta_decompress::PackedDeltas;
use crate::delta::array::transpose::TransposeKernel;

/// Decodes any chunk of a Delta array into its 1024 values in logical order.
///
/// Building one executes the bases and the deltas, or for bit-packed deltas locates their packed
/// blocks and patches, so that decoding a chunk afterwards cannot fail.
pub(crate) struct DeltaChunks<T, const LANES: usize> {
    bases: Buffer<T>,
    deltas: Deltas<T>,
    num_chunks: usize,
    untranspose: TransposeKernel<T>,
    #[cfg(target_arch = "aarch64")]
    neon: bool,
    /// Reused buffers for one chunk. A fresh stack buffer per chunk made decoding about 1.7x
    /// slower.
    scratch: RefCell<Box<Scratch<T>>>,
}

/// A transposed chunk, and a chunk in logical order for picking values out of.
struct Scratch<T> {
    transposed: [T; FL_CHUNK_SIZE],
    logical: [MaybeUninit<T>; FL_CHUNK_SIZE],
}

enum Deltas<T> {
    Primitive(Buffer<T>),
    Packed(PackedChunks<T>),
}

impl<T, const LANES: usize> DeltaChunks<T, LANES>
where
    T: NativePType + Delta,
{
    /// Decode chunks of `array`, whose bases are `bases` reinterpreted as unsigned.
    ///
    /// Bit-packed deltas are decoded in place. Other deltas are executed once.
    pub(crate) fn for_array(
        array: ArrayView<'_, crate::Delta>,
        bases: Buffer<T>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let delta_child = array.deltas();
        if let Some(packed) = PackedDeltas::try_new(delta_child) {
            return Self::packed(bases, packed, delta_child.len(), ctx);
        }
        let executed = delta_child
            .clone()
            .execute::<PrimitiveArray>(ctx)?
            .reinterpret_cast(T::PTYPE);
        Self::primitive(bases, executed.into_buffer())
    }

    /// Decode chunks from `bases` and primitive `deltas`, which hold whole chunks.
    pub(crate) fn primitive(bases: Buffer<T>, deltas: Buffer<T>) -> VortexResult<Self> {
        vortex_ensure!(
            deltas.len().is_multiple_of(FL_CHUNK_SIZE),
            "deltas must be padded to a multiple of {FL_CHUNK_SIZE}"
        );
        let num_chunks = deltas.len() / FL_CHUNK_SIZE;
        Self::new(bases, Deltas::Primitive(deltas), num_chunks)
    }

    /// Decode chunks from `bases` and the bit-packed `deltas`, which hold `len` values.
    pub(crate) fn packed(
        bases: Buffer<T>,
        deltas: PackedDeltas<'_>,
        len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            len.is_multiple_of(FL_CHUNK_SIZE),
            "deltas must be padded to a multiple of {FL_CHUNK_SIZE}"
        );
        let num_chunks = len / FL_CHUNK_SIZE;
        let packed = PackedChunks::new(deltas, num_chunks, ctx)?;
        Self::new(bases, Deltas::Packed(packed), num_chunks)
    }

    fn new(bases: Buffer<T>, deltas: Deltas<T>, num_chunks: usize) -> VortexResult<Self> {
        vortex_ensure!(
            bases.len() == num_chunks * LANES,
            "expected {} bases for {num_chunks} chunks, got {}",
            num_chunks * LANES,
            bases.len()
        );
        Ok(Self {
            bases,
            deltas,
            num_chunks,
            untranspose: TransposeKernel::untranspose(simd_level()),
            #[cfg(target_arch = "aarch64")]
            neon: matches!(size_of::<T>(), 4 | 8) && simd_level().as_neon().is_some(),
            scratch: RefCell::new(Box::new(Scratch {
                transposed: [T::default(); FL_CHUNK_SIZE],
                logical: [const { MaybeUninit::uninit() }; FL_CHUNK_SIZE],
            })),
        })
    }

    /// Reconstruct one chunk in logical order. The NEON path transposes in registers.
    fn decode_logical(
        &self,
        chunk: usize,
        scratch: &mut [T; FL_CHUNK_SIZE],
        output: &mut [MaybeUninit<T>; FL_CHUNK_SIZE],
    ) {
        let base = self.bases[chunk * LANES..]
            .first_chunk::<LANES>()
            .vortex_expect("one base per lane");
        match &self.deltas {
            Deltas::Primitive(deltas) => {
                let deltas = deltas[chunk * FL_CHUNK_SIZE..]
                    .first_chunk::<FL_CHUNK_SIZE>()
                    .vortex_expect("deltas hold whole chunks");
                #[cfg(target_arch = "aarch64")]
                if self.neon {
                    // SAFETY: The constructor checked that this CPU supports NEON.
                    return unsafe { super::neon::undelta(deltas, base, output) };
                }
                Delta::undelta::<LANES>(deltas, base, scratch);
            }
            Deltas::Packed(packed) => {
                let (block, bit_width) = packed.block(chunk);
                let patches = packed.patches(chunk);
                if patches.is_empty() {
                    // SAFETY: PackedChunks validated one chunk at this width.
                    unsafe { Delta::unchecked_undelta_pack(bit_width, block, base, scratch) };
                } else {
                    let unpack = |values: &mut [T; FL_CHUNK_SIZE]| {
                        // SAFETY: PackedChunks validated one chunk at this width.
                        unsafe { BitPacking::unchecked_unpack(bit_width, block, values) };
                        for &(index, value) in patches {
                            values[index] = value;
                        }
                    };
                    #[cfg(target_arch = "aarch64")]
                    if self.neon {
                        unpack(scratch);
                        // SAFETY: The constructor checked that this CPU supports NEON.
                        return unsafe { super::neon::undelta(scratch, base, output) };
                    }
                    let mut unpacked = [T::default(); FL_CHUNK_SIZE];
                    unpack(&mut unpacked);
                    Delta::undelta::<LANES>(&unpacked, base, scratch);
                }
            }
        }
        self.untranspose.apply_uninit(scratch, output);
    }

    pub(crate) fn decode_into(&self, chunk: usize, output: &mut [T; FL_CHUNK_SIZE]) {
        // SAFETY: MaybeUninit has the same layout as T. T is an unsigned integer and
        // decode_chunk initializes every element.
        self.decode_chunk(chunk, unsafe { &mut *output.as_mut_ptr().cast() });
    }

    /// Decode every chunk into a buffer of `num_chunks * 1024` values.
    pub(crate) fn decode_all(&self) -> Buffer<T> {
        let len = self.num_chunks * FL_CHUNK_SIZE;
        let mut output = BufferMut::<T>::with_capacity(len);
        let (chunks, _) = output.spare_capacity_mut()[..len].as_chunks_mut::<FL_CHUNK_SIZE>();
        for (chunk, output) in chunks.iter_mut().enumerate() {
            self.decode_chunk(chunk, output);
        }
        // SAFETY: every chunk was initialized above.
        unsafe { output.set_len(len) };
        output.freeze()
    }
}

// SAFETY: `decode_chunk` untransposes into every value of `dst`, and `decode_indices` writes one
// value for each index.
unsafe impl<T, const LANES: usize> ChunkDecoder<T> for DeltaChunks<T, LANES>
where
    T: NativePType + Delta,
{
    fn decode_chunk(&self, chunk_idx: usize, dst: &mut [MaybeUninit<T>; FL_CHUNK_SIZE]) {
        let transposed = &mut self.scratch.borrow_mut().transposed;
        self.decode_logical(chunk_idx, transposed, dst);
    }

    fn decode_indices(&self, chunk_idx: usize, indices: &[usize], dst: &mut [MaybeUninit<T>]) {
        // A value depends on the earlier values of its lane, so the whole chunk is decoded.
        let mut scratch = self.scratch.borrow_mut();
        let Scratch {
            transposed,
            logical,
        } = &mut **scratch;
        self.decode_logical(chunk_idx, transposed, logical);
        for (dst, &index) in dst.iter_mut().zip_eq(indices) {
            // SAFETY: the untranspose initialized every value of the chunk.
            dst.write(unsafe { logical[index].assume_init() });
        }
    }
}

/// The packed blocks of bit-packed deltas, one per chunk, and their patches by chunk.
struct PackedChunks<T> {
    packed: Buffer<T>,
    blocks: Blocks,
    /// The patches within the chunks, as (position in chunk, value), grouped by chunk.
    patches: Vec<(usize, T)>,
    /// `patches[patch_starts[c]..patch_starts[c + 1]]` are the patches of chunk `c`.
    patch_starts: Vec<usize>,
}

/// Where the packed block of each chunk is.
enum Blocks {
    /// Every block has `bit_width` bits per value; chunk `c` is block `first + c`.
    Global { bit_width: usize, first: usize },
    /// Block `b` lies between byte boundaries `offsets[b]` and `offsets[b + 1]`, relative to
    /// `offsets[0]`; chunk `c` is block `first + c`.
    Blocked { offsets: Buffer<u64>, first: usize },
}

impl<T: NativePType + BitPacking> PackedChunks<T> {
    fn new(
        deltas: PackedDeltas<'_>,
        num_chunks: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let bp = deltas.packed();
        let first = deltas.first_block();
        let packed = crate::block::packed_buffer::<T>(bp)?;
        let blocks = match bp.bit_widths() {
            BitWidthsView::Global(bit_width) => {
                let bit_width = usize::from(bit_width);
                vortex_ensure!(
                    bit_width <= 8 * size_of::<T>(),
                    "invalid packed Delta bit width {bit_width}"
                );
                let words = FL_CHUNK_SIZE * bit_width / (8 * size_of::<T>());
                vortex_ensure!(
                    (first + num_chunks) * words <= packed.len(),
                    "packed deltas hold too few blocks"
                );
                Blocks::Global { bit_width, first }
            }
            BitWidthsView::Blocked(offsets) => {
                // The validated offsets bound every block to its bit width within `packed`.
                let offsets = execute_block_offsets(bp, offsets, ctx)?;
                vortex_ensure!(
                    first + num_chunks < offsets.len(),
                    "packed deltas hold too few blocks"
                );
                Blocks::Blocked { offsets, first }
            }
        };
        let blocks_range = first..first + num_chunks;
        let patches = chunk_patches::<T>(bp, &blocks_range, ctx)?;
        let mut patch_starts = Vec::with_capacity(num_chunks + 1);
        let mut start = 0;
        for chunk in 0..=num_chunks {
            start +=
                patches[start..].partition_point(|&(position, _)| position < chunk * FL_CHUNK_SIZE);
            patch_starts.push(start);
        }
        let patches = patches
            .into_iter()
            .map(|(position, value)| (position % FL_CHUNK_SIZE, value))
            .collect();
        Ok(Self {
            packed,
            blocks,
            patches,
            patch_starts,
        })
    }

    /// The packed block of chunk `chunk` and its bit width.
    fn block(&self, chunk: usize) -> (&[T], usize) {
        match &self.blocks {
            Blocks::Global { bit_width, first } => {
                let words = FL_CHUNK_SIZE * bit_width / (8 * size_of::<T>());
                (&self.packed[(first + chunk) * words..][..words], *bit_width)
            }
            Blocks::Blocked { offsets, first } => {
                let block = first + chunk;
                let base = offsets[0];
                // Validation bounds these differences by the packed buffer's usize length.
                let start = (offsets[block] - base) as usize;
                let end = (offsets[block + 1] - base) as usize;
                (
                    &self.packed[start / size_of::<T>()..end / size_of::<T>()],
                    (end - start) / 128,
                )
            }
        }
    }

    /// The patches of chunk `chunk`, as (position in chunk, value).
    fn patches(&self, chunk: usize) -> &[(usize, T)] {
        &self.patches[self.patch_starts[chunk]..self.patch_starts[chunk + 1]]
    }
}

/// The patches of `bp` that fall within `blocks`, as positions counted from the start of the
/// first block, in ascending order.
fn chunk_patches<T: NativePType>(
    bp: ArrayView<'_, BitPacked>,
    blocks: &Range<usize>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<(usize, T)>> {
    let Some(patches) = bp.patches() else {
        return Ok(Vec::new());
    };
    let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let values = patches
        .values()
        .clone()
        .execute::<PrimitiveArray>(ctx)?
        .reinterpret_cast(T::PTYPE);
    let values = values.as_slice::<T>();
    let positions = blocks.start * FL_CHUNK_SIZE..blocks.end * FL_CHUNK_SIZE;
    // Patch indices count from the start of `bp`, which sits `offset` into its first block.
    let shift = usize::from(bp.offset());
    let mut chunk_patches: Vec<(usize, T)> =
        match_each_unsigned_integer_ptype!(indices.ptype(), |P| {
            patches_in_positions(
                indices.as_slice::<P>(),
                values,
                patches.offset(),
                shift,
                positions,
            )
        });
    chunk_patches.sort_unstable_by_key(|&(position, _)| position);
    Ok(chunk_patches)
}

/// The patches whose index, less `patch_offset` plus `shift`, falls within `positions`, as
/// (position counted from `positions.start`, value), in the order of `indices`.
fn patches_in_positions<P: AsPrimitive<usize>, T: Copy>(
    indices: &[P],
    values: &[T],
    patch_offset: usize,
    shift: usize,
    positions: Range<usize>,
) -> Vec<(usize, T)> {
    let start = positions.start;
    indices
        .iter()
        .zip_eq(values)
        .filter_map(|(&index, &value)| {
            let position = AsPrimitive::<usize>::as_(index) - patch_offset + shift;
            positions
                .contains(&position)
                .then(|| (position - start, value))
        })
        .collect()
}
