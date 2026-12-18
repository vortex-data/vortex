// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use fastlanes::BitPacking;
use fastlanes::FL_ORDER;
use fastlanes::FastLanes;
use num_traits::AsPrimitive;
use num_traits::WrappingAdd;
use num_traits::WrappingSub;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::slice::SliceArraySlotsExt;
use vortex_array::block::BlockBuf;
use vortex_array::block::BlockSource;
use vortex_array::block::BlockValidity;
use vortex_array::block::SourceBlock;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArrayExt;
use vortex_fastlanes::BitWidthsView;
use vortex_fastlanes::Delta as FastLanesDelta;
use vortex_mask::Mask;
use vortex_zigzag::ZigZag;
use vortex_zigzag::ZigZagArraySlotsExt;

use crate::Delta;
use crate::DeltaArray;
use crate::DeltaArrayExt;
use crate::DeltaArraySlotsExt;
use crate::STRIP_SIZE;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Reuse FastLanes' native decode and block source when the children have its layout.
/// Keep ZigZag on our fused path, including when wrapped in a lazy slice.
fn fastlanes_view(
    array: ArrayView<'_, Delta>,
) -> VortexResult<Option<vortex_fastlanes::DeltaArray>> {
    if array.order() != 1 || array.strips_per_block() != 1 {
        return Ok(None);
    }
    if !array.deltas().is::<Primitive>()
        && PackedDeltas::try_new(array.deltas()).is_none_or(|packed| packed.is_zigzag())
    {
        return Ok(None);
    }
    FastLanesDelta::try_new(
        array.bases().clone(),
        array.deltas().clone(),
        array.validity()?,
        array.offset(),
        array.len(),
    )
    .map(Some)
}

/// Decompress a [`DeltaArray`] into a [`PrimitiveArray`].
pub fn delta_decompress(
    array: &DeltaArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    if let Some(fastlanes) = fastlanes_view(array.as_view())? {
        return fastlanes.into_array().execute::<PrimitiveArray>(ctx);
    }
    let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
    let start = array.offset();
    let end = start + array.len();
    let validity = array.validity()?;

    let original_ptype = bases.ptype();
    let bases = bases.reinterpret_cast(original_ptype.to_unsigned());

    let decoded = match_each_unsigned_integer_ptype!(bases.ptype(), |T| {
        let buffer = DeltaBlocks::<T, { T::LANES }, { T::T }>::for_array(
            array.as_view(),
            bases.to_buffer(),
            ctx,
        )?
        .decode_all();
        let buffer = buffer.slice(start..end);
        PrimitiveArray::new(buffer, validity)
    });

    Ok(decoded.reinterpret_cast(original_ptype))
}

/// Residuals that Delta can consume directly without materializing a child first.
pub(crate) fn can_decode_directly(deltas: &ArrayRef) -> bool {
    deltas.is::<Primitive>()
        || deltas
            .as_opt::<ZigZag>()
            .is_some_and(|zz| zz.encoded().is::<Primitive>())
        || PackedDeltas::try_new(deltas).is_some()
}

/// Stream decoded blocks into a parent without allocating Delta's full logical output.
pub(crate) fn delta_source(
    array: ArrayView<'_, Delta>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>> {
    if let Some(fastlanes) = fastlanes_view(array)? {
        return FastLanesDelta::block_source(fastlanes.as_view(), ctx);
    }
    if !can_decode_directly(array.deltas()) {
        return Ok(None);
    }
    let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
    let bases = bases.reinterpret_cast(bases.ptype().to_unsigned());
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    Ok(Some(match_each_unsigned_integer_ptype!(
        bases.ptype(),
        |T| {
            let blocks =
                DeltaBlocks::<T, { T::LANES }, { T::T }>::for_array(array, bases.to_buffer(), ctx)?;
            let block_size = blocks.block_size();
            Box::new(DeltaSource {
                blocks,
                offset: array.offset(),
                validity,
                cached_blk: None,
                cached_buf: if !array.is_empty() && block_size > STRIP_SIZE {
                    vec![T::default(); block_size]
                } else {
                    Vec::new()
                },
            }) as Box<dyn BlockSource>
        }
    )))
}

struct DeltaSource<T, const LANES: usize, const ROWS: usize> {
    blocks: DeltaBlocks<T, LANES, ROWS>,
    offset: usize,
    validity: Mask,
    cached_blk: Option<usize>,
    cached_buf: Vec<T>,
}

impl<T, const LANES: usize, const ROWS: usize> BlockSource for DeltaSource<T, LANES, ROWS>
where
    T: NativePType + FastLanes + BitPacking + WrappingAdd + WrappingSub,
{
    fn validity(&self) -> &Mask {
        &self.validity
    }

    fn block_offset(&self) -> usize {
        self.offset % STRIP_SIZE
    }

    fn fill<'s>(
        &'s mut self,
        rows: Range<usize>,
        scratch: &mut BlockBuf,
        _: &mut BlockValidity<'_>,
    ) -> VortexResult<SourceBlock<'s>> {
        let start = self.offset + rows.start;
        let block_size = self.blocks.block_size();
        let blk = start / block_size;
        let within = start % block_size;

        if self.blocks.strips_per_block == 1 {
            let dst = scratch.values_mut::<T>(STRIP_SIZE);
            self.blocks.decode_block(blk, dst);
            Ok(SourceBlock::Scratch {
                offset: within,
                len: rows.len(),
            })
        } else {
            if self.cached_blk != Some(blk) {
                self.blocks.decode_block(blk, &mut self.cached_buf);
                self.cached_blk = Some(blk);
            }
            let dst = scratch.values_mut::<T>(rows.len());
            dst.copy_from_slice(&self.cached_buf[within..within + rows.len()]);
            Ok(SourceBlock::Scratch {
                offset: 0,
                len: rows.len(),
            })
        }
    }
}

/// Bit-packed (and optionally zigzag-wrapped) deltas whose 1,024-element strips line up with
/// `BitPacked` blocks.
#[derive(Clone, Copy)]
pub(crate) struct PackedDeltas<'a> {
    packed: ArrayView<'a, BitPacked>,
    /// The first packed 1,024-element strip holding deltas.
    first_strip: usize,
    /// Whether the packed values are zigzag-encoded signed deltas.
    zigzag: bool,
}

impl<'a> PackedDeltas<'a> {
    /// Matches `BitPacked`, `Slice(BitPacked)`, `ZigZag(BitPacked)`, `ZigZag(Slice(BitPacked))`,
    /// `Slice(ZigZag(BitPacked))`, or `Slice(ZigZag(Slice(BitPacked)))` starting on a 1,024-element
    /// strip boundary.
    pub(crate) fn try_new(deltas: &'a ArrayRef) -> Option<Self> {
        let (inner, outer_start) = match deltas.as_opt::<Slice>() {
            Some(slice) => (slice.child(), slice.data().slice_range().start),
            None => (deltas, 0),
        };
        let (after_zz, zigzag) = match inner.as_opt::<ZigZag>() {
            Some(zz) => (zz.encoded(), true),
            None => (inner, false),
        };
        let (packed, inner_start) = match after_zz.as_opt::<BitPacked>() {
            Some(bp) => (bp, 0),
            None => {
                let slice = after_zz.as_opt::<Slice>()?;
                let start = slice.data().slice_range().start;
                (slice.child().as_opt::<BitPacked>()?, start)
            }
        };
        let start = usize::from(packed.offset())
            .checked_add(outer_start)?
            .checked_add(inner_start)?;
        start.is_multiple_of(STRIP_SIZE).then_some(Self {
            packed,
            first_strip: start / STRIP_SIZE,
            zigzag,
        })
    }

    pub(crate) fn packed(&self) -> ArrayView<'a, BitPacked> {
        self.packed
    }

    pub(crate) fn first_strip(&self) -> usize {
        self.first_strip
    }

    pub(crate) fn is_zigzag(&self) -> bool {
        self.zigzag
    }
}

/// Block decoder for `vortex.delta`.
pub(crate) struct DeltaBlocks<T, const LANES: usize, const ROWS: usize> {
    bases: Buffer<T>,
    deltas: DeltasSource<T>,
    num_blocks: usize,
    order: u32,
    strips_per_block: usize,
}

enum DeltasSource<T> {
    Primitive { values: Buffer<T>, zigzag: bool },
    Packed(PackedStrips<T>),
}

impl<T, const LANES: usize, const ROWS: usize> DeltaBlocks<T, LANES, ROWS>
where
    T: NativePType + FastLanes + BitPacking + WrappingAdd + WrappingSub,
{
    pub(crate) fn for_array(
        array: ArrayView<'_, Delta>,
        bases: Buffer<T>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let delta_child = array.deltas();
        let order = array.order();
        let strips_per_block = array.strips_per_block();
        let block_size = array.block_size();
        vortex_ensure!(
            delta_child.len().is_multiple_of(block_size),
            "deltas length ({}) must be a multiple of block_size ({block_size})",
            delta_child.len()
        );
        let num_blocks = delta_child.len() / block_size;
        let expected_bases = num_blocks * order as usize * LANES;
        vortex_ensure!(
            bases.len() == expected_bases,
            "expected {expected_bases} bases, got {}",
            bases.len()
        );

        let deltas = if let Some(packed) = PackedDeltas::try_new(delta_child) {
            let num_strips = num_blocks * strips_per_block;
            DeltasSource::Packed(PackedStrips::new(packed, num_strips, ctx)?)
        } else {
            // Leave the residuals unsigned until reconstruction. This also works when
            // ZigZag wraps a compressed child that materializes as a primitive array.
            let (child, zigzag) = match delta_child.as_opt::<ZigZag>() {
                Some(zz) => (zz.encoded(), true),
                None => (delta_child, false),
            };
            let executed = child
                .clone()
                .execute::<PrimitiveArray>(ctx)?
                .reinterpret_cast(T::PTYPE);
            DeltasSource::Primitive {
                values: executed.into_buffer(),
                zigzag,
            }
        };

        Ok(Self {
            bases,
            deltas,
            num_blocks,
            order,
            strips_per_block,
        })
    }

    #[inline]
    pub(crate) fn block_size(&self) -> usize {
        self.strips_per_block * STRIP_SIZE
    }

    /// Decode every block into a contiguous buffer of `num_blocks * block_size` elements.
    pub(crate) fn decode_all(&self) -> Buffer<T> {
        let block_size = self.block_size();
        let total = self.num_blocks * block_size;
        if total == 0 {
            return Buffer::empty();
        }
        let mut output = BufferMut::<T>::zeroed(total);
        let out_slice = output.as_mut_slice();
        for blk in 0..self.num_blocks {
            let dst = &mut out_slice[blk * block_size..(blk + 1) * block_size];
            self.decode_block(blk, dst);
        }
        output.freeze()
    }

    /// Decode block `blk` into `output` (which must have length `block_size`).
    pub(crate) fn decode_block(&self, blk: usize, output: &mut [T]) {
        debug_assert_eq!(output.len(), self.block_size());
        let strip_len = self.strips_per_block * ROWS;
        let mut acc = [T::zero(); LANES];
        let mut slope = [T::zero(); LANES];

        if self.order == 1 {
            let base = &self.bases[blk * LANES..(blk + 1) * LANES];
            acc.copy_from_slice(base);
        } else {
            debug_assert_eq!(self.order, 2);
            let b0 = &self.bases[blk * 2 * LANES..blk * 2 * LANES + LANES];
            let b1 = &self.bases[blk * 2 * LANES + LANES..blk * 2 * LANES + 2 * LANES];
            for l in 0..LANES {
                let s = b1[l].wrapping_sub(&b0[l]);
                slope[l] = s;
                acc[l] = b0[l].wrapping_sub(&s);
            }
        }

        let mut unpacked = [T::zero(); STRIP_SIZE];

        for s in 0..self.strips_per_block {
            let strip_idx = blk * self.strips_per_block + s;
            let (strip, zigzag): (&[T; STRIP_SIZE], bool) = match &self.deltas {
                DeltasSource::Primitive { values, zigzag } => {
                    let slice = values[strip_idx * STRIP_SIZE..]
                        .first_chunk::<STRIP_SIZE>()
                        .vortex_expect("deltas hold whole strips");
                    (slice, *zigzag)
                }
                DeltasSource::Packed(packed) => {
                    let (block, bit_width) = packed.strip(strip_idx);
                    // SAFETY: `PackedStrips::new` validated every strip's packed length and bit width.
                    unsafe { BitPacking::unchecked_unpack(bit_width, block, &mut unpacked) };
                    for &(pos, val) in packed.patches(strip_idx) {
                        unpacked[pos] = val;
                    }
                    (&unpacked, packed.zigzag)
                }
            };

            match (self.order, zigzag) {
                (1, false) => undelta_strip_8way::<T, LANES, ROWS, 1, false>(
                    strip, &mut acc, &mut slope, output, strip_len, s,
                ),
                (1, true) => undelta_strip_8way::<T, LANES, ROWS, 1, true>(
                    strip, &mut acc, &mut slope, output, strip_len, s,
                ),
                (2, false) => undelta_strip_8way::<T, LANES, ROWS, 2, false>(
                    strip, &mut acc, &mut slope, output, strip_len, s,
                ),
                (2, true) => undelta_strip_8way::<T, LANES, ROWS, 2, true>(
                    strip, &mut acc, &mut slope, output, strip_len, s,
                ),
                _ => unreachable!("order validated to be 1 or 2"),
            }
        }
    }
}

/// Branchless zigzag decode from unsigned `T` to two's-complement unsigned bit pattern `T`.
#[inline]
pub(crate) fn unzigzag<T: FastLanes + WrappingSub>(raw: T) -> T {
    (raw >> 1) ^ T::zero().wrapping_sub(&(raw & T::one()))
}

/// Portable 8-way ILP undelta + optional branchless un-zigzag + transpose for one 1,024-element
/// strip.
#[inline(never)]
fn undelta_strip_8way<
    T,
    const LANES: usize,
    const ROWS: usize,
    const ORDER: u32,
    const ZIGZAG: bool,
>(
    strip: &[T; STRIP_SIZE],
    acc: &mut [T; LANES],
    slope: &mut [T; LANES],
    output: &mut [T],
    strip_len: usize,
    strip_in_block: usize,
) where
    T: NativePType + FastLanes + WrappingAdd + WrappingSub,
{
    // First-order 1K uses FastLanes' lane numbering, including for ZigZag.
    #[cfg(target_arch = "aarch64")]
    if matches!(size_of::<T>(), 4 | 8)
        && (ORDER == 2 || strip_len != ROWS)
        && vortex_buffer::simd_level().as_neon().is_some()
    {
        // SAFETY: NEON support was checked above.
        return unsafe {
            neon::reconstruct::<T, LANES, ROWS, ORDER, ZIGZAG>(
                strip,
                acc,
                slope,
                output,
                strip_len,
                strip_in_block,
            )
        };
    }

    let order_groups = ROWS / 8;
    let mut tile = [[T::zero(); ROWS]; 8];
    let row_offset = strip_in_block * ROWS;

    let mut l_base = 0;
    while l_base < LANES {
        let mut v = [
            acc[l_base],
            acc[l_base + 1],
            acc[l_base + 2],
            acc[l_base + 3],
            acc[l_base + 4],
            acc[l_base + 5],
            acc[l_base + 6],
            acc[l_base + 7],
        ];
        let mut sl = if ORDER == 2 {
            [
                slope[l_base],
                slope[l_base + 1],
                slope[l_base + 2],
                slope[l_base + 3],
                slope[l_base + 4],
                slope[l_base + 5],
                slope[l_base + 6],
                slope[l_base + 7],
            ]
        } else {
            [T::zero(); 8]
        };

        for o in 0..order_groups {
            let fl_base = FL_ORDER[o] * 16 + l_base;
            for r8 in 0..8 {
                let row = o * 8 + r8;
                let src = &strip[fl_base + r8 * 128..fl_base + r8 * 128 + 8];
                for k in 0..8 {
                    let raw = src[k];
                    let d = if ZIGZAG { unzigzag(raw) } else { raw };
                    if ORDER == 1 {
                        v[k] = v[k].wrapping_add(&d);
                    } else {
                        sl[k] = sl[k].wrapping_add(&d);
                        v[k] = v[k].wrapping_add(&sl[k]);
                    }
                    tile[k][row] = v[k];
                }
            }
        }

        acc[l_base..l_base + 8].copy_from_slice(&v);
        if ORDER == 2 {
            slope[l_base..l_base + 8].copy_from_slice(&sl);
        }

        for (k, lane_vals) in tile.iter().enumerate() {
            let lane = l_base + k;
            let dst_start = if ORDER == 1 && strip_len == ROWS {
                fastlanes::transpose(lane)
            } else {
                lane * strip_len + row_offset
            };
            output[dst_start..dst_start + ROWS].copy_from_slice(lane_vals);
        }

        l_base += 8;
    }
}

/// Packed strips of bit-packed deltas and their per-strip patches.
struct PackedStrips<T> {
    packed: Buffer<T>,
    blocks: StripBlocks,
    patches: Vec<(usize, T)>,
    patch_starts: Vec<usize>,
    zigzag: bool,
}

enum StripBlocks {
    Global { bit_width: usize, first: usize },
    Blocked { offsets: Buffer<u64>, first: usize },
}

impl<T: NativePType + BitPacking> PackedStrips<T> {
    fn new(
        deltas: PackedDeltas<'_>,
        num_strips: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let bp = deltas.packed();
        let first = deltas.first_strip();
        let packed = packed_buffer::<T>(bp)?;
        let blocks = match bp.bit_widths() {
            BitWidthsView::Global(bit_width) => {
                let bit_width = usize::from(bit_width);
                vortex_ensure!(
                    bit_width <= 8 * size_of::<T>(),
                    "invalid packed Delta bit width {bit_width}"
                );
                let words = STRIP_SIZE * bit_width / (8 * size_of::<T>());
                vortex_ensure!(
                    (first + num_strips) * words <= packed.len(),
                    "packed deltas hold too few strips"
                );
                StripBlocks::Global { bit_width, first }
            }
            BitWidthsView::Blocked(offsets) => {
                let offsets = execute_block_offsets(bp, offsets, ctx)?;
                vortex_ensure!(
                    first + num_strips < offsets.len(),
                    "packed deltas hold too few strips"
                );
                StripBlocks::Blocked { offsets, first }
            }
        };

        let strip_range = first..first + num_strips;
        let patches = strip_patches::<T>(bp, &strip_range, ctx)?;
        let mut patch_starts = Vec::with_capacity(num_strips + 1);
        let mut start = 0;
        for strip in 0..=num_strips {
            start += patches[start..].partition_point(|&(pos, _)| pos < strip * STRIP_SIZE);
            patch_starts.push(start);
        }
        let patches = patches
            .into_iter()
            .map(|(pos, val)| (pos % STRIP_SIZE, val))
            .collect();

        Ok(Self {
            packed,
            blocks,
            patches,
            patch_starts,
            zigzag: deltas.is_zigzag(),
        })
    }

    fn strip(&self, strip: usize) -> (&[T], usize) {
        match &self.blocks {
            StripBlocks::Global { bit_width, first } => {
                let words = STRIP_SIZE * bit_width / (8 * size_of::<T>());
                (&self.packed[(first + strip) * words..][..words], *bit_width)
            }
            StripBlocks::Blocked { offsets, first } => {
                let block = first + strip;
                let base = offsets[0];
                // Validation bounds these differences by `packed_len`, which fits in `usize`.
                #[expect(clippy::cast_possible_truncation)]
                let start = (offsets[block] - base) as usize;
                #[expect(clippy::cast_possible_truncation)]
                let end = (offsets[block + 1] - base) as usize;
                (
                    &self.packed[start / size_of::<T>()..end / size_of::<T>()],
                    (end - start) / 128,
                )
            }
        }
    }

    fn patches(&self, strip: usize) -> &[(usize, T)] {
        &self.patches[self.patch_starts[strip]..self.patch_starts[strip + 1]]
    }
}

/// Read packed words from `bp`, aligning a file-backed slice if needed.
pub(crate) fn packed_buffer<T: NativePType>(
    bp: ArrayView<'_, BitPacked>,
) -> VortexResult<Buffer<T>> {
    let bytes = bp
        .packed()
        .try_to_host_sync()?
        .aligned(Alignment::of::<T>());
    vortex_ensure!(
        bytes.len().is_multiple_of(size_of::<T>()),
        "packed buffer of {} bytes holds no whole number of values",
        bytes.len()
    );
    Ok(Buffer::from_byte_buffer(bytes))
}

/// Execute and validate blocked byte offsets for a `BitPacked` array.
pub(crate) fn execute_block_offsets(
    bp: ArrayView<'_, BitPacked>,
    offsets: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Buffer<u64>> {
    let offsets = offsets.clone().execute::<PrimitiveArray>(ctx)?;
    let max_bit_width = bp.dtype().as_ptype().bit_width() as u64;
    let packed_len = bp.packed().len() as u64;
    let out: Buffer<u64> = match_each_unsigned_integer_ptype!(offsets.ptype(), |I| {
        let slice = offsets.as_slice::<I>();
        let mut buf = BufferMut::<u64>::with_capacity(slice.len());
        for &v in slice {
            buf.push(AsPrimitive::<u64>::as_(v));
        }
        buf.freeze()
    });
    if let Some(&base) = out.first() {
        for pair in out.windows(2) {
            let start = pair[0];
            let end = pair[1];
            vortex_ensure!(
                base <= start && start <= end && end - base <= packed_len,
                "invalid BitPacked block offsets ({start}..{end}, base {base}, len {packed_len})"
            );
            let size = end - start;
            vortex_ensure!(
                (start - base).is_multiple_of(128)
                    && size.is_multiple_of(128)
                    && size / 128 <= max_bit_width,
                "BitPacked block boundaries ({start}..{end}) have unsupported bit width"
            );
        }
    }
    Ok(out)
}

fn strip_patches<T: NativePType>(
    bp: ArrayView<'_, BitPacked>,
    strips: &Range<usize>,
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
    let positions = strips.start * STRIP_SIZE..strips.end * STRIP_SIZE;
    let shift = usize::from(bp.offset());
    let mut result: Vec<(usize, T)> = match_each_unsigned_integer_ptype!(indices.ptype(), |P| {
        patches_in_positions(
            indices.as_slice::<P>(),
            values,
            patches.offset(),
            shift,
            positions,
        )
    });
    result.sort_unstable_by_key(|&(pos, _)| pos);
    Ok(result)
}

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
        .zip(values.iter())
        .filter_map(|(&index, &value)| {
            let pos = AsPrimitive::<usize>::as_(index) - patch_offset + shift;
            positions.contains(&pos).then(|| (pos - start, value))
        })
        .collect()
}
