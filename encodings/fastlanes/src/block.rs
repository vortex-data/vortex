// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Block sources and ops for BitPacked and FoR, to start and extend a
//! [`BlockProgram`](vortex_array::block::BlockProgram).
//!
//! BitPacked emits blocks by unpacking one FastLanes chunk at a time ([`PackedSource`]), with the
//! same [`UnpackStrategy`] the level-wise unpack uses. FoR over BitPacked with one reference is a
//! source too, unpacking with FastLanes' fused unpack-and-add ([`FoRStrategy`]). FoR over any
//! other child adds its references to each block ([`AddReference`], [`AddReferences`]).

use std::any::Any;
use std::mem::MaybeUninit;
use std::ops::Range;

use fastlanes::FoR as FastLanesFoR;
use num_traits::AsPrimitive;
use num_traits::WrappingAdd;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Patched;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::patched::IntegerPatchStrategy;
use vortex_array::arrays::patched::PatchReplace;
use vortex_array::arrays::patched::PatchStrategy;
use vortex_array::arrays::patched::PatchedArrayExt;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::block::Block;
use vortex_array::block::BlockBuf;
use vortex_array::block::BlockOp;
use vortex_array::block::BlockOut;
use vortex_array::block::BlockPatches;
use vortex_array::block::BlockSource;
use vortex_array::block::BlockValidity;
use vortex_array::block::OutputBlockSource;
use vortex_array::block::SourceBlock;
use vortex_array::block::Values;
use vortex_array::block::Written;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PhysicalPType;
use vortex_array::match_each_integer_ptype;
use vortex_array::patches::Patches;
use vortex_array::scalar::Scalar;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_compute::lane_kernels::IndexedSinkExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::FoR;
use crate::FoRArrayExt;
use crate::FoRArraySlotsExt;
use crate::FoRReferences;
use crate::bitpack_decompress::execute_block_offsets;
use crate::unpack_iter::BitPackingStrategy;
use crate::unpack_iter::UnpackStrategy;
use crate::unpack_iter::physical_output;
use crate::unpack_iter::validate_packed;

/// BitPacked's block source, with global or per-block widths.
pub(crate) fn packed_source(
    bp: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>> {
    match_each_integer_ptype!(bp.dtype().as_ptype(), |T| {
        packed_source_with::<T, _>(
            bp,
            BitPackingStrategy,
            true,
            bp.patches(),
            |value| value,
            ctx,
        )
    })
}

/// FoR's block source over a BitPacked child with one global reference: FastLanes' fused
/// unpack adds the reference to each chunk while it unpacks it, as FoR's own execute does. FoR's
/// execute also unpacks fused under per-chunk references that line up with BitPacked's chunks;
/// as a source those take the BitPacked leaf and FoR's per-chunk op instead.
pub(crate) fn for_block_source(
    array: ArrayView<'_, FoR>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>> {
    let FoRReferences::Global(reference) = array.references() else {
        return Ok(None);
    };
    let encoded = array.encoded();
    let (bp, patches) = if let Some(bp) = encoded.as_opt::<BitPacked>() {
        (bp, bp.patches())
    } else if let Some(patched) = encoded.as_opt::<Patched>()
        && matches!(
            patched.strategy(),
            PatchStrategy::Integer(IntegerPatchStrategy::Replace)
        )
        && let Some(bp) = patched.inner().as_opt::<BitPacked>()
        && bp.patches().is_none()
    {
        // The wrapper replaces residuals before FoR adds its reference. The fused source
        // adds the same reference to each replacement as it does to inline exceptions.
        (bp, Some(patched.absolute_patches(ctx)?))
    } else {
        return Ok(None);
    };
    match_each_integer_ptype!(bp.dtype().as_ptype(), |T| {
        for_source_typed::<T>(bp, patches, reference, ctx)
    })
}

fn for_source_typed<T>(
    bp: ArrayView<'_, BitPacked>,
    patches: Option<Patches>,
    reference: &Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>>
where
    T: PhysicalPType<Physical: FastLanesFoR> + WrappingAdd + AsPrimitive<T::Physical>,
{
    let reference = reference
        .as_primitive()
        .typed_value::<T>()
        .vortex_expect("FoR reference is non-null");
    // FastLanes' fused unpack needs initialized output, so writing into the final allocation would
    // zero each chunk first, which costs more than decoding into scratch and copying it out.
    packed_source_with::<T, _>(
        bp,
        FoRStrategy(reference.as_()),
        false,
        patches,
        |value: T| value.wrapping_add(&reference),
        ctx,
    )
}

/// Unpacks a chunk and adds a reference in one pass.
struct FoRStrategy<P>(P);

impl<T: PhysicalPType<Physical: FastLanesFoR>> UnpackStrategy<T> for FoRStrategy<T::Physical> {
    unsafe fn unpack_chunk(
        &self,
        bit_width: usize,
        chunk: &[T::Physical],
        dst: &mut [T::Physical],
    ) {
        // SAFETY: the caller guarantees the sizes `unchecked_unfor_pack` requires.
        unsafe { T::Physical::unchecked_unfor_pack(bit_width, chunk, self.0, dst) }
    }
}

/// A source unpacking each chunk of `bp` with `strategy`, and patching its values mapped by
/// `patch`. With `direct_output`, it offers to unpack full chunks into the final allocation.
fn packed_source_with<T, S>(
    bp: ArrayView<'_, BitPacked>,
    strategy: S,
    direct_output: bool,
    patches: Option<Patches>,
    patch: impl Fn(T) -> T,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>>
where
    T: PhysicalPType,
    S: UnpackStrategy<T> + Send + 'static,
{
    let offset = usize::from(bp.offset());
    let packed = packed_buffer::<T::Physical>(bp)?;
    let widths = match bp.bit_widths() {
        BitWidthsView::Global(width) => {
            let width = usize::from(width);
            vortex_ensure!(
                width <= 8 * size_of::<T>(),
                "bit width {width} is wider than {}",
                bp.dtype()
            );
            validate_packed::<T>(packed.len(), width, offset, bp.len())?;
            PackedWidths::Global(width)
        }
        BitWidthsView::Blocked(offsets) => {
            PackedWidths::Blocked(execute_block_offsets(bp, offsets, ctx)?)
        }
    };
    let validity = BitPackedArrayExt::validity(&bp).execute_mask(bp.len(), ctx)?;
    let patches = patches
        .map(|patches| BlockPatches::try_new(&patches, ctx, |_, value: T| patch(value)))
        .transpose()?;
    Ok(Some(Box::new(PackedSource::<T, S> {
        strategy,
        packed,
        widths,
        wrapper_patches: None,
        direct_output,
        validity,
        offset,
        patches,
    })))
}

/// Read the packed words, aligning a file-backed slice if needed.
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

/// Unpacks the FastLanes chunks under each requested range with its strategy.
struct PackedSource<T: PhysicalPType, S> {
    strategy: S,
    packed: Buffer<T::Physical>,
    widths: PackedWidths,
    validity: Mask,
    /// The position of the first row within the first chunk.
    offset: usize,
    patches: Option<BlockPatches<T>>,
    wrapper_patches: Option<PatchReplace<T>>,
    /// Whether `strategy` unpacks into uninitialized memory, so full chunks may go straight into
    /// the final allocation.
    direct_output: bool,
}

enum PackedWidths {
    Global(usize),
    /// Validated absolute byte offsets, including the ending boundary.
    Blocked(Buffer<u64>),
}

impl<T: PhysicalPType, S: UnpackStrategy<T>> PackedSource<T, S> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn apply_patches(&mut self, start: usize, values: &mut [T], validity: &mut BlockValidity<'_>) {
        if let Some(patches) = &mut self.patches {
            patches.apply(start, values, validity);
        }
        if let Some(patches) = &mut self.wrapper_patches {
            patches.apply(start, values, validity);
        }
    }

    fn packed_chunk(&self, chunk: usize) -> (usize, &[T::Physical]) {
        let (start, width) = match &self.widths {
            PackedWidths::Global(width) => (chunk * 128 * width / size_of::<T>(), *width),
            PackedWidths::Blocked(offsets) => {
                let start = ((offsets[chunk] - offsets[0]) as usize) / size_of::<T>();
                let width = ((offsets[chunk + 1] - offsets[chunk]) / 128) as usize;
                (start, width)
            }
        };
        let packed = &self.packed[start..][..128 * width / size_of::<T>()];
        (width, packed)
    }

    fn unpack(&self, chunk: usize, dst: &mut [T::Physical]) {
        let (width, packed) = self.packed_chunk(chunk);
        // SAFETY: both slices hold one complete chunk at this width.
        unsafe { self.strategy.unpack_chunk(width, packed, dst) };
    }
}

impl<T: PhysicalPType, S: UnpackStrategy<T>> OutputBlockSource for PackedSource<T, S> {
    fn fill_output<'a>(
        &mut self,
        rows: Range<usize>,
        output: BlockOut<'a>,
        validity: &mut BlockValidity<'_>,
    ) -> VortexResult<Written<'a>> {
        let position = self.offset + rows.start;
        let chunk = position / FL_CHUNK_SIZE;
        let first = position % FL_CHUNK_SIZE;
        // SAFETY: the full-block unpack initializes every destination slot;
        // the edge path copies only initialized slots from a decoded chunk.
        let mut written = unsafe {
            output.fill_with(|dst: &mut [MaybeUninit<T>]| {
                if first == 0 && dst.len() == FL_CHUNK_SIZE {
                    let (width, packed) = self.packed_chunk(chunk);
                    self.strategy
                        .unpack_chunk_uninit(width, packed, physical_output::<T>(dst));
                } else {
                    self.unpack_partial(chunk, first, dst);
                }
            })
        };
        self.apply_patches(rows.start, written.as_mut_slice::<T>(), validity);
        Ok(written)
    }
}

impl<T: PhysicalPType, S: UnpackStrategy<T>> PackedSource<T, S> {
    // FastLanes always writes 1024 values; only a sliced head or tail needs staging.
    #[inline(never)]
    fn unpack_partial(&self, chunk: usize, first: usize, output: &mut [MaybeUninit<T>]) {
        let mut scratch = [const { MaybeUninit::<T>::uninit() }; FL_CHUNK_SIZE];
        let (width, packed) = self.packed_chunk(chunk);
        // SAFETY: the validated packed chunk initializes all slots in the full-sized scratch.
        unsafe {
            self.strategy
                .unpack_chunk_uninit(width, packed, physical_output::<T>(&mut scratch))
        };
        output.copy_from_slice(&scratch[first..first + output.len()]);
    }
}

impl<T: PhysicalPType, S: UnpackStrategy<T> + Send> BlockSource for PackedSource<T, S> {
    fn try_absorb(&mut self, op: &dyn BlockOp) -> bool {
        if self.wrapper_patches.is_none()
            && let Some(patches) = (op as &dyn Any).downcast_ref::<PatchReplace<T>>()
        {
            self.wrapper_patches = Some(patches.clone());
            return true;
        }
        false
    }

    fn output_source(&mut self) -> Option<&mut dyn OutputBlockSource> {
        self.direct_output
            .then_some(self as &mut dyn OutputBlockSource)
    }

    fn validity(&self) -> &Mask {
        &self.validity
    }

    fn fill<'s>(
        &'s mut self,
        rows: Range<usize>,
        scratch: &mut BlockBuf,
        validity: &mut BlockValidity<'_>,
    ) -> VortexResult<SourceBlock<'s>> {
        let (first, end) = (self.offset + rows.start, self.offset + rows.end);
        let chunk = first / FL_CHUNK_SIZE;
        let chunk_start = chunk * FL_CHUNK_SIZE;
        // A program cuts its blocks at `block_offset`, so each lies in one chunk: unpack it and
        // point at the block's part of it.
        vortex_ensure!(
            end <= chunk_start + FL_CHUNK_SIZE,
            "rows {rows:?} cross a FastLanes chunk"
        );
        let offset = first - chunk_start;
        self.unpack(chunk, scratch.values_mut::<T::Physical>(FL_CHUNK_SIZE));
        let block = &mut scratch.values_mut::<T>(FL_CHUNK_SIZE)[offset..end - chunk_start];
        self.apply_patches(rows.start, block, validity);
        Ok(SourceBlock::Scratch {
            offset,
            len: rows.len(),
        })
    }

    fn block_offset(&self) -> usize {
        self.offset
    }
}

/// FoR's op over a child of any encoding: add the global reference to every value.
struct AddReference<T> {
    reference: T,
}

impl<T: NativePType + WrappingAdd> BlockOp for AddReference<T> {
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let reference = self.reference;
        Ok(block.map(|value: T| value.wrapping_add(&reference)))
    }
}

/// FoR's op over a child of any encoding: add each chunk's reference to its rows.
struct AddReferences<T> {
    references: Buffer<T>,
    offset: usize,
}

impl<T: NativePType + WrappingAdd> AddReferences<T> {
    /// Call `f(rows, reference)` for each run of the block's rows `start..start + len` that falls
    /// in one FoR chunk, with `rows` counted from the block's start.
    fn for_each_chunk(&self, start: usize, len: usize, mut f: impl FnMut(Range<usize>, T)) {
        let mut row = 0;
        while row < len {
            let position = self.offset + start + row;
            let run = (FL_CHUNK_SIZE - position % FL_CHUNK_SIZE).min(len - row);
            f(row..row + run, self.references[position / FL_CHUNK_SIZE]);
            row += run;
        }
    }
}

impl<T: NativePType + WrappingAdd> BlockOp for AddReferences<T> {
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let start = block.start();
        // A block may straddle a FoR chunk boundary, so add each chunk's reference to its rows.
        match block.values {
            Values::Copy { input, mut out } => {
                let input = input.as_slice::<T>();
                self.for_each_chunk(start, input.len(), |rows, reference| {
                    out.push_map(&input[rows], |v| v.wrapping_add(&reference));
                });
                out.finish()
            }
            Values::InPlace(mut block) => {
                let values = block.as_mut_slice::<T>();
                self.for_each_chunk(start, values.len(), |rows, reference| {
                    values[rows].map_into_in_place(|v| v.wrapping_add(&reference));
                });
                Ok(block.written())
            }
            _ => vortex_bail!("FoR cannot add references to these block values"),
        }
    }
}

/// FoR's op over its encoded child of any encoding: add the global reference, or each chunk's
/// reference once the blocked references are canonical. `None` for a zero reference, which
/// changes nothing, and for blocked references not yet executed.
pub(crate) fn for_block_op(array: ArrayView<'_, FoR>) -> VortexResult<Option<Box<dyn BlockOp>>> {
    Ok(match_each_integer_ptype!(array.dtype().as_ptype(), |T| {
        for_block_op_typed::<T>(array)
    }))
}

fn for_block_op_typed<T: NativePType + WrappingAdd>(
    array: ArrayView<'_, FoR>,
) -> Option<Box<dyn BlockOp>> {
    match array.references() {
        FoRReferences::Global(reference) => {
            let reference = reference
                .as_primitive()
                .typed_value::<T>()
                .vortex_expect("FoR reference is non-null");
            // Level-wise execution returns the child as it is, without a copy.
            (reference != T::default())
                .then(|| Box::new(AddReference { reference }) as Box<dyn BlockOp>)
        }
        FoRReferences::Blocked(references) => references.as_opt::<Primitive>().map(|references| {
            Box::new(AddReferences {
                references: references.to_buffer::<T>(),
                offset: usize::from(array.offset()),
            }) as Box<dyn BlockOp>
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::dtype::PType;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_array::test_harness::fusion;
    use vortex_array::test_harness::fusion::fused_chains;
    use vortex_array::test_harness::trace::trace_op;
    use vortex_array::validity::Validity;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BitPacked;
    use crate::BitPackedArrayExt;
    use crate::Delta;
    use crate::DeltaArraySlotsExt;
    use crate::FoR;
    use crate::bitpack_compress::bitpack_encode;
    use crate::bitpack_compress::bitpack_encode_blocked;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn blocked_widths_under_a_parent() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let widths = [0, 3, 11, 1];
        let input =
            PrimitiveArray::from_option_iter((0..3781u32).map(|row| {
                (row % 29 != 0).then_some(row & ((1 << widths[row as usize / 1024]) - 1))
            }));
        let packed = bitpack_encode_blocked(&input, &widths, Some(0), &mut ctx)?.into_array();
        let inner = FoR::try_new(packed, Scalar::from(17u32))?.into_array();
        let array = FoR::try_new(inner, Scalar::from(3u32))?.into_array();
        assert_fuses_like_execute(&array.slice(37..3241)?, 1)
    }

    #[rstest]
    #[case::small_full_chunk(0, 1024, false)]
    #[case::single_patch(31, 32, false)]
    #[case::full_chunks(0, 3072, true)]
    #[case::partial_chunks(31, 3079, true)]
    fn patched_writes_into_output(
        #[case] start: usize,
        #[case] end: usize,
        #[case] expect_direct: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rows = 4096u32;
        // The native exceptions include an overlapping wrapper patch and a native-only one.
        let reading = |row: u32| {
            if row.is_multiple_of(1024) {
                1000
            } else {
                row % 127
            }
        };
        let values = PrimitiveArray::from_option_iter(
            (0..rows).map(|row| (!row.is_multiple_of(23)).then_some(reading(row))),
        );
        let packed = bitpack_encode(&values, 7, None, &mut ctx)?;
        assert!(packed.patches().is_some());
        // Row 46 is null and patched valid; row 1023 is valid and patched null.
        let wrapper = [
            (31u32, Some(211u32)),
            (46, Some(216)),
            (1023, None),
            (1024, Some(213)),
            (2048, Some(214)),
            (3078, Some(215)),
        ];
        let patches = Patches::new(
            rows as usize,
            0,
            PrimitiveArray::from_iter(wrapper.map(|(row, _)| row)).into_array(),
            PrimitiveArray::from_option_iter(wrapper.map(|(_, value)| value)).into_array(),
            None,
            &mut ctx,
        )?;
        let array = Patched::from_array_and_patches(packed.into_array(), &patches, &mut ctx)?
            .into_array()
            .slice(start..end)?;
        let trace = fusion::fusion_trace(array.clone(), &SESSION)?;
        assert_eq!(
            trace.contains("fuse absorb parent=vortex.patches"),
            expect_direct,
            "{trace}"
        );
        // The wrapper patches win over the native exceptions at rows 1024 and 2048.
        let expected = PrimitiveArray::from_option_iter((start as u32..end as u32).map(|row| {
            wrapper
                .iter()
                .find(|(patched, _)| *patched == row)
                .map_or_else(
                    || (!row.is_multiple_of(23)).then_some(reading(row)),
                    |(_, value)| *value,
                )
        }));
        assert_arrays_eq!(array, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn layered_patches_apply_from_inner_to_outer() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rows = 4096;
        let values = PrimitiveArray::from_iter((0..rows).map(|i| (i % 64) as u32));
        let mut array = bitpack_encode(&values, 6, None, &mut ctx)?.into_array();
        for replacement in [100u32, 200] {
            let patches = Patches::new(
                rows,
                0,
                buffer![1024u32, 2049].into_array(),
                buffer![replacement, replacement + 1].into_array(),
                None,
                &mut ctx,
            )?;
            array = Patched::from_array_and_patches(array, &patches, &mut ctx)?.into_array();
        }
        let slice = array.slice(31..3079)?;
        let trace = fusion::fusion_trace(slice.clone(), &SESSION)?;
        assert_eq!(
            trace.matches("fuse absorb parent=vortex.patches").count(),
            1,
            "{trace}"
        );
        assert_eq!(
            trace.matches("fuse extend parent=vortex.patches").count(),
            1,
            "{trace}"
        );
        let expected = PrimitiveArray::from_iter((31..3079u32).map(|i| match i {
            1024 => 200,
            2049 => 201,
            _ => i % 64,
        }));
        assert_arrays_eq!(slice, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn delta_streams_partial_packed_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter(
            (0..3510i32).map(|i| (i % 89 != 0).then_some(i + i / 11 - 1800)),
        );
        let delta = Delta::try_from_primitive_array(&input, &mut ctx)?;
        let residuals = delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?;
        let max = residuals.as_slice::<i32>().iter().max().unwrap();
        let width = u8::try_from(32 - max.leading_zeros())?;
        let packed = bitpack_encode(&residuals, width, None, &mut ctx)?;
        let delta = Delta::try_new(
            delta.bases().clone(),
            packed.into_array(),
            delta.validity()?,
            0,
            input.len(),
        )?;
        let array = FoR::try_new(delta.into_array(), Scalar::from(47i32))?.into_array();
        assert_fuses_like_execute(&array.slice(19..2599)?, 1)
    }

    /// Execute `array` with and without fusion, check the results agree, and how many chains
    /// fused.
    fn assert_fuses_like_execute(array: &ArrayRef, chains: usize) -> VortexResult<()> {
        let lines = fusion_trace(array.clone())?;
        assert_eq!(
            fused_chains(&lines),
            chains,
            "fused chains for\n{}",
            array.display_tree()
        );
        Ok(())
    }

    /// `depth` FoR levels over a BitPacked leaf at width 10, whose values above 1000 are patched.
    fn for_stack(len: usize, depth: usize, nullable: bool) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = (0..len as u32).map(|i| {
            if i % 97 == 0 {
                5000 + i
            } else {
                (i * 7) % 1000
            }
        });
        let values = if nullable {
            PrimitiveArray::from_option_iter(
                values.enumerate().map(|(i, v)| (i % 13 != 0).then_some(v)),
            )
        } else {
            PrimitiveArray::from_iter(values)
        };
        let mut array = bitpack_encode(&values, 10, None, &mut ctx)?.into_array();
        for level in 0..depth {
            array = FoR::try_new(array, Scalar::from(1_000u32 + level as u32))?.into_array();
        }
        Ok(array)
    }

    /// FoR over BitPacked alone runs FoR's own fused kernel, so it fuses nothing. A slice of it
    /// does: the slice pushes into FoR, so FoR waits on a Slice child, which resolves into a
    /// BitPacked leaf part way into a chunk that FoR's op is fused over.
    #[rstest]
    #[case::fused_for_bp_alone(1, 0)]
    #[case::two_levels(2, 1)]
    #[case::three_levels(3, 1)]
    #[case::eight_levels(8, 1)]
    fn for_stacks(#[case] depth: usize, #[case] chains: usize) -> VortexResult<()> {
        for nullable in [false, true] {
            let array = for_stack(5000, depth, nullable)?;
            assert_fuses_like_execute(&array, chains)?;
            assert_fuses_like_execute(&array.slice(517..4013)?, 1)?;
        }
        Ok(())
    }

    #[test]
    fn for_source_adds_reference_to_patched_residuals() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_option_iter(
            (0..4096i32).map(|row| (row != 1024).then_some(row % 8)),
        );
        let packed = bitpack_encode(&values, 3, None, &mut ctx)?.into_array();
        let patches = Patches::new(
            values.len(),
            0,
            buffer![101u32, 1024, 2048].into_array(),
            PrimitiveArray::from_option_iter([None, Some(50i32), Some(i32::MIN)]).into_array(),
            None,
            &mut ctx,
        )?;
        let residuals = Patched::from_array_and_patches(packed, &patches, &mut ctx)?.into_array();
        let inner = FoR::try_new(residuals, Scalar::from(-10i32))?;
        assert!(super::for_block_source(inner.as_view(), &mut ctx)?.is_some());
        let array = FoR::try_new(inner.into_array(), Scalar::from(1i32))?.into_array();
        let expected = PrimitiveArray::from_option_iter((0..4096i32).map(|row| match row {
            101 => None,
            1024 => Some(41),
            2048 => Some(i32::MIN.wrapping_sub(9)),
            _ => Some(row % 8 - 9),
        }));
        assert_arrays_eq!(
            array.slice(100..3100)?,
            expected.slice(100..3100)?,
            &mut ctx
        );
        assert_arrays_eq!(array, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn signed_with_negative_references() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..3000i64).map(|i| (i * 31) % 4000));
        let bp = bitpack_encode(&values, 12, None, &mut ctx)?.into_array();
        let inner = FoR::try_new(bp, Scalar::from(-1_000_000i64))?.into_array();
        let outer = FoR::try_new(inner, Scalar::from(-7i64))?.into_array();
        assert_fuses_like_execute(&outer, 1)?;
        assert_fuses_like_execute(&outer.slice(1..2999)?, 1)
    }

    #[test]
    fn blocked_references_over_misaligned_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..4096u32).map(|i| i % 300));
        // Slicing the BitPacked leaf by itself leaves it at offset 100 while the FoR chunks start
        // at offset 0, so FoR cannot fuse the unpack: the leaf unpacks and FoR adds per block.
        let bp = bitpack_encode(&values, 9, None, &mut ctx)?
            .into_array()
            .slice(100..3172)?;
        let references = PrimitiveArray::new(buffer![10u32, 20, 30], Validity::NonNullable);
        let array = FoR::try_new_chunked(bp, references.into_array(), 0)?.into_array();
        assert_fuses_like_execute(&array, 1)?;
        let outer = FoR::try_new(array, Scalar::from(5u32))?.into_array();
        assert_fuses_like_execute(&outer, 1)
    }

    /// A packed buffer not aligned to its values, as one read from a file may be, still decodes.
    #[test]
    fn misaligned_packed_buffer_decodes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..3000u32).map(|i| i % 1000));
        let bp = bitpack_encode(&values, 10, None, &mut ctx)?;
        let mut padded = ByteBufferMut::with_capacity(bp.packed().len() + 1);
        padded.push(0);
        padded.extend_from_slice(bp.packed().as_host());
        let packed = BufferHandle::new_host(padded.freeze().slice(1..));
        let bp = BitPacked::try_new(packed, PType::U32, Validity::NonNullable, None, 10, 3000, 0)?;
        let inner = FoR::try_new(bp.into_array(), Scalar::from(5u32))?.into_array();
        let outer = FoR::try_new(inner, Scalar::from(7u32))?.into_array();
        let expected = PrimitiveArray::from_iter((0..3000u32).map(|i| i % 1000 + 12));
        assert_arrays_eq!(outer, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn canonical_leaf_needs_two_parents() -> VortexResult<()> {
        let leaf = PrimitiveArray::from_iter(0..3000u32).into_array();
        let one = FoR::try_new(leaf, Scalar::from(1u32))?.into_array();
        assert_fuses_like_execute(&one, 0)?;
        let two = FoR::try_new(one, Scalar::from(2u32))?.into_array();
        assert_fuses_like_execute(&two, 1)?;
        let three = FoR::try_new(two, Scalar::from(3u32))?.into_array();
        assert_fuses_like_execute(&three, 1)
    }

    /// The fusion steps of executing `array`, checked against execution without fusion.
    fn fusion_trace(array: ArrayRef) -> VortexResult<String> {
        fusion::fusion_trace(array, &SESSION)
    }

    /// FoR over BitPacked alone runs FoR's own fused kernel. Above it, each FoR asks for its
    /// child as its spine, so the executor descends to FoR over BitPacked. On the way back up that
    /// leaf starts a block program, each FoR extends it with its op, and the root drives it once:
    /// FoR over BitPacked unpacks into scratch, ops that keep the width add their reference in
    /// place, and the last op writes the output.
    #[rstest]
    #[case::fused_for_bp_alone(1, "")]
    #[case::two_levels(
        2,
        "ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
fuse start array=fastlanes.for.v2(u32, len=3000)
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=1
drive ops=1 len=3000
block_op 0 copy u32->u32 scratch0 -> output"
    )]
    #[case::four_levels(
        4,
        "ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
fuse start array=fastlanes.for.v2(u32, len=3000)
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=1
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=2
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=3
drive ops=3 len=3000
block_op 0 in_place u32->u32 scratch0 -> scratch0
block_op 1 in_place u32->u32 scratch0 -> scratch0
block_op 2 copy u32->u32 scratch0 -> output"
    )]
    fn for_stack_schedule(#[case] depth: usize, #[case] expected: &str) -> VortexResult<()> {
        assert_eq!(fusion_trace(for_stack(3000, depth, false)?)?, expected);
        Ok(())
    }

    /// Three FoRs over a primitive array: the innermost FoR runs its own kernel into a buffer the
    /// executor owns, which is the leaf of the two FoRs above, decoded block by block in place.
    /// A shared input leaf is only read, so it keeps its values.
    #[test]
    fn canonical_leaf_schedule() -> VortexResult<()> {
        let build = || -> VortexResult<ArrayRef> {
            let mut array = PrimitiveArray::from_iter(0..3000u32).into_array();
            for reference in 1..=3u32 {
                array = FoR::try_new(array, Scalar::from(reference))?.into_array();
            }
            Ok(array)
        };
        let expected = "ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3000) child=fastlanes.for.v2(u32, len=3000)
fuse start array=vortex.primitive(u32, len=3000)
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=1
fuse extend parent=fastlanes.for.v2(u32, len=3000) ops=2
drive ops=2 len=3000
block_op 0 in_place u32->u32 leaf -> leaf
block_op 1 in_place u32->u32 leaf -> leaf";

        assert_eq!(fusion_trace(build()?)?, expected);
        let shared = build()?;
        assert_eq!(fusion_trace(shared.clone())?, expected);
        assert_arrays_eq!(shared, build()?, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// FoR with per-chunk references that do not line up with its BitPacked child cannot run the
    /// fused unpack, so the child is the source and FoR's op adds each chunk's reference.
    #[test]
    fn misaligned_blocked_references_schedule() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..4096u32).map(|i| i % 300));
        let bp = bitpack_encode(&values, 9, None, &mut ctx)?
            .into_array()
            .slice(100..3172)?;
        let references = PrimitiveArray::new(buffer![10u32, 20, 30], Validity::NonNullable);
        let array = FoR::try_new_chunked(bp, references.into_array(), 0)?.into_array();
        assert_eq!(
            fusion_trace(array)?,
            "ExecuteSpine slot=0 parent=fastlanes.for.v2(u32, len=3072) child=fastlanes.bitpacked.v2(u32, len=3072)
fuse start array=fastlanes.bitpacked.v2(u32, len=3072)
fuse extend parent=fastlanes.for.v2(u32, len=3072) ops=1
drive ops=1 len=3072
block_op 0 in_place u32->u32 output -> output"
        );
        Ok(())
    }

    /// A spine child's validity can be lazy over its own children: Dict's is a dict of its codes
    /// over the values' validity. The chain takes the validity of the executed leaf, so fusing
    /// decodes the codes once.
    #[test]
    fn lazy_child_validity_executes_once() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter((0..3000u32).map(|i| i % 7));
        let codes = bitpack_encode(&codes, 3, None, &mut ctx)?.into_array();
        let values =
            PrimitiveArray::from_option_iter((0..7u32).map(|i| (i != 3).then_some(i * 100)));
        let dict = DictArray::try_new(codes, values.into_array())?.into_array();
        let array = FoR::try_new(dict, Scalar::from(5u32))?.into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let traced = trace_op(|| array.clone().execute::<PrimitiveArray>(&mut ctx))?;
        let packed_executions = traced
            .trace
            .to_string()
            .lines()
            .filter(|line| {
                line.trim().starts_with("execute_until ")
                    && line.contains("root=fastlanes.bitpacked")
            })
            .count();
        assert_eq!(packed_executions, 1);
        assert_fuses_like_execute(&array, 1)
    }

    /// FoR with a zero reference has no op, since level-wise execution returns its child as is.
    /// The executor asks for the op before the leaf's source, so the patched FoR over BitPacked
    /// below builds no source, and the frame is off for the rest of the execution.
    #[test]
    fn parent_without_op_builds_no_source() -> VortexResult<()> {
        let array = FoR::try_new(for_stack(3000, 1, true)?, Scalar::from(0u32))?.into_array();
        assert_eq!(
            fusion_trace(array.clone())?,
            "ExecuteSpine slot=0 parent=fastlanes.for.v2(u32?, len=3000) child=fastlanes.for.v2(u32?, len=3000)"
        );
        assert_fuses_like_execute(&array, 0)
    }
}
