// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::hash::Hash;
use std::ops::Range;

use fearless_simd::Simd;
use fearless_simd::dispatch;
use fearless_simd_macros::simd;
use num_traits::NumCast;
use num_traits::ToPrimitive;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::simd_level;
use vortex_error::VortexError;
use vortex_error::VortexExpect as _;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_mask::MaskValues;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayProbe;
use crate::ArrayRef;
use crate::ArraySlots;
use crate::Columnar;
use crate::EncodingProbeState;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::ProbeState;
use crate::arrays::PiecewiseSequence;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::piecewise_sequence::constant_unsigned_usize;
use crate::arrays::piecewise_sequence::contiguous_runs;
use crate::arrays::piecewise_sequence::maybe_contiguous_slices;
use crate::arrays::primitive::PrimitiveArrayExt;
use crate::arrays::primitive::is_sorted_slice;
use crate::arrays::primitive::is_strict_sorted_slice;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::NativePType;
use crate::dtype::Nullability;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::PType;
use crate::dtype::UnsignedPType;
use crate::match_each_unsigned_integer_ptype;
use crate::optimizer::ArrayOptimizer;
use crate::scalar::Scalar;
use crate::search_sorted::SearchResult;
use crate::search_sorted::SearchSorted;
use crate::search_sorted::SearchSortedPrimitiveArray;
use crate::search_sorted::SearchSortedSide;
use crate::search_sorted::decode_sorted_positions;
use crate::validity::Validity;
use crate::vtable::VTable;

/// One patch index offset is stored for each chunk.
/// This allows for constant time patch index lookups.
pub const PATCH_CHUNK_SIZE: usize = 1024;

fn validate_patch_indices_slice<P: UnsignedPType>(
    indices: &[P],
    offset: usize,
    array_len: usize,
) -> VortexResult<()> {
    let min = indices[0]
        .to_usize()
        .ok_or_else(|| vortex_err!("indices must be a number"))?;
    vortex_ensure!(
        min >= offset,
        "Patch minimum index {min} is less than offset {offset}"
    );

    let max = indices[indices.len() - 1]
        .to_usize()
        .ok_or_else(|| vortex_err!("indices must be a number"))?;
    vortex_ensure!(
        max.checked_sub(offset)
            .is_some_and(|max_idx| max_idx < array_len),
        "Patch indices {max:?}, offset {offset} are longer than the array length {array_len}"
    );

    vortex_ensure!(
        is_strict_sorted_slice(indices),
        "Patch indices must be strictly increasing"
    );
    Ok(())
}

fn validate_chunk_offsets_slice<P: UnsignedPType>(
    chunk_offsets: &[P],
    offset: usize,
    offset_within_chunk: Option<usize>,
    num_patches: usize,
) -> VortexResult<()> {
    vortex_ensure!(
        is_sorted_slice(chunk_offsets),
        "Patch chunk offsets must be monotonically non-decreasing"
    );

    let first = chunk_offsets[0]
        .to_usize()
        .ok_or_else(|| vortex_err!("Patch chunk offset does not fit in usize"))?;
    let last = chunk_offsets[chunk_offsets.len() - 1]
        .to_usize()
        .ok_or_else(|| vortex_err!("Patch chunk offset does not fit in usize"))?;

    let preceding_elements = offset - (offset % PATCH_CHUNK_SIZE);
    vortex_ensure!(
        first <= preceding_elements,
        "Patch first chunk offset {first} exceeds preceding elements {preceding_elements}"
    );
    vortex_ensure!(
        (last - first).saturating_sub(offset_within_chunk.unwrap_or(0)) <= num_patches,
        "Patch chunk offsets [{first}..={last}] exceed patch indices length {num_patches}"
    );
    Ok(())
}

#[derive(Copy, Clone, prost::Message)]
pub struct PatchesMetadata {
    #[prost(uint64, tag = "1")]
    len: u64,
    #[prost(uint64, tag = "2")]
    offset: u64,
    #[prost(enumeration = "PType", tag = "3")]
    indices_ptype: i32,
    #[prost(uint64, optional, tag = "4")]
    chunk_offsets_len: Option<u64>,
    #[prost(enumeration = "PType", optional, tag = "5")]
    chunk_offsets_ptype: Option<i32>,
    #[prost(uint64, optional, tag = "6")]
    offset_within_chunk: Option<u64>,
}

impl PatchesMetadata {
    #[inline]
    pub fn new(
        len: usize,
        offset: usize,
        indices_ptype: PType,
        chunk_offsets_len: Option<usize>,
        chunk_offsets_ptype: Option<PType>,
        offset_within_chunk: Option<usize>,
    ) -> Self {
        Self {
            len: len as u64,
            offset: offset as u64,
            indices_ptype: indices_ptype as i32,
            chunk_offsets_len: chunk_offsets_len.map(|len| len as u64),
            chunk_offsets_ptype: chunk_offsets_ptype.map(|pt| pt as i32),
            offset_within_chunk: offset_within_chunk.map(|len| len as u64),
        }
    }

    #[inline]
    pub fn len(&self) -> VortexResult<usize> {
        usize::try_from(self.len).map_err(|_| vortex_err!("len does not fit in usize"))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn offset(&self) -> VortexResult<usize> {
        usize::try_from(self.offset).map_err(|_| vortex_err!("offset does not fit in usize"))
    }

    #[inline]
    pub fn chunk_offsets_dtype(&self) -> VortexResult<Option<DType>> {
        self.chunk_offsets_ptype
            .map(|t| {
                PType::try_from(t)
                    .map_err(|e| vortex_err!("invalid i32 value {t} for PType: {}", e))
                    .map(|ptype| DType::Primitive(ptype, NonNullable))
            })
            .transpose()
    }

    #[inline]
    pub fn indices_dtype(&self) -> VortexResult<DType> {
        let ptype = PType::try_from(self.indices_ptype).map_err(|e| {
            vortex_err!("invalid i32 value {} for PType: {}", self.indices_ptype, e)
        })?;
        vortex_ensure!(
            ptype.is_unsigned_int(),
            "Patch indices must be unsigned integers"
        );
        Ok(DType::Primitive(ptype, NonNullable))
    }
}

/// Metadata stored in an array's data struct for reconstructing [`Patches`] from slots.
///
/// The actual patch arrays (indices, values, chunk_offsets) live in the array's
/// slots. This struct stores only the scalar metadata needed to reassemble them.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PatchesData {
    offset: usize,
    offset_within_chunk: Option<usize>,
}

/// What a repeated probe keeps for the patches of the array it reads: the patch indices,
/// decoded on its first read so that later reads binary search a plain buffer.
///
/// Encodings with patches use it as, or inside, their
/// [`OperationsVTable::ProbeState`](crate::vtable::OperationsVTable::ProbeState) and read
/// through [`Patches::probe_patched`].
#[derive(Debug, Default)]
pub struct PatchesProbeState {
    indices: Option<Buffer<u64>>,
}

impl PatchesProbeState {
    /// The decoded patch indices, decoding `indices` on the first call.
    fn indices(
        &mut self,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<&Buffer<u64>> {
        if self.indices.is_none() {
            self.indices = Some(decode_sorted_positions(indices, ctx)?);
        }
        Ok(self.indices.as_ref().vortex_expect("decoded above"))
    }
}

impl AsMut<PatchesProbeState> for PatchesProbeState {
    fn as_mut(&mut self) -> &mut PatchesProbeState {
        self
    }
}

/// Slot indices for the three patch components within a slot array.
#[derive(Copy, Clone, Debug)]
pub struct PatchSlotIndices {
    pub indices: usize,
    pub values: usize,
    pub chunk_offsets: usize,
}

impl PatchesData {
    /// Extract patch metadata from an existing [`Patches`].
    pub fn from_patches(patches: &Patches) -> Self {
        Self {
            offset: patches.offset(),
            offset_within_chunk: patches.offset_within_chunk(),
        }
    }

    /// Reconstruct patches from the given slot positions.
    ///
    /// Returns `None` if `patches_data` is `None`.
    /// Panics if `patches_data` is `Some` but the indices or values slots are missing.
    pub fn patches_from_slots(
        patches_data: Option<&Self>,
        len: usize,
        slots: &[Option<ArrayRef>],
        slot_idx: PatchSlotIndices,
    ) -> Option<Patches> {
        let data = patches_data?;
        let indices = slots[slot_idx.indices]
            .as_ref()
            .vortex_expect("patches_data is set but patch_indices slot is missing");
        let values = slots[slot_idx.values]
            .as_ref()
            .vortex_expect("patches_data is set but patch_values slot is missing");
        Some(unsafe {
            Patches::new_unchecked(
                len,
                data.offset,
                indices.clone(),
                values.clone(),
                slots[slot_idx.chunk_offsets].clone(),
                data.offset_within_chunk,
            )
        })
    }

    /// Push 3 patch slots (indices, values, chunk_offsets) onto a slot vector.
    ///
    /// If `patches` is `None`, pushes three `None` entries.
    pub fn push_slots(slots: &mut ArraySlots, patches: Option<&Patches>) {
        match patches {
            Some(p) => {
                slots.push(Some(p.indices().clone()));
                slots.push(Some(p.values().clone()));
                slots.push(p.chunk_offsets().clone());
            }
            None => {
                slots.push(None);
                slots.push(None);
                slots.push(None);
            }
        }
    }

    /// Returns the patch offset.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the offset within the first chunk, if chunk offsets are present.
    #[inline]
    pub fn offset_within_chunk(&self) -> Option<usize> {
        self.offset_within_chunk
    }
}

/// The owned components of [`Patches`], as returned by [`Patches::into_parts`].
pub struct PatchesParts {
    pub array_len: usize,
    pub offset: usize,
    pub indices: ArrayRef,
    pub values: ArrayRef,
    pub chunk_offsets: Option<ArrayRef>,
    pub offset_within_chunk: Option<usize>,
}

/// A helper for working with patched arrays.
#[derive(Debug, Clone)]
pub struct Patches {
    array_len: usize,
    offset: usize,
    indices: ArrayRef,
    values: ArrayRef,
    /// Stores the patch index offset for each chunk.
    ///
    /// This allows us to lookup the patches for a given chunk in constant time via
    /// `patch_indices[chunk_offsets[i]..chunk_offsets[i+1]]`.
    ///
    /// This is optional for compatibility reasons.
    chunk_offsets: Option<ArrayRef>,
    /// Chunk offsets are only sliced off in case the slice is fully
    /// outside of the chunk range.
    ///
    /// Though the range for indices and values is sliced in terms of
    /// individual elements, not chunks. To account for that we do a
    /// saturating sub when adjusting the indices based on the chunk offset.
    ///
    /// `offset_within_chunk` is necessary in order to keep track of how many
    /// elements were sliced off within the chunk.
    offset_within_chunk: Option<usize>,
}

impl Patches {
    pub fn new(
        array_len: usize,
        offset: usize,
        indices: ArrayRef,
        values: ArrayRef,
        chunk_offsets: Option<ArrayRef>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        // Initialize with `Some(0)` only if `chunk_offsets` are set.
        let offset_within_chunk = chunk_offsets.as_ref().map(|_| 0);
        Self::new_with_offset_within_chunk(
            array_len,
            offset,
            indices,
            values,
            chunk_offsets,
            offset_within_chunk,
            ctx,
        )
    }

    fn new_with_offset_within_chunk(
        array_len: usize,
        offset: usize,
        indices: ArrayRef,
        values: ArrayRef,
        chunk_offsets: Option<ArrayRef>,
        offset_within_chunk: Option<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let (patches, ..) = Self::new_validated(
            array_len,
            offset,
            indices,
            values,
            chunk_offsets,
            offset_within_chunk,
            ctx,
        )?;
        Ok(patches)
    }

    fn new_validated(
        array_len: usize,
        offset: usize,
        indices: ArrayRef,
        values: ArrayRef,
        chunk_offsets: Option<ArrayRef>,
        offset_within_chunk: Option<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(Self, Option<PrimitiveArray>, Option<PrimitiveArray>)> {
        vortex_ensure_eq!(indices.len(), values.len());
        vortex_ensure!(
            indices.dtype().is_unsigned_int() && !indices.dtype().is_nullable(),
            "Patch indices must be non-nullable unsigned integers, got {:?}",
            indices.dtype()
        );

        vortex_ensure!(
            indices.len() <= array_len,
            "Patch indices must be shorter than the array length"
        );
        vortex_ensure!(!indices.is_empty(), "Patch indices must not be empty");

        // Perform validation of host-resident indices in a single pass over the materialized slice
        // without trusting cached statistics or issuing separate scalar probes.
        let indices_primitive = if indices.is_host() {
            let primitive = indices.clone().execute::<PrimitiveArray>(ctx)?;
            match_each_unsigned_integer_ptype!(primitive.ptype(), |P| {
                validate_patch_indices_slice(primitive.as_slice::<P>(), offset, array_len)?;
            });
            Some(primitive)
        } else {
            None
        };

        let chunk_offsets_primitive = if let Some(chunk_offsets) = &chunk_offsets {
            vortex_ensure!(
                chunk_offsets.dtype().is_unsigned_int() && !chunk_offsets.dtype().is_nullable(),
                "Patch chunk offsets must be non-nullable unsigned integers, got {:?}",
                chunk_offsets.dtype()
            );
            vortex_ensure!(
                !chunk_offsets.is_empty(),
                "Patch chunk offsets must not be empty"
            );

            if chunk_offsets.is_host() {
                let primitive = chunk_offsets.clone().execute::<PrimitiveArray>(ctx)?;
                match_each_unsigned_integer_ptype!(primitive.ptype(), |P| {
                    validate_chunk_offsets_slice(
                        primitive.as_slice::<P>(),
                        offset,
                        offset_within_chunk,
                        indices.len(),
                    )?;
                });
                Some(primitive)
            } else {
                None
            }
        } else {
            None
        };

        Ok((
            Self {
                array_len,
                offset,
                indices,
                values,
                chunk_offsets,
                offset_within_chunk,
            },
            indices_primitive,
            chunk_offsets_primitive,
        ))
    }

    /// Reconstruct patches from serialized metadata and their child arrays.
    ///
    /// Preserves the number of patches sliced off within the first chunk. Metadata without this
    /// field defaults to zero for compatibility with older arrays.
    pub fn from_metadata(
        array_len: usize,
        metadata: &PatchesMetadata,
        indices: ArrayRef,
        values: ArrayRef,
        chunk_offsets: Option<ArrayRef>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let offset = metadata.offset()?;
        let offset_within_chunk = if chunk_offsets.is_some() {
            let offset_within_chunk = usize::try_from(metadata.offset_within_chunk())?;
            let sliced_rows = offset % PATCH_CHUNK_SIZE;
            vortex_ensure!(
                offset_within_chunk <= sliced_rows,
                "Patch offset within chunk exceeds the sliced row count"
            );
            Some(offset_within_chunk)
        } else {
            None
        };

        let (patches, indices_primitive, chunk_offsets_primitive) = Self::new_validated(
            array_len,
            offset,
            indices,
            values,
            chunk_offsets,
            offset_within_chunk,
            ctx,
        )?;
        if let (Some(indices_primitive), Some(chunk_offsets_primitive)) =
            (indices_primitive, chunk_offsets_primitive)
            && chunk_offsets_primitive.len() > 1
        {
            let offset_within_chunk = patches.offset_within_chunk.unwrap_or(0);
            let sliced_rows = patches.offset % PATCH_CHUNK_SIZE;

            // A wrong offset can assign first-chunk patches to a later chunk during decoding.
            // Check the boundary against the indices, not just the original chunk's patch count.
            let first_chunk_end = patches
                .offset
                .checked_add(PATCH_CHUNK_SIZE - sliced_rows)
                .ok_or_else(|| vortex_err!("Patch chunk boundary overflows usize"))?;
            let retained = match_each_unsigned_integer_ptype!(indices_primitive.ptype(), |P| {
                let values = indices_primitive.as_slice::<P>();
                match P::try_from(first_chunk_end) {
                    Ok(needle) => values
                        .search_sorted(&needle, SearchSortedSide::Left)?
                        .to_index(),
                    Err(_) => values.len(),
                }
            });
            let (first_chunk_offset, second_chunk_offset) =
                match_each_unsigned_integer_ptype!(chunk_offsets_primitive.ptype(), |P| {
                    let slice = chunk_offsets_primitive.as_slice::<P>();
                    (
                        slice[0].to_usize().ok_or_else(|| {
                            vortex_err!("Patch chunk offset does not fit in usize")
                        })?,
                        slice[1].to_usize().ok_or_else(|| {
                            vortex_err!("Patch chunk offset does not fit in usize")
                        })?,
                    )
                });
            let expected_offset = second_chunk_offset
                .checked_sub(first_chunk_offset)
                .and_then(|count| count.checked_sub(retained))
                .ok_or_else(|| vortex_err!("Invalid patch chunk offsets"))?;
            vortex_ensure_eq!(
                offset_within_chunk,
                expected_offset,
                "Patch offset within chunk disagrees with the patch indices"
            );
        }
        Ok(patches)
    }

    /// Construct new patches without validating any of the arguments
    ///
    /// # Safety
    ///
    /// Users have to assert that
    /// * Indices and values have the same length
    /// * Indices is an unsigned integer type
    /// * Indices must be strictly increasing
    /// * Last value in indices is smaller than array_len
    pub unsafe fn new_unchecked(
        array_len: usize,
        offset: usize,
        indices: ArrayRef,
        values: ArrayRef,
        chunk_offsets: Option<ArrayRef>,
        offset_within_chunk: Option<usize>,
    ) -> Self {
        Self {
            array_len,
            offset,
            indices,
            values,
            chunk_offsets,
            offset_within_chunk,
        }
    }

    #[inline]
    pub fn array_len(&self) -> usize {
        self.array_len
    }

    #[inline]
    pub fn num_patches(&self) -> usize {
        self.indices.len()
    }

    #[inline]
    pub fn dtype(&self) -> &DType {
        self.values.dtype()
    }

    #[inline]
    pub fn indices(&self) -> &ArrayRef {
        &self.indices
    }

    /// Consumes the patches and returns their components.
    #[inline]
    pub fn into_parts(self) -> PatchesParts {
        PatchesParts {
            array_len: self.array_len,
            offset: self.offset,
            indices: self.indices,
            values: self.values,
            chunk_offsets: self.chunk_offsets,
            offset_within_chunk: self.offset_within_chunk,
        }
    }

    #[inline]
    pub fn into_indices(self) -> ArrayRef {
        self.indices
    }

    #[inline]
    pub fn indices_mut(&mut self) -> &mut ArrayRef {
        &mut self.indices
    }

    #[inline]
    pub fn values(&self) -> &ArrayRef {
        &self.values
    }

    #[inline]
    pub fn into_values(self) -> ArrayRef {
        self.values
    }

    #[inline]
    pub fn values_mut(&mut self) -> &mut ArrayRef {
        &mut self.values
    }

    #[inline]
    // Absolute offset: 0 if the array is unsliced.
    pub fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn chunk_offsets(&self) -> &Option<ArrayRef> {
        &self.chunk_offsets
    }

    #[inline]
    pub fn chunk_offset_at(&self, idx: usize, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        let Some(chunk_offsets) = &self.chunk_offsets else {
            vortex_bail!("chunk_offsets must be set to retrieve offset at index")
        };

        chunk_offsets
            .execute_scalar(idx, ctx)?
            .as_primitive()
            .as_::<usize>()
            .ok_or_else(|| vortex_err!("chunk offset does not fit in usize"))
    }

    /// Returns the number of patches sliced off from the current first chunk.
    ///
    /// When patches are sliced, the chunk offsets array is also sliced to only include
    /// chunks that overlap with the slice range. However, the slice boundary may fall
    /// in the middle of a chunk's patch range. This offset indicates how many patches
    /// at the start of the first chunk should be skipped.
    ///
    /// Returns `None` if chunk offsets are not set.
    #[inline]
    pub fn offset_within_chunk(&self) -> Option<usize> {
        self.offset_within_chunk
    }

    #[inline]
    pub fn indices_ptype(&self) -> VortexResult<PType> {
        PType::try_from(self.indices.dtype())
            .map_err(|_| vortex_err!("indices dtype is not primitive"))
    }

    pub fn to_metadata(&self, len: usize, dtype: &DType) -> VortexResult<PatchesMetadata> {
        if self.indices.len() > len {
            vortex_bail!(
                "Patch indices {} are longer than the array length {}",
                self.indices.len(),
                len
            );
        }
        if self.values.dtype() != dtype {
            vortex_bail!(
                "Patch values dtype {} does not match array dtype {}",
                self.values.dtype(),
                dtype
            );
        }
        let chunk_offsets_len = self.chunk_offsets.as_ref().map(|co| co.len());
        let chunk_offsets_ptype = self.chunk_offsets.as_ref().map(|co| co.dtype().as_ptype());

        Ok(PatchesMetadata::new(
            self.indices.len(),
            self.offset,
            self.indices.dtype().as_ptype(),
            chunk_offsets_len,
            chunk_offsets_ptype,
            self.offset_within_chunk,
        ))
    }

    /// Get the patched value at a given index if it exists.
    pub fn get_patched(
        &self,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        self.search_index(index, ctx)?
            .to_found()
            .map(|patch_idx| self.values().execute_scalar(patch_idx, ctx))
            .transpose()
    }

    /// Searches for `index` in the indices array.
    ///
    /// Chooses between chunked search when [`Self::chunk_offsets`] is
    /// available, and binary search otherwise. The `index` parameter is
    /// adjusted by [`Self::offset`] for both.
    ///
    /// # Arguments
    /// * `index` - The index to search for
    ///
    /// # Returns
    /// * [`SearchResult::Found(patch_idx)`] - If a patch exists at this index, returns the
    ///   position in the patches array
    /// * [`SearchResult::NotFound(insertion_point)`] - If no patch exists, returns where
    ///   a patch at this index would be inserted to maintain sorted order
    ///
    /// [`SearchResult::Found(patch_idx)`]: SearchResult::Found
    /// [`SearchResult::NotFound(insertion_point)`]: SearchResult::NotFound
    pub fn search_index(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<SearchResult> {
        let [result] = self.search_indices([index], ctx)?;
        Ok(result)
    }

    /// Searches for each of `indices`, as [`Self::search_index`] does for one.
    ///
    /// The searches share one probe of the chunk offsets, or one searcher over the patch indices,
    /// rather than building one per search.
    fn search_indices<const N: usize>(
        &self,
        indices: [usize; N],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<[SearchResult; N]> {
        if self.chunk_offsets.is_some() {
            return self.search_indices_chunked(indices, ctx);
        }

        search_index_binary_search(&self.indices, indices.map(|index| index + self.offset), ctx)
    }

    /// Constant time searches for each of `indices` in the indices array.
    ///
    /// First determines which chunk each target index falls into, then performs
    /// a binary search within that chunk's range.
    ///
    /// Returns a [`SearchResult`] per index indicating either the exact patch index if found,
    /// or the insertion point if not found.
    ///
    /// Returns an error if `chunk_offsets` or `offset_within_chunk` are not set.
    fn search_indices_chunked<const N: usize>(
        &self,
        indices: [usize; N],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<[SearchResult; N]> {
        let Some(chunk_offsets) = &self.chunk_offsets else {
            vortex_bail!("chunk_offsets is required to be set")
        };

        // Every search reads the same chunk offsets, so they share one probe rather than
        // building one per read as `Self::chunk_offset_at` does.
        let mut probe = chunk_offsets.repeated_probe();
        let mut chunk_offsets = ArrayProbe::Repeated(&mut probe);

        let mut results = [SearchResult::NotFound(self.indices.len()); N];
        for (result, index) in results.iter_mut().zip(indices) {
            let Some(range) = self.chunk_patch_range(&mut chunk_offsets, index, ctx)? else {
                continue;
            };

            let chunk_indices = self.indices.slice(range.clone())?.optimize_ctx(ctx)?;
            let [found] = search_index_binary_search(&chunk_indices, [index + self.offset], ctx)?;

            *result = match found {
                SearchResult::Found(idx) => SearchResult::Found(range.start + idx),
                SearchResult::NotFound(idx) => SearchResult::NotFound(range.start + idx),
            };
        }

        Ok(results)
    }

    /// The range of positions in the indices array that holds the patches of `index`'s chunk,
    /// read through `chunk_offsets`, or `None` if `index` is past the end of the array.
    ///
    /// Returns an error if `offset_within_chunk` is not set.
    fn chunk_patch_range(
        &self,
        chunk_offsets: &mut ArrayProbe<'_>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Range<usize>>> {
        let Some(offset_within_chunk) = self.offset_within_chunk else {
            vortex_bail!("offset_within_chunk is required to be set")
        };

        if index >= self.array_len() {
            return Ok(None);
        }

        let chunk_idx = (index + self.offset % PATCH_CHUNK_SIZE) / PATCH_CHUNK_SIZE;
        let num_chunks = chunk_offsets.array().len();
        let mut chunk_offset_at = |idx: usize| -> VortexResult<usize> {
            chunk_offsets
                .execute_scalar(idx, ctx)?
                .as_primitive()
                .as_::<usize>()
                .ok_or_else(|| vortex_err!("chunk offset does not fit in usize"))
        };

        // Patch index offsets are absolute and need to be offset by the first chunk of the current slice.
        let base_offset = chunk_offset_at(0)?;

        let patches_start_idx = relative_chunk_offset(chunk_offset_at(chunk_idx)?, base_offset)?
            // Chunk offsets are only sliced off in case the slice is fully
            // outside of the chunk range.
            //
            // Though the range for indices and values is sliced in terms of
            // individual elements, not chunks. To account for that we do a
            // saturating sub when adjusting the indices based on the chunk offset.
            .saturating_sub(offset_within_chunk);

        let patches_end_idx = if chunk_idx + 1 < num_chunks {
            relative_chunk_offset(chunk_offset_at(chunk_idx + 1)?, base_offset)?
                .saturating_sub(offset_within_chunk)
                .min(self.indices.len())
        } else {
            self.indices.len()
        };

        Ok(Some(patches_start_idx..patches_end_idx))
    }

    /// Get the patched value at `index` of the array `state` reads, as [`Self::get_patched`]
    /// does.
    ///
    /// `self` must be the patches held in the `slots` of that array. A repeated probe decodes the
    /// patch indices into its [`PatchesProbeState`] on its first read, so every later read binary
    /// searches a plain buffer and reads the value through the probe's values slot. A one-off
    /// read takes the [`Self::get_patched`] path, which does not decode the whole index array.
    pub fn probe_patched<V: VTable>(
        &self,
        state: &mut ProbeState<'_, V>,
        slots: PatchSlotIndices,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>>
    where
        EncodingProbeState<V>: AsMut<PatchesProbeState>,
    {
        let (retained, mut children) = state.split();
        let Some(retained) = retained else {
            return self.get_patched(index, ctx);
        };

        let indices = retained.as_mut().indices(&self.indices, ctx)?;

        // A needle past `u64` is past every patch index.
        let Ok(needle) = u64::try_from(index + self.offset) else {
            return Ok(None);
        };
        let Ok(position) = indices.binary_search(&needle) else {
            return Ok(None);
        };

        children
            .slot(slots.values)?
            .ok_or_else(|| vortex_err!("patch values slot is missing"))?
            .execute_scalar(position, ctx)
            .map(Some)
    }

    /// Batch version of `search_index`.
    ///
    /// In contrast to `search_index`, this function requires `indices` as
    /// well as `chunk_offsets` to be passed as slices. This is to avoid
    /// redundant canonicalization and `scalar_at` lookups across calls.
    fn search_index_chunked_batch<T, O>(
        &self,
        indices: &[T],
        chunk_offsets: &[O],
        index: T,
    ) -> VortexResult<SearchResult>
    where
        T: UnsignedPType,
        O: UnsignedPType,
        usize: TryFrom<T>,
        usize: TryFrom<O>,
    {
        let Some(offset_within_chunk) = self.offset_within_chunk else {
            vortex_bail!("offset_within_chunk is required to be set")
        };

        let chunk_idx = {
            let Ok(index) = usize::try_from(index) else {
                // If the needle cannot be converted to usize, it's larger than all values in this array.
                return Ok(SearchResult::NotFound(indices.len()));
            };

            if index >= self.array_len() {
                return Ok(SearchResult::NotFound(self.indices().len()));
            }

            (index + self.offset % PATCH_CHUNK_SIZE) / PATCH_CHUNK_SIZE
        };

        let chunk_offset_at = |idx: usize| -> VortexResult<usize> {
            let offset = *chunk_offsets
                .get(idx)
                .ok_or_else(|| vortex_err!("Patch chunk offsets have no entry for chunk {idx}"))?;
            usize::try_from(offset)
                .map_err(|_| vortex_err!("Patch chunk offset does not fit in usize"))
        };

        // Patch index offsets are absolute and need to be offset by the first chunk of the current slice.
        let base_offset = chunk_offset_at(0)?;
        let chunk_offset = relative_chunk_offset(chunk_offset_at(chunk_idx)?, base_offset)?;

        let patches_start_idx = chunk_offset
            // Chunk offsets are only sliced off in case the slice is fully
            // outside of the chunk range.
            //
            // Though the range for indices and values is sliced in terms of
            // individual elements, not chunks. To account for that we do a
            // saturating sub when adjusting the indices based on the chunk offset.
            .saturating_sub(offset_within_chunk);

        let patches_end_idx = if chunk_idx + 1 < chunk_offsets.len() {
            relative_chunk_offset(chunk_offset_at(chunk_idx + 1)?, base_offset)?
                .saturating_sub(offset_within_chunk)
                .min(indices.len())
        } else {
            self.indices.len()
        };

        let Some(offset) = T::from(self.offset) else {
            // If the offset cannot be converted to T, it's larger than all values in this array.
            return Ok(SearchResult::NotFound(indices.len()));
        };

        // Patch indices use the narrowest type that holds the largest patch index, not the array
        // length, so the shifted needle can overflow `T`. It is then past every patch.
        let Some(needle) = index.checked_add(&offset) else {
            return Ok(SearchResult::NotFound(patches_end_idx));
        };
        let chunk_indices = &indices[patches_start_idx..patches_end_idx];
        let result = chunk_indices.search_sorted(&needle, SearchSortedSide::Left)?;

        Ok(match result {
            SearchResult::Found(idx) => SearchResult::Found(patches_start_idx + idx),
            SearchResult::NotFound(idx) => SearchResult::NotFound(patches_start_idx + idx),
        })
    }

    /// Returns the minimum patch index
    pub fn min_index(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        let first = self
            .indices
            .execute_scalar(0, ctx)?
            .as_primitive()
            .as_::<usize>()
            .ok_or_else(|| vortex_err!("index does not fit in usize"))?;
        Ok(first - self.offset)
    }

    /// Returns the maximum patch index
    pub fn max_index(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        let last = self
            .indices
            .execute_scalar(self.indices.len() - 1, ctx)?
            .as_primitive()
            .as_::<usize>()
            .ok_or_else(|| vortex_err!("index does not fit in usize"))?;
        Ok(last - self.offset)
    }

    /// Filter the patches by a mask, resulting in new patches for the filtered array.
    pub fn filter(&self, mask: &Mask, ctx: &mut ExecutionCtx) -> VortexResult<Option<Self>> {
        if mask.len() != self.array_len {
            vortex_bail!(
                "Filter mask length {} does not match array length {}",
                mask.len(),
                self.array_len
            );
        }

        match mask {
            Mask::AllTrue(_) => Ok(Some(self.clone())),
            Mask::AllFalse(_) => Ok(None),
            Mask::Values(mask_values) => {
                let flat_indices = self.indices().clone().execute::<PrimitiveArray>(ctx)?;
                match_each_unsigned_integer_ptype!(flat_indices.ptype(), |I| {
                    filter_patches_with_mask(
                        flat_indices.as_slice::<I>(),
                        self.offset(),
                        self.values(),
                        mask_values,
                        ctx.allocator(),
                    )
                })
            }
        }
    }

    /// Mask the patches, REMOVING the patches where the mask is true.
    /// Unlike filter, this preserves the patch indices.
    /// Unlike mask on a single array, this does not set masked values to null.
    ///
    /// Masking an array always yields a nullable result (see [`crate::scalar_fn::builtin::mask`]),
    /// so the surviving patch values are widened to nullable to match the masked parent. Callers
    /// therefore receive patches with the correct dtype and do not need to re-cast them.
    // TODO(joe): make this lazy and remove the ctx.
    pub fn mask(&self, mask: &Mask, ctx: &mut ExecutionCtx) -> VortexResult<Option<Self>> {
        if mask.len() != self.array_len {
            vortex_bail!(
                "Filter mask length {} does not match array length {}",
                mask.len(),
                self.array_len
            );
        }

        let filter_mask = match mask.bit_buffer() {
            AllOr::All => return Ok(None),
            AllOr::None => return self.clone().into_nullable_values().map(Some),
            AllOr::Some(masked) => {
                let patch_indices = self.indices().clone().execute::<PrimitiveArray>(ctx)?;
                match_each_unsigned_integer_ptype!(patch_indices.ptype(), |P| {
                    let patch_indices = patch_indices.as_slice::<P>();
                    Mask::from_buffer(BitBuffer::collect_bool_in(
                        patch_indices.len(),
                        |i| {
                            #[allow(clippy::cast_possible_truncation)]
                            let idx = (patch_indices[i] as usize) - self.offset;
                            !masked.value(idx)
                        },
                        ctx.allocator().clone(),
                    ))
                })
            }
        };

        if filter_mask.all_false() {
            return Ok(None);
        }

        // SAFETY: filtering indices/values with same mask maintains their 1:1 relationship
        let filtered_indices = self.indices.filter(filter_mask.clone())?;
        let filtered_values = self.values.filter(filter_mask)?;

        Self {
            array_len: self.array_len,
            offset: self.offset,
            indices: filtered_indices,
            values: filtered_values,
            // TODO(0ax1): Chunk offsets are invalid after a filter is applied.
            chunk_offsets: None,
            offset_within_chunk: self.offset_within_chunk,
        }
        .into_nullable_values()
        .map(Some)
    }

    /// Widen the patch values to their nullable dtype, leaving indices and offsets untouched.
    ///
    /// The values stay logically unchanged (all currently-valid entries remain valid); only the
    /// dtype's nullability flag is set. Used by [`Self::mask`], whose result must be nullable.
    fn into_nullable_values(self) -> VortexResult<Self> {
        if self.values.dtype().is_nullable() {
            return Ok(self);
        }
        let nullable = self.values.dtype().as_nullable();
        self.map_values(|values| values.cast(nullable))
    }

    /// Slice the patches by a range of the patched array.
    pub fn slice(&self, range: Range<usize>, ctx: &mut ExecutionCtx) -> VortexResult<Option<Self>> {
        let [slice_start, slice_end] = self.search_indices([range.start, range.end], ctx)?;
        let slice_start_idx = slice_start.to_index();
        let slice_end_idx = slice_end.to_index();

        if slice_start_idx == slice_end_idx {
            return Ok(None);
        }

        let values = self
            .values()
            .slice(slice_start_idx..slice_end_idx)?
            .optimize_ctx(ctx)?;
        let indices = self
            .indices()
            .slice(slice_start_idx..slice_end_idx)?
            .optimize_ctx(ctx)?;

        let new_chunk_offsets = self
            .chunk_offsets
            .as_ref()
            .map(|chunk_offsets| -> VortexResult<ArrayRef> {
                let chunk_relative_offset = self.offset % PATCH_CHUNK_SIZE;
                let chunk_start_idx = (chunk_relative_offset + range.start) / PATCH_CHUNK_SIZE;
                let chunk_end_idx = (chunk_relative_offset + range.end).div_ceil(PATCH_CHUNK_SIZE);
                chunk_offsets
                    .slice(chunk_start_idx..chunk_end_idx)?
                    .optimize_ctx(ctx)
            })
            .transpose()?;

        let offset_within_chunk = new_chunk_offsets
            .as_ref()
            .map(|new_chunk_offsets| -> VortexResult<usize> {
                let new_chunk_base = new_chunk_offsets
                    .execute_scalar(0, ctx)?
                    .as_primitive()
                    .as_::<usize>()
                    .ok_or_else(|| vortex_err!("chunk offset does not fit in usize"))?;
                let parent_chunk_base = self.chunk_offset_at(0, ctx)?;
                let parent_within = self.offset_within_chunk.unwrap_or(0);
                (parent_chunk_base + parent_within + slice_start_idx)
                    .checked_sub(new_chunk_base)
                    .ok_or_else(|| vortex_err!("Patch chunk offsets are not non-decreasing"))
            })
            .transpose()?;

        Ok(Some(Self {
            array_len: range.len(),
            offset: range.start + self.offset(),
            indices,
            values,
            chunk_offsets: new_chunk_offsets,
            offset_within_chunk,
        }))
    }

    // https://docs.google.com/spreadsheets/d/1D9vBZ1QJ6mwcIvV5wIL0hjGgVchcEnAyhvitqWu2ugU
    const PREFER_MAP_WHEN_PATCHES_OVER_INDICES_LESS_THAN: f64 = 5.0;

    fn is_map_faster_than_search(&self, take_indices: &PrimitiveArray) -> bool {
        (self.num_patches() as f64 / take_indices.len() as f64)
            < Self::PREFER_MAP_WHEN_PATCHES_OVER_INDICES_LESS_THAN
    }

    /// Take the indices from the patches
    ///
    /// Any nulls in take_indices are added to the resulting patches.
    pub fn take_with_nulls(
        &self,
        take_indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        self.take_impl(take_indices, true, ctx)
    }

    /// Take the indices from the patches.
    ///
    /// Any nulls in take_indices are ignored.
    pub fn take(
        &self,
        take_indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        self.take_impl(take_indices, false, ctx)
    }

    fn take_impl(
        &self,
        take_indices: &ArrayRef,
        include_nulls: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        if take_indices.is_empty() {
            return Ok(None);
        }

        // Piecewise indices are non-nullable, so `include_nulls` makes no difference to them.
        if let Some(piecewise) = take_indices.as_opt::<PiecewiseSequence>()
            && let Some((starts, lengths)) = maybe_contiguous_slices(piecewise, ctx)?
            && let Some(runs) =
                SortedRuns::try_new(&starts, lengths, self.array_len, take_indices.len())
        {
            return self.take_sorted_runs(&starts, &runs, take_indices.len(), ctx);
        }

        let take_indices = take_indices.clone().execute::<PrimitiveArray>(ctx)?;
        if self.is_map_faster_than_search(&take_indices) {
            self.take_map(take_indices, include_nulls, ctx)
        } else {
            self.take_search(take_indices, include_nulls, ctx)
        }
    }

    /// Take ascending, non-overlapping runs of indices without expanding them.
    ///
    /// The runs and the sorted patch indices are merged by galloping along both, so the cost
    /// depends on the number of runs and patches rather than the number of indices.
    fn take_sorted_runs(
        &self,
        starts: &PrimitiveArray,
        runs: &SortedRuns,
        output_len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        let patch_indices = self.indices.clone().execute::<PrimitiveArray>(ctx)?;
        let mut new_indices = BufferMut::<u64>::with_capacity_in(
            self.num_patches().min(output_len),
            ctx.allocator().clone(),
        );
        let mut value_runs = ValueRuns::default();
        match_each_unsigned_integer_ptype!(patch_indices.ptype(), |P| {
            match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                merge_sorted_runs(
                    patch_indices.as_slice::<P>(),
                    self.offset,
                    starts.as_slice::<S>(),
                    runs,
                    &mut new_indices,
                    &mut value_runs,
                )
            })
        });

        if new_indices.is_empty() {
            return Ok(None);
        }
        let values = value_runs.take_from(&self.values)?;

        // SAFETY: there is one index and one value per matched patch. The indices are strictly
        // increasing non-nullable `u64` positions below `output_len`.
        Ok(Some(unsafe {
            Self::new_unchecked(output_len, 0, new_indices.into_array(), values, None, None)
        }))
    }

    pub fn take_search(
        &self,
        take_indices: PrimitiveArray,
        include_nulls: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        let take_indices_validity = take_indices.validity()?;
        // Take indices are non-negative; reinterpret to unsigned so the `TakeT` dimension
        // dispatches over 4 widths instead of 8.
        let take_indices_unsigned =
            take_indices.reinterpret_cast(take_indices.ptype().to_unsigned());
        let patch_indices = self.indices.clone().execute::<PrimitiveArray>(ctx)?;
        let chunk_offsets = self
            .chunk_offsets()
            .as_ref()
            .map(|co| co.clone().execute::<PrimitiveArray>(ctx))
            .transpose()?;

        let take_validity = take_indices_validity.execute_mask(take_indices.len(), ctx)?;
        let (values_indices, new_indices) =
            match_each_unsigned_integer_ptype!(patch_indices.ptype(), |PatchT| {
                match_each_unsigned_integer_ptype!(take_indices_unsigned.ptype(), |TakeT| {
                    self.take_search_typed(
                        patch_indices.as_slice::<PatchT>(),
                        take_indices_unsigned.as_slice::<TakeT>(),
                        chunk_offsets.as_ref(),
                        take_validity,
                        include_nulls,
                        ctx.allocator(),
                    )
                })
            })?;

        if new_indices.is_empty() {
            return Ok(None);
        }

        let new_indices = new_indices.into_array();
        let new_array_len = take_indices.len();
        let values_validity = take_indices_validity.take(&new_indices)?;

        Ok(Some(Self {
            array_len: new_array_len,
            offset: 0,
            indices: new_indices,
            values: self
                .values()
                .take(PrimitiveArray::new(values_indices, values_validity).into_array())?,
            chunk_offsets: None,
            offset_within_chunk: Some(0), // Reset when creating new Patches.
        }))
    }

    fn take_search_typed<PatchT, TakeT>(
        &self,
        patch_indices: &[PatchT],
        take_indices: &[TakeT],
        chunk_offsets: Option<&PrimitiveArray>,
        take_validity: Mask,
        include_nulls: bool,
        allocator: &BufferAllocatorRef,
    ) -> VortexResult<(BufferMut<u64>, BufferMut<u64>)>
    where
        PatchT: UnsignedPType,
        TakeT: UnsignedPType,
        usize: TryFrom<PatchT>,
    {
        if let Some(chunk_offsets) = chunk_offsets {
            return match_each_unsigned_integer_ptype!(chunk_offsets.ptype(), |OffsetT| {
                self.take_search_chunked::<PatchT, TakeT, OffsetT>(
                    patch_indices,
                    take_indices,
                    chunk_offsets.as_slice::<OffsetT>(),
                    take_validity,
                    include_nulls,
                    allocator,
                )
            });
        }

        take_indices_with_search_fn(
            patch_indices,
            take_indices,
            take_validity,
            include_nulls,
            allocator,
            |take_idx| {
                let Some(offset) = <PatchT as NumCast>::from(self.offset) else {
                    // An offset too large for `PatchT` exceeds every patch index.
                    return Ok(SearchResult::NotFound(patch_indices.len()));
                };

                // A needle that overflows `PatchT` is past every patch index.
                let Some(needle) = take_idx.checked_add(&offset) else {
                    return Ok(SearchResult::NotFound(patch_indices.len()));
                };
                patch_indices.search_sorted(&needle, SearchSortedSide::Left)
            },
        )
    }

    fn take_search_chunked<PatchT, TakeT, OffsetT>(
        &self,
        patch_indices: &[PatchT],
        take_indices: &[TakeT],
        chunk_offsets: &[OffsetT],
        take_validity: Mask,
        include_nulls: bool,
        allocator: &BufferAllocatorRef,
    ) -> VortexResult<(BufferMut<u64>, BufferMut<u64>)>
    where
        PatchT: UnsignedPType,
        TakeT: UnsignedPType,
        OffsetT: UnsignedPType,
        usize: TryFrom<PatchT> + TryFrom<OffsetT>,
    {
        take_indices_with_search_fn(
            patch_indices,
            take_indices,
            take_validity,
            include_nulls,
            allocator,
            |take_idx| self.search_index_chunked_batch(patch_indices, chunk_offsets, take_idx),
        )
    }

    pub fn take_map(
        &self,
        take_indices: PrimitiveArray,
        include_nulls: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        let indices = self.indices.clone().execute::<PrimitiveArray>(ctx)?;
        let new_length = take_indices.len();
        // Take indices are non-negative; reinterpret to unsigned (4 widths instead of 8).
        let take_indices_unsigned =
            take_indices.reinterpret_cast(take_indices.ptype().to_unsigned());

        let min_index = self.min_index(ctx)?;
        let max_index = self.max_index(ctx)?;

        let Some((new_sparse_indices, value_indices)) =
            match_each_unsigned_integer_ptype!(indices.ptype(), |Indices| {
                match_each_unsigned_integer_ptype!(take_indices_unsigned.ptype(), |TakeIndices| {
                    let take_validity = take_indices
                        .validity()?
                        .execute_mask(take_indices.len(), ctx)?;
                    let take_nullability = take_indices.validity()?.nullability();
                    let take_slice = take_indices_unsigned.as_slice::<TakeIndices>();
                    take_map::<_, TakeIndices>(
                        indices.as_slice::<Indices>(),
                        take_slice,
                        take_validity,
                        take_nullability,
                        self.offset(),
                        min_index,
                        max_index,
                        include_nulls,
                        ctx.allocator(),
                    )?
                })
            })
        else {
            return Ok(None);
        };

        let taken_values = self.values().take(value_indices)?;

        Ok(Some(Patches {
            array_len: new_length,
            offset: 0,
            indices: new_sparse_indices,
            values: taken_values,
            // TODO(0ax1): Chunk offsets are invalid after take is applied.
            chunk_offsets: None,
            offset_within_chunk: self.offset_within_chunk,
        }))
    }

    pub fn map_values<F>(self, f: F) -> VortexResult<Self>
    where
        F: FnOnce(ArrayRef) -> VortexResult<ArrayRef>,
    {
        let values = f(self.values)?;
        if self.indices.len() != values.len() {
            vortex_bail!(
                "map_values must preserve length: expected {} received {}",
                self.indices.len(),
                values.len()
            )
        }

        Ok(Self {
            array_len: self.array_len,
            offset: self.offset,
            indices: self.indices,
            values,
            chunk_offsets: self.chunk_offsets,
            offset_within_chunk: self.offset_within_chunk,
        })
    }
}

/// Returns `chunk_offset` relative to `base_offset`, the first chunk's offset.
///
/// Offsets read from a file are untrusted, and a later chunk whose offset is below the first
/// would otherwise underflow.
fn relative_chunk_offset(chunk_offset: usize, base_offset: usize) -> VortexResult<usize> {
    chunk_offset
        .checked_sub(base_offset)
        .ok_or_else(|| vortex_err!("Patch chunk offsets are not non-decreasing"))
}

/// Binary searches for each of `needles` in the indices array, sharing one searcher.
///
/// # Returns
/// Per needle, [`SearchResult::Found`] with the position if it exists, or
/// [`SearchResult::NotFound`] with the insertion point if not found.
fn search_index_binary_search<const N: usize>(
    indices: &ArrayRef,
    needles: [usize; N],
    ctx: &mut ExecutionCtx,
) -> VortexResult<[SearchResult; N]> {
    // A needle that does not fit the index type is a non-negative integer (a usize) larger than
    // all values in this array, so it is never found and sorts last.
    let mut results = [SearchResult::NotFound(indices.len()); N];

    if let Some(primitive) = indices.as_opt::<Primitive>() {
        match_each_unsigned_integer_ptype!(primitive.ptype(), |T| {
            let values = primitive.as_slice::<T>();
            for (result, needle) in results.iter_mut().zip(needles) {
                if let Ok(needle) = T::try_from(needle) {
                    *result = values.search_sorted(&needle, SearchSortedSide::Left)?;
                }
            }
        });
        return Ok(results);
    }

    match_each_unsigned_integer_ptype!(indices.dtype().as_ptype(), |T| {
        let searcher = SearchSortedPrimitiveArray::<T>::new(indices, ctx);
        for (result, needle) in results.iter_mut().zip(needles) {
            *result = searcher.search_sorted(&needle, SearchSortedSide::Left)?;
        }
    });
    Ok(results)
}

#[expect(clippy::too_many_arguments)] // private function, can clean up one day
fn take_map<I: NativePType + Hash + Eq + TryFrom<usize>, T: NativePType>(
    indices: &[I],
    take_indices: &[T],
    take_validity: Mask,
    take_nullability: Nullability,
    indices_offset: usize,
    min_index: usize,
    max_index: usize,
    include_nulls: bool,
    allocator: &BufferAllocatorRef,
) -> VortexResult<Option<(ArrayRef, ArrayRef)>>
where
    usize: TryFrom<T>,
    VortexError: From<<I as TryFrom<usize>>::Error>,
{
    let offset_i = I::try_from(indices_offset)?;

    let sparse_index_to_value_index: HashMap<I, usize> = indices
        .iter()
        .copied()
        .map(|idx| idx - offset_i)
        .enumerate()
        .map(|(value_index, sparse_index)| (sparse_index, value_index))
        .collect();

    let mut new_sparse_indices =
        BufferMut::<u64>::with_capacity_in(take_indices.len(), allocator.clone());
    let mut value_indices =
        BufferMut::<u64>::with_capacity_in(take_indices.len(), allocator.clone());

    for (idx_in_take, &take_idx) in take_indices.iter().enumerate() {
        let ti = usize::try_from(take_idx)
            .map_err(|_| vortex_err!("Failed to convert index to usize"))?;

        // If we have to take nulls the take index doesn't matter, make it 0 for consistency
        let is_null = match take_validity.bit_buffer() {
            AllOr::All => false,
            AllOr::None => true,
            AllOr::Some(buf) => !buf.value(idx_in_take),
        };
        if is_null {
            if include_nulls {
                new_sparse_indices.push(idx_in_take as u64);
                value_indices.push(0);
            }
        } else if ti >= min_index && ti <= max_index {
            let ti_as_i = I::try_from(ti)
                .map_err(|_| vortex_err!("take index does not fit in index type"))?;
            if let Some(&value_index) = sparse_index_to_value_index.get(&ti_as_i) {
                new_sparse_indices.push(idx_in_take as u64);
                value_indices.push(value_index as u64);
            }
        }
    }

    if new_sparse_indices.is_empty() {
        return Ok(None);
    }

    let new_sparse_indices = new_sparse_indices.into_array();
    let values_validity =
        Validity::from_mask(take_validity, take_nullability).take(&new_sparse_indices)?;
    Ok(Some((
        new_sparse_indices,
        PrimitiveArray::new(value_indices, values_validity).into_array(),
    )))
}

/// Filter patches with the provided mask (in flattened space).
///
/// The filter mask may contain indices that are non-patched. The return value of this function
/// is a new set of `Patches` with the indices relative to the provided `mask` rank, and the
/// patch values.
///
/// Choose between sparse searches and bitmap ranks without building the mask indices:
///
/// * Far more patches than selected rows: gallop through the patches.
/// * Very sparse patches or selections with cached mask indices: gallop the smaller side through
///   the larger.
/// * Otherwise: intersect the patches with the bitmap and rank only retained patches.
fn filter_patches_with_mask<T: IntegerPType>(
    patch_indices: &[T],
    offset: usize,
    patch_values: &ArrayRef,
    mask: &MaskValues,
    allocator: &BufferAllocatorRef,
) -> VortexResult<Option<Patches>> {
    let true_count = mask.true_count();
    let patch_count = patch_indices.len();
    let expected_matches = true_count.min(patch_count);

    // The mask rank of each kept patch, and a bitmap over the original patches marking them.
    let mut new_patch_indices =
        BufferMut::<u64>::with_capacity_in(expected_matches, allocator.clone());
    let mut kept_patches = BitBufferMut::from_buffer(
        BufferMut::zeroed_in(patch_count.div_ceil(8), allocator.clone()),
        0,
        patch_count,
    );

    // Gallop when patches far outnumber selected rows or when cached mask indices are very
    // sparse; otherwise intersect with the bitmap and rank only retained patches.
    if patch_count > true_count.saturating_mul(16) {
        gallop_patches_for_mask_indices(
            patch_indices,
            offset,
            mask,
            &mut new_patch_indices,
            &mut kept_patches,
        )?;
    } else if let Some(mask_indices) = mask.cached_indices()
        && expected_matches.saturating_mul(256) < mask.len()
    {
        if patch_count <= true_count {
            gallop_mask_indices_for_patches(
                patch_indices,
                offset,
                mask_indices,
                &mut new_patch_indices,
                &mut kept_patches,
            )?;
        } else {
            gallop_patches_for_mask_indices(
                patch_indices,
                offset,
                mask,
                &mut new_patch_indices,
                &mut kept_patches,
            )?;
        }
    } else {
        rank_patches_in_mask_bitmap(
            patch_indices,
            offset,
            mask.bit_buffer(),
            &mut new_patch_indices,
            &mut kept_patches,
        )?;
    }

    let new_patch_values = match new_patch_indices.len() {
        0 => return Ok(None),
        kept if kept == patch_count => patch_values.clone(),
        _ => patch_values.filter(Mask::from_buffer(kept_patches.freeze()))?,
    };
    let new_patch_indices = new_patch_indices.into_array();

    // SAFETY: there is one index and one value per kept patch. The indices are strictly
    // increasing non-nullable `u64` mask ranks below `true_count`.
    Ok(Some(unsafe {
        Patches::new_unchecked(
            true_count,
            0,
            new_patch_indices,
            new_patch_values,
            // TODO(0ax1): Chunk offsets are invalid after a filter is applied.
            None,
            None,
        )
    }))
}

/// Returns the first position at or after `start` whose value is not less than `needle`.
///
/// The cost is logarithmic in the distance from `start` to the result.
fn gallop_lower_bound<T: Ord>(values: &[T], start: usize, needle: &T) -> usize {
    gallop_partition_point(values, start, |value| value < needle)
}

/// Returns the first position at or after `start` for which `pred` is false, where `pred` is
/// true for a prefix of `values`.
///
/// The cost is logarithmic in the distance from `start` to the result.
#[inline]
fn gallop_partition_point<T>(
    values: &[T],
    start: usize,
    mut pred: impl FnMut(&T) -> bool,
) -> usize {
    let mut low = start;
    let mut high = start;
    let mut step = 1;

    while high < values.len() && pred(&values[high]) {
        low = high + 1;
        high += step;
        step *= 2;
    }

    let high = high.min(values.len());
    low + values[low..high].partition_point(pred)
}

/// Finds the patch of each mask index, for masks that are sparser than the patches.
///
/// Mask indices after the last patch cannot match, so we skip them.
fn gallop_patches_for_mask_indices<T: IntegerPType>(
    patch_indices: &[T],
    offset: usize,
    mask: &MaskValues,
    new_patch_indices: &mut BufferMut<u64>,
    kept_patches: &mut BitBufferMut,
) -> VortexResult<()> {
    let Some(&last_patch_index) = patch_indices.last() else {
        return Ok(());
    };
    let last_mask_index = patch_index_to_usize(last_patch_index, offset)?;

    let mut patch_position = 0;
    let mut mask_position = 0;

    let mut visit = |mask_index: usize| {
        // At most the last patch index, so it fits in `T` and the search stays in bounds.
        let needle = <T as NumCast>::from(mask_index + offset)
            .vortex_expect("mask index is at most the last patch index");

        patch_position = gallop_lower_bound(patch_indices, patch_position, &needle);
        if patch_indices[patch_position] == needle {
            new_patch_indices.push(mask_position as u64);
            kept_patches.set(patch_position);
            patch_position += 1;
        }

        mask_position += 1;
    };

    match mask.cached_indices() {
        Some(mask_indices) => {
            let end = mask_indices.partition_point(|&mask_index| mask_index <= last_mask_index);
            mask_indices[..end]
                .iter()
                .for_each(|&mask_index| visit(mask_index));
        }
        None => mask
            .bit_buffer()
            .slice(..=last_mask_index)
            .for_each_set_index(visit),
    }

    Ok(())
}

/// Finds the mask position of each patch, for patches that are not sparser than the mask.
fn gallop_mask_indices_for_patches<T: IntegerPType>(
    patch_indices: &[T],
    offset: usize,
    mask_indices: &[usize],
    new_patch_indices: &mut BufferMut<u64>,
    kept_patches: &mut BitBufferMut,
) -> VortexResult<()> {
    let mut mask_position = 0;

    for (patch_position, patch_index) in patch_indices.iter().enumerate() {
        let index = patch_index_to_usize(*patch_index, offset)?;

        mask_position = gallop_lower_bound(mask_indices, mask_position, &index);
        if mask_position == mask_indices.len() {
            break;
        }

        if mask_indices[mask_position] == index {
            new_patch_indices.push(mask_position as u64);
            kept_patches.set(patch_position);
            mask_position += 1;
        }
    }

    Ok(())
}

/// Finds the mask position of each patch from the mask bitmap, without building the mask indices.
///
/// Each bitmap word is counted once. Rejected patches need no rank query; retained patches add
/// the population count of the bits preceding them in the current word.
fn rank_patches_in_mask_bitmap<T: IntegerPType>(
    patch_indices: &[T],
    offset: usize,
    mask: &BitBuffer,
    new_patch_indices: &mut BufferMut<u64>,
    kept_patches: &mut BitBufferMut,
) -> VortexResult<()> {
    // Compile scalar population counts with the CPU's features, including POPCNT on x86.
    dispatch!(simd_level(), simd => {
        rank_patches_in_mask_bitmap_simd(
            simd, patch_indices, offset, mask, new_patch_indices, kept_patches,
        )
    })
}

#[simd]
fn rank_patches_in_mask_bitmap_simd<S: Simd, T: IntegerPType>(
    _: S,
    patch_indices: &[T],
    offset: usize,
    mask: &BitBuffer,
    new_patch_indices: &mut BufferMut<u64>,
    kept_patches: &mut BitBufferMut,
) -> VortexResult<()> {
    let chunks = mask.chunks();
    let mut words = chunks
        .iter()
        .chain(std::iter::once(chunks.remainder_bits()));
    let mut word = words.next().unwrap_or(0);
    let mut word_start = 0;
    let mut rank = 0;

    for (patch_position, patch_index) in patch_indices.iter().enumerate() {
        let index = patch_index_to_usize(*patch_index, offset)?;

        if mask.value(index) {
            while index - word_start >= 64 {
                rank += word.count_ones() as u64;
                word = words.next().vortex_expect("patch is within the mask");
                word_start += 64;
            }
            let preceding = word & ((1u64 << (index - word_start)) - 1);
            new_patch_indices.push(rank + preceding.count_ones() as u64);
            kept_patches.set(patch_position);
        }
    }

    Ok(())
}

#[inline]
fn patch_index_to_usize<T: IntegerPType>(patch_index: T, offset: usize) -> VortexResult<usize> {
    Ok(patch_index
        .to_usize()
        .ok_or_else(|| vortex_err!("patch index does not fit in usize"))?
        - offset)
}

fn take_indices_with_search_fn<
    I: UnsignedPType,
    T: IntegerPType,
    F: Fn(I) -> VortexResult<SearchResult>,
>(
    indices: &[I],
    take_indices: &[T],
    take_validity: Mask,
    include_nulls: bool,
    allocator: &BufferAllocatorRef,
    search_fn: F,
) -> VortexResult<(BufferMut<u64>, BufferMut<u64>)> {
    let mut values_indices = BufferMut::with_capacity_in(take_indices.len(), allocator.clone());
    let mut new_indices = BufferMut::with_capacity_in(take_indices.len(), allocator.clone());

    for (new_patch_idx, &take_idx) in take_indices.iter().enumerate() {
        if !take_validity.value(new_patch_idx) {
            if include_nulls {
                // For nulls, patch index doesn't matter - use 0 for consistency
                values_indices.push(0u64);
                new_indices.push(new_patch_idx as u64);
            }
            continue;
        } else {
            let search_result = match I::from(take_idx) {
                Some(idx) => search_fn(idx)?,
                None => SearchResult::NotFound(indices.len()),
            };

            if let Some(patch_idx) = search_result.to_found() {
                values_indices.push(patch_idx as u64);
                new_indices.push(new_patch_idx as u64);
            }
        }
    }

    Ok((values_indices, new_indices))
}

/// The lengths of take index runs that are ascending, non-overlapping, and in bounds.
enum SortedRuns {
    /// Every run has this length.
    Constant(usize),
    /// The output offset of each run, followed by the total length.
    Offsets(Vec<usize>),
}

impl SortedRuns {
    /// Returns `None` unless the runs are ascending, non-overlapping, and in bounds, and their
    /// lengths sum to `output_len`.
    fn try_new(
        starts: &PrimitiveArray,
        lengths: Columnar,
        array_len: usize,
        output_len: usize,
    ) -> Option<Self> {
        match lengths {
            Columnar::Constant(length) => {
                let length = constant_unsigned_usize(&length);
                let sorted = match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                    constant_runs_are_sorted(starts.as_slice::<S>(), length, array_len)
                });
                (sorted && starts.len().checked_mul(length) == Some(output_len))
                    .then_some(Self::Constant(length))
            }
            Columnar::Canonical(lengths) => {
                let lengths = lengths.into_primitive();
                let offsets = match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
                    match_each_unsigned_integer_ptype!(lengths.ptype(), |L| {
                        sorted_run_offsets(
                            starts.as_slice::<S>(),
                            lengths.as_slice::<L>(),
                            array_len,
                        )
                    })
                })?;
                (offsets.last() == Some(&output_len)).then_some(Self::Offsets(offsets))
            }
        }
    }

    #[inline]
    fn offset(&self, run: usize) -> usize {
        match self {
            Self::Constant(length) => run * length,
            Self::Offsets(offsets) => offsets[run],
        }
    }

    #[inline]
    fn len(&self, run: usize) -> usize {
        match self {
            Self::Constant(length) => *length,
            Self::Offsets(offsets) => offsets[run + 1] - offsets[run],
        }
    }
}

fn constant_runs_are_sorted<S: UnsignedPType>(
    starts: &[S],
    length: usize,
    array_len: usize,
) -> bool {
    let end = |start: &S| -> usize {
        let start: usize = start.as_();
        start.saturating_add(length)
    };
    starts.last().is_some_and(|last| end(last) <= array_len)
        && starts.windows(2).all(|w| end(&w[0]) <= w[1].as_())
}

/// Returns the output offset of each run followed by the total length, or `None` unless the runs
/// are ascending, non-overlapping, and in bounds.
fn sorted_run_offsets<S: UnsignedPType, L: UnsignedPType>(
    starts: &[S],
    lengths: &[L],
    array_len: usize,
) -> Option<Vec<usize>> {
    let mut offsets = Vec::with_capacity(starts.len() + 1);
    let mut total = 0;
    let mut end = 0;
    for (&start, &length) in starts.iter().zip(lengths) {
        let (start, length): (usize, usize) = (start.as_(), length.as_());
        if start < end {
            return None;
        }
        end = start.checked_add(length).filter(|&end| end <= array_len)?;
        offsets.push(total);
        // Non-overlapping runs in bounds sum to at most `array_len`.
        total += length;
    }
    offsets.push(total);
    Some(offsets)
}

/// Merges sorted take index runs with the sorted patch indices.
///
/// Gallops through the patches to the start of each run, and through the run starts to the next
/// patch, so runs and patches that do not meet are skipped in logarithmic time. Pushes the output
/// position of every matched patch to `new_indices` and its value position to `value_runs`.
fn merge_sorted_runs<P: UnsignedPType, S: UnsignedPType>(
    patch_indices: &[P],
    offset: usize,
    starts: &[S],
    runs: &SortedRuns,
    new_indices: &mut BufferMut<u64>,
    value_runs: &mut ValueRuns,
) {
    let mut patch = 0;
    let mut run = 0;
    while run < starts.len() {
        // Compare in the offset space of the stored patch indices.
        let start = starts[run].as_() + offset;
        patch = gallop_partition_point(patch_indices, patch, |p| p.as_() < start);
        let Some(next) = patch_indices.get(patch) else {
            break;
        };

        let end = start + runs.len(run);
        let mut next = next.as_();
        if next < end {
            let matched = gallop_partition_point(patch_indices, patch + 1, |p| p.as_() < end);
            let output_offset = runs.offset(run);
            new_indices.extend(
                patch_indices[patch..matched]
                    .iter()
                    .map(|p| (p.as_() - start + output_offset) as u64),
            );
            value_runs.push(patch, matched - patch);
            patch = matched;
            let Some(after) = patch_indices.get(patch) else {
                break;
            };
            next = after.as_();
        }

        // Move to the last run starting at or before the next patch, the only one that may
        // contain it.
        let following = gallop_partition_point(starts, run + 1, |s| s.as_() + offset <= next);
        run = (following - 1).max(run + 1);
    }
}

/// Positions of the taken patch values, as contiguous runs.
#[derive(Default)]
struct ValueRuns {
    starts: Vec<u64>,
    lengths: Vec<u64>,
    len: usize,
}

impl ValueRuns {
    /// Appends a run, extending the previous one when they meet.
    fn push(&mut self, start: usize, length: usize) {
        self.len += length;
        let (start, length) = (start as u64, length as u64);
        if let (Some(&last_start), Some(last_length)) =
            (self.starts.last(), self.lengths.last_mut())
            && last_start + *last_length == start
        {
            *last_length += length;
            return;
        }
        self.starts.push(start);
        self.lengths.push(length);
    }

    /// Takes the runs from `values`, slicing when there is only one.
    fn take_from(self, values: &ArrayRef) -> VortexResult<ArrayRef> {
        if let [start] = self.starts.as_slice() {
            let start = usize::try_from(*start)?;
            return values.slice(start..start + self.len);
        }
        values.take(contiguous_runs(self.starts, self.lengths, self.len))
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_buffer::BufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::PiecewiseSequenceArray;
    use crate::assert_arrays_eq;
    use crate::dtype::PType;
    use crate::patches::Patches;
    use crate::patches::PatchesMetadata;
    use crate::patches::PrimitiveArray;
    use crate::search_sorted::SearchResult;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::unchunked(false)]
    #[case::chunked(true)]
    fn test_from_metadata_without_offset_within_chunk(#[case] chunked: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = PatchesMetadata::new(
            3,
            0,
            PType::U32,
            chunked.then_some(3),
            chunked.then_some(PType::U32),
            None,
        );
        let patches = Patches::from_metadata(
            3072,
            &metadata,
            buffer![7u32, 1029, 2051].into_array(),
            buffer![11i32, 22, 33].into_array(),
            chunked.then(|| buffer![0u32, 1, 2].into_array()),
            &mut ctx,
        )?;

        assert_eq!(patches.offset_within_chunk(), chunked.then_some(0));
        assert_eq!(
            patches.search_index(1029, &mut ctx)?,
            SearchResult::Found(1)
        );
        Ok(())
    }

    #[rstest]
    fn test_from_metadata_rejects_inconsistent_chunk_offset(
        #[values(0, 2, 3, 501, usize::MAX)] offset_within_chunk: usize,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        // The original first chunk had patches at 100 and 500; slicing at 500 removed one.
        let metadata = PatchesMetadata::new(
            2,
            500,
            PType::U32,
            Some(2),
            Some(PType::U32),
            Some(offset_within_chunk),
        );
        let error = Patches::from_metadata(
            1000,
            &metadata,
            buffer![500u32, 1200].into_array(),
            buffer![11i32, 22].into_array(),
            Some(buffer![0u32, 2].into_array()),
            &mut ctx,
        )
        .expect_err("inconsistent patch offset must be rejected");
        assert!(error.to_string().contains("Patch offset within chunk"));
    }

    #[rstest]
    #[case::single_chunk(900..901)]
    #[case::later_single_chunk(1500..1501)]
    #[case::multiple_chunks(900..2050)]
    fn test_from_metadata_short_slice(#[case] range: Range<usize>) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = PrimitiveArray::from_iter(0u32..3072).into_array();
        let patches = Patches::new(
            3072,
            0,
            indices.clone(),
            indices,
            Some(buffer![0u32, 1024, 2048].into_array()),
            &mut ctx,
        )?;
        let sliced = patches.slice(range, &mut ctx)?.expect("slice has patches");
        let metadata = sliced.to_metadata(sliced.array_len(), sliced.dtype())?;
        let read = Patches::from_metadata(
            sliced.array_len(),
            &metadata,
            sliced.indices().clone(),
            sliced.values().clone(),
            sliced.chunk_offsets().clone(),
            &mut ctx,
        )?;

        assert_eq!(read.offset_within_chunk(), sliced.offset_within_chunk());
        assert_eq!(read.search_index(0, &mut ctx)?, SearchResult::Found(0));
        assert_arrays_eq!(read.values(), sliced.values(), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_new_rejects_repeated_and_unsorted_indices() {
        let mut ctx = SESSION.create_execution_ctx();
        let repeated = Patches::new(
            5,
            0,
            buffer![1u32, 1].into_array(),
            buffer![10i32, 20].into_array(),
            None,
            &mut ctx,
        );
        assert!(repeated.is_err_and(|err| {
            err.to_string()
                .contains("Patch indices must be strictly increasing")
        }));

        let unsorted_indices = buffer![3u32, 1].into_array();
        unsorted_indices
            .statistics()
            .set(Stat::IsStrictSorted, Precision::exact(true));
        let unsorted = Patches::new(
            5,
            0,
            unsorted_indices,
            buffer![10i32, 20].into_array(),
            None,
            &mut ctx,
        );
        assert!(unsorted.is_err_and(|err| {
            err.to_string()
                .contains("Patch indices must be strictly increasing")
        }));
    }

    #[test]
    fn test_filter() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            100,
            0,
            buffer![10u32, 11, 20].into_array(),
            buffer![100, 110, 200].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let filtered = patches
            .filter(&Mask::from_indices(100, vec![10, 20, 30]), &mut ctx)
            .unwrap()
            .unwrap();

        assert_arrays_eq!(
            filtered.indices(),
            PrimitiveArray::from_iter([0u64, 1]),
            &mut ctx
        );
        assert_arrays_eq!(
            filtered.values(),
            PrimitiveArray::from_iter([100i32, 200]),
            &mut ctx
        );
    }

    #[test]
    fn take_with_nulls() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            20,
            0,
            buffer![2u64, 9, 15].into_array(),
            PrimitiveArray::new(buffer![33_i32, 44, 55], Validity::AllValid).into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take(
                &PrimitiveArray::new(buffer![9, 0], Validity::from_iter(vec![true, false]))
                    .into_array(),
                &mut ctx,
            )
            .unwrap()
            .unwrap();
        let values = taken.values();
        let primitive_indices = taken.indices();
        assert_eq!(taken.array_len(), 2);
        assert_arrays_eq!(
            values,
            PrimitiveArray::from_option_iter([Some(44i32)]),
            &mut ctx
        );
        assert_arrays_eq!(
            primitive_indices,
            PrimitiveArray::from_iter([0u64]),
            &mut ctx
        );
        assert_eq!(
            values
                .validity()
                .unwrap()
                .execute_mask(values.len(), &mut ctx)
                .unwrap(),
            Mask::from_iter(vec![true])
        );
    }

    #[test]
    fn take_search_with_nulls_chunked() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            20,
            0,
            buffer![2u64, 9, 15].into_array(),
            buffer![33_i32, 44, 55].into_array(),
            Some(buffer![0u64].into_array()),
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take_search(
                PrimitiveArray::new(buffer![9, 0], Validity::from_iter([true, false])),
                true,
                &mut ctx,
            )
            .unwrap()
            .unwrap();

        let values = taken.values();
        assert_eq!(taken.array_len(), 2);
        assert_arrays_eq!(
            values,
            PrimitiveArray::from_option_iter([Some(44i32), None]),
            &mut ctx
        );
        assert_arrays_eq!(
            taken.indices(),
            PrimitiveArray::from_iter([0u64, 1]),
            &mut ctx
        );

        assert_eq!(
            values
                .validity()
                .unwrap()
                .execute_mask(values.len(), &mut ctx)
                .unwrap(),
            Mask::from_iter([true, false])
        );
    }

    #[test]
    fn take_search_chunked_multiple_chunks() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            2048,
            0,
            buffer![100u64, 500, 1200, 1800].into_array(),
            buffer![10_i32, 20, 30, 40].into_array(),
            Some(buffer![0u64, 2].into_array()),
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take_search(
                PrimitiveArray::new(buffer![500, 1200, 999], Validity::AllValid),
                true,
                &mut ctx,
            )
            .unwrap()
            .unwrap();

        assert_eq!(taken.array_len(), 3);
        assert_arrays_eq!(
            taken.values(),
            PrimitiveArray::from_option_iter([Some(20i32), Some(30)]),
            &mut ctx
        );
        assert_arrays_eq!(
            taken.indices(),
            PrimitiveArray::from_iter([0u64, 1]),
            &mut ctx
        );
    }

    #[test]
    fn take_search_chunked_indices_with_no_patches() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            20,
            0,
            buffer![2u64, 9, 15].into_array(),
            buffer![33_i32, 44, 55].into_array(),
            Some(buffer![0u64].into_array()),
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take_search(
                PrimitiveArray::new(buffer![3, 4, 5], Validity::AllValid),
                true,
                &mut ctx,
            )
            .unwrap();

        assert!(taken.is_none());
    }

    #[test]
    fn take_search_chunked_interleaved() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            30,
            0,
            buffer![5u64, 10, 20, 25].into_array(),
            buffer![100_i32, 200, 300, 400].into_array(),
            Some(buffer![0u64].into_array()),
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take_search(
                PrimitiveArray::new(buffer![10, 15, 20, 99], Validity::AllValid),
                true,
                &mut ctx,
            )
            .unwrap()
            .unwrap();

        assert_eq!(taken.array_len(), 4);
        assert_arrays_eq!(
            taken.values(),
            PrimitiveArray::from_option_iter([Some(200i32), Some(300)]),
            &mut ctx
        );
        assert_arrays_eq!(
            taken.indices(),
            PrimitiveArray::from_iter([0u64, 2]),
            &mut ctx
        );
    }

    /// u8 patch indices on an array longer than 256: after a slice, a take index plus the slice
    /// offset exceeds `u8::MAX`. Found by the ephyra `array_ops` property.
    #[rstest]
    fn take_search_needle_past_narrow_patch_indices(
        #[values(false, true)] chunked: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunk_offsets = chunked.then(|| buffer![0u64, 2].into_array());
        let patches = Patches::new(
            1100,
            0,
            buffer![10u8, 200].into_array(),
            buffer![1i32, 2].into_array(),
            chunk_offsets,
            &mut ctx,
        )?;
        let sliced = patches
            .slice(5..1100, &mut ctx)?
            .vortex_expect("the slice keeps the patch at 200");

        // 195 is the patch at 200; 253 + 5 = 258 does not fit in u8 and matches no patch.
        let taken = sliced
            .take_search(
                PrimitiveArray::new(buffer![195u64, 253], Validity::NonNullable),
                false,
                &mut ctx,
            )?
            .vortex_expect("the patch at 200 is taken");

        assert_arrays_eq!(taken.indices(), PrimitiveArray::from_iter([0u64]), &mut ctx);
        assert_arrays_eq!(taken.values(), PrimitiveArray::from_iter([2i32]), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_take_search_multiple_chunk_offsets() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            1500,
            0,
            BufferMut::from_iter(0..1500u64).into_array(),
            BufferMut::from_iter(0..1500i32).into_array(),
            Some(buffer![0u64, 1024u64].into_array()),
            &mut ctx,
        )
        .unwrap();

        let taken = patches
            .take_search(
                PrimitiveArray::new(BufferMut::from_iter(0..1500u64), Validity::AllValid),
                false,
                &mut ctx,
            )
            .unwrap()
            .unwrap();

        assert_eq!(taken.array_len(), 1500);
        assert_arrays_eq!(
            taken.indices(),
            PrimitiveArray::from_iter(0..1500u64),
            &mut ctx
        );
        assert_arrays_eq!(
            taken.values(),
            PrimitiveArray::from_option_iter((0..1500i32).map(Some)),
            &mut ctx
        );
    }

    #[test]
    fn doubly_sliced() {
        let mut ctx = SESSION.create_execution_ctx();
        let values = buffer![15_u32, 135, 13531, 42].into_array();
        let indices = buffer![10_u64, 11, 50, 100].into_array();

        let patches = Patches::new(101, 0, indices, values, None, &mut ctx).unwrap();

        let sliced = patches.slice(15..100, &mut ctx).unwrap().unwrap();
        assert_eq!(sliced.array_len(), 100 - 15);
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([13531u32]),
            &mut ctx
        );

        assert_eq!(sliced.offset(), 15);
        assert_arrays_eq!(
            sliced.indices(),
            PrimitiveArray::from_iter([50u64]),
            &mut ctx
        );
        let doubly_sliced = sliced.slice(35..36, &mut ctx).unwrap().unwrap();
        assert_eq!(doubly_sliced.array_len(), 1);
        assert_eq!(doubly_sliced.offset(), 50);
        assert_eq!(
            doubly_sliced.search_index(0, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_arrays_eq!(
            doubly_sliced.values(),
            PrimitiveArray::from_iter([13531u32]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_all_true() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let mask = Mask::new_true(10);
        let masked = patches.mask(&mask, &mut ctx).unwrap();
        assert!(masked.is_none());
    }

    #[test]
    fn test_mask_all_false() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let mask = Mask::new_false(10);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        // Masking widens the surviving (still valid) values to nullable.
        assert!(masked.values().dtype().is_nullable());
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(100i32), Some(200), Some(300)]),
            &mut ctx
        );
        assert!(masked.values().is_valid(0, &mut ctx).unwrap());
        assert!(masked.values().is_valid(1, &mut ctx).unwrap());
        assert!(masked.values().is_valid(2, &mut ctx).unwrap());

        // Indices should remain unchanged
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([2u64, 5, 8]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_partial() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that removes patches at indices 2 and 8 (but not 5)
        let mask = Mask::from_iter([
            false, false, true, false, false, false, false, false, true, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        // Only the patch at index 5 should remain
        assert_eq!(masked.values().len(), 1);
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(200i32)]),
            &mut ctx
        );

        // Only index 5 should remain
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([5u64]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_with_offset() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            5,                                  // offset
            buffer![7u64, 10, 13].into_array(), // actual indices are 2, 5, 8
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that sets actual index 2 to null
        let mask = Mask::from_iter([
            false, false, true, false, false, false, false, false, false, false,
        ]);

        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();
        assert_eq!(masked.array_len(), 10);
        assert_eq!(masked.offset(), 5);
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([10u64, 13]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(200i32), Some(300)]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_nullable_values() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)]).into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Test masking removes patch at index 2
        let mask = Mask::from_iter([
            false, false, true, false, false, false, false, false, false, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        // Patches at indices 5 and 8 should remain
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([5u64, 8]),
            &mut ctx
        );

        // Values should be the null and 300
        let masked_values = masked
            .values()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        assert_eq!(masked_values.len(), 2);
        assert!(!masked_values.is_valid(0, &mut ctx).unwrap()); // the null value at index 5
        assert!(masked_values.is_valid(1, &mut ctx).unwrap()); // the 300 value at index 8
        assert_eq!(
            i32::try_from(&masked_values.execute_scalar(1, &mut ctx).unwrap()).unwrap(),
            300i32
        );
    }

    /// Covers each filter algorithm.
    #[rstest]
    #[case::sparse_mask((0..1000).step_by(2).collect(), (0..1000).step_by(97).collect())]
    #[case::sparse_patches((0..1000).step_by(97).collect(), (0..1000).step_by(2).collect())]
    #[case::very_sparse_patches(vec![2, 998], (0..1000).step_by(2).collect())]
    #[case::similar_sizes((0..1000).step_by(3).collect(), (0..1000).step_by(2).collect())]
    #[case::moderately_sparse_mask((0..1000).step_by(2).collect(), (0..1000).step_by(17).collect())]
    #[case::no_overlap((0..500).collect(), (500..1000).step_by(50).collect())]
    #[case::no_overlap_sparse_patches((500..1000).step_by(100).collect(), (0..500).collect())]
    #[case::edges(vec![0, 1, 998, 999], vec![0, 999])]
    #[case::sparse_cached_mask_late_match((0..1000).step_by(100).collect(), vec![3, 900])]
    #[case::all_patches_kept((0..1000).step_by(100).collect(), (0..1000).step_by(2).collect())]
    fn test_filter_matches_naive(
        #[case] patch_indices: Vec<usize>,
        #[case] mask_indices: Vec<usize>,
        #[values(0, 5)] offset: usize,
        #[values(true, false)] cache_mask_indices: bool,
        #[values(0, 3)] mask_offset: usize,
    ) -> VortexResult<()> {
        const LEN: usize = 1000;
        let mut ctx = SESSION.create_execution_ctx();

        let patches = Patches::new(
            LEN,
            offset,
            patch_indices
                .iter()
                .map(|&index| u32::try_from(index + offset).vortex_expect("index fits in u32"))
                .collect::<Buffer<u32>>()
                .into_array(),
            (0i32..)
                .take(patch_indices.len())
                .collect::<Buffer<i32>>()
                .into_array(),
            None,
            &mut ctx,
        )?;

        let mask = if cache_mask_indices && mask_offset == 0 {
            Mask::from_indices(LEN, mask_indices.iter().copied())
        } else {
            let bits = BitBuffer::from_iter((0..LEN + mask_offset).map(|index| {
                index >= mask_offset && mask_indices.binary_search(&(index - mask_offset)).is_ok()
            }));
            let mask = Mask::from_buffer(bits.slice(mask_offset..));
            if cache_mask_indices {
                mask.values().vortex_expect("partial mask").indices();
            }
            mask
        };

        let (expected_indices, expected_values): (Vec<u64>, Vec<i32>) = mask_indices
            .iter()
            .enumerate()
            .filter_map(|(mask_position, index)| {
                patch_indices
                    .binary_search(index)
                    .ok()
                    .map(|patch_position| {
                        (
                            mask_position as u64,
                            i32::try_from(patch_position).vortex_expect("position fits in i32"),
                        )
                    })
            })
            .unzip();

        let filtered = patches.filter(&mask, &mut ctx)?;

        let Some(filtered) = filtered else {
            assert!(expected_indices.is_empty());
            return Ok(());
        };

        assert_eq!(filtered.array_len(), mask_indices.len());
        assert_arrays_eq!(
            filtered.indices(),
            PrimitiveArray::from_iter(expected_indices),
            &mut ctx
        );
        assert_arrays_eq!(
            filtered.values(),
            PrimitiveArray::from_iter(expected_values),
            &mut ctx
        );

        Ok(())
    }

    /// Mask indices past the maximum of the patch index type cannot match a patch.
    #[test]
    fn test_filter_sparse_mask_past_index_type_max() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            1000,
            0,
            (0..=u8::MAX).collect::<Buffer<u8>>().into_array(),
            (0..256i32).collect::<Buffer<i32>>().into_array(),
            None,
            &mut ctx,
        )?;

        let mask = Mask::from_indices(1000, [3, 255, 256, 900]);
        let filtered = patches
            .filter(&mask, &mut ctx)?
            .expect("patches at 3 and 255 are kept");

        assert_arrays_eq!(
            filtered.indices(),
            PrimitiveArray::from_iter([0u64, 1]),
            &mut ctx
        );
        assert_arrays_eq!(
            filtered.values(),
            PrimitiveArray::from_iter([3i32, 255]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_filter_keep_all() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Keep all indices (mask with indices 0-9)
        let mask = Mask::from_indices(10, 0..10);
        let filtered = patches.filter(&mask, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            filtered.indices(),
            PrimitiveArray::from_iter([2u64, 5, 8]),
            &mut ctx
        );
        assert_arrays_eq!(
            filtered.values(),
            PrimitiveArray::from_iter([100i32, 200, 300]),
            &mut ctx
        );
    }

    #[test]
    fn test_filter_none() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Filter out all (empty mask means keep nothing)
        let mask = Mask::from_indices(10, vec![]);
        let filtered = patches.filter(&mask, &mut ctx).unwrap();
        assert!(filtered.is_none());
    }

    #[test]
    fn test_filter_with_indices() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Keep indices 2, 5, 9 (so patches at 2 and 5 remain)
        let mask = Mask::from_indices(10, vec![2, 5, 9]);
        let filtered = patches.filter(&mask, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            filtered.indices(),
            PrimitiveArray::from_iter([0u64, 1]),
            &mut ctx
        ); // Adjusted indices
        assert_arrays_eq!(
            filtered.values(),
            PrimitiveArray::from_iter([100i32, 200]),
            &mut ctx
        );
    }

    #[test]
    fn test_slice_full_range() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let sliced = patches.slice(0..10, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            sliced.indices(),
            PrimitiveArray::from_iter([2u64, 5, 8]),
            &mut ctx
        );
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([100i32, 200, 300]),
            &mut ctx
        );
    }

    #[test]
    fn test_slice_partial() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Slice from 3 to 8 (includes patch at 5)
        let sliced = patches.slice(3..8, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            sliced.indices(),
            PrimitiveArray::from_iter([5u64]),
            &mut ctx
        ); // Index stays the same
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([200i32]),
            &mut ctx
        );
        assert_eq!(sliced.array_len(), 5); // 8 - 3 = 5
        assert_eq!(sliced.offset(), 3); // New offset
    }

    #[test]
    fn test_slice_no_patches() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Slice from 6 to 7 (no patches in this range)
        let sliced = patches.slice(6..7, &mut ctx).unwrap();
        assert!(sliced.is_none());
    }

    #[test]
    fn test_slice_with_offset() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            5,                                  // offset
            buffer![7u64, 10, 13].into_array(), // actual indices are 2, 5, 8
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Slice from 3 to 8 (includes patch at actual index 5)
        let sliced = patches.slice(3..8, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            sliced.indices(),
            PrimitiveArray::from_iter([10u64]),
            &mut ctx
        ); // Index stays the same (offset + 5 = 10)
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([200i32]),
            &mut ctx
        );
        assert_eq!(sliced.offset(), 8); // New offset = 5 + 3
    }

    #[test]
    fn test_indices_range() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        assert_eq!(patches.min_index(&mut ctx).unwrap(), 2);
        assert_eq!(patches.max_index(&mut ctx).unwrap(), 8);
    }

    #[test]
    fn test_search_index() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Search for exact indices
        assert_eq!(
            patches.search_index(2, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            patches.search_index(5, &mut ctx).unwrap(),
            SearchResult::Found(1)
        );
        assert_eq!(
            patches.search_index(8, &mut ctx).unwrap(),
            SearchResult::Found(2)
        );

        // Search for non-patch indices
        assert_eq!(
            patches.search_index(0, &mut ctx).unwrap(),
            SearchResult::NotFound(0)
        );
        assert_eq!(
            patches.search_index(3, &mut ctx).unwrap(),
            SearchResult::NotFound(1)
        );
        assert_eq!(
            patches.search_index(6, &mut ctx).unwrap(),
            SearchResult::NotFound(2)
        );
        assert_eq!(
            patches.search_index(9, &mut ctx).unwrap(),
            SearchResult::NotFound(3)
        );
    }

    #[test]
    fn test_mask_boundary_patches() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test masking patches at array boundaries
        let patches = Patches::new(
            10,
            0,
            buffer![0u64, 9].into_array(),
            buffer![100i32, 200].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        let mask = Mask::from_iter([
            true, false, false, false, false, false, false, false, false, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap();
        assert!(masked.is_some());
        let masked = masked.unwrap();
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([9u64]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(200i32)]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_all_patches_removed() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test when all patches are masked out
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that removes all patches
        let mask = Mask::from_iter([
            false, false, true, false, false, true, false, false, true, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap();
        assert!(masked.is_none());
    }

    #[test]
    fn test_mask_no_patches_removed() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test when no patches are masked
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that doesn't affect any patches
        let mask = Mask::from_iter([
            true, false, false, true, false, false, true, false, false, true,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([2u64, 5, 8]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(100i32), Some(200), Some(300)]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_single_patch() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test with a single patch
        let patches = Patches::new(
            5,
            0,
            buffer![2u64].into_array(),
            buffer![42i32].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that removes the single patch
        let mask = Mask::from_iter([false, false, true, false, false]);
        let masked = patches.mask(&mask, &mut ctx).unwrap();
        assert!(masked.is_none());

        // Mask that keeps the single patch
        let mask = Mask::from_iter([true, false, false, true, false]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();
        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([2u64]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(42i32)]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_contiguous_patches() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test with contiguous patches
        let patches = Patches::new(
            10,
            0,
            buffer![3u64, 4, 5, 6].into_array(),
            buffer![100i32, 200, 300, 400].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that removes middle patches
        let mask = Mask::from_iter([
            false, false, false, false, true, true, false, false, false, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([3u64, 6]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(100i32), Some(400)]),
            &mut ctx
        );
    }

    #[test]
    fn test_mask_with_large_offset() {
        let mut ctx = SESSION.create_execution_ctx();
        // Test with a large offset that shifts all indices
        let patches = Patches::new(
            20,
            15,
            buffer![16u64, 17, 19].into_array(), // actual indices are 1, 2, 4
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask that removes the patch at actual index 2
        let mask = Mask::from_iter([
            false, false, true, false, false, false, false, false, false, false, false, false,
            false, false, false, false, false, false, false, false,
        ]);
        let masked = patches.mask(&mask, &mut ctx).unwrap().unwrap();

        assert_arrays_eq!(
            masked.indices(),
            PrimitiveArray::from_iter([16u64, 19]),
            &mut ctx
        );
        assert_arrays_eq!(
            masked.values(),
            PrimitiveArray::from_option_iter([Some(100i32), Some(300)]),
            &mut ctx
        );
    }

    #[test]
    #[should_panic(expected = "Filter mask length 5 does not match array length 10")]
    fn test_mask_wrong_length() {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            10,
            0,
            buffer![2u64, 5, 8].into_array(),
            buffer![100i32, 200, 300].into_array(),
            None,
            &mut ctx,
        )
        .unwrap();

        // Mask with wrong length
        let mask = Mask::from_iter([false, false, true, false, false]);
        patches.mask(&mask, &mut ctx).unwrap();
    }

    #[test]
    fn test_chunk_offsets_search() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 200, 3000, 3100].into_array();
        let values = buffer![10i32, 20, 30, 40].into_array();
        let chunk_offsets = buffer![0u64, 2, 2, 3].into_array();
        let patches =
            Patches::new(4096, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        assert!(patches.chunk_offsets.is_some());

        // chunk 0: patches at 100, 200
        assert_eq!(
            patches.search_index(100, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            patches.search_index(200, &mut ctx).unwrap(),
            SearchResult::Found(1)
        );

        // Chunk 1 has no patches; 2000 is before the first patch in chunk 2.
        assert_eq!(
            patches.search_index(1500, &mut ctx).unwrap(),
            SearchResult::NotFound(2)
        );
        assert_eq!(
            patches.search_index(2000, &mut ctx).unwrap(),
            SearchResult::NotFound(2)
        );

        // The patches at 3000 and 3100 straddle chunks 2 and 3.
        assert_eq!(
            patches.search_index(3000, &mut ctx).unwrap(),
            SearchResult::Found(2)
        );
        assert_eq!(
            patches.search_index(3100, &mut ctx).unwrap(),
            SearchResult::Found(3)
        );

        assert_eq!(
            patches.search_index(1024, &mut ctx).unwrap(),
            SearchResult::NotFound(2)
        );
    }

    #[test]
    fn test_chunk_offsets_with_slice() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 500, 1200, 1300, 1500, 1800, 2100, 2500].into_array();
        let values = buffer![10i32, 20, 30, 35, 40, 45, 50, 60].into_array();
        let chunk_offsets = buffer![0u64, 2, 6].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced = patches.slice(1000..2200, &mut ctx).unwrap().unwrap();

        assert!(sliced.chunk_offsets.is_some());
        assert_eq!(sliced.offset(), 1000);

        assert_eq!(
            sliced.search_index(200, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            sliced.search_index(500, &mut ctx).unwrap(),
            SearchResult::Found(2)
        );
        assert_eq!(
            sliced.search_index(1100, &mut ctx).unwrap(),
            SearchResult::Found(4)
        );

        assert_eq!(
            sliced.search_index(250, &mut ctx).unwrap(),
            SearchResult::NotFound(1)
        );
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([30i32, 35, 40, 45, 50]),
            &mut ctx
        );
    }

    #[test]
    fn test_chunk_offsets_with_slice_after_first_chunk() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 500, 1200, 1300, 1500, 1800, 2100, 2500].into_array();
        let values = buffer![10i32, 20, 30, 35, 40, 45, 50, 60].into_array();
        let chunk_offsets = buffer![0u64, 2, 6].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced = patches.slice(1300..2200, &mut ctx).unwrap().unwrap();

        assert!(sliced.chunk_offsets.is_some());
        assert_eq!(sliced.offset(), 1300);

        assert_eq!(
            sliced.search_index(0, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            sliced.search_index(200, &mut ctx).unwrap(),
            SearchResult::Found(1)
        );
        assert_eq!(
            sliced.search_index(500, &mut ctx).unwrap(),
            SearchResult::Found(2)
        );
        assert_eq!(
            sliced.search_index(250, &mut ctx).unwrap(),
            SearchResult::NotFound(2)
        );
        assert_eq!(
            sliced.search_index(900, &mut ctx).unwrap(),
            SearchResult::NotFound(4)
        );
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([35i32, 40, 45, 50]),
            &mut ctx
        );
    }

    #[test]
    fn test_chunk_offsets_slice_empty_result() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 200, 3000, 3100].into_array();
        let values = buffer![10i32, 20, 30, 40].into_array();
        let chunk_offsets = buffer![0u64, 2, 2, 3].into_array();
        let patches =
            Patches::new(4000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced = patches.slice(1000..2000, &mut ctx).unwrap();
        assert!(sliced.is_none());
    }

    #[test]
    fn test_chunk_offsets_slice_single_patch() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 1200, 1300, 2500].into_array();
        let values = buffer![10i32, 20, 30, 40].into_array();
        let chunk_offsets = buffer![0u64, 1, 3].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced = patches.slice(1100..1250, &mut ctx).unwrap().unwrap();

        assert_eq!(sliced.num_patches(), 1);
        assert_eq!(sliced.offset(), 1100);
        assert_eq!(
            sliced.search_index(100, &mut ctx).unwrap(),
            SearchResult::Found(0)
        ); // 1200 - 1100 = 100
        assert_eq!(
            sliced.search_index(50, &mut ctx).unwrap(),
            SearchResult::NotFound(0)
        );
        assert_eq!(
            sliced.search_index(150, &mut ctx).unwrap(),
            SearchResult::NotFound(1)
        );
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([20i32]),
            &mut ctx
        );
    }

    #[test]
    fn test_chunk_offsets_slice_across_chunks() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 200, 1100, 1200, 2100, 2200].into_array();
        let values = buffer![10i32, 20, 30, 40, 50, 60].into_array();
        let chunk_offsets = buffer![0u64, 2, 4].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced = patches.slice(150..2150, &mut ctx).unwrap().unwrap();

        assert_eq!(sliced.num_patches(), 4);
        assert_eq!(sliced.offset(), 150);

        assert_eq!(
            sliced.search_index(50, &mut ctx).unwrap(),
            SearchResult::Found(0)
        ); // 200 - 150 = 50
        assert_eq!(
            sliced.search_index(950, &mut ctx).unwrap(),
            SearchResult::Found(1)
        ); // 1100 - 150 = 950
        assert_eq!(
            sliced.search_index(1050, &mut ctx).unwrap(),
            SearchResult::Found(2)
        ); // 1200 - 150 = 1050
        assert_eq!(
            sliced.search_index(1950, &mut ctx).unwrap(),
            SearchResult::Found(3)
        ); // 2100 - 150 = 1950
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([20i32, 30, 40, 50]),
            &mut ctx
        );
    }

    #[test]
    fn test_chunk_offsets_boundary_searches() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![1023u64, 1024, 1025, 2047, 2048].into_array();
        let values = buffer![10i32, 20, 30, 40, 50].into_array();
        let chunk_offsets = buffer![0u64, 1, 4].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        assert_eq!(
            patches.search_index(1023, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            patches.search_index(1024, &mut ctx).unwrap(),
            SearchResult::Found(1)
        );
        assert_eq!(
            patches.search_index(1025, &mut ctx).unwrap(),
            SearchResult::Found(2)
        );
        assert_eq!(
            patches.search_index(2047, &mut ctx).unwrap(),
            SearchResult::Found(3)
        );
        assert_eq!(
            patches.search_index(2048, &mut ctx).unwrap(),
            SearchResult::Found(4)
        );

        assert_eq!(
            patches.search_index(1022, &mut ctx).unwrap(),
            SearchResult::NotFound(0)
        );
        assert_eq!(
            patches.search_index(2046, &mut ctx).unwrap(),
            SearchResult::NotFound(3)
        );
    }

    #[test]
    fn test_chunk_offsets_slice_edge_cases() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![0u64, 1, 1023, 1024, 2047, 2048].into_array();
        let values = buffer![10i32, 20, 30, 40, 50, 60].into_array();
        let chunk_offsets = buffer![0u64, 3, 5].into_array();
        let patches =
            Patches::new(3000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        // Slice at the very beginning
        let sliced = patches.slice(0..10, &mut ctx).unwrap().unwrap();
        assert_eq!(sliced.num_patches(), 2);
        assert_eq!(
            sliced.search_index(0, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_eq!(
            sliced.search_index(1, &mut ctx).unwrap(),
            SearchResult::Found(1)
        );

        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([10i32, 20]),
            &mut ctx
        );

        // Slice at the very end
        let sliced = patches.slice(2040..3000, &mut ctx).unwrap().unwrap();
        assert_eq!(sliced.num_patches(), 2); // patches at 2047 and 2048
        assert_eq!(
            sliced.search_index(7, &mut ctx).unwrap(),
            SearchResult::Found(0)
        ); // 2047 - 2040
        assert_eq!(
            sliced.search_index(8, &mut ctx).unwrap(),
            SearchResult::Found(1)
        ); // 2048 - 2040
        assert_arrays_eq!(
            sliced.values(),
            PrimitiveArray::from_iter([50i32, 60]),
            &mut ctx
        );
    }

    #[test]
    fn test_chunk_offsets_slice_nested() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![100u64, 200, 300, 400, 500, 600].into_array();
        let values = buffer![10i32, 20, 30, 40, 50, 60].into_array();
        let chunk_offsets = buffer![0u64].into_array();
        let patches =
            Patches::new(1000, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        let sliced1 = patches.slice(150..550, &mut ctx).unwrap().unwrap();
        assert_eq!(sliced1.num_patches(), 4); // 200, 300, 400, 500

        let sliced2 = sliced1.slice(100..250, &mut ctx).unwrap().unwrap();
        assert_eq!(sliced2.num_patches(), 1); // 300
        assert_eq!(sliced2.offset(), 250);

        assert_eq!(
            sliced2.search_index(50, &mut ctx).unwrap(),
            SearchResult::Found(0)
        ); // 300 - 250
        assert_eq!(
            sliced2.search_index(150, &mut ctx).unwrap(),
            SearchResult::NotFound(1)
        );
        assert_arrays_eq!(
            sliced1.values(),
            PrimitiveArray::from_iter([20i32, 30, 40, 50]),
            &mut ctx
        );
        assert_arrays_eq!(
            sliced2.values(),
            PrimitiveArray::from_iter([30i32]),
            &mut ctx
        );
    }

    #[test]
    fn test_nested_slice_with_dropped_first_chunk() {
        let mut ctx = SESSION.create_execution_ctx();
        // PATCH_CHUNK_SIZE = 1024, so the two patches land in different chunks.
        let indices = buffer![0u64, 1024].into_array();
        let values = buffer![1i32, 2].into_array();
        let chunk_offsets = buffer![0u64, 1].into_array();
        let patches =
            Patches::new(2048, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();

        // Drop chunk 0, then re-slice the result.
        let dropped_first = patches.slice(1024..2048, &mut ctx).unwrap().unwrap();
        let resliced = dropped_first.slice(0..1024, &mut ctx).unwrap().unwrap();
        assert_eq!(resliced.num_patches(), 1);
        assert_eq!(resliced.array_len(), 1024);
        assert_eq!(resliced.offset(), 1024);
        assert_eq!(
            resliced.search_index(0, &mut ctx).unwrap(),
            SearchResult::Found(0)
        );
        assert_arrays_eq!(
            resliced.values(),
            PrimitiveArray::from_iter([2i32]),
            &mut ctx
        );
    }

    #[test]
    fn test_index_larger_than_length() {
        let mut ctx = SESSION.create_execution_ctx();
        let chunk_offsets = buffer![0u64].into_array();
        let indices = buffer![1023u64].into_array();
        let values = buffer![42i32].into_array();
        let patches =
            Patches::new(1024, 0, indices, values, Some(chunk_offsets), &mut ctx).unwrap();
        assert_eq!(
            patches.search_index(2048, &mut ctx).unwrap(),
            SearchResult::NotFound(1)
        );
    }

    /// What a lookup into patches with corrupt chunk offsets does.
    #[derive(Clone, Copy, Debug)]
    enum CorruptOffsetLookup {
        SearchIndex,
        GetPatched,
        Take,
        Slice,
    }

    /// Chunk offsets that can come from a corrupt file but that no writer produces.
    #[rstest]
    #[case::later_offset_below_the_first(buffer![2u64, 0, 0])]
    #[case::empty(Buffer::<u64>::empty())]
    #[case::fewer_than_the_chunks(buffer![0u64])]
    fn corrupt_chunk_offsets_return_errors(
        #[case] chunk_offsets: Buffer<u64>,
        #[values(
            CorruptOffsetLookup::SearchIndex,
            CorruptOffsetLookup::GetPatched,
            CorruptOffsetLookup::Take,
            CorruptOffsetLookup::Slice
        )]
        lookup: CorruptOffsetLookup,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Ten patches for one taken index, so `take` searches by chunk rather than through a map.
        // SAFETY: Intentionally constructing corrupt chunk_offsets to verify lookup paths return
        // errors rather than panicking even when construction validation is bypassed.
        let patches = unsafe {
            Patches::new_unchecked(
                3000,
                0,
                buffer![5u64, 100, 1500, 1600, 1700, 1800, 1900, 2100, 2500, 2999].into_array(),
                buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10].into_array(),
                Some(chunk_offsets.into_array()),
                Some(0),
            )
        };
        // The lookups land in the third chunk, which corrupt offsets describe wrongly or not at all.
        let result = match lookup {
            CorruptOffsetLookup::SearchIndex => patches.search_index(2100, &mut ctx).map(|_| ()),
            CorruptOffsetLookup::GetPatched => patches.get_patched(2100, &mut ctx).map(|_| ()),
            CorruptOffsetLookup::Take => patches
                .take(&buffer![2100u64].into_array(), &mut ctx)
                .map(|_| ()),
            CorruptOffsetLookup::Slice => patches.slice(2000..3000, &mut ctx).map(|_| ()),
        };
        assert!(
            result.is_err(),
            "{lookup:?} should reject corrupt chunk offsets"
        );
        Ok(())
    }

    /// Builds piecewise indices, encoding uniform lengths or multipliers as constants.
    fn piecewise(starts: &[u64], lengths: &[u64], multipliers: &[u64]) -> ArrayRef {
        fn param(values: &[u64]) -> ArrayRef {
            match values.first() {
                Some(&first) if values.iter().all(|&v| v == first) => {
                    ConstantArray::new(first, values.len()).into_array()
                }
                _ => Buffer::copy_from(values).into_array(),
            }
        }
        let len =
            usize::try_from(lengths.iter().sum::<u64>()).vortex_expect("length fits in usize");
        PiecewiseSequenceArray::try_new(
            Buffer::copy_from(starts).into_array(),
            param(lengths),
            param(multipliers),
            len,
        )
        .vortex_expect("valid piecewise indices")
        .into_array()
    }

    fn assert_take_piecewise_matches_materialized(
        patches: &Patches,
        indices: &ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let materialized = indices.clone().execute::<PrimitiveArray>(&mut ctx)?;
        let expected = patches.take_search(materialized, false, &mut ctx)?;
        let actual = patches.take(indices, &mut ctx)?;

        match (actual, expected) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert_eq!(actual.array_len(), expected.array_len());
                assert_arrays_eq!(actual.indices(), expected.indices(), &mut ctx);
                assert_arrays_eq!(actual.values(), expected.values(), &mut ctx);
            }
            (actual, expected) => panic!(
                "expected {} patches, got {}",
                expected.map_or(0, |p| p.num_patches()),
                actual.map_or(0, |p| p.num_patches())
            ),
        }
        Ok(())
    }

    #[rstest]
    #[case::contiguous(vec![0, 10, 30], vec![5, 8, 10], vec![1, 1, 1])]
    #[case::adjacent_runs(vec![4, 8], vec![4, 4], vec![1, 1])]
    #[case::repeated_runs(vec![2, 2], vec![6, 6], vec![1, 1])]
    #[case::descending(vec![30, 10, 0], vec![5, 8, 10], vec![1, 1, 1])]
    #[case::constant(vec![4, 5, 9], vec![3, 2, 1], vec![0, 0, 0])]
    #[case::strided(vec![0, 1], vec![20, 13], vec![2, 3])]
    #[case::sparse_stride(vec![4], vec![3], vec![13])]
    #[case::empty_pieces(vec![0, 9, 39], vec![0, 3, 1], vec![1, 1, 1])]
    #[case::no_matches(vec![0, 21], vec![2, 2], vec![1, 1])]
    #[case::out_of_bounds(vec![10, 40], vec![2, 5], vec![1, 1])]
    #[case::out_of_order_varied(vec![30, 0, 10], vec![5, 8, 2], vec![1, 1, 1])]
    // More pieces than patches, so the merge mostly gallops over the pieces.
    #[case::many_unit_pieces((0..42).step_by(2).collect(), vec![1; 21], vec![1; 21])]
    #[case::many_varied_pieces(
        (0..40).step_by(2).collect(),
        (0..20).map(|i| i % 3).collect(),
        vec![1; 20]
    )]
    #[case::many_overlapping_pieces((0..40).step_by(2).collect(), vec![3; 20], vec![1; 20])]
    #[case::many_descending_pieces((0..40).rev().step_by(2).collect(), vec![1; 20], vec![1; 20])]
    fn take_piecewise_matches_materialized(
        #[case] starts: Vec<u64>,
        #[case] lengths: Vec<u64>,
        #[case] multipliers: Vec<u64>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Slicing gives the patches a non-zero offset.
        let patches = Patches::new(
            45,
            0,
            buffer![3u16, 4, 6, 9, 10, 11, 12, 13, 17, 30, 33, 41, 42, 44].into_array(),
            buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14].into_array(),
            None,
            &mut ctx,
        )?
        .slice(2..44, &mut ctx)?
        .vortex_expect("sliced patches are non-empty");

        assert_take_piecewise_matches_materialized(
            &patches,
            &piecewise(&starts, &lengths, &multipliers),
        )
    }

    #[test]
    fn take_piecewise_long_runs_of_dense_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let patches = Patches::new(
            200,
            0,
            Buffer::from_iter(0u32..200).into_array(),
            Buffer::from_iter(0i64..200).into_array(),
            None,
            &mut ctx,
        )?;
        assert_take_piecewise_matches_materialized(
            &patches,
            &piecewise(&[5, 50, 120], &[30, 40, 20], &[1, 1, 1]),
        )
    }

    #[test]
    fn test_new_rejects_first_index_below_offset() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let err = Patches::new(
            10,
            5,
            buffer![2u32, 10].into_array(),
            buffer![1i32, 2].into_array(),
            None,
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Patch minimum index 2 is less than offset 5"),
            "unexpected error: {err}"
        );

        let err = Patches::new(
            10,
            5,
            buffer![2u32].into_array(),
            buffer![1i32].into_array(),
            None,
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Patch minimum index 2 is less than offset 5"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn test_new_rejects_corrupt_chunk_offsets() {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![5u64, 1500, 2500].into_array();
        let values = buffer![1i32, 2, 3].into_array();

        // Non-monotonic chunk_offsets with forged Stat::IsSorted = true.
        let non_monotonic = buffer![0u64, 2, 1].into_array();
        non_monotonic
            .statistics()
            .set(Stat::IsSorted, Precision::exact(true));
        let err = Patches::new(
            3000,
            0,
            indices.clone(),
            values.clone(),
            Some(non_monotonic),
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Patch chunk offsets must be monotonically non-decreasing"),
            "unexpected error: {err}"
        );

        // Out-of-bounds chunk_offsets (> indices.len()) with forged Stat::Max = 2.
        let out_of_bounds = buffer![0u64, 2, 4].into_array();
        out_of_bounds
            .statistics()
            .set(Stat::Max, Precision::exact(2u64));
        let err = Patches::new(
            3000,
            0,
            indices.clone(),
            values.clone(),
            Some(out_of_bounds),
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("exceed patch indices length"),
            "unexpected error: {err}"
        );

        // Signed/negative chunk_offsets.
        let err = Patches::new(
            3000,
            0,
            indices.clone(),
            values.clone(),
            Some(buffer![-1i32, 0, 1].into_array()),
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Patch chunk offsets must be non-nullable unsigned integers"),
            "unexpected error: {err}"
        );

        // Empty chunk_offsets.
        let err = Patches::new(
            3000,
            0,
            indices,
            values,
            Some(Buffer::<u64>::empty().into_array()),
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Patch chunk offsets must not be empty"),
            "unexpected error: {err}"
        );
    }
}
