// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use pco::ChunkConfig;
use pco::PagingSpec;
use pco::data_types::Number;
use pco::data_types::NumberType;
use pco::errors::PcoError;
use pco::match_number_enum;
use pco::wrapped::ChunkDecompressor;
use pco::wrapped::FileCompressor;
use pco::wrapped::FileDecompressor;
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
use vortex_array::ProbeState;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::block::BlockSource;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::dtype::half;
use vortex_array::require_validity;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::registry::CachedId;

use crate::PcoChunkInfo;
use crate::PcoMetadata;
use crate::PcoPageInfo;

mod plugin;

// Overall approach here:
// Chunk the array into Pco chunks (currently using the default recommended size
// for good compression), and into finer-grained Pco pages. As we go, write each
// ChunkMeta as a buffer, followed by each of that chunk's pages as a buffer. We
// store metadata for each of these "components" (chunk or page). At
// decompression time, we figure out which components we need to read and only
// process those. We only compress and decompress valid values.

// Visually, during decompression, we have an interval of pages we're
// decompressing and a tighter interval of the slice we actually care about.
// |=============values (all valid elements)==============|
// |<-n_skipped_values->|----decompressed_values------|
//                          |----slice_values----|
//                          ^                    ^
// |<---slice_value_start-->|<--slice_n_values-->|
// We then insert these values to the correct position using a primitive array
// constructor.

const VALUES_PER_CHUNK: usize = pco::DEFAULT_MAX_PAGE_N;

/// A [`Pco`]-encoded Vortex array.
pub type PcoArray = Array<Pco>;

impl ArrayHash for PcoData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.unsliced_n_rows.hash(state);
        self.slice_start.hash(state);
        self.slice_stop.hash(state);
        // Hash chunk_metas and pages using pointer-based hashing
        for chunk_meta in &self.chunk_metas {
            chunk_meta.array_hash(state, accuracy);
        }
        for page in &self.pages {
            page.array_hash(state, accuracy);
        }
    }
}

impl ArrayEq for PcoData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        if self.unsliced_n_rows != other.unsliced_n_rows
            || self.slice_start != other.slice_start
            || self.slice_stop != other.slice_stop
            || self.chunk_metas.len() != other.chunk_metas.len()
            || self.pages.len() != other.pages.len()
        {
            return false;
        }
        for (a, b) in self.chunk_metas.iter().zip(&other.chunk_metas) {
            if !a.array_eq(b, accuracy) {
                return false;
            }
        }
        for (a, b) in self.pages.iter().zip(&other.pages) {
            if !a.array_eq(b, accuracy) {
                return false;
            }
        }
        true
    }
}

impl VTable for Pco {
    type TypedArrayData = PcoData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.pco");
        *ID
    }

    fn validate(
        &self,
        data: &PcoData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let validity = child_to_validity(
            PcoSlotsView::from_slots(slots).validity_child,
            dtype.nullability(),
        );
        data.validate(dtype, len, &validity)
    }

    fn nbuffers(array: ArrayView<'_, Self>) -> usize {
        array.chunk_metas.len() + array.pages.len()
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        if idx < array.chunk_metas.len() {
            BufferHandle::new_host(array.chunk_metas[idx].clone())
        } else {
            let page_idx = idx - array.chunk_metas.len();
            BufferHandle::new_host(array.pages[page_idx].clone())
        }
    }

    fn buffer_name(array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        if idx < array.chunk_metas.len() {
            Some(format!("chunk_meta_{idx}"))
        } else {
            Some(format!("page_{}", idx - array.chunk_metas.len()))
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        let mut data = array.data().clone();
        let chunk_metas_len = data.metadata.chunks.len();
        vortex_ensure!(buffers.len() >= chunk_metas_len);
        data.chunk_metas = buffers[..chunk_metas_len]
            .iter()
            .map(|buffer| buffer.clone().try_to_host_sync())
            .collect::<VortexResult<Vec<_>>>()?;
        data.pages = buffers[chunk_metas_len..]
            .iter()
            .map(|buffer| buffer.clone().try_to_host_sync())
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        PcoSlots::NAMES[idx].to_string()
    }

    fn block_source(
        array: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        crate::block::pco_source(array, ctx)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(array, PcoSlots::VALIDITY_CHILD);

        let unsliced_validity = array.unsliced_validity();
        Ok(ExecutionResult::done(
            array
                .data()
                .decompress(&unsliced_validity, ctx)?
                .into_array(),
        ))
    }
}

pub(crate) fn number_type_from_dtype(dtype: &DType) -> NumberType {
    number_type_from_ptype(dtype.as_ptype())
}

pub(crate) fn number_type_from_ptype(ptype: PType) -> NumberType {
    try_number_type_from_ptype(ptype).vortex_expect("PType not supported by Pco")
}

fn try_number_type_from_ptype(ptype: PType) -> VortexResult<NumberType> {
    Ok(match ptype {
        PType::F16 => NumberType::F16,
        PType::F32 => NumberType::F32,
        PType::F64 => NumberType::F64,
        PType::I16 => NumberType::I16,
        PType::I32 => NumberType::I32,
        PType::I64 => NumberType::I64,
        PType::U16 => NumberType::U16,
        PType::U32 => NumberType::U32,
        PType::U64 => NumberType::U64,
        PType::U8 | PType::I8 => vortex_bail!("PType not supported by Pco: {ptype}"),
    })
}

fn collect_valid(
    parray: ArrayView<'_, Primitive>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let mask = parray
        .array()
        .validity()?
        .execute_mask(parray.array().len(), ctx)?;
    let result = parray
        .array()
        .filter(mask)?
        .execute::<PrimitiveArray>(ctx)?;
    Ok(result)
}

pub(crate) fn vortex_err_from_pco(err: PcoError) -> VortexError {
    use pco::errors::ErrorKind::*;
    match err.kind {
        Io(io_kind) => VortexError::from(std::io::Error::new(io_kind, err.message)),
        InvalidArgument => vortex_err!("{}", err.message),
        kind @ (Corruption | InsufficientData) => {
            vortex_err!("Pco {:?} error: {}", kind, err.message)
        }
        other => vortex_err!("Pco {:?} error: {}", other, err.message),
    }
}

#[derive(Clone, Debug)]
/// Pco array encoding marker.
pub struct Pco;

impl Pco {
    /// Constructs a Pco array after validating its data and validity invariants.
    pub fn try_new(dtype: DType, data: PcoData, validity: Validity) -> VortexResult<PcoArray> {
        let len = data.len();
        data.validate(&dtype, len, &validity)?;
        // SAFETY: `validate` checked the dtype, length, validity, metadata, and buffer invariants.
        Ok(unsafe { Self::new_unchecked(dtype, data, validity) })
    }

    /// Constructs a Pco array without validating its data and validity invariants.
    ///
    /// # Safety
    ///
    /// The caller must ensure that [`PcoData::validate`] would succeed for `dtype`, `data.len()`,
    /// and `validity`.
    pub unsafe fn new_unchecked(dtype: DType, data: PcoData, validity: Validity) -> PcoArray {
        let len = data.len();
        let slots = PcoSlots {
            validity_child: validity_to_child(&validity, data.unsliced_n_rows()),
        }
        .into_slots();
        unsafe { Array::from_parts_unchecked(ArrayParts::new(Pco, dtype, len, data, slots)) }
    }

    /// Compress a primitive array using pcodec.
    pub fn from_primitive(
        parray: ArrayView<'_, Primitive>,
        level: usize,
        values_per_page: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PcoArray> {
        let dtype = parray.dtype().clone();
        let validity = parray.validity()?;
        let data = PcoData::from_primitive(parray, level, values_per_page, ctx)?;
        Self::try_new(dtype, data, validity)
    }
}

#[array_slots(Pco)]
pub struct PcoSlots {
    /// The validity bitmap indicating which elements are non-null.
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// Additional typed accessors for Pco arrays.
pub trait PcoArrayExt: TypedArrayRef<Pco> {
    /// Reconstruct the unsliced [`Validity`] from the validity slot.
    fn unsliced_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}
impl<T: TypedArrayRef<Pco>> PcoArrayExt for T {}

#[derive(Clone, Debug)]
/// Encoding-specific data for a [`PcoArray`].
pub struct PcoData {
    pub(crate) chunk_metas: Vec<ByteBuffer>,
    pub(crate) pages: Vec<ByteBuffer>,
    pub(crate) metadata: PcoMetadata,
    ptype: PType,
    unsliced_n_rows: usize,
    slice_start: usize,
    slice_stop: usize,
}

impl Display for PcoData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ptype: {}, nrows: {}, slice: {}..{}",
            self.ptype, self.unsliced_n_rows, self.slice_start, self.slice_stop
        )
    }
}

impl PcoData {
    /// Validate dtype, validity, slice, and Pco component invariants.
    pub fn validate(&self, dtype: &DType, len: usize, validity: &Validity) -> VortexResult<()> {
        try_number_type_from_ptype(self.ptype)?;
        vortex_ensure_eq!(PType::try_from(dtype)?, self.ptype);
        vortex_ensure_eq!(dtype.nullability(), validity.nullability());
        vortex_ensure!(
            self.slice_start <= self.slice_stop && self.slice_stop <= self.unsliced_n_rows,
            "invalid slice range {}..{} for {} rows",
            self.slice_start,
            self.slice_stop,
            self.unsliced_n_rows
        );
        vortex_ensure_eq!(self.slice_stop - self.slice_start, len);
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(validity_len, self.unsliced_n_rows);
        }
        vortex_ensure_eq!(self.chunk_metas.len(), self.metadata.chunks.len());
        vortex_ensure_eq!(
            self.pages.len(),
            self.metadata
                .chunks
                .iter()
                .map(|chunk| chunk.pages.len())
                .sum::<usize>(),
            "page count does not match metadata"
        );

        let mut n_values = 0usize;
        for (chunk_idx, chunk) in self.metadata.chunks.iter().enumerate() {
            let mut chunk_n_values = 0usize;
            for page in &chunk.pages {
                let page_n_values = page.n_values as usize;
                vortex_ensure!(
                    page_n_values != 0,
                    "Pco chunk {chunk_idx} contains an empty page"
                );
                chunk_n_values = chunk_n_values.checked_add(page_n_values).ok_or_else(|| {
                    vortex_err!("Pco chunk {chunk_idx} value count overflows usize")
                })?;
            }
            vortex_ensure!(
                chunk_n_values <= VALUES_PER_CHUNK,
                "Pco chunk {chunk_idx} contains {chunk_n_values} values, exceeding the maximum of {VALUES_PER_CHUNK}"
            );
            n_values = n_values
                .checked_add(chunk_n_values)
                .ok_or_else(|| vortex_err!("Pco value count overflows usize"))?;
        }
        vortex_ensure!(
            n_values <= self.unsliced_n_rows,
            "Pco contains {n_values} values for only {} rows",
            self.unsliced_n_rows
        );
        if validity.definitely_no_nulls() {
            vortex_ensure_eq!(
                n_values,
                self.unsliced_n_rows,
                "Pco value count must match the row count of a non-null array"
            );
        } else if validity.definitely_all_null() {
            vortex_ensure_eq!(n_values, 0, "Pco contains values for an all-null array");
        }
        Ok(())
    }

    /// Constructs unsliced Pco data without validating its metadata and buffers.
    ///
    /// # Safety
    ///
    /// The returned data must pass [`Self::validate`] before it is decompressed or published as
    /// part of an array.
    pub unsafe fn new_unchecked(
        chunk_metas: Vec<ByteBuffer>,
        pages: Vec<ByteBuffer>,
        ptype: PType,
        metadata: PcoMetadata,
        len: usize,
    ) -> Self {
        Self {
            chunk_metas,
            pages,
            metadata,
            ptype,
            unsliced_n_rows: len,
            slice_start: 0,
            slice_stop: len,
        }
    }

    /// Compress a primitive array into Pco data.
    pub fn from_primitive(
        parray: ArrayView<'_, Primitive>,
        level: usize,
        values_per_page: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        Self::from_primitive_with_values_per_chunk(
            parray,
            level,
            VALUES_PER_CHUNK,
            values_per_page,
            ctx,
        )
    }

    pub(crate) fn from_primitive_with_values_per_chunk(
        parray: ArrayView<'_, Primitive>,
        level: usize,
        values_per_chunk: usize,
        values_per_page: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let number_type = number_type_from_dtype(parray.dtype());
        let values_per_page = if values_per_page == 0 {
            values_per_chunk
        } else {
            values_per_page
        };

        // perhaps one day we can make this more configurable
        let chunk_config = ChunkConfig::default()
            .with_compression_level(level)
            .with_paging_spec(PagingSpec::EqualPagesUpTo(values_per_page));

        let values = collect_valid(parray, ctx)?;
        let n_values = values.len();

        let fc = FileCompressor::default();
        let mut header = vec![];
        fc.write_header(&mut header).map_err(vortex_err_from_pco)?;

        let mut chunk_meta_buffers = vec![]; // the Pco component
        let mut chunk_infos = vec![]; // the Vortex metadata
        let mut page_buffers = vec![];
        for chunk_start in (0..n_values).step_by(values_per_chunk) {
            let chunk_end = cmp::min(n_values, chunk_start + values_per_chunk);
            let mut cc = match_number_enum!(
                number_type,
                NumberType<T> => {
                    let values = values.to_buffer::<T>();
                    let chunk = &values.as_slice()[chunk_start..chunk_end];
                    fc
                        .chunk_compressor(chunk, &chunk_config)
                        .map_err(vortex_err_from_pco)?
                }
            );

            let mut chunk_meta_buffer = Vec::with_capacity(cc.meta_size_hint());
            cc.write_meta(&mut chunk_meta_buffer)
                .map_err(vortex_err_from_pco)?;
            chunk_meta_buffers.push(ByteBuffer::from(chunk_meta_buffer));

            let mut page_infos = vec![];
            for (page_idx, page_n_values) in cc.n_per_page().into_iter().enumerate() {
                let mut page = Vec::with_capacity(cc.page_size_hint(page_idx));
                cc.write_page(page_idx, &mut page)
                    .map_err(vortex_err_from_pco)?;
                page_buffers.push(ByteBuffer::from(page));
                page_infos.push(PcoPageInfo {
                    n_values: u32::try_from(page_n_values)?,
                });
            }
            chunk_infos.push(PcoChunkInfo { pages: page_infos })
        }

        let metadata = PcoMetadata {
            header,
            chunks: chunk_infos,
        };
        // SAFETY: The compressor produced matching chunk metadata and pages from `parray`, with
        // the same ptype, logical length, and valid-value count.
        Ok(unsafe {
            PcoData::new_unchecked(
                chunk_meta_buffers,
                page_buffers,
                parray.dtype().as_ptype(),
                metadata,
                parray.len(),
            )
        })
    }

    /// Downcast and compress an array into Pco data.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is not a primitive array or compression fails.
    pub fn from_array(
        array: ArrayRef,
        level: usize,
        nums_per_page: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let parray = array.try_downcast::<Primitive>().map_err(|a| {
            vortex_err!(
                "Pco can only encode primitive arrays, got {}",
                a.encoding_id()
            )
        })?;
        Self::from_primitive(parray.as_view(), level, nums_per_page, ctx)
    }

    /// Decompress this Pco data into a primitive array.
    pub(crate) fn decompress(
        &self,
        unsliced_validity: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PrimitiveArray> {
        // To start, we figure out which chunks and pages we need to decompress, and with
        // what value offset into the first such page.
        let number_type = number_type_from_ptype(self.ptype);
        let values_byte_buffer = match_number_enum!(
            number_type,
            NumberType<T> => {
              self.decompress_values_typed::<T>(unsliced_validity, ctx)?
            }
        );

        Ok(PrimitiveArray::from_values_byte_buffer(
            values_byte_buffer,
            self.ptype,
            unsliced_validity.slice(self.slice_start..self.slice_stop)?,
            self.slice_stop - self.slice_start,
            ctx,
        ))
    }

    fn decompress_values_typed<T: Number>(
        &self,
        unsliced_validity: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ByteBuffer> {
        // To start, we figure out what range of values we need to decompress.
        let slice_value_indices = unsliced_validity
            .execute_mask(self.unsliced_n_rows, ctx)?
            .valid_counts_for_indices(&[self.slice_start, self.slice_stop]);
        let slice_value_start = slice_value_indices[0];
        let slice_value_stop = slice_value_indices[1];
        let slice_n_values = slice_value_stop - slice_value_start;

        // Then we decompress those pages into a buffer. Note that these values
        // may exceed the bounds of the slice, so we need to slice later.
        let (fd, _) =
            FileDecompressor::new(self.metadata.header.as_slice()).map_err(vortex_err_from_pco)?;
        let mut decompressed_values =
            BufferMut::<T>::with_capacity(slice_n_values.min(VALUES_PER_CHUNK));
        // Validation bounds every page-count prefix and selected-page subtotal by
        // `unsliced_n_rows`, so the arithmetic below cannot overflow.
        let mut page_idx = 0;
        let mut page_value_start = 0usize;
        let mut n_skipped_values = 0;
        for (chunk_info, chunk_meta) in self.metadata.chunks.iter().zip(&self.chunk_metas) {
            // lazily initialize chunk decompressor
            let mut chunk_decompressor: Option<ChunkDecompressor<T>> = None;
            for page_info in &chunk_info.pages {
                let page_n_values = page_info.n_values as usize;
                let page_value_stop = page_value_start + page_n_values;

                if page_value_start >= slice_value_stop {
                    break;
                }

                if page_value_stop > slice_value_start {
                    // we need this page
                    let old_len = decompressed_values.len();
                    let new_len = old_len + page_n_values;
                    decompressed_values.reserve(page_n_values);
                    let page: &[u8] = self
                        .pages
                        .get(page_idx)
                        .ok_or_else(|| vortex_err!("Missing Pco page {page_idx}"))?
                        .as_ref();

                    let mut cd = match chunk_decompressor.take() {
                        Some(d) => d,
                        None => {
                            let (new_cd, _) = fd
                                .chunk_decompressor(chunk_meta.as_ref())
                                .map_err(vortex_err_from_pco)?;
                            new_cd
                        }
                    };

                    let mut pd = cd
                        .page_decompressor(page, page_n_values)
                        .map_err(vortex_err_from_pco)?;
                    let progress = pd
                        .read_uninit(&mut decompressed_values.spare_capacity_mut()[..page_n_values])
                        .map_err(vortex_err_from_pco)?;
                    vortex_ensure_eq!(progress.n_processed, page_n_values);
                    // SAFETY: `read_uninit` initialized all `page_n_values` spare elements,
                    // as confirmed by the processed count above.
                    unsafe {
                        decompressed_values.set_len(new_len);
                    }

                    chunk_decompressor = Some(cd);
                } else {
                    n_skipped_values += page_n_values;
                }

                page_value_start = page_value_stop;
                page_idx += 1;
            }
        }

        // Slice only the values requested.
        // Skipped pages end before `slice_value_start`, and the resulting stop is at most
        // `slice_value_stop`, which is bounded by `unsliced_n_rows`.
        let value_offset = slice_value_start - n_skipped_values;
        let value_stop = value_offset + slice_n_values;
        vortex_ensure!(
            value_stop <= decompressed_values.len(),
            "Pco contains {} decompressed values, but the requested range ends at {value_stop}",
            decompressed_values.len()
        );
        Ok(decompressed_values
            .freeze()
            .slice(value_offset..value_stop)
            .detach_if_oversized()
            .into_byte_buffer())
    }

    pub(crate) fn _slice(&self, start: usize, stop: usize) -> Self {
        PcoData {
            slice_start: self.slice_start + start,
            slice_stop: self.slice_start + stop,
            ..self.clone()
        }
    }

    /// Returns the number of elements in the array.
    pub fn len(&self) -> usize {
        self.slice_stop - self.slice_start
    }

    /// Returns `true` if the array contains no elements.
    pub fn is_empty(&self) -> bool {
        self.slice_stop == self.slice_start
    }

    /// Returns the total byte size of all Pco chunk metadata buffers.
    #[inline]
    pub fn chunk_metas_nbytes(&self) -> u64 {
        self.chunk_metas.iter().map(|meta| meta.len() as u64).sum()
    }

    pub(crate) fn slice_start(&self) -> usize {
        self.slice_start
    }

    pub(crate) fn slice_stop(&self) -> usize {
        self.slice_stop
    }

    pub(crate) fn unsliced_n_rows(&self) -> usize {
        self.unsliced_n_rows
    }
}

impl ValidityVTable<Pco> for Pco {
    fn validity(array: ArrayView<'_, Pco>) -> VortexResult<Validity> {
        array
            .unsliced_validity()
            .slice(array.slice_start()..array.slice_stop())
    }
}

impl OperationsVTable<Pco> for Pco {
    type ProbeState = crate::probe::PcoProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, Pco>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        crate::probe::scalar_at(array, index, state.retained(), ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, Pco>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        crate::probe::scalar_at(array, index, None, ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Alignment;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::VALUES_PER_CHUNK;
    use crate::Pco;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_slice_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a nullable array with some nulls
        let values = PrimitiveArray::new(
            buffer![10u32, 20, 30, 40, 50, 60],
            Validity::from_iter([false, true, true, true, true, false]),
        );
        let pco = Pco::from_primitive(values.as_view(), 0, 128, &mut ctx).unwrap();
        assert_arrays_eq!(
            pco,
            PrimitiveArray::from_option_iter([
                None,
                Some(20u32),
                Some(30),
                Some(40),
                Some(50),
                None
            ]),
            &mut ctx
        );

        // Slice to get only the non-null values in the middle
        let sliced = pco.slice(1..5).unwrap();
        let expected =
            PrimitiveArray::from_option_iter([Some(20u32), Some(30), Some(40), Some(50)])
                .into_array();
        assert_arrays_eq!(sliced, expected, &mut ctx);
    }

    #[test]
    fn test_decompress_bounds_initial_allocation() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter([42u32]);
        let pco = Pco::from_primitive(values.as_view(), 0, 128, &mut ctx)?;
        let mut data = pco.data().clone();

        // Simulate a corrupt logical length whose validity claims far more values than the
        // encoded pages contain. This must not be used directly as an allocation size.
        data.unsliced_n_rows = usize::MAX;
        data.slice_stop = usize::MAX;

        let result = data.decompress_values_typed::<u32>(&Validity::NonNullable, &mut ctx);
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn test_validate_rejects_oversized_chunk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter([42u32]);
        let pco = Pco::from_primitive(values.as_view(), 0, 128, &mut ctx)?;
        let mut data = pco.data().clone();
        data.metadata.chunks[0].pages[0].n_values = u32::try_from(VALUES_PER_CHUNK + 1)?;

        assert!(
            data.validate(pco.dtype(), pco.len(), &Validity::NonNullable)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_all_null_slice_keeps_all_invalid_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::new(Buffer::<u32>::zeroed(1024), Validity::AllInvalid);
        let pco = Pco::from_primitive(values.as_view(), 0, 128, &mut ctx)?;
        let decoded = pco.slice(10..20)?.execute::<PrimitiveArray>(&mut ctx)?;
        assert!(matches!(decoded.validity()?, Validity::AllInvalid));
        Ok(())
    }

    fn assert_err_contains(result: VortexResult<()>, expected: &str) {
        let err = result.expect_err("expected validation failure").to_string();
        assert!(
            err.contains(expected),
            "expected error containing {expected:?}, got {err:?}"
        );
    }

    #[test]
    fn test_validate_corruption_guards() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter([10u32, 20, 30, 40]);
        let pco = Pco::from_primitive(values.as_view(), 0, 2, &mut ctx)?;
        let base = pco.data().clone();
        let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
        let nullable_dtype = DType::Primitive(PType::U32, Nullability::Nullable);
        let len = pco.len();

        // Wrong ptype.
        assert_err_contains(
            base.validate(
                &DType::Primitive(PType::I32, Nullability::NonNullable),
                len,
                &Validity::NonNullable,
            ),
            "PType::try_from(dtype)? == self.ptype",
        );

        // Wrong nullability.
        assert_err_contains(
            base.validate(&nullable_dtype, len, &Validity::NonNullable),
            "dtype.nullability() == validity.nullability()",
        );

        // Invalid slice range: slice_start > slice_stop.
        let mut bad = base.clone();
        bad.slice_start = 3;
        bad.slice_stop = 2;
        assert_err_contains(
            bad.validate(&dtype, 0, &Validity::NonNullable),
            "invalid slice range 3..2 for 4 rows",
        );

        // Invalid slice range: slice_stop > unsliced_n_rows.
        let mut bad = base.clone();
        bad.slice_stop = bad.unsliced_n_rows + 1;
        assert_err_contains(
            bad.validate(
                &dtype,
                bad.slice_stop - bad.slice_start,
                &Validity::NonNullable,
            ),
            "invalid slice range 0..5 for 4 rows",
        );

        // Length mismatch against slice span.
        assert_err_contains(
            base.validate(&dtype, len - 1, &Validity::NonNullable),
            "self.slice_stop - self.slice_start == len",
        );

        // Validity length mismatch.
        let short_validity = Validity::Array(BoolArray::from_iter([true, false]).into_array());
        assert_err_contains(
            base.validate(&nullable_dtype, len, &short_validity),
            "validity_len == self.unsliced_n_rows",
        );

        // chunk_metas count != metadata.chunks count.
        let mut bad = base.clone();
        bad.chunk_metas.pop();
        assert_err_contains(
            bad.validate(&dtype, len, &Validity::NonNullable),
            "self.chunk_metas.len() == self.metadata.chunks.len()",
        );

        // pages count != total pages in metadata.
        let mut bad = base.clone();
        bad.pages.pop();
        assert_err_contains(
            bad.validate(&dtype, len, &Validity::NonNullable),
            "page count does not match metadata",
        );

        // Empty page (n_values == 0).
        let mut bad = base.clone();
        bad.metadata.chunks[0].pages[0].n_values = 0;
        assert_err_contains(
            bad.validate(&dtype, len, &Validity::NonNullable),
            "contains an empty page",
        );

        // Total n_values > unsliced_n_rows.
        let mut bad = base.clone();
        bad.metadata.chunks[0].pages[0].n_values = u32::try_from(len + 1)?;
        assert_err_contains(
            bad.validate(&dtype, len, &Validity::NonNullable),
            "values for only 4 rows",
        );

        // Non-null validity requires n_values == unsliced_n_rows.
        let mut bad = base.clone();
        bad.metadata.chunks[0].pages[0].n_values -= 1;
        assert_err_contains(
            bad.validate(&dtype, len, &Validity::NonNullable),
            "Pco value count must match the row count of a non-null array",
        );

        // All-invalid validity requires n_values == 0.
        assert_err_contains(
            base.validate(&nullable_dtype, len, &Validity::AllInvalid),
            "Pco contains values for an all-null array",
        );

        Ok(())
    }

    #[test]
    fn test_sliced_decompress_releases_page_buffer() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter(0..4096_i64);
        let pco = Pco::from_primitive(values.as_view(), 0, values.len(), &mut ctx)?;
        let rows = 1000..1005;
        let decoded = pco
            .into_array()
            .slice(rows.clone())?
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert_arrays_eq!(decoded, values.into_array().slice(rows.clone())?, &mut ctx);
        assert!(
            decoded.buffer_handle().as_host().backing_capacity()
                <= rows.len() * size_of::<i64>() + Alignment::DEFAULT_ALIGNMENT.as_usize()
        );
        Ok(())
    }
}
