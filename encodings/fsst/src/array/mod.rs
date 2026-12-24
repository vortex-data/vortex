// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hasher;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::OnceLock;

use fsst::Compressor;
use fsst::Decompressor;
use fsst::Symbol;
use num_traits::AsPrimitive;
use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBin;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::varbin::VarBinArraySlotsExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::OffsetBuilderPType;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_varbin_builder;
use vortex_array::require_child;
use vortex_array::require_validity;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::ArrayChildren;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::canonical::FSST_DECODE_SLACK;
use crate::canonical::FsstDecodePlan;
use crate::canonical::canonicalize_fsst;
use crate::canonical::fsst_decode_bytes;
use crate::canonical::validate_utf8_rows;

mod plugin;

/// A [`FSST`]-encoded Vortex array.
pub type FSSTArray = Array<FSST>;

#[derive(Clone, prost::Message)]
pub struct FSSTMetadata {
    #[prost(enumeration = "PType", tag = "1")]
    uncompressed_lengths_ptype: i32,

    #[prost(enumeration = "PType", tag = "2")]
    codes_offsets_ptype: i32,
}

impl FSSTMetadata {
    pub fn get_uncompressed_lengths_ptype(&self) -> VortexResult<PType> {
        PType::try_from(self.uncompressed_lengths_ptype)
            .map_err(|_| vortex_err!("Invalid PType {}", self.uncompressed_lengths_ptype))
    }
}

/// The number of entries in a fully-populated FSST symbol table.
///
/// Code 255 is reserved as the escape code, leaving 255 usable codes. [`Decompressor`] borrows
/// the symbol table as fixed-size arrays of exactly this length, so Vortex pads the symbols and
/// symbol lengths buffers out to it on construction.
pub const FSST_SYMBOL_TABLE_LEN: usize = 255;

fn read_symbol_table(
    symbols: &BufferHandle,
    lengths: &BufferHandle,
) -> VortexResult<(Buffer<Symbol>, Buffer<u8>)> {
    // Check declared alignment on the wire (matching `Primitive` and `VarBinView`), not just
    // pointer alignment.
    let required = Alignment::of::<Symbol>();
    vortex_ensure!(
        symbols.is_aligned_to(required),
        "FSST symbols buffer must be aligned to {required}, got {}",
        symbols.alignment(),
    );
    vortex_ensure!(
        symbols.len().is_multiple_of(size_of::<Symbol>()),
        "FSST symbols buffer length {} must be a multiple of {}",
        symbols.len(),
        size_of::<Symbol>(),
    );
    // An empty table encodes every byte as an escape. Even a zero-byte device copy can wait
    // for the stream, so use the buffer lengths rather than issuing two readbacks.
    if symbols.is_empty() && lengths.is_empty() {
        return Ok((Buffer::empty(), Buffer::empty()));
    }
    Ok((
        Buffer::from_byte_buffer(symbols.try_to_host_sync()?),
        Buffer::from_byte_buffer(lengths.try_to_host_sync()?),
    ))
}

impl ArrayHash for FSSTData {
    fn array_hash<H: Hasher>(&self, state: &mut H, precision: EqMode) {
        self.padded_symbols().array_hash(state, precision);
        self.padded_symbol_lengths().array_hash(state, precision);
        self.codes_bytes.as_host().array_hash(state, precision);
    }
}

impl ArrayEq for FSSTData {
    fn array_eq(&self, other: &Self, precision: EqMode) -> bool {
        self.padded_symbols()
            .array_eq(other.padded_symbols(), precision)
            && self
                .padded_symbol_lengths()
                .array_eq(other.padded_symbol_lengths(), precision)
            && self
                .codes_bytes
                .as_host()
                .array_eq(other.codes_bytes.as_host(), precision)
    }
}

impl VTable for FSST {
    type TypedArrayData = FSSTData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.fsst");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        data.validate(dtype, len, slots)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        3
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => BufferHandle::new_host(
                array
                    .padded_symbols()
                    .slice(0..array.n_symbols())
                    .into_byte_buffer(),
            ),
            1 => BufferHandle::new_host(
                array
                    .padded_symbol_lengths()
                    .slice(0..array.n_symbols())
                    .into_byte_buffer(),
            ),
            2 => array.codes_bytes_handle().clone(),
            _ => vortex_panic!("FSSTArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("symbols".to_string()),
            1 => Some("symbol_lengths".to_string()),
            2 => Some("compressed_codes".to_string()),
            _ => vortex_panic!("FSSTArray buffer_name index {idx} out of bounds"),
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure_eq!(buffers.len(), 3);
        let (symbols, symbol_lengths) = read_symbol_table(&buffers[0], &buffers[1])?;
        let data = FSSTData::try_new(symbols, symbol_lengths, buffers[2].clone(), array.len())?;
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        FSSTSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(
            array,
            array.uncompressed_lengths(),
            FSSTSlots::UNCOMPRESSED_LENGTHS => Primitive
        );
        let array = require_child!(
            array,
            array.codes_offsets(),
            FSSTSlots::CODES_OFFSETS => Primitive
        );
        require_validity!(array, FSSTSlots::CODES_VALIDITY);

        canonicalize_fsst(array.as_view(), ctx).map(ExecutionResult::done)
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if let Some(result) =
            match_each_varbin_builder!(builder, |builder| append_to_varbin(array, builder, ctx))
        {
            return result;
        }

        // The two arms here are every builder a `Utf8`/`Binary` dtype has: all four
        // `VarBinBuilder` widths above, and `VarBinViewBuilder` below. There is deliberately no
        // canonicalize-then-append fallback — it would decode to a `VarBinView` only for
        // `VarBinView::append_to_builder` to reject the same remainder.
        let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>() else {
            vortex_bail!("append_to_builder for FSST requires a variable-binary builder")
        };

        // Decompress the whole block of data into a new buffer, which the builder adopts as a
        // data buffer with views built over it in place.
        let validity = array
            .array()
            .validity()?
            .execute_mask(array.array().len(), ctx)?;
        let (uncompressed_bytes, uncompressed_lens) = fsst_decode_bytes(array, ctx)?;
        if matches!(array.dtype(), DType::Utf8(_)) {
            validate_utf8_rows(uncompressed_bytes.as_slice(), &uncompressed_lens, &validity)?;
        }
        match_each_integer_ptype!(uncompressed_lens.ptype(), |P| {
            builder.append_buffer_with_lengths(
                uncompressed_bytes.freeze(),
                uncompressed_lens.as_slice::<P>(),
                &validity,
            )
        });
        Ok(())
    }
}

/// Decompresses the code stream straight into `builder`'s byte storage.
///
/// The offsets are the running sum of the uncompressed lengths the array already stores, so the
/// only work beyond the bulk `decompress_into` is one prefix sum over them.
fn append_to_varbin<O: OffsetBuilderPType>(
    array: ArrayView<'_, FSST>,
    builder: &mut VarBinBuilder<O>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let plan = FsstDecodePlan::execute(array, ctx)?;
    let validity = array
        .array()
        .validity()?
        .execute_mask(array.array().len(), ctx)?;
    let decompressor = array.decompressor();
    let symbol_lengths = array.padded_symbol_lengths_array();
    let max_symbol_shift = array.max_symbol_shift();
    let is_utf8 = matches!(array.dtype(), DType::Utf8(_));
    // Built once, outside the ptype match: the decoder is `#[inline(always)]`, so creating the
    // closure inside each arm would stamp out a copy of the whole decode loop per length type.
    let mut decode = |out: &mut [MaybeUninit<u8>]| {
        let len = plan.decode_into(&decompressor, symbol_lengths, max_symbol_shift, out)?;
        if is_utf8 {
            // SAFETY: `decode_into` initialized the first `len` bytes of `out`.
            let decoded = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), len) };
            validate_utf8_rows(decoded, &plan.lengths, &validity)?;
        }
        Ok(len)
    };
    match_each_integer_ptype!(plan.lengths.ptype(), |P| {
        // SAFETY: `decode_into` initializes exactly the prefix whose length it returns.
        unsafe {
            builder.append_decoded(
                plan.total_size,
                FSST_DECODE_SLACK,
                plan.lengths.as_slice::<P>(),
                &validity,
                &mut decode,
            )
        }
    })
}

#[array_slots(FSST)]
pub struct FSSTSlots {
    /// Lengths of the original values before compression, can be compressed.
    #[slot(0)]
    pub uncompressed_lengths: ArrayRef,
    /// The offsets array for the FSST-compressed codes.
    #[slot(1)]
    pub codes_offsets: ArrayRef,
    /// The validity bitmap for the compressed codes.
    #[slot(2)]
    pub codes_validity: Option<ArrayRef>,
}

/// The inner data for an FSST-compressed array.
///
/// Holds the FSST symbol table (`symbols` + `symbol_lengths`) and the raw compressed
/// codes bytes buffer. The codes offsets and validity live in the outer array's slots
/// (slots 1 and 2 respectively).
///
/// A full [`VarBinArray`] representing the codes can be reconstructed on demand via
/// [`FSSTArrayExt::codes()`], combining this buffer with the offsets/validity from slots.
#[derive(Clone)]
pub struct FSSTData {
    symbol_table: Arc<FSSTSymbolTable>,
    /// The raw compressed codes bytes, equivalent to `VarBinData::bytes`.
    codes_bytes: BufferHandle,
    /// Cached length (number of elements).
    len: usize,
}

impl Display for FSSTData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "len: {}, nsymbols: {}",
            self.len, self.symbol_table.n_symbols
        )
    }
}

impl Debug for FSSTData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FSSTArray")
            .field("symbols", &self.symbols())
            .field("symbol_lengths", &self.symbol_lengths())
            .field("codes_bytes_len", &self.codes_bytes.len())
            .field("len", &self.len)
            .field("uncompressed_lengths", &"<outer slot>")
            .field("codes_offsets", &"<outer slot>")
            .field("codes_validity", &"<outer slot>")
            .finish()
    }
}

pub struct FSSTSymbolTable {
    /// Symbols padded out to [`FSST_SYMBOL_TABLE_LEN`] entries, zero-filled past `n_symbols`,
    /// so that a [`Decompressor`] can borrow them without copying.
    padded_symbols: Buffer<Symbol>,
    /// Symbol lengths padded out to [`FSST_SYMBOL_TABLE_LEN`] entries, zero-filled past
    /// `n_symbols`.
    padded_symbol_lengths: Buffer<u8>,
    /// The number of populated symbols. Entries at or past this index are padding.
    n_symbols: usize,
    /// Base-2 log of the smallest power of two `>= max_symbol_len` (`0..=3`), so
    /// `remaining >> max_symbol_shift` bounds safe prefix lengths in a single cycle without `udiv`.
    max_symbol_shift: u8,
    /// Memoized compressor used for push-down of compute by compressing the RHS.
    compressor: OnceLock<Compressor>,
}

impl FSSTSymbolTable {
    /// Builds a symbol table, padding `symbols` and `symbol_lengths` out to
    /// [`FSST_SYMBOL_TABLE_LEN`] entries if they are shorter.
    ///
    /// `n_symbols` is the number of populated entries; everything past it is padding. Buffers
    /// longer than [`FSST_SYMBOL_TABLE_LEN`] are truncated; callers are expected to have rejected
    /// them already (see [`FSSTData::try_new`]).
    pub fn new(symbols: Buffer<Symbol>, symbol_lengths: Buffer<u8>, n_symbols: usize) -> Self {
        let n_symbols = n_symbols.min(FSST_SYMBOL_TABLE_LEN);
        let padded_symbol_lengths = pad_symbol_table(symbol_lengths, 0);
        let max_symbol_shift = max_symbol_shift(&padded_symbol_lengths.as_slice()[..n_symbols]);
        Self {
            padded_symbols: pad_symbol_table(symbols, Symbol::ZERO),
            padded_symbol_lengths,
            n_symbols,
            max_symbol_shift,
            compressor: OnceLock::new(),
        }
    }

    /// Builds a symbol table, padding `symbols` and `symbol_lengths` out to
    /// [`FSST_SYMBOL_TABLE_LEN`] entries if they are shorter.
    ///
    /// `n_symbols` is the number of populated entries; everything past it is padding. Buffers
    /// longer than [`FSST_SYMBOL_TABLE_LEN`] are truncated; callers are expected to have rejected
    /// them already (see [`FSSTData::try_new`]).
    pub fn new_padded(
        padded_symbols: Buffer<Symbol>,
        padded_symbol_lengths: Buffer<u8>,
        n_symbols: usize,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            padded_symbols.len() == FSST_SYMBOL_TABLE_LEN
                && padded_symbol_lengths.len() == FSST_SYMBOL_TABLE_LEN,
            "padded symbol table must have exactly {FSST_SYMBOL_TABLE_LEN} entries, found {} symbols and {} symbol lengths",
            padded_symbols.len(),
            padded_symbol_lengths.len()
        );
        vortex_ensure!(
            n_symbols <= FSST_SYMBOL_TABLE_LEN,
            "n_symbols must be <= {FSST_SYMBOL_TABLE_LEN}, found {n_symbols}"
        );
        let max_symbol_shift = max_symbol_shift(&padded_symbol_lengths.as_slice()[..n_symbols]);
        Ok(Self {
            padded_symbols,
            padded_symbol_lengths,
            n_symbols,
            max_symbol_shift,
            compressor: OnceLock::new(),
        })
    }

    /// The populated symbols, excluding the padding added by [`Self::new`].
    fn symbols(&self) -> &[Symbol] {
        &self.padded_symbols.as_slice()[..self.n_symbols]
    }

    /// The populated symbol lengths, excluding the padding added by [`Self::new`].
    fn symbol_lengths(&self) -> &[u8] {
        &self.padded_symbol_lengths.as_slice()[..self.n_symbols]
    }

    /// The symbols buffer, padded to exactly [`FSST_SYMBOL_TABLE_LEN`] entries with
    /// [`Symbol::ZERO`].
    fn padded_symbols(&self) -> &Buffer<Symbol> {
        &self.padded_symbols
    }

    /// The symbol lengths buffer, padded to exactly [`FSST_SYMBOL_TABLE_LEN`] entries with zeros.
    fn padded_symbol_lengths(&self) -> &Buffer<u8> {
        &self.padded_symbol_lengths
    }

    /// Borrow the padded symbols as the fixed-size array expected by [`Decompressor`].
    fn padded_symbols_array(&self) -> &[Symbol; FSST_SYMBOL_TABLE_LEN] {
        self.padded_symbols
            .as_slice()
            .first_chunk::<FSST_SYMBOL_TABLE_LEN>()
            .vortex_expect("FSST symbol table is padded to FSST_SYMBOL_TABLE_LEN entries")
    }

    /// Borrow the padded symbol lengths as the fixed-size array expected by [`Decompressor`].
    fn padded_symbol_lengths_array(&self) -> &[u8; FSST_SYMBOL_TABLE_LEN] {
        self.padded_symbol_lengths
            .as_slice()
            .first_chunk::<FSST_SYMBOL_TABLE_LEN>()
            .vortex_expect("FSST symbol table is padded to FSST_SYMBOL_TABLE_LEN entries")
    }

    /// Borrow the padded symbol table as the fixed-size arrays expected by [`Decompressor`].
    ///
    /// Both buffers are padded to [`FSST_SYMBOL_TABLE_LEN`] on construction, so this is a
    /// length check and a pointer cast rather than a copy.
    fn decompressor(&self) -> Decompressor<'_> {
        Decompressor::new(
            self.padded_symbols_array(),
            self.padded_symbol_lengths_array(),
        )
    }

    fn compressor(&self) -> &Compressor {
        self.compressor
            .get_or_init(|| Compressor::rebuild_from(self.symbols(), self.symbol_lengths()))
    }
}

/// Returns `buffer` resized to exactly [`FSST_SYMBOL_TABLE_LEN`] entries, filling any tail with
/// `pad`. Buffers that are already the right length are returned untouched.
fn pad_symbol_table<T: Copy>(buffer: Buffer<T>, pad: T) -> Buffer<T> {
    if buffer.len() == FSST_SYMBOL_TABLE_LEN {
        return buffer;
    }
    padded_symbol_table(buffer.as_slice(), pad)
}

/// Copies `values` into a buffer of exactly [`FSST_SYMBOL_TABLE_LEN`] entries, filling the tail
/// with `pad`.
///
/// FSST symbol tables are stored padded so that [`FSSTData::decompressor`] can borrow them as the
/// fixed-size arrays [`Decompressor`] requires, without copying.
pub(crate) fn padded_symbol_table<T: Copy>(values: &[T], pad: T) -> Buffer<T> {
    let populated = values.len().min(FSST_SYMBOL_TABLE_LEN);
    let mut padded = BufferMut::with_capacity(FSST_SYMBOL_TABLE_LEN);
    padded.extend_from_slice(&values[..populated]);
    padded.push_n(pad, FSST_SYMBOL_TABLE_LEN - populated);
    padded.freeze()
}

#[derive(Clone, Debug)]
pub struct FSST;

impl FSST {
    /// Build an FSST array from a set of `symbols` and `codes`.
    ///
    /// The `codes` VarBinArray is decomposed: its bytes are stored in [`FSSTData`], while
    /// its offsets and validity become array slots. The codes VarBinArray can be
    /// reconstructed on demand via [`FSSTArrayExt::codes()`].
    pub fn try_new(
        dtype: DType,
        symbols: Buffer<Symbol>,
        symbol_lengths: Buffer<u8>,
        codes: VarBinArray,
        uncompressed_lengths: ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<FSSTArray> {
        let len = codes.len();
        FSSTData::validate_parts_from_codes(
            symbols.as_slice(),
            symbol_lengths.as_slice(),
            &codes,
            &uncompressed_lengths,
            &dtype,
            len,
            ctx,
        )?;
        let slots = FSSTData::make_slots(&codes, &uncompressed_lengths);
        let codes_bytes = codes.bytes_handle().clone();
        let data = FSSTData::try_new(symbols, symbol_lengths, codes_bytes, len)?;
        Ok(unsafe { Array::from_parts_unchecked(ArrayParts::new(FSST, dtype, len, data, slots)) })
    }

    pub fn try_new_with_symbol_table(
        dtype: DType,
        symbol_table: Arc<FSSTSymbolTable>,
        codes: VarBinArray,
        uncompressed_lengths: ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<FSSTArray> {
        let len = codes.len();
        FSSTData::validate_parts_from_codes(
            symbol_table.symbols(),
            symbol_table.symbol_lengths(),
            &codes,
            &uncompressed_lengths,
            &dtype,
            len,
            ctx,
        )?;
        let slots = FSSTData::make_slots(&codes, &uncompressed_lengths);
        let codes_bytes = codes.bytes_handle().clone();
        let data =
            unsafe { FSSTData::new_unchecked_with_symbol_table(symbol_table, codes_bytes, len) };
        Ok(unsafe { Array::from_parts_unchecked(ArrayParts::new(FSST, dtype, len, data, slots)) })
    }

    /// Legacy deserialization path (2 buffers): the codes were stored as a full
    /// `VarBinArray` child. We decompose the VarBinArray into its bytes (stored in
    /// FSSTData) and offsets/validity (stored in slots).
    #[allow(clippy::too_many_arguments)]
    fn deserialize_legacy(
        &self,
        dtype: &DType,
        len: usize,
        metadata: &FSSTMetadata,
        symbols: &Buffer<Symbol>,
        symbol_lengths: &Buffer<u8>,
        children: &dyn ArrayChildren,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayParts<Self>> {
        if children.len() != 2 {
            vortex_bail!("Expected 2 children, got {}", children.len());
        }
        let codes = children.get(0, &DType::Binary(dtype.nullability()), len)?;
        let codes: VarBinArray = codes
            .as_opt::<VarBin>()
            .ok_or_else(|| {
                vortex_err!(
                    "Expected VarBinArray for codes, got {}",
                    codes.encoding_id()
                )
            })?
            .into_owned();
        let uncompressed_lengths = children.get(
            1,
            &DType::Primitive(
                metadata.get_uncompressed_lengths_ptype()?,
                Nullability::NonNullable,
            ),
            len,
        )?;

        FSSTData::validate_parts_from_codes(
            symbols.as_slice(),
            symbol_lengths.as_slice(),
            &codes,
            &uncompressed_lengths,
            dtype,
            len,
            ctx,
        )?;
        let slots = FSSTData::make_slots(&codes, &uncompressed_lengths);
        let codes_bytes = codes.bytes_handle().clone();
        let data = FSSTData::try_new(symbols.clone(), symbol_lengths.clone(), codes_bytes, len)?;
        Ok(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            data,
            slots,
        ))
    }

    pub(crate) unsafe fn new_unchecked_with_symbol_table(
        dtype: DType,
        symbol_table: Arc<FSSTSymbolTable>,
        codes: VarBinArray,
        uncompressed_lengths: ArrayRef,
    ) -> FSSTArray {
        let len = codes.len();
        let slots = FSSTData::make_slots(&codes, &uncompressed_lengths);
        let codes_bytes = codes.bytes_handle().clone();
        let data =
            unsafe { FSSTData::new_unchecked_with_symbol_table(symbol_table, codes_bytes, len) };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(FSST, dtype, len, data, slots)) }
    }
}

impl FSSTData {
    fn make_slots(codes: &VarBinArray, uncompressed_lengths: &ArrayRef) -> ArraySlots {
        FSSTSlots {
            uncompressed_lengths: uncompressed_lengths.clone(),
            codes_offsets: codes.offsets().clone(),
            codes_validity: validity_to_child(
                &codes
                    .validity()
                    .vortex_expect("FSST codes validity should be derivable"),
                codes.len(),
            ),
        }
        .into_slots()
    }

    /// Build FSST data from a set of `symbols`, `symbol_lengths`, and compressed codes bytes.
    ///
    /// Symbols are 8-bytes and can represent short strings, each of which is assigned
    /// a code.
    ///
    /// The `codes_bytes` buffer contains the concatenated compressed bytecodes for all elements.
    /// Each element's compressed bytecodes are a sequence of 8-bit codes, where each code
    /// corresponds either to a symbol or to the "escape code" (which tells the decoder to
    /// emit the following byte without doing a table lookup).
    ///
    /// `symbols` and `symbol_lengths` hold only the populated entries; they are padded out to
    /// [`FSST_SYMBOL_TABLE_LEN`] entries so that [`Self::decompressor`] can borrow them without
    /// copying.
    ///
    /// The offsets and validity for the codes are stored in the array's slots, not here.
    /// Use [`FSSTArrayExt::codes()`] to reconstruct a full `VarBinArray`.
    pub fn try_new(
        symbols: Buffer<Symbol>,
        symbol_lengths: Buffer<u8>,
        codes_bytes: BufferHandle,
        len: usize,
    ) -> VortexResult<Self> {
        vortex_ensure_eq!(
            symbols.len(),
            symbol_lengths.len(),
            "symbols and symbol_lengths arrays must have same length"
        );
        vortex_ensure!(
            symbols.len() <= FSST_SYMBOL_TABLE_LEN,
            "symbols array must have length <= {FSST_SYMBOL_TABLE_LEN}, found {}",
            symbols.len()
        );
        let n_symbols = symbols.len();
        // SAFETY: the symbol table shape is validated above.
        let symbol_table = Arc::new(FSSTSymbolTable::new(symbols, symbol_lengths, n_symbols));
        unsafe {
            Ok(Self::new_unchecked_with_symbol_table(
                symbol_table,
                codes_bytes,
                len,
            ))
        }
    }

    /// Check the structure of the array without executing any of its children.
    ///
    /// The bounds of the codes offsets are checked by the constructors and on deserialization,
    /// which have an execution context.
    pub fn validate(
        &self,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let fsst_slots = FSSTSlotsView::from_slots(slots);
        Self::validate_parts(
            self.symbol_table.symbols(),
            self.symbol_table.symbol_lengths(),
            fsst_slots.codes_offsets,
            dtype.nullability(),
            fsst_slots.uncompressed_lengths,
            dtype,
            len,
        )
    }

    /// Validate using the decomposed components (codes bytes + offsets + nullability).
    fn validate_parts(
        symbols: &[Symbol],
        symbol_lengths: &[u8],
        codes_offsets: &ArrayRef,
        codes_nullability: Nullability,
        uncompressed_lengths: &ArrayRef,
        dtype: &DType,
        len: usize,
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Binary(_) | DType::Utf8(_)),
            "FSST arrays must be Binary or Utf8, found {dtype}"
        );

        if symbols.len() > FSST_SYMBOL_TABLE_LEN {
            vortex_bail!("symbols array must have length <= {FSST_SYMBOL_TABLE_LEN}");
        }

        if symbols.len() != symbol_lengths.len() {
            vortex_bail!("symbols and symbol_lengths arrays must have same length");
        }

        Self::validate_symbol_lengths(symbol_lengths)?;

        // codes_offsets must hold `len + 1` elements (never empty, even when `len == 0`).
        if len
            .checked_add(1)
            .is_none_or(|expected| codes_offsets.len() != expected)
        {
            vortex_bail!(
                "codes_offsets length {} must be len + 1 ({len} + 1)",
                codes_offsets.len()
            );
        }

        if uncompressed_lengths.len() != len {
            vortex_bail!("uncompressed_lengths must be same len as codes");
        }

        if !uncompressed_lengths.dtype().is_int() || uncompressed_lengths.dtype().is_nullable() {
            vortex_bail!(
                "uncompressed_lengths must have integer type and cannot be nullable, found {}",
                uncompressed_lengths.dtype()
            );
        }

        // Offsets must be non-nullable integer.
        if !codes_offsets.dtype().is_int() || codes_offsets.dtype().is_nullable() {
            vortex_bail!(
                "codes offsets must be non-nullable integer type, found {}",
                codes_offsets.dtype()
            );
        }

        if codes_nullability != dtype.nullability() {
            vortex_bail!("codes nullability must match outer dtype nullability");
        }

        Ok(())
    }

    /// Validates that host-resident codes offsets are sorted, non-negative, and do not exceed
    /// `codes_bytes.len()`, returning the materialized host offsets array so callers avoid
    /// decompressing compressed offsets a second time.
    pub(crate) fn validate_codes_bounds(
        codes_bytes: &BufferHandle,
        codes_offsets: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if !codes_offsets.is_host() {
            return Ok(codes_offsets.clone());
        }

        // Read the offset values directly rather than trusting cached statistics, which may come
        // from untrusted serialized input.
        let primitive_offsets = codes_offsets.clone().execute::<PrimitiveArray>(ctx)?;
        let materialized = primitive_offsets.into_array();
        match_each_integer_ptype!(materialized.dtype().as_ptype(), |P| {
            validate_codes_offset_slice(
                codes_offsets,
                &materialized,
                materialized.as_::<Primitive>().as_slice::<P>(),
                codes_bytes.len(),
            )
        })?;
        Ok(materialized)
    }

    fn validate_symbol_lengths(symbol_lengths: &[u8]) -> VortexResult<()> {
        let mut expected = 2;
        for (idx, &len) in symbol_lengths.iter().enumerate() {
            if len > 8 || len == 0 {
                vortex_bail!("symbol length at index {idx} must be between 1 and 8, found {len}");
            }

            if expected == 1 {
                if len != 1 {
                    vortex_bail!(
                        "symbol length at index {idx} must be 1 after one-byte symbols begin, found {len}"
                    );
                }
            } else {
                if len == 1 {
                    expected = 1;
                }

                if len < expected {
                    vortex_bail!(
                        "symbol length at index {idx} violates FSST symbol table ordering"
                    );
                }
                expected = len;
            }
        }

        Ok(())
    }

    /// Validate using a VarBinArray for the codes (convenience for construction paths).
    fn validate_parts_from_codes(
        symbols: &[Symbol],
        symbol_lengths: &[u8],
        codes: &VarBinArray,
        uncompressed_lengths: &ArrayRef,
        dtype: &DType,
        len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        Self::validate_parts(
            symbols,
            symbol_lengths,
            codes.offsets(),
            codes.dtype().nullability(),
            uncompressed_lengths,
            dtype,
            len,
        )?;
        Self::validate_codes_bounds(codes.bytes_handle(), codes.offsets(), ctx)?;
        Ok(())
    }

    pub(crate) unsafe fn new_unchecked_with_symbol_table(
        symbol_table: Arc<FSSTSymbolTable>,
        codes_bytes: BufferHandle,
        len: usize,
    ) -> Self {
        Self {
            symbol_table,
            codes_bytes,
            len,
        }
    }

    /// Returns the number of elements in the array.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the array contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Access the symbol table array.
    ///
    /// This is the populated prefix of the symbol table; the padding added on construction to
    /// reach [`FSST_SYMBOL_TABLE_LEN`] is not included. Use [`Self::padded_symbols`] to get the
    /// whole buffer.
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbol_table.padded_symbols().as_slice()[0..self.symbol_table.n_symbols]
    }

    /// Access the symbol lengths array.
    ///
    /// As with [`Self::symbols`], this excludes the padding added on construction.
    pub fn symbol_lengths(&self) -> &[u8] {
        &self.symbol_table.padded_symbol_lengths().as_slice()[0..self.symbol_table.n_symbols]
    }

    /// The whole symbols buffer, padded to exactly [`FSST_SYMBOL_TABLE_LEN`] entries with
    /// [`Symbol::ZERO`]. Entries at or past [`Self::n_symbols`] are padding.
    pub fn padded_symbols(&self) -> &Buffer<Symbol> {
        self.symbol_table.padded_symbols()
    }

    /// The whole symbol lengths buffer, padded to exactly [`FSST_SYMBOL_TABLE_LEN`] entries with
    /// zeros. Entries at or past [`Self::n_symbols`] are padding.
    pub fn padded_symbol_lengths(&self) -> &Buffer<u8> {
        self.symbol_table.padded_symbol_lengths()
    }

    /// The padded symbol lengths as a fixed-size array of [`FSST_SYMBOL_TABLE_LEN`] entries.
    pub(crate) fn padded_symbol_lengths_array(&self) -> &[u8; FSST_SYMBOL_TABLE_LEN] {
        self.symbol_table.padded_symbol_lengths_array()
    }

    /// Shift `0..=3` such that `1 << shift >= max_symbol_len` for this symbol table.
    pub(crate) fn max_symbol_shift(&self) -> u8 {
        self.symbol_table.max_symbol_shift
    }

    /// The number of populated entries in the symbol table.
    pub fn n_symbols(&self) -> usize {
        self.symbol_table.n_symbols
    }

    pub fn symbol_table(&self) -> Arc<FSSTSymbolTable> {
        Arc::clone(&self.symbol_table)
    }

    /// Access the compressed codes bytes buffer handle (may be on host or device).
    pub fn codes_bytes_handle(&self) -> &BufferHandle {
        &self.codes_bytes
    }

    /// Access the compressed codes bytes on the host.
    pub fn codes_bytes(&self) -> &ByteBuffer {
        self.codes_bytes.as_host()
    }

    /// Build a [`Decompressor`] that can be used to decompress values from
    /// this array.
    pub fn decompressor(&self) -> Decompressor<'_> {
        self.symbol_table.decompressor()
    }

    /// Retrieves the FSST compressor.
    pub fn compressor(&self) -> &Compressor {
        self.symbol_table.compressor()
    }
}

fn max_symbol_shift(symbol_lengths: &[u8]) -> u8 {
    let max_len = symbol_lengths
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .clamp(1, 8);
    u8::try_from(max_len.next_power_of_two().trailing_zeros())
        .vortex_expect("max_len <= 8 has shift <= 3")
}

#[inline]
fn is_sorted_non_decreasing<P: Ord + Copy>(slice: &[P]) -> bool {
    const CHUNK: usize = 256;
    let mut pos = 0;
    while pos + CHUNK < slice.len() {
        let prev = &slice[pos..pos + CHUNK];
        let next = &slice[pos + 1..pos + 1 + CHUNK];
        let mut ok = true;
        for idx in 0..CHUNK {
            ok &= prev[idx] <= next[idx];
        }
        if !ok {
            return false;
        }
        pos += CHUNK;
    }
    slice[pos..].windows(2).all(|window| window[0] <= window[1])
}

fn validate_codes_offset_slice<P>(
    original_offsets: &ArrayRef,
    materialized_offsets: &ArrayRef,
    offsets_slice: &[P],
    bytes_len: usize,
) -> VortexResult<()>
where
    P: IntegerPType + TryFrom<usize> + Into<ScalarValue>,
{
    vortex_ensure!(
        !offsets_slice.is_empty(),
        "codes offsets must have at least one element"
    );

    if !is_sorted_non_decreasing(offsets_slice) {
        let idx = offsets_slice
            .windows(2)
            .position(|window| window[0] > window[1])
            .vortex_expect("unsorted slice must contain an inversion");
        vortex_bail!(
            "codes offsets must be sorted, but offset {} at index {idx} is greater than \
             offset {} at index {}",
            offsets_slice[idx],
            offsets_slice[idx + 1],
            idx + 1
        );
    }

    // The offsets are sorted, so the first offset is the minimum and the last is the maximum.
    if let (Some(&min), Some(&max)) = (offsets_slice.first(), offsets_slice.last()) {
        vortex_ensure!(
            min >= P::zero(),
            "codes offsets minimum {min} outside valid range [0, {max}]"
        );

        // An offset type too narrow for the bytes length cannot exceed it.
        vortex_ensure!(
            P::try_from(bytes_len).ok().is_none_or(|len| max <= len),
            "Max codes offset {max} is beyond the length of the codes bytes buffer {bytes_len}"
        );

        // The checked values are exact, so keep them as statistics. This replaces any untrusted
        // statistics on `offsets` and saves later scans.
        for array in [original_offsets, materialized_offsets] {
            let stats = array.statistics();
            stats.set(Stat::IsSorted, Precision::exact(true));
            stats.set(Stat::Min, Precision::exact(min));
            stats.set(Stat::Max, Precision::exact(max));
        }
    }

    Ok(())
}

pub trait FSSTArrayExt: TypedArrayRef<FSST> {
    fn uncompressed_lengths_dtype(&self) -> &DType {
        self.uncompressed_lengths().dtype()
    }

    /// Reconstruct a [`VarBinArray`] for the compressed codes by combining the bytes
    /// from [`FSSTData`] with the offsets and validity stored in the array's slots.
    fn codes(&self) -> VarBinArray {
        let offsets = self.codes_offsets().clone();
        let validity = child_to_validity(self.codes_validity(), self.dtype().nullability());
        let codes_bytes = self.codes_bytes_handle().clone();
        // SAFETY: components were validated at construction time.
        unsafe {
            VarBinArray::new_unchecked_from_handle(
                offsets,
                codes_bytes,
                DType::Binary(self.dtype().nullability()),
                validity,
            )
        }
    }

    /// Get the DType of the codes array.
    fn codes_dtype(&self) -> DType {
        DType::Binary(self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<FSST>> FSSTArrayExt for T {}

impl ValidityVTable<FSST> for FSST {
    fn validity(array: ArrayView<'_, FSST>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.codes_validity(),
            array.dtype().nullability(),
        ))
    }
}

#[cfg(test)]
mod test {
    use std::any::Any;
    use std::future::Future;
    use std::ops::Range;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use fsst::Compressor;
    use fsst::Symbol;
    use prost::Message;
    use rstest::rstest;
    use vortex_array::Array;
    use vortex_array::ArrayDeserialization;
    use vortex_array::ArrayParts;
    use vortex_array::ArrayPlugin;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::buffer::DeviceBuffer;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::test_harness::assert_decode_rejects_non_nullable;
    use vortex_array::test_harness::check_metadata;
    use vortex_array::validity::Validity;
    use vortex_array::vtable::VTable as _;
    use vortex_buffer::Alignment;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::FSST;
    use crate::array::FSST_SYMBOL_TABLE_LEN;
    use crate::array::FSSTArrayExt;
    use crate::array::FSSTArraySlotsExt;
    use crate::array::FSSTData;
    use crate::array::FSSTMetadata;
    use crate::array::FSSTSlots;
    use crate::array::FSSTSymbolTable;
    use crate::array::padded_symbol_table;
    use crate::fsst_compress;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn slice_reuses_initialized_compressor() -> VortexResult<()> {
        let symbols = Buffer::<Symbol>::copy_from([
            Symbol::from_slice(b"abc00000"),
            Symbol::from_slice(b"defghijk"),
        ]);
        let symbol_lengths = Buffer::<u8>::copy_from([3, 8]);

        let compressor = Compressor::rebuild_from(symbols.as_slice(), symbol_lengths.as_slice());
        let mut ctx = SESSION.create_execution_ctx();
        let strings = VarBinViewArray::from_iter_str(["abcabcab", "defghijk", "abcxyz"]);
        let fsst_array = fsst_compress(&strings.into_array(), &compressor, &mut ctx)?;

        let compressor_ptr = fsst_array.compressor() as *const Compressor;
        let sliced = fsst_array
            .slice(1..3)?
            .optimize_ctx(&SESSION)?
            .try_downcast::<FSST>()
            .map_err(|_| vortex_err!("slice must return an FSST array"))?;
        let sliced_compressor_ptr = sliced.compressor() as *const Compressor;

        assert_eq!(compressor_ptr, sliced_compressor_ptr);
        Ok(())
    }

    /// The symbol table is padded out to [`FSST_SYMBOL_TABLE_LEN`] so that `Decompressor` can
    /// borrow it directly, but the logical accessors and the serialized buffers must still only
    /// expose the populated prefix.
    #[test]
    fn symbol_table_padded_on_creation() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = VarBinViewArray::from_iter_str(["abcabcab", "defghijk", "abcxyz"]);
        let compressor = Compressor::rebuild_from(
            [
                Symbol::from_slice(b"abc00000"),
                Symbol::from_slice(b"defghijk"),
            ],
            [3u8, 8],
        );
        let fsst_array = fsst_compress(&strings.into_array(), &compressor, &mut ctx)?;

        assert_eq!(fsst_array.padded_symbols().len(), FSST_SYMBOL_TABLE_LEN);
        assert_eq!(
            fsst_array.padded_symbol_lengths().len(),
            FSST_SYMBOL_TABLE_LEN
        );
        assert_eq!(fsst_array.padded_symbol_lengths().as_slice()[2..], [0; 253]);

        // Accessors and serialized buffers only see the two populated symbols.
        assert_eq!(fsst_array.n_symbols(), 2);
        assert_eq!(fsst_array.symbols().len(), 2);
        assert_eq!(fsst_array.symbol_lengths(), &[3, 8]);
        assert_eq!(
            FSST::buffer(fsst_array.as_view(), 0).len(),
            2 * size_of::<Symbol>()
        );
        assert_eq!(FSST::buffer(fsst_array.as_view(), 1).len(), 2);

        let decompressed = fsst_array
            .into_array()
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(decompressed.bytes_at(0).as_slice(), b"abcabcab".as_ref());
        assert_eq!(decompressed.bytes_at(1).as_slice(), b"defghijk".as_ref());
        assert_eq!(decompressed.bytes_at(2).as_slice(), b"abcxyz".as_ref());
        Ok(())
    }

    /// A zero-byte device buffer that makes even an attempted host readback observable.
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct EmptyDeviceBuffer;

    impl DeviceBuffer for EmptyDeviceBuffer {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn len(&self) -> usize {
            0
        }

        fn alignment(&self) -> Alignment {
            Alignment::of::<Symbol>()
        }

        fn copy_to_host_sync(&self, _: Alignment) -> VortexResult<ByteBuffer> {
            vortex_bail!("unexpected readback of empty FSST symbol table")
        }

        fn copy_to_host(
            &self,
            _: Alignment,
        ) -> VortexResult<Pin<Box<dyn Future<Output = VortexResult<ByteBuffer>> + Send>>> {
            vortex_bail!("unexpected readback of empty FSST symbol table")
        }

        fn slice(&self, range: Range<usize>) -> Arc<dyn DeviceBuffer> {
            assert_eq!(range, 0..0);
            Arc::new(Self)
        }

        fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
            assert!(self.alignment().is_aligned_to(alignment));
            Ok(self)
        }
    }

    /// Buffers arriving from a file hold the unpadded symbol table, so deserialization must pad
    /// them before a `Decompressor` can borrow them.
    #[rstest]
    #[case::empty_device(Compressor::rebuild_from([], []))]
    #[case::populated(Compressor::rebuild_from([Symbol::from_slice(b"abc00000")], [3]))]
    fn symbol_table_padded_on_deserialize(#[case] compressor: Compressor) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = VarBinViewArray::from_iter_str(["abcabcab", "defghijk"]).into_array();
        let fsst_array = fsst_compress(&input, &compressor, &mut ctx)?;

        let (symbols, lengths) = if fsst_array.n_symbols() == 0 {
            let empty = BufferHandle::new_device(Arc::new(EmptyDeviceBuffer));
            (empty.clone(), empty)
        } else {
            (
                FSST::buffer(fsst_array.as_view(), 0),
                FSST::buffer(fsst_array.as_view(), 1),
            )
        };
        let buffers = [symbols, lengths, fsst_array.codes_bytes_handle().clone()];
        assert!(buffers[1].len() < FSST_SYMBOL_TABLE_LEN);

        let children = vec![
            fsst_array.uncompressed_lengths().clone(),
            fsst_array.codes_offsets().clone(),
        ];

        let deserialized = ArrayPlugin::deserialize(
            &FSST,
            ArrayDeserialization::new(
                vortex_array::ArrayVTable::id(&FSST),
                &DType::Utf8(Nullability::NonNullable),
                2,
                &FSSTMetadata {
                    uncompressed_lengths_ptype: fsst_array
                        .uncompressed_lengths()
                        .dtype()
                        .as_ptype()
                        .into(),
                    codes_offsets_ptype: fsst_array.codes_offsets().dtype().as_ptype().into(),
                }
                .encode_to_vec(),
                &buffers,
                &children.as_slice(),
            ),
            &SESSION,
        )?;

        let padded = deserialized
            .clone()
            .try_downcast::<FSST>()
            .map_err(|_| vortex_err!("deserialize must return an FSST array"))?;
        assert_eq!(padded.padded_symbols().len(), FSST_SYMBOL_TABLE_LEN);
        assert_eq!(padded.n_symbols(), fsst_array.symbols().len());

        assert_arrays_eq!(deserialized, input, &mut ctx);
        Ok(())
    }

    /// The symbols buffer alignment and byte length come from untrusted wire metadata and must be
    /// checked before the buffer is reinterpreted as [`Symbol`]s.
    #[rstest]
    #[case::underaligned(
        ByteBuffer::copy_from_aligned([0u8; 9], Alignment::of::<Symbol>()).slice_unaligned(1..9),
        "must be aligned to 8",
    )]
    #[case::truncated(
        ByteBuffer::copy_from_aligned([0u8; 5], Alignment::of::<Symbol>()),
        "must be a multiple of 8",
    )]
    fn deserialize_rejects_invalid_symbols_buffer(
        #[case] symbols: ByteBuffer,
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let empty = BufferHandle::new_host(ByteBuffer::empty());
        let buffers = [BufferHandle::new_host(symbols), empty.clone(), empty];
        let children: [ArrayRef; 0] = [];
        let Err(error) = ArrayPlugin::deserialize(
            &FSST,
            ArrayDeserialization::new(
                ArrayPlugin::id(&FSST),
                &DType::Utf8(Nullability::NonNullable),
                0,
                &[],
                &buffers,
                &children,
            ),
            &SESSION,
        ) else {
            vortex_bail!("expected FSST::deserialize to reject invalid symbols buffer");
        };
        assert!(error.to_string().contains(expected_error), "{error}");
        Ok(())
    }

    /// An already-padded table must be stored as-is rather than copied again.
    #[test]
    fn padded_constructor_does_not_repad() -> VortexResult<()> {
        let symbols = padded_symbol_table(&[Symbol::from_slice(b"ab000000")], Symbol::ZERO);
        let symbol_lengths = padded_symbol_table(&[2u8], 0);
        let symbols_ptr = symbols.as_slice().as_ptr();
        let symbol_lengths_ptr = symbol_lengths.as_slice().as_ptr();

        let data = FSSTSymbolTable::new_padded(symbols, symbol_lengths, 1)?;

        assert_eq!(data.padded_symbols().as_slice().as_ptr(), symbols_ptr);
        assert_eq!(
            data.padded_symbol_lengths().as_slice().as_ptr(),
            symbol_lengths_ptr
        );
        assert_eq!(data.symbols().len(), 1);
        Ok(())
    }

    /// [`FSSTData::try_new_padded`] stores the buffers as given, so it must reject tables that are
    /// not already padded.
    #[test]
    fn rejects_unpadded_input_to_padded_constructor() {
        assert!(
            FSSTSymbolTable::new_padded(
                Buffer::<Symbol>::copy_from([Symbol::from_slice(b"ab000000")]),
                Buffer::<u8>::copy_from([2]),
                1,
            )
            .is_err()
        );
        assert!(
            FSSTSymbolTable::new_padded(
                Buffer::<Symbol>::full(Symbol::ZERO, FSST_SYMBOL_TABLE_LEN),
                Buffer::<u8>::full(0, FSST_SYMBOL_TABLE_LEN),
                FSST_SYMBOL_TABLE_LEN + 1,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_malformed_symbol_table() {
        let codes_bytes = BufferHandle::new_host(Buffer::<u8>::empty());
        assert!(
            FSSTData::try_new(
                Buffer::<Symbol>::copy_from([Symbol::from_slice(b"ab000000")]),
                Buffer::<u8>::copy_from([2, 2]),
                codes_bytes.clone(),
                0,
            )
            .is_err()
        );
        assert!(
            FSSTData::try_new(
                Buffer::<Symbol>::full(Symbol::from_slice(b"ab000000"), FSST_SYMBOL_TABLE_LEN + 1,),
                Buffer::<u8>::full(2, FSST_SYMBOL_TABLE_LEN + 1),
                codes_bytes,
                0,
            )
            .is_err()
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_fsst_metadata() {
        check_metadata(
            "fsst.metadata",
            &FSSTMetadata {
                uncompressed_lengths_ptype: PType::U64 as i32,
                codes_offsets_ptype: PType::I32 as i32,
            }
            .encode_to_vec(),
        );
    }

    /// The original FSST array stored codes as a VarBinArray child and required that the child
    /// have this encoding. Vortex forbids this kind of introspection, therefore we had to fix
    /// the array to store the compressed offsets and compressed data buffer separately, and only
    /// use VarBinArray to delegate behavior.
    ///
    /// This test manually constructs an old-style FSST array and ensures that it can still be
    /// deserialized.
    #[test]
    fn test_back_compat() -> VortexResult<()> {
        let symbols = Buffer::<Symbol>::copy_from([
            Symbol::from_slice(b"abc00000"),
            Symbol::from_slice(b"defghijk"),
        ]);
        let symbol_lengths = Buffer::<u8>::copy_from([3, 8]);

        let compressor = Compressor::rebuild_from(symbols.as_slice(), symbol_lengths.as_slice());
        let mut ctx = SESSION.create_execution_ctx();
        let input = VarBinViewArray::from_iter_str(["abcabcab", "defghijk"]);
        let fsst_array = fsst_compress(&input.into_array(), &compressor, &mut ctx)?;

        let compressed_codes = fsst_array.codes();

        // There were two buffers:
        // 1. The 8 byte symbols
        // 2. The symbol lengths as u8.
        let buffers = [
            BufferHandle::new_host(symbols.into_byte_buffer()),
            BufferHandle::new_host(symbol_lengths.into_byte_buffer()),
        ];

        // There were 2 children:
        // 1. The compressed codes, stored as a VarBinArray.
        // 2. The uncompressed lengths, stored as a Primitive array.
        let children = vec![
            compressed_codes.into_array(),
            fsst_array.uncompressed_lengths().clone(),
        ];

        let fsst = ArrayPlugin::deserialize(
            &FSST,
            ArrayDeserialization::new(
                vortex_array::ArrayVTable::id(&FSST),
                &DType::Utf8(Nullability::NonNullable),
                2,
                &FSSTMetadata {
                    uncompressed_lengths_ptype: fsst_array
                        .uncompressed_lengths()
                        .dtype()
                        .as_ptype()
                        .into(),
                    // Legacy array did not store this field, use Protobuf default of 0.
                    codes_offsets_ptype: 0,
                }
                .encode_to_vec(),
                &buffers,
                &children.as_slice(),
            ),
            &SESSION,
        )?;

        let decompressed = fsst.execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())?;
        let mask = decompressed
            .validity()?
            .execute_mask(decompressed.len(), &mut ctx)?;
        assert!(mask.value(0));
        assert_eq!(decompressed.bytes_at(0).as_slice(), b"abcabcab".as_ref());
        assert!(mask.value(1));
        assert_eq!(decompressed.bytes_at(1).as_slice(), b"defghijk".as_ref());
        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_validity_child_on_non_nullable_dtype() -> VortexResult<()> {
        let input = VarBinViewArray::from_iter_nullable_str([Some("abcabcab"), None]).into_array();
        let compressor = Compressor::rebuild_from([Symbol::from_slice(b"abc00000")], [3]);
        let fsst =
            fsst_compress(&input, &compressor, &mut SESSION.create_execution_ctx())?.into_array();
        assert_decode_rejects_non_nullable(&fsst, &SESSION)
    }

    #[rstest]
    #[case::negative_interior_offset(&[0i32, -1, 2], false)]
    #[case::unsorted_interior_offset(&[0i32, 3, 2, 4], false)]
    #[case::oob_interior_offset_with_in_bounds_final(&[0i32, 100, 2], false)]
    #[case::negative_leading_offset(&[-1i32, 0, 2], false)]
    #[case::oob_final_offset(&[0i32, 2, 5], false)]
    #[case::chunked_oob_interior_offset_with_in_bounds_final(&[0i32, 100, 2], true)]
    fn test_deserialize_3buf_rejects_corrupt_codes_offsets(
        #[case] raw_offsets: &[i32],
        #[case] chunked: bool,
    ) -> VortexResult<()> {
        let len = raw_offsets.len() - 1;
        let codes_bytes = BufferHandle::new_host(ByteBuffer::copy_from([0xFFu8, b'a', 0xFF, b'b']));
        let symbols = BufferHandle::new_host(ByteBuffer::empty());
        let symbol_lengths = BufferHandle::new_host(ByteBuffer::empty());
        let buffers = [symbols, symbol_lengths, codes_bytes];

        let codes_offsets = if chunked {
            ChunkedArray::from_iter([
                PrimitiveArray::from_iter(raw_offsets[..2].iter().copied()).into_array(),
                PrimitiveArray::from_iter(raw_offsets[2..].iter().copied()).into_array(),
            ])
            .into_array()
        } else {
            PrimitiveArray::from_iter(raw_offsets.iter().copied()).into_array()
        };
        // Attach forged exact statistics to ensure validation inspects raw offset values.
        codes_offsets
            .statistics()
            .set(Stat::IsSorted, Precision::exact(true));
        codes_offsets
            .statistics()
            .set(Stat::Min, Precision::exact(0i32));
        codes_offsets
            .statistics()
            .set(Stat::Max, Precision::exact(2i32));

        let uncompressed_lengths = PrimitiveArray::from_iter(vec![1u32; len]).into_array();
        let children = vec![uncompressed_lengths, codes_offsets];

        let result = ArrayPlugin::deserialize(
            &FSST,
            ArrayDeserialization::new(
                ArrayPlugin::id(&FSST),
                &DType::Binary(Nullability::NonNullable),
                len,
                &FSSTMetadata {
                    uncompressed_lengths_ptype: PType::U32 as i32,
                    codes_offsets_ptype: PType::I32 as i32,
                }
                .encode_to_vec(),
                &buffers,
                &children.as_slice(),
            ),
            &SESSION,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn test_rejects_empty_codes_offsets_with_zero_len() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Binary(Nullability::NonNullable);
        let empty_offsets = PrimitiveArray::empty::<i32>(Nullability::NonNullable).into_array();
        let empty_lengths = PrimitiveArray::empty::<u32>(Nullability::NonNullable).into_array();

        // Direct construction via `FSST::try_new` with an unchecked empty-offsets `VarBinArray`.
        // SAFETY: empty offsets are the invalid input `FSST::try_new` must reject.
        let bad_codes = unsafe {
            VarBinArray::new_unchecked(
                empty_offsets.clone(),
                ByteBuffer::empty(),
                dtype.clone(),
                Validity::NonNullable,
            )
        };
        assert!(
            FSST::try_new(
                dtype.clone(),
                Buffer::empty(),
                Buffer::empty(),
                bad_codes,
                empty_lengths.clone(),
                &mut ctx,
            )
            .is_err()
        );

        // `Array::try_from_parts` -> `FSSTData::validate` -> `FSSTData::validate_parts`.
        let slots = FSSTSlots {
            uncompressed_lengths: empty_lengths.clone(),
            codes_offsets: empty_offsets.clone(),
            codes_validity: None,
        }
        .into_slots();
        let data = FSSTData::try_new(
            Buffer::empty(),
            Buffer::empty(),
            BufferHandle::new_host(ByteBuffer::empty()),
            0,
        )?;
        assert!(
            Array::try_from_parts(ArrayParts::new(FSST, dtype.clone(), 0, data, slots)).is_err()
        );

        // 3-buffer deserialization with empty `codes_offsets` and `len == 0`.
        let empty = BufferHandle::new_host(ByteBuffer::empty());
        let buffers = [empty.clone(), empty.clone(), empty];
        let children = vec![empty_lengths, empty_offsets];
        let metadata = FSSTMetadata {
            uncompressed_lengths_ptype: PType::U32 as i32,
            codes_offsets_ptype: PType::I32 as i32,
        }
        .encode_to_vec();
        assert!(
            ArrayPlugin::deserialize(
                &FSST,
                ArrayDeserialization::new(
                    ArrayPlugin::id(&FSST),
                    &dtype,
                    0,
                    &metadata,
                    &buffers,
                    &children.as_slice(),
                ),
                &SESSION,
            )
            .is_err()
        );

        // 3-buffer deserialization with `len == usize::MAX` must error instead of overflowing.
        assert!(
            ArrayPlugin::deserialize(
                &FSST,
                ArrayDeserialization::new(
                    ArrayPlugin::id(&FSST),
                    &dtype,
                    usize::MAX,
                    &metadata,
                    &buffers,
                    &children.as_slice(),
                ),
                &SESSION,
            )
            .is_err()
        );
        Ok(())
    }
}
