// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`PivcoFsst`]: FSST-compressed strings whose code bytes are a [`Pivco`] child.
//!
//! FSST replaces common substrings with one-byte codes but stores the codes as raw bytes. The
//! codes are far from uniform, so [`PivcoFsst`] keeps FSST's symbol table and codes them with
//! PIVCO-Huffman, which removes most of the remaining order-0 redundancy. Reads decode the code
//! bytes and hand them to FSST.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use fsst::Symbol;
use num_traits::AsPrimitive;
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
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbin::VarBinArraySlotsExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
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
use vortex_fsst::FSST;
use vortex_fsst::FSSTArray;
use vortex_fsst::FSSTArrayExt;
use vortex_fsst::FSSTArraySlotsExt;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;
use vortex_session::registry::CachedId;

use crate::ByteOptions;
use crate::Pivco;

pub(crate) fn widen_offsets(
    offsets: &ArrayRef,
    bytes_len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<usize>> {
    let offsets = offsets.clone().execute::<PrimitiveArray>(ctx)?;
    let widened: Vec<usize> = match_each_integer_ptype!(offsets.ptype(), |P| {
        offsets
            .as_slice::<P>()
            .iter()
            .map(|&v| {
                let v: i128 = v.as_();
                usize::try_from(v).map_err(|_| vortex_err!("PivcoFsst offset {v} out of range"))
            })
            .collect::<VortexResult<_>>()?
    });
    let (Some(&first), Some(&last)) = (widened.first(), widened.last()) else {
        vortex_bail!("PivcoFsst offsets must not be empty");
    };
    vortex_ensure!(widened.is_sorted(), "PivcoFsst offsets must not decrease");
    vortex_ensure!(
        first <= last && last <= bytes_len,
        "PivcoFsst offset {last} exceeds the {bytes_len} bytes of its bytes child"
    );
    Ok(widened)
}

mod compute;
mod plugin;
#[cfg(test)]
mod tests;

/// The serialized and in-memory [`ArrayId`] of [`PivcoFsst`] (`"vortex.pivco_fsst"`).
pub fn pivco_fsst_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.pivco_fsst");
    *ID
}

/// Index of the code bytes slot.
const CODES_BYTES_SLOT: usize = 0;
/// Index of the code offsets slot.
const CODES_OFFSETS_SLOT: usize = 1;
/// Index of the uncompressed lengths slot.
const UNCOMPRESSED_LENGTHS_SLOT: usize = 2;
/// Index of the optional validity slot.
const VALIDITY_SLOT: usize = 3;
const SLOT_COUNT: usize = 4;
const SLOT_NAMES: [&str; SLOT_COUNT] = [
    "codes_bytes",
    "codes_offsets",
    "uncompressed_lengths",
    "validity",
];

/// Serialized protobuf metadata for a [`PivcoFsstArray`].
///
/// Buffers are FSST's symbols and symbol lengths. Children are, in order, the `u8` code bytes, the
/// code offsets, the uncompressed lengths and, when `has_validity` is set, the validity.
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct PivcoFsstMetadata {
    /// Length of the code bytes child.
    #[prost(uint64, tag = "1")]
    pub codes_len: u64,
    /// PType of the code offsets child.
    #[prost(enumeration = "PType", tag = "2")]
    pub codes_offsets_ptype: i32,
    /// PType of the uncompressed lengths child.
    #[prost(enumeration = "PType", tag = "3")]
    pub uncompressed_lengths_ptype: i32,
    /// Whether a validity child follows the uncompressed lengths.
    #[prost(bool, tag = "4")]
    pub has_validity: bool,
}

/// A [`PivcoFsst`]-encoded Vortex array.
pub type PivcoFsstArray = Array<PivcoFsst>;

/// Marker struct for the `vortex.pivco_fsst` encoding.
#[derive(Clone, Debug)]
pub struct PivcoFsst;

/// FSST's symbol table; the codes are in the children.
#[derive(Clone, Debug)]
pub struct PivcoFsstData {
    symbols: Buffer<Symbol>,
    symbol_lengths: Buffer<u8>,
}

impl PivcoFsstData {
    /// Constructs the symbol table, checking that `symbols` and `symbol_lengths` match.
    pub fn try_new(symbols: Buffer<Symbol>, symbol_lengths: Buffer<u8>) -> VortexResult<Self> {
        vortex_ensure_eq!(
            symbols.len(),
            symbol_lengths.len(),
            "PivcoFsst symbols and symbol_lengths lengths"
        );
        vortex_ensure!(
            symbols.len() <= 255,
            "PivcoFsst has {} symbols, more than FSST's 255",
            symbols.len()
        );
        Ok(Self {
            symbols,
            symbol_lengths,
        })
    }

    /// FSST's symbols.
    pub fn symbols(&self) -> &Buffer<Symbol> {
        &self.symbols
    }

    /// FSST's symbol lengths.
    pub fn symbol_lengths(&self) -> &Buffer<u8> {
        &self.symbol_lengths
    }
}

impl Display for PivcoFsstData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "symbols: {}", self.symbols.len())
    }
}

impl ArrayHash for PivcoFsstData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.symbols.iter().for_each(|s| s.to_u64().hash(state));
        self.symbol_lengths.as_slice().hash(state);
    }
}

impl ArrayEq for PivcoFsstData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.symbol_lengths.as_slice() == other.symbol_lengths.as_slice()
            && self
                .symbols
                .iter()
                .zip(other.symbols.iter())
                .all(|(a, b)| a.to_u64() == b.to_u64())
    }
}

/// Typed accessors for `ArrayView<'_, PivcoFsst>`.
pub trait PivcoFsstArrayExt {
    /// The `u8` code bytes of all rows back to back.
    fn codes_bytes(&self) -> &ArrayRef;
    /// `len + 1` non-nullable integer row boundaries into the code bytes.
    fn codes_offsets(&self) -> &ArrayRef;
    /// The integer byte length of every row once decompressed.
    fn uncompressed_lengths(&self) -> &ArrayRef;
    /// The validity child, if any.
    fn validity_child(&self) -> Option<&ArrayRef>;
}

impl PivcoFsstArrayExt for ArrayView<'_, PivcoFsst> {
    fn codes_bytes(&self) -> &ArrayRef {
        required_slot(self.slots(), CODES_BYTES_SLOT)
    }

    fn codes_offsets(&self) -> &ArrayRef {
        required_slot(self.slots(), CODES_OFFSETS_SLOT)
    }

    fn uncompressed_lengths(&self) -> &ArrayRef {
        required_slot(self.slots(), UNCOMPRESSED_LENGTHS_SLOT)
    }

    fn validity_child(&self) -> Option<&ArrayRef> {
        self.slots()[VALIDITY_SLOT].as_ref()
    }
}

fn required_slot(slots: &[Option<ArrayRef>], idx: usize) -> &ArrayRef {
    slots[idx]
        .as_ref()
        .unwrap_or_else(|| vortex_panic!("PivcoFsstArray {} slot is empty", SLOT_NAMES[idx]))
}

/// Kept rows whose code bytes start within this many bytes of the previous span's end share
/// its decode.
const GATHER_GAP: usize = 16 * 1024;

impl PivcoFsst {
    /// Constructs a validated [`PivcoFsstArray`] from FSST's symbol table and its children.
    pub fn try_new(
        dtype: DType,
        data: PivcoFsstData,
        codes_bytes: ArrayRef,
        codes_offsets: ArrayRef,
        uncompressed_lengths: ArrayRef,
        validity: Validity,
    ) -> VortexResult<PivcoFsstArray> {
        let len = uncompressed_lengths.len();
        let slots = vec![
            Some(codes_bytes),
            Some(codes_offsets),
            Some(uncompressed_lengths),
            validity_to_child(&validity, len),
        ];
        Array::try_from_parts(ArrayParts::new(PivcoFsst, dtype, len, data, slots.into()))
    }

    /// FSST-compresses a `Utf8` or `Binary` array and splits the result into the symbol table,
    /// the raw code bytes, the code offsets, the uncompressed lengths and the validity, for the
    /// caller to code further.
    pub fn split(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<PivcoFsstParts> {
        let compressor = fsst_train_compressor(array, ctx)?;
        let fsst = fsst_compress(array, &compressor, ctx)?;
        let codes = fsst.codes();
        Ok(PivcoFsstParts {
            dtype: fsst.dtype().clone(),
            data: PivcoFsstData::try_new(
                Buffer::copy_from(fsst.symbols()),
                Buffer::copy_from(fsst.symbol_lengths()),
            )?,
            codes_bytes: PrimitiveArray::new(
                Buffer::<u8>::from_byte_buffer(codes.bytes().clone()),
                Validity::NonNullable,
            ),
            codes_offsets: codes.offsets().clone(),
            uncompressed_lengths: fsst.uncompressed_lengths().clone(),
            validity: codes.validity()?,
        })
    }

    /// FSST-compresses a `Utf8` or `Binary` array and codes its code bytes with [`Pivco`].
    pub fn encode(
        array: &ArrayRef,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoFsstArray> {
        let parts = Self::split(array, ctx)?;
        let codes_bytes =
            Pivco::encode_with_options(parts.codes_bytes.as_view(), opts, ctx)?.into_array();
        Self::try_new(
            parts.dtype,
            parts.data,
            codes_bytes,
            parts.codes_offsets,
            parts.uncompressed_lengths,
            parts.validity,
        )
    }

    /// Rebuilds the FSST array the codes came from, decoding the code bytes.
    ///
    /// Decoding the codes is far cheaper than decompressing the strings, so the kernels rebuild
    /// FSST and run its kernels on the compressed codes. A slice decodes only the code bytes its
    /// rows span.
    pub(crate) fn to_fsst(
        array: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<FSSTArray> {
        let codes_bytes = array.codes_bytes();
        let offsets = array.codes_offsets();
        let first = usize::try_from(&offsets.execute_scalar(0, ctx)?)?;
        let last = usize::try_from(&offsets.execute_scalar(array.len(), ctx)?)?;
        let (codes_bytes, offsets) = if first == 0 && last == codes_bytes.len() {
            (codes_bytes.clone(), offsets.clone())
        } else {
            let rebased: Buffer<u64> = widen_offsets(offsets, codes_bytes.len(), ctx)?
                .into_iter()
                .map(|offset| (offset - first) as u64)
                .collect();
            (
                codes_bytes.slice(first..last)?,
                PrimitiveArray::new(rebased, Validity::NonNullable).into_array(),
            )
        };
        let codes_bytes = codes_bytes
            .execute::<PrimitiveArray>(ctx)?
            .into_buffer::<u8>()
            .into_byte_buffer();
        let validity = child_to_validity(array.validity_child(), array.dtype().nullability());
        Self::fsst_from_codes(
            array,
            codes_bytes,
            offsets,
            array.uncompressed_lengths().clone(),
            validity,
            ctx,
        )
    }

    /// Rebuilds FSST over only `rows`, decoding just the code bytes of those rows.
    pub(crate) fn gather_fsst(
        array: ArrayView<'_, Self>,
        rows: &[usize],
        uncompressed_lengths: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<FSSTArray> {
        let codes_bytes = array.codes_bytes();
        let offsets = widen_offsets(array.codes_offsets(), codes_bytes.len(), ctx)?;
        let mut new_offsets = BufferMut::<u64>::with_capacity(rows.len() + 1);
        new_offsets.push(0);
        let mut codes = ByteBufferMut::empty();
        // Rows whose code bytes lie close together share one decode of the span covering them.
        let mut i = 0;
        while i < rows.len() {
            let span_start = offsets[rows[i]];
            let mut span_end = offsets[rows[i] + 1];
            let mut j = i + 1;
            while j < rows.len() && (span_start..=span_end + GATHER_GAP).contains(&offsets[rows[j]])
            {
                span_end = span_end.max(offsets[rows[j] + 1]);
                j += 1;
            }
            let span = codes_bytes
                .slice(span_start..span_end)?
                .execute::<PrimitiveArray>(ctx)?;
            let span = span.as_slice::<u8>();
            for &row in &rows[i..j] {
                codes.extend_from_slice(
                    &span[offsets[row] - span_start..offsets[row + 1] - span_start],
                );
                new_offsets.push(codes.len() as u64);
            }
            i = j;
        }
        let codes = codes.freeze();
        Self::fsst_from_codes(
            array,
            codes,
            PrimitiveArray::new(new_offsets.freeze(), Validity::NonNullable).into_array(),
            uncompressed_lengths,
            validity,
            ctx,
        )
    }

    fn fsst_from_codes(
        array: ArrayView<'_, Self>,
        codes_bytes: ByteBuffer,
        codes_offsets: ArrayRef,
        uncompressed_lengths: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<FSSTArray> {
        let nullability = validity.nullability();
        let dtype = array.dtype().with_nullability(nullability);
        let codes = VarBinArray::try_new(
            codes_offsets,
            codes_bytes,
            DType::Binary(nullability),
            validity,
            ctx,
        )?;
        FSST::try_new(
            dtype,
            array.data().symbols.clone(),
            array.data().symbol_lengths.clone(),
            codes,
            uncompressed_lengths,
            ctx,
        )
    }
}

/// An array split by [`PivcoFsst::split`], before its children are coded.
#[derive(Debug)]
pub struct PivcoFsstParts {
    /// The dtype of the array.
    pub dtype: DType,
    /// FSST's symbol table.
    pub data: PivcoFsstData,
    /// The raw code bytes of all rows back to back.
    pub codes_bytes: PrimitiveArray,
    /// `len + 1` row boundaries into the code bytes.
    pub codes_offsets: ArrayRef,
    /// The byte length of every row once decompressed.
    pub uncompressed_lengths: ArrayRef,
    /// The validity of the array.
    pub validity: Validity,
}

impl VTable for PivcoFsst {
    type TypedArrayData = PivcoFsstData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        pivco_fsst_id()
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
            "PivcoFsstArray requires a Utf8 or Binary dtype, got {dtype}"
        );
        vortex_ensure_eq!(slots.len(), SLOT_COUNT, "PivcoFsstArray slot count");
        let child = |idx: usize| {
            slots[idx]
                .as_ref()
                .ok_or_else(|| vortex_err!("PivcoFsstArray is missing {}", SLOT_NAMES[idx]))
        };
        vortex_ensure_eq!(
            child(CODES_BYTES_SLOT)?.dtype(),
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            "PivcoFsstArray code bytes must be non-nullable u8"
        );
        let offsets = child(CODES_OFFSETS_SLOT)?;
        vortex_ensure!(
            offsets.dtype().is_int() && !offsets.dtype().is_nullable(),
            "PivcoFsstArray code offsets must be non-nullable integers, got {}",
            offsets.dtype()
        );
        vortex_ensure_eq!(offsets.len(), len + 1, "PivcoFsstArray code offsets length");
        let lengths = child(UNCOMPRESSED_LENGTHS_SLOT)?;
        vortex_ensure!(
            lengths.dtype().is_int() && !lengths.dtype().is_nullable(),
            "PivcoFsstArray uncompressed lengths must be non-nullable integers, got {}",
            lengths.dtype()
        );
        vortex_ensure_eq!(
            lengths.len(),
            len,
            "PivcoFsstArray uncompressed lengths length"
        );
        let validity = child_to_validity(slots[VALIDITY_SLOT].as_ref(), dtype.nullability());
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(validity_len, len, "PivcoFsstArray validity length");
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        2
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => BufferHandle::new_host(array.data().symbols.clone().into_byte_buffer()),
            1 => BufferHandle::new_host(array.data().symbol_lengths.clone().into_byte_buffer()),
            _ => vortex_panic!("PivcoFsstArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("symbols".to_string()),
            1 => Some("symbol_lengths".to_string()),
            _ => None,
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        let [symbols, symbol_lengths] = buffers else {
            vortex_bail!("PivcoFsstArray expects 2 buffers, got {}", buffers.len());
        };
        let data = PivcoFsstData::try_new(
            Buffer::from_byte_buffer(symbols.clone().try_to_host_sync()?),
            Buffer::from_byte_buffer(symbol_lengths.clone().try_to_host_sync()?),
        )?;
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        SLOT_NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let fsst = Self::to_fsst(array.as_view(), ctx)?.into_array();
        Ok(ExecutionResult::done(fsst.execute::<VarBinViewArray>(ctx)?))
    }
}

impl ValidityVTable<PivcoFsst> for PivcoFsst {
    fn validity(array: ArrayView<'_, PivcoFsst>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<PivcoFsst> for PivcoFsst {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, PivcoFsst>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::to_fsst(array, ctx)?
            .into_array()
            .execute_scalar(index, ctx)
    }
}
