// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Composable lag-1 chunked delta encoding (`fastlanes.chunk_delta`).
//!
//! Each 1,024-value chunk stores one base value (`bases[c] = values[c * 1024]`) and raw
//! wrapping lag-1 deltas (`deltas[i] = values[i].wrapping_sub(values[i - 1])`).
//!
//! Because deltas are kept raw (signed/wrapping) rather than baking Frame-of-Reference shifting
//! into this encoding, the cascade can choose the optimal child encoding per column:
//! `FoR.v2(BitPacked)` for asymmetric deltas, `ZigZag` for symmetric/heavy-tailed deltas,
//! `RunEnd` / `Constant` for constant-step sequences, or `Dict` for discrete steps.
//!
//! Within each 1,024-value chunk, `deltas[c * 1024]` is a don't-care slot set to
//! `deltas[c * 1024 + 1]` (or `0` for 1-element chunks) so that 1,024-element chunk alignment
//! with `FoR.v2` and `BitPacked` is preserved without introducing an artificial `0` outlier at
//! chunk boundaries.

use std::cmp::min;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;

use num_traits::AsPrimitive;
use num_traits::WrappingAdd;
use num_traits::WrappingSub;
use num_traits::Zero;
use prost::Message;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::ProbeState;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_mask::Mask;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_array::vtable::with_empty_buffers;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::FL_CHUNK_SIZE;

/// A [`ChunkDelta`]-encoded Vortex array.
pub type ChunkDeltaArray = Array<ChunkDelta>;

/// Encoding vtable for `fastlanes.chunk_delta`.
#[derive(Clone, Debug)]
pub struct ChunkDelta;

/// Array slots for [`ChunkDelta`].
#[array_slots(ChunkDelta)]
pub struct ChunkDeltaSlots {
    /// One base value per 1,024-value chunk (`NonNullable`, same integer `PType`).
    #[slot(0)]
    pub bases: ArrayRef,
    /// Raw wrapping lag-1 deltas (`NonNullable`, same integer `PType`, 1,024-chunk aligned).
    #[slot(1)]
    pub deltas: ArrayRef,
    /// Optional validity bitmap child when the logical array is nullable and has nulls.
    #[slot(2)]
    pub validity_child: Option<ArrayRef>,
}

/// Array data for [`ChunkDelta`].
#[derive(Clone, Debug)]
pub struct ChunkDeltaData {
    offset: usize,
}

impl ChunkDeltaData {
    /// Sub-chunk offset of the first logical element (`< 1024`).
    pub fn offset(&self) -> usize {
        self.offset
    }
}

impl Display for ChunkDeltaData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "offset: {}", self.offset)
    }
}

impl ArrayHash for ChunkDeltaData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.offset.hash(state);
    }
}

impl ArrayEq for ChunkDeltaData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.offset == other.offset
    }
}

/// Serialized metadata for `fastlanes.chunk_delta`.
///
/// The children are `[bases, deltas]`, followed by `validity` when `has_validity` is set.
#[derive(Clone, prost::Message)]
pub struct ChunkDeltaMetadata {
    /// Length of the `deltas` child array.
    #[prost(uint64, tag = "1")]
    pub deltas_len: u64,
    /// Sub-chunk offset of the first logical value (`< 1024`).
    #[prost(uint32, tag = "2")]
    pub offset: u32,
    /// Whether the children include a validity child after `bases` and `deltas`.
    #[prost(bool, tag = "3")]
    pub has_validity: bool,
}

/// Extension methods for [`ChunkDelta`] arrays.
pub trait ChunkDeltaArrayExt: TypedArrayRef<ChunkDelta> {
    /// Sub-chunk offset of the first logical element.
    fn offset(&self) -> usize {
        self.offset
    }
}

impl<T: TypedArrayRef<ChunkDelta>> ChunkDeltaArrayExt for T {}

fn empty_int_primitive(ptype: PType, validity: Validity) -> PrimitiveArray {
    let nullability = validity.nullability();
    match_each_integer_ptype!(ptype, |T| { PrimitiveArray::empty::<T>(nullability) })
}

impl ChunkDelta {
    /// Construct a validated [`ChunkDeltaArray`].
    pub fn try_new(
        bases: ArrayRef,
        deltas: ArrayRef,
        validity: Validity,
        offset: usize,
        len: usize,
    ) -> VortexResult<ChunkDeltaArray> {
        let dtype = bases.dtype().with_nullability(validity.nullability());
        let data = ChunkDeltaData { offset };
        let slots = ChunkDeltaSlots {
            bases,
            deltas,
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(ChunkDelta, dtype, len, data, slots))
    }

    /// Compress a canonical integer [`PrimitiveArray`] into a [`ChunkDeltaArray`].
    pub fn compress(array: &PrimitiveArray) -> VortexResult<ChunkDeltaArray> {
        vortex_ensure!(
            array.dtype().is_int(),
            "ChunkDelta only supports integer arrays, got {}",
            array.dtype()
        );
        let len = array.len();
        let validity = array.validity()?;
        if len == 0 {
            let empty_bases = empty_int_primitive(array.ptype(), Validity::NonNullable).into_array();
            let empty_deltas =
                empty_int_primitive(array.ptype(), Validity::NonNullable).into_array();
            return Self::try_new(empty_bases, empty_deltas, validity, 0, 0);
        }

        let (bases, deltas) = match_each_integer_ptype!(array.ptype(), |T| {
            compress_typed::<T>(array.as_slice::<T>())
        });
        Self::try_new(bases, deltas, validity, 0, len)
    }
}

fn validate_parts(
    bases: &ArrayRef,
    deltas: &ArrayRef,
    offset: usize,
    dtype: &DType,
    len: usize,
) -> VortexResult<()> {
    vortex_ensure!(dtype.is_int(), "ChunkDelta requires integer dtype");
    vortex_ensure!(
        bases.dtype().is_int() && !bases.dtype().is_nullable(),
        "ChunkDelta bases must be non-nullable integer, got {}",
        bases.dtype()
    );
    vortex_ensure_eq!(
        bases.dtype(),
        deltas.dtype(),
        "ChunkDelta bases and deltas must have identical dtype"
    );
    vortex_ensure_eq!(bases.dtype().as_ptype(), dtype.as_ptype());
    vortex_ensure!(
        offset < FL_CHUNK_SIZE,
        "ChunkDelta offset must be < {FL_CHUNK_SIZE}, got {offset}"
    );
    let expected_chunks = if len == 0 {
        0
    } else {
        (offset + len).div_ceil(FL_CHUNK_SIZE)
    };
    vortex_ensure_eq!(
        bases.len(),
        expected_chunks,
        "ChunkDelta bases length must equal chunk count ({expected_chunks})"
    );
    vortex_ensure!(
        deltas.len() >= offset + len,
        "ChunkDelta deltas length ({}) must be >= offset + len ({})",
        deltas.len(),
        offset + len
    );
    Ok(())
}

fn compress_typed<T: NativePType + WrappingSub>(values: &[T]) -> (ArrayRef, ArrayRef) {
    let len = values.len();
    let num_chunks = len.div_ceil(FL_CHUNK_SIZE);
    let mut bases = BufferMut::<T>::with_capacity(num_chunks);
    let mut deltas = BufferMut::<T>::with_capacity(len);

    for chunk in values.chunks(FL_CHUNK_SIZE) {
        bases.push(chunk[0]);
        if chunk.len() >= 2 {
            let first_delta = chunk[1].wrapping_sub(&chunk[0]);
            // Don't-care slot at chunk start mirrors first_delta so FoR.v2 / Constant / RunEnd
            // never see an artificial 0 outlier at chunk boundaries.
            deltas.push(first_delta);
            deltas.push(first_delta);
            for w in chunk[1..].windows(2) {
                deltas.push(w[1].wrapping_sub(&w[0]));
            }
        } else {
            deltas.push(T::zero());
        }
    }

    (
        PrimitiveArray::new(bases.freeze(), Validity::NonNullable).into_array(),
        PrimitiveArray::new(deltas.freeze(), Validity::NonNullable).into_array(),
    )
}

fn decompress_typed<T: NativePType + WrappingAdd>(
    bases: &[T],
    deltas: &[T],
    offset: usize,
    len: usize,
) -> BufferMut<T> {
    let mut out = BufferMut::<T>::with_capacity(len);
    if len == 0 {
        return out;
    }
    let end_pos = offset + len;
    let num_chunks = end_pos.div_ceil(FL_CHUNK_SIZE);
    for (c, &base) in bases.iter().enumerate().take(num_chunks) {
        let chunk_start = c * FL_CHUNK_SIZE;
        let chunk_end = min(chunk_start + FL_CHUNK_SIZE, end_pos);
        let mut acc = base;
        if c == 0 && offset > 0 {
            for (idx, &d) in deltas[1..chunk_end].iter().enumerate() {
                acc = acc.wrapping_add(&d);
                if idx + 1 >= offset {
                    out.push(acc);
                }
            }
        } else {
            out.push(acc);
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                out.push(acc);
            }
        }
    }
    out
}

fn decode_chunk(
    array: ArrayView<'_, ChunkDelta>,
    chunk: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let bases = array
        .bases()
        .slice(chunk..chunk + 1)?
        .execute::<PrimitiveArray>(ctx)?;
    let chunk_start = chunk * FL_CHUNK_SIZE;
    let chunk_end = min(chunk_start + FL_CHUNK_SIZE, array.deltas().len());
    let deltas = array
        .deltas()
        .slice(chunk_start..chunk_end)?
        .execute::<PrimitiveArray>(ctx)?;
    let buf = match_each_integer_ptype!(bases.ptype(), |T| {
        let out = decompress_typed::<T>(
            bases.as_slice::<T>(),
            deltas.as_slice::<T>(),
            0,
            chunk_end - chunk_start,
        );
        PrimitiveArray::new(out.freeze(), Validity::NonNullable)
    });
    Ok(buf)
}

/// Probe state for repeated scalar accesses on [`ChunkDelta`].
#[derive(Default)]
pub struct ChunkDeltaProbeState {
    chunk: Option<(usize, PrimitiveArray)>,
    probed_chunk: Option<usize>,
}

fn value_at(array: ArrayView<'_, ChunkDelta>, decoded: &PrimitiveArray, within: usize) -> Scalar {
    let pval = match_each_integer_ptype!(decoded.ptype(), |T| {
        PValue::from(decoded.as_slice::<T>()[within])
    });
    Scalar::primitive_value(pval, decoded.ptype(), array.dtype().nullability())
}

fn probe_single(
    array: ArrayView<'_, ChunkDelta>,
    chunk: usize,
    within: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let base_scalar = array.bases().execute_scalar(chunk, ctx)?;
    if within == 0 {
        return Ok(if array.dtype().is_nullable() {
            base_scalar.into_nullable()
        } else {
            base_scalar
        });
    }
    let chunk_start = chunk * FL_CHUNK_SIZE;
    let slice = array
        .deltas()
        .slice((chunk_start + 1)..(chunk_start + within + 1))?
        .execute::<PrimitiveArray>(ctx)?;
    let pval = match_each_integer_ptype!(slice.ptype(), |T| {
        let mut acc: T = base_scalar
            .as_primitive()
            .typed_value::<T>()
            .unwrap_or_else(T::zero);
        for &d in slice.as_slice::<T>() {
            acc = acc.wrapping_add(d);
        }
        PValue::from(acc)
    });
    Ok(Scalar::primitive_value(
        pval,
        slice.ptype(),
        array.dtype().nullability(),
    ))
}

impl OperationsVTable<ChunkDelta> for ChunkDelta {
    type ProbeState = ChunkDeltaProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, ChunkDelta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if !state.is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let pos = array.offset() + index;
        let chunk = pos / FL_CHUNK_SIZE;
        let within = pos % FL_CHUNK_SIZE;
        match state.retained() {
            Some(retained) => {
                if let Some((cached, decoded)) = &retained.chunk
                    && *cached == chunk
                {
                    return Ok(value_at(array, decoded, within));
                }
                if retained.probed_chunk != Some(chunk) {
                    retained.probed_chunk = Some(chunk);
                    return probe_single(array, chunk, within, ctx);
                }
                let decoded = &retained
                    .chunk
                    .insert((chunk, decode_chunk(array, chunk, ctx)?))
                    .1;
                Ok(value_at(array, decoded, within))
            }
            None => probe_single(array, chunk, within, ctx),
        }
    }

    fn scalar_at(
        array: ArrayView<'_, ChunkDelta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl ValidityVTable<ChunkDelta> for ChunkDelta {
    fn validity(array: ArrayView<'_, ChunkDelta>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

impl SliceReduce for ChunkDelta {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = array.validity()?.slice(range.clone())?;
        if range.is_empty() {
            let empty_bases = array.bases().slice(0..0)?;
            let empty_deltas = array.deltas().slice(0..0)?;
            return Ok(Some(
                ChunkDelta::try_new(empty_bases, empty_deltas, validity, 0, 0)?.into_array(),
            ));
        }
        let physical_start = range.start + array.offset();
        let physical_stop = range.end + array.offset();

        let start_chunk = physical_start / FL_CHUNK_SIZE;
        let stop_chunk = physical_stop.div_ceil(FL_CHUNK_SIZE);

        let new_bases = array
            .bases()
            .slice(min(start_chunk, array.bases().len())..min(stop_chunk, array.bases().len()))?;
        let new_deltas = array.deltas().slice(
            min(start_chunk * FL_CHUNK_SIZE, array.deltas().len())
                ..min(physical_stop, array.deltas().len()),
        )?;

        Ok(Some(
            ChunkDelta::try_new(
                new_bases,
                new_deltas,
                validity,
                physical_start % FL_CHUNK_SIZE,
                range.len(),
            )?
            .into_array(),
        ))
    }
}

impl VTable for ChunkDelta {
    type TypedArrayData = ChunkDeltaData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("fastlanes.chunk_delta");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let view = ChunkDeltaSlotsView::from_slots(slots);
        validate_parts(view.bases, view.deltas, data.offset, dtype, len)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("ChunkDeltaArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        ChunkDeltaSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let len = array.len();
        let validity = array.validity()?;
        if len == 0 {
            return Ok(ExecutionResult::done(
                empty_int_primitive(array.dtype().as_ptype(), validity).into_array(),
            ));
        }
        let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
        let deltas = array.deltas().clone().execute::<PrimitiveArray>(ctx)?;
        let offset = array.offset();

        let prim = match_each_integer_ptype!(bases.ptype(), |T| {
            let out =
                decompress_typed::<T>(bases.as_slice::<T>(), deltas.as_slice::<T>(), offset, len);
            PrimitiveArray::new(out.freeze(), validity)
        });
        Ok(ExecutionResult::done(prim.into_array()))
    }
}

impl ArrayPlugin for ChunkDelta {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(array.encoding_id(), ArrayPlugin::id(self));
        let array = array.as_::<ChunkDelta>();
        let metadata = ChunkDeltaMetadata {
            deltas_len: array.deltas().len() as u64,
            offset: u32::try_from(array.offset())?,
            has_validity: array.validity_child().is_some(),
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array.array(),
            metadata,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(parts.serialized_id, ArrayPlugin::id(self));
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        vortex_ensure!(buffers.is_empty(), "ChunkDelta expects 0 buffers");
        let metadata = ChunkDeltaMetadata::decode(metadata)?;
        let required_children = 2 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required_children,
            "ChunkDelta expects at least {required_children} children, got {}",
            children.len()
        );
        vortex_ensure!(dtype.is_int(), "ChunkDelta requires integer dtype");
        let child_dtype = DType::Primitive(dtype.as_ptype(), NonNullable);
        let offset = usize::try_from(metadata.offset)?;
        let expected_chunks = if len == 0 {
            0
        } else {
            (offset + len).div_ceil(FL_CHUNK_SIZE)
        };
        let deltas_len = usize::try_from(metadata.deltas_len)?;
        let bases = children.get(0, &child_dtype, expected_chunks)?;
        let deltas = children.get(1, &child_dtype, deltas_len)?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(2, &DType::Bool(NonNullable), len)?)
        } else if dtype.is_nullable() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        Ok(ChunkDelta::try_new(bases, deltas, validity, offset, len)?.into_array())
    }
}

impl FilterKernel for ChunkDelta {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Mask::Values(vals) = mask else {
            return Ok(None);
        };
        let true_count = vals.true_count();
        if true_count == 0 || true_count >= array.len() / 2 {
            return Ok(None);
        }

        let indices = vals.indices();
        let offset = array.offset();
        let validity = array.validity()?.filter(mask)?;
        let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;

        let prim = match_each_integer_ptype!(bases.ptype(), |T| {
            let out = filter_chunk_delta::<T>(array, bases.as_slice::<T>(), offset, indices, ctx)?;
            PrimitiveArray::new(out, validity).into_array()
        });
        Ok(Some(prim))
    }
}

fn filter_chunk_delta<T: NativePType + WrappingAdd>(
    array: ArrayView<'_, ChunkDelta>,
    bases: &[T],
    offset: usize,
    indices: &[usize],
    ctx: &mut ExecutionCtx,
) -> VortexResult<vortex_buffer::Buffer<T>> {
    let mut out = BufferMut::<T>::with_capacity(indices.len());
    let deltas_arr = array.deltas();

    // Count how many 1,024-value chunks are touched so we only slice per-chunk when truly sparse.
    let mut touched_chunks = 0usize;
    let mut last_chunk = usize::MAX;
    for &row in indices {
        let c = (offset + row) / FL_CHUNK_SIZE;
        if c != last_chunk {
            touched_chunks += 1;
            last_chunk = c;
        }
    }

    if touched_chunks * 4 <= bases.len() {
        let mut pos = 0usize;
        while pos < indices.len() {
            let first_abs = offset + indices[pos];
            let chunk_idx = first_abs / FL_CHUNK_SIZE;
            let chunk_start = chunk_idx * FL_CHUNK_SIZE;
            let chunk_limit = chunk_start + FL_CHUNK_SIZE;

            let mut end = pos + 1;
            while end < indices.len() && (offset + indices[end]) < chunk_limit {
                end += 1;
            }
            let last_in_chunk = (offset + indices[end - 1]) - chunk_start;

            let mut acc = bases[chunk_idx];
            let mut cur_in_chunk = 0usize;
            if last_in_chunk == 0 {
                for _ in pos..end {
                    out.push(acc);
                }
            } else {
                let chunk_deltas = deltas_arr
                    .slice(chunk_start..(chunk_start + last_in_chunk + 1))?
                    .execute::<PrimitiveArray>(ctx)?;
                let dslice = chunk_deltas.as_slice::<T>();
                for &row in &indices[pos..end] {
                    let target = (offset + row) - chunk_start;
                    while cur_in_chunk < target {
                        cur_in_chunk += 1;
                        acc = acc.wrapping_add(&dslice[cur_in_chunk]);
                    }
                    out.push(acc);
                }
            }
            pos = end;
        }
    } else {
        // Many chunks are touched: decode `deltas` once and only prefix-sum touched chunks.
        let all_deltas = deltas_arr.clone().execute::<PrimitiveArray>(ctx)?;
        let dslice = all_deltas.as_slice::<T>();
        let mut pos = 0usize;
        while pos < indices.len() {
            let first_abs = offset + indices[pos];
            let chunk_idx = first_abs / FL_CHUNK_SIZE;
            let chunk_start = chunk_idx * FL_CHUNK_SIZE;
            let chunk_limit = chunk_start + FL_CHUNK_SIZE;

            let mut end = pos + 1;
            while end < indices.len() && (offset + indices[end]) < chunk_limit {
                end += 1;
            }

            let mut acc = bases[chunk_idx];
            let mut cur_in_chunk = 0usize;
            for &row in &indices[pos..end] {
                let target = (offset + row) - chunk_start;
                while cur_in_chunk < target {
                    cur_in_chunk += 1;
                    acc = acc.wrapping_add(&dslice[chunk_start + cur_in_chunk]);
                }
                out.push(acc);
            }
            pos = end;
        }
    }

    Ok(out.freeze())
}

impl TakeExecute for ChunkDelta {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if indices.len() >= array.len() / 2 {
            return Ok(None);
        }
        let idx_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        if !idx_prim.all_valid(ctx)? {
            return Ok(None);
        }
        let idx_usize: Vec<usize> = match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
            idx_prim
                .as_slice::<I>()
                .iter()
                .map(|&v| AsPrimitive::<usize>::as_(v))
                .collect()
        });
        let validity = array.validity()?.take(indices)?;
        if idx_usize.is_empty() {
            return Ok(Some(
                empty_int_primitive(array.dtype().as_ptype(), validity).into_array(),
            ));
        }

        // Fast path when indices are monotonically non-decreasing (the common case for
        // `PatchedSumKernel` and sorted filters): reuse `filter_chunk_delta` directly!
        let is_sorted = idx_usize.windows(2).all(|w| w[0] <= w[1]);
        if !is_sorted {
            return Ok(None);
        }

        let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
        let offset = array.offset();
        let prim = match_each_integer_ptype!(bases.ptype(), |T| {
            let out = filter_chunk_delta::<T>(array, bases.as_slice::<T>(), offset, &idx_usize, ctx)?;
            PrimitiveArray::new(out, validity).into_array()
        });
        Ok(Some(prim))
    }
}

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Slice,
        ChunkDelta,
        const { &SliceReduceAdaptor(ChunkDelta) },
    );
    kernels.register_execute_parent_kernel(
        Filter.id(),
        ChunkDelta,
        FilterExecuteAdaptor(ChunkDelta),
    );
    kernels.register_execute_parent_kernel(
        VTable::id(&Dict),
        ChunkDelta,
        TakeExecuteAdaptor(ChunkDelta),
    );
}

