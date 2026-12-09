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
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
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
use vortex_array::arrays::slice::SliceArraySlotsExt;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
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

use crate::BitPackedArrayExt;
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

/// L1-resident `Sum`, `Max`, and `Min` kernel for [`ChunkDelta`].
///
/// Prefix-sums each 1,024-value chunk in registers without allocating a full decoded
/// `PrimitiveArray`.
#[derive(Debug)]
pub(crate) struct ChunkDeltaAggregateKernel;

impl DynAggregateKernel for ChunkDeltaAggregateKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(array) = batch.as_opt::<ChunkDelta>() else {
            return Ok(None);
        };

        let ptype = batch.dtype().as_ptype();
        let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;

        if aggregate_fn.is::<Sum>() {
            if validity.all_false() {
                let zero = if ptype.is_unsigned_int() {
                    Scalar::primitive(0u64, Nullability::Nullable)
                } else {
                    Scalar::primitive(0i64, Nullability::Nullable)
                };
                return Ok(Some(zero));
            }
            let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
            let offset = array.offset();
            let len = array.len();

            // Fused zero-allocation L1 path when `deltas` is `ZigZag(BitPacked(global))` on `i64`:
            // unpacks each 1,024-value BitPacked chunk onto the stack, applies patches in-place,
            // zigzag-decodes in registers, and evaluates `L * base + sum((L - i) * d[i])` without
            // allocating a full `deltas: PrimitiveArray<i64>`!
            if ptype == PType::I64
                && matches!(validity, Mask::AllTrue(_))
                && offset == 0
                && let Some(fused) = try_sum_fused_zigzag_bp_i64(
                    bases.as_slice::<i64>(),
                    array.deltas(),
                    len,
                    ctx,
                )?
            {
                return Ok(Some(fused));
            }

            let deltas = array.deltas().clone().execute::<PrimitiveArray>(ctx)?;
            let res = match ptype {
                PType::U8 => sum_cd_unsigned::<u8>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::U16 => sum_cd_unsigned::<u16>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::U32 => sum_cd_unsigned::<u32>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::U64 => sum_cd_unsigned::<u64>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::I8 => sum_cd_signed::<i8>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::I16 => sum_cd_signed::<i16>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::I32 => sum_cd_signed::<i32>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                PType::I64 => sum_cd_signed::<i64>(bases.as_slice(), deltas.as_slice(), offset, len, &validity),
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }

        if aggregate_fn.is::<Max>() || aggregate_fn.is::<Min>() {
            if validity.all_false() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let is_max = aggregate_fn.is::<Max>();
            let bases = array.bases().clone().execute::<PrimitiveArray>(ctx)?;
            let deltas = array.deltas().clone().execute::<PrimitiveArray>(ctx)?;
            let offset = array.offset();
            let len = array.len();
            let res = match_each_integer_ptype!(ptype, |T| {
                minmax_cd::<T>(bases.as_slice(), deltas.as_slice(), offset, len, &validity, is_max)
            });
            return Ok(Some(res));
        }

        Ok(None)
    }
}

fn try_sum_fused_zigzag_bp_i64(
    bases: &[i64],
    deltas_arr: &ArrayRef,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    // Peel any lazy `Slice` wrappers around `ZigZag` or `BitPacked` so we can fuse directly!
    let mut slice_start = 0usize;
    let mut cur_deltas = deltas_arr.clone();
    while let Some(sl) = cur_deltas.as_opt::<Slice>() {
        slice_start += sl.slice_range().start;
        cur_deltas = sl.child().clone();
    }
    if cur_deltas.encoding_id().as_ref() != "vortex.zigzag" {
        return Ok(None);
    }
    let children = cur_deltas.children();
    let Some(mut encoded_child) = children.first().cloned() else {
        return Ok(None);
    };
    while let Some(sl) = encoded_child.as_opt::<Slice>() {
        slice_start += sl.slice_range().start;
        encoded_child = sl.child().clone();
    }
    let Some(bp_view) = encoded_child.as_opt::<crate::BitPacked>() else {
        return Ok(None);
    };
    if !bp_view.bit_widths().is_global() {
        return Ok(None);
    }
    // Apply the accumulated slice directly to BitPacked (O(1) zero-copy slice!)
    let sliced_bp_arr = if slice_start > 0 || bp_view.len() != len {
        let Some(reduced) = <crate::BitPacked as SliceReduce>::slice(
            bp_view,
            slice_start..(slice_start + len),
        )?
        else {
            return Ok(None);
        };
        reduced
    } else {
        encoded_child
    };
    let Some(bp) = sliced_bp_arr.as_opt::<crate::BitPacked>() else {
        return Ok(None);
    };
    let patches = if let Some(p) = bp.patches() {
        let p_offset = p.offset();
        let idx_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let idxs: Vec<usize> = match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
            idx_prim
                .as_slice::<I>()
                .iter()
                .map(|&v| AsPrimitive::<usize>::as_(v) - p_offset)
                .collect()
        });
        let vals = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        Some((idxs, vals))
    } else {
        None
    };

    let mut scratch = [const { std::mem::MaybeUninit::<u64>::uninit() }; FL_CHUNK_SIZE];
    let mut iter = bp.unpacked_chunks::<u64>(&mut scratch)?;
    if iter.initial().is_some() {
        return Ok(None);
    }

    let mut sum: i64 = 0;
    let mut patch_cursor = 0usize;
    let mut c = 0usize;
    let d_limit = 1u64 << 42;
    let b_limit = 1u64 << 52;

    let mut process_chunk = |chunk: &mut [u64], chunk_idx: usize, chunk_len: usize| -> Option<()> {
        let range_start = chunk_idx * FL_CHUNK_SIZE;
        let range_end = range_start + chunk_len;
        if let Some((ref idxs, ref vals)) = patches {
            let vslice = vals.as_slice::<u64>();
            while patch_cursor < idxs.len() && idxs[patch_cursor] < range_start {
                patch_cursor += 1;
            }
            while patch_cursor < idxs.len() && idxs[patch_cursor] < range_end {
                chunk[idxs[patch_cursor] - range_start] = vslice[patch_cursor];
                patch_cursor += 1;
            }
        }
        let b_i64 = bases[chunk_idx];
        if b_i64.unsigned_abs() < b_limit {
            let mut wsum: i64 = 0;
            let mut mag_or: u64 = 0;
            let mut weight = (chunk_len as i64) - 1;
            for &u in &chunk[1..chunk_len] {
                let di = ((u >> 1) as i64) ^ (-((u & 1) as i64));
                wsum = wsum.wrapping_add(weight.wrapping_mul(di));
                mag_or |= (di ^ (di >> 63)) as u64;
                weight -= 1;
            }
            if mag_or < d_limit {
                let chunk_sum = (chunk_len as i64).wrapping_mul(b_i64).wrapping_add(wsum);
                sum = sum.checked_add(chunk_sum)?;
                return Some(());
            }
        }
        let mut acc = b_i64;
        sum = sum.checked_add(acc)?;
        for &u in &chunk[1..chunk_len] {
            let di = ((u >> 1) as i64) ^ (-((u & 1) as i64));
            acc = acc.wrapping_add(di);
            sum = sum.checked_add(acc)?;
        }
        Some(())
    };

    let mut processed = 0usize;
    let mut full = iter.full_chunks();
    while let Some(chunk) = full.next_chunk() {
        if processed >= len {
            break;
        }
        let chunk_len = (len - processed).min(FL_CHUNK_SIZE);
        if process_chunk(chunk, c, chunk_len).is_none() {
            return Ok(Some(Scalar::null(PType::I64.into())));
        }
        processed += chunk_len;
        c += 1;
    }
    if processed < len
        && let Some(trailer) = iter.trailer()
    {
        let chunk_len = (len - processed).min(trailer.len());
        if process_chunk(trailer, c, chunk_len).is_none() {
            return Ok(Some(Scalar::null(PType::I64.into())));
        }
    }

    Ok(Some(Scalar::primitive(sum, Nullability::Nullable)))
}

fn sum_cd_unsigned<T: NativePType + WrappingAdd + Into<u64>>(
    bases: &[T],
    deltas: &[T],
    offset: usize,
    len: usize,
    validity: &Mask,
) -> Scalar {
    let mut sum: u64 = 0;
    let end_pos = offset + len;
    let num_chunks = end_pos.div_ceil(FL_CHUNK_SIZE);
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    for (c, &base) in bases.iter().enumerate().take(num_chunks) {
        let chunk_start = c * FL_CHUNK_SIZE;
        let chunk_end = min(chunk_start + FL_CHUNK_SIZE, end_pos);
        let mut acc = base;
        if c == 0 && offset > 0 {
            for (i, &d) in deltas[1..chunk_end].iter().enumerate() {
                acc = acc.wrapping_add(&d);
                if i + 1 >= offset {
                    if bits.is_none_or(|b| b.value(out_idx)) {
                        match sum.checked_add(acc.into()) {
                            Some(s) => sum = s,
                            None => return Scalar::null(PType::U64.into()),
                        }
                    }
                    out_idx += 1;
                }
            }
        } else {
            if bits.is_none_or(|b| b.value(out_idx)) {
                match sum.checked_add(acc.into()) {
                    Some(s) => sum = s,
                    None => return Scalar::null(PType::U64.into()),
                }
            }
            out_idx += 1;
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                if bits.is_none_or(|b| b.value(out_idx)) {
                    match sum.checked_add(acc.into()) {
                        Some(s) => sum = s,
                        None => return Scalar::null(PType::U64.into()),
                    }
                }
                out_idx += 1;
            }
        }
    }
    Scalar::primitive(sum, Nullability::Nullable)
}

fn sum_cd_signed<T: NativePType + WrappingAdd + Into<i64>>(
    bases: &[T],
    deltas: &[T],
    offset: usize,
    len: usize,
    validity: &Mask,
) -> Scalar {
    let mut sum: i64 = 0;
    let end_pos = offset + len;
    let num_chunks = end_pos.div_ceil(FL_CHUNK_SIZE);
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    // Fast SIMD-parallel weighted-sum path for all-valid full/partial chunks of `i64` / narrow
    // signed integers:
    //   sum_{i=0}^{L-1} (b + d_1 + ... + d_i) = L * b + sum_{i=1}^{L-1} (L - i) * d_i
    // Zero serial loop-carried dependency! We track `mag_or = OR(|d_i|)` in the same SIMD loop
    // and verify wrap-freedom once per 1,024-value chunk, falling back to exact wrapping prefix
    // sum only if a chunk could wrap.
    let type_bits = T::PTYPE.byte_width() * 8;
    let max_safe_d_bits = (type_bits.saturating_sub(12)).min(42);
    let max_safe_b_bits = (type_bits.saturating_sub(2)).min(52);
    let d_limit = 1u64 << max_safe_d_bits;
    let b_limit = 1u64 << max_safe_b_bits;

    for (c, &base) in bases.iter().enumerate().take(num_chunks) {
        let chunk_start = c * FL_CHUNK_SIZE;
        let chunk_end = min(chunk_start + FL_CHUNK_SIZE, end_pos);
        let chunk_len = chunk_end - chunk_start;

        if bits.is_none() && !(c == 0 && offset > 0) {
            let b_i64: i64 = base.into();
            if b_i64.unsigned_abs() < b_limit {
                let mut wsum: i64 = 0;
                let mut mag_or: u64 = 0;
                let mut weight = (chunk_len as i64) - 1;
                for &d in &deltas[(chunk_start + 1)..chunk_end] {
                    let di: i64 = d.into();
                    wsum = wsum.wrapping_add(weight.wrapping_mul(di));
                    mag_or |= (di ^ (di >> 63)) as u64;
                    weight -= 1;
                }
                if mag_or < d_limit {
                    let chunk_sum = (chunk_len as i64).wrapping_mul(b_i64).wrapping_add(wsum);
                    match sum.checked_add(chunk_sum) {
                        Some(s) => {
                            sum = s;
                            out_idx += chunk_len;
                            continue;
                        }
                        None => return Scalar::null(PType::I64.into()),
                    }
                }
            }
        }

        let mut acc = base;
        if c == 0 && offset > 0 {
            for (i, &d) in deltas[1..chunk_end].iter().enumerate() {
                acc = acc.wrapping_add(&d);
                if i + 1 >= offset {
                    if bits.is_none_or(|b| b.value(out_idx)) {
                        match sum.checked_add(acc.into()) {
                            Some(s) => sum = s,
                            None => return Scalar::null(PType::I64.into()),
                        }
                    }
                    out_idx += 1;
                }
            }
        } else {
            if bits.is_none_or(|b| b.value(out_idx)) {
                match sum.checked_add(acc.into()) {
                    Some(s) => sum = s,
                    None => return Scalar::null(PType::I64.into()),
                }
            }
            out_idx += 1;
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                if bits.is_none_or(|b| b.value(out_idx)) {
                    match sum.checked_add(acc.into()) {
                        Some(s) => sum = s,
                        None => return Scalar::null(PType::I64.into()),
                    }
                }
                out_idx += 1;
            }
        }
    }
    Scalar::primitive(sum, Nullability::Nullable)
}

fn minmax_cd<T: NativePType + WrappingAdd + Ord + Into<Scalar>>(
    bases: &[T],
    deltas: &[T],
    offset: usize,
    len: usize,
    validity: &Mask,
    is_max: bool,
) -> Scalar {
    let mut best: Option<T> = None;
    let end_pos = offset + len;
    let num_chunks = end_pos.div_ceil(FL_CHUNK_SIZE);
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    let mut update = |v: T| {
        best = Some(match best {
            Some(b) if is_max => b.max(v),
            Some(b) => b.min(v),
            None => v,
        });
    };

    for (c, &base) in bases.iter().enumerate().take(num_chunks) {
        let chunk_start = c * FL_CHUNK_SIZE;
        let chunk_end = min(chunk_start + FL_CHUNK_SIZE, end_pos);
        let mut acc = base;
        if c == 0 && offset > 0 {
            for (i, &d) in deltas[1..chunk_end].iter().enumerate() {
                acc = acc.wrapping_add(&d);
                if i + 1 >= offset {
                    if bits.is_none_or(|b| b.value(out_idx)) {
                        update(acc);
                    }
                    out_idx += 1;
                }
            }
        } else {
            if bits.is_none_or(|b| b.value(out_idx)) {
                update(acc);
            }
            out_idx += 1;
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                if bits.is_none_or(|b| b.value(out_idx)) {
                    update(acc);
                }
                out_idx += 1;
            }
        }
    }

    match best {
        Some(v) => v.into().into_nullable(),
        None => Scalar::null(DType::Primitive(T::PTYPE, Nullability::Nullable)),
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

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;

    #[test]
    fn round_trip_signed_random_walk() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let mut vals = Vec::with_capacity(2500);
        let mut cur: i64 = 10_000;
        for i in 0..2500i64 {
            let step = ((i * 7) % 11) - 5;
            cur += step;
            vals.push(cur);
        }
        let orig = PrimitiveArray::new(Buffer::from(vals), Validity::NonNullable);
        let encoded = ChunkDelta::compress(&orig)?;
        assert_arrays_eq!(encoded.clone().into_array(), orig.clone().into_array(), &mut ctx);

        let sliced = encoded.into_array().slice(1020..2050)?;
        let expected_slice = orig.into_array().slice(1020..2050)?;
        assert_arrays_eq!(sliced.clone(), expected_slice.clone(), &mut ctx);

        for idx in [0, 3, 4, 5, 500, 1029] {
            assert_eq!(
                sliced.execute_scalar(idx, &mut ctx)?,
                expected_slice.execute_scalar(idx, &mut ctx)?
            );
        }
        Ok(())
    }
}
