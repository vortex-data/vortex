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
            // unpacks and weighted-sums each 1,024-value BitPacked chunk directly in SIMD
            // registers without allocating a full `deltas: PrimitiveArray<i64>` or `[u64; 1024]`!
            if ptype == PType::I64
                && matches!(validity, Mask::AllTrue(_))
                && let Some(fused) = try_sum_fused_zigzag_bp_i64(
                    bases.as_slice::<i64>(),
                    array.deltas(),
                    offset,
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

const FL_ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

macro_rules! unroll_64 {
    ($row:ident, $body:block) => {{
        { const $row: usize = 0; $body }  { const $row: usize = 1; $body }
        { const $row: usize = 2; $body }  { const $row: usize = 3; $body }
        { const $row: usize = 4; $body }  { const $row: usize = 5; $body }
        { const $row: usize = 6; $body }  { const $row: usize = 7; $body }
        { const $row: usize = 8; $body }  { const $row: usize = 9; $body }
        { const $row: usize = 10; $body } { const $row: usize = 11; $body }
        { const $row: usize = 12; $body } { const $row: usize = 13; $body }
        { const $row: usize = 14; $body } { const $row: usize = 15; $body }
        { const $row: usize = 16; $body } { const $row: usize = 17; $body }
        { const $row: usize = 18; $body } { const $row: usize = 19; $body }
        { const $row: usize = 20; $body } { const $row: usize = 21; $body }
        { const $row: usize = 22; $body } { const $row: usize = 23; $body }
        { const $row: usize = 24; $body } { const $row: usize = 25; $body }
        { const $row: usize = 26; $body } { const $row: usize = 27; $body }
        { const $row: usize = 28; $body } { const $row: usize = 29; $body }
        { const $row: usize = 30; $body } { const $row: usize = 31; $body }
        { const $row: usize = 32; $body } { const $row: usize = 33; $body }
        { const $row: usize = 34; $body } { const $row: usize = 35; $body }
        { const $row: usize = 36; $body } { const $row: usize = 37; $body }
        { const $row: usize = 38; $body } { const $row: usize = 39; $body }
        { const $row: usize = 40; $body } { const $row: usize = 41; $body }
        { const $row: usize = 42; $body } { const $row: usize = 43; $body }
        { const $row: usize = 44; $body } { const $row: usize = 45; $body }
        { const $row: usize = 46; $body } { const $row: usize = 47; $body }
        { const $row: usize = 48; $body } { const $row: usize = 49; $body }
        { const $row: usize = 50; $body } { const $row: usize = 51; $body }
        { const $row: usize = 52; $body } { const $row: usize = 53; $body }
        { const $row: usize = 54; $body } { const $row: usize = 55; $body }
        { const $row: usize = 56; $body } { const $row: usize = 57; $body }
        { const $row: usize = 58; $body } { const $row: usize = 59; $body }
        { const $row: usize = 60; $body } { const $row: usize = 61; $body }
        { const $row: usize = 62; $body } { const $row: usize = 63; $body }
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshr_u64_imm(v: std::arch::aarch64::uint64x2_t, n: usize) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u64(v, vdupq_n_s64(-(n as i64)));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshrq_n_u64::<1>(v),   2 => vshrq_n_u64::<2>(v),   3 => vshrq_n_u64::<3>(v),
            4 => vshrq_n_u64::<4>(v),   5 => vshrq_n_u64::<5>(v),   6 => vshrq_n_u64::<6>(v),
            7 => vshrq_n_u64::<7>(v),   8 => vshrq_n_u64::<8>(v),   9 => vshrq_n_u64::<9>(v),
            10 => vshrq_n_u64::<10>(v), 11 => vshrq_n_u64::<11>(v), 12 => vshrq_n_u64::<12>(v),
            13 => vshrq_n_u64::<13>(v), 14 => vshrq_n_u64::<14>(v), 15 => vshrq_n_u64::<15>(v),
            16 => vshrq_n_u64::<16>(v), 17 => vshrq_n_u64::<17>(v), 18 => vshrq_n_u64::<18>(v),
            19 => vshrq_n_u64::<19>(v), 20 => vshrq_n_u64::<20>(v), 21 => vshrq_n_u64::<21>(v),
            22 => vshrq_n_u64::<22>(v), 23 => vshrq_n_u64::<23>(v), 24 => vshrq_n_u64::<24>(v),
            25 => vshrq_n_u64::<25>(v), 26 => vshrq_n_u64::<26>(v), 27 => vshrq_n_u64::<27>(v),
            28 => vshrq_n_u64::<28>(v), 29 => vshrq_n_u64::<29>(v), 30 => vshrq_n_u64::<30>(v),
            31 => vshrq_n_u64::<31>(v), 32 => vshrq_n_u64::<32>(v), 33 => vshrq_n_u64::<33>(v),
            34 => vshrq_n_u64::<34>(v), 35 => vshrq_n_u64::<35>(v), 36 => vshrq_n_u64::<36>(v),
            37 => vshrq_n_u64::<37>(v), 38 => vshrq_n_u64::<38>(v), 39 => vshrq_n_u64::<39>(v),
            40 => vshrq_n_u64::<40>(v), 41 => vshrq_n_u64::<41>(v), 42 => vshrq_n_u64::<42>(v),
            43 => vshrq_n_u64::<43>(v), 44 => vshrq_n_u64::<44>(v), 45 => vshrq_n_u64::<45>(v),
            46 => vshrq_n_u64::<46>(v), 47 => vshrq_n_u64::<47>(v), 48 => vshrq_n_u64::<48>(v),
            49 => vshrq_n_u64::<49>(v), 50 => vshrq_n_u64::<50>(v), 51 => vshrq_n_u64::<51>(v),
            52 => vshrq_n_u64::<52>(v), 53 => vshrq_n_u64::<53>(v), 54 => vshrq_n_u64::<54>(v),
            55 => vshrq_n_u64::<55>(v), 56 => vshrq_n_u64::<56>(v), 57 => vshrq_n_u64::<57>(v),
            58 => vshrq_n_u64::<58>(v), 59 => vshrq_n_u64::<59>(v), 60 => vshrq_n_u64::<60>(v),
            61 => vshrq_n_u64::<61>(v), 62 => vshrq_n_u64::<62>(v), 63 => vshrq_n_u64::<63>(v),
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshl_u64_imm(v: std::arch::aarch64::uint64x2_t, n: usize) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u64(v, vdupq_n_s64(n as i64));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshlq_n_u64::<1>(v),   2 => vshlq_n_u64::<2>(v),   3 => vshlq_n_u64::<3>(v),
            4 => vshlq_n_u64::<4>(v),   5 => vshlq_n_u64::<5>(v),   6 => vshlq_n_u64::<6>(v),
            7 => vshlq_n_u64::<7>(v),   8 => vshlq_n_u64::<8>(v),   9 => vshlq_n_u64::<9>(v),
            10 => vshlq_n_u64::<10>(v), 11 => vshlq_n_u64::<11>(v), 12 => vshlq_n_u64::<12>(v),
            13 => vshlq_n_u64::<13>(v), 14 => vshlq_n_u64::<14>(v), 15 => vshlq_n_u64::<15>(v),
            16 => vshlq_n_u64::<16>(v), 17 => vshlq_n_u64::<17>(v), 18 => vshlq_n_u64::<18>(v),
            19 => vshlq_n_u64::<19>(v), 20 => vshlq_n_u64::<20>(v), 21 => vshlq_n_u64::<21>(v),
            22 => vshlq_n_u64::<22>(v), 23 => vshlq_n_u64::<23>(v), 24 => vshlq_n_u64::<24>(v),
            25 => vshlq_n_u64::<25>(v), 26 => vshlq_n_u64::<26>(v), 27 => vshlq_n_u64::<27>(v),
            28 => vshlq_n_u64::<28>(v), 29 => vshlq_n_u64::<29>(v), 30 => vshlq_n_u64::<30>(v),
            31 => vshlq_n_u64::<31>(v), 32 => vshlq_n_u64::<32>(v), 33 => vshlq_n_u64::<33>(v),
            34 => vshlq_n_u64::<34>(v), 35 => vshlq_n_u64::<35>(v), 36 => vshlq_n_u64::<36>(v),
            37 => vshlq_n_u64::<37>(v), 38 => vshlq_n_u64::<38>(v), 39 => vshlq_n_u64::<39>(v),
            40 => vshlq_n_u64::<40>(v), 41 => vshlq_n_u64::<41>(v), 42 => vshlq_n_u64::<42>(v),
            43 => vshlq_n_u64::<43>(v), 44 => vshlq_n_u64::<44>(v), 45 => vshlq_n_u64::<45>(v),
            46 => vshlq_n_u64::<46>(v), 47 => vshlq_n_u64::<47>(v), 48 => vshlq_n_u64::<48>(v),
            49 => vshlq_n_u64::<49>(v), 50 => vshlq_n_u64::<50>(v), 51 => vshlq_n_u64::<51>(v),
            52 => vshlq_n_u64::<52>(v), 53 => vshlq_n_u64::<53>(v), 54 => vshlq_n_u64::<54>(v),
            55 => vshlq_n_u64::<55>(v), 56 => vshlq_n_u64::<56>(v), 57 => vshlq_n_u64::<57>(v),
            58 => vshlq_n_u64::<58>(v), 59 => vshlq_n_u64::<59>(v), 60 => vshlq_n_u64::<60>(v),
            61 => vshlq_n_u64::<61>(v), 62 => vshlq_n_u64::<62>(v), 63 => vshlq_n_u64::<63>(v),
            _ => unreachable!(),
        }
    }
}

/// Zero-materialization, **multiply-free** immediate-shift NEON weighted ZigZag sum of
/// `num_chunks` consecutive 1,024-element FastLanes `u64` blocks for `W <= 15`.
#[inline(never)]
fn wsum_fl_zigzag_blocks_i32<const W: usize>(packed: &[u64], num_chunks: usize) -> i128 {
    if W == 0 || num_chunks == 0 {
        return 0;
    }
    let chunk_words = 16 * W;
    assert!(packed.len() >= num_chunks * chunk_words);
    let mask: u64 = (1u64 << W) - 1;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let mut grand_total: i128 = 0;
            let mut base_ptr = packed.as_ptr();
            let vmask = vdupq_n_u64(mask);
            let vone = vdupq_n_u32(1);

            #[inline(always)]
            unsafe fn zigzag_4(lo: uint64x2_t, hi: uint64x2_t, vone: uint32x4_t) -> int32x4_t {
                unsafe {
                    let u = vcombine_u32(vmovn_u64(lo), vmovn_u64(hi));
                    let shifted = vreinterpretq_s32_u32(vshrq_n_u32::<1>(u));
                    let sign = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(u, vone)));
                    veorq_s32(shifted, sign)
                }
            }

            for _ in 0..num_chunks {
                let u00 = (*base_ptr & mask) as u32;
                let d00 = ((u00 >> 1) as i32) ^ -((u00 & 1) as i32);
                let mut total: i64 = -1024 * i64::from(d00);

                for half in 0..2usize {
                    let base_l = half * 8;
                    let mut c0 = vld1q_u64(base_ptr.add(base_l));
                    let mut c1 = vld1q_u64(base_ptr.add(base_l + 2));
                    let mut c2 = vld1q_u64(base_ptr.add(base_l + 4));
                    let mut c3 = vld1q_u64(base_ptr.add(base_l + 6));
                    let mut l_acc0 = vdupq_n_s32(0);
                    let mut l_acc1 = vdupq_n_s32(0);
                    let mut o_sum0 = vdupq_n_s32(0);
                    let mut o_sum1 = vdupq_n_s32(0);
                    let mut s_sum0 = vdupq_n_s32(0);
                    let mut s_sum1 = vdupq_n_s32(0);

                    unroll_64!(ROW, {
                        let s: usize = ROW % 8;
                        let o: usize = ROW / 8;
                        let curr_word: usize = (ROW * W) / 64;
                        let next_word: usize = ((ROW + 1) * W) / 64;
                        let shift: usize = (ROW * W) % 64;

                        let (v0, v1, v2, v3) = if next_word > curr_word {
                            let rem_bits: usize = ((ROW + 1) * W) % 64;
                            let cur_bits: usize = W - rem_bits;
                            let vcur_mask = vdupq_n_u64((1u64 << cur_bits) - 1);
                            let lo0 = vandq_u64(vshr_u64_imm(c0, shift), vcur_mask);
                            let lo1 = vandq_u64(vshr_u64_imm(c1, shift), vcur_mask);
                            let lo2 = vandq_u64(vshr_u64_imm(c2, shift), vcur_mask);
                            let lo3 = vandq_u64(vshr_u64_imm(c3, shift), vcur_mask);
                            if next_word < W {
                                let off = next_word * 16 + base_l;
                                let n0 = vld1q_u64(base_ptr.add(off));
                                let n1 = vld1q_u64(base_ptr.add(off + 2));
                                let n2 = vld1q_u64(base_ptr.add(off + 4));
                                let n3 = vld1q_u64(base_ptr.add(off + 6));
                                let out = if rem_bits > 0 {
                                    let vrem_mask = vdupq_n_u64((1u64 << rem_bits) - 1);
                                    (
                                        vorrq_u64(lo0, vshl_u64_imm(vandq_u64(n0, vrem_mask), cur_bits)),
                                        vorrq_u64(lo1, vshl_u64_imm(vandq_u64(n1, vrem_mask), cur_bits)),
                                        vorrq_u64(lo2, vshl_u64_imm(vandq_u64(n2, vrem_mask), cur_bits)),
                                        vorrq_u64(lo3, vshl_u64_imm(vandq_u64(n3, vrem_mask), cur_bits)),
                                    )
                                } else {
                                    (lo0, lo1, lo2, lo3)
                                };
                                #[allow(unused_assignments)]
                                {
                                    c0 = n0;
                                    c1 = n1;
                                    c2 = n2;
                                    c3 = n3;
                                }
                                out
                            } else {
                                (lo0, lo1, lo2, lo3)
                            }
                        } else {
                            (
                                vandq_u64(vshr_u64_imm(c0, shift), vmask),
                                vandq_u64(vshr_u64_imm(c1, shift), vmask),
                                vandq_u64(vshr_u64_imm(c2, shift), vmask),
                                vandq_u64(vshr_u64_imm(c3, shift), vmask),
                            )
                        };

                        let d0 = zigzag_4(v0, v1, vone);
                        let d1 = zigzag_4(v2, v3, vone);

                        if s == 0 {
                            o_sum0 = d0;
                            o_sum1 = d1;
                            s_sum0 = vdupq_n_s32(0);
                            s_sum1 = vdupq_n_s32(0);
                        } else {
                            s_sum0 = vaddq_s32(s_sum0, o_sum0);
                            s_sum1 = vaddq_s32(s_sum1, o_sum1);
                            o_sum0 = vaddq_s32(o_sum0, d0);
                            o_sum1 = vaddq_s32(o_sum1, d1);
                        }

                        if s == 7 {
                            l_acc0 = vaddq_s32(l_acc0, o_sum0);
                            l_acc1 = vaddq_s32(l_acc1, o_sum1);
                            let o_h = i64::from(vaddvq_s32(vaddq_s32(o_sum0, o_sum1)));
                            let rev_h = i64::from(vaddvq_s32(vaddq_s32(s_sum0, s_sum1)));
                            let w_o: i64 = 128 - 16 * (FL_ORDER[o] as i64);
                            total += w_o * o_h + 128 * rev_h;
                        }
                    });

                    let mut l_arr = [0i32; 8];
                    vst1q_s32(l_arr.as_mut_ptr(), l_acc0);
                    vst1q_s32(l_arr.as_mut_ptr().add(4), l_acc1);
                    for l in 0..8 {
                        total -= ((base_l + l) as i64) * i64::from(l_arr[l]);
                    }
                }
                grand_total += i128::from(total);
                base_ptr = base_ptr.add(chunk_words);
            }
            return grand_total;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut grand_total: i128 = 0;
        for c in 0..num_chunks {
            let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
            let u00 = (chunk[0] & mask) as u32;
            let d00 = ((u00 >> 1) as i32) ^ -((u00 & 1) as i32);
            let mut total: i64 = -1024 * i64::from(d00);
            for half in 0..2 {
                let base_l = half * 8;
                let mut cur = [0u64; 8];
                cur.copy_from_slice(&chunk[base_l..base_l + 8]);
                let mut l_acc = [0i32; 8];
                let mut o_sum = [0i32; 8];
                let mut s_sum = [0i32; 8];

                unroll_64!(ROW, {
                    let s: usize = ROW % 8;
                    let o: usize = ROW / 8;
                    let curr_word: usize = (ROW * W) / 64;
                    let next_word: usize = ((ROW + 1) * W) / 64;
                    let shift: usize = (ROW * W) % 64;
                    let mut d_row = [0i32; 8];
                    if next_word > curr_word {
                        let rem_bits: usize = ((ROW + 1) * W) % 64;
                        let cur_bits: usize = W - rem_bits;
                        let cur_mask: u64 = (1u64 << cur_bits) - 1;
                        if next_word < W {
                            let mut next = [0u64; 8];
                            let off = next_word * 16 + base_l;
                            next.copy_from_slice(&chunk[off..off + 8]);
                            let rem_mask: u64 = (1u64 << rem_bits) - 1;
                            for l in 0..8 {
                                let lo = (cur[l] >> shift) & cur_mask;
                                let hi = (next[l] & rem_mask) << cur_bits;
                                let u = (lo | hi) as u32;
                                d_row[l] = ((u >> 1) as i32) ^ -((u & 1) as i32);
                            }
                            #[allow(unused_assignments)]
                            {
                                cur = next;
                            }
                        } else {
                            for l in 0..8 {
                                let u = ((cur[l] >> shift) & cur_mask) as u32;
                                d_row[l] = ((u >> 1) as i32) ^ -((u & 1) as i32);
                            }
                        }
                    } else {
                        for l in 0..8 {
                            let u = ((cur[l] >> shift) & mask) as u32;
                            d_row[l] = ((u >> 1) as i32) ^ -((u & 1) as i32);
                        }
                    }
                    if s == 0 {
                        o_sum = d_row;
                        s_sum = [0i32; 8];
                    } else {
                        for l in 0..8 {
                            s_sum[l] = s_sum[l].wrapping_add(o_sum[l]);
                            o_sum[l] = o_sum[l].wrapping_add(d_row[l]);
                        }
                    }
                    if s == 7 {
                        let mut o_h = 0i64;
                        let mut rev_h = 0i64;
                        for l in 0..8 {
                            l_acc[l] = l_acc[l].wrapping_add(o_sum[l]);
                            o_h += i64::from(o_sum[l]);
                            rev_h += i64::from(s_sum[l]);
                        }
                        let w_o: i64 = 128 - 16 * (FL_ORDER[o] as i64);
                        total += w_o * o_h + 128 * rev_h;
                    }
                });

                for l in 0..8 {
                    total -= ((base_l + l) as i64) * i64::from(l_acc[l]);
                }
            }
            grand_total += i128::from(total);
        }
        grand_total
    }
}

#[inline(always)]
fn wsum_fl_zigzag_i32<const W: usize>(packed: &[u64]) -> i64 {
    wsum_fl_zigzag_blocks_i32::<W>(packed, 1) as i64
}

/// Zero-materialization in-register weighted ZigZag sum for `16 <= W <= 20` (widening 32->64).
#[inline(never)]
fn wsum_fl_zigzag_i64_narrow<const W: usize>(packed: &[u64]) -> i64 {
    let mask: u64 = (1u64 << W) - 1;
    let u00 = (packed[0] & mask) as u32;
    let d00 = ((u00 >> 1) as i32) ^ -((u00 & 1) as i32);
    let mut total: i64 = -1024 * i64::from(d00);

    for half in 0..2 {
        let base_l = half * 8;
        let mut cur = [0u64; 8];
        cur.copy_from_slice(&packed[base_l..base_l + 8]);
        let mut wacc = [0i64; 8];
        let mut sacc = [0i64; 8];

        unroll_64!(ROW, {
            let base_idx: usize = FL_ORDER[ROW / 8] * 16 + (ROW % 8) * 128;
            let w_row: i32 = (1024 - base_idx) as i32;
            let curr_word: usize = (ROW * W) / 64;
            let next_word: usize = ((ROW + 1) * W) / 64;
            let shift: usize = (ROW * W) % 64;
            if next_word > curr_word {
                let rem_bits: usize = ((ROW + 1) * W) % 64;
                let cur_bits: usize = W - rem_bits;
                let cur_mask: u64 = (1u64 << cur_bits) - 1;
                if next_word < W {
                    let mut next = [0u64; 8];
                    let off = next_word * 16 + base_l;
                    next.copy_from_slice(&packed[off..off + 8]);
                    let rem_mask: u64 = (1u64 << rem_bits) - 1;
                    for l in 0..8 {
                        let lo = (cur[l] >> shift) & cur_mask;
                        let hi = (next[l] & rem_mask) << cur_bits;
                        let u = (lo | hi) as u32;
                        let d = ((u >> 1) as i32) ^ -((u & 1) as i32);
                        wacc[l] = wacc[l].wrapping_add(i64::from(w_row.wrapping_mul(d)));
                        sacc[l] = sacc[l].wrapping_add(i64::from(d));
                    }
                    #[allow(unused_assignments)]
                    {
                        cur = next;
                    }
                } else {
                    for l in 0..8 {
                        let u = ((cur[l] >> shift) & cur_mask) as u32;
                        let d = ((u >> 1) as i32) ^ -((u & 1) as i32);
                        wacc[l] = wacc[l].wrapping_add(i64::from(w_row.wrapping_mul(d)));
                        sacc[l] = sacc[l].wrapping_add(i64::from(d));
                    }
                }
            } else {
                for l in 0..8 {
                    let u = ((cur[l] >> shift) & mask) as u32;
                    let d = ((u >> 1) as i32) ^ -((u & 1) as i32);
                    wacc[l] = wacc[l].wrapping_add(i64::from(w_row.wrapping_mul(d)));
                    sacc[l] = sacc[l].wrapping_add(i64::from(d));
                }
            }
        });

        for l in 0..8 {
            let lane_idx = (base_l + l) as i64;
            total += wacc[l] - lane_idx * sacc[l];
        }
    }
    total
}

fn dispatch_wsum_fl_zigzag_blocks_i32(
    bw: usize,
    packed: &[u64],
    num_chunks: usize,
) -> Option<i128> {
    Some(match bw {
        0 => 0,
        1 => wsum_fl_zigzag_blocks_i32::<1>(packed, num_chunks),
        2 => wsum_fl_zigzag_blocks_i32::<2>(packed, num_chunks),
        3 => wsum_fl_zigzag_blocks_i32::<3>(packed, num_chunks),
        4 => wsum_fl_zigzag_blocks_i32::<4>(packed, num_chunks),
        5 => wsum_fl_zigzag_blocks_i32::<5>(packed, num_chunks),
        6 => wsum_fl_zigzag_blocks_i32::<6>(packed, num_chunks),
        7 => wsum_fl_zigzag_blocks_i32::<7>(packed, num_chunks),
        8 => wsum_fl_zigzag_blocks_i32::<8>(packed, num_chunks),
        9 => wsum_fl_zigzag_blocks_i32::<9>(packed, num_chunks),
        10 => wsum_fl_zigzag_blocks_i32::<10>(packed, num_chunks),
        11 => wsum_fl_zigzag_blocks_i32::<11>(packed, num_chunks),
        12 => wsum_fl_zigzag_blocks_i32::<12>(packed, num_chunks),
        13 => wsum_fl_zigzag_blocks_i32::<13>(packed, num_chunks),
        14 => wsum_fl_zigzag_blocks_i32::<14>(packed, num_chunks),
        15 => wsum_fl_zigzag_blocks_i32::<15>(packed, num_chunks),
        _ => return None,
    })
}

fn dispatch_wsum_fl_zigzag(bw: usize, packed: &[u64]) -> Option<i64> {
    Some(match bw {
        0 => 0,
        1 => wsum_fl_zigzag_i32::<1>(packed),
        2 => wsum_fl_zigzag_i32::<2>(packed),
        3 => wsum_fl_zigzag_i32::<3>(packed),
        4 => wsum_fl_zigzag_i32::<4>(packed),
        5 => wsum_fl_zigzag_i32::<5>(packed),
        6 => wsum_fl_zigzag_i32::<6>(packed),
        7 => wsum_fl_zigzag_i32::<7>(packed),
        8 => wsum_fl_zigzag_i32::<8>(packed),
        9 => wsum_fl_zigzag_i32::<9>(packed),
        10 => wsum_fl_zigzag_i32::<10>(packed),
        11 => wsum_fl_zigzag_i32::<11>(packed),
        12 => wsum_fl_zigzag_i32::<12>(packed),
        13 => wsum_fl_zigzag_i32::<13>(packed),
        14 => wsum_fl_zigzag_i32::<14>(packed),
        15 => wsum_fl_zigzag_i32::<15>(packed),
        16 => wsum_fl_zigzag_i64_narrow::<16>(packed),
        17 => wsum_fl_zigzag_i64_narrow::<17>(packed),
        18 => wsum_fl_zigzag_i64_narrow::<18>(packed),
        19 => wsum_fl_zigzag_i64_narrow::<19>(packed),
        20 => wsum_fl_zigzag_i64_narrow::<20>(packed),
        _ => return None,
    })
}

fn try_sum_fused_zigzag_bp_i64(
    bases: &[i64],
    deltas_arr: &ArrayRef,
    offset: usize,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    use fastlanes::BitPacking;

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
    let crate::BitWidthsView::Global(bw_u8) = bp_view.bit_widths() else {
        return Ok(None);
    };
    let bw = usize::from(bw_u8);
    let end_pos = offset + len;
    let bp_phys_start = usize::from(bp_view.offset()) + slice_start;
    if bp_phys_start % FL_CHUNK_SIZE != 0 {
        return Ok(None);
    }
    let bp_base_chunk = bp_phys_start / FL_CHUNK_SIZE;
    let packed = bp_view.packed_slice::<u64>();
    let chunk_words = 16 * bw;
    let num_chunks = end_pos.div_ceil(FL_CHUNK_SIZE);

    let patches = if let Some(p) = bp_view.patches() {
        let p_offset = p.offset();
        let idx_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let vals = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        Some((idx_prim, vals, p_offset))
    } else {
        None
    };

    let mut sum: i64 = 0;
    let mut patch_cursor = 0usize;
    let d_limit = 1u64 << 42;
    let b_limit = 1u64 << 52;

    // Ultra-fast batched whole-array path when `offset == 0`, `len` is a multiple of 1,024,
    // `bw <= 15`, and all bases & patches are within wrap-free bounds: sums ALL chunks in ONE
    // call with zero per-chunk dispatch or prologue overhead!
    if offset == 0
        && len > 0
        && len % FL_CHUNK_SIZE == 0
        && bw <= 15
        && bases[..num_chunks].iter().all(|&b| b.unsigned_abs() < b_limit)
    {
        let mut all_patches_safe = true;
        let mut patch_delta: i128 = 0;
        if let Some((ref idx_prim, ref vals, p_offset)) = patches {
            let vslice = vals.as_slice::<u64>();
            let p_end = slice_start + len;
            match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
                let islice = idx_prim.as_slice::<I>();
                for (&raw_i, &new_u) in islice.iter().zip(vslice.iter()) {
                    let logical = AsPrimitive::<usize>::as_(raw_i) - p_offset;
                    if logical < slice_start {
                        continue;
                    }
                    if logical >= p_end {
                        break;
                    }
                    let rel = logical - slice_start;
                    let pos = rel % FL_CHUNK_SIZE;
                    if pos == 0 {
                        continue;
                    }
                    let new_d = ((new_u >> 1) as i64) ^ (-((new_u & 1) as i64));
                    if new_d.unsigned_abs() >= d_limit {
                        all_patches_safe = false;
                        break;
                    }
                    let old_u = if bw == 0 {
                        0u64
                    } else {
                        let c = bp_base_chunk + (rel / FL_CHUNK_SIZE);
                        let c_packed = &packed[c * chunk_words..(c + 1) * chunk_words];
                        let mask = (1u64 << bw) - 1;
                        unsafe {
                            crate::bitpacking::compute::aggregate::unpack_single_u64_fast(
                                bw, mask, c_packed, pos,
                            )
                        }
                    };
                    let old_d = ((old_u >> 1) as i64) ^ (-((old_u & 1) as i64));
                    patch_delta +=
                        ((FL_CHUNK_SIZE - pos) as i128) * (i128::from(new_d) - i128::from(old_d));
                }
            });
        }
        if all_patches_safe
            && let Some(wsum_all) = dispatch_wsum_fl_zigzag_blocks_i32(
                bw,
                if bw == 0 {
                    &[]
                } else {
                    &packed[bp_base_chunk * chunk_words..]
                },
                num_chunks,
            )
        {
            let mut base_sum: i128 = 0;
            for &b in &bases[..num_chunks] {
                base_sum += i128::from(b);
            }
            let total = (FL_CHUNK_SIZE as i128) * base_sum + wsum_all + patch_delta;
            return Ok(Some(match i64::try_from(total) {
                Ok(v) => Scalar::primitive(v, Nullability::Nullable),
                Err(_) => Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
            }));
        }
    }

    for c in 0..num_chunks {
        let range_start = c * FL_CHUNK_SIZE;
        let chunk_end = (range_start + FL_CHUNK_SIZE).min(end_pos);
        let chunk_len = chunk_end - range_start;
        let is_full = chunk_len == FL_CHUNK_SIZE && !(c == 0 && offset > 0);
        let phys_chunk = bp_base_chunk + c;
        let chunk_packed = if bw == 0 {
            &[][..]
        } else {
            &packed[phys_chunk * chunk_words..(phys_chunk + 1) * chunk_words]
        };

        // Advance patch cursor to start of this chunk in `bp_view`'s logical coordinate space
        // (`slice_start + range_start .. slice_start + chunk_end`) with zero allocation!
        let p_range_start = slice_start + range_start;
        let p_range_end = slice_start + chunk_end;
        let (chunk_p_start, chunk_p_end) = if let Some((ref idx_prim, _, p_offset)) = patches {
            match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
                let s = idx_prim.as_slice::<I>();
                while patch_cursor < s.len()
                    && (AsPrimitive::<usize>::as_(s[patch_cursor]) - p_offset) < p_range_start
                {
                    patch_cursor += 1;
                }
                let ps = patch_cursor;
                while patch_cursor < s.len()
                    && (AsPrimitive::<usize>::as_(s[patch_cursor]) - p_offset) < p_range_end
                {
                    patch_cursor += 1;
                }
                (ps, patch_cursor)
            })
        } else {
            (0, 0)
        };

        let b_i64 = bases[c];
        // Ultra-fast zero-materialization in-register NEON path for full 1,024-element chunks!
        if is_full && bw <= 20 && b_i64.unsigned_abs() < b_limit {
            if let Some(mut wsum) = dispatch_wsum_fl_zigzag(bw, chunk_packed) {
                let mut patches_safe = true;
                if chunk_p_start < chunk_p_end
                    && let Some((ref idx_prim, ref vals, p_offset)) = patches
                {
                    let vslice = vals.as_slice::<u64>();
                    match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
                        let islice = idx_prim.as_slice::<I>();
                        for pi in chunk_p_start..chunk_p_end {
                            let pos = (AsPrimitive::<usize>::as_(islice[pi]) - p_offset)
                                - p_range_start;
                            if pos == 0 {
                                continue;
                            }
                            let new_u = vslice[pi];
                            let new_d = ((new_u >> 1) as i64) ^ (-((new_u & 1) as i64));
                            if new_d.unsigned_abs() >= d_limit {
                                patches_safe = false;
                                break;
                            }
                            let old_u = if bw == 0 {
                                0u64
                            } else {
                                unsafe { u64::unchecked_unpack_single(bw, chunk_packed, pos) }
                            };
                            let old_d = ((old_u >> 1) as i64) ^ (-((old_u & 1) as i64));
                            wsum = wsum.wrapping_add(
                                ((FL_CHUNK_SIZE - pos) as i64).wrapping_mul(new_d - old_d),
                            );
                        }
                    });
                }
                if patches_safe {
                    let chunk_sum = (FL_CHUNK_SIZE as i64).wrapping_mul(b_i64).wrapping_add(wsum);
                    match sum.checked_add(chunk_sum) {
                        Some(s) => {
                            sum = s;
                            continue;
                        }
                        None => {
                            return Ok(Some(Scalar::null(DType::Primitive(
                                PType::I64,
                                Nullability::Nullable,
                            ))));
                        }
                    }
                }
            }
        }

        // General L1 stack fallback for partial chunks (`offset > 0` or trailer), `bw > 20`, or
        // extreme values that could wrap `i64`.
        let mut chunk_u64 = [0u64; FL_CHUNK_SIZE];
        if bw > 0 {
            // SAFETY: `chunk_packed` has `16 * bw` words and `chunk_u64` has 1,024 elements.
            unsafe {
                u64::unchecked_unpack(bw, chunk_packed, &mut chunk_u64);
            }
        }
        if chunk_p_start < chunk_p_end
            && let Some((ref idx_prim, ref vals, p_offset)) = patches
        {
            let vslice = vals.as_slice::<u64>();
            match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
                let islice = idx_prim.as_slice::<I>();
                for pi in chunk_p_start..chunk_p_end {
                    let pos =
                        (AsPrimitive::<usize>::as_(islice[pi]) - p_offset) - p_range_start;
                    chunk_u64[pos] = vslice[pi];
                }
            });
        }

        if !(c == 0 && offset > 0) && b_i64.unsigned_abs() < b_limit {
            let mut wsum: i64 = 0;
            let mut mag_or: u64 = 0;
            let mut weight = (chunk_len as i64) - 1;
            for &u in &chunk_u64[1..chunk_len] {
                let di = ((u >> 1) as i64) ^ (-((u & 1) as i64));
                wsum = wsum.wrapping_add(weight.wrapping_mul(di));
                mag_or |= di.unsigned_abs();
                weight -= 1;
            }
            if mag_or < d_limit {
                let chunk_sum = (chunk_len as i64).wrapping_mul(b_i64).wrapping_add(wsum);
                match sum.checked_add(chunk_sum) {
                    Some(s) => {
                        sum = s;
                        continue;
                    }
                    None => {
                        return Ok(Some(Scalar::null(DType::Primitive(
                            PType::I64,
                            Nullability::Nullable,
                        ))));
                    }
                }
            }
        }

        let mut acc = b_i64;
        let emit_start = if c == 0 { offset } else { 0 };
        if emit_start == 0 {
            match sum.checked_add(acc) {
                Some(s) => sum = s,
                None => {
                    return Ok(Some(Scalar::null(DType::Primitive(
                        PType::I64,
                        Nullability::Nullable,
                    ))));
                }
            }
        }
        for (i, &u) in chunk_u64[1..chunk_len].iter().enumerate() {
            let di = ((u >> 1) as i64) ^ (-((u & 1) as i64));
            acc = acc.wrapping_add(di);
            if i + 1 >= emit_start {
                match sum.checked_add(acc) {
                    Some(s) => sum = s,
                    None => {
                        return Ok(Some(Scalar::null(DType::Primitive(
                            PType::I64,
                            Nullability::Nullable,
                        ))));
                    }
                }
            }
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
                            None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                        }
                    }
                    out_idx += 1;
                }
            }
        } else {
            if bits.is_none_or(|b| b.value(out_idx)) {
                match sum.checked_add(acc.into()) {
                    Some(s) => sum = s,
                    None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                }
            }
            out_idx += 1;
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                if bits.is_none_or(|b| b.value(out_idx)) {
                    match sum.checked_add(acc.into()) {
                        Some(s) => sum = s,
                        None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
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
    let can_use_weighted = type_bits >= 16;
    let max_safe_d_bits = (type_bits.saturating_sub(13)).min(42);
    let max_safe_b_bits = (type_bits.saturating_sub(2)).min(52);
    let d_limit = 1u64 << max_safe_d_bits;
    let b_limit = 1u64 << max_safe_b_bits;

    for (c, &base) in bases.iter().enumerate().take(num_chunks) {
        let chunk_start = c * FL_CHUNK_SIZE;
        let chunk_end = min(chunk_start + FL_CHUNK_SIZE, end_pos);
        let chunk_len = chunk_end - chunk_start;

        if can_use_weighted && bits.is_none() && !(c == 0 && offset > 0) {
            let b_i64: i64 = base.into();
            if b_i64.unsigned_abs() < b_limit {
                let mut wsum: i64 = 0;
                let mut mag_or: u64 = 0;
                let mut weight = (chunk_len as i64) - 1;
                for &d in &deltas[(chunk_start + 1)..chunk_end] {
                    let di: i64 = d.into();
                    wsum = wsum.wrapping_add(weight.wrapping_mul(di));
                    mag_or |= di.unsigned_abs();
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
                        None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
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
                            None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                        }
                    }
                    out_idx += 1;
                }
            }
        } else {
            if bits.is_none_or(|b| b.value(out_idx)) {
                match sum.checked_add(acc.into()) {
                    Some(s) => sum = s,
                    None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }
            }
            out_idx += 1;
            for &d in &deltas[(chunk_start + 1)..chunk_end] {
                acc = acc.wrapping_add(&d);
                if bits.is_none_or(|b| b.value(out_idx)) {
                    match sum.checked_add(acc.into()) {
                        Some(s) => sum = s,
                        None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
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

    #[test]
    fn test_sum_kernels_correctness_edge_cases() -> VortexResult<()> {
        use vortex_array::aggregate_fn::fns::sum::sum;

        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // 1. ChunkDelta i8 wrapping (caught the mag_or(-1)==0 bug!)
        let i8_vals: Vec<i8> = (0..2048).map(|i| (-63i8).wrapping_sub(i as i8)).collect();
        let orig_i8 = PrimitiveArray::new(Buffer::from(i8_vals), Validity::NonNullable);
        let cd_i8 = ChunkDelta::compress(&orig_i8)?.into_array();
        assert_eq!(sum(&cd_i8, &mut ctx)?, sum(&orig_i8.into_array(), &mut ctx)?);

        // 2. ChunkDelta i16 wrapping near i16::MIN/MAX
        let i16_vals: Vec<i16> = (0..2048).map(|i| 32000i16.wrapping_add((i * 15) as i16)).collect();
        let orig_i16 = PrimitiveArray::new(Buffer::from(i16_vals), Validity::NonNullable);
        let cd_i16 = ChunkDelta::compress(&orig_i16)?.into_array();
        assert_eq!(sum(&cd_i16, &mut ctx)?, sum(&orig_i16.into_array(), &mut ctx)?);

        // 3. ChunkDelta i64 with nulls, slice, and overflow
        let i64_vals: Vec<i64> = (0..2500).map(|i| 1_000_000 + (i * 13) - (i % 7) * 100).collect();
        let mask: Vec<bool> = (0..2500).map(|i| i % 4 != 0).collect();
        let orig_i64 = PrimitiveArray::new(Buffer::from(i64_vals), Validity::from_iter(mask));
        let cd_i64 = ChunkDelta::compress(&orig_i64)?.into_array();
        assert_eq!(sum(&cd_i64, &mut ctx)?, sum(&orig_i64.clone().into_array(), &mut ctx)?);
        let cd_slice = cd_i64.slice(517..2100)?;
        let orig_slice = orig_i64.into_array().slice(517..2100)?;
        assert_eq!(sum(&cd_slice, &mut ctx)?, sum(&orig_slice, &mut ctx)?);

        // 4. ChunkDelta i64 overflow -> Nullable null scalar
        let ovf_vals: Vec<i64> = vec![i64::MAX / 2; 10];
        let orig_ovf = PrimitiveArray::new(Buffer::from(ovf_vals), Validity::NonNullable);
        let cd_ovf = ChunkDelta::compress(&orig_ovf)?.into_array();
        let cd_ovf_sum = sum(&cd_ovf, &mut ctx)?;
        let exp_ovf_sum = sum(&orig_ovf.into_array(), &mut ctx)?;
        assert_eq!(cd_ovf_sum, exp_ovf_sum);
        assert!(cd_ovf_sum.is_null());
        assert!(cd_ovf_sum.dtype().is_nullable());

        // 5. FoR + BitPacked (including patches, nulls, slices, and wrapping)
        let for_vals: Vec<i64> = (0..2500)
            .map(|i| if i == 500 { 10_000_000 } else { 5000 + (i % 64) })
            .collect();
        let orig_for = PrimitiveArray::new(Buffer::from(for_vals), Validity::NonNullable);
        let for_arr = crate::FoR::encode(orig_for.clone(), &mut ctx)?.into_array();
        assert_eq!(sum(&for_arr, &mut ctx)?, sum(&orig_for.clone().into_array(), &mut ctx)?);
        let for_slice = for_arr.slice(13..2200)?;
        let orig_for_slice = orig_for.into_array().slice(13..2200)?;
        assert_eq!(sum(&for_slice, &mut ctx)?, sum(&orig_for_slice, &mut ctx)?);

        // 6. BitPacked with patches and overflow
        let bp_ovf = PrimitiveArray::new(Buffer::from(vec![u64::MAX / 2; 16]), Validity::NonNullable);
        let bp_arr = crate::bitpack_compress::bitpack_encode(&bp_ovf, 63, None, &mut ctx)?.into_array();
        let bp_sum = sum(&bp_arr, &mut ctx)?;
        assert_eq!(bp_sum, sum(&bp_ovf.into_array(), &mut ctx)?);
        assert!(bp_sum.is_null());
        assert!(bp_sum.dtype().is_nullable());

        Ok(())
    }
}
