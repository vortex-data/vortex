// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`PivcoTokens`]: `u16` arrays coded as a high byte and a low byte conditioned on it.
//!
//! A `u16` column with a large alphabet, such as the token codes of a substring dictionary, has
//! more distinct values than the 256-symbol PIVCO byte codec can code directly. [`PivcoTokens`]
//! splits every value into its high and low byte, codes the high bytes as one [`PivcoBytes`]
//! child, and groups the low bytes by their high byte, coding each group as a [`PivcoBytes`] child
//! with a tree of its own. Since `H(value) = H(high) + H(low | high)`, the result approaches the
//! order-0 entropy of the values, which coding the two bytes independently does not.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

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
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ByteOptions;
use crate::PivcoBytes;

mod plugin;
#[cfg(test)]
mod tests;

/// The serialized and in-memory [`ArrayId`] of [`PivcoTokens`] (`"vortex.pivco_tokens"`).
pub fn pivco_tokens_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.pivco_tokens");
    *ID
}

/// Index of the high-byte slot.
const HI_SLOT: usize = 0;
/// Index of the optional validity slot.
const VALIDITY_SLOT: usize = 1;
/// Index of the first low-byte group slot.
const GROUPS_OFFSET: usize = 2;

/// Groups shorter than this keep their low bytes uncompressed, since a tree would cost more than
/// it saves.
pub const MIN_CODED_GROUP_LEN: usize = 64;

/// Serialized protobuf metadata for a [`PivcoTokensArray`].
///
/// Children are, in order, the `u8` high bytes, the validity when `has_validity` is set, and one
/// `u8` child of low bytes for each high byte in `group_his`.
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct PivcoTokensMetadata {
    /// Whether a validity child follows the high bytes.
    #[prost(bool, tag = "1")]
    pub has_validity: bool,
    /// The high byte of each low-byte group, strictly increasing.
    #[prost(bytes = "vec", tag = "2")]
    pub group_his: Vec<u8>,
    /// The length of each low-byte group.
    #[prost(uint64, repeated, tag = "3")]
    pub group_lens: Vec<u64>,
}

/// A [`PivcoTokens`]-encoded Vortex array.
pub type PivcoTokensArray = Array<PivcoTokens>;

/// Marker struct for the `vortex.pivco_tokens` encoding.
#[derive(Clone, Debug)]
pub struct PivcoTokens;

/// The high byte of each low-byte group; everything else is in the children.
#[derive(Clone, Debug, Default)]
pub struct PivcoTokensData {
    group_his: Arc<[u8]>,
}

impl PivcoTokensData {
    /// The high byte of each low-byte group, strictly increasing.
    pub fn group_his(&self) -> &[u8] {
        &self.group_his
    }
}

impl Display for PivcoTokensData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "groups: {}", self.group_his.len())
    }
}

impl ArrayHash for PivcoTokensData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.group_his.hash(state);
    }
}

impl ArrayEq for PivcoTokensData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.group_his == other.group_his
    }
}

/// Typed accessors for [`PivcoTokensArray`] and `ArrayView<'_, PivcoTokens>`.
pub trait PivcoTokensArrayExt {
    /// The `u8` high bytes.
    fn hi(&self) -> &ArrayRef;
    /// The validity child, if any.
    fn validity_child(&self) -> Option<&ArrayRef>;
    /// The `u8` low-byte groups, one per entry of [`PivcoTokensData::group_his`].
    fn groups(&self) -> impl Iterator<Item = &ArrayRef>;
}

impl PivcoTokensArrayExt for ArrayView<'_, PivcoTokens> {
    fn hi(&self) -> &ArrayRef {
        self.slots()[HI_SLOT]
            .as_ref()
            .unwrap_or_else(|| vortex_panic!("PivcoTokensArray hi slot is empty"))
    }

    fn validity_child(&self) -> Option<&ArrayRef> {
        self.slots()[VALIDITY_SLOT].as_ref()
    }

    fn groups(&self) -> impl Iterator<Item = &ArrayRef> {
        self.slots()[GROUPS_OFFSET..].iter().map(|slot| {
            slot.as_ref()
                .unwrap_or_else(|| vortex_panic!("PivcoTokensArray group slot is empty"))
        })
    }
}

impl PivcoTokens {
    /// Constructs a validated [`PivcoTokensArray`] from its children.
    pub fn try_new(
        nullability: Nullability,
        hi: ArrayRef,
        validity: Validity,
        group_his: Vec<u8>,
        groups: Vec<ArrayRef>,
    ) -> VortexResult<PivcoTokensArray> {
        let len = hi.len();
        let mut slots = Vec::with_capacity(GROUPS_OFFSET + groups.len());
        slots.push(Some(hi));
        slots.push(validity_to_child(&validity, len));
        slots.extend(groups.into_iter().map(Some));
        Array::try_from_parts(ArrayParts::new(
            PivcoTokens,
            DType::Primitive(PType::U16, nullability),
            len,
            PivcoTokensData {
                group_his: group_his.into(),
            },
            slots.into(),
        ))
    }

    /// Splits a `u16` array into its high bytes and its low bytes grouped by high byte, returning
    /// the high bytes, the array's validity, the high byte of each group, and the groups. Null
    /// values are split as zero.
    pub fn split(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoTokensParts> {
        let dtype = array.dtype();
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U16, _)),
            "PivcoTokens can only encode u16 arrays, got {dtype}"
        );
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let values = array.as_slice::<u16>();

        let mut his = BufferMut::<u8>::with_capacity(values.len());
        let mut groups: Vec<BufferMut<u8>> = (0..256).map(|_| BufferMut::empty()).collect();
        for (i, &value) in values.iter().enumerate() {
            let value = if mask.value(i) { value } else { 0 };
            let [lo, hi] = value.to_le_bytes();
            his.push(hi);
            groups[usize::from(hi)].push(lo);
        }
        let mut group_his = Vec::new();
        let mut los = Vec::new();
        for (hi, group) in groups.into_iter().enumerate() {
            if !group.is_empty() {
                group_his.push(u8::try_from(hi)?);
                los.push(PrimitiveArray::new(group.freeze(), Validity::NonNullable));
            }
        }
        Ok(PivcoTokensParts {
            nullability: dtype.nullability(),
            hi: PrimitiveArray::new(his.freeze(), Validity::NonNullable),
            validity,
            group_his,
            groups: los,
        })
    }

    /// Encodes a `u16` array, coding its high bytes and each group of low bytes with
    /// [`PivcoBytes`]. Null values are coded as zero.
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<PivcoTokensArray> {
        let parts = Self::split(array, ctx)?;
        let hi = PivcoBytes::encode_with_options(parts.hi.as_view(), opts, ctx)?.into_array();
        let groups = parts
            .groups
            .into_iter()
            .map(|group| {
                Ok(if group.len() < MIN_CODED_GROUP_LEN {
                    group.into_array()
                } else {
                    PivcoBytes::encode_with_options(group.as_view(), opts, ctx)?.into_array()
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Self::try_new(
            parts.nullability,
            hi,
            parts.validity,
            parts.group_his,
            groups,
        )
    }
}

/// A `u16` array split by [`PivcoTokens::split`], before its children are coded.
#[derive(Debug)]
pub struct PivcoTokensParts {
    /// The nullability of the array.
    pub nullability: Nullability,
    /// The high byte of every value.
    pub hi: PrimitiveArray,
    /// The validity of the array.
    pub validity: Validity,
    /// The high byte of each group, strictly increasing.
    pub group_his: Vec<u8>,
    /// The low bytes of the values with each high byte, in order.
    pub groups: Vec<PrimitiveArray>,
}

impl VTable for PivcoTokens {
    type TypedArrayData = PivcoTokensData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        pivco_tokens_id()
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Primitive(PType::U16, _)),
            "PivcoTokensArray requires a u16 dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            slots.len(),
            GROUPS_OFFSET + data.group_his.len(),
            "PivcoTokensArray slot count"
        );
        vortex_ensure!(
            data.group_his.is_sorted_by(|a, b| a < b),
            "PivcoTokensArray group high bytes must be strictly increasing"
        );
        let u8_dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let hi = slots[HI_SLOT]
            .as_ref()
            .ok_or_else(|| vortex_err!("PivcoTokensArray is missing its hi child"))?;
        vortex_ensure_eq!(
            hi.dtype(),
            &u8_dtype,
            "PivcoTokensArray hi must be non-nullable u8"
        );
        vortex_ensure_eq!(hi.len(), len, "PivcoTokensArray hi length");
        let mut total = 0usize;
        for slot in &slots[GROUPS_OFFSET..] {
            let group = slot
                .as_ref()
                .ok_or_else(|| vortex_err!("PivcoTokensArray is missing a group child"))?;
            vortex_ensure_eq!(
                group.dtype(),
                &u8_dtype,
                "PivcoTokensArray groups must be non-nullable u8"
            );
            total += group.len();
        }
        vortex_ensure_eq!(total, len, "PivcoTokensArray group lengths must sum to len");
        let validity = child_to_validity(slots[VALIDITY_SLOT].as_ref(), dtype.nullability());
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(validity_len, len, "PivcoTokensArray validity length");
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("PivcoTokensArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure!(buffers.is_empty(), "PivcoTokensArray has no buffers");
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            array.data().clone(),
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(array: ArrayView<'_, Self>, idx: usize) -> String {
        match idx {
            HI_SLOT => "hi".to_string(),
            VALIDITY_SLOT => "validity".to_string(),
            _ => format!("lo[{}]", array.data().group_his[idx - GROUPS_OFFSET]),
        }
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let view = array.as_view();
        let his = view.hi().clone().execute::<PrimitiveArray>(ctx)?;
        let his = his.as_slice::<u8>();

        // `cursors[hi]` walks the low bytes of the group with that high byte.
        let mut groups: Vec<Option<Buffer<u8>>> = vec![None; 256];
        for (&hi, group) in view.data().group_his.iter().zip(view.groups()) {
            groups[usize::from(hi)] = Some(
                group
                    .clone()
                    .execute::<PrimitiveArray>(ctx)?
                    .into_buffer::<u8>(),
            );
        }
        let mut cursors = [0usize; 256];
        let mut values = BufferMut::<u16>::with_capacity(his.len());
        for &hi in his {
            let h = usize::from(hi);
            let lo = groups[h]
                .as_ref()
                .and_then(|group| group.get(cursors[h]))
                .ok_or_else(|| {
                    vortex_err!("PivcoTokensArray group {hi} has fewer values than its high bytes")
                })?;
            cursors[h] += 1;
            values.push(u16::from_le_bytes([*lo, hi]));
        }
        Ok(ExecutionResult::done(
            PrimitiveArray::new(values.freeze(), view.pivco_tokens_validity()).into_array(),
        ))
    }
}

/// The array's [`Validity`], read from its validity slot.
trait PivcoTokensValidity {
    fn pivco_tokens_validity(&self) -> Validity;
}

impl PivcoTokensValidity for ArrayView<'_, PivcoTokens> {
    fn pivco_tokens_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl ValidityVTable<PivcoTokens> for PivcoTokens {
    fn validity(array: ArrayView<'_, PivcoTokens>) -> VortexResult<Validity> {
        Ok(array.pivco_tokens_validity())
    }
}

impl OperationsVTable<PivcoTokens> for PivcoTokens {
    type ProbeState = ();

    /// Reads the high byte, counts its earlier occurrences, and reads that entry of its group.
    fn scalar_at(
        array: ArrayView<'_, PivcoTokens>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        if index >= array.len() {
            vortex_bail!(
                "PivcoTokensArray index {index} out of bounds for len {}",
                array.len()
            );
        }
        let nullability = array.dtype().nullability();
        if !array.array().is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let hi = array
            .hi()
            .execute_scalar(index, ctx)?
            .as_primitive()
            .as_opt::<u8>()
            .flatten()
            .ok_or_else(|| vortex_err!("PivcoTokensArray hi[{index}] is null"))?;
        let earlier = array.hi().slice(0..index)?.execute::<PrimitiveArray>(ctx)?;
        let rank = earlier
            .as_slice::<u8>()
            .iter()
            .filter(|&&h| h == hi)
            .count();
        let group_idx = array
            .data()
            .group_his
            .binary_search(&hi)
            .map_err(|_| vortex_err!("PivcoTokensArray has no group for high byte {hi}"))?;
        let group = array
            .groups()
            .nth(group_idx)
            .ok_or_else(|| vortex_err!("PivcoTokensArray group {group_idx} is missing"))?;
        let lo = group
            .execute_scalar(rank, ctx)?
            .as_primitive()
            .as_opt::<u8>()
            .flatten()
            .ok_or_else(|| vortex_err!("PivcoTokensArray group {hi}[{rank}] is null"))?;
        Ok(Scalar::primitive(u16::from_le_bytes([lo, hi]), nullability))
    }
}
