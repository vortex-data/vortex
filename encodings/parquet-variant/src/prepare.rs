// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scheduler-visible lowering of logical Variant storage for Arrow export.
//! Plans own arrays in slots, including unequal chunk and nested-list child domains.

use std::fmt::{Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::list::{ListArrayExt, ListArraySlotsExt};
use vortex_array::arrays::masked::{MaskedArrayExt, MaskedArraySlotsExt};
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::arrays::{
    Chunked, Constant, List, ListArray, Masked, Struct, StructArray, Variant,
};
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::{DType, FieldName, FieldNames};
use vortex_array::matcher::Matcher;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::{OperationsVTable, VTable, ValidityVTable, with_empty_buffers};
use vortex_array::{
    Array, ArrayEq, ArrayHash, ArrayParts, ArrayRef, ArraySlots, ArrayView, EqMode, ExecutionCtx,
    ExecutionResult, IntoArray,
};
use vortex_error::{
    VortexError, VortexExpect, VortexResult, vortex_ensure, vortex_err, vortex_panic,
};
use vortex_session::registry::CachedId;

use crate::arrow::{
    attach_typed_value, constant_null_variant_storage, empty_variant_storage, is_non_empty_chunked,
};
use crate::builder::StorageBuilder;
use crate::{ParquetVariant, ParquetVariantArraySlotsExt};

/// Return a lazy, logically equivalent plan lowering Variant to Parquet Variant storage.
///
/// The returned array keeps the input dtype/length. Execute it with the `ParquetVariant` goal through
/// the normal scheduler; metadata/value/typed-value children remain lazy for their own consumers.
/// No Arrow target/options are needed until exporting those exposed storage children.
pub fn prepare_variant_for_arrow(array: ArrayRef) -> VortexResult<ArrayRef> {
    with_typed_value(array, None)
}

pub(crate) fn with_typed_value(
    array: ArrayRef,
    typed_value: Option<ArrayRef>,
) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        array.dtype().is_variant(),
        "Variant Arrow preparation requires a Variant dtype"
    );
    if array.is::<ParquetVariant>() {
        return attach_typed_value(array, typed_value);
    }
    if let Some(typed) = &typed_value {
        vortex_ensure!(
            typed.len() == array.len(),
            "Variant typed storage must be row-aligned"
        );
    }
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let dtype = array.dtype().clone();
    let len = array.len();
    let slots: ArraySlots = [Some(array), typed_value].into_iter().collect();
    Array::try_from_parts(ArrayParts::new(
        PrepareStorage,
        dtype,
        len,
        PlanData {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            entries: Vec::new(),
            chunks: None,
        },
        slots,
    ))
    .map(IntoArray::into_array)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Role {
    Source,
    Storage,
    Object,
    Typed,
    Field,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    path: Vec<usize>,
    role: Role,
}
impl Key {
    fn new(path: &[usize], role: Role) -> Self {
        Self {
            path: path.to_vec(),
            role,
        }
    }
}
fn at(path: &[usize], index: usize) -> Vec<usize> {
    let mut result = path.to_vec();
    result.push(index);
    result
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Entry {
    key: Key,
    slot: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PlanData {
    id: u64,
    entries: Vec<Entry>,
    chunks: Option<ChunkProgress>,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ChunkProgress {
    slots: Vec<usize>,
    next: usize,
}
impl Display for PlanData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "Variant Arrow preparation {}", self.id)
    }
}
impl ArrayEq for PlanData {
    fn array_eq(&self, other: &Self, _: EqMode) -> bool {
        self == other
    }
}
impl ArrayHash for PlanData {
    fn array_hash<H: Hasher>(&self, h: &mut H, _: EqMode) {
        self.hash(h);
    }
}

#[derive(Clone, Copy, Debug)]
enum Goal {
    Source,
    Object,
    Storage,
}
impl Goal {
    fn matches(self, array: &ArrayRef) -> bool {
        match self {
            Self::Source => SourceShape::matches(array),
            Self::Object => array.is::<Struct>(),
            Self::Storage => array.is::<ParquetVariant>(),
        }
    }
}
struct SourceShape;
impl Matcher for SourceShape {
    type Match<'a> = &'a ArrayRef;
    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is_empty()
            || array.is::<Variant>()
            || array.is::<ParquetVariant>()
            || array.is::<Constant>()
            || array.is::<Masked>()
            || is_non_empty_chunked(array))
        .then_some(array)
    }
}

enum Pending {
    Need(usize, Goal),
    Error(VortexError),
}
impl From<VortexError> for Pending {
    fn from(error: VortexError) -> Self {
        Self::Error(error)
    }
}
type Step<T> = Result<T, Pending>;
struct Plan {
    data: PlanData,
    slots: ArraySlots,
}
impl Plan {
    fn get(&self, key: &Key) -> Option<ArrayRef> {
        self.data
            .entries
            .iter()
            .find(|entry| &entry.key == key)
            .and_then(|entry| self.slots[entry.slot].clone())
    }
    fn keep(&mut self, key: Key, array: ArrayRef) -> ArrayRef {
        let slot = self.slots.len();
        self.slots.push(Some(array.clone()));
        self.data.entries.push(Entry { key, slot });
        array
    }
    fn need(
        &mut self,
        key: Key,
        goal: Goal,
        make: impl FnOnce() -> VortexResult<ArrayRef>,
    ) -> Step<ArrayRef> {
        let array = if let Some(array) = self.get(&key) {
            array
        } else {
            let array = make()?;
            self.keep(key.clone(), array)
        };
        if goal.matches(&array) {
            return Ok(array);
        }
        let slot = self
            .data
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .vortex_expect("preparation dependency")
            .slot;
        Err(Pending::Need(slot, goal))
    }
    fn storage(
        &mut self,
        path: &[usize],
        source: ArrayRef,
        typed: Option<ArrayRef>,
    ) -> Step<ArrayRef> {
        self.need(Key::new(path, Role::Storage), Goal::Storage, || {
            with_typed_value(source, typed)
        })
    }
}

fn lower(plan: &mut Plan) -> Step<ArrayRef> {
    let original = plan.slots[0]
        .as_ref()
        .vortex_expect("Variant preparation source")
        .clone();
    let incoming = plan.slots[1].clone();
    let source = plan.need(Key::new(&[], Role::Source), Goal::Source, || Ok(original))?;
    if let Some(variant) = source.as_opt::<Variant>() {
        let typed = if let Some(shredded) = variant.shredded() {
            if incoming.is_some() {
                return Err(vortex_err!(
                    "multiple levels of Variant shredding are unsupported during Arrow export"
                )
                .into());
            }
            Some(typed(plan, &[1], shredded.clone())?)
        } else {
            incoming
        };
        return plan.storage(&[0], variant.core_storage().clone(), typed);
    }
    if source.is::<ParquetVariant>() {
        return Ok(attach_typed_value(source, incoming)?);
    }
    if source.is_empty() {
        return Ok(empty_variant_storage(source.dtype(), incoming)?);
    }
    if is_non_empty_chunked(&source) {
        if plan.data.chunks.is_none() {
            let chunks = source.as_::<Chunked>();
            let mut offset = 0;
            let mut slots = Vec::with_capacity(chunks.nchunks());
            for chunk in chunks.iter_chunks() {
                let end = offset + chunk.len();
                // Preserve native typed-row slicing before each chunk lowers. Prepare these
                // dependency descriptors once; do not rebuild every earlier chunk on retry.
                let typed = incoming
                    .as_ref()
                    .map(|typed| typed.slice(offset..end))
                    .transpose()?;
                let child = with_typed_value(chunk.clone(), typed)?;
                let slot = plan.slots.len();
                plan.slots.push(Some(child));
                slots.push(slot);
                offset = end;
            }
            plan.data.chunks = Some(ChunkProgress { slots, next: 0 });
        }
        let progress = plan
            .data
            .chunks
            .as_mut()
            .vortex_expect("chunk preparation progress");
        while progress.next < progress.slots.len() {
            let slot = progress.slots[progress.next];
            if !plan.slots[slot]
                .as_ref()
                .vortex_expect("chunk dependency")
                .is::<ParquetVariant>()
            {
                return Err(Pending::Need(slot, Goal::Storage));
            }
            progress.next += 1;
        }
        // All storage dependencies are prepared. Append their untouched children only once.
        let mut builder = StorageBuilder::new(source.dtype());
        for &slot in &progress.slots {
            builder.append(
                plan.slots[slot]
                    .as_ref()
                    .vortex_expect("prepared chunk")
                    .as_::<ParquetVariant>(),
            )?;
        }
        return Ok(builder.finish_storage()?);
    }
    if let Some(masked) = source.as_opt::<Masked>() {
        let child = plan.storage(&[3], masked.child().clone(), incoming)?;
        let child = child.as_::<ParquetVariant>();
        return Ok(ParquetVariant::try_new(
            masked.masked_validity(),
            child.metadata().clone(),
            child.value().cloned(),
            child.typed_value().cloned(),
        )?
        .into_array());
    }
    if let Some(constant) = source.as_opt::<Constant>() {
        let scalar = constant.scalar();
        if scalar.is_null() || scalar.as_variant().is_variant_null() == Some(true) {
            return Ok(constant_null_variant_storage(
                scalar,
                source.len(),
                incoming,
            )?);
        }
        return Err(vortex_err!("cannot export non-null constant Variant to Arrow").into());
    }
    Err(vortex_err!("cannot export Variant without ParquetVariant core storage").into())
}

/// Rebuild a logical shredded tree's physical field shells without executing its values.
fn typed(plan: &mut Plan, path: &[usize], source: ArrayRef) -> Step<ArrayRef> {
    let key = Key::new(path, Role::Typed);
    if let Some(array) = plan.get(&key) {
        return Ok(array);
    }
    let result = if let Some(list) = source.as_opt::<List>() {
        let elements = field(plan, &at(path, 0), list.elements().clone())?;
        if elements.len() != list.elements().len() {
            return Err(
                vortex_err!("shredded list field wrapping must preserve element count").into(),
            );
        }
        // SAFETY: only each row's element schema is wrapped. Element count, original validated
        // offsets, outer validity and list length are unchanged; no offset or value is loaded.
        unsafe { ListArray::new_unchecked(elements, list.offsets().clone(), list.list_validity()) }
            .into_array()
    } else {
        let source = if source.dtype().is_struct() && !source.is::<Struct>() {
            plan.need(Key::new(path, Role::Object), Goal::Object, || Ok(source))?
        } else {
            source
        };
        if let Some(object) = source.as_opt::<Struct>() {
            let mut names = Vec::with_capacity(object.names().len());
            let mut fields = Vec::with_capacity(object.names().len());
            for (index, (name, child)) in object
                .names()
                .iter()
                .zip(object.iter_unmasked_fields())
                .enumerate()
            {
                names.push(FieldName::from(name.as_ref()));
                fields.push(field(plan, &at(path, index), child.clone())?);
            }
            StructArray::try_new(
                FieldNames::from_iter(names),
                fields,
                object.len(),
                object.validity()?,
            )?
            .into_array()
        } else {
            source
        }
    };
    Ok(plan.keep(key, result))
}

fn field(plan: &mut Plan, path: &[usize], source: ArrayRef) -> Step<ArrayRef> {
    let key = Key::new(path, Role::Field);
    if let Some(array) = plan.get(&key) {
        return Ok(array);
    }
    let len = source.len();
    let result = if let Some(variant) = source.as_opt::<Variant>() {
        let core = plan.storage(&at(path, 0), variant.core_storage().clone(), None)?;
        let core = core.as_::<ParquetVariant>();
        let value = core.value().cloned().ok_or_else(|| vortex_err!("cannot rebuild Parquet shredded field: partially shredded Variant has no residual value"))?;
        let mut names = vec![FieldName::from("value")];
        let mut fields = vec![value];
        if let Some(shredded) = variant.shredded() {
            names.push(FieldName::from("typed_value"));
            fields.push(typed(plan, &at(path, 1), shredded.clone())?);
        }
        StructArray::try_new(
            FieldNames::from_iter(names),
            fields,
            len,
            Validity::NonNullable,
        )?
        .into_array()
    } else {
        let value = typed(plan, &at(path, 2), source)?;
        StructArray::try_new(
            FieldNames::from_iter([FieldName::from("typed_value")]),
            vec![value],
            len,
            Validity::NonNullable,
        )?
        .into_array()
    };
    Ok(plan.keep(key, result))
}

#[derive(Clone, Debug)]
struct PrepareStorage;
impl VTable for PrepareStorage {
    type TypedArrayData = PlanData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> vortex_array::ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet_variant.prepare_arrow");
        *ID
    }
    fn validate(
        &self,
        data: &PlanData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            slots.len() >= 2 && dtype.is_variant(),
            "Variant preparation layout"
        );
        let source = slots[0]
            .as_ref()
            .vortex_expect("Variant preparation source");
        vortex_ensure!(
            source.dtype() == dtype && source.len() == len,
            "Variant preparation source shape"
        );
        if let Some(typed) = &slots[1] {
            vortex_ensure!(typed.len() == len, "Variant typed rows");
        }
        let chunk_slots = data
            .chunks
            .as_ref()
            .map_or(0, |progress| progress.slots.len());
        vortex_ensure!(
            slots.len() == data.entries.len() + chunk_slots + 2,
            "Variant preparation dependency slots"
        );
        // Dependency indices are private, append-only constructor metadata. All actual
        // lookups are checked indexing; do not rescan the growing table on every resume.
        if let Some(progress) = &data.chunks {
            vortex_ensure!(
                progress.next <= progress.slots.len(),
                "Variant chunk cursor"
            );
        }
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("Variant preparation has no buffers")
    }
    fn buffer_name(_: ArrayView<'_, Self>, _: usize) -> Option<String> {
        None
    }
    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }
    fn slot_name(_: ArrayView<'_, Self>, index: usize) -> String {
        format!("preparation_{index}")
    }
    fn execute(array: Array<Self>, _: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let parts = match array.try_into_parts() {
            Ok(parts) => parts,
            Err(array) => ArrayParts::new(
                PrepareStorage,
                array.dtype().clone(),
                array.len(),
                array.data().clone(),
                array.slots().iter().cloned().collect(),
            ),
        };
        let dtype = parts.dtype;
        let len = parts.len;
        let mut plan = Plan {
            data: parts.data,
            slots: parts.slots,
        };
        match lower(&mut plan) {
            Ok(storage) => Ok(ExecutionResult::done(storage)),
            Err(Pending::Error(error)) => Err(error),
            Err(Pending::Need(slot, goal)) => {
                let next = Array::try_from_parts(ArrayParts::new(
                    PrepareStorage,
                    dtype,
                    len,
                    plan.data,
                    plan.slots,
                ))?;
                Ok(match goal {
                    Goal::Source => ExecutionResult::execute_slot::<SourceShape>(next, slot),
                    Goal::Object => ExecutionResult::execute_slot::<Struct>(next, slot),
                    Goal::Storage => ExecutionResult::execute_slot::<ParquetVariant>(next, slot),
                })
            }
        }
    }
}
impl OperationsVTable<PrepareStorage> for PrepareStorage {
    type ProbeState = ();
    fn scalar_at(
        array: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        array.slots()[0]
            .as_ref()
            .vortex_expect("Variant source")
            .execute_scalar(index, ctx)
    }
}
impl ValidityVTable<PrepareStorage> for PrepareStorage {
    fn validity(array: ArrayView<'_, Self>) -> VortexResult<Validity> {
        array.slots()[0]
            .as_ref()
            .vortex_expect("Variant source")
            .validity()
    }
}
