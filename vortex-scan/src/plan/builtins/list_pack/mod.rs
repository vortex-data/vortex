// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod element_index;
pub(crate) mod execute;
pub(crate) mod lengths;

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use vortex_array::EmptyMetadata;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

pub use self::element_index::ElementIndex;
use self::execute::ListSource;
use crate::execution::operators::UNBOUNDED;
use crate::plan::pipeline::Chain;
use crate::plan::pipeline::Compiler;
use crate::plan::pipeline::Scan;
use crate::plan::selection::selected_slice;
use crate::plan::weight::values_per_row;

use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;

const ELEMENTS: usize = 0;
const OFFSETS: usize = 1;
const VALIDITY: usize = 2;

/// Assembles a list from slots `[elements, offsets, validity]`, with validity present exactly
/// when the list is nullable.
#[derive(Clone, Debug)]
pub struct ListPack;

/// Operator-specific list assembly data.
#[derive(Clone, Debug, Default)]
pub struct ListPackData {
    /// Which element rows hold which lists, when the storage format records it.
    index: Option<ElementIndex>,
}

/// A plan that assembles a list from its children.
pub type ListPackPlan = Plan<ListPack>;

impl ListPackPlan {
    /// Creates a list assembly from potentially unbuilt slots without validation.
    ///
    /// # Safety
    ///
    /// `slots` must be `[elements, offsets, validity]`. `dtype` must be a list whose element
    /// dtype matches the elements child. The offsets child must be a non-nullable integer with
    /// `row_count + 1` rows. A non-nullable boolean validity child with `row_count` rows must be
    /// present exactly when `dtype` is nullable.
    pub unsafe fn from_slots_unchecked(dtype: DType, row_count: u64, slots: PlanSlots) -> Self {
        PlanParts {
            vtable: ListPack,
            dtype,
            row_count,
            slots,
            data: ListPackData::default(),
        }
        .into_typed()
    }

    /// [`Self::from_slots_unchecked`], with an index of the element rows that hold the lists.
    ///
    /// # Safety
    ///
    /// As for [`Self::from_slots_unchecked`]. `index` must anchor lists of this plan at the
    /// element rows their stored offsets give.
    pub unsafe fn from_slots_indexed_unchecked(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        index: Option<ElementIndex>,
    ) -> Self {
        PlanParts {
            vtable: ListPack,
            dtype,
            row_count,
            slots,
            data: ListPackData { index },
        }
        .into_typed()
    }

    /// The index of the element rows that hold the lists, when the storage format records one.
    pub fn element_index(&self) -> Option<&ElementIndex> {
        self.data().index.as_ref()
    }

    /// Creates a list assembly from `elements` and `offsets`.
    ///
    /// `validity` is required exactly when `nullability` is [`Nullability::Nullable`]. The row
    /// domain is one fewer than the number of offsets.
    pub fn try_new(
        nullability: Nullability,
        row_count: u64,
        elements: PlanRef,
        offsets: PlanRef,
        validity: Option<PlanRef>,
    ) -> VortexResult<Self> {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), nullability);
        let slots = [Some(elements), Some(offsets), validity]
            .into_iter()
            .collect();
        validate_slots(&dtype, row_count, &slots)?;

        // SAFETY: All slot shape invariants were validated above.
        Ok(unsafe { Self::from_slots_unchecked(dtype, row_count, slots) })
    }

    /// Returns the plan producing list elements.
    pub fn elements(&self) -> VortexResult<PlanRef> {
        self.slot_required(ELEMENTS)
    }

    /// Returns the plan producing list offsets.
    pub fn offsets(&self) -> VortexResult<PlanRef> {
        self.slot_required(OFFSETS)
    }

    /// Returns the plan producing list validity, if the list is nullable.
    pub fn validity(&self) -> VortexResult<Option<PlanRef>> {
        self.slot(VALIDITY)
    }
}

impl PlanVTable for ListPack {
    type PlanData = ListPackData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.list_pack");
        *ID
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        // Nullability is recoverable from the plan dtype.
        Some(EmptyMetadata)
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        _data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        validate_slots(plan.dtype(), plan.row_count(), slots)
    }

    fn slot_name(_plan: &Plan<Self>, slot: usize) -> Cow<'_, str> {
        match slot {
            ELEMENTS => Cow::Borrowed("elements"),
            OFFSETS => Cow::Borrowed("offsets"),
            VALIDITY => Cow::Borrowed("validity"),
            _ => Cow::Owned(format!("slot[{slot}]")),
        }
    }

    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        // Only the offsets from the first selected list to the last are needed.
        let Some((span, mask)) = selected_slice(mask, 0..mask.len()) else {
            return Ok(None);
        };
        let rows = rows.start + span.start as u64..rows.start + span.end as u64;
        let offsets = plan.offsets()?;
        let list_rows = rows.clone();
        let offset_rows = rows.start..rows.end + 1;
        let Some(offsets_chain) =
            compiler.compile(&offsets, offset_rows, &Mask::new_true(mask.len() + 1))?
        else {
            vortex_bail!("ListPack offsets compiled to nothing");
        };
        let mut chains = vec![offsets_chain];
        let validity = plan.validity()?;
        if let Some(validity) = &validity {
            let Some(chain) = compiler.compile(validity, rows, &mask)? else {
                vortex_bail!("ListPack validity compiled to nothing");
            };
            chains.push(chain);
        }
        let elements = plan.elements()?;
        // The element segments the lists need are asked for with the offsets, a round before the
        // offsets can say which they are, and are registered like any segment the chain reads,
        // so that a filter prefetches them and a nested list reads ahead too. An index names
        // rows that hold all of them; without one they are guessed from the average list.
        let element_rows = elements.row_count();
        let ahead = match plan.element_index().and_then(thinned) {
            Some(index) => index.element_selection(
                &list_rows,
                &mask,
                values_per_row(&elements)?,
                exact_ahead(),
            )?,
            None => guess_elements(&list_rows, &mask, plan.row_count(), element_rows)
                .map(|guess| -> VortexResult<_> {
                    let len = usize::try_from(guess.end - guess.start)?;
                    Ok((guess, Mask::new_true(len)))
                })
                .transpose()?,
        };
        let ahead = match ahead {
            Some((rows, mask)) => Scan::segments(compiler.session(), &elements, rows, &mask)?,
            None => Vec::new(),
        };
        for &segment in &ahead {
            compiler.register_segment(segment);
        }
        let source = ListSource::new(
            elements,
            offsets.dtype().clone(),
            validity.is_some(),
            mask,
            compiler.values().clone(),
            compiler.row_offset(),
            ahead,
        );
        Ok(Some(compiler.join_with(chains, |_| UNBOUNDED, source)))
    }
}

/// The index a scan uses.
///
/// Experiment (experiments/list-v2): `VORTEX_LIST_INDEX=off` ignores the index and
/// `VORTEX_LIST_INDEX=<n>` keeps every `n`-th anchor of it.
fn thinned(index: &ElementIndex) -> Option<Cow<'_, ElementIndex>> {
    let index = match std::env::var("VORTEX_LIST_INDEX") {
        Ok(stride) => Cow::Owned(index.thinned(stride.parse().ok()?)),
        Err(_) => Cow::Borrowed(index),
    };
    // Experiment: `VORTEX_LIST_SMALL_READ=<values>` overrides what is read without an estimate.
    Some(match std::env::var("VORTEX_LIST_SMALL_READ") {
        Ok(values) => Cow::Owned(index.into_owned().with_small_read(values.parse().ok()?)),
        Err(_) => index,
    })
}

/// Whether an index is read for every element row the lists can hold, and not only for those
/// a short run of them probably holds.
///
/// Experiment (experiments/list-v2): `VORTEX_LIST_INDEX_EXACT` set.
fn exact_ahead() -> bool {
    std::env::var_os("VORTEX_LIST_INDEX_EXACT").is_some()
}

/// The fraction of the guessed element span read on either side of it, for lists that are
/// longer or shorter than the average.
const AHEAD_SLACK: f64 = 0.1;

/// The element rows the lists `rows` of a column of `lists` lists and `elements` elements are
/// guessed to hold, from the average list alone, so that they can be read before the offsets
/// say exactly which they are. `None` when a guess is not worth reading for.
///
/// Experiment (experiments/list-v2): `VORTEX_LIST_GUESS` overrides the slack, and `off`
/// disables the guess.
fn guess_elements(rows: &Range<u64>, mask: &Mask, lists: u64, elements: u64) -> Option<Range<u64>> {
    let slack = match std::env::var("VORTEX_LIST_GUESS") {
        Ok(slack) => slack.parse().ok()?,
        Err(_) => AHEAD_SLACK,
    };
    // A sparse selection reads few of the elements its rows span.
    if lists == 0 || elements == 0 || mask.true_count() * 2 < mask.len() {
        return None;
    }
    let per_list = elements as f64 / lists as f64;
    let start = rows.start as f64 * per_list;
    let end = rows.end as f64 * per_list;
    let slack = (end - start) * slack;
    let start = (start - slack).floor().max(0.0) as u64;
    let end = ((end + slack).ceil() as u64).min(elements);
    (start < end).then_some(start..end)
}

fn validate_slots(dtype: &DType, row_count: u64, slots: &PlanSlots) -> VortexResult<()> {
    let elements_dtype = dtype
        .as_list_element_opt()
        .ok_or_else(|| vortex_err!("ListPack output dtype must be a list, got {dtype}"))?;
    slots.check_len("ListPack", VALIDITY + 1)?;

    let elements = slots.required(ELEMENTS)?;
    if elements.dtype() != elements_dtype.as_ref() {
        vortex_bail!(
            "ListPack elements child has dtype {} but the list element dtype is {}",
            elements.dtype(),
            elements_dtype
        );
    }

    let offsets = slots.required(OFFSETS)?;
    if !offsets.dtype().is_int() || offsets.dtype().is_nullable() {
        vortex_bail!(
            "ListPack offsets child must have a non-nullable integer dtype, got {}",
            offsets.dtype()
        );
    }
    let offsets_row_count = row_count
        .checked_add(1)
        .ok_or_else(|| vortex_err!("ListPack offsets row count overflow"))?;
    if offsets.row_count() != offsets_row_count {
        vortex_bail!(
            "ListPack offsets child has {} rows but must have {offsets_row_count}",
            offsets.row_count()
        );
    }

    match (dtype.is_nullable(), slots.get(VALIDITY)?) {
        (true, Some(validity)) => {
            let validity_dtype = DType::Bool(Nullability::NonNullable);
            if validity.dtype() != &validity_dtype {
                vortex_bail!(
                    "ListPack validity child has dtype {} but must have dtype {validity_dtype}",
                    validity.dtype()
                );
            }
            if validity.row_count() != row_count {
                vortex_bail!(
                    "ListPack validity child has {} rows but the plan has {row_count}",
                    validity.row_count()
                );
            }
        }
        (false, None) => {}
        (true, None) => vortex_bail!("Nullable ListPack has no validity child"),
        (false, Some(_)) => vortex_bail!("Non-nullable ListPack has a validity child"),
    }
    Ok(())
}

#[cfg(test)]
mod tests;
