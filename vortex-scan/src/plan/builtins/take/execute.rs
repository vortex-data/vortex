// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Looking codes up in dictionary values.

use std::cell::RefCell;
use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::IntegerPType;
use vortex_array::match_each_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;
use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::join_inlet;
use crate::execution::pipeline::DEFAULT_CAPACITY;
use crate::execution::pipeline::ValueCache;
use crate::plan::TakePlan;

/// Wraps each batch of codes as a dictionary over the values, once the values inlet has ended.
pub(crate) struct TakeSource {
    plan: TakePlan,
    /// The values, once their inlet has ended.
    values: Option<ArrayRef>,
    /// Where values joined from the inlet are kept for the split's later scans.
    cache: Option<ValueCache>,
}

const CODES: usize = 0;
const VALUES: usize = 1;

impl TakeSource {
    /// A take over `values`, or over what its values inlet produces when `None`, keeping those
    /// in `cache`.
    pub(crate) fn new(plan: TakePlan, values: Option<ArrayRef>, cache: Option<ValueCache>) -> Self {
        Self {
            plan,
            values,
            cache,
        }
    }

    /// The batches inlet `inlet` holds: the values are taken whole, so they never block.
    pub(crate) fn capacity(inlet: usize) -> usize {
        if inlet == VALUES {
            UNBOUNDED
        } else {
            DEFAULT_CAPACITY
        }
    }
}

impl Source for TakeSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        if self.values.is_none() && !cx.inlet(VALUES).closed() {
            return Ok(SourceReady::Blocked(SourceBlocked::Inlet(VALUES)));
        }
        let codes = cx.inlet(CODES);
        Ok(if codes.is_empty() && !codes.closed() {
            SourceReady::Blocked(SourceBlocked::Inlet(CODES))
        } else {
            SourceReady::Ready
        })
    }
}

impl Operator for TakeSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        let values = match &self.values {
            Some(values) => values.clone(),
            None => {
                let values_plan = self.plan.values()?;
                let values =
                    join_inlet(cx, VALUES, values_plan.dtype())?.optimize_ctx(cx.session())?;
                let values = shared(values);
                let values = match &self.cache {
                    Some(cache) => cache.insert(&values_plan, values),
                    None => values,
                };
                self.values = Some(values.clone());
                values
            }
        };
        Ok(match cx.inlet(CODES).take() {
            Some(codes) => {
                // Decode each referenced entry once, keeping repeated row codes as a
                // dictionary. Small, dense, or already-canonical takes still share the whole
                // decoded dictionary.
                if (values.dtype().is_utf8() || values.dtype().is_binary())
                    && values.len() >= 1024
                    && codes.len().saturating_mul(4) < values.len()
                    && let Some(shared) = values.as_opt::<Shared>()
                    && !shared.current_array_ref().is::<AnyCanonical>()
                {
                    Step::Final(compact_take(codes, shared.current_array_ref(), cx.exec())?)
                } else {
                    Step::Final(DictArray::try_new(codes, values)?.into_array())
                }
            }
            None => Step::End,
        })
    }
}

fn compact_take(
    codes: ArrayRef,
    values: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        codes.dtype().is_int(),
        "expected type: int but instead got {}",
        codes.dtype()
    );
    let codes = codes.execute::<PrimitiveArray>(ctx)?;
    let validity = codes.validity()?;
    let valid = validity.execute_mask(codes.len(), ctx)?;
    let values_len = values.len();

    let (selected, remapped) = if u32::try_from(values_len).is_ok() {
        let (selected, remapped) = match_each_integer_ptype!(codes.ptype(), |P| {
            compact_codes::<P, u32>(codes.as_slice::<P>(), &valid, values_len)?
        });
        (
            Buffer::from(selected).into_array(),
            PrimitiveArray::new(Buffer::from(remapped), validity).into_array(),
        )
    } else {
        let (selected, remapped) = match_each_integer_ptype!(codes.ptype(), |P| {
            compact_codes::<P, u64>(codes.as_slice::<P>(), &valid, values_len)?
        });
        (
            Buffer::from(selected).into_array(),
            PrimitiveArray::new(Buffer::from(remapped), validity).into_array(),
        )
    };

    let values = values
        .take(selected)?
        .execute::<Canonical>(ctx)?
        .into_array();
    Ok(DictArray::try_new(remapped, values)?.into_array())
}

/// Maximum dictionary size handled by the thread-local direct-mapped stamp table.
const MAX_STAMP_TABLE_LEN: usize = 131_072;

struct CompactStampTable {
    generation: u32,
    /// `(stamp_generation, remapped_code)` indexed by original dictionary code.
    entries: Vec<(u32, u32)>,
}

impl CompactStampTable {
    const fn new() -> Self {
        Self {
            generation: 0,
            entries: Vec::new(),
        }
    }

    fn prepare(&mut self, values_len: usize) -> u32 {
        if self.entries.len() < values_len {
            self.entries.resize(values_len, (0, 0));
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.entries.fill((0, 0));
            self.generation = 1;
        }
        self.generation
    }
}

thread_local! {
    static COMPACT_STAMP_TABLE: RefCell<CompactStampTable> = const {
        RefCell::new(CompactStampTable::new())
    };
}

fn compact_codes<P, O>(
    codes: &[P],
    valid: &Mask,
    values_len: usize,
) -> VortexResult<(Vec<O>, Vec<O>)>
where
    P: IntegerPType,
    usize: TryFrom<P>,
    vortex_error::VortexError: From<<usize as TryFrom<P>>::Error>,
    O: IntegerPType + TryFrom<usize>,
    vortex_error::VortexError: From<<O as TryFrom<usize>>::Error>,
{
    if valid.all_false() {
        return Ok((Vec::new(), vec![O::zero(); codes.len()]));
    }

    if values_len <= MAX_STAMP_TABLE_LEN {
        return COMPACT_STAMP_TABLE.with(|cell| {
            let mut table = cell.borrow_mut();
            let generation = table.prepare(values_len);
            let entries = &mut table.entries[..values_len];
            let initial_distinct = codes.len().min(values_len).min(4096);
            let mut selected = Vec::with_capacity(initial_distinct);
            let mut remapped = Vec::with_capacity(codes.len());

            if valid.all_true() {
                for &code in codes {
                    let index = usize::try_from(code)?;
                    vortex_ensure!(index < values_len, "Dictionary code out of bounds");
                    // SAFETY: `index < values_len == entries.len()`.
                    let slot = unsafe { entries.get_unchecked_mut(index) };
                    let remapped_code = if slot.0 == generation {
                        slot.1 as usize
                    } else {
                        let next = selected.len();
                        selected.push(O::try_from(index)?);
                        slot.0 = generation;
                        slot.1 = u32::try_from(next)?;
                        next
                    };
                    remapped.push(O::try_from(remapped_code)?);
                }
            } else {
                for (&code, is_valid) in codes.iter().zip(valid.iter()) {
                    if !is_valid {
                        remapped.push(O::zero());
                        continue;
                    }
                    let index = usize::try_from(code)?;
                    vortex_ensure!(index < values_len, "Dictionary code out of bounds");
                    // SAFETY: `index < values_len == entries.len()`.
                    let slot = unsafe { entries.get_unchecked_mut(index) };
                    let remapped_code = if slot.0 == generation {
                        slot.1 as usize
                    } else {
                        let next = selected.len();
                        selected.push(O::try_from(index)?);
                        slot.0 = generation;
                        slot.1 = u32::try_from(next)?;
                        next
                    };
                    remapped.push(O::try_from(remapped_code)?);
                }
            }

            Ok((selected, remapped))
        });
    }

    let initial_distinct = codes.len().min(4096);
    let mut mapping = FxHashMap::with_capacity_and_hasher(initial_distinct, Default::default());
    let mut selected = Vec::with_capacity(initial_distinct);
    let mut remapped = Vec::with_capacity(codes.len());

    let mut push_code = |code: P| -> VortexResult<O> {
        let index = usize::try_from(code)?;
        vortex_ensure!(index < values_len, "Dictionary code out of bounds");
        let remapped_code = match mapping.entry(index) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let next = O::try_from(selected.len())?;
                selected.push(O::try_from(index)?);
                *entry.insert(next)
            }
        };
        Ok(remapped_code)
    };

    if valid.all_true() {
        for &code in codes {
            remapped.push(push_code(code)?);
        }
    } else {
        for (&code, is_valid) in codes.iter().zip(valid.iter()) {
            if !is_valid {
                remapped.push(O::zero());
                continue;
            }
            remapped.push(push_code(code)?);
        }
    }

    Ok((selected, remapped))
}

/// `array` as a [`SharedArray`](crate::arrays::shared::SharedArray), so however many dictionaries use it, it is canonicalized once.
fn shared(array: ArrayRef) -> ArrayRef {
    if array.is::<Shared>() || array.is::<Constant>() {
        array
    } else {
        Shared::new(array).into_array()
    }
}
