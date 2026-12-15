// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Fixtures use a 12-list domain with small offsets.
#![allow(clippy::cast_possible_truncation)]

use std::ops::Range;

use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use super::ElementIndex;
use super::ListPackPlan;
use crate::execution::operators::join;
use crate::execution::pipeline::ReadRequest;
use crate::execution::pipeline::Scan;
use crate::execution::pipeline::Split;
use crate::execution::pipeline::Turn;
use crate::plan::PlanRef;
use crate::test::SESSION;
use crate::test::Store;
use crate::test::struct_plan;

const LISTS: usize = 12;
/// Elements per element segment.
const ELEMENT_CHUNK: usize = 4;

/// Which lists of the domain are selected.
#[derive(Clone, Copy, Debug)]
enum Sel {
    All,
    Contiguous,
    EveryOther,
    FirstOnly,
    LastOnly,
    Empty,
}

impl Sel {
    fn mask(self, len: usize) -> Mask {
        match self {
            Sel::All => Mask::new_true(len),
            Sel::Contiguous => Mask::from_iter((0..len).map(|i| (3..9).contains(&i))),
            Sel::EveryOther => Mask::from_iter((0..len).map(|i| i % 2 == 1)),
            Sel::FirstOnly => Mask::from_indices(len, [0]),
            Sel::LastOnly => Mask::from_indices(len, [len - 1]),
            Sel::Empty => Mask::new_false(len),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Nulls {
    NonNullable,
    Some,
    All,
}

impl Nulls {
    /// Whether each list is valid, or `None` for non-nullable lists.
    fn valid(self, len: usize) -> Option<Vec<bool>> {
        match self {
            Nulls::NonNullable => None,
            Nulls::Some => Some((0..len).map(|i| i % 3 != 1).collect()),
            Nulls::All => Some(vec![false; len]),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Lengths {
    /// One to three elements each.
    Varied,
    /// Lists 4 to 7 are empty, the rest as `Varied`.
    EmptyInTheMiddle,
    AllEmpty,
    /// Two elements each.
    Equal,
    /// Twenty elements in the first list and two in each of the rest.
    LongFirst,
}

impl Lengths {
    fn get(self, len: usize) -> Vec<u64> {
        (0..len)
            .map(|i| match self {
                Lengths::Varied => 1 + (i as u64 % 3),
                Lengths::EmptyInTheMiddle if (4..8).contains(&i) => 0,
                Lengths::EmptyInTheMiddle => 1 + (i as u64 % 3),
                Lengths::AllEmpty => 0,
                Lengths::Equal => 2,
                Lengths::LongFirst if i == 0 => 20,
                Lengths::LongFirst => 2,
            })
            .collect()
    }
}

/// A list column read from `store`, and what it holds.
struct Lists {
    plan: PlanRef,
    array: ArrayRef,
    /// The stored offsets, as `u64`.
    offsets: Vec<u64>,
    /// The element rows each element segment holds, by segment id.
    element_segments: Vec<(u32, Range<u64>)>,
    /// The segments holding the offsets.
    offsets_segments: Range<u32>,
    /// The plans of the elements, offsets and validity.
    slots: [Option<PlanRef>; 3],
}

impl Lists {
    /// The element segments overlapping the selected non-empty lists.
    fn element_segments_for(&self, mask: &Mask) -> Vec<u32> {
        self.element_segments
            .iter()
            .filter(|(_, rows)| {
                mask.iter().enumerate().any(|(list, selected)| {
                    let (start, end) = (self.offsets[list], self.offsets[list + 1]);
                    selected && start < end && start < rows.end && rows.start < end
                })
            })
            .map(|(segment, _)| *segment)
            .collect()
    }

    fn is_element_segment(&self, segment: u32) -> bool {
        self.element_segments.iter().any(|(id, _)| *id == segment)
    }

    /// The same lists with an element index that anchors every `stride`-th list.
    fn indexed(self, stride: usize) -> VortexResult<Self> {
        self.indexed_with(stride, None)
    }

    /// As [`Self::indexed`], with an index that reads `pad` element rows on either side of the
    /// rows a short run of lists is estimated to hold.
    fn indexed_with(mut self, stride: usize, pad: Option<u64>) -> VortexResult<Self> {
        let lists = self.offsets.len() - 1;
        let anchored: Vec<u64> = (0..=lists as u64).step_by(stride).collect();
        let elements: Vec<u64> = anchored
            .iter()
            .map(|&list| self.offsets[list as usize] - self.offsets[0])
            .collect();
        let element_rows = self.offsets[lists] - self.offsets[0];
        let index = ElementIndex::try_new(anchored, elements, lists as u64, element_rows)?;
        let index = match pad {
            Some(pad) => index.with_pad(pad),
            None => index,
        };
        // SAFETY: the slots are those of the plan `try_new` checked, and the index anchors
        // lists at their offsets.
        self.plan = unsafe {
            ListPackPlan::from_slots_indexed_unchecked(
                self.plan.dtype().clone(),
                lists as u64,
                self.slots.iter().cloned().collect(),
                Some(index),
            )
        }
        .into_plan();
        Ok(self)
    }
}

fn offsets_array(offsets: &[u64], ptype: PType) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    Ok(PrimitiveArray::from_iter(offsets.iter().copied())
        .into_array()
        .cast(DType::Primitive(ptype, Nullability::NonNullable))?
        .execute::<PrimitiveArray>(&mut ctx)?
        .into_array())
}

/// Writes a list column of `lengths`, whose offsets start at `base`, to `store`: its elements in
/// segments of [`ELEMENT_CHUNK`] first, then its offsets in two chunks, then its validity.
fn lists(
    store: &Store,
    lengths: &[u64],
    valid: Option<Vec<bool>>,
    ptype: PType,
    base: u64,
    elements: impl Fn(u64) -> VortexResult<(ArrayRef, PlanRef)>,
) -> VortexResult<Lists> {
    lists_in(store, lengths, valid, ptype, base, ELEMENT_CHUNK, 5, elements)
}

/// As [`lists`], with elements in segments of `element_chunk` and the first `offsets_split`
/// offsets in a chunk of their own.
#[allow(clippy::too_many_arguments)]
fn lists_in(
    store: &Store,
    lengths: &[u64],
    valid: Option<Vec<bool>>,
    ptype: PType,
    base: u64,
    element_chunk: usize,
    offsets_split: usize,
    elements: impl Fn(u64) -> VortexResult<(ArrayRef, PlanRef)>,
) -> VortexResult<Lists> {
    let mut offsets = vec![base];
    for length in lengths {
        offsets.push(offsets[offsets.len() - 1] + length);
    }
    let total = offsets[offsets.len() - 1];
    let first_segment = store.len() as u32;
    let (elements, elements_plan) = elements(total)?;
    let element_segments = (0..total.div_ceil(element_chunk as u64))
        .map(|chunk| {
            let start = chunk * element_chunk as u64;
            (
                first_segment + chunk as u32,
                start..total.min(start + element_chunk as u64),
            )
        })
        .collect();
    let offsets_array = offsets_array(&offsets, ptype)?;
    let first_offsets_segment = store.len() as u32;
    let offsets_plan = if (1..=lengths.len()).contains(&offsets_split) {
        store.chunked(
            &offsets_array,
            &[offsets_split, lengths.len() + 1 - offsets_split],
        )?
    } else {
        store.flat(&offsets_array)?
    };
    let offsets_segments = first_offsets_segment..store.len() as u32;
    let (validity, validity_plan) = match &valid {
        Some(valid) => {
            let bools = BoolArray::from_iter(valid.iter().copied()).into_array();
            (Validity::Array(bools.clone()), Some(store.flat(&bools)?))
        }
        None => (Validity::NonNullable, None),
    };
    let nullability = validity.nullability();
    let array = ListArray::try_new(
        elements,
        offsets_array,
        validity,
        &mut SESSION.create_execution_ctx(),
    )?
    .into_array();
    let plan = ListPackPlan::try_new(
        nullability,
        lengths.len() as u64,
        elements_plan.clone(),
        offsets_plan.clone(),
        validity_plan.clone(),
    )?
    .into_plan();
    Ok(Lists {
        plan,
        array,
        offsets,
        element_segments,
        offsets_segments,
        slots: [Some(elements_plan), Some(offsets_plan), validity_plan],
    })
}

/// `total` integer elements, ten times their row, in segments of [`ELEMENT_CHUNK`].
fn integers(store: &Store, total: u64) -> VortexResult<(ArrayRef, PlanRef)> {
    integers_in(store, total, ELEMENT_CHUNK)
}

/// `total` integer elements, ten times their row, in segments of `chunk`.
fn integers_in(store: &Store, total: u64, chunk: usize) -> VortexResult<(ArrayRef, PlanRef)> {
    let array = PrimitiveArray::from_iter((0..total as i32).map(|row| row * 10)).into_array();
    let mut sizes = vec![chunk; total as usize / chunk];
    if !(total as usize).is_multiple_of(chunk) {
        sizes.push(total as usize % chunk);
    }
    let plan = store.chunked(&array, &sizes)?;
    Ok((array, plan))
}

struct Run {
    arrays: Vec<ArrayRef>,
    /// The segments of each batch of reads, sorted, in the order the scan asked for them.
    rounds: Vec<Vec<u32>>,
}

impl Run {
    fn segments(&self) -> Vec<u32> {
        let mut segments = self.rounds.concat();
        segments.sort_unstable();
        segments
    }
}

/// Runs `plan` over all its rows under `mask`, completing reads only while the scan waits,
/// oldest first or newest first.
fn run(store: &Store, plan: &PlanRef, mask: Mask, lifo: bool) -> VortexResult<Run> {
    run_in_order(store, plan, mask, |inflight| {
        if lifo { inflight.len() - 1 } else { 0 }
    })
}

/// Runs `plan` over all its rows under `mask`, completing one read whenever the scan waits:
/// the one `next` picks out of the number in flight.
fn run_in_order(
    store: &Store,
    plan: &PlanRef,
    mask: Mask,
    mut next: impl FnMut(&[ReadRequest]) -> usize,
) -> VortexResult<Run> {
    let rows = 0..plan.row_count();
    let mut scan = Scan::try_new(SESSION.clone(), plan.clone(), vec![Split { rows, mask }])?;
    let mut inflight: Vec<ReadRequest> = Vec::new();
    let mut round = Vec::new();
    let mut rounds = Vec::new();
    let mut arrays = Vec::new();
    loop {
        match scan.step()? {
            Turn::Read(read) => {
                round.push(*read.segment_id);
                inflight.push(read);
            }
            Turn::Output(_, array) => arrays.push(array),
            Turn::Waiting => {
                if !round.is_empty() {
                    round.sort_unstable();
                    rounds.push(std::mem::take(&mut round));
                }
                if inflight.is_empty() {
                    return Err(vortex_err!("scan waits with no reads in flight"));
                }
                let read = inflight.remove(next(&inflight));
                scan.deliver(read.id, store.read(read.segment_id))?;
            }
            Turn::Done => break,
        }
    }
    assert_eq!(scan.live_ports(), 0, "a finished scan holds no port");
    Ok(Run { arrays, rounds })
}

fn assert_selected(expected: &ArrayRef, mask: &Mask, arrays: Vec<ArrayRef>) -> VortexResult<()> {
    let actual = join(expected.dtype(), arrays)?;
    let expected = expected.filter(mask.clone())?;
    assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// The selected lists come out whole and in order. Without an element index the offsets and
/// validity are read first, then exactly the element segments they name.
#[rstest]
fn lists_read_the_elements_they_select(
    #[values(
        Sel::All,
        Sel::Contiguous,
        Sel::EveryOther,
        Sel::FirstOnly,
        Sel::LastOnly,
        Sel::Empty
    )]
    sel: Sel,
    #[values(Nulls::NonNullable, Nulls::Some, Nulls::All)] nulls: Nulls,
    #[values(Lengths::Varied, Lengths::EmptyInTheMiddle, Lengths::AllEmpty)] lengths: Lengths,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(
        &store,
        &lengths.get(LISTS),
        nulls.valid(LISTS),
        PType::U32,
        3,
        |total| integers(&store, total),
    )?;
    let mask = sel.mask(LISTS);
    let run = run(&store, &lists.plan, mask.clone(), false)?;
    let elements_read: Vec<u32> = run
        .segments()
        .into_iter()
        .filter(|&segment| lists.is_element_segment(segment))
        .collect();
    assert_eq!(elements_read, lists.element_segments_for(&mask));
    assert!(run.rounds.len() <= 2, "{:?}", run.rounds);
    assert_selected(&lists.array, &mask, run.arrays)
}

/// Lists with an element index ask for their elements with their offsets, whichever lists are
/// selected and however far apart the anchors are, and for no more than the selected lists
/// hold when every list is anchored.
#[rstest]
fn indexed_lists_read_their_elements_with_their_offsets(
    #[values(Sel::All, Sel::Contiguous, Sel::EveryOther, Sel::LastOnly)] sel: Sel,
    #[values(1, 4, 100)] stride: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(
        &store,
        &Lengths::EmptyInTheMiddle.get(LISTS),
        Nulls::Some.valid(LISTS),
        PType::U32,
        0,
        |total| integers(&store, total),
    )?
    .indexed(stride)?;
    let mask = sel.mask(LISTS);
    let run = run(&store, &lists.plan, mask.clone(), true)?;
    assert_eq!(run.rounds.len(), 1, "{:?}", run.rounds);
    let elements_read: Vec<u32> = run
        .segments()
        .into_iter()
        .filter(|&segment| lists.is_element_segment(segment))
        .collect();
    let exact = lists.element_segments_for(&mask);
    assert!(exact.iter().all(|segment| elements_read.contains(segment)));
    if stride == 1 {
        assert_eq!(elements_read, exact);
    }
    assert_selected(&lists.array, &mask, run.arrays)
}

/// A selection of under half the lists it spans reads its offsets first, then exactly the
/// elements they name, whatever the index: most of what lies between the anchors around the
/// selected lists is not theirs.
#[rstest]
fn a_scattered_selection_reads_its_offsets_first(
    #[values(1, 4, 100)] stride: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(
        &store,
        &Lengths::Varied.get(LISTS),
        None,
        PType::U32,
        0,
        |total| integers(&store, total),
    )?
    .indexed(stride)?;
    let mask = Mask::from_indices(LISTS, [1, LISTS - 2]);
    let run = run(&store, &lists.plan, mask.clone(), false)?;
    assert_eq!(run.rounds.len(), 2, "{:?}", run.rounds);
    assert!(
        run.rounds[0]
            .iter()
            .all(|&segment| !lists.is_element_segment(segment))
    );
    assert_eq!(run.rounds[1], lists.element_segments_for(&mask));
    assert_selected(&lists.array, &mask, run.arrays)
}

/// One list between far anchors reads the element rows it probably holds, not all the rows
/// between the anchors: with equal lists those are the rows it holds, and with unequal lists it
/// reads the rest a round later.
#[rstest]
#[case::equal(Lengths::Equal, 1)]
#[case::unequal(Lengths::LongFirst, 2)]
fn a_short_run_reads_the_rows_it_probably_holds(
    #[case] lengths: Lengths,
    #[case] rounds: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(&store, &lengths.get(LISTS), None, PType::U32, 0, |total| {
        integers(&store, total)
    })?
    .indexed_with(100, Some(0))?;
    let mask = Mask::from_indices(LISTS, [9]);
    let run = run(&store, &lists.plan, mask.clone(), false)?;
    assert_eq!(run.rounds.len(), rounds, "{:?}", run.rounds);
    let elements_read: Vec<u32> = run
        .segments()
        .into_iter()
        .filter(|&segment| lists.is_element_segment(segment))
        .collect();
    let exact = lists.element_segments_for(&mask);
    if rounds == 1 {
        assert_eq!(elements_read, exact);
    } else {
        assert!(exact.iter().all(|segment| elements_read.contains(segment)));
        assert!(elements_read.len() < lists.element_segments.len());
    }
    assert_selected(&lists.array, &mask, run.arrays)
}

/// Lists come out in the type their offsets are stored in, whichever reads complete first.
#[rstest]
fn offsets_keep_their_stored_type(
    #[values(PType::U8, PType::U16, PType::U32, PType::U64, PType::I32, PType::I64)] ptype: PType,
    #[values(0, 3)] base: u64,
    #[values(Sel::All, Sel::EveryOther)] sel: Sel,
    #[values(false, true)] lifo: bool,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(
        &store,
        &Lengths::Varied.get(LISTS),
        Nulls::Some.valid(LISTS),
        ptype,
        base,
        |total| integers(&store, total),
    )?;
    let mask = sel.mask(LISTS);
    let run = run(&store, &lists.plan, mask.clone(), lifo)?;
    for array in &run.arrays {
        let list = array
            .as_opt::<List>()
            .ok_or_else(|| vortex_err!("a list column emits list arrays, got {array}"))?;
        assert_eq!(list.offsets().dtype().as_ptype(), ptype);
    }
    assert_selected(&lists.array, &mask, run.arrays)
}

/// A list of lists comes out whole, reading each level's offsets before the elements they name.
#[rstest]
fn nested_lists_come_out_whole(
    #[values(Sel::All, Sel::EveryOther, Sel::LastOnly)] sel: Sel,
    #[values(false, true)] lifo: bool,
) -> VortexResult<()> {
    let store = Store::default();
    let outer_lengths = Lengths::EmptyInTheMiddle.get(LISTS);
    let inner_count: u64 = outer_lengths.iter().sum();
    let inner_lengths = Lengths::Varied.get(inner_count as usize);
    let inner = lists(
        &store,
        &inner_lengths,
        Nulls::Some.valid(inner_count as usize),
        PType::I32,
        0,
        |total| integers(&store, total),
    )?;
    let outer = lists(&store, &outer_lengths, None, PType::U16, 0, |_| {
        Ok((inner.array.clone(), inner.plan.clone()))
    })?;
    let mask = sel.mask(LISTS);
    let run = run(&store, &outer.plan, mask.clone(), lifo)?;
    // The inner lists the selected outer lists hold, and the element segments they span.
    let inner_selected = Mask::from_iter((0..inner_count as usize).map(|inner_list| {
        mask.iter().enumerate().any(|(list, selected)| {
            selected && (outer.offsets[list]..outer.offsets[list + 1]).contains(&(inner_list as u64))
        })
    }));
    let elements_read: Vec<u32> = run
        .segments()
        .into_iter()
        .filter(|&segment| inner.is_element_segment(segment))
        .collect();
    let exact = inner.element_segments_for(&inner_selected);
    assert!(exact.iter().all(|segment| elements_read.contains(segment)));
    assert!(run.rounds.len() <= 3, "{:?}", run.rounds);
    assert_selected(&outer.array, &mask, run.arrays)
}

/// A list beside a column chunked elsewhere comes out aligned with it.
#[rstest]
fn a_list_in_a_struct_stays_aligned(
    #[values(Sel::All, Sel::Contiguous, Sel::EveryOther, Sel::LastOnly)] sel: Sel,
    #[values(false, true)] lifo: bool,
) -> VortexResult<()> {
    let store = Store::default();
    let lists = lists(
        &store,
        &Lengths::EmptyInTheMiddle.get(LISTS),
        Nulls::Some.valid(LISTS),
        PType::U32,
        3,
        |total| integers(&store, total),
    )?;
    let numbers = PrimitiveArray::from_iter(0..LISTS as i64).into_array();
    let expected =
        StructArray::from_fields(&[("lists", lists.array.clone()), ("numbers", numbers.clone())])?
            .into_array();
    let plan = struct_plan(
        LISTS as u64,
        expected.dtype().clone(),
        vec![lists.plan, store.chunked(&numbers, &[2, 7, 3])?],
    );
    let mask = sel.mask(LISTS);
    let run = run(&store, &plan, mask.clone(), lifo)?;
    assert_selected(&expected, &mask, run.arrays)
}

/// Offsets that decrease between selected lists fail the scan, even across lists the mask
/// leaves out.
#[test]
fn decreasing_offsets_fail_the_scan() -> VortexResult<()> {
    let store = Store::default();
    let (_, elements) = integers(&store, 8)?;
    let offsets = store.flat(&offsets_array(&[0, 4, 1, 5], PType::U32)?)?;
    let plan =
        ListPackPlan::try_new(Nullability::NonNullable, 3, elements, offsets, None)?.into_plan();
    let Err(error) = run(&store, &plan, Mask::from_indices(3, [0, 2]), false) else {
        return Err(vortex_err!("decreasing offsets must fail the scan"));
    };
    assert!(
        error.to_string().contains("List offsets decrease"),
        "{error}"
    );
    Ok(())
}

/// An inner list may finish without elements it asked for ahead of its offsets. The outer
/// list has not read them ahead itself when its own estimate was shorter, and must not be left
/// waiting for them.
///
/// Both levels are anchored only at their first list and read what a run probably holds. The
/// first two outer lists are long and the rest short, so the outer list estimates few inner
/// lists for them. The first inner lists are nearly empty and the rest long, so the inner list
/// estimates many elements for the ten it is asked for and needs two. Everything else arrives
/// before the outer offsets do, so the inner list runs to its end in one step.
#[test]
fn a_nested_list_finishes_without_its_read_ahead() -> VortexResult<()> {
    let store = Store::default();
    let mut inner_lengths = vec![1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    inner_lengths.extend([9; 10]);
    let inner = lists_in(&store, &inner_lengths, None, PType::U32, 0, 4, 0, |total| {
        integers_in(&store, total, 4)
    })?
    .indexed_with(100, Some(0))?;
    let mut outer_lengths = vec![5, 5];
    outer_lengths.extend([1; 10]);
    let outer = lists_in(&store, &outer_lengths, None, PType::U32, 0, 4, 0, |_| {
        Ok((inner.array.clone(), inner.plan.clone()))
    })?
    .indexed_with(100, Some(0))?;
    let mask = Mask::from_iter((0..outer_lengths.len()).map(|list| list < 2));
    let run = run_in_order(&store, &outer.plan, mask.clone(), |inflight| {
        inflight
            .iter()
            .position(|read| !outer.offsets_segments.contains(&*read.segment_id))
            .unwrap_or(0)
    })?;
    // The inner list's estimate reached element segments its two elements are not in.
    let elements_read = run
        .segments()
        .into_iter()
        .filter(|&segment| inner.is_element_segment(segment))
        .count();
    assert!(elements_read > 1 && elements_read < inner.element_segments.len());
    assert_selected(&outer.array, &mask, run.arrays)
}

/// A list of lists comes out whole whatever the lengths at either level, the lists selected,
/// the size of the element segments, whether either level has an element index, and the order
/// the reads complete in. A level without an index reads its offsets first. With one at both
/// levels, a selection of at least half the lists it spans asks for everything at once.
#[vortex_hegel::test(test_cases = 200)]
fn nested_lists_survive_any_shape_and_read_order(tc: TestCase) {
    let outer_lengths = tc.draw(
        gs::vecs(gs::integers::<u64>().max_value(5))
            .min_size(1)
            .max_size(48),
    );
    let inner_count = usize::try_from(outer_lengths.iter().sum::<u64>()).unwrap();
    let inner_lengths = tc.draw(
        gs::vecs(gs::integers::<u64>().max_value(9))
            .min_size(inner_count)
            .max_size(inner_count),
    );
    let inner_valid = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(inner_count)
            .max_size(inner_count),
    );
    // Lists read elements ahead only when at least half of the rows they span are selected.
    let selected = if tc.draw(gs::booleans()) {
        vec![true; outer_lengths.len()]
    } else {
        tc.draw(
            gs::vecs(gs::booleans())
                .min_size(outer_lengths.len())
                .max_size(outer_lengths.len()),
        )
    };
    let element_chunk = tc.draw(gs::integers::<usize>().min_value(1).max_value(16));
    let inner_split = tc.draw(gs::integers::<usize>().max_value(inner_count));
    let outer_split = tc.draw(gs::integers::<usize>().max_value(outer_lengths.len()));
    let stride = || gs::optional(gs::integers::<usize>().min_value(1).max_value(8));
    let inner_stride = tc.draw(stride());
    let outer_stride = tc.draw(stride());
    // With little padding, an index reads only what a short run of lists probably holds.
    let pad = tc.draw(gs::optional(gs::integers::<u64>().max_value(4)));

    let store = Store::default();
    let inner = lists_in(
        &store,
        &inner_lengths,
        Some(inner_valid),
        PType::U32,
        0,
        element_chunk,
        inner_split,
        |total| integers_in(&store, total, element_chunk),
    )
    .unwrap();
    let inner = match inner_stride {
        Some(stride) => inner.indexed_with(stride, pad).unwrap(),
        None => inner,
    };
    // The inner lists are themselves the elements of the outer ones, in segments of their own.
    let outer = lists_in(
        &store,
        &outer_lengths,
        None,
        PType::U32,
        0,
        element_chunk,
        outer_split,
        |_| Ok((inner.array.clone(), inner.plan.clone())),
    )
    .unwrap();
    let outer = match outer_stride {
        Some(stride) => outer.indexed_with(stride, pad).unwrap(),
        None => outer,
    };
    let mask = Mask::from_iter(selected);
    let run = run_in_order(&store, &outer.plan, mask.clone(), |inflight| {
        tc.draw(gs::integers::<usize>().max_value(inflight.len() - 1))
    })
    .unwrap();
    if inner_stride.is_some() && outer_stride.is_some() && pad.is_none() && mask.all_true() {
        assert!(run.rounds.len() <= 1, "{:?}", run.rounds);
    }
    assert_selected(&outer.array, &mask, run.arrays).unwrap();
}
