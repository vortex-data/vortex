// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Fixtures use a 20-row domain and name columns after their struct fields.
#![allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]

use std::error::Error;
use std::num::TryFromIntError;
use std::ops::Range;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::lit;
use vortex_expr::root;
use vortex_mask::Mask;

use crate::arrays::shared::Shared;
use crate::execution::pipeline::*;
use crate::plan::ConcatPlan;
use crate::plan::EvalPlan;
use crate::plan::Filter;
use crate::plan::LazyPlanRef;
use crate::plan::PackPlan;
use crate::plan::PlanRef;
use crate::plan::SharePlan;
use crate::plan::Take;
use crate::plan::optimize;
use crate::plan::selection::selected;
use crate::test::SESSION;
use crate::test::Store;
use crate::test::TestSource;
use crate::test::dict;
use crate::test::struct_plan;

const ROWS: u64 = 20;

/// A struct whose columns are chunked at different row boundaries.
///
/// ```text
/// a  i32        chunks [0,7) [7,12) [12,20)
/// b  i64        chunks [0,10) [10,20)
/// c  utf8       flat   [0,20)
/// d  i32?       chunks [0,1) [1,3) [3,6) [6,20)
/// e  struct     x: chunks [0,5) [5,20), y: flat
/// ```
fn fixture(store: &Store) -> VortexResult<(PlanRef, ArrayRef)> {
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let b = PrimitiveArray::from_iter((0..ROWS as i64).map(|v| v * 10)).into_array();
    let c = VarBinViewArray::from_iter_str((0..ROWS).map(|v| format!("row-{v}"))).into_array();
    let d = PrimitiveArray::from_option_iter((0..ROWS as i32).map(|v| (v % 3 != 0).then_some(v)))
        .into_array();
    let x = PrimitiveArray::from_iter((0..ROWS).map(|v| v as u8)).into_array();
    let y = BoolArray::from_iter((0..ROWS).map(|v| v % 2 == 0)).into_array();
    let e = StructArray::from_fields(&[("x", x.clone()), ("y", y.clone())])?.into_array();
    let expected = StructArray::from_fields(&[
        ("a", a.clone()),
        ("b", b.clone()),
        ("c", c.clone()),
        ("d", d.clone()),
        ("e", e.clone()),
    ])?
    .into_array();

    let e_layout = struct_plan(
        ROWS,
        e.dtype().clone(),
        vec![store.chunked(&x, &[5, 15])?, store.flat(&y)?],
    );
    let layout = struct_plan(
        ROWS,
        expected.dtype().clone(),
        vec![
            store.chunked(&a, &[7, 5, 8])?,
            store.chunked(&b, &[10, 10])?,
            store.flat(&c)?,
            store.chunked(&d, &[1, 2, 3, 14])?,
            e_layout,
        ],
    );
    Ok((layout, expected))
}

/// Which outstanding read the scripted IO service completes next.
#[derive(Clone, Copy, Debug)]
enum Delivery {
    /// Oldest read first.
    Fifo,
    /// Newest read first.
    Lifo,
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    /// Reads the scan asked for before it next waited, as segment ids.
    Io(Vec<u32>),
    /// A read delivered for this segment.
    Delivered(u32),
    /// An array of this many rows came out.
    Piece(usize),
}

struct Run {
    /// Every array, in the order it came out.
    arrays: Vec<ArrayRef>,
    /// The arrays of each split, in order.
    splits: Vec<Vec<ArrayRef>>,
    events: Vec<Event>,
    /// Ports still held once the scan finished.
    leftover: usize,
}

/// Drives a scan the way an owner does, completing reads only while the scan waits.
fn drive(
    store: &Store,
    mut scan: Scan,
    mut pick: impl FnMut(&[ReadRequest]) -> usize,
) -> VortexResult<Run> {
    let mut inflight: Vec<ReadRequest> = Vec::new();
    let mut batch: Vec<u32> = Vec::new();
    let mut arrays = Vec::new();
    let mut splits: Vec<Vec<ArrayRef>> = Vec::new();
    let mut events = Vec::new();
    loop {
        match scan.step()? {
            Turn::Read(read) => {
                batch.push(*read.segment_id);
                inflight.push(read);
            }
            Turn::Output(split, array) => {
                if !batch.is_empty() {
                    events.push(Event::Io(std::mem::take(&mut batch)));
                }
                assert!(!array.is_empty(), "a scan never emits an empty array");
                events.push(Event::Piece(array.len()));
                if split >= splits.len() {
                    splits.resize_with(split + 1, Vec::new);
                }
                splits[split].push(array.clone());
                arrays.push(array);
            }
            Turn::Waiting => {
                if !batch.is_empty() {
                    events.push(Event::Io(std::mem::take(&mut batch)));
                }
                if inflight.is_empty() {
                    return Err(vortex_err!("scan waits with no reads in flight"));
                }
                let read = inflight.remove(pick(&inflight));
                events.push(Event::Delivered(*read.segment_id));
                scan.deliver(read.id, store.read(read.segment_id))?;
            }
            Turn::Done => {
                if !batch.is_empty() {
                    events.push(Event::Io(std::mem::take(&mut batch)));
                }
                break;
            }
        }
    }
    // Reads left in flight were read ahead for splits that emptied or cancelled with the
    // pipeline that asked; nothing waits for them.
    assert_eq!(
        scan.awaited_reads(),
        0,
        "scan finished with a pipeline waiting for a read"
    );
    let leftover = scan.live_ports();
    Ok(Run {
        arrays,
        splits,
        events,
        leftover,
    })
}

/// Runs `plan` over one split.
fn run(
    store: &Store,
    plan: &PlanRef,
    rows: Range<u64>,
    mask: Mask,
    pick: impl FnMut(&[ReadRequest]) -> usize,
) -> VortexResult<Run> {
    run_with_values(store, plan, rows, mask, ValueCache::default(), pick)
}

/// [`run`], sharing whole values with the other scans given `values`.
fn run_with_values(
    store: &Store,
    plan: &PlanRef,
    rows: Range<u64>,
    mask: Mask,
    values: ValueCache,
    pick: impl FnMut(&[ReadRequest]) -> usize,
) -> VortexResult<Run> {
    let scan = Scan::try_new(SESSION.clone(), plan.clone(), vec![Split { rows, mask }])?
        .with_value_cache(values);
    let run = drive(store, scan, pick)?;
    assert_eq!(run.leftover, 0, "a finished scan holds no port");
    Ok(run)
}

fn delivery(order: Delivery) -> impl FnMut(&[ReadRequest]) -> usize {
    move |inflight| match order {
        Delivery::Fifo => 0,
        Delivery::Lifo => inflight.len() - 1,
    }
}

/// Delivers segments in the given order.
fn scripted(order: &[u32]) -> impl FnMut(&[ReadRequest]) -> usize + '_ {
    let mut next = order.iter();
    move |inflight| {
        let segment = *next.next().expect("script covers every read");
        inflight
            .iter()
            .position(|r| *r.segment_id == segment)
            .expect("scripted segment is in flight")
    }
}

fn reads(events: &[Event]) -> usize {
    events
        .iter()
        .map(|event| match event {
            Event::Io(batch) => batch.len(),
            _ => 0,
        })
        .sum()
}

/// Every segment read, sorted.
fn segments_read(events: &[Event]) -> Vec<u32> {
    let mut read: Vec<u32> = events
        .iter()
        .flat_map(|event| match event {
            Event::Io(batch) => batch.clone(),
            _ => Vec::new(),
        })
        .collect();
    read.sort_unstable();
    read
}

fn pieces(events: &[Event]) -> Vec<usize> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Piece(len) => Some(*len),
            _ => None,
        })
        .collect()
}

/// A view's selection over its rows.
#[derive(Clone, Copy, Debug)]
enum Sel {
    All,
    None,
    EveryOther,
    /// Rows relative to the view start.
    Rows(&'static [usize]),
}

impl Sel {
    fn mask(self, len: usize) -> Mask {
        match self {
            Sel::All => Mask::new_true(len),
            Sel::None => Mask::new_false(len),
            Sel::EveryOther => Mask::from_iter((0..len).map(|i| i % 2 == 0)),
            Sel::Rows(rows) => Mask::from_indices(len, rows.iter().copied()),
        }
    }
}

/// Joins arrays covering consecutive rows into one.
fn join(dtype: &DType, arrays: Vec<ArrayRef>) -> VortexResult<ArrayRef> {
    Ok(ChunkedArray::try_new(arrays, dtype.clone())?.into_array())
}

/// Checks that the arrays, in the order they came out, are the selected rows of the view.
fn assert_view(
    expected: &ArrayRef,
    rows: &Range<u64>,
    mask: &Mask,
    arrays: Vec<ArrayRef>,
) -> VortexResult<()> {
    let actual = join(expected.dtype(), arrays)?;
    let expected = expected
        .slice(rows.start as usize..rows.end as usize)?
        .filter(mask.clone())?;
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::full(0..20, Sel::All)]
#[case::crosses_every_boundary(3..17, Sel::All)]
#[case::every_other(5..15, Sel::EveryOther)]
#[case::sparse(0..20, Sel::Rows(&[0, 6, 7, 19]))]
#[case::one_row(8..9, Sel::All)]
#[case::inside_one_chunk_per_column(13..16, Sel::All)]
#[case::nothing_selected(2..18, Sel::None)]
#[case::empty_range(5..5, Sel::All)]
fn views_of_one_plan(
    #[case] rows: Range<u64>,
    #[case] sel: Sel,
    #[values(Delivery::Fifo, Delivery::Lifo)] order: Delivery,
) -> VortexResult<()> {
    let store = Store::default();
    let (plan, expected) = fixture(&store)?;
    let mask = sel.mask((rows.end - rows.start) as usize);

    let run = run(&store, &plan, rows.clone(), mask.clone(), delivery(order))?;
    assert_view(&expected, &rows, &mask, run.arrays)
}

/// Splits cutting every column at different places, run as one scan, each produce their own
/// rows, and between them read every segment.
#[rstest]
fn splits_of_one_scan_read_the_segments_they_overlap(
    #[values([0, 4, 11, 20], [0, 9, 13, 20], [0, 1, 2, 20])] cuts: [u64; 4],
    #[values(1, 3)] active: usize,
    #[values(Delivery::Fifo, Delivery::Lifo)] order: Delivery,
) -> VortexResult<()> {
    let store = Store::default();
    let (plan, expected) = fixture(&store)?;
    let splits: Vec<Split> = cuts
        .windows(2)
        .map(|w| Split {
            rows: w[0]..w[1],
            mask: Sel::EveryOther.mask((w[1] - w[0]) as usize),
        })
        .collect();
    let scan = Scan::try_new(SESSION.clone(), plan, splits.clone())?.with_max_active(active);
    let run = drive(&store, scan, delivery(order))?;
    assert_eq!(run.leftover, 0, "a finished scan holds no port");
    let mut read = segments_read(&run.events);
    read.dedup();
    assert_eq!(read, (0..store.len() as u32).collect::<Vec<_>>());
    for (index, split) in splits.iter().enumerate() {
        assert_view(
            &expected,
            &split.rows,
            &split.mask,
            run.splits.get(index).cloned().unwrap_or_default(),
        )?;
    }
    Ok(())
}

#[test]
fn every_read_is_issued_before_any_is_delivered() -> VortexResult<()> {
    let store = Store::default();
    let (plan, _) = fixture(&store)?;

    let run = run(
        &store,
        &plan,
        0..ROWS,
        Mask::new_true(ROWS as usize),
        delivery(Delivery::Fifo),
    )?;
    let Some(Event::Io(first)) = run.events.first() else {
        return Err(vortex_err!("first event must be a read batch"));
    };
    assert_eq!(first.len(), store.len());
    assert_eq!(reads(&run.events), store.len());
    Ok(())
}

#[test]
fn unselected_chunks_are_never_read() -> VortexResult<()> {
    let store = Store::default();
    let (plan, expected) = fixture(&store)?;
    // Rows 7..12 only: a reads one chunk, b both, c one, d one, e.x one, e.y one.
    let mask = Mask::from_indices(ROWS as usize, 7..12);

    let run = run(
        &store,
        &plan,
        0..ROWS,
        mask.clone(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&run.events), 7);
    assert_view(&expected, &(0..ROWS), &mask, run.arrays)
}

#[test]
fn nothing_selected_issues_no_io_and_emits_nothing() -> VortexResult<()> {
    let store = Store::default();
    let (plan, _) = fixture(&store)?;
    let mask = Mask::new_false(ROWS as usize);

    let run = run(&store, &plan, 0..ROWS, mask, delivery(Delivery::Fifo))?;
    assert_eq!(reads(&run.events), 0);
    assert!(run.arrays.is_empty());
    Ok(())
}

/// `{a, b}` with `a` chunked `[0,7) [7,12) [12,20)` and `b` flat.
fn two_columns(store: &Store) -> VortexResult<(PlanRef, ArrayRef)> {
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let b = PrimitiveArray::from_iter((0..ROWS as i64).map(|v| v * 10)).into_array();
    let expected = StructArray::from_fields(&[("a", a.clone()), ("b", b.clone())])?.into_array();
    let layout = struct_plan(
        ROWS,
        expected.dtype().clone(),
        vec![store.chunked(&a, &[7, 5, 8])?, store.flat(&b)?],
    );
    Ok((layout, expected))
}

/// Fields chunked differently are coalesced up to the longest front batch rather than cut at
/// every batch boundary, however the reads complete.
///
/// Segments: a0=0, a1=1, a2=2, b=3.
#[rstest]
#[case::b_last(&[1, 0, 2, 3])]
#[case::a_chunk_last(&[3, 0, 2, 1])]
#[case::in_order(&[3, 0, 1, 2])]
fn pack_coalesces_misaligned_fields(#[case] order: &[u32]) -> VortexResult<()> {
    let store = Store::default();
    let (plan, expected) = two_columns(&store)?;
    let mask = Mask::new_true(ROWS as usize);

    let run = run(&store, &plan, 0..ROWS, mask.clone(), scripted(order))?;
    assert_eq!(pieces(&run.events), [ROWS as usize]);
    assert_view(&expected, &(0..ROWS), &mask, run.arrays)
}

/// A nullable struct's validity is its first slot, so it is the pack's first inlet, ahead of
/// fields chunked differently from it.
#[test]
fn nullable_pack_reads_validity_from_its_first_slot() -> VortexResult<()> {
    let store = Store::default();
    let validity = BoolArray::from_iter((0..ROWS).map(|v| v % 3 != 0)).into_array();
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let b = PrimitiveArray::from_iter((0..ROWS as i64).map(|v| v * 10)).into_array();
    let expected = StructArray::try_new(
        ["a", "b"].into(),
        [a.clone(), b.clone()],
        ROWS as usize,
        Validity::Array(validity.clone()),
    )?
    .into_array();
    let layout = struct_plan(
        ROWS,
        expected.dtype().clone(),
        vec![
            store.chunked(&validity, &[4, 16])?,
            store.chunked(&a, &[7, 5, 8])?,
            store.flat(&b)?,
        ],
    );
    let plan = layout;
    let rows = 2..18;
    let mask = Mask::from_iter((0..16).map(|v| v % 4 != 1));

    let run = run(
        &store,
        &plan,
        rows.clone(),
        mask.clone(),
        delivery(Delivery::Lifo),
    )?;
    assert_view(&expected, &rows, &mask, run.arrays)
}

/// Pack coalesces a field of short batches only until its inlet is full, so its sink is never
/// blocked waiting on the pack.
#[test]
fn pack_coalesces_until_an_inlet_is_full() -> VortexResult<()> {
    let store = Store::default();
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let b = PrimitiveArray::from_iter((0..ROWS as i64).map(|v| v * 10)).into_array();
    let expected = StructArray::from_fields(&[("a", a.clone()), ("b", b.clone())])?.into_array();
    let layout = struct_plan(
        ROWS,
        expected.dtype().clone(),
        vec![store.chunked(&a, &[1; ROWS as usize])?, store.flat(&b)?],
    );
    let plan = layout;
    let mask = Mask::new_true(ROWS as usize);

    let order = std::iter::once(ROWS as u32)
        .chain(0..ROWS as u32)
        .collect::<Vec<_>>();
    let run = run(&store, &plan, 0..ROWS, mask.clone(), scripted(&order))?;
    let delivered_before_output = run
        .events
        .iter()
        .take_while(|event| !matches!(event, Event::Piece(_)))
        .filter_map(|event| match event {
            Event::Delivered(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    let full = DEFAULT_CAPACITY as u32;
    assert_eq!(
        delivered_before_output,
        std::iter::once(ROWS as u32)
            .chain(0..full)
            .collect::<Vec<_>>()
    );
    assert_eq!(pieces(&run.events), [8, 8, 4]);
    assert_view(&expected, &(0..ROWS), &mask, run.arrays)
}

/// Fields chunked alike stream one struct per chunk.
#[test]
fn aligned_fields_stream_one_struct_per_chunk() -> VortexResult<()> {
    let store = Store::default();
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let b = PrimitiveArray::from_iter((0..ROWS as i64).map(|v| v * 10)).into_array();
    let expected = StructArray::from_fields(&[("a", a.clone()), ("b", b.clone())])?.into_array();
    let layout = struct_plan(
        ROWS,
        expected.dtype().clone(),
        vec![
            store.chunked(&a, &[7, 5, 8])?,
            store.chunked(&b, &[7, 5, 8])?,
        ],
    );
    let plan = layout;
    let mask = Mask::new_true(ROWS as usize);

    let run = run(
        &store,
        &plan,
        0..ROWS,
        mask.clone(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(pieces(&run.events), [7, 5, 8]);
    assert_view(&expected, &(0..ROWS), &mask, run.arrays)
}

/// A segment scan keeps the rows its split selects, and so does a filter over the same scan,
/// which runs as the same source.
#[rstest]
#[case::every_other(Sel::EveryOther)]
#[case::sparse(Sel::Rows(&[1, 4]))]
#[case::nothing(Sel::None)]
fn scan_keeps_the_selection_with_or_without_a_filter(#[case] sel: Sel) -> VortexResult<()> {
    let store = Store::default();
    let values = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let filtered = store.flat(&values)?;
    let scan = filtered
        .as_opt::<Filter>()
        .ok_or_else(|| vortex_err!("the test source has a filter wrapper"))?
        .child_plan()?;
    assert!(scan.is::<TestSource>());

    let rows = 3..9;
    let mask = sel.mask(6);
    for plan in [&scan, &filtered] {
        let kept = run(
            &store,
            plan,
            rows.clone(),
            mask.clone(),
            delivery(Delivery::Fifo),
        )?;
        if mask.all_false() {
            assert_eq!(reads(&kept.events), 0, "nothing selected reads nothing");
        }
        assert_view(&values, &rows, &mask, kept.arrays)?;
    }
    Ok(())
}

/// A take reads its values over their whole domain and its codes over the selection, including
/// when a predicate has been pushed onto the values, and emits nothing before the values are
/// whole. Later scans sharing its value cache reuse the values and read only the codes; a scan
/// with a cache of its own reads them again.
#[rstest]
#[case::values(false)]
#[case::predicate(true)]
fn take_waits_for_whole_values_and_keeps_them(
    #[case] predicate: bool,
    #[values(3, 1536)] values_len: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let values =
        VarBinViewArray::from_iter_str((0..values_len).map(|row| ["a", "b", "c"][row % 3]))
            .into_array();
    let codes = PrimitiveArray::from_iter((0..ROWS).map(|v| (v % 3) as u8)).into_array();
    let layout = dict(store.flat(&values)?, store.flat(&codes)?);
    let mut plan = layout;
    let expected = if predicate {
        BoolArray::from_iter((0..ROWS).map(|row| row % 3 != 0)).into_array()
    } else {
        VarBinViewArray::from_iter_str((0..ROWS).map(|row| ["a", "b", "c"][(row % 3) as usize]))
            .into_array()
    };
    if predicate {
        let expression = gt(root(), lit("a"))
            .bind(plan.dtype())?
            .optimize_recursive()?;
        plan = optimize(EvalPlan::try_new(expression, plan)?.into_plan(), &SESSION)?;
    }
    assert!(plan.is::<Take>());

    let mask = Sel::EveryOther.mask(10);
    let cache = ValueCache::default();
    // Codes (segment 1) land first; nothing comes out until the values (segment 0) do.
    let first = run_with_values(
        &store,
        &plan,
        0..10,
        mask.clone(),
        cache.clone(),
        scripted(&[1, 0]),
    )?;
    assert_eq!(reads(&first.events), 2);
    let first_piece = first
        .events
        .iter()
        .position(|e| matches!(e, Event::Piece(_)))
        .vortex_expect("a piece");
    assert!(
        first.events[first_piece..]
            .iter()
            .all(|e| !matches!(e, Event::Delivered(_))),
        "the only array must follow both deliveries"
    );
    assert_view(&expected, &(0..10), &mask, first.arrays)?;

    let rows = 10..20;
    let shared = run_with_values(
        &store,
        &plan,
        rows.clone(),
        mask.clone(),
        cache,
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&shared.events), 1, "only the codes are read again");
    assert_view(&expected, &rows, &mask, shared.arrays)?;

    let fresh = run(
        &store,
        &plan,
        rows.clone(),
        mask.clone(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(
        reads(&fresh.events),
        2,
        "a new cache reads the values again"
    );
    assert_view(&expected, &rows, &mask, fresh.arrays)
}

/// A predicate over a dictionary and the projection of the same dictionary share its values: once
/// the predicate's scan has decoded them, the projection's scan reads only the codes.
#[test]
fn predicate_and_projection_share_dictionary_values() -> VortexResult<()> {
    let store = Store::default();
    let values = VarBinViewArray::from_iter_str(["a", "b", "c"]).into_array();
    let codes = PrimitiveArray::from_iter((0..ROWS).map(|v| (v % 3) as u8)).into_array();
    let projection = dict(
        SharePlan::new(store.flat(&values)?).into_plan(),
        store.flat(&codes)?,
    );
    let expression = gt(root(), lit("a"))
        .bind(projection.dtype())?
        .optimize_recursive()?;
    let predicate = optimize(
        EvalPlan::try_new(expression, projection.clone())?.into_plan(),
        &SESSION,
    )?;
    assert!(predicate.is::<Take>());

    let rows = 0..10;
    let mask = Mask::new_true(10);
    let cache = ValueCache::default();
    let filtered = run_with_values(
        &store,
        &predicate,
        rows.clone(),
        mask.clone(),
        cache.clone(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&filtered.events), 2);
    let expected = BoolArray::from_iter((0..ROWS).map(|row| row % 3 != 0)).into_array();
    assert_view(&expected, &rows, &mask, filtered.arrays)?;

    let projected = run_with_values(
        &store,
        &projection,
        rows.clone(),
        mask.clone(),
        cache,
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(
        reads(&projected.events),
        1,
        "the projection reuses the values the predicate decoded"
    );
    let expected =
        VarBinViewArray::from_iter_str((0..ROWS).map(|row| ["a", "b", "c"][(row % 3) as usize]))
            .into_array();
    assert_view(&expected, &rows, &mask, projected.arrays)
}

#[rstest]
#[case::utf8(DType::Utf8(true.into()))]
#[case::binary(DType::Binary(true.into()))]
fn sparse_string_take_compacts_referenced_values(
    #[case] dtype: DType,
    #[values(1, 32)] repetitions: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let short_value = b"zero".as_slice();
    let long_value = b"dictionary value 1535 exceeds inline storage".as_slice();
    let values = VarBinArray::from_iter(
        (0..1536).map(|row| match row {
            0 => Some(short_value.to_vec()),
            1 => None,
            1535 => Some(long_value.to_vec()),
            _ => Some(format!("dictionary value {row}").into_bytes()),
        }),
        dtype.clone(),
    )
    .into_array();
    let len = repetitions * 6;
    let rows = 0..u64::try_from(len)?;
    let codes = PrimitiveArray::from_option_iter(
        [Some(1535u32), Some(1), None, Some(0), Some(1535), Some(0)]
            .into_iter()
            .cycle()
            .take(len),
    )
    .into_array();
    let plan = dict(store.flat(&values)?, store.flat(&codes)?);
    let mask = Mask::new_true(len);
    let result = run(
        &store,
        &plan,
        rows.clone(),
        mask.clone(),
        delivery(Delivery::Lifo),
    )?;

    // Repeated codes retain a shared dictionary, with only the three referenced entries.
    assert!(
        result
            .arrays
            .iter()
            .all(|array| array.as_::<Dict>().values().len() == 3)
    );
    let expected = VarBinArray::from_iter(
        [
            Some(long_value),
            None,
            None,
            Some(short_value),
            Some(long_value),
            Some(short_value),
        ]
        .into_iter()
        .cycle()
        .take(len),
        dtype,
    )
    .into_array();
    assert_view(&expected, &rows, &mask, result.arrays)
}

#[rstest]
fn sparse_string_take_ignores_null_code_payload(
    #[values(false, true)] has_valid_code: bool,
) -> VortexResult<()> {
    let store = Store::default();
    let dtype = DType::Utf8(true.into());
    let values =
        VarBinArray::from_iter([Some(b"value".as_slice()); 1536], dtype.clone()).into_array();
    let codes = PrimitiveArray::new(
        Buffer::from(vec![u64::MAX, 0]),
        Validity::Array(BoolArray::from_iter([false, has_valid_code]).into_array()),
    )
    .into_array();
    let plan = dict(store.flat(&values)?, store.flat(&codes)?);
    let mask = Mask::new_true(2);
    let result = run(&store, &plan, 0..2, mask.clone(), delivery(Delivery::Lifo))?;
    assert!(
        result
            .arrays
            .iter()
            .all(|array| { array.as_::<Dict>().values().len() == usize::from(has_valid_code) })
    );
    let expected =
        VarBinArray::from_iter([None, has_valid_code.then_some(b"value".as_slice())], dtype)
            .into_array();
    assert_view(&expected, &(0..2), &mask, result.arrays)
}

#[test]
fn sparse_string_take_rejects_out_of_range_code() -> VortexResult<()> {
    let store = Store::default();
    let values =
        VarBinArray::from_iter([Some(b"value".as_slice()); 1536], DType::Utf8(true.into()))
            .into_array();
    let codes = PrimitiveArray::from_iter([1536u32]).into_array();
    let plan = dict(store.flat(&values)?, store.flat(&codes)?);
    let result = run(
        &store,
        &plan,
        0..1,
        Mask::new_true(1),
        delivery(Delivery::Lifo),
    );
    let error = result
        .err()
        .vortex_expect("out-of-range dictionary code must fail");
    assert!(error.to_string().contains("Dictionary code out of bounds"));
    Ok(())
}

#[test]
fn sparse_string_take_rejects_negative_code() -> VortexResult<()> {
    let store = Store::default();
    let values =
        VarBinArray::from_iter([Some(b"value".as_slice()); 1536], DType::Utf8(true.into()))
            .into_array();
    let codes = PrimitiveArray::from_iter([-1_i64]).into_array();
    let plan = dict(store.flat(&values)?, store.flat(&codes)?);
    let result = run(
        &store,
        &plan,
        0..1,
        Mask::new_true(1),
        delivery(Delivery::Lifo),
    );
    let error = result
        .err()
        .vortex_expect("negative dictionary code must fail");
    let expected = usize::try_from(-1_i64)
        .err()
        .vortex_expect("a negative code cannot be a dictionary index");
    assert_eq!(
        error
            .source()
            .and_then(|source| source.downcast_ref::<TryFromIntError>()),
        Some(&expected)
    );
    Ok(())
}

#[rstest]
#[case::f32(PrimitiveArray::from_iter([0.0f32]).into_array())]
#[case::f64(PrimitiveArray::from_iter([0.0f64]).into_array())]
fn sparse_string_take_rejects_non_integer_codes(#[case] codes: ArrayRef) -> VortexResult<()> {
    let store = Store::default();
    let values =
        VarBinArray::from_iter([Some(b"value".as_slice()); 1536], DType::Utf8(true.into()))
            .into_array();
    let plan = dict(store.flat(&values)?, store.flat(&codes)?);
    let result = run(
        &store,
        &plan,
        0..1,
        Mask::new_true(1),
        delivery(Delivery::Lifo),
    );
    let error = result
        .err()
        .vortex_expect("floating dictionary codes must fail");
    assert!(error.to_string().contains("expected type: int"));
    Ok(())
}

fn varbin_values(len: usize, dtype: DType) -> ArrayRef {
    VarBinArray::from_iter(
        (0..len).map(|i| (i != 1).then(|| format!("val-{i}"))),
        dtype,
    )
    .into_array()
}

#[test]
fn sparse_dict_threshold_boundaries_and_cache_sharing() -> VortexResult<()> {
    let cases = [
        // Below 1024 values threshold: stays Shared even with 1 code.
        (1023, 1, DType::Utf8(Nullability::Nullable), false),
        // At 1024 values, codes * 4 == 1024 (not strictly <): stays Shared.
        (1024, 256, DType::Utf8(Nullability::Nullable), false),
        // At 1024 values, codes * 4 == 1020 < 1024: compacts the referenced entries.
        (1024, 255, DType::Utf8(Nullability::Nullable), true),
        (1024, 255, DType::Binary(Nullability::Nullable), true),
    ];

    for (values_len, codes_len, dtype, expect_compact) in cases {
        let store = Store::default();
        let values = varbin_values(values_len, dtype.clone());
        let code_values = (0..codes_len)
            .map(|i| Ok((i % 7 != 0).then_some(u32::try_from(i % values_len)?)))
            .collect::<VortexResult<Vec<_>>>()?;
        let codes = PrimitiveArray::from_option_iter(code_values).into_array();
        let plan = dict(store.flat(&values)?, store.flat(&codes)?);
        let mask = Mask::new_true(codes_len);

        let result = run_with_values(
            &store,
            &plan,
            0..codes_len as u64,
            mask.clone(),
            ValueCache::default(),
            delivery(Delivery::Fifo),
        )?;
        assert_eq!(reads(&result.events), 2);
        assert_eq!(result.arrays.len(), 1);

        let dict_values = result.arrays[0].as_::<Dict>().values();
        if expect_compact {
            assert_eq!(
                dict_values.len(),
                (0..codes_len).filter(|i| i % 7 != 0).count()
            );
            assert!(!dict_values.is::<Shared>());
        } else {
            assert!(dict_values.is::<Shared>());
        }

        let expected = VarBinArray::from_iter(
            (0..codes_len).map(|i| {
                let idx = i % values_len;
                (i % 7 != 0 && idx != 1).then(|| format!("val-{idx}"))
            }),
            dtype,
        )
        .into_array();
        assert_view(&expected, &(0..codes_len as u64), &mask, result.arrays)?;
    }

    // Already-canonical string dictionaries stay Shared even when sparse.
    let store = Store::default();
    let canonical_values =
        VarBinViewArray::from_iter_str((0..1024).map(|i| format!("val-{i}"))).into_array();
    let canonical_codes = PrimitiveArray::from_iter([1023u32, 0, 1023]).into_array();
    let canonical_plan = dict(
        store.flat(&canonical_values)?,
        store.flat(&canonical_codes)?,
    );
    let canonical_mask = Mask::new_true(3);
    let canonical_run = run_with_values(
        &store,
        &canonical_plan,
        0..3,
        canonical_mask.clone(),
        ValueCache::default(),
        delivery(Delivery::Fifo),
    )?;
    assert!(
        canonical_run.arrays[0]
            .as_::<Dict>()
            .values()
            .is::<Shared>()
    );
    let canonical_expected =
        VarBinViewArray::from_iter_str(["val-1023", "val-0", "val-1023"]).into_array();
    assert_view(
        &canonical_expected,
        &(0..3),
        &canonical_mask,
        canonical_run.arrays,
    )?;

    // Primitive dictionaries stay Shared even when sparse.
    let store = Store::default();
    let prim_values = PrimitiveArray::from_iter(0..1024i32).into_array();
    let prim_codes = PrimitiveArray::from_option_iter([Some(1023u32), None, Some(5)]).into_array();
    let prim_plan = dict(store.flat(&prim_values)?, store.flat(&prim_codes)?);
    let prim_mask = Mask::new_true(3);
    let prim_run = run_with_values(
        &store,
        &prim_plan,
        0..3,
        prim_mask.clone(),
        ValueCache::default(),
        delivery(Delivery::Fifo),
    )?;
    assert!(prim_run.arrays[0].as_::<Dict>().values().is::<Shared>());
    let prim_expected =
        PrimitiveArray::from_option_iter([Some(1023i32), None, Some(5)]).into_array();
    assert_view(&prim_expected, &(0..3), &prim_mask, prim_run.arrays)?;

    // Mixed sparse and dense chunks reuse cached values while choosing different wrappers.
    let store = Store::default();
    let dtype = DType::Utf8(Nullability::Nullable);
    let values = varbin_values(1024, dtype.clone());
    let codes = PrimitiveArray::from_option_iter((0..260u32).map(|i| (i != 2).then_some(i % 1024)))
        .into_array();
    let plan = dict(store.flat(&values)?, store.chunked(&codes, &[4, 256])?);
    let cache = ValueCache::default();

    let sparse_run = run_with_values(
        &store,
        &plan,
        0..4,
        Mask::new_true(4),
        cache.clone(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&sparse_run.events), 2);
    assert_eq!(sparse_run.arrays[0].as_::<Dict>().values().len(), 3);

    let dense_run = run_with_values(
        &store,
        &plan,
        4..260,
        Mask::new_true(256),
        cache,
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&dense_run.events), 1);
    assert!(dense_run.arrays[0].as_::<Dict>().values().is::<Shared>());

    // Empty selection on a dictionary reads nothing and emits no batches.
    let empty_run = run_with_values(
        &store,
        &plan,
        0..4,
        Mask::new_false(4),
        ValueCache::default(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&empty_run.events), 0);
    assert!(empty_run.arrays.is_empty());

    let expected = VarBinArray::from_iter(
        (0..260).map(|i| (i != 1 && i != 2).then(|| format!("val-{i}"))),
        dtype,
    )
    .into_array();
    let mut combined = sparse_run.arrays;
    combined.extend(dense_run.arrays);
    assert_view(&expected, &(0..260), &Mask::new_true(260), combined)
}

#[test]
fn take_joins_more_value_chunks_than_default_port_capacity() -> VortexResult<()> {
    let store = Store::default();
    let chunks = DEFAULT_CAPACITY + 4;
    let values = PrimitiveArray::from_iter(0..i32::try_from(chunks)?).into_array();
    let sizes = vec![1usize; chunks];
    let codes = PrimitiveArray::from_iter([0u32, u32::try_from(chunks - 1)?]).into_array();
    let plan = dict(store.chunked(&values, &sizes)?, store.flat(&codes)?);
    let mask = Mask::new_true(2);

    let result = run_with_values(
        &store,
        &plan,
        0..2,
        mask.clone(),
        ValueCache::default(),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&result.events), chunks + 1);
    let expected = PrimitiveArray::from_iter([0i32, i32::try_from(chunks - 1)?]).into_array();
    assert_view(&expected, &(0..2), &mask, result.arrays)
}

#[test]
fn eval_applies_expression_to_selected_rows() -> VortexResult<()> {
    let store = Store::default();
    let (plan, _) = two_columns(&store)?;
    let expression = gt(get_item("a", root()), lit(4_i32)).bind(plan.dtype())?;
    let expected = BoolArray::from_iter((0..ROWS).map(|row| row > 4)).into_array();
    let plan = EvalPlan::try_new(expression, plan)?.into_plan();

    let rows = 2..18;
    let mask = Sel::EveryOther.mask(16);
    for plan in [plan.clone(), optimize(plan, &SESSION)?] {
        let run = run(
            &store,
            &plan,
            rows.clone(),
            mask.clone(),
            delivery(Delivery::Lifo),
        )?;
        assert_view(&expected, &rows, &mask, run.arrays)?;
    }
    Ok(())
}

/// A column read by two fields of one struct is read by each field, and both get it.
#[test]
fn a_segment_two_readers_need_is_read_by_each() -> VortexResult<()> {
    let store = Store::default();
    let a = PrimitiveArray::from_iter(0..ROWS as i32).into_array();
    let column = store.chunked(&a, &[7, 13])?;
    let expected = StructArray::from_fields(&[("x", a.clone()), ("y", a)])?.into_array();
    let fields = expected
        .dtype()
        .as_struct_fields_opt()
        .vortex_expect("struct")
        .clone();
    let plan = PackPlan::try_new(
        fields,
        Nullability::NonNullable,
        ROWS,
        vec![column.clone(), column],
        None,
    )?
    .into_plan();
    let rows = 3..17;
    let mask = Sel::EveryOther.mask(14);

    let run = run(
        &store,
        &plan,
        rows.clone(),
        mask.clone(),
        delivery(Delivery::Lifo),
    )?;
    assert_eq!(segments_read(&run.events), [0, 0, 1, 1]);
    assert_view(&expected, &rows, &mask, run.arrays)
}

#[rstest]
#[case::sparse(2..19, vec![0, 5, 14, 16])]
#[case::contiguous(2..19, (5..10).collect())]
#[case::empty(2..19, vec![])]
fn bound_selection_matches_projection(
    #[case] rows: Range<u64>,
    #[case] indices: Vec<usize>,
) -> VortexResult<()> {
    let store = Store::default();
    let (plan, expected) = fixture(&store)?;
    let mask = Mask::from_indices((rows.end - rows.start) as usize, indices);
    let plan = selected(plan, rows.clone(), mask.clone());
    let result = run(
        &store,
        &plan,
        rows.clone(),
        Mask::new_true(mask.len()),
        delivery(Delivery::Lifo),
    )?;
    assert_view(&expected, &rows, &mask, result.arrays)
}

#[test]
fn bound_selection_never_initializes_skipped_chunks() -> VortexResult<()> {
    let store = Store::default();
    let array = PrimitiveArray::from_iter(0..20i32).into_array();
    let first = store.flat(&array.slice(0..5)?)?;
    let last = store.flat(&array.slice(15..20)?)?;
    let children = (0..4)
        .map(|index| {
            let (first, last) = (first.clone(), last.clone());
            Some(LazyPlanRef::lazy(move || match index {
                0 => Ok(first.clone()),
                3 => Ok(last.clone()),
                _ => Err(vortex_err!("unselected chunk {index} was initialized")),
            }))
        })
        .collect();
    // SAFETY: All four logical chunks have five rows of the same primitive dtype. The two
    // unselected initializers deliberately fail to detect discovery as well as compilation.
    let plan = unsafe {
        ConcatPlan::from_slots_unchecked(
            array.dtype().clone(),
            20,
            vec![0, 5, 10, 15].into(),
            children,
        )
    }
    .into_plan();
    let mask = Mask::from_indices(20, [2, 17]);
    let plan = selected(plan, 0..20, mask.clone());
    let result = run(
        &store,
        &plan,
        0..20,
        Mask::new_true(20),
        delivery(Delivery::Fifo),
    )?;
    assert_eq!(reads(&result.events), 2);
    assert_view(&array, &(0..20), &mask, result.arrays)
}

#[test]
fn bound_selection_keeps_whole_dictionary_values() -> VortexResult<()> {
    let store = Store::default();
    let values = PrimitiveArray::from_iter(100..120i32).into_array();
    let codes = PrimitiveArray::from_iter((0..20u32).rev()).into_array();
    let layout = dict(
        store.chunked(&values, &[5, 5, 5, 5])?,
        store.chunked(&codes, &[5, 5, 5, 5])?,
    );
    let mask = Mask::from_indices(20, [1, 18]);
    let plan = selected(layout, 0..20, mask);
    let result = run(
        &store,
        &plan,
        0..20,
        Mask::new_true(20),
        delivery(Delivery::Lifo),
    )?;
    assert_eq!(reads(&result.events), 6, "all values and two code chunks");
    assert_arrays_eq!(
        join(values.dtype(), result.arrays)?,
        PrimitiveArray::from_iter([118, 101]).into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}
