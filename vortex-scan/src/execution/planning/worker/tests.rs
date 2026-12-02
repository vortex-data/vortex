// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::task::Waker;

use rstest::rstest;
use vortex_array::assert_arrays_eq;
use vortex_buffer::Alignment;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_io::request::ByteRead;
use vortex_io::request::IoRequest;
use vortex_io::request::ObjectIdentity;
use vortex_io::request::ObjectSpec;

use super::*;
use crate::exec::ExhaustedFlag;
use crate::execution::planning::tests::scripted::Log;
use crate::execution::planning::tests::scripted::MorselStep;
use crate::execution::planning::tests::scripted::PlannerStep;
use crate::execution::planning::tests::scripted::RecordingIo;
use crate::execution::planning::tests::scripted::ScriptedPlanner;
use crate::execution::planning::tests::scripted::ScriptedUnits;
use crate::execution::planning::tests::scripted::array_of;
use crate::execution::planning::tests::scripted::ctx;
use crate::execution::planning::tests::scripted::scope;
use crate::planning::planner::OpenPlanner;
use crate::planning::unit::WorkRange;

fn request(id: u32, offset: u32) -> IoRequest {
    IoRequest {
        intent: IoIntent::Fetch,
        request: IoRequestId(id),
        read: read_at(offset),
    }
}

fn read_at(offset: u32) -> ByteRead {
    ByteRead::range(u64::from(offset), 4, Alignment::none())
}

fn canned(source: RecordingIo) -> RecordingIo {
    source.canned_bytes(0, buffer![0u8, 1, 2, 3].into_byte_buffer());
    source.canned_bytes(4, buffer![4u8, 5, 6, 7].into_byte_buffer());
    source
}

fn source() -> RecordingIo {
    canned(RecordingIo::default())
}

fn lifo_source() -> RecordingIo {
    canned(RecordingIo::lifo())
}

fn one_batch_morsel(scope: WorkScope, rows: u64) -> PlannerStep {
    PlannerStep::Morsel(
        scope,
        vec![
            MorselStep::Compute(MorselOutput::Batch(array_of(rows))),
            MorselStep::Compute(MorselOutput::Done),
        ],
    )
}

fn lengths(batches: &[ArrayRef]) -> Vec<usize> {
    batches.iter().map(|batch| batch.len()).collect()
}

fn ready_unit(name: &'static str, log: &Log, rows: u64) -> Box<dyn Planner> {
    ScriptedPlanner::boxed(
        name,
        vec![one_batch_morsel(scope(0..rows), rows), PlannerStep::Done],
        log,
    )
}

fn reading_unit(name: &'static str, log: &Log, rows: u64) -> Box<dyn Planner> {
    ScriptedPlanner::boxed(
        name,
        vec![
            PlannerStep::Io(vec![request(0, 0)]),
            one_batch_morsel(scope(0..rows), rows),
            PlannerStep::Done,
        ],
        log,
    )
}

#[test]
fn root_done_produces_nothing() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedPlanner::boxed("root", vec![PlannerStep::Done], &log);
    let batches = source().run(root)?;
    assert!(batches.is_empty());
    assert_eq!(log.events(), vec!["compute root"]);
    Ok(())
}

#[test]
fn one_morsel_one_batch() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![one_batch_morsel(scope(10..20), 3), PlannerStep::Done],
        &log,
    );
    let batches = source().run(root)?;
    assert_eq!(batches.len(), 1);
    assert_arrays_eq!(batches[0], array_of(3), &mut ctx());
    Ok(())
}

#[test]
fn two_morsels_emit_in_order() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            one_batch_morsel(scope(0..1), 1),
            one_batch_morsel(scope(1..3), 2),
            PlannerStep::Done,
        ],
        &log,
    );
    let batches = source().run(root)?;
    assert_eq!(lengths(&batches), vec![1, 2]);
    Ok(())
}

#[test]
fn dfs_finishes_child_subtree_before_parent_continues() -> VortexResult<()> {
    let log = Log::default();
    let child = PlannerStep::Planner(
        scope(0..5),
        vec![one_batch_morsel(scope(0..5), 1), PlannerStep::Done],
    );
    let root = ScriptedPlanner::boxed(
        "parent",
        vec![
            child,
            PlannerStep::Continue,
            one_batch_morsel(scope(5..10), 2),
            PlannerStep::Done,
        ],
        &log,
    );
    let batches = source().run(root)?;
    assert_eq!(lengths(&batches), vec![1, 2]);
    assert_eq!(
        log.events(),
        vec![
            "compute parent",
            "compute child",
            "compute morsel",
            "compute morsel",
            "compute child",
            "compute parent",
            "compute parent",
            "compute morsel",
            "compute morsel",
            "compute parent",
        ]
    );
    Ok(())
}

#[test]
fn needs_io_delivers_every_request_in_order() -> VortexResult<()> {
    let log = Log::default();
    let source = source();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Io(vec![request(0, 4), request(1, 0)]),
            PlannerStep::Done,
        ],
        &log,
    );
    let batches = source.run(root)?;
    assert!(batches.is_empty());
    assert_eq!(source.performed(), vec![read_at(4), read_at(0)]);
    assert_eq!(
        log.events(),
        vec![
            "publish root",
            "deliver root 0",
            "deliver root 1",
            "compute root",
        ]
    );
    Ok(())
}

/// A fetch published while CPU work is left is performed once, and delivered when the planner
/// gets round to waiting for it.
#[test]
fn fetch_published_ahead_is_delivered_when_awaited() -> VortexResult<()> {
    let log = Log::default();
    let source = source();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::NeedsIO(vec![request(0, 0)]),
            PlannerStep::Continue,
            PlannerStep::Await(vec![IoRequestId(0)]),
            PlannerStep::Done,
        ],
        &log,
    );
    source.run(root)?;
    assert_eq!(source.performed(), vec![read_at(0)]);
    assert_eq!(
        log.events(),
        vec![
            "compute root",
            "compute root",
            "deliver root 0",
            "compute root",
        ]
    );
    Ok(())
}

#[test]
fn continue_requeues() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Continue,
            PlannerStep::Continue,
            PlannerStep::Done,
        ],
        &log,
    );
    source().run(root)?;
    assert_eq!(
        log.events()
            .iter()
            .filter(|event| event.as_str() == "compute root")
            .count(),
        3
    );
    Ok(())
}

#[test]
fn io_failure_propagates_after_two_performs() -> VortexResult<()> {
    let log = Log::default();
    let source = source();
    source.fail(4, "disk on fire");
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Io(vec![request(0, 0), request(1, 4)]),
            PlannerStep::Done,
        ],
        &log,
    );
    let err = source.run(root).err().map(|e| e.to_string());
    assert!(
        err.as_deref().is_some_and(|m| m.contains("disk on fire")),
        "{err:?}"
    );
    assert_eq!(source.performed().len(), 2);
    Ok(())
}

#[test]
fn completions_out_of_order_within_one_batch() -> VortexResult<()> {
    let log = Log::default();
    let source = lifo_source();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Io(vec![request(0, 0), request(1, 4)]),
            PlannerStep::Done,
        ],
        &log,
    );
    source.run(root)?;
    assert_eq!(
        source.performed(),
        vec![read_at(0), read_at(4)],
        "submitted in request order"
    );
    assert_eq!(
        log.events(),
        vec![
            "publish root",
            "deliver root 1",
            "deliver root 0",
            "compute root",
        ]
    );
    Ok(())
}

#[test]
fn completions_out_of_order_across_parked_items() -> VortexResult<()> {
    let log = Log::default();
    let source = lifo_source();
    let child = |id: u32, offset: u32| {
        PlannerStep::Planner(
            scope(0..1),
            vec![
                PlannerStep::Io(vec![request(id, offset)]),
                PlannerStep::Done,
            ],
        )
    };
    let root = ScriptedPlanner::boxed(
        "root",
        vec![child(5, 0), child(6, 4), PlannerStep::Done],
        &log,
    );
    source.run(root)?;
    let deliveries: Vec<_> = log
        .events()
        .into_iter()
        .filter(|event| event.starts_with("deliver"))
        .collect();
    assert_eq!(
        deliveries,
        vec!["deliver child 6", "deliver child 5"],
        "both children were parked before either completed"
    );
    Ok(())
}

#[test]
fn morsel_needs_io_midway() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Morsel(
                scope(0..4),
                vec![
                    MorselStep::Compute(MorselOutput::Batch(array_of(1))),
                    MorselStep::Io(vec![request(0, 0)]),
                    MorselStep::Compute(MorselOutput::Batch(array_of(2))),
                    MorselStep::Compute(MorselOutput::Done),
                ],
            ),
            PlannerStep::Done,
        ],
        &log,
    );
    let batches = source().run(root)?;
    assert_eq!(batches.len(), 2);
    assert_arrays_eq!(batches[0], array_of(1), &mut ctx());
    assert_arrays_eq!(batches[1], array_of(2), &mut ctx());
    Ok(())
}

#[rstest]
#[case::empty_batch(
    vec![PlannerStep::Morsel(scope(0..1), vec![MorselStep::Compute(MorselOutput::Batch(array_of(0)))])],
    "empty batch"
)]
#[case::empty_io(vec![PlannerStep::Io(vec![])], "empty batch")]
#[case::republished_fetch(
    vec![
        PlannerStep::NeedsIO(vec![request(0, 0)]),
        PlannerStep::NeedsIO(vec![request(0, 0)]),
    ],
    "published while it is outstanding"
)]
#[case::waiting_for_nothing(vec![PlannerStep::Wait], "waits with no outstanding fetch")]
#[case::still_waiting_after_the_last_delivery(
    vec![PlannerStep::Io(vec![request(0, 0)]), PlannerStep::Wait],
    "waits with no outstanding fetch"
)]
fn protocol_errors(#[case] mut steps: Vec<PlannerStep>, #[case] message: &str) -> VortexResult<()> {
    let log = Log::default();
    steps.push(PlannerStep::Done);
    let root = ScriptedPlanner::boxed("root", steps, &log);
    let err = source().run(root).err().map(|e| e.to_string());
    assert!(
        err.as_deref().is_some_and(|m| m.contains(message)),
        "{err:?}"
    );
    Ok(())
}

#[rstest]
#[case(IoIntent::Announce)]
#[case(IoIntent::Prefetch)]
fn optional_publication_does_not_park_or_receive_bytes(
    #[case] intent: IoIntent,
) -> VortexResult<()> {
    let log = Log::default();
    let source = source();
    let mut optional = request(0, 0);
    optional.intent = intent;
    let root = ScriptedPlanner::boxed(
        "warm",
        vec![
            PlannerStep::NeedsIO(vec![optional]),
            one_batch_morsel(scope(0..1), 1),
            PlannerStep::Done,
        ],
        &log,
    );
    let batches = source.run(root)?;
    assert_eq!(batches.len(), 1);
    assert!(source.performed().is_empty());
    assert!(
        !log.events()
            .iter()
            .any(|event| event.starts_with("deliver"))
    );
    Ok(())
}

#[test]
fn optional_requests_cannot_be_wait_dependencies() -> VortexResult<()> {
    let source = source();
    let mut optional = request(0, 0);
    optional.intent = IoIntent::Announce;
    let root = ScriptedPlanner::boxed(
        "root",
        vec![PlannerStep::Io(vec![optional])],
        &Log::default(),
    );
    let error = source.run(root).err().map(|error| error.to_string());
    assert!(error.is_some_and(|error| error.contains("waits with no outstanding fetch")));
    assert!(source.performed().is_empty());
    Ok(())
}

#[test]
fn optional_registration_can_be_promoted_to_fetch() -> VortexResult<()> {
    let source = source();
    let mut optional = request(0, 0);
    optional.intent = IoIntent::Announce;
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::NeedsIO(vec![optional]),
            PlannerStep::Io(vec![request(0, 0)]),
            PlannerStep::Done,
        ],
        &Log::default(),
    );
    source.run(root)?;
    assert_eq!(source.performed().len(), 1);
    Ok(())
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<Worker>();
};

/// A unit waiting for its read does not hold up a later unit with ready work: the worker claims
/// the later one.
#[test]
fn a_ready_unit_runs_while_an_earlier_one_reads() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut worker = io.worker(
        vec![
            reading_unit("reading", &log, 2),
            ready_unit("ready", &log, 1),
        ],
        false,
    );
    let first = io.next(&mut worker).transpose()?;
    assert_eq!(first.map(|batch| batch.len()), Some(1));
    assert!(log.events().contains(&"publish reading".to_string()));
    assert!(!log.events().contains(&"deliver reading 0".to_string()));

    assert_eq!(lengths(&io.drain(&mut worker)?), vec![2]);
    Ok(())
}

/// An ordered worker holds a later unit's batch until an earlier unit, still reading, returns.
#[test]
fn an_ordered_worker_returns_units_in_order() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut worker = io.worker(
        vec![
            reading_unit("reading", &log, 2),
            ready_unit("ready", &log, 1),
        ],
        true,
    );
    assert_eq!(lengths(&io.drain(&mut worker)?), vec![2, 1]);
    Ok(())
}

#[test]
fn units_are_claimed_in_order() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let unit = |rows: u64| {
        ScriptedPlanner::boxed(
            "unit",
            vec![
                PlannerStep::Continue,
                one_batch_morsel(scope(0..rows), rows),
                PlannerStep::Done,
            ],
            &log,
        )
    };
    let mut worker = io.worker(vec![unit(1), unit(2)], false);
    assert_eq!(lengths(&io.drain(&mut worker)?), vec![1, 2]);
    Ok(())
}

#[test]
fn dropping_a_worker_drops_its_demand() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut worker = io.worker(vec![reading_unit("unit", &log, 1)], false);
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut worker).poll_next(&mut cx).is_pending());
    drop(worker);
    assert_eq!(io.scheduler().live_scopes(), 0);
    assert_eq!(io.pump(), 0, "demand dropped before forming is never read");
    Ok(())
}

/// Waiting for M fetches costs the worker one delivery each, not a visit that re-lists the rest.
#[test]
fn a_waiting_item_is_not_revisited_per_delivery() -> VortexResult<()> {
    const FETCHES: u32 = 64;
    let log = Log::default();
    let io = RecordingIo::default();
    let batch: Vec<IoRequest> = (0..FETCHES)
        .map(|id| {
            io.canned_bytes(u64::from(id * 4), buffer![0u8; 4].into_byte_buffer());
            request(id, id * 4)
        })
        .collect();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![PlannerStep::Io(batch), PlannerStep::Done],
        &log,
    );
    io.run(root)?;
    assert_eq!(io.performed().len(), FETCHES as usize);
    let visits = log
        .events()
        .iter()
        .filter(|event| !event.starts_with("deliver"))
        .count();
    assert_eq!(visits, 2, "publish and the final compute");
    Ok(())
}

/// An ordered worker returns a waking child's subtree before an already discovered sibling's
/// batches, including the sibling's batches computed while the child waited.
#[test]
fn ordered_output_puts_a_waking_subtree_before_its_sibling() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let root = ScriptedPlanner::boxed(
        "root",
        vec![
            PlannerStep::Planner(
                scope(0..1),
                vec![
                    PlannerStep::Io(vec![request(0, 0)]),
                    one_batch_morsel(scope(0..1), 1),
                    PlannerStep::Done,
                ],
            ),
            PlannerStep::Morsel(
                scope(1..2),
                vec![
                    MorselStep::Compute(MorselOutput::Batch(array_of(2))),
                    MorselStep::Compute(MorselOutput::Batch(array_of(3))),
                    MorselStep::Compute(MorselOutput::Done),
                ],
            ),
            PlannerStep::Done,
        ],
        &log,
    );
    let mut worker = io.worker(vec![root], true);
    assert_eq!(lengths(&io.drain(&mut worker)?), vec![1, 2, 3]);
    Ok(())
}

/// A read that completes while a later unit keeps computing wakes the earlier unit within
/// [`IO_POLL_INTERVAL`] visits.
#[test]
fn polls_io_while_a_later_unit_keeps_computing() -> VortexResult<()> {
    let log = Log::default();
    let io = Arc::new(source());
    let pump = {
        let io = Arc::clone(&io);
        PlannerStep::Call(Box::new(move || {
            io.pump();
        }))
    };
    let mut script = vec![pump];
    script.extend((0..IO_POLL_INTERVAL * 2).map(|_| PlannerStep::Continue));
    script.push(one_batch_morsel(scope(0..1), 1));
    script.push(PlannerStep::Done);
    let mut worker = io.worker(
        vec![
            reading_unit("earlier", &log, 2),
            ScriptedPlanner::boxed("later", script, &log),
        ],
        false,
    );
    let first = io.next(&mut worker).transpose()?;
    assert_eq!(
        first.map(|batch| batch.len()),
        Some(2),
        "ready IO should wake the earlier unit before the later unit finishes"
    );
    let later_visits = log
        .events()
        .iter()
        .filter(|event| event.as_str() == "compute later")
        .count();
    assert!(
        later_visits > 0 && later_visits <= IO_POLL_INTERVAL + 1,
        "{later_visits}"
    );
    Ok(())
}

/// A unit that opens an object runs its child chain on that object, although its range names
/// none.
#[test]
fn an_opened_child_reads_the_opened_object() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let identity = ObjectIdentity::unique("opened");
    let opened = io.scheduler().register(ObjectSpec {
        identity: Arc::clone(&identity),
        open: None,
        concurrency: 1,
        coalesce: None,
        len: None,
    });
    let open: Box<dyn Planner> = Box::new(OpenPlanner::new(opened, reading_unit("child", &log, 3)));
    let range = WorkRange::new(None, Arc::new(ScriptedUnits::new(vec![open])), 0..1);
    let mut worker = Worker::new(
        Work::new(range, ExhaustedFlag::new()),
        io.scheduler(),
        RowLimit::new(None),
        false,
    );
    assert_eq!(lengths(&io.drain(&mut worker)?), vec![3]);
    assert_eq!(io.performed_on(), vec![Arc::clone(&identity.location)]);
    Ok(())
}

/// Units that each wait on a small read stop a worker claiming at [`MAX_LIVE_CLAIMS`], however
/// far its bytes are below its read-ahead.
#[test]
fn live_claims_bound_a_worker_whose_units_read_little() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let units = MAX_LIVE_CLAIMS * 3;
    let planners = (0..units)
        .map(|_| reading_unit("unit", &log, 1))
        .collect::<Vec<_>>();
    let work = Work::new(io.range(planners), ExhaustedFlag::new());
    let mut worker = Worker::new(
        Arc::clone(&work),
        io.scheduler(),
        RowLimit::new(None),
        false,
    );
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut worker).poll_next(&mut cx).is_pending());
    assert_eq!(work.progress().claimed, MAX_LIVE_CLAIMS);
    assert_eq!(lengths(&io.drain(&mut worker)?), vec![1; units]);
    Ok(())
}
