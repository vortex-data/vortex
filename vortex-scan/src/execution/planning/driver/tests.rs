// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::task::Waker;

use rstest::rstest;
use vortex_array::assert_arrays_eq;
use vortex_buffer::Alignment;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_io::request::ByteRead;
use vortex_io::request::IoRequest;

use super::*;
use crate::execution::planning::tests::scripted::Log;
use crate::execution::planning::tests::scripted::MorselStep;
use crate::execution::planning::tests::scripted::RecordingIo;
use crate::execution::planning::tests::scripted::ScriptedStep;
use crate::execution::planning::tests::scripted::StepAction;
use crate::execution::planning::tests::scripted::array_of;
use crate::execution::planning::tests::scripted::ctx;
use crate::execution::planning::tests::scripted::scope;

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

fn source() -> RecordingIo {
    let source = RecordingIo::default();
    source.canned_bytes(0, buffer![0u8, 1, 2, 3].into_byte_buffer());
    source.canned_bytes(4, buffer![4u8, 5, 6, 7].into_byte_buffer());
    source
}

fn lifo_source() -> RecordingIo {
    let source = RecordingIo::lifo();
    source.canned_bytes(0, buffer![0u8, 1, 2, 3].into_byte_buffer());
    source.canned_bytes(4, buffer![4u8, 5, 6, 7].into_byte_buffer());
    source
}

fn one_batch_morsel(scope: WorkScope, rows: u64) -> StepAction {
    StepAction::Morsel(
        scope,
        vec![
            MorselStep::Compute(MorselOutput::Batch(array_of(rows))),
            MorselStep::Compute(MorselOutput::Done),
        ],
    )
}

#[test]
fn root_done_produces_nothing() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedStep::boxed("root", vec![StepAction::Done], &log);
    let batches = source().run(root, 1_000)?;
    assert!(batches.is_empty());
    assert_eq!(log.events(), vec!["compute root"]);
    Ok(())
}

#[test]
fn one_morsel_one_batch() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedStep::boxed(
        "root",
        vec![one_batch_morsel(scope(10..20), 3), StepAction::Done],
        &log,
    );
    let batches = source().run(root, 1_000)?;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].scope, scope(10..20));
    assert_arrays_eq!(batches[0].array, array_of(3), &mut ctx());
    Ok(())
}

#[test]
fn two_morsels_emit_in_order() -> VortexResult<()> {
    let log = Log::default();
    let root = ScriptedStep::boxed(
        "root",
        vec![
            one_batch_morsel(scope(0..1), 1),
            one_batch_morsel(scope(1..3), 2),
            StepAction::Done,
        ],
        &log,
    );
    let batches = source().run(root, 1_000)?;
    let scopes: Vec<_> = batches.iter().map(|batch| batch.scope.clone()).collect();
    assert_eq!(scopes, vec![scope(0..1), scope(1..3)]);
    assert_arrays_eq!(batches[0].array, array_of(1), &mut ctx());
    assert_arrays_eq!(batches[1].array, array_of(2), &mut ctx());
    Ok(())
}

#[test]
fn dfs_finishes_child_subtree_before_parent_continues() -> VortexResult<()> {
    let log = Log::default();
    let child = StepAction::Step(
        scope(0..5),
        vec![one_batch_morsel(scope(0..5), 1), StepAction::Done],
    );
    let root = ScriptedStep::boxed(
        "parent",
        vec![
            child,
            StepAction::Continue,
            one_batch_morsel(scope(5..10), 2),
            StepAction::Done,
        ],
        &log,
    );
    let batches = source().run(root, 1_000)?;
    let scopes: Vec<_> = batches.iter().map(|batch| batch.scope.clone()).collect();
    assert_eq!(scopes, vec![scope(0..5), scope(5..10)]);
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
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::Io(vec![request(0, 4), request(1, 0)]),
            StepAction::Done,
        ],
        &log,
    );
    let batches = source.run(root, 1_000)?;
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

/// A fetch published while CPU work is left is performed once, and delivered when the step
/// gets round to waiting for it.
#[test]
fn fetch_published_ahead_is_delivered_when_awaited() -> VortexResult<()> {
    let log = Log::default();
    let source = source();
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::NeedsIO(vec![request(0, 0)]),
            StepAction::Continue,
            StepAction::Await(vec![IoRequestId(0)]),
            StepAction::Done,
        ],
        &log,
    );
    source.run(root, 1_000)?;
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
    let root = ScriptedStep::boxed(
        "root",
        vec![StepAction::Continue, StepAction::Continue, StepAction::Done],
        &log,
    );
    source().run(root, 1_000)?;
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
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::Io(vec![request(0, 0), request(1, 4)]),
            StepAction::Done,
        ],
        &log,
    );
    let err = source.run(root, 1_000).err().map(|e| e.to_string());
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
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::Io(vec![request(0, 0), request(1, 4)]),
            StepAction::Done,
        ],
        &log,
    );
    source.run(root, 1_000)?;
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
        StepAction::Step(
            scope(0..1),
            vec![StepAction::Io(vec![request(id, offset)]), StepAction::Done],
        )
    };
    let root = ScriptedStep::boxed(
        "root",
        vec![child(5, 0), child(6, 4), StepAction::Done],
        &log,
    );
    source.run(root, 1_000)?;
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
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::Morsel(
                scope(0..4),
                vec![
                    MorselStep::Compute(MorselOutput::Batch(array_of(1))),
                    MorselStep::Io(vec![request(0, 0)]),
                    MorselStep::Compute(MorselOutput::Batch(array_of(2))),
                    MorselStep::Compute(MorselOutput::Done),
                ],
            ),
            StepAction::Done,
        ],
        &log,
    );
    let batches = source().run(root, 1_000)?;
    assert_eq!(batches.len(), 2);
    assert_arrays_eq!(batches[0].array, array_of(1), &mut ctx());
    assert_arrays_eq!(batches[1].array, array_of(2), &mut ctx());
    Ok(())
}

#[rstest]
#[case::empty_batch(
    vec![StepAction::Morsel(scope(0..1), vec![MorselStep::Compute(MorselOutput::Batch(array_of(0)))])],
    "empty batch"
)]
#[case::empty_io(vec![StepAction::Io(vec![])], "empty batch")]
#[case::republished_fetch(
    vec![
        StepAction::NeedsIO(vec![request(0, 0)]),
        StepAction::NeedsIO(vec![request(0, 0)]),
    ],
    "published while it is outstanding"
)]
#[case::waiting_for_nothing(vec![StepAction::Wait], "waits with no outstanding fetch")]
#[case::still_waiting_after_the_last_delivery(
    vec![StepAction::Io(vec![request(0, 0)]), StepAction::Wait],
    "waits with no outstanding fetch"
)]
fn protocol_errors(#[case] mut steps: Vec<StepAction>, #[case] message: &str) -> VortexResult<()> {
    let log = Log::default();
    steps.push(StepAction::Done);
    let root = ScriptedStep::boxed("root", steps, &log);
    let err = source().run(root, 1_000).err().map(|e| e.to_string());
    assert!(
        err.as_deref().is_some_and(|m| m.contains(message)),
        "{err:?}"
    );
    Ok(())
}

#[test]
fn step_limit_is_enforced() -> VortexResult<()> {
    let log = Log::default();
    let mut steps: Vec<_> = (0..100).map(|_| StepAction::Continue).collect();
    steps.push(StepAction::Done);
    let root = ScriptedStep::boxed("root", steps, &log);
    let err = source().run(root, 10).err().map(|e| e.to_string());
    assert!(
        err.as_deref()
            .is_some_and(|m| m.contains("step limit of 10")),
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
    let root = ScriptedStep::boxed(
        "warm",
        vec![
            StepAction::NeedsIO(vec![optional]),
            one_batch_morsel(scope(0..1), 1),
            StepAction::Done,
        ],
        &log,
    );
    let batches = source.run(root, 1_000)?;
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
    let root = ScriptedStep::boxed(
        "root",
        vec![StepAction::Io(vec![optional])],
        &Log::default(),
    );
    let error = source.run(root, 1_000).err().map(|error| error.to_string());
    assert!(error.is_some_and(|error| error.contains("waits with no outstanding fetch")));
    assert!(source.performed().is_empty());
    Ok(())
}

#[test]
fn optional_registration_can_be_promoted_to_fetch() -> VortexResult<()> {
    let source = source();
    let mut optional = request(0, 0);
    optional.intent = IoIntent::Announce;
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::NeedsIO(vec![optional]),
            StepAction::Io(vec![request(0, 0)]),
            StepAction::Done,
        ],
        &Log::default(),
    );
    source.run(root, 1_000)?;
    assert_eq!(source.performed().len(), 1);
    Ok(())
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<Run>();
};

fn ready_root(name: &'static str, log: &Log, rows: Range<u64>) -> Box<dyn Step> {
    ScriptedStep::boxed(
        name,
        vec![one_batch_morsel(scope(rows), 1), StepAction::Done],
        log,
    )
}

fn reading_root(name: &'static str, log: &Log, rows: Range<u64>) -> Box<dyn Step> {
    ScriptedStep::boxed(
        name,
        vec![
            StepAction::Io(vec![request(0, 0)]),
            one_batch_morsel(scope(rows), 2),
            StepAction::Done,
        ],
        log,
    )
}

/// Drains `run` until it waits or idles, describing what it handed back.
fn drain(run: &mut Run) -> VortexResult<Vec<String>> {
    let mut events = Vec::new();
    loop {
        events.push(match run.advance()? {
            Progress::Batch(batch) => format!("batch {:?} {:?}", batch.root, batch.scope.rows),
            Progress::RootDone(root) => format!("done {root:?}"),
            Progress::Spawn(scope, _) => format!("spawn {:?}", scope.rows),
            Progress::Waiting => {
                events.push("waiting".to_string());
                return Ok(events);
            }
            Progress::Idle => {
                events.push("idle".to_string());
                return Ok(events);
            }
        });
    }
}

/// Roots run side by side: a root with ready work finishes while another waits for its read, and
/// each root's demand lives under a scope of its own, dropped when the root finishes.
#[test]
fn roots_finish_independently() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    let reading = run.admit(
        reading_root("reading", &log, 0..2),
        scope(0..2),
        io.object(),
    );
    let ready = run.admit(ready_root("ready", &log, 2..3), scope(2..3), io.object());
    assert_eq!((reading, ready), (RootId(0), RootId(1)));
    assert_eq!(run.live_roots(), 2);

    assert_eq!(
        drain(&mut run)?,
        vec!["batch RootId(1) 2..3", "done RootId(1)", "waiting"]
    );
    assert_eq!(run.live_roots(), 1);
    assert_eq!(io.scheduler().live_scopes(), 1);

    io.wait(&mut run)?;
    assert_eq!(
        drain(&mut run)?,
        vec!["batch RootId(0) 0..2", "done RootId(0)", "idle"]
    );
    assert_eq!(run.live_roots(), 0);
    assert_eq!(io.scheduler().live_scopes(), 0);
    Ok(())
}

#[test]
fn poll_completion_delivers_from_every_waiting_root() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    for index in 0..2u64 {
        let rows = index..index + 1;
        run.admit(
            reading_root("root", &log, rows.clone()),
            scope(rows),
            io.object(),
        );
    }
    assert_eq!(drain(&mut run)?, vec!["waiting"]);
    // Both roots fetch the same bytes, so one read answers both.
    assert_eq!(io.pump(), 1);
    let mut cx = Context::from_waker(Waker::noop());
    assert!(matches!(run.poll_completion(&mut cx), Poll::Ready(Ok(()))));
    let mut events = drain(&mut run)?;
    events.sort();
    assert_eq!(
        events,
        vec![
            "batch RootId(0) 0..1",
            "batch RootId(1) 1..2",
            "done RootId(0)",
            "done RootId(1)",
            "idle",
        ]
    );
    Ok(())
}

#[test]
fn cancel_drops_a_roots_work_and_its_demand() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    let cancelled = run.admit(
        reading_root("cancelled", &log, 0..2),
        scope(0..2),
        io.object(),
    );
    run.admit(reading_root("kept", &log, 2..4), scope(2..4), io.object());
    assert_eq!(drain(&mut run)?, vec!["waiting"]);

    run.cancel(cancelled);
    assert_eq!(run.live_roots(), 1);
    assert_eq!(io.scheduler().live_scopes(), 1);
    io.wait(&mut run)?;
    assert_eq!(
        drain(&mut run)?,
        vec!["batch RootId(1) 2..4", "done RootId(1)", "idle"]
    );
    assert!(!log.events().contains(&"deliver cancelled 0".to_string()));
    Ok(())
}

#[test]
fn dropping_a_run_drops_its_demand() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler());
    run.admit(reading_root("root", &log, 0..2), scope(0..2), io.object());
    assert_eq!(drain(&mut run)?, vec!["waiting"]);
    drop(run);
    assert_eq!(io.scheduler().live_scopes(), 0);
    assert_eq!(io.pump(), 0, "demand dropped before forming is never read");
    Ok(())
}

/// Waiting for M fetches costs the driver one delivery each, not a visit that re-lists the rest.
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
    let root = ScriptedStep::boxed("root", vec![StepAction::Io(batch), StepAction::Done], &log);
    // Publish and the final compute: the deliveries in between cost no visit.
    io.run(root, 2)?;
    assert_eq!(io.performed().len(), FETCHES as usize);
    Ok(())
}

#[test]
fn waking_subtree_precedes_an_already_discovered_sibling() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let root = ScriptedStep::boxed(
        "root",
        vec![
            StepAction::Step(
                scope(0..1),
                vec![
                    StepAction::Io(vec![request(0, 0)]),
                    one_batch_morsel(scope(0..1), 1),
                    StepAction::Done,
                ],
            ),
            StepAction::Morsel(
                scope(1..2),
                vec![
                    MorselStep::Compute(MorselOutput::Batch(array_of(1))),
                    MorselStep::Compute(MorselOutput::Batch(array_of(1))),
                    MorselStep::Compute(MorselOutput::Done),
                ],
            ),
            StepAction::Done,
        ],
        &log,
    );
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    run.admit(root, scope(0..2), io.object());
    let Progress::Batch(batch) = run.advance()? else {
        panic!("the later sibling should run while the first child waits");
    };
    assert_eq!(batch.scope, scope(1..2));

    io.wait(&mut run)?;
    // The waking child creates a grandchild after the sibling already exists. Its subtree
    // must still win, including over the sibling's continuation after its first batch.
    let Progress::Batch(batch) = run.advance()? else {
        panic!("the waking subtree should produce a batch first");
    };
    assert_eq!(batch.scope, scope(0..1));
    assert_eq!(
        drain(&mut run)?,
        vec!["batch RootId(0) 1..2", "done RootId(0)", "idle"]
    );
    Ok(())
}

#[test]
fn runnable_roots_follow_admission_order() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    for rows in [0..1, 1..2] {
        let root = ScriptedStep::boxed(
            "root",
            vec![
                StepAction::Continue,
                one_batch_morsel(scope(rows.clone()), 1),
                StepAction::Done,
            ],
            &log,
        );
        run.admit(root, scope(rows), io.object());
    }
    assert_eq!(
        drain(&mut run)?,
        vec![
            "batch RootId(0) 0..1",
            "done RootId(0)",
            "batch RootId(1) 1..2",
            "done RootId(1)",
            "idle",
        ]
    );
    Ok(())
}

#[test]
fn polls_io_while_a_later_branch_keeps_computing() -> VortexResult<()> {
    let log = Log::default();
    let io = source();
    let mut run = Run::new(io.scheduler()).with_step_limit(1_000);
    run.admit(
        reading_root("earlier", &log, 0..1),
        scope(0..1),
        io.object(),
    );
    assert_eq!(drain(&mut run)?, vec!["waiting"]);
    // The earlier root's read completes while the later root computes.
    io.pump();
    let mut script: Vec<_> = (0..IO_POLL_INTERVAL * 2)
        .map(|_| StepAction::Continue)
        .collect();
    script.push(one_batch_morsel(scope(1..2), 1));
    script.push(StepAction::Done);
    run.admit(
        ScriptedStep::boxed("later", script, &log),
        scope(1..2),
        io.object(),
    );
    let Progress::Batch(batch) = run.advance()? else {
        panic!("ready IO should wake the earlier root before the later root finishes");
    };
    assert_eq!(batch.root, RootId(0));
    let later_visits = log
        .events()
        .iter()
        .filter(|event| event.as_str() == "compute later")
        .count();
    assert!(later_visits > 0 && later_visits <= IO_POLL_INTERVAL);
    Ok(())
}
