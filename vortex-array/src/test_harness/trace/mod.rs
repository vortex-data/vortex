// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Snapshot-friendly tracing harness for the optimizer and executor.
//!
//! # What this records
//!
//! [`trace_op`] runs a closure with a thread-local recorder installed. While the recorder is
//! active, calls to the `trace_op!` macro inside the optimizer and executor push
//! structured events into the recorder. The recorder produces a [`TraceDisplay`] that renders
//! as a deterministic, hierarchical text trace suitable for `insta` snapshot assertions.
//!
//! Events cover:
//!
//! - **Optimization**: optimize/recursive-optimize entry, fixpoint loop iterations, applied
//!   reduce rules, applied parent-reduce rules.
//! - **Execution**: `execute_until` iterations, single-step entries, parent kernel attempts and
//!   matches, slot transitions, builder start/append/finish, and the eventual canonical output.
//!
//! Despite the name `trace_op`, the harness is *not* a generic logging facility: it is closely
//! coupled to the optimizer/executor state machines so that the resulting trace is stable enough
//! to commit as a snapshot.
//!
//! # When to use it
//!
//! Use [`trace_op`] to write a regression test that asserts on the sequence of optimizer
//! rewrites or executor steps an array goes through. Typical scenarios:
//!
//! - A reduce rule should fire exactly once on a specific input shape.
//! - A parent kernel should be tried in a specific order and the first match should win.
//! - The executor should walk into a slot, finish it, and pop back to the parent without
//!   building a canonical intermediate.
//! - A chunked array should drive the builder path rather than the stack path.
//!
//! Two resolutions are available:
//!
//! - [`TraceResolution::ExecutedOnly`] (default) — only events that actually fired (rule
//!   rewrites that matched, kernels that succeeded, execution steps that ran). Optimizer
//!   passes that produced no change are elided.
//! - [`TraceResolution::Attempts`] — also records declined rule attempts, kernels that did
//!   not match, and per-loop bookkeeping. Use this when ordering or fall-through matters.
//!
//! # Cost and scope
//!
//! - Capture is thread-local. Worker threads spawned inside `f` do not inherit the recorder.
//! - Nested captures return an error so that unrelated traces never merge.
//! - In release builds and CodSpeed benchmark builds, every `trace_op!` invocation is compiled
//!   away by the macro's `cfg` gating; this module is then unused. See
//!   `trace_op!` for the gating rules.
//!
//! # Example
//!
//! ```ignore
//! use vortex_array::test_harness::trace::trace_op;
//!
//! let traced = trace_op(|| filter_array.optimize_ctx(&session))?;
//! assert!(traced.output.is::<Primitive>());
//! insta::assert_snapshot!(traced.trace.to_string(), @r"
//! optimize root=vortex.filter(i32, len=4)
//!   reduce TrivialFilterRule: vortex.filter(i32, len=4) -> vortex.primitive(i32, len=4)
//!   done output=vortex.primitive(i32, len=4)
//! ");
//! ```

use std::cell::Cell;
use std::cell::RefCell;
use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ArrayRef;

/// Controls how much rule and kernel resolution detail is captured.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TraceResolution {
    /// Record only the operations that actually executed.
    #[default]
    ExecutedOnly,
    /// Also record rule and kernel attempts that matched but declined, or did not match.
    Attempts,
}

/// Options for [`trace_op_with`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TraceOptions {
    /// The amount of rule and kernel resolution detail to include.
    pub resolution: TraceResolution,
}

/// The result of a traced operation.
#[derive(Clone, Debug)]
pub struct Traced<T> {
    /// The value returned by the traced closure.
    pub output: T,
    /// A stable, snapshot-friendly rendering of optimizer and execution activity.
    pub trace: TraceDisplay,
}

/// A stable, snapshot-friendly trace.
#[derive(Clone, Debug, Default)]
pub struct TraceDisplay {
    options: TraceOptions,
    events: Vec<TraceEvent>,
}

impl Display for TraceDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hidden_events = self.hidden_events();
        let mut optimize_depth = 0usize;
        let mut wrote_event = false;

        for (idx, event) in self.events.iter().enumerate() {
            if hidden_events[idx] {
                continue;
            }

            if event.closes_before(self.options.resolution) {
                optimize_depth = optimize_depth.saturating_sub(1);
            }

            if event.is_hidden(self.options.resolution) {
                continue;
            }

            if wrote_event {
                writeln!(f)?;
            } else {
                wrote_event = true;
            }

            write_indent(
                f,
                optimize_depth + event.relative_indent(self.options.resolution, optimize_depth > 0),
            )?;
            event.fmt_line(f, self.options.resolution)?;

            if event.opens_after(self.options.resolution) {
                optimize_depth += 1;
            }
            if event.closes_after(self.options.resolution) {
                optimize_depth = optimize_depth.saturating_sub(1);
            }
        }
        Ok(())
    }
}

impl TraceDisplay {
    fn hidden_events(&self) -> Vec<bool> {
        let mut hidden = vec![false; self.events.len()];
        if self.options.resolution != TraceResolution::ExecutedOnly {
            return hidden;
        }

        let mut optimize_stack = Vec::new();
        for (idx, event) in self.events.iter().enumerate() {
            match event {
                TraceEvent::OptimizeStart { .. } => optimize_stack.push(idx),
                TraceEvent::OptimizeDone { changed, .. } => {
                    let Some(start) = optimize_stack.pop() else {
                        continue;
                    };
                    if !changed {
                        hidden[start..=idx].fill(true);
                    }
                }
                _ => {}
            }
        }
        hidden
    }
}

fn write_indent(f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
    for _ in 0..depth {
        f.write_str("  ")?;
    }
    Ok(())
}

/// Run `f` while capturing a trace of the optimizer and executor work it performs.
///
/// `f` typically invokes an operation that drives the executor or optimizer, such as
/// [`ArrayOptimizer::optimize_ctx`][crate::optimizer::ArrayOptimizer::optimize_ctx] or
/// [`ArrayRef::execute`][crate::ArrayRef::execute]. While `f` runs,
/// the optimizer and executor emit structured events via the `trace_op!`
/// macro into a thread-local recorder. When `f` returns, the recorder is finalized and
/// returned alongside the closure's output as a [`Traced<T>`].
///
/// The default resolution ([`TraceResolution::ExecutedOnly`]) records the rule rewrites,
/// parent kernels, execution steps, and builder activity that actually executed. Optimizer
/// passes that produced no change are hidden from the rendered trace. Use [`trace_op_with`]
/// with [`TraceResolution::Attempts`] when a test needs to assert on declined rule attempts,
/// kernels that did not match, or other fall-through detail.
///
/// # Examples
///
/// ```ignore
/// let traced = trace_op(|| filter_array.optimize_ctx(&session))?;
/// assert!(traced.output.is::<Primitive>());
/// insta::assert_snapshot!(traced.trace.to_string(), @r"
/// optimize root=vortex.filter(i32, len=4)
///   reduce TrivialFilterRule: vortex.filter(i32, len=4) -> vortex.primitive(i32, len=4)
///   done output=vortex.primitive(i32, len=4)
/// ");
/// ```
///
/// # Errors
///
/// Returns whatever error `f` produces. Returns an error if a recorder is already active on
/// the current thread — nested traces are not supported.
pub fn trace_op<T>(f: impl FnOnce() -> VortexResult<T>) -> VortexResult<Traced<T>> {
    trace_op_with(TraceOptions::default(), f)
}

/// Run `f` while capturing a trace using `options`.
///
/// See [`trace_op`] for the common case. Use this when you need to override the default
/// [`TraceResolution`] to capture declined rules and unmatched kernels.
///
/// Trace capture is thread-local and intentionally does not propagate to worker threads. Nested
/// trace captures return an error so tests do not accidentally merge unrelated traces.
pub fn trace_op_with<T>(
    options: TraceOptions,
    f: impl FnOnce() -> VortexResult<T>,
) -> VortexResult<Traced<T>> {
    let interest = TraceInterest::from(options.resolution);
    ACTIVE_TRACE.with(|active| {
        let mut active = active.borrow_mut();
        if active.is_some() {
            return Err(vortex_err!("trace_op captures cannot be nested"));
        }
        *active = Some(TraceRecorder::new(options));
        Ok(())
    })?;
    TRACE_INTEREST.with(|trace_interest| trace_interest.set(interest));
    ACTIVE_TRACE_COUNT.fetch_add(1, Ordering::Relaxed);
    if interest == TraceInterest::Attempts {
        ATTEMPTS_TRACE_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    let guard = ActiveTraceGuard { interest };
    let output = f();
    let recorder = ACTIVE_TRACE.with(|active| {
        active
            .borrow_mut()
            .take()
            .vortex_expect("trace recorder must be installed")
    });
    drop(guard);

    output.map(|output| Traced {
        output,
        trace: recorder.finish(),
    })
}

/// Returns true when the current thread has an active trace recorder.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn is_active() -> bool {
    if ACTIVE_TRACE_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    TRACE_INTEREST.with(|interest| interest.get().is_active())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn attempts_enabled() -> bool {
    if ATTEMPTS_TRACE_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    TRACE_INTEREST.with(|interest| interest.get() == TraceInterest::Attempts)
}

#[derive(Clone, Copy, Debug)]
enum TraceSource {
    Session(usize),
}

impl Display for TraceSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TraceSource::Session(idx) => write!(f, "session[{idx}]"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum AttemptOutcome {
    Declined,
}

impl Display for AttemptOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AttemptOutcome::Declined => f.write_str("declined"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum TraceInterest {
    #[default]
    Off,
    ExecutedOnly,
    Attempts,
}

impl TraceInterest {
    #[inline]
    fn is_active(self) -> bool {
        self != Self::Off
    }
}

impl From<TraceResolution> for TraceInterest {
    fn from(resolution: TraceResolution) -> Self {
        match resolution {
            TraceResolution::ExecutedOnly => Self::ExecutedOnly,
            TraceResolution::Attempts => Self::Attempts,
        }
    }
}

/// Snapshot-friendly summary of an [`ArrayRef`]: the encoding, dtype, and length in the
/// canonical [`Display`] format (`vortex.primitive(i32, len=4)`).
///
/// Renders the array when the event is recorded rather than holding a clone of it, so tracing
/// does not keep arrays alive and change what it observes: an array the executor would own
/// uniquely, and could take apart or decode in place, stays uniquely owned while traced.
#[derive(Clone, Debug)]
pub(crate) struct ArraySummary(String);

impl ArraySummary {
    pub(crate) fn new(array: &ArrayRef) -> Self {
        Self(array.to_string())
    }
}

impl Display for ArraySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) fn record_optimize_start(root: &ArrayRef) {
    record(TraceEvent::OptimizeStart {
        root: ArraySummary::new(root),
    });
}

pub(crate) fn record_optimize_loop_start(array: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::OptimizeLoopStart {
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_optimize_loop_end() {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::OptimizeLoopEnd);
}

pub(crate) fn record_optimize_reduce_none(array: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::PhaseNone {
        indent: 0,
        phase: "reduce",
        subject: "array",
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_optimize_parent_reduce_none(array: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::PhaseNone {
        indent: 0,
        phase: "reduce_parent",
        subject: "array",
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_optimize_done(output: &ArrayRef, changed: bool) {
    record(TraceEvent::OptimizeDone {
        output: ArraySummary::new(output),
        changed,
    });
}

pub(crate) fn record_reduce_applied(array: &ArrayRef, rule: &dyn Debug, output: &ArrayRef) {
    record(TraceEvent::ReduceApplied {
        array: ArraySummary::new(array),
        rule: compact_label(rule),
        output: ArraySummary::new(output),
    });
}

pub(crate) fn record_reduce_declined(array: &ArrayRef, rule: &dyn Debug) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::ReduceAttempt {
        array: ArraySummary::new(array),
        rule: compact_label(rule),
        outcome: AttemptOutcome::Declined,
    });
}

pub(crate) fn record_session_parent_reduce_applied(
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    plugin_idx: usize,
    kernel: &dyn Debug,
    output: &ArrayRef,
) {
    record_parent_reduce_applied(
        parent,
        child,
        slot_idx,
        TraceSource::Session(plugin_idx),
        compact_label(kernel),
        output,
    );
}

pub(crate) fn record_session_parent_reduce_declined(
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    plugin_idx: usize,
    kernel: &dyn Debug,
) {
    record_parent_reduce_attempt(
        parent,
        child,
        slot_idx,
        TraceSource::Session(plugin_idx),
        compact_label(kernel),
        AttemptOutcome::Declined,
    );
}

fn record_parent_reduce_attempt(
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    source: TraceSource,
    rule: impl Into<String>,
    outcome: AttemptOutcome,
) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::ParentReduceAttempt {
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
        slot_idx,
        source,
        rule: rule.into(),
        outcome,
    });
}

fn record_parent_reduce_applied(
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    source: TraceSource,
    rule: impl Into<String>,
    output: &ArrayRef,
) {
    record(TraceEvent::ParentReduceApplied {
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
        slot_idx,
        source,
        rule: rule.into(),
        output: ArraySummary::new(output),
    });
}

pub(crate) fn record_execute_until_start<M>(root: &ArrayRef) {
    record(TraceEvent::ExecuteUntilStart {
        target: short_type_name::<M>(),
        root: ArraySummary::new(root),
    });
}

pub(crate) fn record_execute_until_iteration(
    iteration: usize,
    current: &ArrayRef,
    stack_parent: Option<(&ArrayRef, usize)>,
    builder_active: bool,
) {
    record(TraceEvent::ExecuteUntilIteration {
        iteration,
        current: ArraySummary::new(current),
        stack_parent: stack_parent.map(|(array, slot_idx)| (ArraySummary::new(array), slot_idx)),
        builder_active,
    });
}

pub(crate) fn record_execute_until_done_check(target: bool, canonical: bool) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::ExecuteUntilDoneCheck { target, canonical });
}

pub(crate) fn record_execute_until_return(output: &ArrayRef) {
    record(TraceEvent::ExecuteUntilReturn {
        output: ArraySummary::new(output),
    });
}

pub(crate) fn record_execute_until_pop_frame(slot_idx: usize, output: &ArrayRef) {
    record(TraceEvent::ExecuteUntilPopFrame {
        slot_idx,
        output: ArraySummary::new(output),
    });
}

pub(crate) fn record_session_execute_parent_applied(
    phase: &'static str,
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    plugin_idx: usize,
    output: &ArrayRef,
) {
    record_execute_parent_applied(
        phase,
        parent,
        child,
        slot_idx,
        TraceSource::Session(plugin_idx),
        "execute_parent_fn",
        output,
    );
}

pub(crate) fn record_session_execute_parent_declined(
    phase: &'static str,
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    plugin_idx: usize,
) {
    record_execute_parent_attempt(
        phase,
        parent,
        child,
        slot_idx,
        TraceSource::Session(plugin_idx),
        "execute_parent_fn",
        AttemptOutcome::Declined,
    );
}

fn record_execute_parent_attempt(
    phase: &'static str,
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    source: TraceSource,
    kernel: impl Into<String>,
    outcome: AttemptOutcome,
) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::ExecuteParentAttempt {
        phase,
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
        slot_idx,
        source,
        kernel: kernel.into(),
        outcome,
    });
}

fn record_execute_parent_applied(
    phase: &'static str,
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    source: TraceSource,
    kernel: impl Into<String>,
    output: &ArrayRef,
) {
    record(TraceEvent::ExecuteParentApplied {
        phase,
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
        slot_idx,
        source,
        kernel: kernel.into(),
        output: ArraySummary::new(output),
    });
}

pub(crate) fn record_execute_parent_none(phase: &'static str, current: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::PhaseNone {
        indent: 2,
        phase,
        subject: "current",
        array: ArraySummary::new(current),
    });
}

pub(crate) fn record_execute_optimized(input: &ArrayRef, output: &ArrayRef) {
    let changed = !ArrayRef::ptr_eq(input, output);
    if !changed && !attempts_enabled() {
        return;
    }
    record(TraceEvent::ExecuteOptimized {
        input: ArraySummary::new(input),
        output: ArraySummary::new(output),
        changed,
    });
}

pub(crate) fn record_execute_encoding(array: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::ExecuteEncoding {
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_execute_slot(
    slot_idx: usize,
    parent: &ArrayRef,
    child: &ArrayRef,
    spine: bool,
) {
    record(TraceEvent::SlotTransition {
        step: if spine { "ExecuteSpine" } else { "ExecuteSlot" },
        slot_idx,
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
    });
}

/// A shared slot child that this execution already executed, reused instead of executing it again.
pub(crate) fn record_execute_slot_cached(slot_idx: usize, parent: &ArrayRef, cached: &ArrayRef) {
    record(TraceEvent::SlotTransition {
        step: "ExecuteSlotCached",
        slot_idx,
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(cached),
    });
}

pub(crate) fn record_fuse_start(array: &ArrayRef) {
    record(TraceEvent::FuseStart {
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_fuse_extend(parent: &ArrayRef, ops: usize, absorbed: bool) {
    record(TraceEvent::FuseExtend {
        parent: ArraySummary::new(parent),
        ops,
        absorbed,
    });
}

/// Record that a block program ran `ops` ops over `len` rows.
pub(crate) fn record_block_drive(ops: usize, len: usize) {
    record(TraceEvent::BlockDrive { ops, len });
}

/// Record that a block program ran with a filter as its last stage, keeping `selected` rows.
/// `into` names where the kept rows go: a new `buffer`, or a `builder`'s own values.
pub(crate) fn record_block_drive_filtered(
    ops: usize,
    len: usize,
    selected: usize,
    into: &'static str,
) {
    record(TraceEvent::BlockDriveFiltered {
        ops,
        len,
        selected,
        into,
    });
}

/// Record how a block program ran one op, for its first block only: every later block runs the
/// same way.
pub(crate) fn record_block_op(
    op_idx: usize,
    shape: &'static str,
    from: &'static str,
    to: &'static str,
    input: crate::block::BlockType,
    output: crate::block::BlockType,
) {
    record(TraceEvent::BlockOp {
        op_idx,
        shape,
        from,
        to,
        input,
        output,
    });
}

pub(crate) fn record_builder_start(array: &ArrayRef) {
    record(TraceEvent::BuilderEvent {
        action: "start",
        subject: "array",
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_append_child(slot_idx: usize, parent: &ArrayRef, child: &ArrayRef) {
    record(TraceEvent::SlotTransition {
        step: "AppendChild",
        slot_idx,
        parent: ArraySummary::new(parent),
        child: ArraySummary::new(child),
    });
}

pub(crate) fn record_builder_append(child: &ArrayRef) {
    record(TraceEvent::BuilderEvent {
        action: "append",
        subject: "child",
        array: ArraySummary::new(child),
    });
}

pub(crate) fn record_execute_done(array: &ArrayRef) {
    record(TraceEvent::ExecuteDone {
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_builder_finish(output: &ArrayRef) {
    record(TraceEvent::BuilderEvent {
        action: "finish",
        subject: "output",
        array: ArraySummary::new(output),
    });
}

pub(crate) fn record_single_step_start(array: &ArrayRef) {
    record(TraceEvent::SingleStepStart {
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_single_step_phase_none(phase: &'static str, array: &ArrayRef) {
    if !attempts_enabled() {
        return;
    }
    record(TraceEvent::PhaseNone {
        indent: 1,
        phase,
        subject: "array",
        array: ArraySummary::new(array),
    });
}

pub(crate) fn record_single_step_applied(phase: &'static str, input: &ArrayRef, output: &ArrayRef) {
    record(TraceEvent::SingleStepApplied {
        phase,
        input: ArraySummary::new(input),
        output: ArraySummary::new(output),
    });
}

fn record(event: TraceEvent) {
    ACTIVE_TRACE.with(|active| {
        if let Some(recorder) = active.borrow_mut().as_mut() {
            recorder.events.push(event);
        }
    });
}

fn compact_label(value: &dyn Debug) -> String {
    let label = format!("{value:?}");
    if let Some(label) = adapter_field(&label, "rule") {
        return label.to_string();
    }
    if let Some(label) = adapter_field(&label, "kernel") {
        return label.to_string();
    }
    label
}

fn adapter_field<'a>(label: &'a str, field: &str) -> Option<&'a str> {
    let marker = format!("{field}: ");
    let start = label.find(&marker)? + marker.len();
    let rest = &label[start..];
    let end = rest.rfind(" }")?;
    Some(&rest[..end])
}

fn short_type_name<T>() -> String {
    std::any::type_name::<T>()
        .rsplit("::")
        .next()
        .vortex_expect("type names are never empty")
        .to_string()
}

thread_local! {
    static TRACE_INTEREST: Cell<TraceInterest> = const { Cell::new(TraceInterest::Off) };
    static ACTIVE_TRACE: RefCell<Option<TraceRecorder>> = const { RefCell::new(None) };
}

static ACTIVE_TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);
static ATTEMPTS_TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);

struct ActiveTraceGuard {
    interest: TraceInterest,
}

impl Drop for ActiveTraceGuard {
    fn drop(&mut self) {
        if self.interest == TraceInterest::Attempts {
            ATTEMPTS_TRACE_COUNT.fetch_sub(1, Ordering::Relaxed);
        }
        ACTIVE_TRACE_COUNT.fetch_sub(1, Ordering::Relaxed);
        TRACE_INTEREST.with(|interest| interest.set(TraceInterest::Off));
        ACTIVE_TRACE.with(|active| {
            active.borrow_mut().take();
        });
    }
}

#[derive(Debug)]
struct TraceRecorder {
    options: TraceOptions,
    events: Vec<TraceEvent>,
}

impl TraceRecorder {
    fn new(options: TraceOptions) -> Self {
        Self {
            options,
            events: Vec::new(),
        }
    }

    fn finish(self) -> TraceDisplay {
        TraceDisplay {
            options: self.options,
            events: self.events,
        }
    }
}

#[derive(Clone, Debug)]
enum TraceEvent {
    OptimizeStart {
        root: ArraySummary,
    },
    OptimizeLoopStart {
        array: ArraySummary,
    },
    OptimizeLoopEnd,
    OptimizeDone {
        output: ArraySummary,
        changed: bool,
    },
    ReduceAttempt {
        array: ArraySummary,
        rule: String,
        outcome: AttemptOutcome,
    },
    ReduceApplied {
        array: ArraySummary,
        rule: String,
        output: ArraySummary,
    },
    ParentReduceAttempt {
        parent: ArraySummary,
        child: ArraySummary,
        slot_idx: usize,
        source: TraceSource,
        rule: String,
        outcome: AttemptOutcome,
    },
    ParentReduceApplied {
        parent: ArraySummary,
        child: ArraySummary,
        slot_idx: usize,
        source: TraceSource,
        rule: String,
        output: ArraySummary,
    },
    ExecuteUntilStart {
        target: String,
        root: ArraySummary,
    },
    ExecuteUntilIteration {
        iteration: usize,
        current: ArraySummary,
        stack_parent: Option<(ArraySummary, usize)>,
        builder_active: bool,
    },
    ExecuteUntilDoneCheck {
        target: bool,
        canonical: bool,
    },
    ExecuteUntilReturn {
        output: ArraySummary,
    },
    ExecuteUntilPopFrame {
        slot_idx: usize,
        output: ArraySummary,
    },
    ExecuteParentAttempt {
        phase: &'static str,
        parent: ArraySummary,
        child: ArraySummary,
        slot_idx: usize,
        source: TraceSource,
        kernel: String,
        outcome: AttemptOutcome,
    },
    ExecuteParentApplied {
        phase: &'static str,
        parent: ArraySummary,
        child: ArraySummary,
        slot_idx: usize,
        source: TraceSource,
        kernel: String,
        output: ArraySummary,
    },
    PhaseNone {
        indent: usize,
        phase: &'static str,
        subject: &'static str,
        array: ArraySummary,
    },
    ExecuteOptimized {
        input: ArraySummary,
        output: ArraySummary,
        changed: bool,
    },
    ExecuteEncoding {
        array: ArraySummary,
    },
    SlotTransition {
        step: &'static str,
        slot_idx: usize,
        parent: ArraySummary,
        child: ArraySummary,
    },
    BuilderEvent {
        action: &'static str,
        subject: &'static str,
        array: ArraySummary,
    },
    FuseStart {
        array: ArraySummary,
    },
    FuseExtend {
        absorbed: bool,
        parent: ArraySummary,
        ops: usize,
    },
    BlockDrive {
        ops: usize,
        len: usize,
    },
    BlockDriveFiltered {
        ops: usize,
        len: usize,
        selected: usize,
        into: &'static str,
    },
    BlockOp {
        op_idx: usize,
        shape: &'static str,
        from: &'static str,
        to: &'static str,
        input: crate::block::BlockType,
        output: crate::block::BlockType,
    },
    ExecuteDone {
        array: ArraySummary,
    },
    SingleStepStart {
        array: ArraySummary,
    },
    SingleStepApplied {
        phase: &'static str,
        input: ArraySummary,
        output: ArraySummary,
    },
}

impl TraceEvent {
    fn is_hidden(&self, resolution: TraceResolution) -> bool {
        match resolution {
            TraceResolution::Attempts => matches!(self, TraceEvent::OptimizeLoopEnd),
            TraceResolution::ExecutedOnly => matches!(
                self,
                TraceEvent::OptimizeLoopStart { .. }
                    | TraceEvent::OptimizeLoopEnd
                    | TraceEvent::PhaseNone { .. }
                    | TraceEvent::ExecuteUntilDoneCheck { .. }
                    | TraceEvent::ExecuteEncoding { .. }
                    | TraceEvent::ExecuteOptimized { changed: false, .. }
                    | TraceEvent::ExecuteParentAttempt { .. }
                    | TraceEvent::ReduceAttempt { .. }
                    | TraceEvent::ParentReduceAttempt { .. }
            ),
        }
    }

    fn opens_after(&self, resolution: TraceResolution) -> bool {
        match resolution {
            TraceResolution::Attempts => matches!(
                self,
                TraceEvent::OptimizeStart { .. } | TraceEvent::OptimizeLoopStart { .. }
            ),
            TraceResolution::ExecutedOnly => matches!(self, TraceEvent::OptimizeStart { .. }),
        }
    }

    fn closes_before(&self, resolution: TraceResolution) -> bool {
        match resolution {
            TraceResolution::Attempts => matches!(self, TraceEvent::OptimizeLoopEnd),
            TraceResolution::ExecutedOnly => false,
        }
    }

    fn closes_after(&self, _resolution: TraceResolution) -> bool {
        matches!(self, TraceEvent::OptimizeDone { .. })
    }

    fn relative_indent(&self, _resolution: TraceResolution, in_optimize_scope: bool) -> usize {
        match self {
            TraceEvent::OptimizeStart { .. }
            | TraceEvent::OptimizeLoopStart { .. }
            | TraceEvent::OptimizeDone { .. } => 0,
            TraceEvent::ReduceAttempt { .. }
            | TraceEvent::ReduceApplied { .. }
            | TraceEvent::ParentReduceAttempt { .. }
            | TraceEvent::ParentReduceApplied { .. }
                if in_optimize_scope =>
            {
                0
            }
            TraceEvent::PhaseNone { indent, .. } => *indent,
            TraceEvent::ReduceAttempt { .. }
            | TraceEvent::ReduceApplied { .. }
            | TraceEvent::ParentReduceAttempt { .. }
            | TraceEvent::ParentReduceApplied { .. }
            | TraceEvent::ExecuteUntilDoneCheck { .. }
            | TraceEvent::ExecuteUntilPopFrame { .. }
            | TraceEvent::ExecuteParentAttempt { .. }
            | TraceEvent::ExecuteParentApplied { .. }
            | TraceEvent::ExecuteOptimized { .. }
            | TraceEvent::ExecuteEncoding { .. }
            | TraceEvent::SlotTransition { .. }
            | TraceEvent::BuilderEvent { .. }
            | TraceEvent::FuseStart { .. }
            | TraceEvent::FuseExtend { .. }
            | TraceEvent::BlockDrive { .. }
            | TraceEvent::BlockDriveFiltered { .. }
            | TraceEvent::ExecuteDone { .. } => 2,
            TraceEvent::BlockOp { .. } => 3,
            TraceEvent::ExecuteUntilIteration { .. }
            | TraceEvent::ExecuteUntilReturn { .. }
            | TraceEvent::SingleStepApplied { .. } => 1,
            TraceEvent::OptimizeLoopEnd
            | TraceEvent::ExecuteUntilStart { .. }
            | TraceEvent::SingleStepStart { .. } => 0,
        }
    }

    fn fmt_line(&self, f: &mut fmt::Formatter<'_>, resolution: TraceResolution) -> fmt::Result {
        match self {
            TraceEvent::OptimizeStart { root } => {
                write!(f, "optimize root={root}")
            }
            TraceEvent::OptimizeLoopStart { array } => {
                write!(f, "loop input={array}")
            }
            TraceEvent::OptimizeLoopEnd => Ok(()),
            TraceEvent::OptimizeDone { output, changed } => match resolution {
                TraceResolution::Attempts => write!(f, "done output={output} changed={changed}"),
                TraceResolution::ExecutedOnly => write!(f, "done output={output}"),
            },
            TraceEvent::ReduceAttempt {
                array,
                rule,
                outcome,
            } => write!(
                f,
                "reduce attempt array={array} source=static rule={rule} outcome={outcome}"
            ),
            TraceEvent::ReduceApplied {
                array,
                rule,
                output,
            } => match resolution {
                TraceResolution::Attempts => write!(
                    f,
                    "reduce applied array={array} source=static rule={rule} output={output}"
                ),
                TraceResolution::ExecutedOnly => {
                    write!(f, "reduce {rule}: {array} -> {output}")
                }
            },
            TraceEvent::ParentReduceAttempt {
                parent,
                child,
                slot_idx,
                source,
                rule,
                outcome,
            } => write!(
                f,
                "reduce_parent attempt slot={slot_idx} parent={parent} child={child} source={source} rule={rule} outcome={outcome}"
            ),
            TraceEvent::ParentReduceApplied {
                parent,
                child,
                slot_idx,
                source,
                rule,
                output,
            } => match resolution {
                TraceResolution::Attempts => write!(
                    f,
                    "reduce_parent applied slot={slot_idx} parent={parent} child={child} source={source} rule={rule} output={output}"
                ),
                TraceResolution::ExecutedOnly => write!(
                    f,
                    "reduce_parent {source}:{rule} slot={slot_idx} parent={parent} child={child} -> {output}"
                ),
            },
            TraceEvent::ExecuteUntilStart { target, root } => {
                write!(f, "execute_until target={target} root={root}")
            }
            TraceEvent::ExecuteUntilIteration {
                iteration,
                current,
                stack_parent,
                builder_active,
            } => {
                write!(f, "iter {iteration} current={current}")?;
                if let Some((parent, slot_idx)) = stack_parent {
                    write!(f, " stack_parent={parent} slot={slot_idx}")?;
                }
                write!(f, " builder_active={builder_active}")
            }
            TraceEvent::ExecuteUntilDoneCheck { target, canonical } => {
                write!(f, "done_check target={target} canonical={canonical}")
            }
            TraceEvent::ExecuteUntilReturn { output } => {
                write!(f, "return output={output}")
            }
            TraceEvent::ExecuteUntilPopFrame { slot_idx, output } => {
                write!(f, "pop_frame slot={slot_idx} output={output}")
            }
            TraceEvent::ExecuteParentAttempt {
                phase,
                parent,
                child,
                slot_idx,
                source,
                kernel,
                outcome,
            } => write!(
                f,
                "{phase} attempt slot={slot_idx} parent={parent} child={child} source={source} kernel={kernel} outcome={outcome}"
            ),
            TraceEvent::ExecuteParentApplied {
                phase,
                parent,
                child,
                slot_idx,
                source,
                kernel,
                output,
            } => match resolution {
                TraceResolution::Attempts => write!(
                    f,
                    "{phase} applied slot={slot_idx} parent={parent} child={child} source={source} kernel={kernel} output={output}"
                ),
                TraceResolution::ExecutedOnly => write!(
                    f,
                    "{phase} {source}:{kernel} slot={slot_idx} parent={parent} child={child} -> {output}"
                ),
            },
            TraceEvent::PhaseNone {
                phase,
                subject,
                array,
                ..
            } => {
                write!(f, "{phase} none {subject}={array}")
            }
            TraceEvent::ExecuteOptimized {
                input,
                output,
                changed,
            } => match resolution {
                TraceResolution::Attempts => write!(
                    f,
                    "optimize input={input} output={output} changed={changed}"
                ),
                TraceResolution::ExecutedOnly => write!(f, "optimize {input} -> {output}"),
            },
            TraceEvent::ExecuteEncoding { array } => {
                write!(f, "execute encoding={array}")
            }
            TraceEvent::SlotTransition {
                step,
                slot_idx,
                parent,
                child,
            } => write!(f, "{step} slot={slot_idx} parent={parent} child={child}"),
            TraceEvent::ExecuteDone { array } => {
                write!(f, "Done array={array}")
            }
            TraceEvent::FuseStart { array } => write!(f, "fuse start array={array}"),
            TraceEvent::FuseExtend {
                parent,
                ops,
                absorbed,
            } => {
                let action = if *absorbed { "absorb" } else { "extend" };
                write!(f, "fuse {action} parent={parent} ops={ops}")
            }
            TraceEvent::BuilderEvent {
                action,
                subject,
                array,
            } => {
                write!(f, "builder {action} {subject}={array}")
            }
            TraceEvent::BlockDrive { ops, len } => write!(f, "drive ops={ops} len={len}"),
            TraceEvent::BlockDriveFiltered {
                ops,
                len,
                selected,
                into,
            } => write!(
                f,
                "drive filtered ops={ops} len={len} selected={selected} into={into}"
            ),
            TraceEvent::BlockOp {
                op_idx,
                shape,
                from,
                to,
                input,
                output,
            } => write!(
                f,
                "block_op {op_idx} {shape} {input}->{output} {from} -> {to}"
            ),
            TraceEvent::SingleStepStart { array } => {
                write!(f, "execute_step input={array}")
            }
            TraceEvent::SingleStepApplied {
                phase,
                input,
                output,
            } => match resolution {
                TraceResolution::Attempts => {
                    write!(f, "{phase} applied input={input} output={output}")
                }
                TraceResolution::ExecutedOnly => write!(f, "{phase} {input} -> {output}"),
            },
        }
    }
}

#[cfg(test)]
mod tests;
