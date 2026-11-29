// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Iterative array execution.
//!
//! The single-step [`Executable`] implementation for [`ArrayRef`] tries `reduce`,
//! `reduce_parent`, `execute_parent`, then `execute` once. The matcher-driven
//! [`ArrayRef::execute_until`] loop interprets [`ExecutionStep::ExecuteSlot`],
//! [`ExecutionStep::AppendChild`], and [`ExecutionStep::Done`] using an explicit stack plus an
//! optional builder, so encodings can advance without recursive descent.
//!
//! See <https://docs.vortex.dev/developer-guide/internals/execution> for the full execution
//! narrative, diagrams, and walkthroughs.

use std::any::Any;
use std::any::TypeId;
use std::fmt;
use std::fmt::Display;
use std::sync::Arc;
use std::sync::OnceLock;
#[cfg(debug_assertions)]
use std::sync::atomic::AtomicUsize;
#[cfg(debug_assertions)]
use std::sync::atomic::Ordering;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;

use crate::AnyCanonical;
use crate::ArrayRef;
use crate::IntoArray;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::aggregate_fn::session::AggregateKernels;
use crate::array::ArrayId;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::block::BlockOp;
use crate::block::FusedChain;
use crate::block::MAX_UNFUSED_LEN;
use crate::block::fusable_ptype;
use crate::builders::ArrayBuilder;
use crate::builders::builder_with_capacity_in;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::memory::BufferAllocatorRef;
use crate::memory::MemorySessionExt;
use crate::optimizer::Optimizer;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::ParentExecutionKernels;
use crate::optimizer::kernels::ParentReduceKernels;
use crate::optimizer::kernels::execute_parent_key;
use crate::optimizer::kernels::execute_parent_marker_key;
use crate::optimizer::optimize_with_kernels;
use crate::stats::ArrayStats;
use crate::trace_op;

/// Configuration for array and aggregate execution, stored in a [`VortexSession`].
///
/// Set this with [`VortexSession::with_some`]. Execution reads the current configuration at the
/// start of each iterative loop.
#[derive(Clone, Debug)]
pub struct ExecutionConfig {
    /// Maximum iterations in each iterative execution loop before falling back or returning an
    /// error. Defaults to `2^22` to guard against execution that does not converge.
    pub max_iterations: usize,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1 << 22,
        }
    }
}

impl SessionVar for ExecutionConfig {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Marker trait for types that an [`ArrayRef`] can be executed into.
///
/// Implementors must provide an implementation of `execute` that takes
/// an [`ArrayRef`] and an [`ExecutionCtx`], and produces an instance of the
/// implementor type.
///
/// Users should use the `Array::execute` or `Array::execute_as` methods
pub trait Executable: Sized {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self>;
}

#[expect(clippy::same_name_method)]
impl ArrayRef {
    /// Execute this array to produce an instance of `E`.
    ///
    /// See the [`Executable`] implementation for details on how this execution is performed.
    pub fn execute<E: Executable>(self, ctx: &mut ExecutionCtx) -> VortexResult<E> {
        E::execute(self, ctx)
    }

    /// Execute this array, labeling the execution step with a name for tracing.
    pub fn execute_as<E: Executable>(
        self,
        _name: &'static str,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<E> {
        E::execute(self, ctx)
    }

    /// Iteratively execute this array until the [`Matcher`] matches, using an explicit work
    /// stack plus an optional builder for `AppendChild`.
    ///
    /// Note: the returned array may not match `M`. If execution converges to a canonical form
    /// that does not match `M`, the canonical array is returned since no further execution
    /// progress is possible.
    ///
    /// For safety, this errors once execution reaches a configurable maximum number of
    /// iterations (default `2^22`, configured through [`ExecutionConfig`]).
    ///
    /// # Loop state
    ///
    /// - `current_array: ArrayRef` -- the array currently in focus.
    /// - `current_builder: Option<Box<dyn ArrayBuilder>>` -- active only for builder-mode
    ///   execution. `AppendChild` appends detached children here. `Done` finishes the builder
    ///   and turns it back into the next `current_array`.
    /// - `stack: Vec<StackFrame>` -- suspended parents from `ExecuteSlot`, including the
    ///   detached slot index, its [`DonePredicate`], and the parent builder that was active
    ///   before focus moved into the child.
    ///
    /// Example after `ExecuteSlot(1, pred)` has focused slot 1 of a parent:
    ///
    /// ```text
    ///   stack[top].parent_array:
    ///     RunEnd                          <-- suspended parent
    ///     +-- slot 0: ends
    ///     +-- slot 1: _  (detached)
    ///
    ///   current_array:
    ///     DictEncoding                    <-- focused child
    ///     +-- slot 0: codes
    ///     +-- slot 1: dictionary
    ///
    ///   current_builder:
    ///     None
    /// ```
    ///
    /// Each loop iteration works like this:
    ///
    /// ```text
    /// loop:
    ///   Step 1: done(current_array)?
    ///     - root activation   -> return current_array
    ///     - ExecuteSlot frame -> pop, reattach child, resume parent
    ///
    ///   Step 1b: if current_array was rewritten under stack.top and no builder is active:
    ///               reattach it, try its parent-reduce rules against the parent
    ///     - rewritten -> pop, the result replaces the parent
    ///     - none      -> detach it again
    ///
    ///   Step 2: current_builder active?
    ///     - yes -> skip Step 2a / 2b
    ///     - no  -> try parent kernels
    ///
    ///   Step 2a: if stack.top exists and neither activation has an active builder:
    ///               if kernels exist for (stack.top.parent_array, current_array):
    ///                 reattach child into parent
    ///                 kernels[(parent.encoding_id(), child.encoding_id())]
    ///                   .try_execute_parent(child, parent, stack.top.slot_idx)
    ///                 - rewritten -> pop, the result replaces the parent
    ///                 - none      -> detach child again
    ///
    ///   Step 2b: if current_array's encoding has any registered kernel,
    ///            for child in current_array.children():
    ///               parent = current_array
    ///               kernels[(parent.encoding_id(), child.encoding_id())]
    ///                 .try_execute_parent(child, parent, child.slot_idx)
    ///
    ///   Step 3: match current_array.execute()
    ///     ExecuteSlot(i, pred) -> push parent on stack, focus child `i`
    ///     AppendChild(i)       -> detach child `i`, append it into current_builder,
    ///                             keep parent as current_array
    ///     Done                 -> finish current_builder if present, else use returned array
    /// ```
    ///
    /// Step 2b first checks whether `current_array`'s encoding owns any execute-parent kernel at
    /// all (a marker entry in the same kernel snapshot), so a pure compression encoding does not
    /// probe the registry once for each of its children. Step 2a probes only one pair, so a
    /// marker check there cannot remove a probe.
    ///
    /// Step 2a is skipped while a builder is active on either `current_array` or `stack.top`, and
    /// Step 2b is skipped while `current_builder` is active. `AppendChild` partially consumes an
    /// array: some slots already live in the builder, so a parent rewrite would observe
    /// inconsistent state and could lose or duplicate accumulated builder data.
    #[allow(clippy::cognitive_complexity)]
    pub fn execute_until<M: Matcher + 'static>(
        self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        // Cloning the context's kernels releases the borrow of `ctx`, which the kernels need.
        let ctx_kernels = Arc::clone(&ctx.kernels);

        // One optimizer serves the whole execution, so a shared node that one step rewrote is
        // reused when a later step reaches it.
        let mut optimizer = Optimizer::new(&ctx_kernels.reduce_parent);

        // Constructors build lazy arrays, so each node is optimized when execution reaches it: the
        // root here, with the nodes below it that were never optimized, and a child when execution
        // focuses it.
        let mut current_array = optimizer.optimize_array(&self)?;

        // Release the caller's handle, so that the root is not shared for the whole execution.
        // Encodings that decode a uniquely owned child buffer in place would otherwise copy it.
        drop(self);
        let mut current_builder: Option<Box<dyn ArrayBuilder>> = None;
        let mut stack: Vec<StackFrame> = Vec::new();
        // Whether `current_array` was rewritten since its parent was suspended, so its
        // parent-reduce rules have not yet seen it under that parent.
        let mut child_rewritten = false;
        let kernels = ctx_kernels.execute_parent.as_ref();
        let max_iterations = ctx.max_iterations();

        trace_op!(record_execute_until_start::<M>(&current_array));

        for _iteration in 0..max_iterations {
            trace_op!(record_execute_until_iteration(
                _iteration,
                &current_array,
                stack
                    .last()
                    .map(|frame| (&frame.parent_array, frame.slot_idx)),
                current_builder.is_some(),
            ));

            let (done_target, done_canonical) = match stack.last() {
                None => root_done_check::<M>(&current_array),
                Some(frame) => (
                    (frame.done)(&current_array),
                    AnyCanonical::matches(&current_array),
                ),
            };
            trace_op!(record_execute_until_done_check(done_target, done_canonical));

            if done_target || done_canonical {
                // On the way up, a canonical child of a spine parent starts a block program
                // instead of being put back, and the chain is driven in place of the parents
                // that extend it.
                if done_canonical && ctx.block_fusion && current_builder.is_none() {
                    match try_fuse(&mut stack, current_array, ctx)? {
                        Ok(driven) => {
                            current_array = driven;
                            child_rewritten = false;
                            continue;
                        }
                        Err(child) => current_array = child,
                    }
                }
                match stack.pop() {
                    None => {
                        debug_assert!(
                            current_builder.is_none(),
                            "root activation should not retain a builder"
                        );
                        // Kernels build their results with lazy constructors too, such as a
                        // filtered validity, so optimize whatever execution produced. This is
                        // free when the array is already marked as optimized.
                        current_array = optimizer.optimize_array(&current_array)?;
                        trace_op!(record_execute_until_return(&current_array));
                        return Ok(current_array);
                    }
                    Some(frame) => {
                        let _slot_idx = frame.slot_idx;
                        (current_array, current_builder) = pop_frame(frame, current_array)?;
                        child_rewritten = false;
                        trace_op!(record_execute_until_pop_frame(_slot_idx, &current_array));
                        continue;
                    }
                }
            }

            // Step 1b: parent-reduce rules against the suspended parent.
            //
            // Once execution rewrites the child into another encoding, its parent-reduce rules
            // can match where they did not before, such as a slice that executed into a run-end
            // array. Skipped while a builder is active at either level, as in Step 2a.
            if child_rewritten
                && current_builder.is_none()
                && stack
                    .last()
                    .is_some_and(|frame| frame.parent_builder.is_none())
            {
                child_rewritten = false;
                let frame = stack.pop().vortex_expect("just peeked");
                let slot_idx = frame.slot_idx;
                // SAFETY: `current_array` is the executed slot, so it has the slot's dtype and len.
                let parent = unsafe {
                    frame
                        .parent_array
                        .put_slot_unchecked(slot_idx, current_array)
                }?;
                if let Some(reduced) = optimizer.reduce_parent_of_slot(&parent, slot_idx)? {
                    let child = parent.slots()[slot_idx]
                        .as_ref()
                        .vortex_expect("slot was just put back");
                    log_parent_rewrite(
                        ctx,
                        "stack_reduce_parent",
                        slot_idx,
                        &parent,
                        child,
                        &reduced,
                    );
                    reduced.statistics().inherit_from(parent.statistics());
                    current_array = optimizer.optimize_array(&reduced)?;
                    current_builder = frame.parent_builder;
                    // The rewrite replaced the parent, which is the child of the next frame.
                    child_rewritten = true;
                    continue;
                }
                // SAFETY: the slot is put back unchanged before the parent leaves the executor.
                let (parent, child) = unsafe { parent.take_slot_unchecked(slot_idx) }?;
                stack.push(StackFrame {
                    parent_array: parent,
                    ..frame
                });
                current_array = child;
            }

            // Step 2a: execute_parent against the suspended parent from ExecuteSlot.
            //
            // When executing a child for ExecuteSlot, try execute_parent against
            // the suspended parent on the stack. This lets kernels like RunEnd's
            // FilterKernel fire before the child is forced to canonical.
            //
            // Skip when a builder is active at either level: the array with an
            // active builder has been partially consumed by AppendChild (some
            // slots are already in the builder), so a parent rewrite would see
            // inconsistent state and could lose or duplicate builder data.
            if current_builder.is_none()
                && stack
                    .last()
                    .is_some_and(|frame| frame.parent_builder.is_none())
            {
                let has_kernel = {
                    let frame = stack.last().vortex_expect("just peeked");
                    has_execute_parent_kernel_for_child(
                        kernels,
                        &frame.parent_array,
                        &current_array,
                    )
                };
                if has_kernel {
                    let frame = stack.pop().vortex_expect("just peeked");
                    let slot_idx = frame.slot_idx;
                    debug_assert_eq!(
                        current_array.dtype(),
                        &frame.original_dtype,
                        "child dtype changed during execution"
                    );
                    debug_assert_eq!(
                        current_array.len(),
                        frame.original_len,
                        "child len changed during execution"
                    );
                    // SAFETY: `current_array` is the executed slot, so it has the slot's dtype
                    // and len. Reattaching it ensures parent kernels never observe a `None` slot.
                    let parent = unsafe {
                        frame
                            .parent_array
                            .put_slot_unchecked(slot_idx, current_array)
                    }?;
                    let child = parent.slots()[slot_idx]
                        .as_ref()
                        .vortex_expect("slot was just put back");
                    if let Some(result) = execute_parent_for_child(
                        "stack_execute_parent",
                        &parent,
                        child,
                        slot_idx,
                        kernels,
                        ctx,
                    )? {
                        result.statistics().inherit_from(parent.statistics());
                        let optimized = optimizer.optimize_array(&result)?;
                        trace_op!(record_execute_optimized(&result, &optimized));
                        current_array = optimized;
                        current_builder = frame.parent_builder;
                        child_rewritten = !stack.is_empty();
                        continue;
                    }
                    // SAFETY: the slot is put back unchanged before the parent leaves the executor.
                    let (parent, child) = unsafe { parent.take_slot_unchecked(slot_idx) }?;
                    stack.push(StackFrame {
                        parent_array: parent,
                        ..frame
                    });
                    current_array = child;
                }
                trace_op!(record_execute_parent_none(
                    "stack_execute_parent",
                    &current_array,
                ));
            }

            // Step 2b: execute_parent against current_array's own children.
            if current_builder.is_none()
                && has_execute_parent_kernels(kernels, &current_array)
                && let Some(rewritten) = try_execute_parent(&current_array, kernels, ctx)?
            {
                let optimized = optimizer.optimize_array(&rewritten)?;
                trace_op!(record_execute_optimized(&rewritten, &optimized));
                current_array = optimized;
                child_rewritten = !stack.is_empty();
                continue;
            }
            if current_builder.is_none() {
                trace_op!(record_execute_parent_none(
                    "child_execute_parent",
                    &current_array,
                ));
            }

            // Step 2c: on the way up, fuse this array into the spine parent waiting for it: start a
            // block program from it, extend it with each spine parent above that can, and drive
            // it in their place. This edge had its execute_parent probes in 2a and 2b, so fusing
            // skips no kernel.
            if ctx.block_fusion && current_builder.is_none() {
                match try_fuse(&mut stack, current_array, ctx)? {
                    Ok(driven) => {
                        current_array = driven;
                        child_rewritten = false;
                        continue;
                    }
                    Err(child) => current_array = child,
                }
            }

            let expected_len = current_array.len();
            // Only the debug postcondition compares dtypes, so skip the clone otherwise.
            let expected_dtype = cfg!(debug_assertions).then(|| current_array.dtype().clone());
            // Share the existing stats handle instead of cloning the set; uninitialised stats stay lazy.
            let stats = current_array.statistics().share_existing();
            let encoding_id = current_array.encoding_id();
            trace_op!(record_execute_encoding(&current_array));
            let result = current_array.execute_encoding_unchecked(ctx)?;
            let (array, step) = result.into_parts();
            match step {
                ExecutionStep::ExecuteSlot(i, done) => {
                    (current_array, current_builder) = push_frame(
                        &mut stack,
                        &mut optimizer,
                        array,
                        current_builder.take(),
                        i,
                        done,
                        false,
                        false,
                    )?;
                    child_rewritten = false;
                }
                ExecutionStep::ExecuteSpine(i, done) => {
                    // On the way down, check everything about fusing this slot that does not need
                    // it executed. A slot that cannot fuse is an ordinary `ExecuteSlot`, so the
                    // way up spends nothing on it.
                    let fuse = ctx.block_fusion
                        && current_builder.is_none()
                        && spine_can_fuse(&stack, &array, i, kernels);
                    (current_array, current_builder) = push_frame(
                        &mut stack,
                        &mut optimizer,
                        array,
                        current_builder.take(),
                        i,
                        done,
                        fuse,
                        true,
                    )?;
                    child_rewritten = false;
                }
                ExecutionStep::AppendChild(i) => {
                    if current_builder.is_none() {
                        trace_op!(record_builder_start(&array));
                        let mut builder =
                            builder_with_capacity_in(array.dtype(), array.len(), ctx.allocator());
                        // The parent hands its children over one `AppendChild` at a time, so tell
                        // the builder how many are coming. A nested builder keeps each appended
                        // array as a chunk of its child, and without this every one of those chunk
                        // lists grows incrementally: a 128-chunk array of 8-field structs pays 40
                        // reallocations for what is eight reserves.
                        builder.reserve_chunks(array.nchildren());
                        current_builder = Some(builder);
                    }
                    let (parent, child) = unsafe { array.take_slot_unchecked(i) }?;

                    trace_op!(record_append_child(i, &parent, &child));
                    trace_op!(record_builder_append(&child));

                    // `append_to_builder` optimizes the child itself. The shared optimizer here
                    // also reuses a shared node that an earlier step of this execution rewrote.
                    let child = optimizer.optimize_array(&child)?;

                    // TODO(joe)[7674]: replace with a builder kernel registry so we don't
                    // need to go through the VTable append_to_builder indirection.
                    child.append_to_builder(
                        current_builder
                            .as_deref_mut()
                            .vortex_expect("builder must exist"),
                        ctx,
                    )?;
                    current_array = parent;
                }
                ExecutionStep::Done => {
                    let had_builder = current_builder.is_some();
                    trace_op!(record_execute_done(&array));
                    (current_array, current_builder) = finalize_done(
                        array,
                        current_builder,
                        expected_len,
                        expected_dtype,
                        stats,
                        encoding_id,
                    )?;
                    if had_builder {
                        trace_op!(record_builder_finish(&current_array));
                    }
                    // Kernels build their results with lazy constructors, such as a cast that only
                    // changes nullability. Reduce them before execute-parent kernels see them.
                    current_array = optimizer.optimize_array(&current_array)?;
                    child_rewritten = !stack.is_empty();
                }
            }
        }

        vortex_bail!(
            "Exceeded maximum execution iterations ({}) while executing array",
            max_iterations,
        )
    }
}

/// On the way up, start a block program from `child` with the spine parent suspended on the top
/// of the stack, extend it with each spine parent above that transforms blocks, popping their
/// frames, and drive it: the values of the last parent it reached. Returns `child` back if the
/// first parent has no op, or `child` is not a leaf yet.
fn try_fuse(
    stack: &mut Vec<StackFrame>,
    child: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Result<ArrayRef, ArrayRef>> {
    // The op first, so a parent without one costs no source.
    let Some(mut op) = take_op(stack, child.dtype(), ctx)? else {
        return Ok(Err(child));
    };
    let Some(source) = child.block_source(ctx)? else {
        // Not a leaf yet: the child executes, and the op waits in its frame for the result.
        stack.last_mut().vortex_expect("the op's frame").op = Some(op);
        return Ok(Err(child));
    };
    let mut chain = FusedChain::start(&child, source)?;
    // Release the leaf, so a buffer it owned is again the source's alone.
    drop(child);
    loop {
        let parent = stack.pop().vortex_expect("the op's frame").parent_array;
        chain.push(&parent, op)?;
        let Some(next) = take_op(stack, chain.dtype(), ctx)? else {
            return chain.drive(ctx).map(Ok);
        };
        op = next;
    }
}

/// The block op of the parent on the top of the stack over its spine child of `dtype`, if
/// [`spine_can_fuse`] passed when its frame was pushed. Built on the way up, once per frame: an op
/// built while the child was not yet a leaf waits in the frame, and a parent without one turns its
/// frame off.
fn take_op(
    stack: &mut [StackFrame],
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockOp>>> {
    let Some(frame) = stack.last_mut().filter(|frame| frame.fuse) else {
        return Ok(None);
    };
    if let Some(op) = frame.op.take() {
        return Ok(Some(op));
    }
    let op = frame.parent_array.block_op(frame.slot_idx, dtype, ctx)?;
    frame.fuse = op.is_some();
    Ok(op)
}

/// Whether slot `slot_idx` of `parent`, which asked for it as its spine, may fuse with the
/// parent's block op: checked on the way down, before the slot executes, from what does not
/// depend on executing it. `stack` holds the frames above `parent`.
///
/// Both arrays must be primitive, longer than [`MAX_UNFUSED_LEN`], and of one length. A parent with execute-parent
/// kernels of its own, or one the next parent up has a kernel for, is not fused: replacing it
/// would skip the kernels that probe it with its child executed.
fn spine_can_fuse(
    stack: &[StackFrame],
    parent: &ArrayRef,
    slot_idx: usize,
    kernels: &ParentExecutionKernels,
) -> bool {
    let Some(child) = parent.slots().get(slot_idx).and_then(Option::as_ref) else {
        return false;
    };
    fusable_ptype(parent).is_some()
        && fusable_ptype(child).is_some()
        && child.len() > MAX_UNFUSED_LEN
        && child.len() == parent.len()
        && !has_execute_parent_kernels(kernels, parent)
        && !stack.last().is_some_and(|grand| {
            execute_parent_ids(&grand.parent_array)
                .any(|id| kernels.contains_key(&execute_parent_key(id, parent.encoding_id())))
        })
}

/// Suspend `array` on the stack while its slot `slot_idx` executes, returning that child.
#[allow(clippy::too_many_arguments)]
fn push_frame(
    stack: &mut Vec<StackFrame>,
    optimizer: &mut Optimizer<'_>,
    array: ArrayRef,
    parent_builder: Option<Box<dyn ArrayBuilder>>,
    slot_idx: usize,
    done: DonePredicate,
    fuse: bool,
    spine: bool,
) -> VortexResult<(ArrayRef, Option<Box<dyn ArrayBuilder>>)> {
    // SAFETY: the slot is put back, or the parent driven to completion, before the parent
    // leaves the executor.
    let (parent, child) = unsafe { array.take_slot_unchecked(slot_idx) }?;
    trace_op!(record_execute_slot(slot_idx, &parent, &child, spine));
    stack.push(StackFrame {
        parent_array: parent,
        parent_builder,
        slot_idx,
        done,
        fuse,
        op: None,
        original_dtype: child.dtype().clone(),
        original_len: child.len(),
    });
    Ok((optimizer.optimize_array(&child)?, None))
}

struct StackFrame {
    parent_array: ArrayRef,
    parent_builder: Option<Box<dyn ArrayBuilder>>,
    slot_idx: usize,
    done: DonePredicate,
    /// Whether the parent asked for this slot with [`ExecutionStep::ExecuteSpine`] and
    /// [`spine_can_fuse`] passed, so the executor may fuse the slot with the parent's block op.
    fuse: bool,
    /// The parent's block op, once [`take_op`] built it while the slot was not yet a leaf.
    op: Option<Box<dyn BlockOp>>,
    original_dtype: DType,
    original_len: usize,
}

/// The kernels an [`ExecutionCtx`] snapshotted from its session when it was created.
///
/// The context holds them in its own `Arc`, which execution clones for each array it executes.
/// Only this context and its clones share that `Arc`, so the clone does not write to a reference
/// count that every thread shares, as cloning a snapshot of the session's registries would.
#[derive(Debug)]
struct ContextKernels {
    execute_parent: Arc<ParentExecutionKernels>,
    reduce_parent: Arc<ParentReduceKernels>,
}

/// Execution context for batch CPU compute.
#[derive(Debug, Clone)]
pub struct ExecutionCtx {
    session: VortexSession,
    // OnceLock avoids cloning the session allocator when a context does not allocate.
    allocator: OnceLock<BufferAllocatorRef>,
    kernels: Arc<ContextKernels>,
    // OnceLock avoids snapshotting the aggregate kernels when a context does not aggregate.
    aggregate_kernels: OnceLock<AggregateKernels>,
    // Whether `execute_until` fuses primitive encoding chains block by block.
    block_fusion: bool,
    #[cfg(debug_assertions)]
    id: usize,
    #[cfg(debug_assertions)]
    ops: Vec<String>,
}

impl ExecutionCtx {
    /// Create a new execution context with the given session.
    ///
    /// This captures a snapshot of the session's execute-parent and parent-reduce kernel
    /// registries. Kernels registered after this context is created are not visible to it; create
    /// a new [`ExecutionCtx`] after registration to use newly registered kernels.
    pub fn new(session: VortexSession) -> Self {
        let session_kernels = session.kernels();
        let kernels = Arc::new(ContextKernels {
            execute_parent: session_kernels.execute_parent_snapshot(),
            reduce_parent: session_kernels.reduce_parent_snapshot(),
        });
        drop(session_kernels);
        Self {
            session,
            allocator: OnceLock::new(),
            kernels,
            aggregate_kernels: OnceLock::new(),
            block_fusion: true,
            #[cfg(debug_assertions)]
            id: {
                static EXEC_CTX_ID: AtomicUsize = AtomicUsize::new(0);
                EXEC_CTX_ID.fetch_add(1, Ordering::Relaxed)
            },
            #[cfg(debug_assertions)]
            ops: Vec::new(),
        }
    }

    pub(crate) fn max_iterations(&self) -> usize {
        self.session.get::<ExecutionConfig>().max_iterations
    }

    /// Get the session associated with this execution context.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// The parent-reduce kernels this context snapshotted from its session, which optimizing with
    /// the context uses instead of looking up the session's kernels again.
    pub(crate) fn reduce_parent_kernels(&self) -> &ParentReduceKernels {
        &self.kernels.reduce_parent
    }

    /// Try to rewrite `array` using a registered execute-parent kernel on one of its children.
    pub fn try_execute_parent(&mut self, array: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let kernels = Arc::clone(&self.kernels.execute_parent);
        try_execute_parent(array, kernels.as_ref(), self)
    }

    /// Get the allocator for this execution context.
    pub fn allocator(&self) -> &BufferAllocatorRef {
        self.allocator.get_or_init(|| self.session.allocator())
    }

    /// Get the aggregate kernels for this execution context.
    ///
    /// The session's aggregate kernel registries are snapshotted on first use. Kernels registered
    /// after that are not visible to this context.
    pub(crate) fn aggregate_kernels(&self) -> &AggregateKernels {
        self.aggregate_kernels
            .get_or_init(|| self.session.aggregate_fns().kernels_snapshot())
    }

    /// Enable or disable block fusion of primitive encoding chains, which is on by default. See
    /// [`crate::block`].
    pub fn with_block_fusion(mut self, enabled: bool) -> Self {
        self.block_fusion = enabled;
        self
    }

    /// Set the allocator for this execution context.
    pub fn with_allocator(mut self, allocator: BufferAllocatorRef) -> Self {
        self.allocator = OnceLock::from(allocator);
        self
    }

    /// Log an execution step at the current depth.
    ///
    /// Steps are accumulated and dumped as a single trace on Drop at DEBUG level.
    /// Individual steps are also logged at TRACE level for real-time following.
    ///
    /// Use the [`format_args!`] macro to create the `msg` argument.
    pub fn log(&mut self, msg: fmt::Arguments<'_>) {
        #[cfg(debug_assertions)]
        if tracing::enabled!(tracing::Level::TRACE) {
            let formatted = format!(" - {msg}");
            tracing::trace!("exec[{}]: {formatted}", self.id);
            self.ops.push(formatted);
        }
        let _ = msg;
    }
}

impl Display for ExecutionCtx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(debug_assertions)]
        return write!(f, "exec[{}]", self.id);
        #[cfg(not(debug_assertions))]
        write!(f, "exec")
    }
}

#[cfg(debug_assertions)]
impl Drop for ExecutionCtx {
    fn drop(&mut self) {
        if !self.ops.is_empty() && tracing::enabled!(tracing::Level::DEBUG) {
            // Unlike itertools `.format()` (panics in 0.14 on second format)
            struct FmtOps<'a>(&'a [String]);
            impl Display for FmtOps<'_> {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    for (i, op) in self.0.iter().enumerate() {
                        if i > 0 {
                            f.write_str("\n")?;
                        }
                        f.write_str(op)?;
                    }
                    Ok(())
                }
            }
            tracing::debug!("exec[{}] trace:\n{}", self.id, FmtOps(&self.ops));
        }
    }
}

/// Single-step execution: takes one step toward canonical form.
///
/// Steps through reduce, reduce_parent, execute_parent, then execute. For `ExecuteSlot`,
/// only a single child execution step is performed — the child is executed once and put back,
/// making this a lightweight, bounded operation.
///
/// **However**, if `execute_step` returns [`ExecutionStep::AppendChild`], this implementation
/// drives the *entire* array to completion via [`execute_into_builder`] in a single call.
/// This can do substantially more work than a normal step because it creates a builder and
/// fully decodes the array into that builder before returning. Callers should be aware that a
/// single `.execute::<ArrayRef>(ctx)` call may perform O(n_children * decode_cost) work when
/// `AppendChild` is returned.
impl Executable for ArrayRef {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        trace_op!(record_single_step_start(&array));

        if array.is::<AnyCanonical>() {
            trace_op!(record_single_step_applied("canonical", &array, &array));
            return Ok(array);
        }
        trace_op!(record_single_step_phase_none("canonical", &array));

        let optimized = optimize_with_kernels(&array, &ctx.kernels.reduce_parent)?;
        if !ArrayRef::ptr_eq(&optimized, &array) {
            optimized.statistics().inherit_from(array.statistics());
            trace_op!(record_single_step_applied("optimize", &array, &optimized));
            return Ok(optimized);
        }
        trace_op!(record_single_step_phase_none("optimize", &array));

        let ctx_kernels = Arc::clone(&ctx.kernels);
        let kernels = ctx_kernels.execute_parent.as_ref();
        let has_parent_kernels = has_execute_parent_kernels(kernels, &array);

        for (slot_idx, slot) in array.slots().iter().enumerate() {
            let Some(child) = slot else { continue };
            if has_parent_kernels
                && let Some(executed_parent) = execute_parent_for_child(
                    "single_step_execute_parent",
                    &array,
                    child,
                    slot_idx,
                    kernels,
                    ctx,
                )?
            {
                executed_parent
                    .statistics()
                    .inherit_from(array.statistics());
                trace_op!(record_single_step_applied(
                    "execute_parent",
                    &array,
                    &executed_parent,
                ));
                return Ok(executed_parent);
            }
        }
        trace_op!(record_single_step_phase_none("execute_parent", &array));
        trace_op!(record_execute_encoding(&array));

        let result = array.execute_encoding(ctx)?;
        let (array, step) = result.into_parts();
        match step {
            ExecutionStep::Done => {
                trace_op!(record_execute_done(&array));
                Ok(array)
            }
            ExecutionStep::ExecuteSlot(i, _) | ExecutionStep::ExecuteSpine(i, _) => {
                let child = array.slots()[i].clone().vortex_expect("valid slot index");
                let executed_child = child.execute::<ArrayRef>(ctx)?;
                // SAFETY: execution of a child slot produces a logically equivalent array in a
                // different physical representation, preserving parent values and statistics.
                unsafe { array.with_slot(i, executed_child) }
            }
            ExecutionStep::AppendChild(_) => {
                // Single-step: build the entire parent via the builder path.
                trace_op!(record_builder_start(&array));
                let builder = builder_with_capacity_in(array.dtype(), array.len(), ctx.allocator());
                let mut builder = execute_into_builder(array, builder, ctx)?;
                let output = builder.finish();
                trace_op!(record_builder_finish(&output));
                Ok(output)
            }
        }
    }
}

/// Execute `array` into the given `builder`.
///
/// This uses the encoding's [`crate::array::VTable::append_to_builder`] implementation. Most
/// encodings use the default path of `execute::<Canonical>` followed by re-dispatching
/// `append_to_builder` on the canonical array, while encodings like `Chunked` can override that to
/// append child-by-child without materializing the entire parent.
///
/// The builder must have a [`DType`] that is a nullability-superset of `array.dtype()`.
pub fn execute_into_builder(
    array: ArrayRef,
    mut builder: Box<dyn ArrayBuilder>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Box<dyn ArrayBuilder>> {
    array.append_to_builder(builder.as_mut(), ctx)?;
    Ok(builder)
}

/// Returns `(matches M, is canonical)`, scanning once when `M` is [`AnyCanonical`].
#[inline]
fn root_done_check<M: Matcher + 'static>(array: &ArrayRef) -> (bool, bool) {
    if TypeId::of::<M>() == TypeId::of::<AnyCanonical>() {
        let canonical = AnyCanonical::matches(array);
        return (canonical, canonical);
    }
    (M::matches(array), AnyCanonical::matches(array))
}

/// Pop a stack frame, restoring the parent with the finished child in its slot.
fn pop_frame(
    frame: StackFrame,
    child: ArrayRef,
) -> VortexResult<(ArrayRef, Option<Box<dyn ArrayBuilder>>)> {
    debug_assert_eq!(
        child.dtype(),
        &frame.original_dtype,
        "child dtype changed during execution"
    );
    debug_assert_eq!(
        child.len(),
        frame.original_len,
        "child len changed during execution"
    );
    let parent_array = unsafe { frame.parent_array.put_slot_unchecked(frame.slot_idx, child) }?;
    Ok((parent_array, frame.parent_builder))
}

fn finalize_done(
    result: ArrayRef,
    mut builder: Option<Box<dyn ArrayBuilder>>,
    expected_len: usize,
    expected_dtype: Option<DType>,
    stats: ArrayStats,
    encoding_id: ArrayId,
) -> VortexResult<(ArrayRef, Option<Box<dyn ArrayBuilder>>)> {
    let output = if let Some(mut builder) = builder.take() {
        builder.finish()
    } else {
        result
    };

    if cfg!(debug_assertions) {
        vortex_ensure_eq!(
            output.len(),
            expected_len,
            "Result length mismatch for {:?}",
            encoding_id
        );
        if let Some(expected_dtype) = expected_dtype {
            vortex_ensure_eq!(
                output.dtype(),
                &expected_dtype,
                "Executed canonical dtype mismatch for {:?}",
                encoding_id
            );
        }
    }

    output.statistics().transfer_from(&stats);
    Ok((output, None))
}

/// Try function-specific kernels before those registered for all scalar functions.
fn execute_parent_ids(parent: &ArrayRef) -> impl Iterator<Item = ArrayId> {
    std::iter::once(parent.encoding_id()).chain(parent.is::<ScalarFn>().then(|| AnyScalarFn.id()))
}

fn execute_parent_for_child(
    phase: &'static str,
    parent: &ArrayRef,
    child: &ArrayRef,
    slot_idx: usize,
    kernels: &ParentExecutionKernels,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    for parent_id in execute_parent_ids(parent) {
        let Some(plugins) = kernels.get(&execute_parent_key(parent_id, child.encoding_id())) else {
            continue;
        };
        #[allow(clippy::unused_enumerate_index)]
        for (_plugin_idx, plugin) in plugins.iter().enumerate() {
            if let Some(result) = plugin.execute_parent(child, parent, slot_idx, ctx)? {
                if cfg!(debug_assertions) {
                    vortex_ensure_eq!(
                        result.len(),
                        parent.len(),
                        "Executed parent canonical length mismatch"
                    );
                    vortex_ensure_eq!(
                        result.dtype(),
                        parent.dtype(),
                        "Executed parent canonical dtype mismatch"
                    );
                }
                log_parent_rewrite(ctx, phase, slot_idx, parent, child, &result);
                trace_op!(record_session_execute_parent_applied(
                    phase,
                    parent,
                    child,
                    slot_idx,
                    _plugin_idx,
                    &result,
                ));
                return Ok(Some(result));
            }
            trace_op!(record_session_execute_parent_declined(
                phase,
                parent,
                child,
                slot_idx,
                _plugin_idx,
            ));
        }
    }

    Ok(None)
}

/// Log a parent rewrite to the execution log.
fn log_parent_rewrite(
    ctx: &mut ExecutionCtx,
    phase: &'static str,
    slot_idx: usize,
    parent: &ArrayRef,
    child: &ArrayRef,
    output: &ArrayRef,
) {
    ctx.log(format_args!(
        "{phase}: slot[{slot_idx}]({}) rewrote {parent} -> {output}",
        child.encoding_id(),
    ));
}

/// Whether any execute-parent kernel is registered for `(parent, child)`.
#[inline]
fn has_execute_parent_kernel_for_child(
    kernels: &ParentExecutionKernels,
    parent: &ArrayRef,
    child: &ArrayRef,
) -> bool {
    execute_parent_ids(parent).any(|parent_id| {
        kernels
            .get(&execute_parent_key(parent_id, child.encoding_id()))
            .is_some_and(|plugins| !plugins.is_empty())
    })
}

/// Whether the parent has kernels of its own or a child that a generic scalar kernel handles.
#[inline]
fn has_execute_parent_kernels(kernels: &ParentExecutionKernels, parent: &ArrayRef) -> bool {
    kernels.contains_key(&execute_parent_marker_key(parent.encoding_id()))
        || (parent.is::<ScalarFn>()
            && parent.slots().iter().flatten().any(|child| {
                kernels.contains_key(&execute_parent_key(AnyScalarFn.id(), child.encoding_id()))
            }))
}

/// Try execute_parent on each occupied slot of the array.
fn try_execute_parent(
    array: &ArrayRef,
    kernels: &ParentExecutionKernels,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    for (slot_idx, slot) in array.slots().iter().enumerate() {
        let Some(child) = slot else { continue };
        if let Some(executed_parent) =
            execute_parent_for_child("child_execute_parent", array, child, slot_idx, kernels, ctx)?
        {
            executed_parent
                .statistics()
                .inherit_from(array.statistics());
            return Ok(Some(executed_parent));
        }
    }
    Ok(None)
}

/// A predicate that determines when an array has reached a desired form during execution.
pub type DonePredicate = fn(&ArrayRef) -> bool;

/// Scheduler step indicator returned alongside an array in [`ExecutionResult`].
///
/// Instead of recursively executing children, encodings return an `ExecutionStep` that tells the
/// scheduler what to do next. This enables the scheduler to manage execution iteratively using
/// an explicit work stack plus an optional builder.
///
/// # Semantics
///
/// Each variant describes a different execution strategy with distinct cost profiles:
///
/// - [`Done`](ExecutionStep::Done): The current activation has finished its work. If no builder
///   is active, the returned array is the result. If a builder is active, the scheduler ignores
///   the placeholder array and finishes the builder instead. The scheduler may continue
///   executing if the target form (e.g. canonical) has not yet been reached.
///
/// - [`ExecuteSlot`](ExecutionStep::ExecuteSlot): The encoding needs one of its children
///   decoded before it can make further progress. The scheduler detaches that child, pushes
///   the parent onto the explicit stack, executes the child until the [`DonePredicate`]
///   matches, puts it back, and re-enters the parent. This is a cooperative yield: the
///   encoding does a bounded amount of work per step while the loop tracks the parent-child
///   relationship explicitly.
///
/// - [`AppendChild`](ExecutionStep::AppendChild): The encoding needs one child executed to
///   canonical form and then appended into a builder owned by the current activation. The
///   scheduler detaches that child, lazily creates `current_builder` if needed, appends the
///   child into it, and keeps the parent as `current_array` for the next iteration. While the
///   builder is active, parent-kernel rewrites are skipped because the parent is partially
///   consumed. **Important:** in the single-step executor ([`Executable`] for [`ArrayRef`]),
///   returning `AppendChild` still causes the executor to drive the *entire* array to
///   completion via [`execute_into_builder`] in one call — this can do significantly more
///   work than a single `ExecuteSlot` step.
pub enum ExecutionStep {
    /// Request that the scheduler execute the slot at the given index, using the provided
    /// [`DonePredicate`] to determine when the slot is "done", then replace the slot in this
    /// array and re-enter execution.
    ///
    /// Use [`ExecutionResult::execute_slot`] instead of constructing this variant directly.
    ExecuteSlot(usize, DonePredicate),

    /// Like [`ExecuteSlot`](Self::ExecuteSlot), and a promise that the slot is this encoding's
    /// spine: the last slot it waits for, after which its `execute` only transforms the slot's
    /// values row by row, as its [`block_op`](crate::vtable::VTable::block_op) does, and its
    /// validity is the slot's. Every other slot it needs must already be executed.
    ///
    /// The executor may then fuse the slot's execution with this encoding's transform and with
    /// any spine parents waiting above it, block by block, instead of materializing each level.
    /// It decides when it suspends the encoding, from what does not need the slot executed: a
    /// slot it cannot fuse runs as an [`ExecuteSlot`](Self::ExecuteSlot). See [`crate::block`].
    ///
    /// Use [`ExecutionResult::execute_spine`] or [`require_spine!`](crate::require_spine)
    /// instead of constructing this variant directly.
    ExecuteSpine(usize, DonePredicate),

    /// Detach the slot at the given index, append that child into the current activation's
    /// canonical builder, and keep the returned parent as `current_array`.
    ///
    /// `Done` finalizes that builder and turns it into the result of the activation.
    ///
    /// **Note:** In the single-step executor ([`Executable`] for [`ArrayRef`]), this variant
    /// drives the entire parent to completion in one call via [`execute_into_builder`], which
    /// may perform substantially more work than a single `ExecuteSlot` step.
    AppendChild(usize),

    /// Execution is complete. If no builder is active, the array in the accompanying
    /// [`ExecutionResult`] is the result. Otherwise, the scheduler finalizes the active
    /// builder and uses that finished array instead.
    ///
    /// The scheduler will continue executing if it has not yet reached the target form.
    Done,
}

impl fmt::Debug for ExecutionStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionStep::ExecuteSlot(idx, _) => f.debug_tuple("ExecuteSlot").field(idx).finish(),
            ExecutionStep::ExecuteSpine(idx, _) => {
                f.debug_tuple("ExecuteSpine").field(idx).finish()
            }
            ExecutionStep::AppendChild(idx) => f.debug_tuple("AppendChild").field(idx).finish(),
            ExecutionStep::Done => write!(f, "Done"),
        }
    }
}

/// The result of a single execution step on an array encoding.
///
/// Combines an [`ArrayRef`] with an [`ExecutionStep`] to tell the scheduler both what to do next
/// and what array to work with.
pub struct ExecutionResult {
    array: ArrayRef,
    step: ExecutionStep,
}

impl ExecutionResult {
    /// Signal that execution is complete with the given result array.
    pub fn done(result: impl IntoArray) -> Self {
        Self {
            array: result.into_array(),
            step: ExecutionStep::Done,
        }
    }

    /// Signal that execution is complete and the result is in the executor's active builder.
    ///
    /// Pass the consumed parent array: the executor discards it after finishing the builder,
    /// avoiding an allocation for a placeholder result.
    ///
    /// Only valid once at least one [`ExecutionStep::AppendChild`] has been returned, which
    /// guarantees that the executor has an active builder. The parent may have empty child slots
    /// because its children have already been appended; it must not escape the executor.
    pub fn done_into_builder(array: impl IntoArray) -> Self {
        Self {
            array: array.into_array(),
            step: ExecutionStep::Done,
        }
    }

    /// Request execution of slot at `slot_idx` until it matches the given [`Matcher`].
    ///
    /// The provided array is the (possibly modified) parent that still needs its slot executed.
    pub fn execute_slot<M: Matcher>(array: impl IntoArray, slot_idx: usize) -> Self {
        let array = array.into_array();
        Self {
            array,
            step: ExecutionStep::ExecuteSlot(slot_idx, M::matches),
        }
    }

    /// Request execution of the spine slot at `slot_idx` until it matches the given [`Matcher`].
    ///
    /// See [`ExecutionStep::ExecuteSpine`] for what this promises.
    pub fn execute_spine<M: Matcher>(array: impl IntoArray, slot_idx: usize) -> Self {
        Self {
            array: array.into_array(),
            step: ExecutionStep::ExecuteSpine(slot_idx, M::matches),
        }
    }

    /// Like [`execute_slot`](Self::execute_slot), but with a [`DonePredicate`] chosen at runtime.
    pub(crate) fn execute_slot_until(
        array: ArrayRef,
        slot_idx: usize,
        done: DonePredicate,
    ) -> Self {
        Self {
            array,
            step: ExecutionStep::ExecuteSlot(slot_idx, done),
        }
    }

    /// Request that the child slot at `slot_idx` be detached, appended into the current
    /// activation's canonical builder, and leave the returned parent as the next
    /// `current_array`.
    pub fn append_child(array: impl IntoArray, slot_idx: usize) -> Self {
        let array = array.into_array();
        Self {
            array,
            step: ExecutionStep::AppendChild(slot_idx),
        }
    }

    /// Returns a reference to the array.
    pub fn array(&self) -> &ArrayRef {
        &self.array
    }

    /// Returns a reference to the step.
    pub fn step(&self) -> &ExecutionStep {
        &self.step
    }

    /// Decompose into parts.
    pub fn into_parts(self) -> (ArrayRef, ExecutionStep) {
        (self.array, self.step)
    }
}

impl fmt::Debug for ExecutionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutionResult")
            .field("array", &self.array)
            .field("step", &self.step)
            .finish()
    }
}

/// Require that a child array matches `$M`. If the child already matches, returns the same
/// array unchanged. Otherwise, early-returns an [`ExecutionResult`] requesting execution of
/// child `$idx` until it matches `$M`.
///
/// ```ignore
/// let array = require_child!(array, array.codes(), 0 => Primitive);
/// let array = require_child!(array, array.values(), 1 => AnyCanonical);
/// ```
#[macro_export]
macro_rules! require_child {
    ($parent:expr, $child:expr, $idx:expr => $M:ty) => {{
        if !$child.is::<$M>() {
            return Ok($crate::ExecutionResult::execute_slot::<$M>(
                $parent.clone(),
                $idx,
            ));
        }
        $parent
    }};
}

/// Like [`require_child!`], but requests the child as this encoding's spine with
/// [`ExecutionResult::execute_spine`]. Use it for the last child `execute` waits for, once every
/// other child it needs is executed.
///
/// It needs no check of whether fusion can happen: when the executor cannot fuse the slot, or
/// fusion is off, the request is a plain [`require_child!`], and `execute` is called again with
/// the child executed.
///
/// ```ignore
/// let array = require_spine!(array, array.encoded(), 0 => Primitive);
/// ```
#[macro_export]
macro_rules! require_spine {
    ($parent:expr, $child:expr, $idx:expr => $M:ty) => {{
        if !$child.is::<$M>() {
            return Ok($crate::ExecutionResult::execute_spine::<$M>(
                $parent.clone(),
                $idx,
            ));
        }
        $parent
    }};
}

/// The scalar function counterpart of [`require_child!`]: require that input `$idx` of `$args`
/// matches `$M`. If it does not, early-returns a
/// [`ScalarFnExecutionResult`](crate::scalar_fn::ScalarFnExecutionResult) asking the executor to
/// execute that input until it matches, so the function is stepped again with the executed input.
///
/// ```ignore
/// require_input!(args, 0 => AnyColumnar);
/// ```
#[macro_export]
macro_rules! require_input {
    ($args:expr, $idx:expr => $M:ty) => {
        if !$args.input_matches($idx, <$M as $crate::matcher::Matcher>::matches)? {
            return Ok($crate::scalar_fn::ScalarFnExecutionResult::execute_input::<
                $M,
            >($idx));
        }
    };
}

/// Like [`require_child!`], but for optional children. If the child is `None`, this is a no-op.
/// If the child is `Some` but does not match `$M`, early-returns an [`ExecutionResult`] requesting
/// execution of child `$idx`.
///
/// Unlike `require_child!`, this is a statement macro (no value produced) and does not clone
/// `$parent` - it is moved into the early-return path.
///
/// ```ignore
/// require_opt_child!(array, array.patches().map(|p| p.indices()), 1 => Primitive);
/// ```
#[macro_export]
macro_rules! require_opt_child {
    ($parent:expr, $child_opt:expr, $idx:expr => $M:ty) => {
        if $child_opt.is_some_and(|child| !child.is::<$M>()) {
            return Ok($crate::ExecutionResult::execute_slot::<$M>($parent, $idx));
        }
    };
}

/// Require that patch slots (indices, values, and optionally chunk_offsets) are `Primitive`.
/// If no patches are present (slots are `None`), this is a no-op.
///
/// Like [`require_opt_child!`], `$parent` is moved (not cloned) into the early-return path.
///
/// ```ignore
/// require_patches!(
///     array,
///     MySlots::PATCH_INDICES,
///     MySlots::PATCH_VALUES,
///     MySlots::PATCH_CHUNK_OFFSETS
/// );
/// ```
#[macro_export]
macro_rules! require_patches {
    ($parent:expr, $indices_slot:expr, $values_slot:expr, $chunk_offsets_slot:expr) => {
        $crate::require_opt_child!(
            $parent,
            $parent.slots()[$indices_slot].as_ref(),
            $indices_slot => $crate::arrays::Primitive
        );
        $crate::require_opt_child!(
            $parent,
            $parent.slots()[$values_slot].as_ref(),
            $values_slot => $crate::arrays::Primitive
        );
        $crate::require_opt_child!(
            $parent,
            $parent.slots()[$chunk_offsets_slot].as_ref(),
            $chunk_offsets_slot => $crate::arrays::Primitive
        );
    };
}

/// Require that the validity slot is columnar ([`Bool`](crate::arrays::Bool) or
/// [`Constant`](crate::arrays::Constant)). If validity is not array-backed (e.g. `NonNullable` or
/// `AllValid`), or is already a constant bool array (e.g. `AllInvalid`), this is a no-op.
/// Otherwise, early-returns an [`ExecutionResult`] requesting execution of the validity slot.
///
/// Like [`require_opt_child!`], `$parent` is moved (not cloned) into the early-return path.
///
/// ```ignore
/// require_validity!(array, MySlots::VALIDITY);
/// ```
#[macro_export]
macro_rules! require_validity {
    ($parent:expr, $idx:expr) => {
        $crate::require_opt_child!(
            $parent,
            $parent.slots()[$idx].as_ref(),
            $idx => $crate::AnyColumnar
        );
    };
}

/// Extension trait for creating an execution context from a session.
pub trait VortexSessionExecute {
    /// Create a new execution context from this session.
    fn create_execution_ctx(&self) -> ExecutionCtx;
}

impl VortexSessionExecute for VortexSession {
    fn create_execution_ctx(&self) -> ExecutionCtx {
        ExecutionCtx::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Formatter;
    use std::hash::Hasher;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use rstest::rstest;
    use smallvec::smallvec;
    use static_assertions::assert_impl_all;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_ensure;
    use vortex_error::vortex_panic;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::*;
    use crate::ArrayEq;
    use crate::ArrayHash;
    use crate::ArraySlots;
    use crate::EqMode;
    use crate::VTable;
    use crate::VortexSessionExecute;
    use crate::array::Array;
    use crate::array::ArrayParts;
    use crate::array::ArrayView;
    use crate::array::vtable::NotSupported;
    use crate::array::vtable::ValidityChild;
    use crate::array::vtable::ValidityVTable;
    use crate::array::vtable::ValidityVTableFromChild;
    use crate::array::vtable::with_empty_buffers;
    use crate::arrays::Bool;
    use crate::arrays::BoolArray;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::kernel::ExecuteParentKernel;
    use crate::memory::BufferAllocatorRef;
    use crate::memory::MemorySession;
    use crate::memory::MemorySessionExt;
    use crate::optimizer::kernels::ExecuteParentFn;
    use crate::optimizer::kernels::KernelSession;
    use crate::optimizer::kernels::execute_parent_key;
    use crate::session::ArraySession;
    use crate::validity::Validity;

    assert_impl_all!(ExecutionCtx: Send, Sync);

    fn noop_execute_parent(
        _child: &ArrayRef,
        _parent: &ArrayRef,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(None)
    }

    #[test]
    fn execution_ctx_snapshots_execute_parent_kernels_at_creation() {
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let key = execute_parent_key(Bool.id(), Primitive.id());

        let before_registration = session.create_execution_ctx();
        assert!(
            !before_registration
                .kernels
                .execute_parent
                .contains_key(&key)
        );

        let kernels = session.kernels();
        kernels.register_execute_parent(
            Bool.id(),
            Primitive.id(),
            &[noop_execute_parent as ExecuteParentFn],
        );

        assert!(
            !before_registration
                .kernels
                .execute_parent
                .contains_key(&key)
        );

        let after_registration = session.create_execution_ctx();
        assert!(after_registration.kernels.execute_parent.contains_key(&key));
    }

    #[test]
    fn execution_ctx_snapshot_marks_parents_with_kernels() {
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let bool_array = BoolArray::from_iter([true, false]).into_array();
        let primitive = vortex_buffer::buffer![1i32, 2].into_array();

        let before = session.create_execution_ctx();
        assert!(!has_execute_parent_kernels(
            &before.kernels.execute_parent,
            &bool_array
        ));

        session.kernels().register_execute_parent(
            Bool.id(),
            Primitive.id(),
            &[noop_execute_parent as ExecuteParentFn],
        );

        let after = session.create_execution_ctx();
        assert!(has_execute_parent_kernels(
            &after.kernels.execute_parent,
            &bool_array
        ));
        assert!(!has_execute_parent_kernels(
            &after.kernels.execute_parent,
            &primitive
        ));
    }

    #[test]
    fn execution_ctx_uses_default_iteration_limit() {
        let ctx = VortexSession::empty().create_execution_ctx();
        assert_eq!(ctx.max_iterations(), 1 << 22);
    }

    #[test]
    fn execution_ctx_uses_session_iteration_limit() -> VortexResult<()> {
        let session = VortexSession::empty().with_some(ExecutionConfig { max_iterations: 0 });
        let array = BoolArray::from_iter([true, false]).into_array();
        let error = array
            .clone()
            .execute_until::<AnyCanonical>(&mut session.create_execution_ctx())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Exceeded maximum execution iterations (0)")
        );

        let other = VortexSession::empty().with_some(ExecutionConfig { max_iterations: 1 });
        array.execute_until::<AnyCanonical>(&mut other.create_execution_ctx())?;
        Ok(())
    }

    #[test]
    fn execution_ctx_observes_session_iteration_limit_changes() -> VortexResult<()> {
        let session = VortexSession::empty().with_some(ExecutionConfig { max_iterations: 0 });
        let mut ctx = session.create_execution_ctx();
        let array = BoolArray::from_iter([true, false]).into_array();
        assert!(
            array
                .clone()
                .execute_until::<AnyCanonical>(&mut ctx)
                .is_err()
        );

        session.register(ExecutionConfig { max_iterations: 1 });
        array.execute_until::<AnyCanonical>(&mut ctx)?;
        Ok(())
    }

    #[test]
    fn execution_ctx_allocator_override() {
        let first = BufferAllocatorRef::new(vortex_buffer::StaticBufferAllocator);
        let second = BufferAllocatorRef::new(vortex_buffer::StaticBufferAllocator);
        let third = BufferAllocatorRef::new(vortex_buffer::StaticBufferAllocator);
        let session = VortexSession::empty()
            .with::<MemorySession>()
            .with_allocator(first.clone());
        let ctx = session.create_execution_ctx();

        let session = session.with_allocator(third.clone());

        assert!(session.allocator().ptr_eq(&third));
        assert!(ctx.allocator().ptr_eq(&third));

        let ctx = ctx.with_allocator(second.clone());
        let _session = session.with_allocator(first);

        assert!(ctx.allocator().ptr_eq(&second));
    }

    #[derive(Clone, Debug)]
    struct TestValuesData {
        values: PrimitiveArray,
    }

    impl Display for TestValuesData {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            f.write_str("test-values")
        }
    }

    impl ArrayHash for TestValuesData {
        fn array_hash<H: Hasher>(&self, state: &mut H, eq_mode: EqMode) {
            self.values.as_array().array_hash(state, eq_mode);
        }
    }

    impl ArrayEq for TestValuesData {
        fn array_eq(&self, other: &Self, eq_mode: EqMode) -> bool {
            self.values
                .as_array()
                .array_eq(other.values.as_array(), eq_mode)
        }
    }

    #[derive(Clone, Debug)]
    struct StepChild;

    impl ValidityVTable<StepChild> for StepChild {
        fn validity(array: ArrayView<'_, StepChild>) -> VortexResult<Validity> {
            array.data().values.validity()
        }
    }

    impl VTable for StepChild {
        type TypedArrayData = TestValuesData;
        type OperationsVTable = NotSupported;
        type ValidityVTable = Self;

        fn id(&self) -> ArrayId {
            static ID: CachedId = CachedId::new("vortex.test.executor-step-child");
            *ID
        }

        fn validate(
            &self,
            data: &Self::TypedArrayData,
            dtype: &DType,
            len: usize,
            slots: &[Option<ArrayRef>],
        ) -> VortexResult<()> {
            vortex_ensure_eq!(data.values.dtype(), dtype);
            vortex_ensure_eq!(data.values.len(), len);
            vortex_ensure!(slots.is_empty(), "StepChild must not have slots");
            Ok(())
        }

        fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
            0
        }

        fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
            vortex_panic!("StepChild buffer index {idx} out of bounds")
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
            vortex_panic!("StepChild slot index {idx} out of bounds")
        }

        fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
            Ok(ExecutionResult::done(ready_child(
                array.data().values.clone(),
            )?))
        }
    }

    #[derive(Clone, Debug)]
    struct ReadyChild;

    impl ValidityVTable<ReadyChild> for ReadyChild {
        fn validity(array: ArrayView<'_, ReadyChild>) -> VortexResult<Validity> {
            array.data().values.validity()
        }
    }

    impl VTable for ReadyChild {
        type TypedArrayData = TestValuesData;
        type OperationsVTable = NotSupported;
        type ValidityVTable = Self;

        fn id(&self) -> ArrayId {
            static ID: CachedId = CachedId::new("vortex.test.executor-ready-child");
            *ID
        }

        fn validate(
            &self,
            data: &Self::TypedArrayData,
            dtype: &DType,
            len: usize,
            slots: &[Option<ArrayRef>],
        ) -> VortexResult<()> {
            vortex_ensure_eq!(data.values.dtype(), dtype);
            vortex_ensure_eq!(data.values.len(), len);
            vortex_ensure!(slots.is_empty(), "ReadyChild must not have slots");
            Ok(())
        }

        fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
            0
        }

        fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
            vortex_panic!("ReadyChild buffer index {idx} out of bounds")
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
            vortex_panic!("ReadyChild slot index {idx} out of bounds")
        }

        fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
            Ok(ExecutionResult::done(array.data().values.clone()))
        }
    }

    fn step_child(values: PrimitiveArray) -> VortexResult<ArrayRef> {
        let dtype = values.dtype().clone();
        let len = values.len();
        Ok(Array::try_from_parts(ArrayParts::new(
            StepChild,
            dtype,
            len,
            TestValuesData { values },
            ArraySlots::new(),
        ))?
        .into_array())
    }

    fn ready_child(values: PrimitiveArray) -> VortexResult<ArrayRef> {
        let dtype = values.dtype().clone();
        let len = values.len();
        Ok(Array::try_from_parts(ArrayParts::new(
            ReadyChild,
            dtype,
            len,
            TestValuesData { values },
            ArraySlots::new(),
        ))?
        .into_array())
    }

    #[derive(Clone, Debug)]
    struct UnitArrayData;

    impl Display for UnitArrayData {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            f.write_str("unit")
        }
    }

    impl ArrayHash for UnitArrayData {
        fn array_hash<H: Hasher>(&self, _state: &mut H, _eq_mode: EqMode) {}
    }

    impl ArrayEq for UnitArrayData {
        fn array_eq(&self, _other: &Self, _eq_mode: EqMode) -> bool {
            true
        }
    }

    /// Parent that appends slot 0 into the executor builder and then executes slot 1 via
    /// `ExecuteSlot` before appending it, suspending with `frame.parent_builder = Some(...)`.
    #[derive(Clone, Debug)]
    struct BuilderParent;

    impl ValidityVTable<BuilderParent> for BuilderParent {
        fn validity(_array: ArrayView<'_, BuilderParent>) -> VortexResult<Validity> {
            Ok(Validity::NonNullable)
        }
    }

    impl VTable for BuilderParent {
        type TypedArrayData = UnitArrayData;
        type OperationsVTable = NotSupported;
        type ValidityVTable = Self;

        fn id(&self) -> ArrayId {
            static ID: CachedId = CachedId::new("vortex.test.executor-builder-parent");
            *ID
        }

        fn validate(
            &self,
            _data: &Self::TypedArrayData,
            dtype: &DType,
            len: usize,
            slots: &[Option<ArrayRef>],
        ) -> VortexResult<()> {
            vortex_ensure_eq!(slots.len(), 2);
            let mut total_len = 0;
            for slot in slots {
                let Some(child) = slot else {
                    vortex_bail!("BuilderParent child slot is missing");
                };
                vortex_ensure_eq!(child.dtype(), dtype);
                total_len += child.len();
            }
            vortex_ensure_eq!(total_len, len);
            Ok(())
        }

        fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
            0
        }

        fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
            vortex_panic!("BuilderParent buffer index {idx} out of bounds")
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
            match idx {
                0 => "first".to_string(),
                1 => "second".to_string(),
                _ => vortex_panic!("BuilderParent slot index {idx} out of bounds"),
            }
        }

        fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
            if array.slots()[0].is_some() {
                return Ok(ExecutionResult::append_child(array, 0));
            }
            if let Some(second) = array.slots()[1].as_ref() {
                if !second.is::<Primitive>() {
                    return Ok(ExecutionResult::execute_slot::<Primitive>(array, 1));
                }
                return Ok(ExecutionResult::append_child(array, 1));
            }
            Ok(ExecutionResult::done_into_builder(array))
        }
    }

    #[derive(Debug)]
    struct ForbiddenBuilderParentKernel {
        called: Arc<AtomicBool>,
    }

    impl ExecuteParentKernel<ReadyChild> for ForbiddenBuilderParentKernel {
        type Parent = BuilderParent;

        fn execute_parent(
            &self,
            _array: ArrayView<'_, ReadyChild>,
            parent: <Self::Parent as Matcher>::Match<'_>,
            _child_idx: usize,
            _ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<ArrayRef>> {
            self.called.store(true, Ordering::SeqCst);
            Ok(Some(
                PrimitiveArray::from_iter(0..i32::try_from(parent.len()).vortex_expect("len"))
                    .into_array(),
            ))
        }
    }

    #[test]
    fn stack_execute_parent_skips_when_parent_builder_is_active() -> VortexResult<()> {
        let called = Arc::new(AtomicBool::new(false));
        let session = VortexSession::empty().with::<ArraySession>();
        session.kernels().register_execute_parent_kernel(
            BuilderParent.id(),
            ReadyChild,
            ForbiddenBuilderParentKernel {
                called: Arc::clone(&called),
            },
        );
        let mut ctx = session.create_execution_ctx();

        let first = PrimitiveArray::from_iter([10i32, 20]).into_array();
        let second = step_child(PrimitiveArray::from_iter([30i32, 40]))?;
        let parent = Array::try_from_parts(ArrayParts::new(
            BuilderParent,
            first.dtype().clone(),
            first.len() + second.len(),
            UnitArrayData,
            smallvec![Some(first), Some(second)],
        ))?
        .into_array();

        let output = parent.execute::<PrimitiveArray>(&mut ctx)?;
        assert!(
            !called.load(Ordering::SeqCst),
            "stack_execute_parent must not run while frame.parent_builder is active"
        );
        assert_arrays_eq!(
            output,
            PrimitiveArray::from_iter([10i32, 20, 30, 40]),
            &mut ctx
        );
        Ok(())
    }

    /// Parent whose validity comes directly from child slot 0 via [`ValidityVTableFromChild`].
    #[derive(Clone, Debug)]
    struct SlotInspectParent;

    impl ValidityChild<SlotInspectParent> for SlotInspectParent {
        fn validity_child(array: ArrayView<'_, SlotInspectParent>) -> ArrayRef {
            array.slots()[0]
                .clone()
                .vortex_expect("SlotInspectParent child slot must be present")
        }
    }

    impl VTable for SlotInspectParent {
        type TypedArrayData = UnitArrayData;
        type OperationsVTable = NotSupported;
        type ValidityVTable = ValidityVTableFromChild;

        fn id(&self) -> ArrayId {
            static ID: CachedId = CachedId::new("vortex.test.executor-slot-inspect-parent");
            *ID
        }

        fn validate(
            &self,
            _data: &Self::TypedArrayData,
            dtype: &DType,
            len: usize,
            slots: &[Option<ArrayRef>],
        ) -> VortexResult<()> {
            vortex_ensure_eq!(slots.len(), 1);
            let Some(child) = &slots[0] else {
                vortex_bail!("SlotInspectParent child slot is missing");
            };
            vortex_ensure_eq!(child.dtype(), dtype);
            vortex_ensure_eq!(child.len(), len);
            Ok(())
        }

        fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
            0
        }

        fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
            vortex_panic!("SlotInspectParent buffer index {idx} out of bounds")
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
            match idx {
                0 => "child".to_string(),
                _ => vortex_panic!("SlotInspectParent slot index {idx} out of bounds"),
            }
        }

        fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
            let child = array.slots()[0]
                .as_ref()
                .vortex_expect("SlotInspectParent child slot must be present");
            if !child.is::<Primitive>() {
                return Ok(ExecutionResult::execute_slot::<Primitive>(array, 0));
            }
            Ok(ExecutionResult::done(child.clone()))
        }
    }

    #[derive(Debug)]
    struct InspectSlotParentKernel {
        called: Arc<AtomicBool>,
        rewrite_to: Option<PrimitiveArray>,
    }

    impl ExecuteParentKernel<ReadyChild> for InspectSlotParentKernel {
        type Parent = SlotInspectParent;

        fn execute_parent(
            &self,
            array: ArrayView<'_, ReadyChild>,
            parent: <Self::Parent as Matcher>::Match<'_>,
            child_idx: usize,
            ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<ArrayRef>> {
            self.called.store(true, Ordering::SeqCst);
            let slot = parent.slots()[child_idx]
                .as_ref()
                .expect("parent slot must be reattached during stack_execute_parent");
            assert!(ArrayRef::ptr_eq(slot, array.array()));
            let mask = parent.validity()?.execute_mask(parent.len(), ctx)?;
            assert_eq!(mask, Mask::from_iter([true, false, true]));
            Ok(self.rewrite_to.clone().map(IntoArray::into_array))
        }
    }

    #[rstest]
    #[case::rewrite(
        Some(PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)])),
        PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)])
    )]
    #[case::decline(
        None,
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)])
    )]
    fn stack_execute_parent_reattaches_slot_before_kernel(
        #[case] rewrite_to: Option<PrimitiveArray>,
        #[case] expected: PrimitiveArray,
    ) -> VortexResult<()> {
        let called = Arc::new(AtomicBool::new(false));
        let session = VortexSession::empty().with::<ArraySession>();
        session.kernels().register_execute_parent_kernel(
            SlotInspectParent.id(),
            ReadyChild,
            InspectSlotParentKernel {
                called: Arc::clone(&called),
                rewrite_to,
            },
        );
        let mut ctx = session.create_execution_ctx();

        let child = step_child(PrimitiveArray::from_option_iter([
            Some(1i32),
            None,
            Some(3),
        ]))?;
        let parent = Array::try_from_parts(ArrayParts::new(
            SlotInspectParent,
            child.dtype().clone(),
            child.len(),
            UnitArrayData,
            smallvec![Some(child)],
        ))?
        .into_array();

        let output = parent.execute::<PrimitiveArray>(&mut ctx)?;
        assert!(
            called.load(Ordering::SeqCst),
            "stack_execute_parent kernel should have been invoked"
        );
        assert_arrays_eq!(output, expected, &mut ctx);
        Ok(())
    }
}
