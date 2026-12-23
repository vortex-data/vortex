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
use std::hash::Hash;
use std::hash::Hasher;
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
use vortex_mask::Mask;
use vortex_mask::MaskValuesRef;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::AnyCanonical;
use crate::ArrayRef;
use crate::IntoArray;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::aggregate_fn::session::AggregateKernels;
use crate::array::ArrayId;
use crate::array::ExecuteFn;
use crate::arrays::Filter;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::block::BlockOp;
use crate::block::FusedChain;
use crate::block::MAX_UNFUSED_LEN;
use crate::block::fusable_ptype;
use crate::block::overwrites_in_place;
use crate::builders::ArrayBuilder;
use crate::builders::builder_with_capacity_in;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::memory::BufferAllocatorRef;
use crate::memory::MemorySessionExt;
use crate::optimizer::ArrayByPtr;
use crate::optimizer::Optimizer;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::ExecuteKernels;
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
    /// A child focused by `ExecuteSlot` that another parent of the tree also holds is executed for
    /// the first of them only: its result is kept when it is put back, however many steps and
    /// rewrites that took, and each later parent starts from that result.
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
        // An expression applied to an array places the same array under every reference it
        // makes, so a filter such as `x = 'a' OR x LIKE 'a.%'` reaches one encoded `x` from
        // several parents. This reuses the result of executing it for the first of them.
        let mut shared_results = SharedResults::default();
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
                if done_canonical && current_builder.is_none() {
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
                    Some(mut frame) => {
                        let _slot_idx = frame.slot_idx;
                        // Another parent of the tree will ask for the child this frame waited for.
                        if let Some(child) = frame.shared_child.take() {
                            shared_results.insert(child, current_array.clone());
                        }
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
                ensure_child_invariants(&current_array, &frame)?;
                // SAFETY: `current_array` was verified to match the slot's dtype and len.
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
                    ensure_child_invariants(&current_array, &frame)?;
                    // SAFETY: `current_array` was verified to match the slot's dtype and len.
                    // Reattaching it ensures parent kernels never observe a `None` slot.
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
            if current_builder.is_none() {
                match try_fuse(&mut stack, current_array, ctx)? {
                    Ok(driven) => {
                        current_array = driven;
                        child_rewritten = false;
                        continue;
                    }
                    Err(child) => current_array = child,
                }
            }

            // Another parent of the tree may already have executed this array, or may reach it
            // after this one.
            let mut keep_result_of = None;
            if current_builder.is_none()
                && let Some(frame) = stack.last()
                && shared_results.applies(&frame.parent_array, &current_array)
            {
                if let Some(result) = shared_results.get(&current_array) {
                    trace_op!(record_execute_slot_cached(
                        frame.slot_idx,
                        &frame.parent_array,
                        &result
                    ));
                    current_array = result;
                    child_rewritten = true;
                    continue;
                }
                // A frame that keeps the result of this array has already counted its parents.
                let kept_by_frame = frame
                    .shared_child
                    .as_ref()
                    .is_some_and(|child| ArrayRef::ptr_eq(child, &current_array));
                if kept_by_frame || shared_results.other_parents(&stack, &current_array) > 0 {
                    keep_result_of = Some(current_array.clone());
                }
            }

            let expected_len = current_array.len();
            let expected_dtype = current_array.dtype().clone();
            // Share the existing stats handle instead of cloning the set; uninitialised stats stay lazy.
            let stats = current_array.statistics().share_existing();
            let encoding_id = current_array.encoding_id();
            trace_op!(record_execute_encoding(&current_array));
            let result = current_array.execute_encoding_unchecked(ctx)?;
            let (array, step) = result.into_parts();
            match step {
                ExecutionStep::ExecuteSlot(i, done) => {
                    vortex_ensure_eq!(
                        array.len(),
                        expected_len,
                        "Result length mismatch for {:?}",
                        encoding_id
                    );
                    vortex_ensure_eq!(
                        array.dtype(),
                        &expected_dtype,
                        "Executed canonical dtype mismatch for {:?}",
                        encoding_id
                    );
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
                    if let Some(result) = shared_results.reuse_or_keep(&mut stack, &current_array) {
                        current_array = result;
                        child_rewritten = true;
                    }
                }
                ExecutionStep::ExecuteSpine(i, done) => {
                    vortex_ensure_eq!(
                        array.len(),
                        expected_len,
                        "Result length mismatch for {:?}",
                        encoding_id
                    );
                    vortex_ensure_eq!(
                        array.dtype(),
                        &expected_dtype,
                        "Executed canonical dtype mismatch for {:?}",
                        encoding_id
                    );
                    // On the way down, check everything about fusing this slot that does not need
                    // it executed. A slot that cannot fuse is an ordinary `ExecuteSlot`, so the
                    // way up spends nothing on it.
                    let fuse =
                        current_builder.is_none() && spine_can_fuse(&stack, &array, i, kernels);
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
                    if let Some(result) = shared_results.reuse_or_keep(&mut stack, &current_array) {
                        current_array = result;
                        child_rewritten = true;
                    }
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
                    if let Some(executed) = keep_result_of {
                        shared_results.insert(executed, current_array.clone());
                    }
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
    let Some(mut source) = child.block_source(ctx)? else {
        // Not a leaf yet: the child executes, and the op waits in its frame for the result. A
        // chain that starts below reaches it there, so whether it would start a program alone
        // is decided only over a leaf.
        stack.last_mut().vortex_expect("the op's frame").op = Some(op);
        return Ok(Err(child));
    };
    // An op that declines a program on its own still fuses under a fusing grandparent, or when
    // it overwrites the output that the source decodes into directly. The grandparent's frame
    // already says whether it has an op: it was built when this op's array reached it as a spine
    // child.
    let standalone = op.fuse_standalone(child.len())
        || stack.iter().rev().nth(1).is_some_and(|frame| frame.fuse)
        || (source.output_source().is_some() && overwrites_output(stack, &child, op.as_ref()));
    if !standalone {
        stack.last_mut().vortex_expect("the op's frame").fuse = false;
        return Ok(Err(child));
    }
    ensure_child_invariants(&child, stack.last().vortex_expect("the op's frame"))?;
    let mut chain = FusedChain::start(&child, source)?;
    // Release the leaf, so a buffer it owned is again the source's alone.
    drop(child);
    loop {
        let parent = stack.pop().vortex_expect("the op's frame").parent_array;
        let expected_len = parent.len();
        let expected_dtype = parent.dtype().clone();
        chain.push(&parent, op)?;
        let Some(next) = take_op(stack, chain.dtype(), ctx)? else {
            let driven = chain.drive(ctx)?;
            vortex_ensure_eq!(
                driven.len(),
                expected_len,
                "Fused chain result length mismatch"
            );
            vortex_ensure_eq!(
                driven.dtype(),
                &expected_dtype,
                "Fused chain result dtype mismatch"
            );
            return Ok(Ok(driven));
        };
        op = next;
    }
}

/// Whether `op`, of the parent on the top of the stack, overwrites each value of `child` in place.
fn overwrites_output(stack: &[StackFrame], child: &ArrayRef, op: &dyn BlockOp) -> bool {
    let parent = &stack.last().vortex_expect("the op's frame").parent_array;
    match (fusable_ptype(child), fusable_ptype(parent)) {
        (Some(from), Some(to)) => overwrites_in_place(op, from.into(), to.into()),
        _ => false,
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
        shared_child: None,
    });
    Ok((optimizer.optimize_array(&child)?, None))
}

/// The results of executing arrays that several parents of one execution's tree hold.
#[derive(Default)]
struct SharedResults {
    /// The results, keyed by what identifies the executed array. The key keeps that alive, so
    /// that no other array can take its address.
    executed: HashMap<SharedKey, ArrayRef>,
    /// For each array of the tree, by address, the parents that have not yet reached it.
    ///
    /// Counted once, when execution first meets a shared array. Addresses hold no reference, so
    /// counting cannot make an array shared. An array built after the count has none, so its
    /// result is not kept.
    remaining_parents: Option<HashMap<usize, usize>>,
}

impl SharedResults {
    /// Whether `array`, about to execute for `parent`, may have its result reused.
    ///
    /// An expression places the same array under each of its references, and a filter pushed
    /// below it places the array under each pushed-down filter, so only those parents look for an
    /// array that another parent also holds. Checking every parent would cost each execution of
    /// an array that its caller keeps, where every array is shared.
    fn applies(&self, parent: &ArrayRef, array: &ArrayRef) -> bool {
        (parent.is::<ScalarFn>() || parent.is::<Filter>())
            && (array.is_shared() || is_repeated_filter(array))
    }

    /// Starts on `child`, which was just detached from the parent on top of `stack`.
    ///
    /// Returns the result of executing the same array for an earlier parent, if it was kept.
    /// Otherwise, if another parent of the tree will ask for the array, marks the frame so that
    /// the result is kept when the child is put back. A child takes more than one step when it
    /// executes its own children first, or when a kernel rewrites it, and neither is a step whose
    /// result [`Self::insert`] sees on its own.
    fn reuse_or_keep(&mut self, stack: &mut [StackFrame], child: &ArrayRef) -> Option<ArrayRef> {
        let frame = stack.last()?;
        // A child that needs no execution has nothing to reuse, and counting the parents of the
        // tree for it would cost every expression over canonical arrays.
        if (frame.done)(child) || AnyCanonical::matches(child) {
            return None;
        }
        if !self.applies(&frame.parent_array, child) {
            return None;
        }
        if let Some(result) = self.get(child) {
            trace_op!(record_execute_slot_cached(
                frame.slot_idx,
                &frame.parent_array,
                &result
            ));
            return Some(result);
        }
        if self.asked_again(stack, child) {
            stack.last_mut()?.shared_child = Some(child.clone());
        }
        None
    }

    /// Whether a parent of the tree, other than the one on top of `stack` that `array` was
    /// detached from, will ask for `array`.
    fn asked_again(&mut self, stack: &[StackFrame], array: &ArrayRef) -> bool {
        if array.is_shared() && self.other_parents(stack, array) > 0 {
            return true;
        }
        // The other filters of the same array by the same mask are arrays of their own, so they
        // show as other parents of the array they filter. One of those parents is `array`.
        if !is_repeated_filter(array) {
            return false;
        }
        let Some((filtered, _)) = filter_parts(array) else {
            return false;
        };
        let remaining = self.remaining_parents.get_or_insert_with(|| {
            count_parents(stack.iter().map(|frame| &frame.parent_array).chain([array]))
        });
        remaining
            .get(&filtered.addr())
            .is_some_and(|&parents| parents > 1)
    }

    fn get(&self, array: &ArrayRef) -> Option<ArrayRef> {
        if self.executed.is_empty() {
            return None;
        }
        self.executed.get(&SharedKey::of(array)).cloned()
    }

    fn insert(&mut self, executed: ArrayRef, result: ArrayRef) {
        self.executed.insert(SharedKey::of(&executed), result);
    }

    /// The parents of the tree that still hold `array`, other than the suspended parent on top of
    /// `stack`, from which `array` was detached.
    ///
    /// When the other owners are outside the tree, such as a caller that keeps the array, a kept
    /// result would only be shared, and its parent could no longer decode into it in place.
    fn other_parents(&mut self, stack: &[StackFrame], array: &ArrayRef) -> usize {
        let addr = array.addr();
        let Some(remaining) = &mut self.remaining_parents else {
            // Every other array of the tree hangs below a suspended parent or `array` itself. The
            // edge from the parent on top of `stack` to `array` was detached, so it is not
            // counted.
            let roots = stack.iter().map(|frame| &frame.parent_array).chain([array]);
            let remaining = count_parents(roots);
            let others = remaining.get(&addr).copied().unwrap_or(0);
            self.remaining_parents = Some(remaining);
            return others;
        };
        remaining.get_mut(&addr).map_or(0, |count| {
            *count = count.saturating_sub(1);
            *count
        })
    }
}

/// What identifies an array whose result several parents of a tree can share.
///
/// An array is identified by its address. A filter is identified by the array it filters and by
/// its mask's values, both by address: a filter pushed below an expression becomes one filter for
/// each reference the expression makes to an array, and those are separate arrays that compute
/// the same result.
enum SharedKey {
    Array(ArrayByPtr),
    Filter(ArrayByPtr, MaskValuesRef),
}

impl SharedKey {
    fn of(array: &ArrayRef) -> Self {
        match filter_parts(array) {
            Some((filtered, mask)) => Self::Filter(ArrayByPtr(filtered.clone()), Arc::clone(mask)),
            None => Self::Array(ArrayByPtr(array.clone())),
        }
    }
}

impl PartialEq for SharedKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Array(array), Self::Array(other)) => array == other,
            (Self::Filter(filtered, mask), Self::Filter(other, other_mask)) => {
                filtered == other && Arc::ptr_eq(mask, other_mask)
            }
            _ => false,
        }
    }
}

impl Eq for SharedKey {}

impl Hash for SharedKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Array(array) => array.hash(state),
            Self::Filter(filtered, mask) => {
                filtered.hash(state);
                Arc::as_ptr(mask).hash(state);
            }
        }
    }
}

/// The array that `filter` filters and the values of its mask, if `filter` is a filter whose
/// mask selects some rows and not all of them.
fn filter_parts(filter: &ArrayRef) -> Option<(&ArrayRef, &MaskValuesRef)> {
    let Mask::Values(mask) = filter.as_opt::<Filter>()?.data().filter_mask() else {
        return None;
    };
    Some((filter.slots().first()?.as_ref()?, mask))
}

/// Whether `array` is a filter that may be one of several filters of one array by one mask: both
/// the array it filters and its mask's values have another owner.
fn is_repeated_filter(array: &ArrayRef) -> bool {
    filter_parts(array)
        .is_some_and(|(filtered, mask)| filtered.is_shared() && Arc::strong_count(mask) > 1)
}

/// How many slots of the trees below `roots` hold each array, by address. Each array's own slots
/// are counted once, however many parents hold it.
fn count_parents<'a>(roots: impl Iterator<Item = &'a ArrayRef>) -> HashMap<usize, usize> {
    let mut parents: HashMap<usize, usize> = HashMap::new();
    let mut visited: HashSet<usize> = HashSet::new();
    let mut unvisited: Vec<&ArrayRef> = roots.collect();
    while let Some(array) = unvisited.pop() {
        if !visited.insert(array.addr()) {
            continue;
        }
        for child in array.slots().iter().flatten() {
            *parents.entry(child.addr()).or_default() += 1;
            unvisited.push(child);
        }
    }
    parents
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
    /// The child this frame waits for, as it was when the frame was pushed, if another parent of
    /// the tree will ask for it too. Its result is kept when it is put back.
    shared_child: Option<ArrayRef>,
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
    execute: Arc<ExecuteKernels>,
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
    #[cfg(debug_assertions)]
    id: usize,
    #[cfg(debug_assertions)]
    ops: Vec<String>,
}

impl ExecutionCtx {
    /// The `execute` registered for the encoding `id`, if any. See
    /// [`ArrayKernels::register_execute`](crate::optimizer::kernels::ArrayKernels::register_execute).
    pub(crate) fn registered_execute(&self, id: ArrayId) -> Option<ExecuteFn> {
        self.kernels.execute.get(id.index()).copied().flatten()
    }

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
            execute: session_kernels.execute_snapshot(),
        });
        drop(session_kernels);
        Self {
            session,
            allocator: OnceLock::new(),
            kernels,
            aggregate_kernels: OnceLock::new(),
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

        let expected_len = array.len();
        let expected_dtype = array.dtype().clone();
        let encoding_id = array.encoding_id();
        let result = array.execute_encoding(ctx)?;
        let (array, step) = result.into_parts();
        match step {
            ExecutionStep::Done => {
                vortex_ensure_eq!(
                    array.len(),
                    expected_len,
                    "Result length mismatch for {:?}",
                    encoding_id
                );
                vortex_ensure_eq!(
                    array.dtype(),
                    &expected_dtype,
                    "Executed canonical dtype mismatch for {:?}",
                    encoding_id
                );
                trace_op!(record_execute_done(&array));
                Ok(array)
            }
            ExecutionStep::ExecuteSlot(i, _) | ExecutionStep::ExecuteSpine(i, _) => {
                vortex_ensure_eq!(
                    array.len(),
                    expected_len,
                    "Result length mismatch for {:?}",
                    encoding_id
                );
                vortex_ensure_eq!(
                    array.dtype(),
                    &expected_dtype,
                    "Executed canonical dtype mismatch for {:?}",
                    encoding_id
                );
                let child = array.slots()[i].clone().vortex_expect("valid slot index");
                let child_len = child.len();
                let child_dtype = child.dtype().clone();
                let executed_child = child.execute::<ArrayRef>(ctx)?;
                vortex_ensure_eq!(
                    executed_child.dtype(),
                    &child_dtype,
                    "child dtype changed during execution"
                );
                vortex_ensure_eq!(
                    executed_child.len(),
                    child_len,
                    "child len changed during execution"
                );
                // SAFETY: `executed_child` was verified to preserve `child_dtype` and `child_len`.
                unsafe { array.with_slot(i, executed_child) }
            }
            ExecutionStep::AppendChild(_) => {
                // Single-step: build the entire parent via the builder path.
                trace_op!(record_builder_start(&array));
                let builder = builder_with_capacity_in(array.dtype(), array.len(), ctx.allocator());
                let mut builder = execute_into_builder(array, builder, ctx)?;
                let output = builder.finish();
                vortex_ensure_eq!(
                    output.len(),
                    expected_len,
                    "Result length mismatch for {:?}",
                    encoding_id
                );
                vortex_ensure_eq!(
                    output.dtype(),
                    &expected_dtype,
                    "Executed canonical dtype mismatch for {:?}",
                    encoding_id
                );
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

fn ensure_child_invariants(child: &ArrayRef, frame: &StackFrame) -> VortexResult<()> {
    vortex_ensure_eq!(
        child.dtype(),
        &frame.original_dtype,
        "child dtype changed during execution"
    );
    vortex_ensure_eq!(
        child.len(),
        frame.original_len,
        "child len changed during execution"
    );
    Ok(())
}

/// Pop a stack frame, restoring the parent with the finished child in its slot.
fn pop_frame(
    frame: StackFrame,
    child: ArrayRef,
) -> VortexResult<(ArrayRef, Option<Box<dyn ArrayBuilder>>)> {
    ensure_child_invariants(&child, &frame)?;
    // SAFETY: `child` was verified to match the slot's original dtype and length.
    let parent_array = unsafe { frame.parent_array.put_slot_unchecked(frame.slot_idx, child) }?;
    Ok((parent_array, frame.parent_builder))
}

fn finalize_done(
    result: ArrayRef,
    mut builder: Option<Box<dyn ArrayBuilder>>,
    expected_len: usize,
    expected_dtype: DType,
    stats: ArrayStats,
    encoding_id: ArrayId,
) -> VortexResult<(ArrayRef, Option<Box<dyn ArrayBuilder>>)> {
    let output = if let Some(mut builder) = builder.take() {
        builder.finish()
    } else {
        result
    };

    vortex_ensure_eq!(
        output.len(),
        expected_len,
        "Result length mismatch for {:?}",
        encoding_id
    );
    vortex_ensure_eq!(
        output.dtype(),
        &expected_dtype,
        "Executed canonical dtype mismatch for {:?}",
        encoding_id
    );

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
mod tests;
