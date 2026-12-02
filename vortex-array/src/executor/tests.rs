// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
use crate::Canonical;
use crate::EqMode;
use crate::VTable;
use crate::VortexSessionExecute;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::ArrayView;
use crate::array::EmptyArrayData;
use crate::array::vtable::NotSupported;
use crate::array::vtable::ValidityChild;
use crate::array::vtable::ValidityVTable;
use crate::array::vtable::ValidityVTableFromChild;
use crate::array::vtable::with_empty_buffers;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::DictArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::assert_arrays_eq;
use crate::buffer::BufferHandle;
use crate::builtins::ArrayBuiltins;
use crate::kernel::ExecuteParentKernel;
use crate::memory::BufferAllocatorRef;
use crate::memory::MemorySession;
use crate::memory::MemorySessionExt;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::kernels::ExecuteParentFn;
use crate::optimizer::kernels::KernelSession;
use crate::optimizer::kernels::execute_parent_key;
use crate::scalar_fn::builtin::operators::BooleanOperator;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::session::ArraySession;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProviderExt;
use crate::test_harness::trace::TraceOptions;
use crate::test_harness::trace::TraceResolution;
use crate::test_harness::trace::trace_op_with;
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
struct TestChild;

impl ValidityVTable<TestChild> for TestChild {
    fn validity(array: ArrayView<'_, TestChild>) -> VortexResult<Validity> {
        array.data().values.validity()
    }
}

impl VTable for TestChild {
    type TypedArrayData = TestValuesData;
    type OperationsVTable = NotSupported;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.test.executor-test-child");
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
        vortex_ensure!(slots.is_empty(), "TestChild must not have slots");
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("TestChild buffer index {idx} out of bounds")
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
        vortex_panic!("TestChild slot index {idx} out of bounds")
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(array.data().values.clone()))
    }
}

fn test_child(values: PrimitiveArray) -> VortexResult<ArrayRef> {
    let dtype = values.dtype().clone();
    let len = values.len();
    Ok(Array::try_from_parts(ArrayParts::new(
        TestChild,
        dtype,
        len,
        TestValuesData { values },
        ArraySlots::new(),
    ))?
    .into_array())
}

/// Parent with 1 or 2 child slots:
/// - 1 slot: suspends via `ExecuteSlot(0)` without a builder and returns the executed child.
/// - 2 slots: appends slot 0 into the builder, suspends via `ExecuteSlot(1)` with an active
///   `parent_builder`, then appends slot 1 and finishes the builder.
#[derive(Clone, Debug)]
struct TestParent;

impl ValidityChild<TestParent> for TestParent {
    fn validity_child(array: ArrayView<'_, TestParent>) -> ArrayRef {
        array
            .slots()
            .last()
            .and_then(Option::clone)
            .vortex_expect("TestParent child slot must be present")
    }
}

impl VTable for TestParent {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = NotSupported;
    type ValidityVTable = ValidityVTableFromChild;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.test.executor-test-parent");
        *ID
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(slots.len(), 1 | 2),
            "TestParent expects 1 or 2 slots"
        );
        let mut total_len = 0;
        for slot in slots {
            let Some(child) = slot else {
                vortex_bail!("TestParent child slot is missing");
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
        vortex_panic!("TestParent buffer index {idx} out of bounds")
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
            _ => vortex_panic!("TestParent slot index {idx} out of bounds"),
        }
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        if array.slots().len() == 1 {
            let child = array.slots()[0]
                .as_ref()
                .vortex_expect("TestParent child slot must be present");
            if !child.is::<Primitive>() {
                return Ok(ExecutionResult::execute_slot::<Primitive>(array, 0));
            }
            return Ok(ExecutionResult::done(child.clone()));
        }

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

impl ExecuteParentKernel<TestChild> for ForbiddenBuilderParentKernel {
    type Parent = TestParent;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, TestChild>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Decline Step 2b before AppendChild(0) runs; any call after slot 0 is taken proves
        // Step 2a fired while frame.parent_builder was active.
        if parent.slots()[0].is_some() {
            return Ok(None);
        }
        self.called.store(true, Ordering::SeqCst);
        Ok(Some(
            PrimitiveArray::from_iter(0..i32::try_from(parent.len()).vortex_expect("len"))
                .into_array(),
        ))
    }
}

#[test]
fn test_stack_execute_parent_skips_when_parent_builder_is_active() -> VortexResult<()> {
    let called = Arc::new(AtomicBool::new(false));
    let session = VortexSession::empty().with::<ArraySession>();
    session.kernels().register_execute_parent_kernel(
        TestParent.id(),
        TestChild,
        ForbiddenBuilderParentKernel {
            called: Arc::clone(&called),
        },
    );
    let mut ctx = session.create_execution_ctx();

    let first = PrimitiveArray::from_iter([10i32, 20]).into_array();
    let second = test_child(PrimitiveArray::from_iter([30i32, 40]))?;
    let parent = Array::try_from_parts(ArrayParts::new(
        TestParent,
        first.dtype().clone(),
        first.len() + second.len(),
        EmptyArrayData,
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

#[derive(Debug)]
struct InspectSlotParentKernel {
    seen_once: AtomicBool,
    called: Arc<AtomicBool>,
    rewrite_to: Option<PrimitiveArray>,
}

impl ExecuteParentKernel<TestChild> for InspectSlotParentKernel {
    type Parent = TestParent;

    fn execute_parent(
        &self,
        array: ArrayView<'_, TestChild>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Decline the initial Step 2b probe so TestParent suspends via ExecuteSlot(0), then
        // verify the Step 2a probe observes the child slot reattached.
        if !self.seen_once.swap(true, Ordering::Relaxed) {
            return Ok(None);
        }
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
fn test_stack_execute_parent_reattaches_slot_before_kernel(
    #[case] rewrite_to: Option<PrimitiveArray>,
    #[case] expected: PrimitiveArray,
) -> VortexResult<()> {
    let called = Arc::new(AtomicBool::new(false));
    let session = VortexSession::empty().with::<ArraySession>();
    session.kernels().register_execute_parent_kernel(
        TestParent.id(),
        TestChild,
        InspectSlotParentKernel {
            seen_once: AtomicBool::new(false),
            called: Arc::clone(&called),
            rewrite_to,
        },
    );
    let mut ctx = session.create_execution_ctx();

    let child = test_child(PrimitiveArray::from_option_iter([
        Some(1i32),
        None,
        Some(3),
    ]))?;
    let parent = Array::try_from_parts(ArrayParts::new(
        TestParent,
        child.dtype().clone(),
        child.len(),
        EmptyArrayData,
        smallvec![Some(child)],
    ))?
    .into_array();
    parent
        .statistics()
        .set(Stat::NullCount, Precision::exact(1u64));

    let output = parent.execute::<PrimitiveArray>(&mut ctx)?;
    assert!(
        called.load(Ordering::SeqCst),
        "stack_execute_parent kernel should have been invoked"
    );
    assert_eq!(
        output.statistics().get_as::<u64>(Stat::NullCount),
        Precision::exact(1u64)
    );
    assert_arrays_eq!(output, expected, &mut ctx);
    Ok(())
}

fn single_child_parent(child: ArrayRef) -> VortexResult<ArrayRef> {
    Ok(Array::try_from_parts(ArrayParts::new(
        TestParent,
        child.dtype().clone(),
        child.len(),
        EmptyArrayData,
        smallvec![Some(child)],
    ))?
    .into_array())
}

/// An optimized dictionary, which executes into a new primitive array each time.
fn dictionary(session: &VortexSession) -> VortexResult<ArrayRef> {
    DictArray::try_new(
        PrimitiveArray::from_iter([0u8, 1, 0]).into_array(),
        PrimitiveArray::from_iter([10i32, 20]).into_array(),
    )?
    .into_array()
    .optimize_ctx(session)
}

#[test]
fn canonical_cache_canonicalizes_a_shared_array_once() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    // The test keeps `array`, so every execution of it reaches a shared array.
    let array = dictionary(&session)?;
    let cache = CanonicalCache::default();

    // As the child a parent executes, then as the root of another context and the child of a
    // third.
    let mut ctx = session
        .create_execution_ctx()
        .with_canonical_cache(cache.clone());
    let first = ArrayRef::from(single_child_parent(array.clone())?.execute::<Canonical>(&mut ctx)?);
    let mut ctx = session
        .create_execution_ctx()
        .with_canonical_cache(cache.clone());
    let second = ArrayRef::from(array.clone().execute::<Canonical>(&mut ctx)?);
    let mut ctx = session
        .create_execution_ctx()
        .with_canonical_cache(cache.clone());
    let third = ArrayRef::from(single_child_parent(array.clone())?.execute::<Canonical>(&mut ctx)?);

    assert!(ArrayRef::ptr_eq(&first, &second));
    assert!(ArrayRef::ptr_eq(&first, &third));
    assert!(
        cache
            .get(&array)
            .is_some_and(|cached| ArrayRef::ptr_eq(&cached, &first))
    );
    assert_arrays_eq!(first, PrimitiveArray::from_iter([10i32, 20, 10]), &mut ctx);
    Ok(())
}

#[test]
fn canonical_cache_ignores_arrays_held_once() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    let mut ctx = session.create_execution_ctx();

    dictionary(&session)?.execute::<Canonical>(&mut ctx)?;

    assert_eq!(ctx.canonical_cache().len(), 0);
    Ok(())
}

/// The cache keeps only canonical forms of live arrays: once an array is dropped, inserting
/// enough other entries prunes its entry.
#[test]
fn canonical_cache_prunes_dropped_arrays() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    let mut ctx = session.create_execution_ctx();
    for _ in 0..1000 {
        // Shared while it executes, then dropped.
        let array = dictionary(&session)?;
        array.clone().execute::<Canonical>(&mut ctx)?;
        drop(array);
    }
    assert!(
        ctx.canonical_cache().len() <= 128,
        "{:?}",
        ctx.canonical_cache()
    );
    Ok(())
}

/// `x > 1 AND x < 3`, with both comparisons over the same `x`.
fn in_range(x: &ArrayRef) -> VortexResult<ArrayRef> {
    let len = x.len();
    let lower = x.compare(
        ConstantArray::new(1i32, len).into_array(),
        CompareOperator::Gt,
        CompareMode::TOTAL_ORDER,
    )?;
    let upper = x.compare(
        ConstantArray::new(3i32, len).into_array(),
        CompareOperator::Lt,
        CompareMode::TOTAL_ORDER,
    )?;
    lower.boolean(upper, BooleanOperator::And)
}

/// An array that several scalar functions of one expression reference, and that no kernel serves,
/// executes once.
#[test]
fn array_under_several_references_executes_once() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    let predicate = in_range(&test_child(PrimitiveArray::from_iter([1i32, 2, 3]))?)?;

    let traced = trace_op_with(
        TraceOptions {
            resolution: TraceResolution::Attempts,
        },
        || predicate.execute::<BoolArray>(&mut session.create_execution_ctx()),
    )?;

    let trace = traced.trace.to_string();
    let executions = trace
        .lines()
        .filter(|line| {
            line.trim_start()
                .starts_with("execute encoding=vortex.test.executor-test-child")
        })
        .count();
    assert_eq!(executions, 1, "{trace}");
    assert_arrays_eq!(
        traced.output,
        BoolArray::from_iter([false, true, false]),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

/// Detaching the slots of a tree the caller keeps copies its nodes, which does not make them
/// shared between references: only the kept root and the array that several references hold are
/// stored.
#[test]
fn canonical_cache_stores_only_arrays_shared_between_references() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    let x = test_child(PrimitiveArray::from_iter([1i32, 2, 3]))?;
    let predicate = in_range(&x)?.boolean(in_range(&x)?, BooleanOperator::Or)?;
    drop(x);
    let mut ctx = session.create_execution_ctx();

    predicate.clone().execute::<BoolArray>(&mut ctx)?;

    assert!(ctx.canonical_cache().get(&predicate).is_some());
    assert_eq!(
        ctx.canonical_cache().len(),
        2,
        "{:?}",
        ctx.canonical_cache()
    );
    Ok(())
}

/// A parent's kernel for the encoding of a shared child runs instead of the cache, whether or not
/// the child's canonical form is already stored.
#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn canonical_cache_runs_parent_kernels_first(#[case] cached: bool) -> VortexResult<()> {
    let called = Arc::new(AtomicBool::new(false));
    let rewritten = PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)]);
    let session = VortexSession::empty().with::<ArraySession>();
    session.kernels().register_execute_parent_kernel(
        TestParent.id(),
        TestChild,
        InspectSlotParentKernel {
            seen_once: AtomicBool::new(false),
            called: Arc::clone(&called),
            rewrite_to: Some(rewritten.clone()),
        },
    );
    let child = test_child(PrimitiveArray::from_option_iter([
        Some(1i32),
        None,
        Some(3),
    ]))?;
    let mut ctx = session.create_execution_ctx();
    if cached {
        child.clone().execute::<Canonical>(&mut ctx)?;
    }

    let output = single_child_parent(child.clone())?.execute::<PrimitiveArray>(&mut ctx)?;

    assert!(called.load(Ordering::SeqCst));
    assert_eq!(ctx.canonical_cache().get(&child).is_some(), cached);
    assert_arrays_eq!(output, rewritten, &mut ctx);
    Ok(())
}
