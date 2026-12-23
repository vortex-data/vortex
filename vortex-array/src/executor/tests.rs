// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Formatter;
use std::hash::Hasher;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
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
use crate::array::EmptyArrayData;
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
use crate::builtins::ArrayBuiltins;
use crate::kernel::ExecuteParentKernel;
use crate::memory::BufferAllocatorRef;
use crate::memory::MemorySession;
use crate::memory::MemorySessionExt;
use crate::optimizer::kernels::ExecuteParentFn;
use crate::optimizer::kernels::KernelSession;
use crate::optimizer::kernels::execute_parent_key;
use crate::scalar::NumericOperator;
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

#[derive(Clone, Debug)]
struct BadExecuteData {
    declared_dtype: DType,
    declared_len: usize,
    returned: ArrayRef,
}

impl Display for BadExecuteData {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("bad-execute")
    }
}

impl ArrayHash for BadExecuteData {
    fn array_hash<H: Hasher>(&self, state: &mut H, eq_mode: EqMode) {
        self.returned.array_hash(state, eq_mode);
    }
}

impl ArrayEq for BadExecuteData {
    fn array_eq(&self, other: &Self, eq_mode: EqMode) -> bool {
        self.declared_dtype == other.declared_dtype
            && self.declared_len == other.declared_len
            && self.returned.array_eq(&other.returned, eq_mode)
    }
}

#[derive(Clone, Debug)]
struct BadExecuteEncoding;

impl ValidityVTable<BadExecuteEncoding> for BadExecuteEncoding {
    fn validity(array: ArrayView<'_, BadExecuteEncoding>) -> VortexResult<Validity> {
        Ok(Validity::from(array.dtype().nullability()))
    }
}

impl VTable for BadExecuteEncoding {
    type TypedArrayData = BadExecuteData;
    type OperationsVTable = NotSupported;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.test.bad-execute-encoding");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(&data.declared_dtype, dtype);
        vortex_ensure_eq!(data.declared_len, len);
        vortex_ensure!(slots.is_empty(), "BadExecuteEncoding must not have slots");
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("BadExecuteEncoding buffer index {idx} out of bounds")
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
        vortex_panic!("BadExecuteEncoding slot index {idx} out of bounds")
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(array.data().returned.clone()))
    }
}

fn bad_execute_array(
    declared_dtype: DType,
    declared_len: usize,
    returned: ArrayRef,
) -> VortexResult<ArrayRef> {
    Ok(Array::try_from_parts(ArrayParts::new(
        BadExecuteEncoding,
        declared_dtype.clone(),
        declared_len,
        BadExecuteData {
            declared_dtype,
            declared_len,
            returned,
        },
        ArraySlots::new(),
    ))?
    .into_array())
}

#[test]
fn executor_rejects_mismatched_dtype_and_len_from_execute() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let non_null_i32 = DType::from(crate::dtype::PType::I32);

    let wrong_dtype = bad_execute_array(
        non_null_i32.clone(),
        2,
        PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array(),
    )?;
    assert!(
        wrong_dtype
            .clone()
            .execute_until::<AnyCanonical>(&mut ctx)
            .is_err()
    );
    assert!(wrong_dtype.clone().execute::<ArrayRef>(&mut ctx).is_err());

    let parent_with_wrong_dtype = Array::try_from_parts(ArrayParts::new(
        TestParent,
        non_null_i32.clone(),
        2,
        EmptyArrayData,
        smallvec![Some(wrong_dtype)],
    ))?
    .into_array();
    assert!(
        parent_with_wrong_dtype
            .clone()
            .execute_until::<AnyCanonical>(&mut ctx)
            .is_err()
    );
    assert!(
        parent_with_wrong_dtype
            .execute::<ArrayRef>(&mut ctx)
            .is_err()
    );

    let wrong_len = bad_execute_array(
        non_null_i32.clone(),
        2,
        PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
    )?;
    assert!(
        wrong_len
            .clone()
            .execute_until::<AnyCanonical>(&mut ctx)
            .is_err()
    );
    assert!(wrong_len.clone().execute::<ArrayRef>(&mut ctx).is_err());

    let parent_with_wrong_len = Array::try_from_parts(ArrayParts::new(
        TestParent,
        non_null_i32,
        2,
        EmptyArrayData,
        smallvec![Some(wrong_len)],
    ))?
    .into_array();
    assert!(
        parent_with_wrong_len
            .execute_until::<AnyCanonical>(&mut ctx)
            .is_err()
    );
    Ok(())
}

#[derive(Debug)]
struct MismatchedParentKernel {
    replacement: ArrayRef,
}

impl ExecuteParentKernel<TestChild> for MismatchedParentKernel {
    type Parent = TestParent;

    fn execute_parent(
        &self,
        _array: ArrayView<'_, TestChild>,
        _parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(self.replacement.clone()))
    }
}

#[test]
fn executor_rejects_mismatched_dtype_and_len_from_execute_parent() -> VortexResult<()> {
    for replacement in [
        PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array(),
        PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
    ] {
        let session = VortexSession::empty().with::<ArraySession>();
        session.kernels().register_execute_parent_kernel(
            TestParent.id(),
            TestChild,
            MismatchedParentKernel { replacement },
        );
        let mut ctx = session.create_execution_ctx();
        let child = test_child(PrimitiveArray::from_iter([1i32, 2]))?;
        let parent = Array::try_from_parts(ArrayParts::new(
            TestParent,
            child.dtype().clone(),
            child.len(),
            EmptyArrayData,
            smallvec![Some(child)],
        ))?
        .into_array();
        assert!(
            parent
                .clone()
                .execute_until::<AnyCanonical>(&mut ctx)
                .is_err()
        );
        assert!(parent.execute::<ArrayRef>(&mut ctx).is_err());
    }
    Ok(())
}

/// Filters a [`TestChild`] by filtering the values it holds, and counts how often it runs.
#[derive(Debug)]
struct CountingFilterKernel {
    calls: Arc<AtomicUsize>,
}

impl ExecuteParentKernel<TestChild> for CountingFilterKernel {
    type Parent = Filter;

    fn execute_parent(
        &self,
        array: ArrayView<'_, TestChild>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let values = array.data().values.clone().into_array();
        Ok(Some(values.filter(parent.filter_mask().clone())?))
    }
}

/// A session whose kernel filters a [`TestChild`], with the count of that kernel's runs.
fn counting_filter_session() -> (VortexSession, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let session = VortexSession::empty().with::<ArraySession>();
    session.kernels().register_execute_parent_kernel(
        Filter.id(),
        TestChild,
        CountingFilterKernel {
            calls: Arc::clone(&calls),
        },
    );
    (session, calls)
}

/// `values + values`, where both operands are the same array.
fn doubled(values: &ArrayRef) -> VortexResult<ArrayRef> {
    values.numeric(values.clone(), NumericOperator::Add)
}

/// A filter pushed below an expression gives each reference to an array a filter of its own, by
/// the same mask. The kernel rewrites the first of them, and the other reuses its result.
#[test]
fn filter_pushed_below_two_references_runs_its_kernel_once() -> VortexResult<()> {
    let (session, calls) = counting_filter_session();
    let mut ctx = session.create_execution_ctx();
    let values = PrimitiveArray::from_iter(0i32..16);
    let child = test_child(values.clone())?;
    let mask = Mask::from_iter((0..16).map(|row| row % 2 == 0));

    let output = doubled(&child)?
        .filter(mask.clone())?
        .execute::<PrimitiveArray>(&mut ctx)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let expected = doubled(&values.into_array())?.filter(mask)?;
    assert_arrays_eq!(output, expected, &mut ctx);
    Ok(())
}

/// One filter that two references hold is a child that takes more than one step: the kernel
/// rewrites it, and the rewritten array then executes. The second reference reuses the result.
#[test]
fn filter_held_by_two_references_runs_its_kernel_once() -> VortexResult<()> {
    let (session, calls) = counting_filter_session();
    let mut ctx = session.create_execution_ctx();
    let values = PrimitiveArray::from_iter(0i32..16);
    let child = test_child(values.clone())?;
    let mask = Mask::from_iter((0..16).map(|row| row % 2 == 0));

    let output = doubled(&child.filter(mask.clone())?)?.execute::<PrimitiveArray>(&mut ctx)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let expected = doubled(&values.into_array().filter(mask)?)?;
    assert_arrays_eq!(output, expected, &mut ctx);
    Ok(())
}

/// Without a kernel, a filter that two references hold executes the array it filters before it
/// filters it. That array is executed for the first reference only.
#[test]
fn filter_held_by_two_references_executes_its_child_once() -> VortexResult<()> {
    let session = VortexSession::empty().with::<ArraySession>();
    let mut ctx = session.create_execution_ctx();
    let values = PrimitiveArray::from_iter(0i32..16);
    let child = test_child(values.clone())?;
    let mask = Mask::from_iter((0..16).map(|row| row % 2 == 0));

    let traced = trace_op_with(
        TraceOptions {
            resolution: TraceResolution::Attempts,
        },
        || doubled(&child.filter(mask.clone())?)?.execute::<PrimitiveArray>(&mut ctx),
    )?;

    let trace = traced.trace.to_string();
    let child_executions = trace
        .lines()
        .filter(|line| {
            line.trim_start()
                .starts_with("execute encoding=vortex.test.executor-test-child")
        })
        .count();
    assert_eq!(child_executions, 1, "{trace}");
    let expected = doubled(&values.into_array().filter(mask)?)?;
    assert_arrays_eq!(traced.output, expected, &mut ctx);
    Ok(())
}

/// Filters of one array are the same filter only when they share their mask, so the kernel runs
/// once for each mask.
#[rstest]
#[case::same_mask(true, 1)]
#[case::different_masks(false, 2)]
fn filter_kernel_runs_once_for_each_mask_of_an_array(
    #[case] same_mask: bool,
    #[case] expected_calls: usize,
) -> VortexResult<()> {
    let (session, calls) = counting_filter_session();
    let mut ctx = session.create_execution_ctx();
    let values = PrimitiveArray::from_iter(0i32..16);
    let child = test_child(values.clone())?;
    let first = Mask::from_iter((0..16).map(|row| row % 2 == 0));
    let second = if same_mask {
        first.clone()
    } else {
        Mask::from_iter((0..16).map(|row| row % 2 == 1))
    };
    let sum_of_filters = |values: &ArrayRef| -> VortexResult<ArrayRef> {
        let left = values.filter(first.clone())?;
        left.numeric(values.filter(second.clone())?, NumericOperator::Add)
    };

    let output = sum_of_filters(&child)?.execute::<PrimitiveArray>(&mut ctx)?;

    assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
    let expected = sum_of_filters(&values.into_array())?;
    assert_arrays_eq!(output, expected, &mut ctx);
    Ok(())
}
