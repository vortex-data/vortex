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
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProviderExt;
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
fn test_stack_execute_parent_skips_when_parent_builder_is_active() -> VortexResult<()> {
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
fn test_stack_execute_parent_reattaches_slot_before_kernel(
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
