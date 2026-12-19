// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed array wrappers: [`ArrayData<V>`] (heap-allocated), [`Array<V>`] (typed handle),
//! and [`ArrayView<V>`] (lightweight borrow).
//!
//! Encoding implementors normally construct arrays through [`ArrayParts`] and
//! [`Array::try_from_parts`]. Compute and serialization code should accept [`ArrayRef`] when it can
//! operate over any encoding, and downcast to [`Array<V>`] or [`ArrayView<V>`] only when it needs
//! encoding-specific state.

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::ops::DerefMut;
use std::sync::Arc;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArraySlots;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayDataRef;
use crate::array::ArrayId;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::drop_guard::DropDepthGuard;
use crate::dtype::DType;
use crate::optimizer::OptimizedState;
use crate::scalar::Scalar;
use crate::stats::ArrayStats;
use crate::stats::StatsSet;
use crate::stats::StatsSetRef;
use crate::validity::Validity;

/// The combined allocation behind [`ArrayRef`].
///
/// Stores common metadata (len, dtype, encoding_id, slots, stats) together with the
/// encoding-specific `data` (a concrete [`ArrayData<V>`] erased to `dyn DynArrayData`).
///
/// `ArrayRef` stores `Arc<ArrayInner<dyn DynArrayData>>` — a single 16-byte fat pointer.
/// Metadata is accessed via `self.0.*` (a normal struct field read through the Arc),
/// while encoding-specific methods go through `self.0.data` (vtable dispatch).
pub(crate) struct ArrayInner<D: ?Sized> {
    pub(crate) len: usize,
    pub(crate) encoding_id: ArrayId,
    pub(crate) dtype: DType,
    pub(crate) slots: Slots,
    pub(crate) stats: ArrayStats,
    pub(crate) optimized: OptimizedState,
    pub(crate) data: D, // must be last for unsized coercion
}

/// The children of an array node, in slot order.
///
/// Drops iteratively, so a lazy tree deeper than the thread's stack allows, such as a chain of
/// thousands of nested scalar functions, still drops. A child that another owner holds is left to
/// that owner, so only uniquely held subtrees are walked here.
#[derive(Clone, Default)]
pub(crate) struct Slots(ManuallyDrop<ArraySlots>);

impl Slots {
    pub(crate) fn into_inner(self) -> ArraySlots {
        let mut this = ManuallyDrop::new(self);

        // SAFETY: `this` is never used again and its drop does not run, so the slots are taken
        // once and never dropped twice.
        unsafe { ManuallyDrop::take(&mut this.0) }
    }
}

impl From<ArraySlots> for Slots {
    fn from(slots: ArraySlots) -> Self {
        Self(ManuallyDrop::new(slots))
    }
}

impl Deref for Slots {
    type Target = ArraySlots;

    fn deref(&self) -> &ArraySlots {
        &self.0
    }
}

impl DerefMut for Slots {
    fn deref_mut(&mut self) -> &mut ArraySlots {
        &mut self.0
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        // When no child has children of its own, the drop recurses at most one level. Then the
        // depth guard is not necessary, and the common shapes, such as a struct of leaf columns,
        // do not pay for it.
        let has_grandchildren = self
            .0
            .iter()
            .flatten()
            .any(|child| child.slots().iter().any(Option::is_some));
        if !has_grandchildren {
            // SAFETY: the slots are dropped only here, and `self` is not used after its drop.
            unsafe { ManuallyDrop::drop(&mut self.0) };
            return;
        }

        match DropDepthGuard::enter() {
            Some(_guard) => {
                // SAFETY: the slots are dropped only here, and `self` is not used after its drop.
                // The guard is held while the children drop.
                unsafe { ManuallyDrop::drop(&mut self.0) };
            }
            None => {
                // SAFETY: the slots are taken only here, and `self` is not used after its drop.
                drop_iteratively(unsafe { ManuallyDrop::take(&mut self.0) });
            }
        }
    }
}

/// Drops a subtree too deep to drop recursively, one node at a time.
///
/// Kept out of [`Slots::drop`], so the recursive drop of shallow trees does not pay for its
/// stack frame.
#[cold]
#[inline(never)]
fn drop_iteratively(mut to_drop: ArraySlots) {
    while let Some(slot) = to_drop.pop() {
        let Some(mut child) = slot else {
            continue;
        };
        if let Some(mut grandchildren) = child.take_slots_if_unique() {
            to_drop.append(&mut grandchildren);
        }
    }
}

/// Construction parameters for typed arrays.
pub struct ArrayParts<V: VTable> {
    /// The vtable value identifying the array encoding.
    pub vtable: V,
    /// Logical dtype of every row in the array.
    pub dtype: DType,
    /// Number of rows in the array.
    pub len: usize,
    /// Encoding-specific, non-child data.
    pub data: V::TypedArrayData,
    /// Optional child arrays owned by this encoding.
    pub slots: ArraySlots,
}

impl<V: VTable> ArrayParts<V> {
    /// Construct array parts with their child slots.
    ///
    /// Slot count, names, and meaning are encoding-specific and validated by [`VTable::validate`].
    /// The parts are not validated until they are passed to [`Array::try_from_parts`].
    pub fn new(
        vtable: V,
        dtype: DType,
        len: usize,
        data: V::TypedArrayData,
        slots: ArraySlots,
    ) -> Self {
        Self {
            vtable,
            dtype,
            len,
            data,
            slots,
        }
    }
}

/// Shared bound for helpers that should work over both owned [`Array<V>`] and borrowed
/// [`ArrayView<V>`].
///
/// Extension traits use this to share typed array logic while still exposing the backing
/// [`ArrayRef`] and the encoding-specific [`VTable::TypedArrayData`].
pub trait TypedArrayRef<V: VTable>: AsRef<ArrayRef> + Deref<Target = V::TypedArrayData> {
    /// Returns an owned [`Array<V>`] from the reference.
    fn to_owned(&self) -> Array<V> {
        self.as_ref().clone().downcast()
    }

    /// Returns the child slots of the array.
    fn slots(&self) -> &[Option<ArrayRef>] {
        self.as_ref().slots()
    }

    /// Returns the logical [`DType`] of the array.
    fn dtype(&self) -> &DType {
        self.as_ref().dtype()
    }

    /// Returns the number of rows in the array.
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    /// Returns `true` if the array has no rows.
    fn is_empty(&self) -> bool {
        self.as_ref().is_empty()
    }
}

impl<V: VTable> TypedArrayRef<V> for Array<V> {}

impl<V: VTable> TypedArrayRef<V> for ArrayView<'_, V> {}

/// A by-value handle to the child slots of a `V` array that are borrowed for `'a`.
///
/// Implemented for `&'a T` where `T` is an owned [`Array<V>`] or any other [`TypedArrayRef`], and
/// for [`ArrayView<'a, V>`] itself. The slot accessors generated by `#[array_slots]` are built on
/// it, so on an `ArrayView<'a, V>` they return references with the view's lifetime `'a` rather
/// than borrowing from the local view.
pub trait BorrowArraySlots<'a, V: VTable>: Copy {
    /// Returns the child slots of the array, borrowed for `'a`.
    fn borrow_slots(self) -> &'a [Option<ArrayRef>];
}

impl<'a, V: VTable, T: TypedArrayRef<V> + ?Sized> BorrowArraySlots<'a, V> for &'a T {
    #[inline]
    fn borrow_slots(self) -> &'a [Option<ArrayRef>] {
        <T as AsRef<ArrayRef>>::as_ref(self).slots()
    }
}

impl<'a, V: VTable> BorrowArraySlots<'a, V> for ArrayView<'a, V> {
    #[inline]
    fn borrow_slots(self) -> &'a [Option<ArrayRef>] {
        ArrayView::slots(&self)
    }
}
// =============================================================================
// ArrayData<V> — an encoding's vtable and data, without children
// =============================================================================

/// An encoding's vtable and its data: an array node without its children, length or dtype.
///
/// This is the array counterpart of
/// [`TypedScalarFnInstance`](crate::scalar_fn::TypedScalarFnInstance), a scalar function's
/// vtable and options. Every array holds one; [`ArrayRef::array_data`] returns it erased, and
/// [`new`](Self::new) builds one with no array at all. Erase it with [`erased`](Self::erased)
/// to obtain an [`ArrayDataRef`].
pub struct ArrayData<V: VTable> {
    pub(crate) vtable: V,
    pub(crate) data: V::TypedArrayData,
}

impl<V: VTable> ArrayData<V> {
    /// Pairs `vtable` with its `data`.
    pub fn new(vtable: V, data: V::TypedArrayData) -> Self {
        Self { vtable, data }
    }

    /// Returns the vtable.
    pub fn vtable(&self) -> &V {
        &self.vtable
    }

    /// Returns the encoding's data.
    pub fn data(&self) -> &V::TypedArrayData {
        &self.data
    }

    /// Erases the encoding, returning an [`ArrayDataRef`].
    pub fn erased(self) -> ArrayDataRef {
        ArrayDataRef::new(self)
    }
}

impl<V: VTable> ArrayInner<ArrayData<V>> {
    /// Move the parts into an [`ArrayInner`] allocation that the caller made before.
    ///
    /// `Arc::new` takes a complete value, so the compiler builds the value on the stack and then
    /// copies it into the heap. The caller allocates `uninit` before it moves the parts into this
    /// function. Because no call runs between the move and the write, the compiler copies each
    /// part once, from the caller's `ArrayParts` into the heap.
    ///
    /// # Safety
    /// - `uninit` must be the only pointer to its allocation.
    /// - The parts must be logically consistent.
    /// - `encoding_id` must be the id of `parts.vtable`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn init_arc(
        uninit: Arc<MaybeUninit<Self>>,
        parts: ArrayParts<V>,
        encoding_id: ArrayId,
        stats: ArrayStats,
    ) -> Arc<Self> {
        let ArrayParts {
            vtable,
            dtype,
            len,
            data,
            slots,
        } = parts;

        // SAFETY: The caller made `uninit` and did not share it, thus no other pointer to it
        // exists. We initialise all fields before `assume_init`.
        unsafe {
            Arc::as_ptr(&uninit)
                .cast_mut()
                .cast::<Self>()
                .write(ArrayInner {
                    len,
                    encoding_id,
                    dtype,
                    slots: slots.into(),
                    stats,
                    optimized: OptimizedState::default(),
                    data: ArrayData { vtable, data },
                });
            uninit.assume_init()
        }
    }
}

impl<V: VTable> Deref for ArrayData<V> {
    type Target = V::TypedArrayData;
    fn deref(&self) -> &V::TypedArrayData {
        &self.data
    }
}

impl<V: VTable> DerefMut for ArrayData<V> {
    fn deref_mut(&mut self) -> &mut V::TypedArrayData {
        &mut self.data
    }
}

impl<V: VTable> Clone for ArrayData<V> {
    fn clone(&self) -> Self {
        Self {
            vtable: self.vtable.clone(),
            data: self.data.clone(),
        }
    }
}

impl<V: VTable> Debug for ArrayData<V> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrayData")
            .field("encoding", &self.vtable.id())
            .field("inner", &self.data)
            .finish()
    }
}

// =============================================================================
// Array<V> — typed owned handle wrapping an ArrayRef
// =============================================================================

/// A typed owned handle to an array.
///
/// `Array<V>` holds an [`ArrayRef`] (shared, heap-allocated) and provides typed access
/// to the encoding-specific data via [`Deref`] to `V::TypedArrayData`.
///
/// Buffers are intentionally not stored in the common `ArrayInner` or [`ArrayParts`] state.
/// Encodings may expose buffers only when writing or serializing, and those buffers need not be the
/// same representation they keep in memory. For example, an encoding may hold a deserialized
/// in-memory data structure and synthesize serialized buffers at write time; hoisting buffers here
/// would force it to retain both forms or make the serialized layout dictate the runtime layout.
///
/// This is the primary type for working with typed arrays. Convert to [`ArrayRef`]
/// via [`into_array()`](IntoArray::into_array) or [`AsRef<ArrayRef>`].
pub struct Array<V: VTable> {
    inner: ArrayRef,
    _phantom: PhantomData<V>,
}

impl<V: VTable> Array<V> {
    /// Create a typed array from explicit construction parameters.
    ///
    /// This is the safe construction path for encoding implementors. It calls
    /// [`VTable::validate`] before publishing the array as an [`ArrayRef`].
    pub fn try_from_parts(new: ArrayParts<V>) -> VortexResult<Self> {
        new.vtable
            .validate(&new.data, &new.dtype, new.len, &new.slots)?;

        let encoding_id = new.vtable.id();
        let stats = ArrayStats::default();
        let uninit = Arc::new_uninit();

        // SAFETY: `uninit` is new. `validate` checked that the parts are consistent.
        let store = unsafe { ArrayInner::init_arc(uninit, new, encoding_id, stats) };

        Ok(Self {
            inner: ArrayRef::from_inner(store),
            _phantom: PhantomData,
        })
    }

    /// Create a typed array from explicit construction parameters without validation.
    ///
    /// # Safety
    /// Caller must ensure the provided parts are logically consistent.
    #[doc(hidden)]
    pub unsafe fn from_parts_unchecked(new: ArrayParts<V>) -> Self {
        let encoding_id = new.vtable.id();
        let stats = ArrayStats::default();
        let uninit = Arc::new_uninit();

        // SAFETY: `uninit` is new. The caller guarantees that the parts are consistent.
        let store = unsafe { ArrayInner::init_arc(uninit, new, encoding_id, stats) };

        Self {
            inner: ArrayRef::from_inner(store),
            _phantom: PhantomData,
        }
    }

    /// Create from an existing `ArrayRef`, trusting that it contains `ArrayData<V>`.
    ///
    /// # Safety
    /// Caller must ensure the `ArrayRef` contains an `ArrayData<V>`.
    pub(crate) unsafe fn from_array_ref_unchecked(array: ArrayRef) -> Self {
        Self {
            inner: array,
            _phantom: PhantomData,
        }
    }

    /// Try to create a typed handle from an [`ArrayRef`].
    ///
    /// Returns the original [`ArrayRef`] in `Err` when the encoding id does not match `V`.
    pub fn try_from_array_ref(array: ArrayRef) -> Result<Self, ArrayRef> {
        if array.is::<V>() {
            Ok(Self {
                inner: array,
                _phantom: PhantomData,
            })
        } else {
            Err(array)
        }
    }

    /// Returns the logical dtype.
    #[allow(clippy::same_name_method)]
    pub fn dtype(&self) -> &DType {
        self.inner.dtype()
    }

    /// Returns the length.
    #[allow(clippy::same_name_method)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns whether this array is empty.
    #[allow(clippy::same_name_method)]
    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    /// Returns the encoding ID for `V`.
    pub fn encoding_id(&self) -> ArrayId {
        self.inner.encoding_id()
    }

    /// Returns this array's statistics set.
    pub fn statistics(&self) -> StatsSetRef<'_> {
        self.inner.statistics()
    }

    /// Returns a reference to the encoding-specific data.
    pub fn data(&self) -> &V::TypedArrayData {
        &self.downcast_inner().data
    }

    /// Mutates encoding data, copying shared array metadata and slots while retaining statistics.
    ///
    /// The update must preserve the logical values and array invariants.
    pub(crate) fn with_data_mut(self, update: impl FnOnce(&mut V::TypedArrayData)) -> Self {
        // SAFETY: Array<V> guarantees the inner is ArrayData<V>.
        let mut inner = unsafe { self.inner.downcast_inner_unchecked::<V>() };
        match Arc::get_mut(&mut inner) {
            Some(inner_mut) => {
                // The data changes in place, so the array is no longer known to be optimized.
                *inner_mut.optimized.0.get_mut() = false;
                update(&mut inner_mut.data.data);
            }
            None => {
                let mut data = inner.data.clone();
                update(&mut data.data);
                inner = Arc::new(ArrayInner {
                    len: inner.len,
                    encoding_id: inner.encoding_id,
                    dtype: inner.dtype.clone(),
                    slots: inner.slots.clone(),
                    stats: inner.stats.clone(),
                    optimized: OptimizedState::default(),
                    data,
                });
            }
        }
        Self {
            inner: ArrayRef::from_inner(inner),
            _phantom: PhantomData,
        }
    }

    /// Returns the full typed array construction parts if this handle owns the allocation.
    pub fn try_into_parts(self) -> Result<ArrayParts<V>, Self> {
        let Self { inner, _phantom } = self;
        // SAFETY: Array<V> guarantees the inner is ArrayData<V>.
        let typed_arc = unsafe { inner.downcast_inner_unchecked::<V>() };

        match Arc::try_unwrap(typed_arc) {
            Ok(store) => Ok(ArrayParts {
                vtable: store.data.vtable,
                dtype: store.dtype,
                len: store.len,
                data: store.data.data,
                slots: store.slots.into_inner(),
            }),
            Err(typed_arc) => Err(Self {
                inner: ArrayRef::from_inner(typed_arc),
                _phantom: PhantomData,
            }),
        }
    }

    pub(crate) unsafe fn try_data_mut(&mut self) -> Option<&mut V::TypedArrayData> {
        let inner = unsafe { self.inner.inner_mut_unchecked::<V>() }?;
        inner.stats = ArrayStats::default();
        Some(&mut inner.data.data)
    }

    /// Replace the array's statistics set and return the same typed handle.
    pub fn with_stats_set(self, stats: StatsSet) -> Self {
        self.statistics().replace(stats);
        self
    }

    /// Returns the inner encoding-specific data. Moves it out when this handle owns the
    /// allocation, and clones it otherwise.
    pub fn into_data(self) -> V::TypedArrayData {
        match self.try_into_parts() {
            Ok(parts) => parts.data,
            Err(array) => array.downcast_inner().data.clone(),
        }
    }

    /// Returns the array slots.
    #[allow(clippy::same_name_method)]
    pub fn slots(&self) -> &[Option<ArrayRef>] {
        self.inner.slots()
    }

    /// Returns the internal [`ArrayRef`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_array(&self) -> &ArrayRef {
        &self.inner
    }

    /// Returns an [`ArrayView`] borrowing this array's data.
    pub fn as_view(&self) -> ArrayView<'_, V> {
        let inner = self.downcast_inner();
        // SAFETY: `inner.data` is the `V::TypedArrayData` stored inside `self.inner`.
        unsafe { ArrayView::new_unchecked(&self.inner, &inner.data) }
    }

    /// Downcast the inner `ArrayRef` to `&ArrayData<V>`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn downcast_inner(&self) -> &ArrayData<V> {
        let any = self.inner.dyn_array().as_any();
        // NOTE(ngates): use downcast_unchecked when it becomes stable
        debug_assert!(any.is::<ArrayData<V>>());
        // SAFETY: caller guarantees that T is the correct type
        unsafe { &*(any as *const dyn Any as *const ArrayData<V>) }
    }
}

/// Public API methods that shadow `DynArrayData` / `ArrayRef` methods.
impl<V: VTable> Array<V> {
    /// Lazily or eagerly slice the array to `range`, depending on available kernels.
    pub fn slice(&self, range: std::ops::Range<usize>) -> VortexResult<ArrayRef> {
        self.inner.slice(range)
    }

    /// Execute the array to extract a scalar at the given index.
    pub fn execute_scalar(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<Scalar> {
        self.inner.execute_scalar(index, ctx)
    }

    /// Filter the array with a selection mask.
    pub fn filter(&self, mask: vortex_mask::Mask) -> VortexResult<ArrayRef> {
        self.inner.filter(mask)
    }

    /// Gather rows from this array by index.
    pub fn take(&self, indices: ArrayRef) -> VortexResult<ArrayRef> {
        self.inner.take(indices)
    }

    /// Returns the array's validity representation.
    pub fn validity(&self) -> VortexResult<Validity> {
        self.inner.validity()
    }

    /// Returns whether `index` is valid using the provided execution context.
    pub fn is_valid(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        self.inner.is_valid(index, ctx)
    }

    /// Returns whether `index` is null using the provided execution context.
    pub fn is_invalid(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        self.inner.is_invalid(index, ctx)
    }

    /// Returns whether every row is valid.
    pub fn all_valid(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        self.inner.all_valid(ctx)
    }

    /// Returns whether every row is null.
    pub fn all_invalid(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        self.inner.all_invalid(ctx)
    }

    /// Returns the total buffer payload length in this array tree, including all children.
    ///
    /// Metadata, type information and in-memory struct sizes are not included.
    pub fn nbytes(&self) -> u64 {
        self.inner.nbytes()
    }

    /// Returns the number of top-level buffers exposed by this encoding.
    pub fn nbuffers(&self) -> usize {
        self.inner.nbuffers()
    }

    /// Returns the scalar value when this array is known to be constant.
    pub fn as_constant(&self) -> Option<&Scalar> {
        self.inner.as_constant()
    }

    /// Counts valid rows, executing validity arrays when necessary.
    pub fn valid_count(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        self.inner.valid_count(ctx)
    }

    /// Counts null rows, executing validity arrays when necessary.
    pub fn invalid_count(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        self.inner.invalid_count(ctx)
    }

    /// Append this array's logical values to a canonical builder.
    pub fn append_to_builder(
        &self,
        builder: &mut dyn crate::builders::ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        self.inner.append_to_builder(builder, ctx)
    }
}

impl<V: VTable> Deref for Array<V> {
    type Target = V::TypedArrayData;

    fn deref(&self) -> &V::TypedArrayData {
        self.data()
    }
}

impl<V: VTable> Clone for Array<V> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<V: VTable> Debug for Array<V> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array")
            .field("encoding", &self.inner.encoding_id())
            .field("dtype", self.inner.dtype())
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<V: VTable> AsRef<ArrayRef> for Array<V> {
    fn as_ref(&self) -> &ArrayRef {
        &self.inner
    }
}

impl<V: VTable> IntoArray for Array<V> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn into_array(self) -> ArrayRef {
        self.inner
    }
}

impl<V: VTable> IntoArray for Arc<Array<V>> {
    fn into_array(self) -> ArrayRef {
        match Arc::try_unwrap(self) {
            Ok(array) => array.inner,
            Err(arc) => arc.inner.clone(),
        }
    }
}

impl<V: VTable> From<Array<V>> for ArrayRef {
    fn from(value: Array<V>) -> ArrayRef {
        value.inner
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::Array;
    use crate::VortexSessionExecute;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::primitive::PrimitiveArrayExt;
    use crate::arrays::primitive::integer_bounds;
    use crate::assert_arrays_eq;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::stats::StatsProvider;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn typed_array_into_parts_roundtrips() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable);
        let expected = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable);

        let parts = array.try_into_parts().unwrap();
        let rebuilt = Array::<Primitive>::try_from_parts(parts).unwrap();

        assert_arrays_eq!(rebuilt, expected, &mut ctx);
    }

    #[hegel::test]
    fn buffer_mut_write(tc: TestCase) {
        let mut ctx = SESSION.create_execution_ctx();
        let values = gs::vecs(gs::optional(gs::integers::<i32>()));
        let mut model: Vec<Option<i32>> = tc.draw(values.min_size(1).max_size(64));
        let index = tc.draw(gs::integers::<usize>().max_value(model.len() - 1));
        let value = tc.draw(gs::integers::<i32>());

        let mut array = PrimitiveArray::from_option_iter(model.iter().copied());
        let array_addr = array.as_array().addr();
        let buffer_addr = array.buffer_handle().as_host().as_ptr();
        let _ = integer_bounds(array.as_array(), &mut ctx).unwrap();

        array.try_buffer_mut::<i32>().unwrap()[index] = value;
        model[index] = model[index].map(|_| value);

        assert_eq!(array.as_array().addr(), array_addr);
        assert_eq!(array.buffer_handle().as_host().as_ptr(), buffer_addr);
        assert_eq!(array.statistics().get(Stat::Min), Precision::Absent);
        assert_eq!(
            integer_bounds(array.as_array(), &mut ctx)
                .unwrap()
                .map(|bounds| i32::try_from(bounds.min).unwrap()),
            model.iter().flatten().copied().min()
        );
        assert_arrays_eq!(array, PrimitiveArray::from_option_iter(model), &mut ctx);
    }

    #[test]
    fn buffer_mut_requires_unique_array() {
        let values = buffer![1i32, 2, 3];
        let mut array = PrimitiveArray::new(values.clone(), Validity::NonNullable);
        assert!(array.try_buffer_mut::<i32>().is_none());
        drop(values);

        let alias = array.clone();
        assert!(array.try_buffer_mut::<i32>().is_none());
        drop(alias);

        assert!(array.try_buffer_mut::<i32>().is_some());
    }

    #[test]
    fn typed_array_try_into_parts_requires_unique_owner() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable);
        let alias = array.clone();

        let array = match array.try_into_parts() {
            Ok(_) => panic!("aliased arrays should not move out their backing parts"),
            Err(array) => array,
        };

        let expected = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable);
        assert_arrays_eq!(array, &expected, &mut ctx);
        assert_arrays_eq!(alias, expected, &mut ctx);
    }
}
