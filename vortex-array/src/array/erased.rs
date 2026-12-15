// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::type_name;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_mask::Mask;

use crate::AnyCanonical;
use crate::AnyColumnar;
use crate::Array;
use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayView;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::ExecutionStep;
use crate::IntoArray;
use crate::VTable;
use crate::array::ArrayData;
use crate::array::ArrayDataRef;
use crate::array::ArrayId;
use crate::array::ArrayInner;
use crate::array::ArraySlots;
use crate::array::DynArrayData;
use crate::array::probe::ArrayProbe;
use crate::array::probe::RepeatedArrayProbe;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::Constant;
use crate::arrays::DictArray;
use crate::arrays::FilterArray;
use crate::arrays::SliceArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::bool::bool_bounds;
use crate::arrays::scalar_fn::contains_fallible_scalar_fn;
use crate::block::BlockOp;
use crate::block::BlockSource;
use crate::buffer::BufferHandle;
use crate::builders::ArrayBuilder;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::OptimizedState;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProviderExt;
use crate::stats::StatsSetRef;
use crate::validity::Validity;

/// A depth-first pre-order iterator over an Array.
pub struct DepthFirstArrayIterator {
    stack: Vec<ArrayRef>,
}

impl Iterator for DepthFirstArrayIterator {
    type Item = ArrayRef;

    fn next(&mut self) -> Option<Self::Item> {
        let next = self.stack.pop()?;
        for child in next.children().into_iter().rev() {
            self.stack.push(child);
        }
        Some(next)
    }
}

/// A reference-counted pointer to a type-erased array.
///
/// Wraps `Arc<ArrayInner<dyn DynArrayData>>` — a single 16-byte fat pointer.
/// Metadata (`len`, `dtype`, `encoding_id`) lives in `ArrayInner::meta` and is
/// accessed as a normal struct field read — no vtable dispatch, no extra allocation.
#[derive(Clone)]
pub struct ArrayRef(Arc<ArrayInner<dyn DynArrayData>>);

impl ArrayRef {
    /// Create from an `Arc<ArrayInner<dyn DynArrayData>>`.
    pub(crate) fn from_inner<D: DynArrayData>(inner: Arc<ArrayInner<D>>) -> Self {
        Self(inner)
    }

    /// Returns a reference to the `dyn DynArrayData` inside the inner.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn dyn_array(&self) -> &dyn DynArrayData {
        &self.0.data
    }

    /// Takes the slots of this array when nothing else holds it, for the iterative drop of deep
    /// trees.
    pub(crate) fn take_slots_if_unique(&mut self) -> Option<ArraySlots> {
        Arc::get_mut(&mut self.0).map(|inner| std::mem::take(&mut *inner.slots))
    }

    /// Returns a mutable reference to the inner if this is the sole owner.
    ///
    /// The caller may change the array, so it is no longer known to be optimized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn inner_mut(&mut self) -> Option<&mut ArrayInner<dyn DynArrayData>> {
        let inner = Arc::get_mut(&mut self.0)?;
        *inner.optimized.0.get_mut() = false;
        Some(inner)
    }

    pub(crate) unsafe fn inner_mut_unchecked<V: VTable>(
        &mut self,
    ) -> Option<&mut ArrayInner<ArrayData<V>>> {
        let inner = self.inner_mut()?;
        debug_assert!(inner.data.as_any().is::<ArrayData<V>>());
        let typed = ptr::from_mut(inner).cast::<ArrayInner<ArrayData<V>>>();
        Some(unsafe { &mut *typed })
    }

    /// Returns the record of whether the optimizer has already taken this array to its fixpoint.
    ///
    /// Only the optimizer can read or set the record.
    pub(crate) fn optimized_state(&self) -> &OptimizedState {
        &self.0.optimized
    }

    /// Returns whether another owner holds this array too.
    pub(crate) fn is_shared(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    /// Returns the Arc::as_ptr().addr() of the underlying array.
    /// This function is used in a couple of places, and we should migrate them to using array_eq.
    #[doc(hidden)]
    pub fn addr(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Downcast the inner to a concrete `ArrayInner<ArrayData<V>>`.
    ///
    /// Uses the same raw-pointer technique as `Arc::downcast`.
    #[allow(dead_code)]
    pub(crate) fn downcast_inner<V: VTable>(self) -> Result<Arc<ArrayInner<ArrayData<V>>>, Self> {
        // TODO(joe): can we use encoding id here?
        if self.0.data.as_any().is::<ArrayData<V>>() {
            Ok(unsafe { self.downcast_inner_unchecked() })
        } else {
            Err(self)
        }
    }

    /// Downcast without a runtime type check.
    ///
    /// # Safety
    /// The caller must guarantee the concrete type behind `dyn DynArrayData` is `ArrayData<V>`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn downcast_inner_unchecked<V: VTable>(
        self,
    ) -> Arc<ArrayInner<ArrayData<V>>> {
        debug_assert!(self.0.data.as_any().is::<ArrayData<V>>());
        // Recover the original concrete Arc. The fat pointer's data pointer is the
        // same allocation that was originally `Arc<ArrayInner<ArrayData<V>>>` before
        // unsized coercion to `Arc<ArrayInner<dyn DynArrayData>>`.
        let raw = Arc::into_raw(self.0);
        // # Safety all arrays are constructed in this way and type aliased.
        unsafe { Arc::from_raw(raw.cast::<ArrayInner<ArrayData<V>>>()) }
    }

    /// Returns true if the two ArrayRefs point to the same allocation.
    pub fn ptr_eq(this: &ArrayRef, other: &ArrayRef) -> bool {
        Arc::ptr_eq(&this.0, &other.0)
    }
}

impl Debug for ArrayRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array")
            .field("encoding", &self.0.encoding_id)
            .field("dtype", &self.0.dtype)
            .field("len", &self.0.len)
            .field("data", &self.0.data)
            .finish()
    }
}

impl ArrayHash for ArrayRef {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: crate::EqMode) {
        self.0.len.hash(state);
        self.0.dtype.hash(state);
        self.0.encoding_id.hash(state);
        self.0.slots.len().hash(state);
        for slot in self.0.slots.iter() {
            slot.array_hash(state, accuracy);
        }
        self.0
            .data
            .dyn_array_hash(state as &mut dyn Hasher, accuracy);
    }
}

impl ArrayEq for ArrayRef {
    fn array_eq(&self, other: &Self, accuracy: crate::EqMode) -> bool {
        self.0.len == other.0.len
            && self.0.dtype == other.0.dtype
            && self.0.encoding_id == other.0.encoding_id
            && self.0.slots.len() == other.0.slots.len()
            && self
                .0
                .slots
                .iter()
                .zip(other.0.slots.iter())
                .all(|(slot, other_slot)| slot.array_eq(other_slot, accuracy))
            && self.0.data.dyn_array_eq(other, accuracy)
    }
}
impl ArrayRef {
    /// Returns the length of the array.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len
    }

    /// Returns whether the array is empty (has zero rows).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// Returns the logical Vortex [`DType`] of the array.
    #[inline]
    pub fn dtype(&self) -> &DType {
        &self.0.dtype
    }

    /// Returns the encoding ID of the array.
    #[inline]
    pub fn encoding_id(&self) -> ArrayId {
        self.0.encoding_id
    }

    /// Returns the array's vtable and data, without its children, as an [`ArrayDataRef`].
    ///
    /// This copies the encoding's data.
    pub fn array_data(&self) -> ArrayDataRef {
        self.0.data.array_data()
    }

    /// Performs a constant-time slice of the array.
    pub fn slice(&self, range: Range<usize>) -> VortexResult<ArrayRef> {
        let len = self.len();
        let start = range.start;
        let stop = range.end;

        if start == 0 && stop == len {
            return Ok(self.clone());
        }

        vortex_ensure!(start <= len, "OutOfBounds: start {start} > length {}", len);
        vortex_ensure!(stop <= len, "OutOfBounds: stop {stop} > length {}", len);

        vortex_ensure!(start <= stop, "start ({start}) must be <= stop ({stop})");

        if start == stop {
            return Ok(Canonical::empty(self.dtype()).into_array());
        }

        let sliced = SliceArray::try_new(self.clone(), range)?.into_array();

        // Propagate some stats from the original array to the sliced array.
        self.statistics().with_iter(|iter| {
            sliced.statistics().inherit(iter.filter(|(stat, value)| {
                matches!(
                    stat,
                    Stat::IsConstant | Stat::IsSorted | Stat::IsStrictSorted
                ) && value
                    .as_ref()
                    .as_exact()
                    .is_some_and(|v| matches!(v, ScalarValue::Bool(true)))
            }));
        });

        Ok(sliced)
    }

    /// Wraps the array in a [`FilterArray`] such that it is logically filtered by the given mask.
    pub fn filter(&self, mask: Mask) -> VortexResult<ArrayRef> {
        Ok(FilterArray::try_new(self.clone(), mask)?.into_array())
    }

    /// Wraps the array in a [`DictArray`] such that it is logically taken by the given indices.
    pub fn take(&self, indices: ArrayRef) -> VortexResult<ArrayRef> {
        Ok(DictArray::try_new(indices, self.clone())?.into_array())
    }

    /// Execute the array to extract a scalar at the given index.
    ///
    /// A one-off read; the same as `self.probe().execute_scalar(index, ctx)`.
    // TODO(joe): deprecate this in favour of `probe()`.
    #[inline]
    pub fn execute_scalar(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<Scalar> {
        self.probe().execute_scalar(index, ctx)
    }

    /// A one-off row accessor over this array. It borrows the handle and retains nothing; for
    /// many reads of the same array use [`Self::repeated_probe`].
    ///
    /// ```
    /// use vortex_session::VortexSession;
    /// use vortex_array::{IntoArray, VortexSessionExecute};
    /// use vortex_array::arrays::PrimitiveArray;
    ///
    /// let array = PrimitiveArray::from_iter([10i32, 20, 30]).into_array();
    /// let mut ctx = VortexSession::empty().create_execution_ctx();
    /// assert_eq!(array.probe().execute_scalar(2, &mut ctx)?, 30i32.into());
    /// # Ok::<(), vortex_error::VortexError>(())
    /// ```
    #[inline]
    pub fn probe(&self) -> ArrayProbe<'_> {
        ArrayProbe::Once(self)
    }

    /// A row accessor that owns a handle to this array and keeps encoding state, its validity
    /// probe and child probes between reads.
    ///
    /// ```
    /// use vortex_session::VortexSession;
    /// use vortex_array::{IntoArray, VortexSessionExecute};
    /// use vortex_array::arrays::PrimitiveArray;
    ///
    /// let array = PrimitiveArray::from_iter([10i32, 20, 30]).into_array();
    /// let mut ctx = VortexSession::empty().create_execution_ctx();
    /// let mut probe = array.repeated_probe();
    /// assert_eq!(probe.execute_scalar(2, &mut ctx)?, 30i32.into());
    /// assert_eq!(probe.execute_scalar(0, &mut ctx)?, 10i32.into());
    /// # Ok::<(), vortex_error::VortexError>(())
    /// ```
    pub fn repeated_probe(&self) -> RepeatedArrayProbe {
        RepeatedArrayProbe::new(self.clone())
    }

    /// Returns whether the item at `index` is valid.
    ///
    /// A one-off read; the same as `self.probe().execute_is_valid(index, ctx)`.
    // TODO(joe): deprecate this in favour of `probe/repeated_probe()`.
    #[inline]
    pub fn is_valid(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        self.probe().execute_is_valid(index, ctx)
    }

    /// Returns whether the item at `index` is invalid.
    // TODO(joe): deprecate this.
    #[inline]
    pub fn is_invalid(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        Ok(!self.is_valid(index, ctx)?)
    }

    /// Returns whether all items in the array are valid.
    pub fn all_valid(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        if self.is_empty() {
            return Ok(true);
        }

        match self.clone().execute_for_validity(ctx)?.validity()? {
            Validity::NonNullable | Validity::AllValid => Ok(true),
            Validity::AllInvalid => Ok(false),
            Validity::Array(a) => Ok(bool_bounds(&a, ctx)?.is_some_and(|bounds| bounds.all_true)),
        }
    }

    /// Returns whether the array is all invalid.
    pub fn all_invalid(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        if self.is_empty() {
            return Ok(true);
        }

        match self.clone().execute_for_validity(ctx)?.validity()? {
            Validity::NonNullable | Validity::AllValid => Ok(false),
            Validity::AllInvalid => Ok(true),
            Validity::Array(a) => Ok(!bool_bounds(&a, ctx)?.is_none_or(|bounds| bounds.any_true)),
        }
    }

    /// Returns the number of valid elements in the array.
    pub fn valid_count(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        let len = self.len();
        if let Precision::Exact(invalid_count) = self.statistics().get_as::<usize>(Stat::NullCount)
        {
            return Ok(len - invalid_count);
        }

        let count = match self.clone().execute_for_validity(ctx)?.validity()? {
            Validity::NonNullable | Validity::AllValid => len,
            Validity::AllInvalid => 0,
            // The number of valid rows is the number of `true` values in the validity array, which
            // its `Sum` statistic gives. Count canonical host bitmaps directly and fall back to
            // decoding if the session has no `Sum` aggregate.
            Validity::Array(a) => {
                if let Precision::Exact(count) = a.statistics().get_as::<usize>(Stat::Sum) {
                    count
                } else if let Some(bools) = a.as_opt::<Bool>()
                    && a.is_host()
                    && !a.dtype().is_nullable()
                {
                    let count = bools.to_bit_buffer().true_count();
                    a.statistics()
                        .set(Stat::Sum, Precision::exact(count as u64));
                    count
                } else {
                    match a
                        .statistics()
                        .compute_stat(Stat::Sum, ctx)?
                        .and_then(|sum| sum.as_primitive().as_::<usize>())
                    {
                        Some(count) => count,
                        None => a.execute::<BoolArray>(ctx)?.to_bit_buffer().true_count(),
                    }
                }
            }
        };
        vortex_ensure!(count <= len, "Valid count exceeds array length");

        self.statistics()
            .set(Stat::NullCount, Precision::exact(len - count));

        Ok(count)
    }

    /// Returns the number of invalid elements in the array.
    pub fn invalid_count(&self, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        Ok(self.len() - self.valid_count(ctx)?)
    }

    /// Evaluates fallible expressions before a consumer reads only the validity or selected
    /// scalars. A non-nullable result can still fail to produce a value.
    pub fn execute_for_validity(self, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        if !self.is::<AnyColumnar>() && contains_fallible_scalar_fn(&self) {
            return self.execute_until::<AnyColumnar>(ctx);
        }
        Ok(self)
    }

    /// Returns the [`Validity`] of the array.
    pub fn validity(&self) -> VortexResult<Validity> {
        self.0.data.validity(self)
    }

    /// Writes the array into the canonical builder.
    ///
    /// If this returns `Err`, the builder's contents are unspecified and callers must discard it
    /// (see [`ArrayBuilder`]).
    pub fn append_to_builder(
        &self,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let array = self.optimize_ctx(ctx)?;

        array.0.data.append_to_builder(&array, builder, ctx)
    }

    /// Returns the statistics of the array.
    pub fn statistics(&self) -> StatsSetRef<'_> {
        self.0.stats.to_ref(self)
    }

    /// Does the array match the given matcher.
    #[inline]
    pub fn is<M: Matcher>(&self) -> bool {
        M::matches(self)
    }

    /// Returns the array downcast by the given matcher.
    #[inline]
    pub fn as_<M: Matcher>(&self) -> M::Match<'_> {
        self.as_opt::<M>().vortex_expect("Failed to downcast")
    }

    /// Returns the array downcast by the given matcher.
    #[inline]
    pub fn as_opt<M: Matcher>(&self) -> Option<M::Match<'_>> {
        M::try_match(self)
    }

    /// Returns the array downcast to the given `Array<V>` as an owned typed handle.
    pub fn try_downcast<V: VTable>(self) -> Result<Array<V>, ArrayRef> {
        Array::<V>::try_from_array_ref(self)
    }

    /// Returns the array downcast to the given `Array<V>` as an owned typed handle.
    ///
    /// # Panics
    ///
    /// Panics if the array is not of the given type.
    pub fn downcast<V: VTable>(self) -> Array<V> {
        Self::try_downcast(self)
            .unwrap_or_else(|_| vortex_panic!("Failed to downcast to {}", type_name::<V>()))
    }

    /// Returns a reference to the typed `ArrayData<V>` if this array matches the given vtable type.
    pub fn as_typed<V: VTable>(&self) -> Option<ArrayView<'_, V>> {
        let inner = self.0.data.as_any().downcast_ref::<ArrayData<V>>()?;
        Some(unsafe { ArrayView::new_unchecked(self, &inner.data) })
    }

    /// Returns a typed view without a runtime type check.
    ///
    /// # Safety
    /// The caller must guarantee the concrete type behind `dyn DynArrayData` is `ArrayData<V>`.
    #[inline]
    pub(crate) unsafe fn as_typed_unchecked<V: VTable>(&self) -> ArrayView<'_, V> {
        debug_assert!(self.is::<V>());
        // SAFETY: the caller guarantees the concrete type, so the thin data pointer of the
        // `dyn DynArrayData` points at an `ArrayData<V>`.
        let inner = unsafe { &*ptr::from_ref(self.dyn_array()).cast::<ArrayData<V>>() };
        // SAFETY: `inner` is the typed data stored inside `self`.
        unsafe { ArrayView::new_unchecked(self, &inner.data) }
    }

    /// Returns the constant scalar if this is a constant array.
    pub fn as_constant(&self) -> Option<&Scalar> {
        self.as_opt::<Constant>().map(|a| a.data().scalar())
    }

    /// Total buffer length across the array tree, without copying device buffers to the host.
    ///
    /// This counts buffer payload bytes only. Array metadata, type information and in-memory
    /// struct sizes are not included, so an encoding with no buffers may return zero.
    pub fn nbytes(&self) -> u64 {
        let mut nbytes = 0;
        for array in self.depth_first_traversal() {
            for buffer in array.buffer_handles() {
                nbytes += buffer.len() as u64;
            }
        }
        nbytes
    }

    /// Whether the array is of a canonical encoding.
    pub fn is_canonical(&self) -> bool {
        self.is::<AnyCanonical>()
    }

    /// Returns a new array with the slot at `slot_idx` replaced by `replacement`.
    ///
    /// This is only valid for physical rewrites: the replacement must have the same logical
    /// `DType` and `len` as the existing slot.
    ///
    /// # Safety
    ///
    /// If this returns `Ok`, the caller must guarantee that the replacement slot represents the
    /// same logical values as the original slot. Only the physical representation may change.
    /// Existing parent statistics are preserved and must remain valid.
    ///
    /// Takes ownership to allow in-place mutation when the refcount is 1.
    pub unsafe fn with_slot(
        self,
        slot_idx: usize,
        replacement: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        let mut slots: ArraySlots = self.slots().iter().cloned().collect();
        let nslots = slots.len();
        vortex_ensure!(
            slot_idx < nslots,
            "slot index {} out of bounds for array with {} slots",
            slot_idx,
            nslots
        );
        let existing = slots[slot_idx]
            .as_ref()
            .vortex_expect("with_slot cannot replace an absent slot");
        vortex_ensure_eq!(
            existing.dtype(),
            replacement.dtype(),
            "slot {} dtype changed during physical rewrite",
            slot_idx
        );
        vortex_ensure_eq!(
            existing.len(),
            replacement.len(),
            "slot {} len changed during physical rewrite",
            slot_idx
        );
        slots[slot_idx] = Some(replacement);
        // SAFETY: upheld by the caller of this unsafe API.
        unsafe { self.with_slots(slots) }
    }

    /// Take a slot for executor-owned physical rewrites.
    ///
    /// On return the produced parent has the taken slot set to `None`
    /// callers must put the slot back (typically via [`Self::put_slot_unchecked`]) before the parent is
    /// returned from the execution loop.
    ///
    /// When the `Arc` was shared this allocates a fresh parent.
    ///
    /// # Safety
    /// The caller must put back a slot with the same logical dtype and length before exposing the
    /// parent array, and must only use this for physical rewrites.
    pub unsafe fn take_slot_unchecked(
        mut self,
        slot_idx: usize,
    ) -> VortexResult<(ArrayRef, ArrayRef)> {
        if let Some(inner) = self.inner_mut() {
            let child = inner.slots[slot_idx]
                .take()
                .vortex_expect("take_slot_unchecked cannot take an absent slot");
            return Ok((self, child));
        }

        // Arc is shared: clone the child out and build a fresh parent with slot_idx = None,
        // bypassing encoding-level validation so the absent slot does not panic `V::validate`.
        let child = self.slots()[slot_idx]
            .as_ref()
            .vortex_expect("take_slot_unchecked cannot take an absent slot")
            .clone();

        let mut new_slots: ArraySlots = self.slots().iter().cloned().collect();
        new_slots[slot_idx] = None;

        // SAFETY: ensured by the caller — the None slot is either put back or driven to completion
        // via the builder path before the parent escapes the executor.
        let new_parent = unsafe { self.0.data.with_slots_unchecked(&self, new_slots) };
        Ok((new_parent, child))
    }

    /// Puts an array into `slot_idx` by either, cloning the inner array if the Arc is not exclusive
    /// or replacing the slot in this `ArrayRef`.
    /// This is the mirror of [`Self::take_slot_unchecked`].
    ///
    /// # Safety
    /// The replacement must have the same logical dtype and length as the taken slot, and this
    /// must only be used for physical rewrites.
    pub unsafe fn put_slot_unchecked(
        mut self,
        slot_idx: usize,
        replacement: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        if let Some(inner) = self.inner_mut() {
            inner.slots[slot_idx] = Some(replacement);
            return Ok(self);
        }

        let mut slots: ArraySlots = self.slots().iter().cloned().collect();
        slots[slot_idx] = Some(replacement);
        self.0.data.with_slots(&self, slots)
    }

    /// Returns a new array with the provided slots.
    ///
    /// This is only valid for physical rewrites: slot count, presence, logical `DType`, and
    /// logical `len` must remain unchanged.
    ///
    /// # Safety
    ///
    /// If this returns `Ok`, the caller must guarantee that each replacement slot represents the
    /// same logical values as the original slot. Only physical representation may change. Existing
    /// parent statistics are preserved and must remain valid.
    pub unsafe fn with_slots(self, slots: ArraySlots) -> VortexResult<ArrayRef> {
        let old_slots = self.slots();
        vortex_ensure_eq!(
            old_slots.len(),
            slots.len(),
            "slot count changed during physical rewrite"
        );
        for (idx, (old_slot, new_slot)) in old_slots.iter().zip(slots.iter()).enumerate() {
            vortex_ensure_eq!(
                old_slot.is_some(),
                new_slot.is_some(),
                "slot {} presence changed during physical rewrite",
                idx
            );
            if let (Some(old_slot), Some(new_slot)) = (old_slot.as_ref(), new_slot.as_ref()) {
                vortex_ensure_eq!(
                    old_slot.dtype(),
                    new_slot.dtype(),
                    "slot {} dtype changed during physical rewrite",
                    idx
                );
                vortex_ensure_eq!(
                    old_slot.len(),
                    new_slot.len(),
                    "slot {} len changed during physical rewrite",
                    idx
                );
            }
        }
        self.0.data.with_slots(&self, slots)
    }

    /// Returns a new array with the provided top-level buffer handles.
    ///
    /// This is only valid for physical rewrites: buffer count, logical `DType`, logical `len`, and
    /// child slots must remain unchanged. Encoding-specific validation checks buffer shape,
    /// alignment, and metadata consistency.
    ///
    /// # Safety
    ///
    /// If this returns `Ok`, the caller must guarantee that the replacement buffers represent the
    /// same logical values as the original buffers. Only the buffer handle implementation,
    /// placement, or backing storage may change. Existing statistics are preserved and must remain
    /// valid.
    pub unsafe fn with_buffers(
        self,
        buffers: impl IntoIterator<Item = BufferHandle>,
    ) -> VortexResult<ArrayRef> {
        let buffers = buffers.into_iter().collect::<Vec<_>>();
        let nbuffers = self.nbuffers();
        vortex_ensure_eq!(
            nbuffers,
            buffers.len(),
            "buffer count changed during physical rewrite"
        );
        for (idx, (old_buffer, new_buffer)) in self
            .buffer_handles()
            .into_iter()
            .zip(buffers.iter())
            .enumerate()
        {
            vortex_ensure_eq!(
                old_buffer.len(),
                new_buffer.len(),
                "buffer {} length changed during physical rewrite",
                idx
            );
        }
        self.0.data.with_buffers(&self, buffers)
    }

    pub fn reduce(&self) -> VortexResult<Option<ArrayRef>> {
        self.0.data.reduce(self)
    }

    /// See [`VTable::block_source`].
    pub(crate) fn block_source(
        &self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        self.0.data.block_source(self, ctx)
    }

    /// See [`VTable::block_op`].
    pub(crate) fn block_op(
        &self,
        slot_idx: usize,
        child_dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockOp>>> {
        self.0.data.block_op(self, slot_idx, child_dtype, ctx)
    }

    pub(crate) fn execute_encoding(self, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let len = self.len();
        let dtype = self.dtype().clone();
        let stats = self.statistics().share_existing();
        let encoding_id = self.encoding_id();
        let result = self.execute_encoding_unchecked(ctx)?;

        if matches!(result.step(), ExecutionStep::Done) {
            if cfg!(debug_assertions) {
                vortex_ensure_eq!(
                    result.array().len(),
                    len,
                    "Result length mismatch for {encoding_id}"
                );
                vortex_ensure_eq!(
                    result.array().dtype(),
                    &dtype,
                    "Executed canonical dtype mismatch for {encoding_id}"
                );
            }
            result.array().statistics().transfer_from(&stats);
        }
        Ok(result)
    }

    /// Execute a single encoding step without applying `Done`-result postconditions.
    ///
    /// This is for the iterative executor only. It may operate on suspended executor-private
    /// arrays whose slots temporarily contain `None`, so the executor itself must interpret
    /// `Done`, enforce any `len`/`dtype` invariants, and transfer statistics.
    pub(crate) fn execute_encoding_unchecked(
        self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ExecutionResult> {
        // Take the step as a function first, so no borrow of the array's data is live while the
        // step runs and possibly drops the last reference. Moving `self` in without an extra
        // `Arc` clone preserves uniqueness, so execute-time metadata cursors can use
        // `Arc::get_mut`.
        // The session's registry of `execute` steps first.
        let execute = ctx
            .registered_execute(self.0.encoding_id)
            // TODO(joe): temporary until every encoding and scalar function registers its
            // `execute` with the session; then an unregistered id becomes an error.
            .unwrap_or_else(|| self.0.data.execute_fn());
        execute(self, ctx)
    }

    // ArrayVisitor delegation methods

    /// Returns an iterator over the children of the array: its non-None slots in order.
    pub fn children_iter(&self) -> impl Iterator<Item = &ArrayRef> {
        self.0.slots.iter().filter_map(|s| s.as_ref())
    }

    /// Returns the children of the array.
    pub fn children(&self) -> Vec<ArrayRef> {
        self.children_iter().cloned().collect()
    }

    /// Returns the number of children of the array.
    pub fn nchildren(&self) -> usize {
        self.children_iter().count()
    }

    /// Returns the nth child of the array without allocating a Vec.
    ///
    /// Returns `None` if the index is out of bounds.
    pub fn nth_child(&self, idx: usize) -> Option<&ArrayRef> {
        self.children_iter().nth(idx)
    }

    /// Returns the names of the children of the array: the slot names of the non-None slots
    /// in order.
    pub fn children_names(&self) -> Vec<String> {
        self.0
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_some())
            .map(|(slot_idx, _)| self.slot_name(slot_idx))
            .collect()
    }

    /// Returns the array's children with their names.
    pub fn named_children(&self) -> Vec<(String, ArrayRef)> {
        self.children_names()
            .into_iter()
            .zip(self.children_iter().cloned())
            .collect()
    }

    /// Returns the data buffers of the array.
    pub fn buffers(&self) -> Vec<ByteBuffer> {
        self.0.data.buffers(self)
    }

    /// Returns the buffer handles of the array.
    pub fn buffer_handles(&self) -> Vec<BufferHandle> {
        self.0.data.buffer_handles(self)
    }

    /// Returns the names of the buffers of the array.
    pub fn buffer_names(&self) -> Vec<String> {
        self.0.data.buffer_names(self)
    }

    /// Returns the array's buffers with their names.
    pub fn named_buffers(&self) -> Vec<(String, BufferHandle)> {
        self.0.data.named_buffers(self)
    }

    /// Returns the number of data buffers of the array.
    pub fn nbuffers(&self) -> usize {
        self.0.data.nbuffers(self)
    }

    /// Returns the slots of the array.
    pub fn slots(&self) -> &[Option<ArrayRef>] {
        &self.0.slots
    }

    /// Returns the name of the slot at the given index.
    pub fn slot_name(&self, idx: usize) -> String {
        self.0.data.slot_name(self, idx)
    }

    /// Formats a human-readable metadata description.
    pub fn metadata_fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.data.metadata_fmt(f)
    }

    /// Returns whether all buffers are host-resident.
    pub fn is_host(&self) -> bool {
        for array in self.depth_first_traversal() {
            if !array.buffer_handles().iter().all(BufferHandle::is_on_host) {
                return false;
            }
        }
        true
    }

    // ArrayVisitorExt delegation methods

    /// Count the number of buffers encoded by self and all child arrays.
    pub fn nbuffers_recursive(&self) -> usize {
        self.children()
            .iter()
            .map(|c| c.nbuffers_recursive())
            .sum::<usize>()
            + self.nbuffers()
    }

    /// Depth-first traversal of the array and its children.
    pub fn depth_first_traversal(&self) -> DepthFirstArrayIterator {
        DepthFirstArrayIterator {
            stack: vec![self.clone()],
        }
    }
}

impl IntoArray for ArrayRef {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn into_array(self) -> ArrayRef {
        self
    }
}

impl<V: VTable> Matcher for V {
    type Match<'a> = ArrayView<'a, V>;

    #[inline]
    fn matches(array: &ArrayRef) -> bool {
        array.0.data.as_any().is::<ArrayData<V>>()
    }

    #[inline]
    fn try_match(array: &'_ ArrayRef) -> Option<ArrayView<'_, V>> {
        let inner = array.0.data.as_any().downcast_ref::<ArrayData<V>>()?;
        // # Safety checked by `downcast_ref`.
        Some(unsafe { ArrayView::new_unchecked(array, &inner.data) })
    }
}
