// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use num_traits::AsPrimitive;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_mask::MaskValues;
use vortex_utils::aliases::hash_map::Entry;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::filter::append_filtered_slice;
use crate::arrays::varbinview::VarBinViewArrayExt;
use crate::arrays::varbinview::build_views::BinaryView;
use crate::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use crate::arrays::varbinview::build_views::extend_views;
use crate::arrays::varbinview::compact::BufferUtilization;
use crate::arrays::varbinview::compact::buffer_utilizations_for_mask;
use crate::builders::ArrayBuilder;
use crate::builders::LazyBitBufferBuilder;
use crate::canonical::Canonical;
use crate::dtype::DType;
use crate::dtype::NativePType;
use crate::scalar::Scalar;

/// The builder for building a [`VarBinViewArray`].
pub struct VarBinViewBuilder {
    dtype: DType,
    views_builder: BufferMut<BinaryView>,
    nulls: LazyBitBufferBuilder,
    completed: CompletedBuffers,
    in_progress: Option<ByteBufferMut>,
    growth_strategy: BufferGrowthStrategy,
    compaction_threshold: f64,
    allocator: BufferAllocatorRef,
}

impl VarBinViewBuilder {
    /// Creates a builder with room for `capacity` values.
    #[deprecated(note = "use `with_capacity_in` with an explicit allocator")]
    pub fn with_capacity(dtype: DType, capacity: usize) -> Self {
        Self::with_capacity_in(dtype, capacity, BufferAllocatorRef::statically_allocated())
    }

    /// Creates a builder with room for `capacity` values using `allocator`.
    pub fn with_capacity_in(dtype: DType, capacity: usize, allocator: BufferAllocatorRef) -> Self {
        Self::new_in(
            dtype,
            capacity,
            Default::default(),
            Default::default(),
            0.0,
            allocator,
        )
    }

    /// Creates a builder that deduplicates completed buffers.
    #[deprecated(note = "use `with_buffer_deduplication_in` with an explicit allocator")]
    pub fn with_buffer_deduplication(dtype: DType, capacity: usize) -> Self {
        Self::with_buffer_deduplication_in(
            dtype,
            capacity,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Creates a builder that deduplicates completed buffers using `allocator`.
    pub fn with_buffer_deduplication_in(
        dtype: DType,
        capacity: usize,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self::new_in(
            dtype,
            capacity,
            CompletedBuffers::Deduplicated(Default::default()),
            Default::default(),
            0.0,
            allocator,
        )
    }

    /// Creates a builder that compacts buffers below `compaction_threshold` utilization.
    #[deprecated(note = "use `with_compaction_in` with an explicit allocator")]
    pub fn with_compaction(dtype: DType, capacity: usize, compaction_threshold: f64) -> Self {
        Self::with_compaction_in(
            dtype,
            capacity,
            compaction_threshold,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Creates a compacting builder using `allocator`.
    pub fn with_compaction_in(
        dtype: DType,
        capacity: usize,
        compaction_threshold: f64,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self::new_in(
            dtype,
            capacity,
            Default::default(),
            Default::default(),
            compaction_threshold,
            allocator,
        )
    }

    /// Creates a builder with explicit buffer policies.
    #[deprecated(note = "use `new_in` with an explicit allocator")]
    pub fn new(
        dtype: DType,
        capacity: usize,
        completed: CompletedBuffers,
        growth_strategy: BufferGrowthStrategy,
        compaction_threshold: f64,
    ) -> Self {
        Self::new_in(
            dtype,
            capacity,
            completed,
            growth_strategy,
            compaction_threshold,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Creates a builder with explicit buffer policies and `allocator`.
    pub fn new_in(
        dtype: DType,
        capacity: usize,
        completed: CompletedBuffers,
        growth_strategy: BufferGrowthStrategy,
        compaction_threshold: f64,
        allocator: BufferAllocatorRef,
    ) -> Self {
        assert!(
            matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
            "VarBinViewBuilder DType must be Utf8 or Binary."
        );
        Self {
            views_builder: BufferMut::with_capacity_preferred_aligned_in(
                capacity,
                Alignment::of::<BinaryView>(),
                None,
                allocator.clone(),
            ),
            nulls: LazyBitBufferBuilder::new(capacity, allocator.clone()),
            completed,
            in_progress: None,
            dtype,
            growth_strategy,
            compaction_threshold,
            allocator,
        }
    }

    fn append_value_view(&mut self, value: &[u8]) {
        let length =
            u32::try_from(value.len()).vortex_expect("cannot have a single string >2^32 in length");
        if length <= 12 {
            self.views_builder.push(BinaryView::make_view(value, 0, 0));
            return;
        }

        let (buffer_idx, offset) = self.append_value_to_buffer(value);
        let view = BinaryView::make_view(value, buffer_idx, offset);
        self.views_builder.push(view);
    }

    fn validate_utf8(&self, value: &[u8]) {
        assert!(
            !self.dtype.is_utf8() || simdutf8::basic::from_utf8(value).is_ok(),
            "Utf8 values must be valid UTF-8"
        );
    }

    /// Appends a string without revalidating its UTF-8 bytes.
    pub(crate) fn append_str(&mut self, value: &str) {
        self.append_value_view(value.as_bytes());
        self.nulls.append_non_null();
    }

    /// Appends a value to the builder.
    ///
    /// # Panics
    ///
    /// Panics if the builder has dtype [`DType::Utf8`] and `value` is not valid UTF-8.
    pub fn append_value<S: AsRef<[u8]>>(&mut self, value: S) {
        let bytes = value.as_ref();
        self.validate_utf8(bytes);
        self.append_value_view(bytes);
        self.nulls.append_non_null();
    }

    /// Appends `n` copies of `value` as non-null entries.
    ///
    /// # Panics
    ///
    /// Panics for invalid UTF-8 if `n` is nonzero and the builder has dtype [`DType::Utf8`].
    pub fn append_n_values<S: AsRef<[u8]>>(&mut self, value: S, n: usize) {
        if n == 0 {
            return;
        }
        let bytes = value.as_ref();
        self.validate_utf8(bytes);
        let view = if bytes.len() <= BinaryView::MAX_INLINED_SIZE {
            BinaryView::make_view(bytes, 0, 0)
        } else {
            let (buffer_idx, offset) = self.append_value_to_buffer(bytes);
            BinaryView::make_view(bytes, buffer_idx, offset)
        };
        self.views_builder.push_n(view, n);
        self.nulls.append_n_non_nulls(n);
    }

    fn flush_in_progress(&mut self) {
        let Some(block) = self.in_progress.take() else {
            return;
        };

        assert!(block.len() < u32::MAX as usize, "Block too large");

        let initial_len = self.completed.len();
        self.completed.push(block.freeze());
        assert_eq!(
            self.completed.len(),
            initial_len + 1,
            "Invalid state, just completed block already exists"
        );
    }

    fn init_in_progress(&mut self, min_len: usize) {
        let next_buffer_size = self.growth_strategy.next_size() as usize;
        let to_reserve = next_buffer_size.max(min_len);
        self.in_progress = Some(ByteBufferMut::with_capacity_preferred_aligned_in(
            to_reserve,
            Alignment::of::<u8>(),
            None,
            self.allocator.clone(),
        ));
    }

    /// append a non inlined value to self.in_progress.
    fn append_value_to_buffer(&mut self, value: &[u8]) -> (u32, u32) {
        assert!(
            value.len() > BinaryView::MAX_INLINED_SIZE,
            "must inline small strings"
        );

        if let Some(in_progress) = &mut self.in_progress {
            let required_cap = in_progress.len() + value.len();
            if in_progress.capacity() < required_cap {
                self.flush_in_progress();
                self.init_in_progress(value.len());
            }
        } else {
            self.init_in_progress(value.len())
        };

        let in_progress = self
            .in_progress
            .as_mut()
            .vortex_expect("in_progress just set");

        let buffer_idx = self.completed.len();
        let offset = u32::try_from(in_progress.len()).vortex_expect("too many buffers");
        in_progress.extend_from_slice(value);

        (buffer_idx, offset)
    }

    pub fn completed_block_count(&self) -> u32 {
        self.completed.len()
    }

    /// Whether this builder compacts the data buffers it is handed. The lengths-driven and
    /// gather appends use this to gate their utilization measurement; the buffer-adopting escape
    /// hatches ([`append_views_built_at`](Self::append_views_built_at) and
    /// [`push_buffers`](Self::push_buffers)) always bypass it.
    fn compacts_buffers(&self) -> bool {
        self.compaction_threshold > 0.0
    }

    /// Adopts the buffers and views that `build` produces against the index its first buffer
    /// will land at.
    ///
    /// The builder flushes its staged bytes, then hands `build` the index the next data buffer
    /// will occupy; `build` returns data buffers — which land contiguously from that index — and
    /// one view per entry of `validity`, already referencing them. This is the escape hatch for
    /// an encoding that only discovers its views while walking its own byte format (e.g.
    /// length-prefixed frames), where the lengths-driven appends cannot apply; keeping the
    /// numbering inside this call is what makes the views come out right without a rebase pass.
    ///
    /// # Warning
    ///
    /// This method does not check utilization of the returned buffers. `build` must return
    /// buffers that are fully utilized by its views.
    ///
    /// # Panics
    ///
    /// Panics if `build` returns a different view count than `validity.len()`, or if this
    /// builder deduplicates buffers and already holds one of the returned buffers.
    pub fn append_views_built_at(
        &mut self,
        validity: &Mask,
        build: impl FnOnce(u32) -> VortexResult<(Vec<ByteBuffer>, Buffer<BinaryView>)>,
    ) -> VortexResult<()> {
        self.flush_in_progress();

        let start_index = self.completed.len();
        let (buffers, views) = build(start_index)?;
        assert_eq!(
            views.len(),
            validity.len(),
            "Must build one view per validity entry"
        );

        let expected_completed_len = start_index as usize + buffers.len();
        self.completed.extend_from_slice_unchecked(&buffers);
        assert_eq!(
            self.completed.len() as usize,
            expected_completed_len,
            "Some buffers already exist",
        );
        self.views_builder.extend_trusted(views.iter().copied());
        self.nulls.append_validity_mask(validity);

        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
        Ok(())
    }

    /// Adopts `buffers` as completed data buffers, returning the index each landed at.
    ///
    /// Views appended afterwards (e.g. via [`append_views_gathered`](Self::append_views_gathered)
    /// or [`append_views_scattered`](Self::append_views_scattered)) reference values through the
    /// returned indices. A deduplicating builder returns the existing index for a buffer it
    /// already holds, so repeated appends over shared storage — chunks gathered through one
    /// dictionary, slices of one array — adopt it once.
    ///
    /// # Warning
    ///
    /// Buffers are taken as they are, without utilization measurement; like
    /// [`append_views_built_at`](Self::append_views_built_at), this bypasses any compaction the
    /// builder was configured for. Scattered appends deliberately have these semantics;
    /// compacting paths that measure utilization use
    /// [`push_buffers_compacted`](Self::push_buffers_compacted) instead.
    fn push_buffers(&mut self, buffers: impl IntoIterator<Item = ByteBuffer>) -> Vec<u32> {
        self.flush_in_progress();
        buffers
            .into_iter()
            .map(|buffer| self.completed.push(buffer))
            .collect()
    }

    /// The compacting counterpart of [`push_buffers`](Self::push_buffers): adopts each buffer
    /// according to the [`CompactionStrategy`] its measured utilization earns — whole, sliced to
    /// its referenced range, or not at all. Views into the buffers must then be rebased through
    /// [`remap_view_compacted`](Self::remap_view_compacted), which routes views into unadopted
    /// buffers through the builder's own storage.
    fn push_buffers_compacted(
        &mut self,
        buffers: Vec<ByteBuffer>,
        utilizations: &[BufferUtilization],
    ) -> Vec<CompactedSlot> {
        self.flush_in_progress();

        let mut rewritten_bytes = 0usize;
        let slots = buffers
            .into_iter()
            .zip(utilizations)
            .map(|(buffer, utilization)| {
                match compaction_strategy(utilization, self.compaction_threshold, false) {
                    CompactionStrategy::KeepFull => CompactedSlot::Kept {
                        index: self.completed.push(buffer),
                    },
                    CompactionStrategy::Slice { start, end } => CompactedSlot::Sliced {
                        index: self
                            .completed
                            .push(buffer.slice(start as usize..end as usize)),
                        shift: start,
                    },
                    CompactionStrategy::Rewrite => {
                        rewritten_bytes += utilization.used() as usize;
                        CompactedSlot::Rewrite { source: buffer }
                    }
                }
            })
            .collect();

        // The measured bytes are an upper bound on what the remap copies. One block of that
        // size replaces the growth strategy's chain of small blocks and per-value capacity
        // misses.
        if rewritten_bytes > 0 && rewritten_bytes <= MAX_BUFFER_LEN {
            self.init_in_progress(rewritten_bytes);
        }

        slots
    }

    /// [`remap_view`] against [`CompactedSlot`]s: views into kept or sliced buffers are rebased
    /// onto the index those landed at, and a view into a rewritten buffer has its bytes copied
    /// into the builder's own storage. Inlined views pass through unchanged.
    fn remap_view_compacted(&mut self, view: BinaryView, slots: &[CompactedSlot]) -> BinaryView {
        if view.is_inlined() {
            return view;
        }
        let view_ref = view.as_view();
        match &slots[view_ref.buffer_index as usize] {
            CompactedSlot::Kept { index } => view_ref
                .with_buffer_and_offset(*index, view_ref.offset)
                .into(),
            CompactedSlot::Sliced { index, shift } => view_ref
                .with_buffer_and_offset(*index, view_ref.offset - shift)
                .into(),
            CompactedSlot::Rewrite { source } => {
                let bytes = &source.as_slice()[view_ref.as_range()];
                let (buffer_idx, offset) = self.append_value_to_buffer(bytes);
                view_ref.with_buffer_and_offset(buffer_idx, offset).into()
            }
        }
    }

    /// Appends `views[view_at(row)]` for each valid row and an empty view for each null row.
    ///
    /// The builder calls `view_at` only for rows marked valid in `validity`. Compaction can
    /// visit a row twice, so `view_at` **must** return the same index each time.
    ///
    /// Buffer indices in `views` refer to positions in `buffers`. The builder remaps them
    /// as it adopts the buffers. Compaction counts each source index once when deciding
    /// whether to keep, slice, or copy a buffer.
    ///
    /// # Panics
    ///
    /// Panics if a view or buffer index is out of bounds. Callers **must** check untrusted
    /// indices first because the builder can adopt buffers before the first lookup.
    pub fn append_views_gathered(
        &mut self,
        buffers: impl IntoIterator<Item = ByteBuffer>,
        views: &[BinaryView],
        validity: &Mask,
        view_at: impl Fn(usize) -> usize,
    ) {
        if self.compacts_buffers() {
            return self.append_views_gathered_compacted(
                buffers.into_iter().collect(),
                views,
                validity,
                view_at,
            );
        }

        let mapping = self.push_buffers(buffers);

        self.views_builder.reserve(validity.len());
        match validity {
            Mask::AllTrue(len) => {
                // NB: In the AVX2 benchmark, LLVM compiled the mapped extend_trusted loop
                // separately and stored the output pointer on every row.
                // https://github.com/vortex-data/vortex/blob/5036c68c8fb6844a1e50b5de77255e1e293f343c/vortex-arrow/benches/to_arrow.rs#L491
                let start = self.views_builder.len();
                let output = &mut self.views_builder.spare_capacity_mut()[..*len];
                for (row, slot) in output.iter_mut().enumerate() {
                    slot.write(remap_view(views[view_at(row)], &mapping));
                }
                // SAFETY: The loop initialized every slot in start..start + len.
                unsafe { self.views_builder.set_len(start + len) };
            }
            Mask::AllFalse(len) => self.views_builder.push_n(BinaryView::empty_view(), *len),
            Mask::Values(values) => {
                let bits = values.bit_buffer();
                let start = self.views_builder.len();
                self.views_builder
                    .push_n(BinaryView::empty_view(), bits.len());
                let gathered = &mut self.views_builder[start..];
                bits.for_each_set_index(|row| {
                    gathered[row] = remap_view(views[view_at(row)], &mapping);
                });
            }
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// Appends the views that `selection` selects, with no byte copy and no intermediate array.
    ///
    /// `buffers` are the data buffers the views reference, in the numbering the views use.
    /// `validity` has one entry per selected row. Null rows get an empty view, so their source
    /// views are never dereferenced and do not count toward buffer utilization.
    ///
    /// When the builder compacts buffers, utilization is measured from the selected valid views
    /// and each buffer is adopted, sliced, or rewritten accordingly.
    ///
    /// # Panics
    ///
    /// Panics if `selection` is not `views.len()` long, if `validity` is not
    /// `selection.true_count()` long, or if a selected valid view references a buffer index
    /// outside `buffers`.
    pub(crate) fn append_views_filtered(
        &mut self,
        buffers: impl IntoIterator<Item = ByteBuffer>,
        views: &[BinaryView],
        selection: &MaskValues,
        validity: &Mask,
    ) {
        assert_eq!(selection.len(), views.len());
        assert_eq!(selection.true_count(), validity.len());

        if validity.all_false() {
            self.views_builder
                .push_n(BinaryView::empty_view(), validity.len());
            self.nulls.append_validity_mask(validity);
            return;
        }

        let start = self.views_builder.len();
        append_filtered_slice(views, selection, &mut self.views_builder);
        if let AllOr::Some(bits) = validity.bit_buffer() {
            let selected = &mut self.views_builder[start..];
            bits.for_each_unset_index(|row| selected[row] = BinaryView::empty_view());
        }

        if self.compacts_buffers() {
            let buffers = buffers.into_iter().collect::<Vec<_>>();
            let mut utilizations = unmeasured_utilizations(&buffers);
            for view in &self.views_builder[start..] {
                measure_view(&mut utilizations, view);
            }

            let slots = self.push_buffers_compacted(buffers, &utilizations);
            for row in start..self.views_builder.len() {
                self.views_builder[row] =
                    self.remap_view_compacted(self.views_builder[row], &slots);
            }
        } else {
            let mapping = self.push_buffers(buffers);
            let is_identity = mapping
                .iter()
                .enumerate()
                .all(|(index, &landed)| landed as usize == index);
            if !is_identity {
                for view in &mut self.views_builder[start..] {
                    *view = remap_view(*view, &mapping);
                }
            }
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// The compacting arm of [`append_views_gathered`](Self::append_views_gathered): marks the
    /// source views the gather references, measures each buffer's utilization from just those —
    /// so entries gathered by many rows count once — and adopts the buffers through
    /// [`push_buffers_compacted`](Self::push_buffers_compacted). Each referenced source view is
    /// remapped once, so rows sharing an entry of a rewritten buffer share one copy of its bytes.
    fn append_views_gathered_compacted(
        &mut self,
        buffers: Vec<ByteBuffer>,
        views: &[BinaryView],
        validity: &Mask,
        view_at: impl Fn(usize) -> usize,
    ) {
        let mut referenced = vec![false; views.len()];
        match validity {
            Mask::AllTrue(len) => (0..*len).for_each(|row| referenced[view_at(row)] = true),
            Mask::AllFalse(_) => {}
            Mask::Values(values) => values
                .bit_buffer()
                .for_each_set_index(|row| referenced[view_at(row)] = true),
        }

        let mut utilizations = unmeasured_utilizations(&buffers);
        for (view, _) in views.iter().zip(&referenced).filter(|(_, used)| **used) {
            measure_view(&mut utilizations, view);
        }
        let slots = self.push_buffers_compacted(buffers, &utilizations);

        let mut remapped = vec![BinaryView::empty_view(); views.len()];
        for (idx, view) in views.iter().enumerate() {
            if referenced[idx] {
                remapped[idx] = self.remap_view_compacted(*view, &slots);
            }
        }

        self.views_builder.reserve(validity.len());
        match validity {
            Mask::AllTrue(len) => self
                .views_builder
                .extend_trusted((0..*len).map(|row| remapped[view_at(row)])),
            Mask::AllFalse(len) => self.views_builder.push_n(BinaryView::empty_view(), *len),
            Mask::Values(values) => {
                let bits = values.bit_buffer();
                let start = self.views_builder.len();
                self.views_builder
                    .push_n(BinaryView::empty_view(), bits.len());
                let gathered = &mut self.views_builder[start..];
                bits.for_each_set_index(|row| gathered[row] = remapped[view_at(row)]);
            }
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// Appends `len` rows that are `fill` everywhere except at the given patch rows.
    ///
    /// `buffers` — the data buffers `fill` and the patch views reference, in the numbering they
    /// use — are adopted through the builder's buffer storage and the views are rebased onto
    /// the indices they land at. `patches` yields `(row, view)` pairs with rows below `len`; the
    /// fill rows cost one bulk view fill and each patch one view write, with no byte copy.
    /// Validity is appended exactly as given — invalid rows keep whichever view they got.
    ///
    /// This append deliberately adopts the supplied buffers as-is, even when the builder is
    /// configured for compaction. Callers should use it only when retaining those buffers is
    /// acceptable.
    ///
    /// # Panics
    ///
    /// Panics if `validity` is not `len` long, a patch row is out of bounds, or a view references
    /// a buffer index outside `buffers`.
    pub fn append_views_scattered(
        &mut self,
        buffers: impl IntoIterator<Item = ByteBuffer>,
        len: usize,
        fill: BinaryView,
        patches: impl Iterator<Item = (usize, BinaryView)>,
        validity: &Mask,
    ) {
        assert_eq!(validity.len(), len, "Must have one validity entry per row");
        let mapping = self.push_buffers(buffers);

        let start = self.views_builder.len();
        self.views_builder.push_n(remap_view(fill, &mapping), len);
        let scattered = &mut self.views_builder[start..];
        for (row, view) in patches {
            scattered[row] = remap_view(view, &mapping);
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// Appends values laid end-to-end in `bytes`, one per entry of `lengths`.
    ///
    /// The builder adopts `bytes` as a data buffer without copying it (splitting it only past the
    /// `u32` view-offset limit) and builds the views directly into its own storage, so the whole
    /// append costs one view per row. Every length is consumed, including those for null rows, so
    /// the lengths must describe `bytes` exactly; bytes belonging to null rows are not retained
    /// when compaction rewrites the buffer.
    ///
    /// When the builder is configured to compact buffers, the utilization is measured from the
    /// lengths alone — only values too long to inline reference the buffer — and a heap below
    /// the threshold is rewritten to just those values instead of adopted, so callers never need
    /// a canonicalize-and-compact fallback.
    ///
    /// # Panics
    ///
    /// Panics if `lengths` and `validity` disagree in length or if the lengths do not describe
    /// `bytes` exactly.
    pub fn append_buffer_with_lengths<P: NativePType + AsPrimitive<usize>>(
        &mut self,
        bytes: ByteBuffer,
        lengths: &[P],
        validity: &Mask,
    ) {
        assert_eq!(
            lengths.len(),
            validity.len(),
            "Must have one length per validity entry"
        );
        self.append_buffer_views(&bytes, lengths.len(), validity, |i| lengths[i].as_());
    }

    /// [`append_buffer_with_lengths`](Self::append_buffer_with_lengths) for values described by
    /// an offsets buffer instead of lengths.
    ///
    /// `offsets` are absolute positions into `bytes` — the layout a
    /// [`VarBinArray`](crate::arrays::VarBinArray) stores — so there is one more offset than there
    /// are values, and only the `offsets[0]..offsets[last]` range of `bytes` is adopted, again
    /// without copying.
    ///
    /// # Panics
    ///
    /// Panics if `offsets` does not hold exactly one more entry than `validity`, or if the offsets
    /// are not monotonically non-decreasing positions within `bytes`.
    pub fn append_buffer_with_offsets<P: NativePType + AsPrimitive<usize>>(
        &mut self,
        bytes: ByteBuffer,
        offsets: &[P],
        validity: &Mask,
    ) {
        assert_eq!(
            offsets.len(),
            validity.len() + 1,
            "Must have one more offset than validity entries"
        );
        let first: usize = offsets[0].as_();
        let last: usize = offsets[offsets.len() - 1].as_();
        let bytes = bytes.slice(first..last);
        // Wrapping keeps corrupt non-monotonic offsets from panicking on the subtraction itself;
        // the wrapped length then fails the in-bounds checks of the view-building loop.
        self.append_buffer_views(&bytes, validity.len(), validity, |i| {
            AsPrimitive::<usize>::as_(offsets[i + 1])
                .wrapping_sub(AsPrimitive::<usize>::as_(offsets[i]))
        });
    }

    /// Shared tail of the bulk buffer appends: builds the views straight into the builder's views
    /// storage, then adopts the buffer segments and the validity.
    fn append_buffer_views(
        &mut self,
        bytes: &ByteBuffer,
        count: usize,
        validity: &Mask,
        len_at: impl Fn(usize) -> usize,
    ) {
        self.flush_in_progress();

        // A compacting builder measures utilization before adopting the buffer. Only values too
        // long to inline reference the heap, so the measurement is one pass over the lengths and
        // never touches the bytes. Heaps past the single-buffer limit are adopted as they are:
        // they roll over into multiple buffers, and per-segment accounting is not worth the rare
        // >2GiB case.
        if self.compacts_buffers() && bytes.len() <= MAX_BUFFER_LEN {
            let referenced: usize = match validity.bit_buffer() {
                AllOr::All => (0..count)
                    .map(&len_at)
                    .filter(|len| *len > BinaryView::MAX_INLINED_SIZE)
                    .sum(),
                AllOr::None => 0,
                AllOr::Some(b) => {
                    let mut sum = 0;
                    b.for_each_set_index(|idx| {
                        let len = len_at(idx);
                        if len > BinaryView::MAX_INLINED_SIZE {
                            sum += len;
                        }
                    });
                    sum
                }
            };
            #[expect(clippy::cast_precision_loss)]
            if (referenced as f64) < self.compaction_threshold * (bytes.len() as f64) {
                return self
                    .append_buffer_views_rewritten(bytes, count, validity, len_at, referenced);
            }
        }

        let start_view = self.views_builder.len();
        let start_index = self.completed.len();
        let segments = extend_views(
            &mut self.views_builder,
            start_index,
            MAX_BUFFER_LEN,
            bytes,
            count,
            len_at,
        );

        match &mut self.completed {
            CompletedBuffers::Default(buffers) => {
                assert!(
                    buffers.len() + segments.len() <= u32::MAX as usize,
                    "Too many blocks"
                );
                buffers.extend(segments);
            }
            CompletedBuffers::Deduplicated(buffers) => {
                let actual_indices: Vec<u32> = segments
                    .into_iter()
                    .map(|segment| buffers.push(segment))
                    .collect();
                let needs_remap = actual_indices
                    .iter()
                    .zip(start_index..)
                    .any(|(&actual, expected)| actual != expected);
                if needs_remap {
                    for view in &mut self.views_builder[start_view..] {
                        if !view.is_inlined() {
                            let seg_idx = (view.as_view().buffer_index - start_index) as usize;
                            view.as_view_mut().buffer_index = actual_indices[seg_idx];
                        }
                    }
                }
            }
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// The under-utilized arm of [`append_buffer_views`](Self::append_buffer_views): copies only
    /// the values that actually reference the heap into a compact buffer, sized `referenced`,
    /// instead of adopting the whole heap. A fully-inlined append pushes no buffer at all.
    fn append_buffer_views_rewritten(
        &mut self,
        bytes: &ByteBuffer,
        count: usize,
        validity: &Mask,
        len_at: impl Fn(usize) -> usize,
        referenced: usize,
    ) {
        let buf_index = self.completed.len();
        let mut compact = ByteBufferMut::with_capacity_in(referenced, self.allocator.clone());
        self.views_builder.reserve(count);

        let data = bytes.as_slice();
        let mut offset = 0usize;
        for (i, is_valid) in validity.iter().enumerate() {
            let len = len_at(i);
            let value = &data[offset..offset + len];
            let view = if !is_valid {
                BinaryView::empty_view()
            } else if len > BinaryView::MAX_INLINED_SIZE {
                // In `u32` range: `referenced <= bytes.len() <= MAX_BUFFER_LEN` (checked by the
                // caller), and `compact` never grows past `referenced`.
                #[expect(clippy::cast_possible_truncation)]
                let view = BinaryView::make_view(value, buf_index, compact.len() as u32);
                compact.extend_from_slice(value);
                view
            } else {
                BinaryView::make_view(value, buf_index, 0)
            };
            self.views_builder.push(view);
            offset += len;
        }
        assert_eq!(
            offset,
            data.len(),
            "value lengths must describe the byte heap exactly"
        );

        if !compact.is_empty() {
            let pushed_index = self.completed.push(compact.freeze());
            assert_eq!(pushed_index, buf_index, "Buffer already exists");
        }

        self.nulls.append_validity_mask(validity);
        debug_assert_eq!(self.nulls.len(), self.views_builder.len());
    }

    /// Finishes the builder directly into a [`VarBinViewArray`].
    pub fn finish_into_varbinview(&mut self) -> VarBinViewArray {
        self.flush_in_progress();
        let buffers = self.completed.take();

        assert_eq!(
            self.views_builder.len(),
            self.nulls.len(),
            "View and validity length must match"
        );

        let validity = self.nulls.finish_with_nullability(self.dtype.nullability());

        let views = std::mem::replace(
            &mut self.views_builder,
            BufferMut::empty_aligned_in(Alignment::of::<BinaryView>(), self.allocator.clone()),
        )
        .freeze();

        // SAFETY: the builder methods check safety at each step.
        unsafe {
            VarBinViewArray::new_unchecked(views, buffers.finish(), self.dtype.clone(), validity)
        }
    }

    pub(crate) fn all_buffers_kept(
        utilizations: &[BufferUtilization],
        threshold: f64,
        slice_subranges: bool,
    ) -> bool {
        threshold <= 0.0
            || utilizations.iter().all(|u| {
                compaction_strategy(u, threshold, slice_subranges) == CompactionStrategy::KeepFull
            })
    }

    pub(crate) fn append_varbinview_array(
        &mut self,
        array: ArrayView<'_, VarBinView>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let mask = array.varbinview_validity().execute_mask(array.len(), ctx)?;
        let buffers = if self.compaction_threshold <= 0.0 {
            BuffersWithOffsets::all_kept_unmodified(array)
        } else {
            let utilizations =
                buffer_utilizations_for_mask(array.views(), array.data_buffers(), &mask);
            BuffersWithOffsets::from_utilizations(
                array,
                &utilizations,
                self.compaction_threshold,
                false,
            )
        };
        self.append_varbinview_array_with_buffers(array, &mask, buffers);
        Ok(())
    }

    pub(crate) fn append_varbinview_array_with_utilizations(
        &mut self,
        array: ArrayView<'_, VarBinView>,
        mask: &Mask,
        utilizations: &[BufferUtilization],
        slice_subranges: bool,
    ) {
        let buffers = BuffersWithOffsets::from_utilizations(
            array,
            utilizations,
            self.compaction_threshold,
            slice_subranges,
        );
        self.append_varbinview_array_with_buffers(array, mask, buffers);
    }

    fn append_varbinview_array_with_buffers(
        &mut self,
        array: ArrayView<'_, VarBinView>,
        mask: &Mask,
        buffers: BuffersWithOffsets,
    ) {
        self.flush_in_progress();

        self.nulls.append_validity_mask(mask);

        let view_adjustment = self.completed.extend_from_compaction(buffers);

        match view_adjustment {
            ViewAdjustment::Precomputed(adjustment) => match mask {
                Mask::AllTrue(_) => self.views_builder.extend_trusted(
                    array
                        .views()
                        .iter()
                        .map(|view| adjustment.adjust_view(view)),
                ),
                Mask::AllFalse(_) => {
                    self.views_builder
                        .push_n(BinaryView::empty_view(), array.len());
                }
                Mask::Values(v) => {
                    let views = array.views();
                    let start = self.views_builder.len();
                    self.views_builder
                        .push_n(BinaryView::empty_view(), array.len());
                    v.bit_buffer().for_each_set_index(|idx| {
                        self.views_builder[start + idx] = adjustment.adjust_view(&views[idx]);
                    });
                }
            },
            ViewAdjustment::Rewriting(adjustment) => match mask {
                Mask::AllTrue(_) => {
                    for (idx, &view) in array.views().iter().enumerate() {
                        let new_view = self.push_view(view, &adjustment, array, idx);
                        self.views_builder.push(new_view);
                    }
                }
                Mask::AllFalse(_) => {
                    self.views_builder
                        .push_n(BinaryView::empty_view(), array.len());
                }
                Mask::Values(v) => {
                    let views = array.views();
                    let start = self.views_builder.len();
                    self.views_builder
                        .push_n(BinaryView::empty_view(), array.len());
                    v.bit_buffer().for_each_set_index(|idx| {
                        let new_view = self.push_view(views[idx], &adjustment, array, idx);
                        self.views_builder[start + idx] = new_view;
                    });
                }
            },
        }
    }
}

impl ArrayBuilder for VarBinViewBuilder {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn len(&self) -> usize {
        self.nulls.len()
    }

    fn append_zeros(&mut self, n: usize) {
        self.views_builder.push_n(BinaryView::empty_view(), n);
        self.nulls.append_n_non_nulls(n);
    }

    unsafe fn append_nulls_unchecked(&mut self, n: usize) {
        self.views_builder.push_n(BinaryView::empty_view(), n);
        self.nulls.append_n_nulls(n);
    }

    fn append_scalar(&mut self, scalar: &Scalar) -> VortexResult<()> {
        vortex_ensure_eq!(
            scalar.dtype(),
            self.dtype(),
            "VarBinViewBuilder received a scalar with the wrong dtype"
        );

        match self.dtype() {
            DType::Utf8(_) => match scalar.as_utf8().value() {
                Some(value) => self.append_str(value),
                None => self.append_null(),
            },
            DType::Binary(_) => match scalar.as_binary().value() {
                Some(value) => self.append_value(value),
                None => self.append_null(),
            },
            _ => vortex_bail!(
                "VarBinViewBuilder can only handle Utf8 or Binary scalars, got {:?}",
                scalar.dtype()
            ),
        }

        Ok(())
    }

    fn reserve_exact(&mut self, additional: usize) {
        self.views_builder.reserve(additional);
        self.nulls.reserve_exact(additional);
    }

    fn finish(&mut self) -> ArrayRef {
        self.finish_into_varbinview().into_array()
    }

    fn finish_into_canonical(&mut self, _ctx: &mut ExecutionCtx) -> Canonical {
        Canonical::VarBinView(self.finish_into_varbinview())
    }
}

impl VarBinViewBuilder {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn push_view(
        &mut self,
        view: BinaryView,
        adjustment: &RewritingViewAdjustment,
        array: ArrayView<'_, VarBinView>,
        idx: usize,
    ) -> BinaryView {
        if view.is_inlined() {
            view
        } else if let Some(adjusted) = adjustment.adjust_view(&view) {
            adjusted
        } else {
            let bytes = array.bytes_at(idx);
            let (new_buf_idx, new_offset) = self.append_value_to_buffer(&bytes);
            BinaryView::make_view(bytes.as_slice(), new_buf_idx, new_offset)
        }
    }
}

/// Rebases a view built against a local buffer numbering onto the builder indices those buffers
/// landed at, i.e. `mapping[i]` is where the caller's buffer `i` went. Inlined views carry no
/// buffer reference and pass through unchanged.
#[inline]
fn remap_view(view: BinaryView, mapping: &[u32]) -> BinaryView {
    if view.is_inlined() {
        view
    } else {
        let view_ref = view.as_view();
        view_ref
            .with_buffer_and_offset(mapping[view_ref.buffer_index as usize], view_ref.offset)
            .into()
    }
}

/// Where a caller's buffer went under `VarBinViewBuilder::push_buffers_compacted`.
enum CompactedSlot {
    /// Adopted whole at this index.
    Kept { index: u32 },
    /// Adopted at this index as the slice starting `shift` bytes in, so view offsets shift down.
    Sliced { index: u32, shift: u32 },
    /// Not adopted: each referenced view's bytes are copied out of the source buffer into the
    /// builder's own storage.
    Rewrite { source: ByteBuffer },
}

/// One unmeasured [`BufferUtilization`] per buffer, ready for [`measure_view`] passes.
fn unmeasured_utilizations(buffers: &[ByteBuffer]) -> Vec<BufferUtilization> {
    buffers
        .iter()
        .map(|buffer| {
            // Views address at most `u32` offsets, so measuring an oversized buffer against the
            // saturated length under-reports utilization, which can only compact harder — and its
            // unaddressable tail is dead weight worth compacting anyway.
            BufferUtilization::zero(u32::try_from(buffer.len()).unwrap_or(u32::MAX))
        })
        .collect()
}

/// Counts `view`'s bytes against the buffer it references; inlined views reference none.
fn measure_view(utilizations: &mut [BufferUtilization], view: &BinaryView) {
    if !view.is_inlined() {
        let view_ref = view.as_view();
        utilizations[view_ref.buffer_index as usize].add(view_ref.offset, view_ref.size);
    }
}

pub enum CompletedBuffers {
    Default(Vec<ByteBuffer>),
    Deduplicated(DeduplicatedBuffers),
}

impl Default for CompletedBuffers {
    fn default() -> Self {
        Self::Default(Vec::new())
    }
}

// Self::push enforces len < u32::max
#[expect(clippy::cast_possible_truncation)]
impl CompletedBuffers {
    fn len(&self) -> u32 {
        match self {
            Self::Default(buffers) => buffers.len() as u32,
            Self::Deduplicated(buffers) => buffers.len(),
        }
    }

    /// Push a new block, returning the index it landed at (or, when deduplicating, the index of
    /// the identical block already held).
    fn push(&mut self, block: ByteBuffer) -> u32 {
        match self {
            Self::Default(buffers) => {
                assert!(buffers.len() < u32::MAX as usize, "Too many blocks");
                buffers.push(block);
                self.len() - 1
            }
            Self::Deduplicated(buffers) => buffers.push(block),
        }
    }

    /// Does not compact buffers, bypasses utilization checks.
    fn extend_from_slice_unchecked(&mut self, buffers: &[ByteBuffer]) {
        for buffer in buffers {
            self.push(buffer.clone());
        }
    }

    fn extend_from_compaction(&mut self, buffers: BuffersWithOffsets) -> ViewAdjustment {
        match (self, buffers) {
            (
                Self::Default(completed_buffers),
                BuffersWithOffsets::AllKept { buffers, offsets },
            ) => {
                let buffer_offset = completed_buffers.len() as u32;
                completed_buffers.extend_from_slice(&buffers);
                ViewAdjustment::shift(buffer_offset, offsets)
            }
            (
                Self::Default(completed_buffers),
                BuffersWithOffsets::SomeCompacted { buffers, offsets },
            ) => {
                let lookup = buffers
                    .iter()
                    .map(|maybe_buffer| {
                        maybe_buffer.as_ref().map(|buffer| {
                            completed_buffers.push(buffer.clone());
                            completed_buffers.len() as u32 - 1
                        })
                    })
                    .collect();
                ViewAdjustment::rewriting(lookup, offsets)
            }

            (
                Self::Deduplicated(completed_buffers),
                BuffersWithOffsets::AllKept { buffers, offsets },
            ) => {
                let buffer_lookup = completed_buffers.extend_from_iter(buffers.iter().cloned());
                ViewAdjustment::lookup(buffer_lookup, offsets)
            }
            (
                Self::Deduplicated(completed_buffers),
                BuffersWithOffsets::SomeCompacted { buffers, offsets },
            ) => {
                let buffer_lookup = completed_buffers.extend_from_option_slice(&buffers);
                ViewAdjustment::rewriting(buffer_lookup, offsets)
            }
        }
    }

    fn take(&mut self) -> Self {
        match self {
            Self::Default(buffers) => Self::Default(std::mem::take(buffers)),
            Self::Deduplicated(buffers) => Self::Deduplicated(std::mem::take(buffers)),
        }
    }

    fn finish(self) -> Arc<[ByteBuffer]> {
        match self {
            Self::Default(buffers) => Arc::from(buffers),
            Self::Deduplicated(buffers) => buffers.finish(),
        }
    }
}

#[derive(Default)]
pub struct DeduplicatedBuffers {
    buffers: Vec<ByteBuffer>,
    buffer_to_idx: HashMap<BufferId, u32>,
}

impl DeduplicatedBuffers {
    // Self::push enforces len < u32::max
    #[expect(clippy::cast_possible_truncation)]
    fn len(&self) -> u32 {
        self.buffers.len() as u32
    }

    /// Push a new block if not seen before. Returns the idx of the block.
    pub(crate) fn push(&mut self, block: ByteBuffer) -> u32 {
        assert!(self.buffers.len() < u32::MAX as usize, "Too many blocks");

        let initial_len = self.len();
        let id = BufferId::from(&block);
        match self.buffer_to_idx.entry(id) {
            Entry::Occupied(idx) => *idx.get(),
            Entry::Vacant(entry) => {
                let idx = initial_len;
                entry.insert(idx);
                self.buffers.push(block);
                idx
            }
        }
    }

    pub(crate) fn extend_from_option_slice(
        &mut self,
        buffers: &[Option<ByteBuffer>],
    ) -> Vec<Option<u32>> {
        buffers
            .iter()
            .map(|buffer| buffer.as_ref().map(|buf| self.push(buf.clone())))
            .collect()
    }

    /// Pushes each of `buffers`, returning the index of each in the deduplicated buffers.
    pub fn extend_from_iter(&mut self, buffers: impl Iterator<Item = ByteBuffer>) -> Vec<u32> {
        buffers.map(|buffer| self.push(buffer)).collect()
    }

    /// The deduplicated buffers, in the order they were first pushed.
    pub fn finish(self) -> Arc<[ByteBuffer]> {
        Arc::from(self.buffers)
    }
}

#[derive(PartialEq, Eq, Hash)]
struct BufferId {
    // *const u8 stored as usize for `Send`
    ptr: usize,
    len: usize,
}

impl BufferId {
    fn from(buffer: &ByteBuffer) -> Self {
        let slice = buffer.as_slice();
        Self {
            ptr: slice.as_ptr() as usize,
            len: slice.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum BufferGrowthStrategy {
    /// Use a fixed buffer size for all allocations.
    Fixed { size: u32 },
    /// Use exponential growth starting from initial_size, doubling until max_size.
    Exponential { current_size: u32, max_size: u32 },
}

impl Default for BufferGrowthStrategy {
    fn default() -> Self {
        Self::Exponential {
            current_size: 4 * 1024,    // 4KB starting size
            max_size: 2 * 1024 * 1024, // 2MB max size
        }
    }
}

impl BufferGrowthStrategy {
    pub fn fixed(size: u32) -> Self {
        Self::Fixed { size }
    }

    pub fn exponential(initial_size: u32, max_size: u32) -> Self {
        Self::Exponential {
            current_size: initial_size,
            max_size,
        }
    }

    /// Returns the next buffer size to allocate and updates internal state.
    pub fn next_size(&mut self) -> u32 {
        match self {
            Self::Fixed { size } => *size,
            Self::Exponential {
                current_size,
                max_size,
            } => {
                let result = *current_size;
                if *current_size < *max_size {
                    *current_size = current_size.saturating_mul(2).min(*max_size);
                }
                result
            }
        }
    }
}

enum BuffersWithOffsets {
    AllKept {
        buffers: Arc<[ByteBuffer]>,
        offsets: Option<Vec<u32>>,
    },
    SomeCompacted {
        buffers: Vec<Option<ByteBuffer>>,
        offsets: Option<Vec<u32>>,
    },
}

impl BuffersWithOffsets {
    pub fn from_utilizations(
        array: ArrayView<'_, VarBinView>,
        buffer_utilizations: &[BufferUtilization],
        compaction_threshold: f64,
        slice_subranges: bool,
    ) -> Self {
        if compaction_threshold <= 0.0 {
            return Self::all_kept_unmodified(array);
        }

        let mut has_rewrite = false;
        let mut has_nonzero_offset = false;
        for utilization in buffer_utilizations.iter() {
            match compaction_strategy(utilization, compaction_threshold, slice_subranges) {
                CompactionStrategy::KeepFull => continue,
                CompactionStrategy::Slice { .. } => has_nonzero_offset = true,
                CompactionStrategy::Rewrite => has_rewrite = true,
            }
        }

        let buffers_with_offsets_iter = buffer_utilizations
            .iter()
            .zip(array.data_buffers().iter())
            .map(|(utilization, buffer)| {
                match compaction_strategy(utilization, compaction_threshold, slice_subranges) {
                    CompactionStrategy::KeepFull => (Some(buffer.as_host().clone()), 0),
                    CompactionStrategy::Slice { start, end } => (
                        Some(buffer.as_host().slice(start as usize..end as usize)),
                        start,
                    ),
                    CompactionStrategy::Rewrite => (None, 0),
                }
            });

        match (has_rewrite, has_nonzero_offset) {
            // keep all buffers
            (false, false) => {
                let buffers: Vec<_> = buffers_with_offsets_iter
                    .map(|(b, _)| b.vortex_expect("already checked for rewrite"))
                    .collect();
                Self::AllKept {
                    buffers: Arc::from(buffers),
                    offsets: None,
                }
            }
            // rewrite, all zero offsets
            (true, false) => {
                let buffers: Vec<_> = buffers_with_offsets_iter.map(|(b, _)| b).collect();
                Self::SomeCompacted {
                    buffers,
                    offsets: None,
                }
            }
            // keep all buffers, but some have offsets
            (false, true) => {
                let (buffers, offsets): (Vec<_>, _) = buffers_with_offsets_iter
                    .map(|(buffer, offset)| {
                        (buffer.vortex_expect("already checked for rewrite"), offset)
                    })
                    .collect();
                Self::AllKept {
                    buffers: Arc::from(buffers),
                    offsets: Some(offsets),
                }
            }
            // rewrite and some have offsets
            (true, true) => {
                let (buffers, offsets) = buffers_with_offsets_iter.collect();
                Self::SomeCompacted {
                    buffers,
                    offsets: Some(offsets),
                }
            }
        }
    }

    pub fn all_kept_unmodified(array: ArrayView<'_, VarBinView>) -> Self {
        Self::AllKept {
            buffers: Arc::from(
                array
                    .data_buffers()
                    .iter()
                    .cloned()
                    .map(|b| b.unwrap_host())
                    .collect_vec(),
            ),
            offsets: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompactionStrategy {
    KeepFull,
    /// Slice the buffer to [start, end) range
    Slice {
        start: u32,
        end: u32,
    },
    /// Rewrite data into new compacted buffer
    Rewrite,
}

fn compaction_strategy(
    buffer_utilization: &BufferUtilization,
    threshold: f64,
    slice_subranges: bool,
) -> CompactionStrategy {
    if buffer_utilization.used() == 0 {
        return CompactionStrategy::Rewrite;
    }
    let Range { start, end } = buffer_utilization.range();
    let is_strict_subrange = start > 0 || end < buffer_utilization.len();
    if (!slice_subranges || !is_strict_subrange)
        && buffer_utilization.overall_utilization() >= threshold
    {
        CompactionStrategy::KeepFull
    } else if buffer_utilization.range_utilization() >= threshold {
        CompactionStrategy::Slice { start, end }
    } else {
        CompactionStrategy::Rewrite
    }
}

enum ViewAdjustment {
    Precomputed(PrecomputedViewAdjustment),
    Rewriting(RewritingViewAdjustment),
}

impl ViewAdjustment {
    fn shift(buffer_offset: u32, offsets: Option<Vec<u32>>) -> Self {
        Self::Precomputed(PrecomputedViewAdjustment::Shift {
            buffer_offset,
            offsets,
        })
    }

    fn lookup(buffer_lookup: Vec<u32>, offsets: Option<Vec<u32>>) -> Self {
        Self::Precomputed(PrecomputedViewAdjustment::Lookup {
            buffer_lookup,
            offsets,
        })
    }

    fn rewriting(buffer_lookup: Vec<Option<u32>>, offsets: Option<Vec<u32>>) -> Self {
        Self::Rewriting(RewritingViewAdjustment {
            buffer_lookup,
            offsets,
        })
    }
}

// Care when adding new variants or fields in this enum, it will mess with inlining if it gets too big
enum PrecomputedViewAdjustment {
    Shift {
        buffer_offset: u32,
        offsets: Option<Vec<u32>>,
    },
    Lookup {
        buffer_lookup: Vec<u32>,
        offsets: Option<Vec<u32>>,
    },
}

impl PrecomputedViewAdjustment {
    #[inline]
    fn adjust_view(&self, view: &BinaryView) -> BinaryView {
        if view.is_inlined() {
            return *view;
        }
        let view_ref = view.as_view();
        match self {
            Self::Shift {
                buffer_offset,
                offsets,
            } => {
                let b_idx = view_ref.buffer_index;
                let offset_shift = offsets
                    .as_ref()
                    .map(|o| o[b_idx as usize])
                    .unwrap_or_default();

                // If offset < offset_shift, this view was invalid and wasn't counted in buffer_utilizations.
                // Return an empty view to match how invalid views are handled in the Rewriting path.
                if view_ref.offset < offset_shift {
                    return BinaryView::empty_view();
                }

                view_ref
                    .with_buffer_and_offset(b_idx + buffer_offset, view_ref.offset - offset_shift)
            }
            Self::Lookup {
                buffer_lookup,
                offsets,
            } => {
                let b_idx = view_ref.buffer_index;
                let buffer = buffer_lookup[b_idx as usize];
                let offset_shift = offsets
                    .as_ref()
                    .map(|o| o[b_idx as usize])
                    .unwrap_or_default();

                // If offset < offset_shift, this view was invalid and wasn't counted in buffer_utilizations.
                // Return an empty view to match how invalid views are handled in the Rewriting path.
                if view_ref.offset < offset_shift {
                    return BinaryView::empty_view();
                }

                view_ref.with_buffer_and_offset(buffer, view_ref.offset - offset_shift)
            }
        }
        .into()
    }
}

struct RewritingViewAdjustment {
    buffer_lookup: Vec<Option<u32>>,
    offsets: Option<Vec<u32>>,
}

impl RewritingViewAdjustment {
    /// Can return None if this view can't be adjusted, because there is no precomputed lookup
    /// for the current buffer.
    #[inline]
    fn adjust_view(&self, view: &BinaryView) -> Option<BinaryView> {
        if view.is_inlined() {
            return Some(*view);
        }

        let view_ref = view.as_view();
        self.buffer_lookup[view_ref.buffer_index as usize].map(|buffer| {
            let offset_shift = self
                .offsets
                .as_ref()
                .map(|o| o[view_ref.buffer_index as usize])
                .unwrap_or_default();
            view_ref
                .with_buffer_and_offset(buffer, view_ref.offset - offset_shift)
                .into()
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::BufferAllocatorRef;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::assert_arrays_eq;
    use crate::builders::ArrayBuilder;
    use crate::builders::VarBinViewBuilder;
    use crate::builders::varbinview::VarBinViewArray;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// A long-enough value that a view over it must reference a data buffer.
    const LONG: &str = "a value that is far too long to inline";

    /// The heap is adopted zero-copy as a data buffer, the views are built against it in place,
    /// and the append composes with staged in-progress bytes on either side.
    #[test]
    fn test_append_buffer_with_lengths() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            8,
            BufferAllocatorRef::statically_allocated(),
        );

        // Stages an in-progress buffer the bulk append has to flush first.
        builder.append_value(LONG);

        let heap = ByteBuffer::copy_from([LONG.as_bytes(), b"", b"tiny"].concat());
        let heap_ptr = heap.as_ptr();
        let lengths = [u32::try_from(LONG.len()).unwrap(), 0, 4];
        builder.append_buffer_with_lengths(heap, &lengths, &Mask::from_iter([true, false, true]));

        builder.append_value("tail");

        let actual = builder.finish_into_varbinview();
        // The adopted heap sits after the flushed in-progress buffer, untouched.
        assert_eq!(actual.data_buffers()[1].as_host().as_ptr(), heap_ptr);

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some(LONG),
            Some(LONG),
            None,
            Some("tiny"),
            Some("tail"),
        ]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// Offsets need not start at zero: only the referenced range of the heap is adopted.
    #[test]
    fn test_append_buffer_with_offsets() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            8,
            BufferAllocatorRef::statically_allocated(),
        );

        let heap = ByteBuffer::copy_from(format!("..{LONG}tiny!!"));
        let long_len = u32::try_from(LONG.len()).unwrap();
        let offsets = [2u32, 2 + long_len, 2 + long_len, 2 + long_len + 4];
        builder.append_buffer_with_offsets(
            heap.clone(),
            &offsets,
            &Mask::from_iter([true, false, true]),
        );

        let actual = builder.finish_into_varbinview();
        // Zero-copy adoption of just the `offsets[0]..offsets[last]` range.
        // SAFETY: offset 2 is in bounds of the heap.
        assert_eq!(actual.data_buffers()[0].as_host().as_ptr(), unsafe {
            heap.as_ptr().add(2)
        });
        assert_eq!(
            actual.data_buffers()[0].len(),
            LONG.len() + 4,
            "only the referenced range must be adopted"
        );

        let expected =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), None, Some("tiny")]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A compacting builder must measure the heap it is handed: values short enough to inline
    /// never reference it, so an under-utilized heap is rewritten to just the referencing values.
    #[test]
    fn test_append_buffer_with_lengths_compacts_underutilized_heap() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            4,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );

        let heap = ByteBuffer::copy_from([b"short".as_slice(), LONG.as_bytes(), b"tiny"].concat());
        let lengths = [5u32, u32::try_from(LONG.len()).unwrap(), 4];
        builder.append_buffer_with_lengths(heap, &lengths, &Mask::new_true(3));

        let actual = builder.finish_into_varbinview();
        assert_eq!(actual.data_buffers().len(), 1);
        assert_eq!(
            actual.data_buffers()[0].len(),
            LONG.len(),
            "the compact buffer must hold only the non-inlined values"
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("short"),
            Some(LONG),
            Some("tiny"),
        ]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// Rewriting an under-utilized heap must consume null values' spans without retaining their
    /// bytes or producing views that reference them.
    #[test]
    fn test_append_buffer_with_lengths_compaction_skips_null_bytes() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            2,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );

        let heap = ByteBuffer::copy_from([LONG.as_bytes(), LONG.as_bytes()].concat());
        let lengths = [u32::try_from(LONG.len()).unwrap(); 2];
        builder.append_buffer_with_lengths(heap, &lengths, &Mask::from_iter([false, true]));

        let actual = builder.finish_into_varbinview();
        assert_eq!(actual.data_buffers().len(), 1);
        assert_eq!(
            actual.data_buffers()[0].len(),
            LONG.len(),
            "the compact buffer must omit bytes belonging to null rows"
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([None::<&str>, Some(LONG)]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// `push_buffers` returns where each buffer landed, and a deduplicating builder maps a
    /// re-pushed buffer back to its existing index instead of holding it twice.
    #[test]
    fn test_push_buffers_deduplicates() {
        let mut builder = VarBinViewBuilder::with_buffer_deduplication_in(
            DType::Utf8(Nullability::Nullable),
            8,
            BufferAllocatorRef::statically_allocated(),
        );

        let first = ByteBuffer::copy_from(LONG);
        let second = ByteBuffer::copy_from("another value far too long to inline");

        assert_eq!(
            builder.push_buffers([first.clone(), second.clone()]),
            [0, 1]
        );
        assert_eq!(builder.push_buffers([second, first]), [1, 0]);
        assert_eq!(builder.completed_block_count(), 2);
    }

    /// Gathered views are rebased onto wherever the pushed buffers landed, and null rows never
    /// resolve their index.
    #[test]
    fn test_append_views_gathered() {
        let mut ctx = SESSION.create_execution_ctx();
        let dictionary = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("tiny"),
            Some(LONG),
            Some("small"),
        ]);
        let buffers = dictionary
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>();

        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            8,
            BufferAllocatorRef::statically_allocated(),
        );
        // Stages an in-progress buffer that the gather has to flush ahead of its own buffers.
        builder.append_value(LONG);

        let codes: [usize; 4] = [1, 0, usize::MAX, 2];
        let views = dictionary.views();
        builder.append_views_gathered(
            buffers,
            views,
            &Mask::from_iter([true, true, false, true]),
            // The null row's code is garbage; the builder must not look it up.
            |row| codes[row],
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some(LONG),
            Some(LONG),
            Some("tiny"),
            None,
            Some("small"),
        ]);
        assert_arrays_eq!(builder.finish_into_varbinview(), expected, &mut ctx);
    }

    /// Scattered patches overwrite the fill view at their rows, and both are rebased onto the
    /// adopted buffers.
    #[test]
    fn test_append_views_scattered() {
        use crate::arrays::varbinview::build_views::BinaryView;

        let mut ctx = SESSION.create_execution_ctx();
        let patch_values =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), Some("tiny")]);
        let mut buffers = patch_values
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>();

        let fill_bytes = ByteBuffer::copy_from("a fill value too long to inline");
        buffers.push(fill_bytes.clone());
        let fill = BinaryView::make_view(
            fill_bytes.as_slice(),
            u32::try_from(buffers.len() - 1).unwrap(),
            0,
        );

        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            8,
            BufferAllocatorRef::statically_allocated(),
        );
        let views = patch_values.views();
        builder.append_views_scattered(
            buffers,
            5,
            fill,
            [(1usize, views[0]), (3usize, views[1])].into_iter(),
            &Mask::from_iter([true, true, false, true, true]),
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("a fill value too long to inline"),
            Some(LONG),
            None,
            Some("tiny"),
            Some("a fill value too long to inline"),
        ]);
        assert_arrays_eq!(builder.finish_into_varbinview(), expected, &mut ctx);
    }

    /// A compacting builder must measure the buffers a gather hands it: with the middle
    /// dictionary value never referenced, adopting the heap whole would keep its bytes alive.
    /// Duplicate codes must share one rewritten copy, and null rows must not resolve their code.
    #[test]
    fn test_append_views_gathered_compacts_unreferenced_values() {
        const DEAD: &str = "a dead value nobody gathers, far too long to inline";
        const OTHER: &str = "another value far too long to inline";

        let mut ctx = SESSION.create_execution_ctx();
        let dictionary =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), Some(DEAD), Some(OTHER)]);
        assert_eq!(dictionary.data_buffers().len(), 1);
        let buffers = dictionary
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>();

        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            8,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );
        let codes: [usize; 5] = [2, 0, usize::MAX, 2, 0];
        builder.append_views_gathered(
            buffers,
            dictionary.views(),
            &Mask::from_iter([true, true, false, true, true]),
            |row| codes[row],
        );

        let actual = builder.finish_into_varbinview();
        assert_eq!(actual.data_buffers().len(), 1);
        assert_eq!(
            actual.data_buffers()[0].len(),
            LONG.len() + OTHER.len(),
            "the rewritten buffer must hold each referenced value exactly once"
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some(OTHER),
            Some(LONG),
            None,
            Some(OTHER),
            Some(LONG),
        ]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A gather that references only a contiguous tail of the heap must adopt just that slice,
    /// zero-copy.
    #[test]
    fn test_append_views_gathered_slices_contiguous_range() {
        const TAIL: &str = "the referenced tail value, too long to inline";

        let mut ctx = SESSION.create_execution_ctx();
        let dictionary = <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), Some(TAIL)]);
        let heap = dictionary.data_buffers()[0].as_host().clone();

        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            8,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );
        builder.append_views_gathered(
            [heap.clone()],
            dictionary.views(),
            &Mask::new_true(2),
            |_| 1,
        );

        let actual = builder.finish_into_varbinview();
        assert_eq!(actual.data_buffers().len(), 1);
        assert_eq!(actual.data_buffers()[0].len(), TAIL.len());
        // SAFETY: LONG.len() is in bounds of the heap.
        assert_eq!(actual.data_buffers()[0].as_host().as_ptr(), unsafe {
            heap.as_ptr().add(LONG.len())
        });

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([Some(TAIL), Some(TAIL)]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A buffer whose referenced share clears the threshold is adopted whole, zero-copy.
    #[test]
    fn test_append_views_gathered_keeps_utilized_buffer() {
        const SHORTER: &str = "a shorter long value";

        let mut ctx = SESSION.create_execution_ctx();
        let dictionary =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), Some(SHORTER)]);
        let heap = dictionary.data_buffers()[0].as_host().clone();

        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            8,
            0.5,
            BufferAllocatorRef::statically_allocated(),
        );
        builder.append_views_gathered(
            [heap.clone()],
            dictionary.views(),
            &Mask::new_true(1),
            |_| 0,
        );

        let actual = builder.finish_into_varbinview();
        assert_eq!(actual.data_buffers().len(), 1);
        assert_eq!(actual.data_buffers()[0].as_host().as_ptr(), heap.as_ptr());
        assert_eq!(actual.data_buffers()[0].len(), heap.len());

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG)]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// An all-null gather references nothing, so a compacting builder must not retain any of the
    /// buffers — and must never resolve a code.
    #[test]
    fn test_append_views_gathered_all_null_drops_buffers() {
        let mut ctx = SESSION.create_execution_ctx();
        let dictionary = <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG)]);
        let buffers = dictionary
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>();

        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            8,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );
        builder.append_views_gathered(buffers, dictionary.views(), &Mask::new_false(3), |_| {
            usize::MAX
        });

        let actual = builder.finish_into_varbinview();
        assert!(
            actual.data_buffers().is_empty(),
            "an all-null gather must not retain any buffers"
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([None::<&str>, None, None]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    /// A fully-inlined heap has zero utilization; a compacting builder must not retain it at all.
    #[test]
    fn test_append_buffer_with_lengths_drops_fully_inlined_heap() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_compaction_in(
            DType::Utf8(Nullability::Nullable),
            4,
            1.0,
            BufferAllocatorRef::statically_allocated(),
        );

        let heap = ByteBuffer::copy_from(b"shorttinysmall".as_slice());
        builder.append_buffer_with_lengths(heap, &[5u32, 4, 5], &Mask::new_true(3));

        let actual = builder.finish_into_varbinview();
        assert!(
            actual.data_buffers().is_empty(),
            "a fully-inlined append must not retain any value bytes"
        );

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("short"),
            Some("tiny"),
            Some("small"),
        ]);
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    #[test]
    #[should_panic(expected = "Utf8 values must be valid UTF-8")]
    fn test_append_n_values_rejects_invalid_utf8() {
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            2,
            BufferAllocatorRef::statically_allocated(),
        );
        builder.append_n_values(b"longer than twelve bytes\xff", 2);
    }

    #[test]
    fn test_append_n_values_utf8() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            3,
            BufferAllocatorRef::statically_allocated(),
        );
        builder.append_n_values([0xff], 0);
        builder.append_null();
        builder.append_n_values("café".as_bytes(), 2);
        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            VarBinViewArray::from_iter_nullable_str([None, Some("café"), Some("café")]),
            &mut ctx
        );
    }

    #[test]
    fn test_utf8_builder() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );

        builder.append_value("Hello");
        builder.append_null();
        builder.append_value("World");

        builder.append_nulls(2);

        builder.append_zeros(2);
        builder.append_value("test");

        let actual = builder.finish();
        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("Hello"),
            None,
            Some("World"),
            None,
            None,
            Some(""),
            Some(""),
            Some("test"),
        ]);
        for (index, value) in [
            Some("Hello"),
            None,
            Some("World"),
            None,
            None,
            Some(""),
            Some(""),
            Some("test"),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = value.map_or_else(
                || Scalar::null(DType::Utf8(Nullability::Nullable)),
                |value| Scalar::utf8(value, Nullability::Nullable),
            );
            assert_eq!(actual.execute_scalar(index, &mut ctx).unwrap(), expected);
        }
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    #[test]
    fn test_utf8_builder_with_extend() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                DType::Utf8(Nullability::Nullable),
                10,
                BufferAllocatorRef::statically_allocated(),
            );
            builder.append_null();
            builder.append_value("Hello2");
            builder.finish()
        };
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );

        builder.append_value("Hello1");
        array.append_to_builder(&mut builder, &mut ctx).unwrap();
        builder.append_nulls(2);
        builder.append_value("Hello3");

        let actual = builder.finish_into_canonical(&mut ctx);
        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("Hello1"),
            None,
            Some("Hello2"),
            None,
            None,
            Some("Hello3"),
        ]);
        let actual = actual.into_array();
        for (index, value) in [
            Some("Hello1"),
            None,
            Some("Hello2"),
            None,
            None,
            Some("Hello3"),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = value.map_or_else(
                || Scalar::null(DType::Utf8(Nullability::Nullable)),
                |value| Scalar::utf8(value, Nullability::Nullable),
            );
            assert_eq!(actual.execute_scalar(index, &mut ctx).unwrap(), expected);
        }
        assert_arrays_eq!(actual, expected.into_array(), &mut ctx);
    }

    #[test]
    fn test_buffer_deduplication() -> VortexResult<()> {
        let array = {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                DType::Utf8(Nullability::Nullable),
                10,
                BufferAllocatorRef::statically_allocated(),
            );
            builder.append_value("This is a long string that should not be inlined");
            builder.append_value("short string");
            builder.finish_into_varbinview()
        };

        assert_eq!(array.data_buffers().len(), 1);
        let mut builder = VarBinViewBuilder::with_buffer_deduplication_in(
            DType::Utf8(Nullability::Nullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );

        let mut ctx = SESSION.create_execution_ctx();

        array.append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 1);

        array
            .slice(1..2)?
            .append_to_builder(&mut builder, &mut ctx)?;
        array
            .slice(0..1)?
            .append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 1);

        let array2 = {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                DType::Utf8(Nullability::Nullable),
                10,
                BufferAllocatorRef::statically_allocated(),
            );
            builder.append_value("This is a long string that should not be inlined");
            builder.finish_into_varbinview()
        };

        array2.append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 2);

        array
            .slice(0..1)?
            .append_to_builder(&mut builder, &mut ctx)?;
        array2
            .slice(0..1)?
            .append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 2);
        let actual = builder.finish_into_varbinview();
        let long = "This is a long string that should not be inlined";
        assert_eq!(actual.dtype(), &DType::Utf8(Nullability::Nullable));
        assert_eq!(actual.len(), 7);
        for (index, value) in [long, "short string", "short string", long, long, long, long]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                actual.execute_scalar(index, &mut ctx)?,
                Scalar::utf8(value, Nullability::Nullable)
            );
        }
        Ok(())
    }

    #[test]
    fn test_append_scalar() {
        let mut ctx = SESSION.create_execution_ctx();
        use crate::scalar::Scalar;

        // Test with Utf8 builder.
        let mut utf8_builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::Nullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );

        // Test appending a valid utf8 value.
        let utf8_scalar1 = Scalar::utf8("hello", Nullability::Nullable);
        utf8_builder.append_scalar(&utf8_scalar1).unwrap();

        // Test appending another value.
        let utf8_scalar2 = Scalar::utf8("world", Nullability::Nullable);
        utf8_builder.append_scalar(&utf8_scalar2).unwrap();

        // Test appending null value.
        let null_scalar = Scalar::null(DType::Utf8(Nullability::Nullable));
        utf8_builder.append_scalar(&null_scalar).unwrap();

        let array = utf8_builder.finish();
        let expected =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some("hello"), Some("world"), None]);
        assert_arrays_eq!(&array, &expected, &mut ctx);

        // Test with Binary builder.
        let mut binary_builder = VarBinViewBuilder::with_capacity_in(
            DType::Binary(Nullability::Nullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );

        let binary_scalar = Scalar::binary(vec![1u8, 2, 3], Nullability::Nullable);
        binary_builder.append_scalar(&binary_scalar).unwrap();

        let binary_null = Scalar::null(DType::Binary(Nullability::Nullable));
        binary_builder.append_scalar(&binary_null).unwrap();

        let binary_array = binary_builder.finish();
        let expected =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(vec![1u8, 2, 3]), None]);
        assert_arrays_eq!(&binary_array, &expected, &mut ctx);

        // Test wrong dtype error.
        let mut builder = VarBinViewBuilder::with_capacity_in(
            DType::Utf8(Nullability::NonNullable),
            10,
            BufferAllocatorRef::statically_allocated(),
        );
        let wrong_scalar = Scalar::from(42i32);
        assert!(builder.append_scalar(&wrong_scalar).is_err());
    }

    #[test]
    fn test_buffer_growth_strategies() {
        use super::BufferGrowthStrategy;

        // Test Fixed strategy
        let mut strategy = BufferGrowthStrategy::fixed(1024);

        // Should always return the fixed size
        assert_eq!(strategy.next_size(), 1024);
        assert_eq!(strategy.next_size(), 1024);
        assert_eq!(strategy.next_size(), 1024);

        // Test Exponential strategy
        let mut strategy = BufferGrowthStrategy::exponential(1024, 8192);

        // Should double each time until hitting max_size
        assert_eq!(strategy.next_size(), 1024); // First: 1024
        assert_eq!(strategy.next_size(), 2048); // Second: 2048
        assert_eq!(strategy.next_size(), 4096); // Third: 4096
        assert_eq!(strategy.next_size(), 8192); // Fourth: 8192 (max)
        assert_eq!(strategy.next_size(), 8192); // Fifth: 8192 (capped)
    }

    #[test]
    fn test_large_value_allocation() {
        use super::BufferGrowthStrategy;
        use super::VarBinViewBuilder;

        let mut builder = VarBinViewBuilder::new_in(
            DType::Binary(Nullability::Nullable),
            10,
            Default::default(),
            BufferGrowthStrategy::exponential(1024, 4096),
            0.0,
            BufferAllocatorRef::statically_allocated(),
        );

        // Create a value larger than max_size
        let large_value = vec![0u8; 8192];

        // Should successfully append the large value
        builder.append_value(&large_value);

        let array = builder.finish_into_varbinview();
        assert_eq!(array.len(), 1);

        // Verify the value was stored correctly
        let retrieved = array
            .execute_scalar(0, &mut SESSION.create_execution_ctx())
            .unwrap()
            .as_binary()
            .value()
            .cloned()
            .unwrap();
        assert_eq!(retrieved.len(), 8192);
        assert_eq!(retrieved.as_slice(), &large_value);
    }

    #[test]
    fn test_buffer_deduplication_preserved_across_finish_reuse() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                DType::Utf8(Nullability::Nullable),
                4,
                BufferAllocatorRef::statically_allocated(),
            );
            builder.append_value(LONG);
            builder.finish_into_varbinview()
        };

        let mut builder = VarBinViewBuilder::with_buffer_deduplication_in(
            DType::Utf8(Nullability::Nullable),
            4,
            BufferAllocatorRef::statically_allocated(),
        );
        array.append_to_builder(&mut builder, &mut ctx)?;
        let first = builder.finish_into_varbinview();
        assert_eq!(first.data_buffers().len(), 1);

        // Reuse the finished builder; deduplication mode must still be active.
        array.append_to_builder(&mut builder, &mut ctx)?;
        array.append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 1);

        let second = builder.finish_into_varbinview();
        assert_eq!(second.data_buffers().len(), 1);
        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([Some(LONG), Some(LONG)]);
        assert_arrays_eq!(second, expected, &mut ctx);

        // Appending the same offset-based `VarBinArray` twice after reuse must deduplicate
        // its byte buffer and remap views instead of panicking.
        let varbin = crate::arrays::VarBinArray::from_iter(
            [Some(LONG), Some("another long string > 12 bytes")],
            DType::Utf8(Nullability::Nullable),
        );
        varbin
            .clone()
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;
        varbin
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;
        assert_eq!(builder.completed_block_count(), 1);

        let third = builder.finish_into_varbinview();
        assert_eq!(third.data_buffers().len(), 1);
        let expected_third = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some(LONG),
            Some("another long string > 12 bytes"),
            Some(LONG),
            Some("another long string > 12 bytes"),
        ]);
        assert_arrays_eq!(third, expected_third, &mut ctx);
        Ok(())
    }
}
