// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::mem::size_of;
use std::sync::Arc;

use flatbuffers::Follow;
use itertools::Itertools;
use once_cell::sync::OnceCell;
use vortex_array::dtype::DType;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::retained_size::ProjectRetainedSize;
use vortex_utils::retained_size::RetainedSize;

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::flatbuffers::layout as fbl;
use crate::layouts::foreign::new_foreign_layout;
use crate::segments::SegmentId;
use crate::serde::SerializedLayoutProjection;
use crate::session::LayoutRegistry;

/// Abstract way of accessing the children of a layout.
///
/// This allows us to abstract over the lazy flatbuffer-based layouts, as well as the in-memory
/// layout trees.
pub trait LayoutChildren: 'static + Send + Sync {
    fn to_arc(&self) -> Arc<dyn LayoutChildren>;

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef>;

    /// Returns whether this adapter already holds the child.
    fn child_is_cached(&self, _idx: usize) -> bool {
        false
    }

    /// Returns the child at `idx` like [`Self::child`], but does not cache a child that it
    /// materializes. The caller frees that child when it drops the result.
    ///
    /// The default calls [`Self::child`], which is right for an adapter that holds all of its
    /// children. An adapter that materializes children on demand overrides it, and an adapter that
    /// wraps another forwards it.
    fn child_without_caching(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.child(idx, dtype)
    }

    fn child_row_count(&self, idx: usize) -> u64;

    fn nchildren(&self) -> usize;

    /// Returns `true` if the child at `idx` is known — without materializing it — to be
    /// indivisible: it registers no split boundaries strictly inside its row range (see
    /// [`VTable::is_indivisible`](crate::VTable::is_indivisible)).
    ///
    /// Implementations must conservatively return `false` when answering would require
    /// materializing the child.
    fn child_is_indivisible(&self, _idx: usize) -> bool {
        false
    }

    /// Visits the storage owned by this adapter and its children.
    ///
    /// Lazy adapters can request child dtypes in serialized order without caching the children.
    fn visit_retained<'a>(
        &'a self,
        _size: &mut RetainedSize<'a>,
        _child_dtypes: &dyn Fn() -> Vec<Option<DType>>,
    ) {
    }

    /// Returns the segment IDs of the child at `idx` if that child is a leaf, without
    /// materializing it.
    ///
    /// Returns `None` if the child has children, or if only the materialized child can answer.
    /// The default returns `None`. An adapter that wraps another forwards it.
    fn leaf_child_segment_ids(&self, _idx: usize) -> Option<Vec<SegmentId>> {
        None
    }
}

impl Debug for dyn LayoutChildren {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutChildren")
            .field("nchildren", &self.nchildren())
            .finish()
    }
}

impl LayoutChildren for Arc<dyn LayoutChildren> {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::clone(self)
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.as_ref().child(idx, dtype)
    }

    fn child_is_cached(&self, idx: usize) -> bool {
        self.as_ref().child_is_cached(idx)
    }

    fn child_without_caching(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.as_ref().child_without_caching(idx, dtype)
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        self.as_ref().child_row_count(idx)
    }

    fn nchildren(&self) -> usize {
        self.as_ref().nchildren()
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.as_ref().child_is_indivisible(idx)
    }

    fn visit_retained<'a>(
        &'a self,
        size: &mut RetainedSize<'a>,
        child_dtypes: &dyn Fn() -> Vec<Option<DType>>,
    ) {
        self.as_ref().visit_retained(size, child_dtypes);
    }

    fn leaf_child_segment_ids(&self, idx: usize) -> Option<Vec<SegmentId>> {
        self.as_ref().leaf_child_segment_ids(idx)
    }
}

/// An implementation of [`LayoutChildren`] for in-memory owned children.
#[derive(Clone)]
pub(crate) struct OwnedLayoutChildren(Vec<LayoutRef>);

impl OwnedLayoutChildren {
    pub fn layout_children(children: Vec<LayoutRef>) -> Arc<dyn LayoutChildren> {
        Arc::new(Self(children))
    }
}

/// Create an in-memory child adapter from owned layout references.
pub fn layout_children(children: Vec<LayoutRef>) -> Arc<dyn LayoutChildren> {
    OwnedLayoutChildren::layout_children(children)
}

/// In-memory implementation of [`LayoutChildren`].
impl LayoutChildren for OwnedLayoutChildren {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::new(self.clone())
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        if idx >= self.0.len() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.0.len());
        }
        let child = &self.0[idx];
        if child.dtype() != dtype {
            vortex_bail!("Child dtype mismatch: {} != {}", child.dtype(), dtype);
        }
        Ok(Arc::clone(child))
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        self.0[idx].row_count()
    }

    fn nchildren(&self) -> usize {
        self.0.len()
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.0[idx].dyn_is_indivisible()
    }

    fn child_is_cached(&self, idx: usize) -> bool {
        idx < self.0.len()
    }

    fn visit_retained<'a>(
        &'a self,
        size: &mut RetainedSize<'a>,
        _child_dtypes: &dyn Fn() -> Vec<Option<DType>>,
    ) {
        size.add_bytes(self.0.capacity().saturating_mul(size_of::<LayoutRef>()));
        for child in &self.0 {
            crate::visit_layout_retained(child, size);
        }
    }
}

#[derive(Clone)]
pub(crate) struct ViewedLayoutChildren {
    flatbuffer: FlatBuffer,
    flatbuffer_loc: usize,
    array_read_ctx: ReadContext,
    layout_read_ctx: ReadContext,
    layouts: LayoutRegistry,
    allow_unknown: bool,
    session: VortexSession,
    cache: Arc<[OnceCell<LayoutRef>]>,
    /// Per-child answers to [`LayoutChildren::child_is_indivisible`], precomputed at
    /// construction from the flatbuffer encoding tags alone.
    indivisible: Arc<[bool]>,
}

impl ViewedLayoutChildren {
    /// Projects the child adapter and its per-child arrays.
    pub(crate) fn projected_bytes(child_count: usize) -> usize {
        size_of::<Self>()
            .saturating_add(child_count.saturating_mul(size_of::<OnceCell<LayoutRef>>()))
            .saturating_add(child_count.saturating_mul(size_of::<bool>()))
    }

    /// Create a new [`ViewedLayoutChildren`] from the given parameters.
    ///
    /// # Safety
    ///
    /// Assumes the flatbuffer is validated and that the `flatbuffer_loc` is the correct offset
    pub(super) unsafe fn new_unchecked(
        flatbuffer: FlatBuffer,
        flatbuffer_loc: usize,
        array_read_ctx: ReadContext,
        layout_read_ctx: ReadContext,
        layouts: LayoutRegistry,
        allow_unknown: bool,
        session: VortexSession,
    ) -> Self {
        // SAFETY: guaranteed by caller
        let fb_children = unsafe { fbl::Layout::follow(flatbuffer.as_ref(), flatbuffer_loc) }
            .children()
            .unwrap_or_default();
        let cache = vec![OnceCell::new(); fb_children.len()]
            .into_boxed_slice()
            .into();
        // Unknown encodings are conservatively not indivisible so callers fall back to
        // materializing the child.
        let indivisible = fb_children
            .iter()
            .map(|child| {
                layout_read_ctx
                    .resolve(child.encoding())
                    .and_then(|encoding_id| layouts.get(&encoding_id))
                    .is_some_and(|encoding| encoding.is_indivisible())
            })
            .collect::<Arc<[bool]>>();
        Self {
            flatbuffer,
            flatbuffer_loc,
            array_read_ctx,
            layout_read_ctx,
            layouts,
            allow_unknown,
            session,
            cache,
            indivisible,
        }
    }

    /// Return the flatbuffer layout message.
    fn flatbuffer(&self) -> fbl::Layout<'_> {
        // SAFETY: flatbuffer_loc is guaranteed to be a valid offset into the flatbuffer
        // as it was constructed from a validated flatbuffer in ViewedLayoutChildren::try_new.
        // The lifetime of the returned Layout is tied to self, ensuring the buffer remains valid.
        unsafe { fbl::Layout::follow(self.flatbuffer.as_ref(), self.flatbuffer_loc) }
    }

    fn serialized_child(&self, idx: usize) -> Option<fbl::Layout<'_>> {
        let children = self.flatbuffer().children()?;
        (idx < children.len()).then(|| children.get(idx))
    }

    /// Deserialize the child at `idx`, which must be in bounds, from the flatbuffer.
    fn deserialize_child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        let fb_child = self.serialized_child(idx).ok_or_else(|| {
            vortex_err!("Child index out of bounds: {} of {}", idx, self.nchildren())
        })?;

        // SAFETY: same validated flatbuffer; fb_child._tab.loc() is a valid offset
        // We need this to avoid re-initializing cache here
        let viewed_children = unsafe {
            ViewedLayoutChildren::new_unchecked(
                self.flatbuffer.clone(),
                fb_child._tab.loc(),
                self.array_read_ctx.clone(),
                self.layout_read_ctx.clone(),
                self.layouts.clone(),
                self.allow_unknown,
                self.session.clone(),
            )
        };

        let encoding_id = self
            .layout_read_ctx
            .resolve(fb_child.encoding())
            .ok_or_else(|| vortex_err!("Unknown layout encoding index: {}", fb_child.encoding()))?;
        let Some(encoding) = self.layouts.get(&encoding_id) else {
            if self.allow_unknown {
                return viewed_children.foreign_layout_from_fb(fb_child, dtype);
            }
            vortex_bail!("Unknown layout encoding: {encoding_id}");
        };

        let build_ctx = LayoutBuildContext {
            session: &self.session,
            array_read_ctx: &self.array_read_ctx,
        };
        encoding.deserialize(
            LayoutDeserialization {
                serialized_id: encoding_id,
                dtype,
                row_count: fb_child.row_count(),
                metadata: fb_child
                    .metadata()
                    .map(|m| m.bytes())
                    .unwrap_or_else(|| &[]),
                segment_ids: fb_child
                    .segments()
                    .unwrap_or_default()
                    .iter()
                    .map(SegmentId::from)
                    .collect_vec(),
                children: &viewed_children,
            },
            &build_ctx,
        )
    }

    fn foreign_layout_from_fb(
        &self,
        fb_layout: fbl::Layout<'_>,
        dtype: &DType,
    ) -> VortexResult<LayoutRef> {
        let encoding_id = self
            .layout_read_ctx
            .resolve(fb_layout.encoding())
            .ok_or_else(|| vortex_err!("Encoding not found: {}", fb_layout.encoding()))?;

        let children = fb_layout
            .children()
            .unwrap_or_default()
            .iter()
            .map(|child| self.foreign_layout_from_fb(child, dtype))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(new_foreign_layout(
            encoding_id,
            dtype.clone(),
            fb_layout.row_count(),
            fb_layout
                .metadata()
                .map(|m| m.bytes().to_vec())
                .unwrap_or_default(),
            fb_layout
                .segments()
                .unwrap_or_default()
                .iter()
                .map(SegmentId::from)
                .collect_vec(),
            children,
        ))
    }
}

impl LayoutChildren for ViewedLayoutChildren {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::new(self.clone())
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        if idx >= self.nchildren() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.nchildren());
        }

        let layout_ref = self.cache[idx].get_or_try_init(|| self.deserialize_child(idx, dtype))?;
        Ok(Arc::clone(layout_ref))
    }

    fn child_without_caching(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        if idx >= self.nchildren() {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.nchildren());
        }

        match self.cache[idx].get() {
            Some(layout_ref) => Ok(Arc::clone(layout_ref)),
            None => self.deserialize_child(idx, dtype),
        }
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        // Efficiently get the row count of the child at the given index, without a full
        // deserialization.
        self.flatbuffer()
            .children()
            .unwrap_or_default()
            .get(idx)
            .row_count()
    }

    fn nchildren(&self) -> usize {
        self.cache.len()
    }

    fn child_is_indivisible(&self, idx: usize) -> bool {
        self.indivisible.get(idx).copied().unwrap_or(false)
    }

    fn child_is_cached(&self, idx: usize) -> bool {
        self.cache
            .get(idx)
            .is_some_and(|child| child.get().is_some())
    }

    fn visit_retained<'a>(
        &'a self,
        size: &mut RetainedSize<'a>,
        child_dtypes: &dyn Fn() -> Vec<Option<DType>>,
    ) {
        size.visit_arc(&self.indivisible, |_, _| {});
        self.array_read_ctx.visit_retained(size);
        self.layout_read_ctx.visit_retained(size);
        size.visit_buffer(self.flatbuffer.as_ref());

        let projection = SerializedLayoutProjection::new(
            &self.layout_read_ctx,
            &self.layouts,
            &self.session,
            self.allow_unknown,
        );
        size.visit_arc(&self.cache, |cache, size| {
            let mut dtypes = None;
            for (idx, child) in cache.iter().enumerate() {
                if let Some(child) = child.get() {
                    crate::visit_layout_retained(child, size);
                } else if let Some(dtype) = dtypes
                    .get_or_insert_with(child_dtypes)
                    .get(idx)
                    .and_then(Option::as_ref)
                    && let Some(node) = self.serialized_child(idx)
                {
                    size.add_bytes(projection.projected_bytes(node, dtype.clone()));
                }
            }
        });
    }

    fn leaf_child_segment_ids(&self, idx: usize) -> Option<Vec<SegmentId>> {
        let fb_child = self.serialized_child(idx)?;
        if !fb_child.children().unwrap_or_default().is_empty() {
            return None;
        }
        // An unknown leaf must fail as it does when it is materialized, so return `None` for it.
        let encoding_id = self.layout_read_ctx.resolve(fb_child.encoding())?;
        if !self.allow_unknown && !self.layouts.contains_key(&encoding_id) {
            return None;
        }
        let segments = fb_child.segments().unwrap_or_default();
        Some(segments.iter().map(SegmentId::from).collect())
    }
}
