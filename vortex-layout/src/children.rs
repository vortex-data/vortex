// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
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

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutRef;
use crate::flatbuffers::layout as fbl;
use crate::layouts::foreign::new_foreign_layout;
use crate::segments::SegmentId;
use crate::session::LayoutRegistry;

/// Abstract way of accessing the children of a layout.
///
/// This allows us to abstract over the lazy flatbuffer-based layouts, as well as the in-memory
/// layout trees.
pub trait LayoutChildren: 'static + Send + Sync {
    fn to_arc(&self) -> Arc<dyn LayoutChildren>;

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef>;

    /// Returns the child at `idx` like [`Self::child`], but does not cache a child that it
    /// materializes. The caller frees that child when it drops the result.
    ///
    /// The default calls [`Self::child`], which is right for an adapter that holds all of its
    /// children. An adapter that materializes children on demand overrides it, and an adapter that
    /// wraps another forwards it.
    fn child_without_caching(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.child(idx, dtype)
    }

    /// Check the dtype of an already materialized child. A lazy adapter defers validation
    /// until the caller requests the child.
    fn validate_materialized_child(&self, _idx: usize, _dtype: &DType) -> VortexResult<()> {
        Ok(())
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

    /// Returns the segment IDs of the child at `idx` if that child is a leaf, without
    /// materializing it.
    ///
    /// Returns `None` if the child has children, or if only the materialized child can answer.
    /// The default returns `None`. An adapter that wraps another forwards it.
    fn leaf_child_segment_ids(&self, _idx: usize) -> Option<Vec<SegmentId>> {
        None
    }

    /// Whether a child may be materialized for bounded hints. Unknown is false. The returned
    /// layout must also pass `dyn_supports_segment_hints` before constructing its reader.
    fn child_supports_segment_hints(&self, _idx: usize) -> bool {
        false
    }

    /// Immediate child-slot count from metadata, without materializing the child; None is unknown.
    fn child_nchildren(&self, _idx: usize) -> Option<usize> {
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

    fn child_without_caching(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        self.as_ref().child_without_caching(idx, dtype)
    }

    fn validate_materialized_child(&self, idx: usize, dtype: &DType) -> VortexResult<()> {
        self.as_ref().validate_materialized_child(idx, dtype)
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

    fn leaf_child_segment_ids(&self, idx: usize) -> Option<Vec<SegmentId>> {
        self.as_ref().leaf_child_segment_ids(idx)
    }

    fn child_supports_segment_hints(&self, idx: usize) -> bool {
        self.as_ref().child_supports_segment_hints(idx)
    }

    fn child_nchildren(&self, idx: usize) -> Option<usize> {
        self.as_ref().child_nchildren(idx)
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

    fn validate_materialized_child(&self, idx: usize, dtype: &DType) -> VortexResult<()> {
        self.child(idx, dtype).map(drop)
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

    fn child_supports_segment_hints(&self, idx: usize) -> bool {
        self.0
            .get(idx)
            .is_some_and(|child| child.dyn_supports_segment_hints())
    }

    fn child_nchildren(&self, idx: usize) -> Option<usize> {
        self.0.get(idx).map(|child| child.nchildren())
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

    /// Deserialize the child at `idx`, which must be in bounds, from the flatbuffer.
    fn deserialize_child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        let fb_child = self.flatbuffer().children().unwrap_or_default().get(idx);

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

    fn leaf_child_segment_ids(&self, idx: usize) -> Option<Vec<SegmentId>> {
        if idx >= self.nchildren() {
            return None;
        }
        let fb_child = self.flatbuffer().children().unwrap_or_default().get(idx);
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

    fn child_supports_segment_hints(&self, idx: usize) -> bool {
        let children = self.flatbuffer().children().unwrap_or_default();
        if idx >= children.len() {
            return false;
        }
        self.layout_read_ctx
            .resolve(children.get(idx).encoding())
            .and_then(|id| self.layouts.get(&id))
            .is_some_and(|encoding| encoding.supports_segment_hints())
    }

    fn child_nchildren(&self, idx: usize) -> Option<usize> {
        let children = self.flatbuffer().children().unwrap_or_default();
        (idx < children.len()).then(|| children.get(idx).children().unwrap_or_default().len())
    }
}
