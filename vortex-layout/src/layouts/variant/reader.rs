// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lazy reader for a [`VariantLayout`] whose shredded dtype lives in a segment.

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_error::SharedVortexResult;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::VariantLayout;
use crate::ArrayFuture;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::layouts::columnar::ColumnarReader;
use crate::segments::SegmentSource;

type SharedColumnarReader = Shared<BoxFuture<'static, SharedVortexResult<Arc<ColumnarReader>>>>;

struct VariantReaderInner {
    layout: VariantLayout,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
    ctx: LayoutReaderContext,
    /// Shared future that fetches the shredded dtype segment once and builds the columnar reader.
    reader_fut: OnceLock<SharedColumnarReader>,
    /// Populated once the columnar reader has been constructed, for synchronous fast paths.
    ready_reader: OnceLock<Arc<ColumnarReader>>,
    /// Lazily constructed reader for the core child, used by `register_splits` before the
    /// shredded dtype segment has been loaded.
    core_reader: OnceLock<LayoutReaderRef>,
}

impl VariantReaderInner {
    fn reader_future(self: &Arc<Self>) -> SharedColumnarReader {
        self.reader_fut
            .get_or_init(|| {
                let layout = self.layout.clone();
                let name = Arc::clone(&self.name);
                let segment_source = Arc::clone(&self.segment_source);
                let session = self.session.clone();
                let ctx = self.ctx.clone();
                // Weak reference avoids an `Arc` cycle (`reader_fut` -> future -> `self`)
                // if a scan is cancelled while the dtype segment read is pending.
                let weak = Arc::downgrade(self);
                async move {
                    let storage_dtype = layout
                        .load_storage_dtype(segment_source.as_ref(), &session)
                        .await?;
                    let reader = Arc::new(ColumnarReader::try_new(
                        &layout,
                        storage_dtype,
                        Some(layout.data().projection()?),
                        name,
                        segment_source,
                        &session,
                        &ctx,
                    )?);
                    if let Some(inner) = weak.upgrade() {
                        let _ready = inner.ready_reader.get_or_init(|| Arc::clone(&reader));
                    }
                    Ok(reader)
                }
                .map(|res| res.map_err(Arc::new))
                .boxed()
                .shared()
            })
            .clone()
    }

    fn core_reader(&self) -> VortexResult<&LayoutReaderRef> {
        if let Some(reader) = self.core_reader.get() {
            return Ok(reader);
        }
        let core = self
            .layout
            .slot(1)?
            .ok_or_else(|| vortex_err!("Variant layout core child is missing"))?;
        let reader = core.new_reader(
            format!("{}.{}", self.name, super::CORE).into(),
            Arc::clone(&self.segment_source),
            &self.session,
            &self.ctx,
        )?;
        Ok(self.core_reader.get_or_init(|| reader))
    }
}

/// Defers fetching the shredded dtype segment until evaluation actually reads rows from this
/// Variant layout.
pub(super) struct VariantReader {
    inner: Arc<VariantReaderInner>,
}

impl VariantReader {
    pub(super) fn new(
        layout: VariantLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        Self {
            inner: Arc::new(VariantReaderInner {
                layout,
                name,
                segment_source,
                session,
                ctx,
                reader_fut: OnceLock::new(),
                ready_reader: OnceLock::new(),
                core_reader: OnceLock::new(),
            }),
        }
    }
}

impl LayoutReader for VariantReader {
    fn name(&self) -> &Arc<str> {
        &self.inner.name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        self.inner.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.inner.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        if let Some(reader) = self.inner.ready_reader.get() {
            return reader.register_splits(field_mask, split_range, splits);
        }
        if field_mask.is_empty() {
            return Ok(());
        }
        self.inner
            .core_reader()?
            .register_splits(&[FieldMask::All], split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        if let Some(reader) = self.inner.ready_reader.get() {
            return reader.pruning_evaluation(row_range, expr, mask);
        }
        if mask.all_false() {
            return Ok(MaskFuture::ready(mask));
        }
        let inner = Arc::clone(&self.inner);
        let row_range = row_range.clone();
        let expr = expr.clone();
        Ok(MaskFuture::new(mask.len(), async move {
            let reader = inner.reader_future().await.map_err(VortexError::from)?;
            reader.pruning_evaluation(&row_range, &expr, mask)?.await
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if let Some(reader) = self.inner.ready_reader.get() {
            return reader.filter_evaluation(row_range, expr, mask);
        }
        if mask.peek().is_some_and(Mask::all_false) {
            return Ok(mask);
        }
        let inner = Arc::clone(&self.inner);
        let row_range = row_range.clone();
        let expr = expr.clone();
        Ok(MaskFuture::new(mask.len(), async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }
            let reader = inner.reader_future().await.map_err(VortexError::from)?;
            reader
                .filter_evaluation(&row_range, &expr, MaskFuture::ready(mask))?
                .await
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        if let Some(reader) = self.inner.ready_reader.get() {
            return reader.projection_evaluation(row_range, expr, mask);
        }
        if mask.peek().is_some_and(Mask::all_false) {
            let dtype = expr.dtype().clone();
            return Ok(
                async move { Canonical::try_empty(&dtype).map(IntoArray::into_array) }.boxed(),
            );
        }
        let inner = Arc::clone(&self.inner);
        let row_range = row_range.clone();
        let expr = expr.clone();
        Ok(async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }
            let reader = inner.reader_future().await.map_err(VortexError::from)?;
            reader
                .projection_evaluation(&row_range, &expr, MaskFuture::ready(mask))?
                .await
        }
        .boxed())
    }
}
