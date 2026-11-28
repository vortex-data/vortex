// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reads requested by the layout browser, shared by the terminal and WASM event loops.

use std::sync::Arc;

use vortex::array::ArrayRef;
use vortex::array::MaskFuture;
use vortex::array::serde::SerializedArray;
use vortex::error::VortexResult;
use vortex::expr::root;
use vortex::layout::LayoutRef;
use vortex::layout::layouts::flat::Flat;
use vortex::layout::segments::SegmentSource;
use vortex::session::VortexSession;

use super::app::AppState;
use super::app::Tab;
use super::arrays::ArrayView;
use super::arrays::VALUE_PAGE_SIZE;
use super::arrays::ValuePage;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadKind {
    Flat,
    Rows(u64),
}

pub(crate) struct ReadResult {
    layout: LayoutRef,
    contents: Contents,
}

enum Contents {
    Flat(VortexResult<(ArrayRef, usize)>),
    Rows(u64, VortexResult<ValuePage>),
}

impl AppState {
    pub(crate) fn take_read(&mut self) -> Option<impl Future<Output = ReadResult> + use<>> {
        if self.current_tab != Tab::Layout {
            return None;
        }
        let layout = self.cursor.layout();
        let kind = if layout.is::<Flat>() {
            if self.cached_flat_array.is_some() || self.flat_error.is_some() {
                return None;
            }
            ReadKind::Flat
        } else if self.array_state.view == ArrayView::Values && self.array_state.page().is_none() {
            ReadKind::Rows(self.array_state.page_start())
        } else {
            return None;
        };
        if self.pending_read == Some(kind) {
            return None;
        }
        self.pending_read = Some(kind);
        let layout = Arc::clone(layout);
        let source = self.vxf.segment_source();
        let session = self.session.clone();
        Some(async move {
            let contents = match kind {
                ReadKind::Flat => Contents::Flat(read_flat(&layout, &*source, &session).await),
                ReadKind::Rows(start) => {
                    Contents::Rows(start, read_rows(&layout, source, &session, start).await)
                }
            };
            ReadResult { layout, contents }
        })
    }

    pub(crate) fn finish_read(&mut self, result: ReadResult) {
        if !Arc::ptr_eq(self.cursor.layout(), &result.layout) {
            return;
        }
        match result.contents {
            Contents::Flat(result) if self.pending_read == Some(ReadKind::Flat) => match result {
                Ok((array, size)) => {
                    self.cached_flat_array = Some(array);
                    self.cached_flatbuffer_size = Some(size);
                }
                Err(error) => self.flat_error = Some(error.to_string()),
            },
            Contents::Rows(start, result) if self.pending_read == Some(ReadKind::Rows(start)) => {
                if start == self.array_state.page_start() {
                    self.array_state.set_page(start, result);
                }
            }
            _ => return,
        }
        self.pending_read = None;
    }
}

async fn read_flat(
    layout: &LayoutRef,
    source: &dyn SegmentSource,
    session: &VortexSession,
) -> VortexResult<(ArrayRef, usize)> {
    let flat = layout.as_::<Flat>();
    let segment = source.request(flat.segment_id()).await?;
    let parts = match flat.array_tree() {
        Some(tree) => SerializedArray::from_flatbuffer_and_segment(tree.clone(), segment)?,
        None => SerializedArray::try_from(segment)?,
    };
    let array = parts.decode(
        flat.dtype(),
        usize::try_from(flat.row_count())?,
        flat.array_ctx(),
        session,
    )?;
    Ok((array, parts.metadata().len()))
}

async fn read_rows(
    layout: &LayoutRef,
    source: Arc<dyn SegmentSource>,
    session: &VortexSession,
    start: u64,
) -> VortexResult<ValuePage> {
    let end = start
        .saturating_add(VALUE_PAGE_SIZE as u64)
        .min(layout.row_count());
    let reader = layout.new_reader("".into(), source, session, &Default::default())?;
    let expr = root().bind(reader.dtype())?;
    let array = reader
        .projection_evaluation(
            &(start..end),
            &expr,
            MaskFuture::new_true(usize::try_from(end - start)?),
        )?
        .await?;
    ValuePage::format(array, start, session)
}
