// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use futures::Stream;
use pin_project_lite::pin_project;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::dtype::DType;
use crate::stream::ArrayStream;
use crate::stream::ScanScope;

pin_project! {
    /// An adapter for a stream of array chunks to implement an ArrayReader.
    pub struct ArrayStreamAdapter<S> {
        dtype: DType,
        has_row_selection: bool,
        scan_scope: Option<Arc<ScanScope>>,
        source_metadata: Option<Arc<dyn std::any::Any + Send + Sync>>,
        #[pin]
        inner: S,
    }
}

impl<S> ArrayStreamAdapter<S>
where
    S: Stream<Item = VortexResult<ArrayRef>>,
{
    pub fn new(dtype: DType, inner: S) -> Self {
        Self {
            dtype,
            inner,
            source_metadata: None,
            has_row_selection: false,
            scan_scope: None,
        }
    }

    /// Attach the scope shared by partitions of the originating scan.
    pub fn with_scan_scope(mut self, scope: Arc<ScanScope>) -> Self {
        self.scan_scope = Some(scope);
        self
    }

    /// Preserve whether the source request applies a predicate or explicit row selection.
    pub fn with_row_selection(mut self, selected: bool) -> Self {
        self.has_row_selection = selected;
        self
    }

    /// Attach immutable source/request metadata; transformations must clear it.
    pub fn with_source_metadata(
        mut self,
        metadata: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Self {
        self.source_metadata = metadata;
        self
    }
}

impl<S> ArrayStream for ArrayStreamAdapter<S>
where
    S: Stream<Item = VortexResult<ArrayRef>>,
{
    fn dtype(&self) -> &DType {
        &self.dtype
    }
    fn has_row_selection(&self) -> bool {
        self.has_row_selection
    }
    fn scan_scope(&self) -> Option<Arc<ScanScope>> {
        self.scan_scope.clone()
    }
    fn source_metadata(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.source_metadata.clone()
    }
}

impl<S> Stream for ArrayStreamAdapter<S>
where
    S: Stream<Item = VortexResult<ArrayRef>>,
{
    type Item = VortexResult<ArrayRef>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let array = futures::ready!(this.inner.poll_next(cx));
        if let Some(Ok(array)) = array.as_ref() {
            debug_assert_eq!(
                array.dtype(),
                this.dtype,
                "ArrayStreamAdapter expected array with type {}, actual {}",
                this.dtype,
                array.dtype(),
            );
        }

        Poll::Ready(array)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
