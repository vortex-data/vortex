// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::pin::Pin;

pub use adapter::*;
pub use ext::*;
use futures::Stream;
use futures::stream;
pub use scope::ScanScope;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::dtype::DType;

mod adapter;
mod ext;
mod scope;

/// A stream of array chunks along with a DType.
///
/// Can be thought of as equivalent to Arrow's RecordBatchReader.
pub trait ArrayStream: Stream<Item = VortexResult<ArrayRef>> {
    fn dtype(&self) -> &DType;

    /// Whether the scan applies a predicate or row selection before yielding arrays.
    /// Consumers can use this request hint without treating filtered streams as replayable.
    fn has_row_selection(&self) -> bool {
        false
    }

    /// State shared by the partitions of this logical scan, independently of cached plans.
    fn scan_scope(&self) -> Option<std::sync::Arc<ScanScope>> {
        None
    }

    /// Optional immutable source/request metadata for a specialized consumer. Wrappers that
    /// change the rows or expressions must discard it.
    fn source_metadata(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        None
    }
}

/// Trait for a [`Stream`] of [`ArrayRef`]s that can be passed between threads.
pub type SendableArrayStream = Pin<Box<dyn ArrayStream + Send>>;

impl ArrayStream for SendableArrayStream {
    fn dtype(&self) -> &DType {
        (**self).dtype()
    }
    fn has_row_selection(&self) -> bool {
        (**self).has_row_selection()
    }
    fn scan_scope(&self) -> Option<std::sync::Arc<ScanScope>> {
        (**self).scan_scope()
    }
    fn source_metadata(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        (**self).source_metadata()
    }
}

impl ArrayRef {
    /// Create an [`ArrayStream`] over the array.
    pub fn to_array_stream(&self) -> impl ArrayStream + 'static {
        ArrayStreamAdapter::new(self.dtype().clone(), stream::iter(self.to_array_iterator()))
    }
}
