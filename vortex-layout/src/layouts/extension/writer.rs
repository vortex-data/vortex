// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adapts extension streams to a storage layout writer without changing their row order.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_functions::expr::bound_ext_storage;
use vortex_session::VortexSession;

use super::Extension;
use super::ExtensionLayout;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Writes an extension stream by unpacking its storage through `storage`, or falls back to
/// `fallback` when the write context excludes `vortex.extension`.
///
/// **Note**: this writes an unstable and experimental layout that is expected to change. Using it
/// may lead to unreadable files in the future.
#[derive(Clone)]
pub struct ExtensionStrategy {
    storage: Arc<dyn LayoutStrategy>,
    fallback: Arc<dyn LayoutStrategy>,
}

impl ExtensionStrategy {
    /// Creates an extension writer that delegates storage chunks to `storage` when the write
    /// context allows `vortex.extension`, and otherwise writes the stream with `fallback`.
    pub fn new(storage: Arc<dyn LayoutStrategy>, fallback: Arc<dyn LayoutStrategy>) -> Self {
        Self { storage, fallback }
    }
}

#[async_trait]
impl LayoutStrategy for ExtensionStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let ext_dtype = stream
            .dtype()
            .as_extension_opt()
            .ok_or_else(|| {
                vortex_err!(
                    "extension writer requires an extension dtype, got {}",
                    stream.dtype()
                )
            })?
            .clone();

        if !ctx.allows_layout(&Extension.id()) {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let storage_dtype = ext_dtype.storage_dtype().clone();
        let storage_expr = bound_ext_storage(BoundExpression::new_root(DType::Extension(
            ext_dtype.clone(),
        )));
        let storage_chunks = stream.map(move |chunk| {
            let (sequence_id, chunk, defined) = chunk?.into_parts();
            let storage = chunk.apply_bound(&storage_expr)?;
            SequentialChunk::try_new(sequence_id, storage, defined)
        });
        let storage_stream = SequentialStreamAdapter::new(storage_dtype, storage_chunks).sendable();

        let storage = self
            .storage
            .write_stream(ctx, segment_sink, storage_stream, eof, session)
            .await?;

        Ok(ExtensionLayout::try_new(ext_dtype, storage)?.into_layout())
    }
}
