// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Writes shredded Variant chunks using the ordinary struct writer for their columns.

use std::sync::Arc;

use async_channel::bounded;
use async_trait::async_trait;
use futures::TryStreamExt;
use futures::future::try_join_all;
use futures::stream;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::arrays::variant::decode_unshredded_storage;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_functions::variant_get::VariantGet;
use vortex_functions::variant_get::VariantGetOptions;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use super::CORE;
use super::SHREDDED;
use super::Variant;
use super::VariantLayout;
use super::sample::MAX_BUFFERED_BYTES;
use super::sample::sample_prefix;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::file_stats::FileStats;
use crate::layouts::file_stats::FileStatsAccumulator;
use crate::layouts::file_stats::FileStatsLayout;
use crate::layouts::file_stats::FileStatsTable;
use crate::layouts::struct_::Struct;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Writes a shredded Variant stream as the struct of its core storage and its shredded child.
///
/// Consecutive chunks with the same shredding schema and completeness share a writer.
/// Unshredded runs and writes whose editions exclude the Variant layout use the fallback.
///
/// **Note**: this writes an unstable and experimental layout that is expected to change. Using
/// it may lead to unreadable files in the future.
#[derive(Clone)]
pub struct VariantStrategy {
    shredding: Option<(FieldPath, Arc<dyn VariantShreddingPolicy>)>,
    /// Writes the struct of the core storage and the shredded child.
    storage: Arc<dyn LayoutStrategy>,
    /// Writes a Variant stream that is not shredded.
    fallback: Arc<dyn LayoutStrategy>,
}

impl VariantStrategy {
    /// Creates a Variant writer that writes the struct of a shredded Variant through `storage`,
    /// and a Variant that is not shredded through `fallback`.
    pub fn new(storage: Arc<dyn LayoutStrategy>, fallback: Arc<dyn LayoutStrategy>) -> Self {
        Self {
            storage,
            fallback,
            shredding: None,
        }
    }

    /// Applies a schema policy to unshredded batches of this logical column.
    pub fn with_shredding(
        mut self,
        column: FieldPath,
        policy: Arc<dyn VariantShreddingPolicy>,
    ) -> Self {
        self.shredding = Some((column, policy));
        self
    }
}

#[async_trait]
impl LayoutStrategy for VariantStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        mut stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        if !stream.dtype().is_variant() {
            vortex_bail!(
                "VariantStrategy can only write Variant streams, got {}",
                stream.dtype()
            );
        }
        if !ctx.allows_layout(&Variant.id()) {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }
        let dtype = stream.dtype().clone();
        let mut policy = self.shredding.as_ref();
        let mut schema = None;
        let mut writers = Vec::new();
        let mut active = None;
        let mut all_sent = true;
        while let Some(seq_chunk) = stream.try_next().await? {
            let (id, chunk, defined) = seq_chunk.into_parts();
            if chunk.is_empty() {
                continue;
            }
            let mut exec = session.create_execution_ctx();
            let mut variant = chunk.clone().execute::<VariantArray>(&mut exec)?;
            if variant.shredded().is_none()
                && VariantShred::can_shred(variant.core_storage(), session)
            {
                if let Some((column, policy)) = policy.take() {
                    let rows = policy.sample_rows(column);
                    if rows > chunk.len() && chunk.nbytes() < MAX_BUFFERED_BYTES {
                        // Release the input ID before waiting for more chunks. A sibling column
                        // may need to write its segment before the parent can send another row batch.
                        drop(id);
                        drop(variant);
                        // Split the sequence pointer only when buffering across chunks so earlier
                        // pre-shredded runs never wait on an unused sample pointer.
                        let sample_eof = eof.split_off();
                        let (sample, replay) = sample_prefix(
                            chunk,
                            defined,
                            rows,
                            stream,
                            sample_eof,
                            ctx.backpressure(),
                            &mut exec,
                        )
                        .await?;
                        schema = policy.schema(column, &sample, &mut exec)?;
                        stream = replay;
                        continue;
                    }
                    let sample = variant.core_storage().slice(0..rows.min(chunk.len()))?;
                    schema = policy.schema(column, &sample, &mut exec)?;
                }
                if let Some(schema) = &schema {
                    variant =
                        VariantShred::try_new(variant.core_storage().clone(), schema.clone())?
                            .into_array()
                            .execute::<VariantArray>(&mut exec)?;
                }
            }
            let (shredding, array, shredded_for_stats) = storage_chunk(chunk, &variant, &mut exec)?;
            let (sender, run_stats) = match &mut active {
                Some((previous, sender, run_stats)) if previous == &shredding => {
                    (sender, run_stats)
                }
                _ => {
                    let (sender, receiver) = bounded(1);
                    let input =
                        SequentialStreamAdapter::new(array.dtype().clone(), receiver).sendable();
                    let writer = Arc::clone(if shredding.is_some() {
                        &self.storage
                    } else {
                        &self.fallback
                    });
                    let run_stats = match &shredding {
                        Some(Shredding {
                            dtype: shredded_dtype,
                            complete: true,
                        }) if ctx.allows_layout(&FileStats.id())
                            && ctx.allows_aggregate(&Min.id()) =>
                        {
                            Some(FileStatsAccumulator::try_new_nested(shredded_dtype, &ctx)?)
                        }
                        _ => None,
                    };
                    let ctx = ctx.clone();
                    let sink = Arc::clone(&segment_sink);
                    let mut run_eof = eof.split_off();
                    let session = session.clone();
                    let dtype = dtype.clone();
                    let schema = shredding.clone();
                    let writer_stats = run_stats.clone();
                    // A run may write statistics at EOF. Keep it running while later runs consume
                    // their input sequence IDs so an earlier writer can finish.
                    writers.push(session.handle().spawn_nested(move |_| async move {
                        let data_eof = run_eof.split_off();
                        let layout = writer
                            .write_stream(ctx, Arc::clone(&sink), input, data_eof, &session)
                            .await?;
                        match schema {
                            Some(Shredding {
                                dtype: shredded,
                                complete,
                            }) => {
                                if let Some(acc) = writer_stats.as_ref()
                                    && let Some(st) = layout.as_opt::<Struct>()
                                    && let (Some(core_child), Some(shredded_child)) =
                                        (st.slot(1)?, st.slot(2)?)
                                {
                                    let table =
                                        FileStatsTable::try_new(acc.aggregate_stats()?, &shredded)?;
                                    let stats_buf = table.encode_segment()?;
                                    let stats_segment =
                                        sink.write(run_eof.advance(), vec![stats_buf]).await?;
                                    let wrapped_shredded =
                                        FileStatsLayout::new(shredded_child, stats_segment)
                                            .into_layout();
                                    return Ok(VariantLayout::from_children(
                                        dtype,
                                        shredded,
                                        core_child,
                                        wrapped_shredded,
                                        complete,
                                    )?
                                    .into_layout());
                                }
                                Ok(
                                    VariantLayout::from_storage(
                                        dtype, shredded, &layout, complete,
                                    )?
                                    .into_layout(),
                                )
                            }
                            None => VortexResult::Ok(layout),
                        }
                    }));
                    let (_, sender, run_stats) = active.insert((shredding, sender, run_stats));
                    (sender, run_stats)
                }
            };
            if let (Some(acc), Some(shredded)) = (run_stats.as_ref(), shredded_for_stats.as_ref()) {
                acc.push_chunk(shredded, &defined, &mut exec)?;
            }
            if sender
                .send(SequentialChunk::try_new(id, array, defined))
                .await
                .is_err()
            {
                all_sent = false;
                break;
            }
        }
        drop(active);
        drop(stream);
        if writers.is_empty() {
            let empty = SequentialStreamAdapter::new(dtype, stream::empty()).sendable();
            return self
                .fallback
                .write_stream(ctx, segment_sink, empty, eof, session)
                .await;
        }
        let layouts = try_join_all(writers).await?;
        // Preserve a child writer's error if it closed its receiver early.
        vortex_ensure!(
            all_sent,
            "Variant writer finished before all chunks were sent"
        );
        Ok(ChunkedLayout::from_chunks(dtype, layouts))
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Shredding {
    dtype: DType,
    complete: bool,
}

fn storage_chunk(
    chunk: ArrayRef,
    variant: &VariantArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(Option<Shredding>, ArrayRef, Option<ArrayRef>)> {
    let Some(shredded) = variant.shredded() else {
        return Ok((None, chunk, None));
    };
    let core = variant.core_storage();
    let complete = is_complete(core, shredded, ctx)?;
    let shredded = if complete && core.dtype().is_nullable() {
        shredded
            .clone()
            .mask(core.validity()?.to_array(core.len()))?
    } else {
        shredded.clone()
    };
    let schema = Shredding {
        dtype: shredded.dtype().clone(),
        complete,
    };
    let storage = StructArray::from_fields(&[(CORE, core.clone()), (SHREDDED, shredded.clone())])?;
    Ok((Some(schema), storage.into_array(), Some(shredded)))
}

/// Prove that a direct typed read cannot miss a residual value. Nested containers may
/// have residual children even when the container itself is valid.
fn is_complete(core: &ArrayRef, shredded: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    let valid = shredded.validity()?.execute_mask(shredded.len(), ctx)?;
    // The root path exists on every SQL-valid row, including one containing Variant null.
    if !valid.all_true() {
        let core_valid = core.validity()?.execute_mask(core.len(), ctx)?;
        if !core_valid.bitand_not(&valid).all_false() {
            return Ok(false);
        }
    }
    if shredded.dtype().is_struct() {
        let object = shredded.clone().execute::<StructArray>(ctx)?;

        // Each field probes the core for a residual. Decode the core once, so that the probes do
        // not each decode its metadata and value buffers again.
        let core = &decode_unshredded_storage(core.clone(), ctx)?;

        for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
            if matches!(
                field.dtype(),
                DType::Struct(..) | DType::List(..) | DType::FixedSizeList(..)
            ) {
                if !residual_absent(core, name, ctx)? {
                    return Ok(false);
                }
                continue;
            }
            let present = field.validity()?.execute_mask(field.len(), ctx)?;
            let missing = valid.clone().bitand_not(&present);
            if !missing.all_false() && !residual_absent(&core.filter(missing)?, name, ctx)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    Ok(!matches!(
        shredded.dtype(),
        DType::List(..) | DType::FixedSizeList(..)
    ))
}

fn residual_absent(
    core: &ArrayRef,
    name: &FieldName,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let values = VariantGet::try_new(
        core.clone(),
        VariantGetOptions::new(VariantPath::field(name.clone()), None),
    )?;
    Ok(values
        .validity()?
        .execute_mask(values.len(), ctx)?
        .all_false())
}
