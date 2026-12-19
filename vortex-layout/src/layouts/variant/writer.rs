// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Writes shredded Variant chunks using the ordinary struct writer for their columns.

use std::sync::Arc;

use async_channel::bounded;
use async_trait::async_trait;
use futures::future::try_join_all;
use futures::stream;
use tracing::debug;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::arrays::variant::decode_unshredded_storage;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_functions::variant_get::VariantGet;
use vortex_functions::variant_get::VariantGetOptions;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShredding;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use super::CORE;
use super::SHREDDED;
use super::Variant;
use super::VariantLayout;
use super::sample::MAX_BUFFERED_BYTES;
use super::sample::SamplingStream;
use super::sample::extend_sample;
use super::sample::policy_input;
use super::sample::sample_rows;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::layouts::chunked::ChunkedLayout;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Writes a shredded Variant stream as the struct of its core storage and its shredded child.
///
/// Consecutive chunks with the same shredding schema and completeness share a layout.
/// Unshredded runs and writes whose editions exclude the Variant layout use the fallback.
///
/// **Note**: this writes an unstable and experimental layout that is expected to change. Using
/// it may lead to unreadable files in the future.
#[derive(Clone)]
pub struct VariantStrategy {
    shredding: Option<VariantShredding>,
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

    /// Applies a schema policy to eligible batches of this Variant stream.
    pub fn with_shredding(mut self, policy: impl Into<VariantShredding>) -> Self {
        self.shredding = Some(policy.into());
        self
    }
}

#[async_trait]
impl LayoutStrategy for VariantStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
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
        let mut stream = SamplingStream::new(stream);
        let policy = self.shredding.as_ref().map(|config| config.policy.as_ref());
        let reshred = self.shredding.as_ref().is_some_and(|config| config.reshred);
        let mut pending_sample = policy.and_then(|policy| policy.sample_rows(0, None));
        let mut schema = Decision::Preserve;
        let mut run_rows: u64 = 0;
        let mut writers = Vec::new();
        let mut active = None;
        let mut all_sent = true;
        while let Some(item) = stream.try_next().await? {
            let (id, chunk, defined) = item.into_parts();
            if chunk.is_empty() {
                continue;
            }
            let chunk_rows = chunk.len();
            let mut exec = session.create_execution_ctx();
            let mut variant = chunk
                .optimize_ctx(&exec)?
                .execute::<VariantArray>(&mut exec)?;
            if let Some(policy) = policy
                && let Some(input) = policy_input(&variant, reshred, &mut exec)?
            {
                variant = input;
                if let Some(rows) = pending_sample.take() {
                    let chunk = variant.clone().into_array();
                    run_rows = 0;
                    let sample = sample_rows(&chunk, &defined, rows)?;
                    if sample.len() < rows && chunk.nbytes() < MAX_BUFFERED_BYTES {
                        // Close any open run before waiting for more chunks or splitting
                        // `sample_eof`: a prior writer can hold an earlier sequence ID that
                        // blocks sibling columns, and replaying at EOF assigns sequence IDs
                        // after any earlier run's `run_eof`.
                        active = None;
                        drop(id);
                        drop(variant);
                        let sample_eof = eof.split_off();
                        let sample = extend_sample(
                            reshred,
                            (chunk, defined, sample),
                            rows,
                            &mut stream,
                            sample_eof,
                            ctx.backpressure(),
                            &mut exec,
                        )
                        .await?;
                        schema = select_schema(policy, &sample, &mut exec)?;
                        continue;
                    }
                    schema = select_schema(policy, &sample, &mut exec)?;
                }
                let target = match &schema {
                    Decision::Preserve => None,
                    Decision::Plain => variant.shredded().is_some().then_some(&dtype),
                    Decision::Shred(target) => Some(target),
                };
                if let Some(target) = target {
                    variant = VariantShred::try_new(variant.into_array(), target.clone())?
                        .into_array()
                        .execute::<VariantArray>(&mut exec)?;
                }
                run_rows = run_rows.saturating_add(chunk_rows as u64);
                pending_sample = policy.sample_rows(run_rows, Some(&variant));
            }
            let (shredding, array) = storage_chunk(&variant, &mut exec)?;
            drop(variant);
            let sender = match &active {
                Some((previous, sender)) if previous == &shredding => sender,
                _ => {
                    let (sender, receiver) = bounded(1);
                    let input =
                        SequentialStreamAdapter::new(array.dtype().clone(), receiver).sendable();
                    let writer = Arc::clone(if shredding.is_some() {
                        &self.storage
                    } else {
                        &self.fallback
                    });
                    let ctx = ctx.clone();
                    let sink = Arc::clone(&segment_sink);
                    let run_eof = eof.split_off();
                    let session = session.clone();
                    let run_schema = shredding.clone();
                    // A run may write statistics at EOF. Keep it running while later runs consume
                    // their input sequence IDs so an earlier writer can finish.
                    writers.push(session.handle().spawn_nested(move |_| async move {
                        let layout = writer
                            .write_stream(ctx, sink, input, run_eof, &session)
                            .await?;
                        VortexResult::Ok((run_schema, layout))
                    }));
                    &active.insert((shredding, sender)).1
                }
            };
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
        let parts = try_join_all(writers).await?;
        // Preserve a child writer's error if it closed its receiver early.
        vortex_ensure!(
            all_sent,
            "Variant writer finished before all chunks were sent"
        );

        // Lookahead can close a storage writer even when the schema stays the same.
        // Join adjacent matching parts under one Variant layout and write its dtype once,
        // after all storage and replay sequence IDs have been released.
        let mut layouts = Vec::new();
        for run in parts.chunk_by(|a, b| a.0 == b.0) {
            let storage = run.iter().map(|(_, layout)| layout);
            let Some(shredding) = &run[0].0 else {
                layouts.extend(storage.cloned());
                continue;
            };
            let buffer = shredding.dtype.write_flatbuffer_bytes()?.into_inner();
            let segment = segment_sink.write(eof.advance(), vec![buffer]).await?;
            let layout = VariantLayout::from_storage(
                dtype.clone(),
                shredding.dtype.clone(),
                segment,
                storage,
                shredding.complete,
            )?;
            layouts.push(layout.into_layout());
        }
        Ok(ChunkedLayout::from_chunks(dtype, layouts))
    }
}

/// Deferring a sample keeps the previous decision. Before the first sample,
/// the writer has no permission to discard an existing shredded tree.
enum Decision {
    Preserve,
    Plain,
    Shred(DType),
}

fn select_schema(
    policy: &dyn VariantShreddingPolicy,
    sample: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Decision> {
    let schema = policy.schema(sample, ctx)?;
    debug!(
        rows = sample.len(),
        ?schema,
        "Selected Variant shredding schema"
    );
    Ok(match schema {
        Some(dtype) if !dtype.is_variant() => Decision::Shred(dtype),
        _ => Decision::Plain,
    })
}

#[derive(Clone, PartialEq, Eq)]
struct Shredding {
    dtype: DType,
    complete: bool,
}

fn storage_chunk(
    variant: &VariantArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(Option<Shredding>, ArrayRef)> {
    let core = variant.core_storage();
    let Some(shredded) = variant.shredded() else {
        return Ok((None, core.clone()));
    };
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
    let storage = StructArray::from_fields(&[(CORE, core.clone()), (SHREDDED, shredded)])?;
    Ok((Some(schema), storage.into_array()))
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
