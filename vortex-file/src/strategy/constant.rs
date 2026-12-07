// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use futures::TryStreamExt;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::layouts::compressed::CompressorPlugin;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequencePointer;
use vortex_layout::sequence::SequentialStreamAdapter;
use vortex_layout::sequence::SequentialStreamExt;
use vortex_session::VortexSession;

/// Write a constant run. For a repeated list, compress the elements of its one dictionary value.
pub(super) struct ConstantWriter {
    pub(super) flat: Arc<dyn LayoutStrategy>,
    pub(super) compressor: Arc<dyn CompressorPlugin>,
}

#[async_trait]
impl LayoutStrategy for ConstantWriter {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        if !dtype.is_nested()
            || matches!(&dtype, DType::FixedSizeList(element, ..) if **element == DType::Null)
        {
            return self
                .flat
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let compressor = Arc::clone(&self.compressor);
        let compute_session = session.clone();
        let stream = stream.and_then(move |(id, run)| {
            let compressor = Arc::clone(&compressor);
            let mut exec = compute_session.create_execution_ctx();
            compute_session.handle().spawn_cpu(move || {
                let run = if let Some(dict) = run.as_opt::<Dict>() {
                    let row =
                        compress_list_elements(dict.values(), compressor.as_ref(), &mut exec)?;
                    DictArray::try_new(dict.codes().clone(), row)?.into_array()
                } else if run.is::<Constant>() {
                    run
                } else {
                    compress_list_elements(&run, compressor.as_ref(), &mut exec)?
                };
                Ok((id, run))
            })
        });
        self.flat
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, stream).sendable(),
                eof,
                session,
            )
            .await
    }
}

fn compress_list_elements(
    array: &ArrayRef,
    compressor: &dyn CompressorPlugin,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if matches!(array.dtype(), DType::FixedSizeList(..)) {
        let list = array.clone().execute::<FixedSizeListArray>(ctx)?;
        let elements = compress_list_elements(list.elements(), compressor, ctx)?;
        return Ok(FixedSizeListArray::try_new(
            elements,
            list.list_size(),
            list.validity()?,
            list.len(),
        )?
        .into_array());
    }
    if matches!(array.dtype(), DType::List(..)) {
        let list = array
            .clone()
            .execute::<Canonical>(ctx)?
            .compact(ctx)?
            .into_listview();
        let elements = compress_list_elements(list.elements(), compressor, ctx)?;
        return Ok(ListViewArray::try_new(
            elements,
            list.offsets()
                .clone()
                .execute::<PrimitiveArray>(ctx)?
                .into_array(),
            list.sizes()
                .clone()
                .execute::<PrimitiveArray>(ctx)?
                .into_array(),
            list.validity()?,
            ctx,
        )?
        .into_array());
    }
    let result = compressor.compress_chunk(array, ctx)?;
    vortex_ensure_eq!(
        result.dtype(),
        array.dtype(),
        "Compression changed the data type."
    );
    vortex_ensure_eq!(
        result.len(),
        array.len(),
        "Compression changed the number of values."
    );
    Ok(result)
}
