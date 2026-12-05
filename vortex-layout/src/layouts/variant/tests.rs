// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use prost::Message;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VariantArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::test_harness::check_metadata;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::lit;
use vortex_expr::mask;
use vortex_io::Backpressure;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_scan::plan::optimize::optimize as optimize_plan;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::Variant;
use super::VariantLayout;
use super::VariantLayoutMetadata;
use super::sample::sample_prefix;
use super::storage_dtype;
use super::writer::VariantStrategy;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::layout_children;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::flat::FlatLayout;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::struct_::Struct;
use crate::layouts::struct_::StructLayout;
use crate::layouts::struct_::writer::StructStrategy;
use crate::plan::physical::EvalPlan;
use crate::segments::SegmentId;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;
use crate::session::LayoutSession;
use crate::session::LayoutSessionExt;
use crate::test::SESSION;

fn flat_child(dtype: DType, segment: u32) -> LayoutRef {
    FlatLayout::new(3, dtype, SegmentId::from(segment), ReadContext::new([])).into_layout()
}

fn layouts() -> VortexResult<(LayoutRef, VariantLayout)> {
    let dtype = DType::Variant(Nullability::Nullable);
    let shredded = DType::Primitive(PType::I64, Nullability::Nullable);
    let storage = StructLayout::new(
        3,
        storage_dtype(&dtype, shredded.clone()),
        vec![
            flat_child(dtype.clone(), 0),
            flat_child(shredded.clone(), 1),
        ],
    )
    .into_layout();
    let variant = VariantLayout::from_storage(dtype, shredded, &storage, true)?;
    Ok((storage, variant))
}

fn read(
    id: LayoutId,
    dtype: &DType,
    metadata: &[u8],
    children: Vec<LayoutRef>,
) -> VortexResult<LayoutRef> {
    let plugin = SESSION
        .layouts()
        .registry()
        .get(&id)
        .vortex_expect("built-in layout");
    plugin.deserialize(
        LayoutDeserialization {
            serialized_id: id,
            dtype,
            row_count: 3,
            metadata,
            segment_ids: vec![],
            children: layout_children(children).as_ref(),
        },
        &LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &ReadContext::new([]),
        },
    )
}

#[test]
fn constant_projection_keeps_its_declared_dtype_over_variant_storage() -> VortexResult<()> {
    let (_, layout) = layouts()?;
    let reader = layout.new_reader(
        "".into(),
        Arc::new(TestSegments::default()),
        &SESSION,
        &Default::default(),
    )?;
    let expr = mask(lit(1i32), lit(true)).bind(reader.dtype())?;
    let projection = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
    let result = block_on(|_| projection)?;
    assert_eq!(result.dtype(), expr.dtype());
    let expected = PrimitiveArray::from_option_iter([Some(1i32); 3]);
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

    let plan = optimize_plan(
        EvalPlan::try_new(expr.clone(), layout.into_layout().new_plan()?)?.into_plan(),
        &SESSION,
    )?;
    assert_eq!(plan.dtype(), expr.dtype());
    Ok(())
}

#[test]
fn struct_and_variant_round_trip_as_distinct_layouts() -> VortexResult<()> {
    let (storage, variant) = layouts()?;
    let plain = SESSION.layout_serialize(storage.as_ref())?;
    assert_eq!(plain.serialized_id, Struct.id());
    assert!(plain.metadata.is_empty());
    let plain_roundtrip = read(
        plain.serialized_id,
        storage.dtype(),
        &plain.metadata,
        storage.children()?,
    )?;
    assert!(plain_roundtrip.is::<Struct>());
    assert_eq!(plain_roundtrip.new_plan()?.dtype(), storage.dtype());

    assert_eq!(variant.nchildren(), 2);
    assert_eq!(variant.slot_to_child(0), None);
    let variant = variant.into_layout();
    let written = SESSION.layout_serialize(variant.as_ref())?;
    assert_eq!(written.serialized_id, Variant.id());
    check_metadata("variant.metadata", &written.metadata);
    let mut children = variant.children()?;
    // A trailing child with a different row count is ignored.
    children.push(
        FlatLayout::new(0, DType::Null, SegmentId::from(2), ReadContext::new([])).into_layout(),
    );
    let decoded = read(
        written.serialized_id,
        variant.dtype(),
        &written.metadata,
        children,
    )?;
    assert!(decoded.is::<Variant>());
    assert_eq!(decoded.dtype(), variant.dtype());
    assert_eq!(decoded.new_plan()?.dtype(), variant.dtype());
    let fields = decoded.children()?;
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].dtype(), variant.dtype());
    assert_eq!(
        fields[1].dtype(),
        &DType::Primitive(PType::I64, Nullability::Nullable)
    );

    assert!(read(Struct.id(), variant.dtype(), &[], variant.children()?).is_err());
    assert!(
        read(
            Variant.id(),
            storage.dtype(),
            &written.metadata,
            storage.children()?
        )
        .is_err()
    );
    assert!(
        read(
            Struct.id(),
            storage.dtype(),
            &[0x18, 0x01],
            storage.children()?
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn variant_validates_both_required_children() -> VortexResult<()> {
    let (_, layout) = layouts()?;
    let layout = layout.into_layout();
    let written = SESSION.layout_serialize(layout.as_ref())?;
    let mut children = layout.children()?;
    let shredded = children.pop().vortex_expect("shredded child");
    let read_children = |children| {
        read(
            written.serialized_id,
            layout.dtype(),
            &written.metadata,
            children,
        )
    };
    let err = read_children(children.clone()).unwrap_err();
    assert!(err.to_string().contains("needs core and shredded children"));
    children.push(
        FlatLayout::new(
            1,
            shredded.dtype().clone(),
            SegmentId::from(1),
            ReadContext::new([]),
        )
        .into_layout(),
    );
    let err = read_children(children).unwrap_err();
    assert!(
        err.to_string()
            .contains("Column 1 row count does not match parent")
    );
    Ok(())
}

#[test]
fn variant_rejects_invalid_shredded_dtype() -> VortexResult<()> {
    let (_, layout) = layouts()?;
    let layout = layout.into_layout();
    let metadata = VariantLayoutMetadata {
        shredded_dtype: vec![0xff],
        complete: false,
        shredded_is_masked: false,
        shredded_stats: None,
    };
    let err = read(
        Variant.id(),
        layout.dtype(),
        &metadata.encode_to_vec(),
        layout.children()?,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("invalid shredded dtype in Variant layout")
    );
    Ok(())
}

#[tokio::test]
async fn sample_releases_input_sequence_ids_before_polling_and_replay() -> VortexResult<()> {
    let core = ConstantArray::new(Scalar::variant(1i32.into()), 1).into_array();
    let chunk = VariantArray::try_new(core, None)?.into_array();
    let (mut producer, eof) = SequenceId::root().split();
    let tail = stream::iter([chunk.clone(), chunk.clone()]).map(move |chunk| {
        let mut id = producer.advance();
        // A sibling can finish its preceding writes before delivering this batch.
        assert!(id.collapse().now_or_never().is_some());
        Ok(SequentialChunk::fully_defined(id, chunk))
    });
    let input = SequentialStreamAdapter::new(chunk.dtype().clone(), tail).sendable();
    let first_defined = Definedness::new_true(chunk.len());
    let (sample, mut replay) = sample_prefix(
        chunk,
        first_defined,
        10,
        input,
        eof,
        &Backpressure::new(),
        &mut SESSION.create_execution_ctx(),
    )
    .await?;
    assert_eq!(sample.len(), 3);
    let mut count = 0;
    while let Some(seq_chunk) = replay.try_next().await? {
        let (mut id, ..) = seq_chunk.into_parts();
        // Even an exhausted producer can hold an earlier sequence pointer until dropped.
        assert!(id.collapse().now_or_never().is_some());
        count += 1;
    }
    assert_eq!(count, 3);
    Ok(())
}

#[test]
fn variant_rejects_invalid_shredded_is_masked() -> VortexResult<()> {
    let (_, layout) = layouts()?;
    let layout = layout.into_layout();
    let written = SESSION.layout_serialize(layout.as_ref())?;
    let valid = VariantLayoutMetadata::decode(written.metadata.as_slice())?;

    let incomplete = VariantLayoutMetadata {
        complete: false,
        shredded_is_masked: true,
        ..valid.clone()
    };
    assert!(
        read(
            Variant.id(),
            layout.dtype(),
            &incomplete.encode_to_vec(),
            layout.children()?,
        )
        .is_err()
    );

    assert!(
        read(
            Variant.id(),
            &DType::Variant(Nullability::NonNullable),
            &valid.encode_to_vec(),
            layout.children()?,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn alternating_completeness_writes_separate_runs() -> VortexResult<()> {
    let (mut ids, eof) = SequenceId::root().split();
    let core = ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 2).into_array();
    let empty = ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 0).into_array();
    let dtype = core.dtype().clone();
    let mut chunks = Vec::new();
    for (idx, complete) in [true, true, false, true].into_iter().enumerate() {
        if idx == 1 {
            chunks.push(SequentialChunk::fully_defined(ids.advance(), empty.clone()));
        }
        let shredded =
            PrimitiveArray::from_option_iter([Some(9i32), complete.then_some(9)]).into_array();
        chunks.push(SequentialChunk::fully_defined(
            ids.advance(),
            VariantArray::try_new(core.clone(), Some(shredded))?.into_array(),
        ));
    }
    let input =
        SequentialStreamAdapter::new(dtype, stream::iter(chunks.into_iter().map(Ok))).sendable();
    drop(ids);
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let columns = Arc::new(StructStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(Arc::clone(&flat))),
    ));
    let strategy = VariantStrategy::new(columns, flat);
    let ctx = LayoutWriterContext::new(ArrayContext::empty());
    let layout = block_on(|handle| async move {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_handle(handle);
        strategy
            .write_stream(ctx, Arc::new(TestSegments::default()), input, eof, &session)
            .await
    })?;
    let runs = layout.children()?;
    assert_eq!(
        runs.iter()
            .map(|child| child.row_count())
            .collect::<Vec<_>>(),
        [4, 2, 2]
    );
    assert!(runs.iter().all(|child| child.is::<Variant>()));
    Ok(())
}
