// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use futures::StreamExt;
use futures::stream;
use parking_lot::Mutex;
use prost::Message;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::get_item;
use vortex_expr::lit;
use vortex_expr::mask;
use vortex_expr::root;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_io::Backpressure;
use vortex_io::runtime::single::block_on;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_scan::plan::optimize::optimize as optimize_plan;
use vortex_session::registry::ReadContext;

use super::Variant;
use super::VariantLayout;
use super::VariantLayoutMetadata;
use super::sample::SamplingStream;
use super::sample::extend_sample;
use super::storage_dtype;
use super::writer::VariantStrategy;
use crate::LayoutBuildContext;
use crate::LayoutContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::layout_children;
use crate::layout_from_flatbuffer;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::flat::FlatLayout;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::struct_::Struct;
use crate::layouts::struct_::StructLayout;
use crate::layouts::struct_::writer::StructStrategy;
use crate::layouts::table::TableStrategy;
use crate::plan::physical::EvalPlan;
use crate::scan::v2::ScanBuilder;
use crate::scan::v2::ScanFile;
use crate::segments::CountingSegmentSource;
use crate::segments::SegmentId;
use crate::segments::SegmentSink;
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;
use crate::session::LayoutSessionExt;
use crate::test::SESSION;
use crate::test::new_session;

fn flat_child(dtype: DType, segment: u32) -> LayoutRef {
    FlatLayout::new(3, dtype, SegmentId::from(segment), ReadContext::new([])).into_layout()
}

fn write_dtype_segment(segments: &TestSegments, dtype: &DType) -> VortexResult<SegmentId> {
    let bytes = dtype.write_flatbuffer_bytes()?.into_inner();
    let (mut ptr, _eof) = SequenceId::root().split();
    block_on(|_| segments.write(ptr.advance(), vec![bytes]))
}

fn layouts() -> VortexResult<(TestSegments, LayoutRef, VariantLayout)> {
    let dtype = DType::Variant(Nullability::Nullable);
    let shredded = DType::Primitive(PType::I64, Nullability::Nullable);
    let segments = TestSegments::default();
    let dtype_segment = write_dtype_segment(&segments, &shredded)?;
    let storage = StructLayout::new(
        3,
        storage_dtype(&dtype, shredded.clone()),
        vec![
            flat_child(dtype.clone(), 1),
            flat_child(shredded.clone(), 2),
        ],
    )
    .into_layout();
    let variant = VariantLayout::from_storage(
        dtype,
        shredded,
        dtype_segment,
        std::iter::once(&storage),
        true,
    )?;
    Ok((segments, storage, variant))
}

fn read(
    id: LayoutId,
    dtype: &DType,
    metadata: &[u8],
    segment_ids: Vec<SegmentId>,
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
            segment_ids,
            children: layout_children(children).as_ref(),
        },
        &LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &ReadContext::new([]),
        },
    )
}

fn write_stream(
    strategy: &dyn LayoutStrategy,
    segments: &Arc<TestSegments>,
    array_ctx: ArrayContext,
    input: SendableSequentialStream,
    eof: SequencePointer,
) -> VortexResult<LayoutRef> {
    block_on(|handle| {
        let segments = Arc::<TestSegments>::clone(segments);
        async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    LayoutWriterContext::new(array_ctx),
                    segments,
                    input,
                    eof,
                    &session,
                )
                .await
        }
    })
}

/// Writes `array` with `strategy` and round-trips the resulting layout through FlatBuffers so
/// every `VariantLayout` in the returned tree starts with an unloaded shredded dtype segment.
fn write_and_reload(
    array: ArrayRef,
    strategy: &dyn LayoutStrategy,
) -> VortexResult<(TestSegments, LayoutRef)> {
    let segments = Arc::new(TestSegments::default());
    let array_ctx = ArrayContext::empty();
    let dtype = array.dtype().clone();
    let (mut ids, eof) = SequenceId::root().split();
    let chunk = SequentialChunk::fully_defined(ids.advance(), array);
    drop(ids);
    let input = SequentialStreamAdapter::new(dtype, stream::iter([Ok(chunk)])).sendable();
    let written = write_stream(strategy, &segments, array_ctx.clone(), input, eof)?;
    let layout_ctx = LayoutContext::empty();
    let flatbuffer = written
        .flatbuffer_writer(&layout_ctx, &SESSION)
        .write_flatbuffer_bytes()?;
    let reloaded = layout_from_flatbuffer(
        flatbuffer,
        written.dtype(),
        &ReadContext::new(layout_ctx.to_ids()),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    Ok(((*segments).clone(), reloaded))
}

#[test]
fn constant_projection_keeps_its_declared_dtype_over_variant_storage() -> VortexResult<()> {
    let (segments, _, layout) = layouts()?;
    let reader = layout.new_reader("".into(), Arc::new(segments), &SESSION, &Default::default())?;
    let expr = mask(lit(1i32), lit(true)).bind(reader.dtype())?;
    let result = block_on(|_| {
        reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
            .vortex_expect("projection_evaluation")
    })?;
    assert_eq!(result.dtype(), expr.dtype());
    assert_arrays_eq!(
        result,
        PrimitiveArray::from_option_iter([Some(1i32); 3]),
        &mut SESSION.create_execution_ctx()
    );

    let plan = optimize_plan(
        EvalPlan::try_new(expr.clone(), layout.into_layout().new_plan()?)?.into_plan(),
        &SESSION,
    )?;
    assert_eq!(plan.dtype(), expr.dtype());
    Ok(())
}

#[test]
fn struct_and_variant_round_trip_as_distinct_layouts() -> VortexResult<()> {
    let (segments, storage, variant) = layouts()?;
    let plain = SESSION.layout_serialize(storage.as_ref())?;
    assert_eq!(plain.serialized_id, Struct.id());
    assert!(plain.metadata.is_empty());
    let plain_rt = read(
        plain.serialized_id,
        storage.dtype(),
        &plain.metadata,
        vec![],
        storage.children()?,
    )?;
    assert!(plain_rt.is::<Struct>());
    assert_eq!(plain_rt.new_plan()?.dtype(), storage.dtype());

    assert_eq!(variant.nchildren(), 2);
    assert_eq!(variant.slot_to_child(0), None);
    let dtype_segment = variant.shredded_dtype_segment();
    let variant = variant.into_layout();
    let written = SESSION.layout_serialize(variant.as_ref())?;
    assert_eq!(written.serialized_id, Variant.id());
    check_metadata("variant.metadata", &written.metadata);
    let mut children = variant.children()?;
    // A trailing child with a different row count is ignored.
    children.push(
        FlatLayout::new(0, DType::Null, SegmentId::from(3), ReadContext::new([])).into_layout(),
    );
    let decoded = read(
        written.serialized_id,
        variant.dtype(),
        &written.metadata,
        vec![dtype_segment],
        children,
    )?;
    assert!(decoded.is::<Variant>());
    assert_eq!(decoded.dtype(), variant.dtype());
    assert_eq!(decoded.segment_ids(), vec![dtype_segment]);
    // Before loading the shredded dtype segment, core is accessible while shredded/new_plan wait.
    assert_eq!(decoded.as_::<Variant>().data().to_string(), "complete=true");
    assert_eq!(
        decoded.slot(1)?.vortex_expect("core").dtype(),
        variant.dtype()
    );
    assert!(decoded.slot(2).is_err());
    assert!(decoded.new_plan().is_err());

    let counting = CountingSegmentSource::new(Arc::new(segments));
    let expected_shredded = DType::Primitive(PType::I64, Nullability::Nullable);
    for _ in 0..2 {
        let loaded = block_on(|_| {
            decoded
                .as_::<Variant>()
                .load_shredded_dtype(&counting, &SESSION)
        })?;
        assert_eq!(loaded, expected_shredded);
        assert_eq!(counting.requests(), 1);
    }
    assert!(
        decoded
            .as_::<Variant>()
            .data()
            .to_string()
            .contains("storage=")
    );
    assert_eq!(decoded.new_plan()?.dtype(), variant.dtype());
    let fields = decoded.children()?;
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].dtype(), variant.dtype());
    assert_eq!(fields[1].dtype(), &expected_shredded);
    Ok(())
}

#[test]
fn variant_rejects_invalid_metadata_children_and_segments() -> VortexResult<()> {
    let (_, storage, layout) = layouts()?;
    let seg = layout.shredded_dtype_segment();
    let layout = layout.into_layout();
    let meta = SESSION.layout_serialize(layout.as_ref())?.metadata;
    let children = layout.children()?;
    let dtype = layout.dtype();

    // Deserialization rejects mismatched encodings, dtypes, metadata, and segment counts.
    let invalid_cases = [
        (Struct.id(), dtype.clone(), vec![], vec![], children.clone()),
        (
            Struct.id(),
            storage.dtype().clone(),
            vec![0x18, 0x01],
            vec![],
            storage.children()?,
        ),
        (
            Variant.id(),
            storage.dtype().clone(),
            meta.clone(),
            vec![seg],
            storage.children()?,
        ),
        (
            Variant.id(),
            dtype.clone(),
            meta.clone(),
            vec![],
            children.clone(),
        ),
        (
            Variant.id(),
            dtype.clone(),
            meta.clone(),
            vec![seg, SegmentId::from(99)],
            children.clone(),
        ),
        (
            Variant.id(),
            dtype.clone(),
            vec![0xff],
            vec![seg],
            children.clone(),
        ),
    ];
    for (id, d, m, s, c) in invalid_cases {
        assert!(read(id, &d, &m, s, c).is_err());
    }

    // Missing shredded child and mismatched child row count.
    let mut one_child = children.clone();
    let shredded = one_child.pop().vortex_expect("shredded child");
    let err = read(Variant.id(), dtype, &meta, vec![seg], one_child.clone()).unwrap_err();
    assert!(err.to_string().contains("needs core and shredded children"));
    one_child.push(
        FlatLayout::new(
            1,
            shredded.dtype().clone(),
            SegmentId::from(2),
            ReadContext::new([]),
        )
        .into_layout(),
    );
    let err = read(Variant.id(), dtype, &meta, vec![seg], one_child).unwrap_err();
    assert!(
        err.to_string()
            .contains("Column 1 row count does not match parent")
    );

    // Load-time segment validation rejects corrupt FlatBuffer bytes.
    let segments = TestSegments::default();
    let (mut ptr, _eof) = SequenceId::root().split();
    let bad_seg = block_on(|_| segments.write(ptr.advance(), vec![ByteBuffer::copy_from([0xff])]))?;
    let partial = VariantLayoutMetadata { complete: false }.encode_to_vec();
    let bad = read(Variant.id(), dtype, &partial, vec![bad_seg], children)?;
    let err = block_on(|_| {
        bad.as_::<Variant>()
            .load_shredded_dtype(&segments, &SESSION)
    })
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("invalid shredded dtype in Variant layout")
    );
    Ok(())
}

#[test]
fn sampling_spaces_rows_by_visible_rank() -> VortexResult<()> {
    let values = buffer![0i32, 1, 2, 3, 4, 5].into_array();
    let defined = Definedness::try_new(
        Mask::from_iter([false, true, true, true, true, true]),
        Mask::from_iter([true, true, false, true, true, true]),
    )?;
    // Visible rows are 1, 3, 4, 5. A sample of two takes ranks 0 and 2.
    let sample = super::sample::sample_rows(&values, &defined, 2)?;
    let expected = buffer![1i32, 4].into_array();
    assert_arrays_eq!(sample, expected, &mut SESSION.create_execution_ctx());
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
    let session = new_session();
    session.kernels().register_execute_parent_kernel(
        VariantShred.id(),
        Constant,
        ConstantVariantShredKernel,
    );
    let mut replay = SamplingStream::new(input);
    let sample = extend_sample(
        (chunk.clone(), first_defined),
        chunk,
        10,
        &mut replay,
        eof,
        &Backpressure::new(),
        &mut session.create_execution_ctx(),
    )
    .await?;
    assert_eq!(sample.len(), 3);
    let mut count = 0;
    while let Some(item) = replay.try_next().await? {
        let (mut id, ..) = item.into_parts();
        // Even an exhausted producer can hold an earlier sequence pointer until dropped.
        assert!(id.collapse().now_or_never().is_some());
        count += 1;
    }
    assert_eq!(count, 3);
    Ok(())
}

#[test]
fn lazy_variant_reader_defers_and_caches_dtype_segment() -> VortexResult<()> {
    let core = ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 2).into_array();
    let shredded = PrimitiveArray::from_option_iter([Some(9i32), Some(9)]).into_array();
    let expected = VariantArray::try_new(core, Some(shredded))?.into_array();
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = VariantStrategy::new(
        Arc::new(StructStrategy::new(Arc::clone(&flat), Arc::clone(&flat))),
        flat,
    );
    let (segments, decoded) = write_and_reload(expected.clone(), &strategy)?;
    let dtype_segment = decoded.as_::<Variant>().shredded_dtype_segment();

    let counting = Arc::new(CountingSegmentSource::new(Arc::new(segments)));
    let reader = decoded.new_reader(
        "".into(),
        Arc::<CountingSegmentSource>::clone(&counting),
        &SESSION,
        &Default::default(),
    )?;
    let root_expr = root().bind(reader.dtype())?;
    let pred_expr = lit(true).bind(reader.dtype())?;

    // Splits and empty masks across pruning, filter, and projection must not fetch the dtype.
    let split_range = SplitRange::root(0..2)?;
    let mut splits = RowSplits::new_capacity(2);
    reader.register_splits(&[], &split_range, &mut splits)?;
    reader.register_splits(&[FieldMask::All], &split_range, &mut splits)?;
    let pruning = reader.pruning_evaluation(&(0..2), &pred_expr, Mask::new_false(2))?;
    assert!(block_on(|_| pruning)?.all_false());
    for is_ready in [true, false] {
        let empty = || {
            if is_ready {
                MaskFuture::ready(Mask::new_false(2))
            } else {
                MaskFuture::new(2, async { Ok(Mask::new_false(2)) })
            }
        };
        let filtered = reader.filter_evaluation(&(0..2), &pred_expr, empty())?;
        assert!(block_on(|_| filtered)?.all_false());
        let projected = reader.projection_evaluation(&(0..2), &root_expr, empty())?;
        assert!(block_on(|_| projected)?.is_empty());
    }
    assert_eq!(counting.requests(), 0);

    // Non-empty evaluation loads the dtype segment once, then reuses `ready_reader`.
    let mut ctx = SESSION.create_execution_ctx();
    for _ in 0..2 {
        let projected =
            reader.projection_evaluation(&(0..2), &root_expr, MaskFuture::new_true(2))?;
        let out = block_on(|_| projected)?;
        assert_arrays_eq!(out, expected, &mut ctx);
    }
    reader.register_splits(&[FieldMask::All], &split_range, &mut splits)?;
    let filtered = reader.filter_evaluation(&(0..2), &pred_expr, MaskFuture::new_true(2))?;
    assert!(block_on(|_| filtered)?.all_true());
    let dtype_requests = counting
        .requested_segments()
        .iter()
        .filter(|&&id| id == dtype_segment)
        .count();
    assert_eq!(dtype_requests, 1);

    // Verbose tree display skips VariantLayout's FlatBuffer dtype segment.
    let tree = block_on(|_| {
        decoded.display_tree_with_segments(Arc::<CountingSegmentSource>::clone(&counting))
    })?;
    assert!(tree.to_string().contains("vortex.variant"));
    Ok(())
}

#[test]
fn scan_v2_loads_only_referenced_and_nested_variant_dtypes() -> VortexResult<()> {
    let inner = VariantArray::try_new(
        ConstantArray::new(Scalar::variant(Scalar::from(10i64)), 2).into_array(),
        Some(PrimitiveArray::from_option_iter([Some(10i64), Some(20)]).into_array()),
    )?
    .into_array();
    let outer = VariantArray::try_new(
        ConstantArray::new(Scalar::variant(Scalar::from(0i64)), 2).into_array(),
        Some(StructArray::from_fields(&[("nested", inner)])?.into_array()),
    )?
    .into_array();
    let table = StructArray::from_fields(&[
        ("id", PrimitiveArray::from_iter([1i32, 2]).into_array()),
        ("payload", outer),
    ])?
    .into_array();

    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = TableStrategy::new(Arc::clone(&flat), flat);
    let (segments, reloaded) = write_and_reload(table, &strategy)?;
    let outer_variant = reloaded
        .slot(StructLayout::field_slot(1))?
        .vortex_expect("payload column");
    let outer_seg = outer_variant.as_::<Variant>().shredded_dtype_segment();

    let counting = Arc::new(CountingSegmentSource::new(Arc::new(segments)));
    let scan_file = ScanFile {
        layout: Arc::clone(&reloaded),
        locations: Arc::from([]),
        segments: Arc::<CountingSegmentSource>::clone(&counting) as Arc<dyn SegmentSource>,
        cache: None,
    };

    // Projecting only `id` skips the unreferenced `payload` Variant dtype segment.
    let id_proj = get_item("id", root()).bind(reloaded.dtype())?;
    drop(block_on(|_| {
        ScanBuilder::new(SESSION.clone(), scan_file.clone())
            .with_projection(id_proj)
            .prepare_async()
    })?);
    assert_eq!(counting.requests(), 0);
    assert!(outer_variant.as_::<Variant>().shredded_dtype().is_none());

    // Synchronous `prepare()` fails while unloaded; `prepare_async()` loads outer + inner waves.
    let payload_proj = get_item("payload", root()).bind(reloaded.dtype())?;
    assert!(
        ScanBuilder::new(SESSION.clone(), scan_file.clone())
            .with_projection(payload_proj.clone())
            .prepare()
            .is_err()
    );
    drop(block_on(|_| {
        ScanBuilder::new(SESSION.clone(), scan_file)
            .with_projection(payload_proj)
            .prepare_async()
    })?);
    let inner_variant = outer_variant
        .slot(2)?
        .vortex_expect("outer shredded")
        .slot(StructLayout::field_slot(0))?
        .vortex_expect("nested variant");
    assert_eq!(
        inner_variant.as_::<Variant>().shredded_dtype(),
        Some(DType::Primitive(PType::I64, Nullability::Nullable))
    );
    let requested = counting.requested_segments();
    assert!(requested.contains(&outer_seg));
    assert!(requested.contains(&inner_variant.as_::<Variant>().shredded_dtype_segment()));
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
        SequentialStreamAdapter::new(dtype.clone(), stream::iter(chunks.into_iter().map(Ok)))
            .sendable();
    drop(ids);

    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let columns = Arc::new(StructStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(Arc::clone(&flat))),
    ));
    let strategy = VariantStrategy::new(columns, flat);
    let segments = Arc::new(TestSegments::default());
    let layout = write_stream(&strategy, &segments, ArrayContext::empty(), input, eof)?;
    let runs = layout.children()?;
    assert_eq!(
        runs.iter()
            .map(|child| child.row_count())
            .collect::<Vec<_>>(),
        [4, 2, 2]
    );
    assert!(runs.iter().all(|child| child.is::<Variant>()));

    // Non-Variant streams are rejected, empty Variant streams use fallback, and list shredding is
    // always incomplete.
    let (_ids, non_var_eof) = SequenceId::root().split();
    let non_variant = SequentialStreamAdapter::new(
        DType::Primitive(PType::I32, Nullability::NonNullable),
        stream::empty(),
    )
    .sendable();
    assert!(
        write_stream(
            &strategy,
            &segments,
            ArrayContext::empty(),
            non_variant,
            non_var_eof
        )
        .is_err()
    );

    let (_ids, empty_eof) = SequenceId::root().split();
    let empty_variant = SequentialStreamAdapter::new(dtype, stream::empty()).sendable();
    let empty_layout = write_stream(
        &strategy,
        &segments,
        ArrayContext::empty(),
        empty_variant,
        empty_eof,
    )?;
    assert!(!empty_layout.is::<Variant>());
    assert_eq!(empty_layout.row_count(), 0);

    let mut ctx = SESSION.create_execution_ctx();
    let list = ListArray::try_new(
        PrimitiveArray::from_iter([1i32, 2]).into_array(),
        PrimitiveArray::from_iter([0u32, 1, 2]).into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let (_, list_layout) = write_and_reload(
        VariantArray::try_new(core, Some(list))?.into_array(),
        &strategy,
    )?;
    assert!(
        list_layout
            .as_::<Variant>()
            .data()
            .to_string()
            .contains("complete=false")
    );
    Ok(())
}

#[derive(Debug)]
struct ConstantVariantShredKernel;

impl ExecuteParentKernel<Constant> for ConstantVariantShredKernel {
    type Parent = ExactScalarFn<VariantShred>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Constant>,
        parent: ScalarFnArrayView<'_, VariantShred>,
        child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 {
            return Ok(None);
        }
        let target = parent.options.schema().as_nullable();
        let value = array
            .scalar()
            .as_variant()
            .value()
            .and_then(|inner| inner.cast(&target).ok())
            .unwrap_or_else(|| Scalar::null(target));
        let shredded = ConstantArray::new(value, array.len()).into_array();
        Ok(Some(
            VariantArray::try_new(array.into_owned().into_array(), Some(shredded))?.into_array(),
        ))
    }
}

struct RecordingShreddingPolicy {
    sample_rows: usize,
    schema: DType,
    calls: Mutex<Vec<usize>>,
}

impl VariantShreddingPolicy for RecordingShreddingPolicy {
    fn sample_rows(&self, _run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        last_chunk.is_none().then_some(self.sample_rows)
    }

    fn schema(&self, sample: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self.calls.lock().push(sample.len());
        Ok(Some(self.schema.clone()))
    }
}

/// A policy-driven write samples across multiple unshredded chunks, stores the typed shredded
/// child, and preserves logical values when read back.
#[test]
fn shredding_policy_selects_schema_for_multi_chunk_column() -> VortexResult<()> {
    let chunk0 = StructArray::from_fields(&[(
        "payload",
        ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 2).into_array(),
    )])?
    .into_array();
    let chunk1 = StructArray::from_fields(&[(
        "payload",
        ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 2).into_array(),
    )])?
    .into_array();
    let input = ChunkedArray::from_iter([chunk0, chunk1]).into_array();
    let target_dtype = DType::Primitive(PType::I32, Nullability::Nullable);

    let policy = Arc::new(RecordingShreddingPolicy {
        sample_rows: 3,
        schema: target_dtype.clone(),
        calls: Mutex::new(Vec::new()),
    });
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = TableStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(flat)),
    )
    .with_variant_shredding(Arc::clone(&policy) as Arc<dyn VariantShreddingPolicy>);

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let stream = input.to_array_stream().sequenced(ptr);

    let (layout, actual) = block_on(|handle| {
        let segments = Arc::clone(&segments);
        async move {
            let session = new_session().with_handle(handle);
            session.kernels().register_execute_parent_kernel(
                VariantShred.id(),
                Constant,
                ConstantVariantShredKernel,
            );
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await?;
            let reader = layout.new_reader(
                "".into(),
                segments as Arc<dyn SegmentSource>,
                &session,
                &Default::default(),
            )?;
            let expr = get_item("payload", root()).bind(reader.dtype())?;
            let actual = reader
                .projection_evaluation(&(0..4), &expr, MaskFuture::new_true(4))?
                .await?;
            VortexResult::Ok((layout, actual))
        }
    })?;

    // Policy was invoked once with a 3-row sample spanning both chunks.
    assert_eq!(policy.calls.lock().as_slice(), &[3]);

    // The written payload child uses the Variant layout with the policy's typed shredded column.
    let payload_layout = &layout.children()?[0];
    assert!(payload_layout.is::<Variant>());
    assert_eq!(payload_layout.children()?[1].dtype(), &target_dtype);

    // Reading back preserves the logical Variant values across both chunks.
    let expected = ChunkedArray::from_iter([
        ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 2).into_array(),
        ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 2).into_array(),
    ])
    .into_array();
    let mut ctx = new_session().create_execution_ctx();
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

struct CollapsingSegments(TestSegments);

#[async_trait]
impl SegmentSink for CollapsingSegments {
    async fn write(
        &self,
        mut sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        sequence_id.collapse().await;
        self.0.write(sequence_id, buffers).await
    }
}

/// Sampling to EOF after a prior run with a matching shredding schema must not send replayed
/// chunks (whose sequence IDs follow `sample_eof`) to the earlier run's writer.
#[tokio::test]
async fn sampling_to_eof_after_matching_run_does_not_deadlock() -> VortexResult<()> {
    let target_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let preshredded = VariantArray::try_new(
        ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 2).into_array(),
        Some(ConstantArray::new(Scalar::from(Some(7i32)), 2).into_array()),
    )?
    .into_array();
    let unshredded = ConstantArray::new(Scalar::variant(Scalar::from(9i32)), 1).into_array();
    let input = ChunkedArray::try_new(
        vec![preshredded, unshredded],
        DType::Variant(Nullability::NonNullable),
    )?
    .into_array();

    let policy = Arc::new(RecordingShreddingPolicy {
        sample_rows: 10,
        schema: target_dtype,
        calls: Mutex::new(Vec::new()),
    });
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = TableStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(flat)),
    )
    .with_variant_shredding(policy);

    let segments = Arc::new(CollapsingSegments(TestSegments::default()));
    let (ptr, eof) = SequenceId::root().split();
    let stream = input.to_array_stream().sequenced(ptr);

    let session = new_session().with_handle(TokioRuntime::current());
    session.kernels().register_execute_parent_kernel(
        VariantShred.id(),
        Constant,
        ConstantVariantShredKernel,
    );

    let layout = tokio::time::timeout(
        Duration::from_secs(5),
        strategy.write_stream(
            ArrayContext::empty().into(),
            Arc::<CollapsingSegments>::clone(&segments),
            stream,
            eof,
            &session,
        ),
    )
    .await
    .map_err(|_| vortex_err!("deadlocked while writing sampled Variant stream"))??;

    assert!(layout.is::<Variant>());
    let reader = layout.new_reader(
        "".into(),
        Arc::new(segments.0.clone()) as Arc<dyn SegmentSource>,
        &session,
        &Default::default(),
    )?;
    let expr = root().bind(reader.dtype())?;
    let actual = reader
        .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
        .await?;
    let mut ctx = session.create_execution_ctx();
    assert_arrays_eq!(actual, input, &mut ctx);
    Ok(())
}

struct AdaptiveScalarPolicy {
    sample_rows: usize,
    resample_interval: u64,
    calls: Mutex<Vec<usize>>,
}

impl VariantShreddingPolicy for AdaptiveScalarPolicy {
    fn sample_rows(&self, run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        let due = last_chunk.is_none() || run_rows >= self.resample_interval;
        due.then_some(self.sample_rows)
    }

    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self.calls.lock().push(sample.len());
        let first = sample.execute_scalar(0, ctx)?;
        Ok(first
            .as_variant()
            .value()
            .map(|inner| inner.dtype().as_nullable()))
    }
}

/// Periodic resampling (including cross-chunk lookahead with `CollapsingSegments`) switches to
/// the new shredded schema on drift and round-trips every row without deadlocking.
#[tokio::test]
async fn schema_drift_triggers_resample_and_splits_runs() -> VortexResult<()> {
    let dtype = DType::Variant(Nullability::NonNullable);
    let input = ChunkedArray::try_new(
        vec![
            ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 2).into_array(),
            ConstantArray::new(Scalar::variant(Scalar::from("a")), 1).into_array(),
            ConstantArray::new(Scalar::variant(Scalar::from("b")), 1).into_array(),
        ],
        dtype,
    )?
    .into_array();

    let policy = Arc::new(AdaptiveScalarPolicy {
        sample_rows: 3,
        resample_interval: 2,
        calls: Mutex::new(Vec::new()),
    });
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = TableStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(flat)),
    )
    .with_variant_shredding(Arc::clone(&policy) as Arc<dyn VariantShreddingPolicy>);

    let segments = Arc::new(CollapsingSegments(TestSegments::default()));
    let (ptr, eof) = SequenceId::root().split();
    let stream = input.to_array_stream().sequenced(ptr);

    let session = new_session().with_handle(TokioRuntime::current());
    session.kernels().register_execute_parent_kernel(
        VariantShred.id(),
        Constant,
        ConstantVariantShredKernel,
    );

    let layout = tokio::time::timeout(
        Duration::from_secs(5),
        strategy.write_stream(
            ArrayContext::empty().into(),
            Arc::<CollapsingSegments>::clone(&segments),
            stream,
            eof,
            &session,
        ),
    )
    .await
    .map_err(|_| vortex_err!("deadlocked while resampling drifted Variant stream"))??;

    // Initial sample saw 3 rows (chunks 0 and 1); after 2 committed rows, chunk 1 triggered
    // cross-chunk resampling (chunks 1 and 2 to EOF) and switched from i32? to Utf8?.
    assert_eq!(policy.calls.lock().as_slice(), &[3, 2]);
    let runs = layout.children()?;
    assert_eq!(runs.len(), 2);
    assert_eq!(
        runs[0].as_::<Variant>().shredded_dtype(),
        Some(DType::Primitive(PType::I32, Nullability::Nullable))
    );
    assert_eq!(
        runs[1].as_::<Variant>().shredded_dtype(),
        Some(DType::Utf8(Nullability::Nullable))
    );

    let reader = layout.new_reader(
        "".into(),
        Arc::new(segments.0.clone()) as Arc<dyn SegmentSource>,
        &session,
        &Default::default(),
    )?;
    let expr = root().bind(reader.dtype())?;
    let actual = reader
        .projection_evaluation(&(0..4), &expr, MaskFuture::new_true(4))?
        .await?;
    let mut ctx = session.create_execution_ctx();
    assert_arrays_eq!(actual, input, &mut ctx);
    Ok(())
}

#[test]
fn lazy_variant_reader_retries_after_transient_dtype_error() -> VortexResult<()> {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use crate::segments::SegmentFuture;
    use crate::segments::SegmentId;

    struct FailOnceDtypeSegment {
        inner: Arc<dyn SegmentSource>,
        target: SegmentId,
        failed: AtomicBool,
    }

    impl SegmentSource for FailOnceDtypeSegment {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            if id == self.target && !self.failed.swap(true, Ordering::SeqCst) {
                return async { Err(vortex_err!("transient dtype segment read error")) }.boxed();
            }
            self.inner.request(id)
        }
    }

    let core = ConstantArray::new(Scalar::variant(Scalar::from(42i32)), 2).into_array();
    let shredded = PrimitiveArray::from_option_iter([Some(42i32), Some(42)]).into_array();
    let expected = VariantArray::try_new(core, Some(shredded))?.into_array();
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = VariantStrategy::new(
        Arc::new(StructStrategy::new(Arc::clone(&flat), Arc::clone(&flat))),
        flat,
    );
    let (segments, decoded) = write_and_reload(expected.clone(), &strategy)?;
    let dtype_segment = decoded.as_::<Variant>().shredded_dtype_segment();

    let source: Arc<dyn SegmentSource> = Arc::new(FailOnceDtypeSegment {
        inner: Arc::new(segments),
        target: dtype_segment,
        failed: AtomicBool::new(false),
    });
    let reader = decoded.new_reader("".into(), source, &SESSION, &Default::default())?;
    let root_expr = root().bind(reader.dtype())?;

    // First evaluation fails transiently when reading the shredded dtype segment.
    let first = reader.projection_evaluation(&(0..2), &root_expr, MaskFuture::new_true(2))?;
    assert!(block_on(|_| first).is_err());

    // Subsequent evaluation on the same cached reader retries and succeeds.
    let second = reader.projection_evaluation(&(0..2), &root_expr, MaskFuture::new_true(2))?;
    let out = block_on(|_| second)?;
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(out, expected, &mut ctx);
    Ok(())
}
