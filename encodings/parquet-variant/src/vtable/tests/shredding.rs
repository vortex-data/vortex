// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use parquet_variant_compute::json_to_variant;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray as VxStruct;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::field_path;
use vortex_array::scalar::Scalar;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_buffer::BitBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_get::VariantPathElement;
use vortex_functions::variant_shred::FixedShredding;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_layout::layouts::variant::Variant as VariantLayoutEncoding;
use vortex_session::VortexSession;

use super::file_session_with_layout_edition;
use super::parquet_variant_file_session;
use super::typed_value_variant_array;
use crate::InferredShredding;
use crate::ParquetVariant;

const WRITER_ROWS: [&str; 3] = [
    r#"{"kind":"commit","n":1,"commit":{"collection":"post"},"mixed":1}"#,
    r#"{"kind":"identity","n":2,"mixed":"two"}"#,
    r#"{"kind":"commit","n":3,"commit":{"collection":"like"}}"#,
];

fn writer_rows(session: &VortexSession) -> VortexResult<ArrayRef> {
    let json: ArrowArrayRef = Arc::new(StringArray::from(WRITER_ROWS.to_vec()));
    ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())
}

/// A writer with a shredding policy writes an unshredded Variant with the Variant layout
/// too, and a scan extracts what the unshredded Variant holds.
#[rstest]
#[tokio::test]
async fn test_file_roundtrip_variant_shredded_by_the_writer(
    parquet_variant_file_session: VortexResult<VortexSession>,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let unshredded = writer_rows(&session)?;

    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(
            WriteStrategyBuilder::from_session(&session)
                .with_variant_shredding(InferredShredding::default())
                .build(),
        )
        .write(&mut bytes, unshredded.to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(bytes)?;
    assert!(file.footer().layout().is::<VariantLayoutEncoding>());

    let utf8 = DType::Utf8(Nullability::Nullable);
    let i64 = DType::Primitive(PType::I64, Nullability::Nullable);
    let mut ctx = session.create_execution_ctx();
    for (path, dtype) in [
        (VariantPath::field("kind"), utf8.clone()),
        (
            VariantPath::new([
                VariantPathElement::field("commit"),
                VariantPathElement::field("collection"),
            ]),
            utf8.clone(),
        ),
        (VariantPath::field("n"), i64.clone()),
        // A field of two types is not shredded, and stays in the core storage.
        (VariantPath::field("mixed"), utf8),
        (VariantPath::field("mixed"), i64),
    ] {
        let extraction = variant_get(root(), path, Some(dtype));
        let expected = unshredded
            .clone()
            .apply(&extraction)?
            .execute::<ArrayRef>(&mut ctx)?;
        let scanned = file
            .scan()?
            .with_projection(extraction.bind(file.dtype())?)
            .into_array_stream()?
            .read_all()
            .await?;
        assert_arrays_eq!(scanned, expected, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case::single_chunk(false)]
#[case::one_row_first_chunk(true)]
#[tokio::test]
async fn inferred_schema_spans_input_chunks(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] split: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
        r#"{}"#,
        r#"{"kind":"push","id":1}"#,
        r#"{"kind":"fetch","id":2}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())?;
    let input = if split {
        ChunkedArray::try_new([raw.slice(0..1)?, raw.slice(1..3)?], raw.dtype().clone())?
            .into_array()
    } else {
        raw.clone()
    };
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(
            WriteStrategyBuilder::from_session(&session)
                .with_variant_shredding(InferredShredding::default())
                .build(),
        )
        .write(&mut bytes, input.to_array_stream())
        .await?;
    let read = session
        .open_options()
        .open_buffer(bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    let mut ctx = session.create_execution_ctx();
    let variant = read.execute::<VariantArray>(&mut ctx)?;
    let shredded = variant
        .shredded()
        .ok_or_else(|| vortex_err!("missing shredded kind"))?;
    assert!(shredded.dtype().as_struct_fields().field("kind").is_some());
    assert_eq!(variant.len(), raw.len());
    for row in 0..raw.len() {
        assert!(variant_scalars_equal(
            &variant.execute_scalar(row, &mut ctx)?,
            &raw.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}

/// The two visible rows in the sample determine the schema. Values under null parents
/// and the next visible row must not contribute fields, even across a chunk boundary.
#[rstest]
#[case::one_chunk(false)]
#[case::cross_chunk(true)]
#[tokio::test]
async fn inferred_schema_skips_hidden_variant_rows(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] split: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"hidden":"first"}"#,
        r#"{"kind":"push"}"#,
        r#"{"hidden":"second"}"#,
        r#"{"tag":"post"}"#,
        r#"{"late":"outside the sample"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())?;
    let validity = Validity::from(BitBuffer::from_iter([false, true, false, true, true]));
    let event = VxStruct::try_new(["payload"].into(), [raw], 5, validity)?.into_array();
    let table = VxStruct::from_fields(&[("event", event)])?.into_array();
    let input = if split {
        let chunks = [table.slice(0..2)?, table.slice(2..5)?];
        ChunkedArray::try_new(chunks, table.dtype().clone())?.into_array()
    } else {
        table.clone()
    };

    let policy = InferredShredding::default().with_max_sampled_rows(2);
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(
            WriteStrategyBuilder::from_session(&session)
                .with_variant_shredding(policy)
                .build(),
        )
        .write(&mut bytes, input.to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(bytes)?;
    // The nullable event stores its validity before its payload.
    let payload = &file.footer().layout().children()?[0].children()?[1];
    let dtype = payload
        .as_::<VariantLayoutEncoding>()
        .load_shredded_dtype(file.segment_source().as_ref(), &session)
        .await?;
    let fields = dtype.as_struct_fields();
    assert_eq!(fields.nfields(), 2);
    assert!(fields.field("kind").is_some());
    assert!(fields.field("tag").is_some());

    let read = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(read, table, &mut session.create_execution_ctx());
    Ok(())
}

struct CheckShreddingSample {
    rows: usize,
    expected: ArrayRef,
    calls: Arc<AtomicUsize>,
}

impl VariantShreddingPolicy for CheckShreddingSample {
    fn sample_rows(&self, _run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        last_chunk.is_none().then_some(self.rows)
    }

    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        assert_arrays_eq!(sample.clone(), self.expected, ctx);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }
}

#[rstest]
#[case::no_lookahead(0, 0, false)]
#[case::row_limit(2, 2, false)]
#[case::short_at_eof(100, 4, false)]
#[case::byte_limit(100, 3, true)]
#[tokio::test]
async fn shredding_replays_the_probe_in_order(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] rows: usize,
    #[case] expected_len: usize,
    #[case] large_chunk: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let padding = if large_chunk {
        "x".repeat(1 << 20)
    } else {
        String::new()
    };
    let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
        r#"{"kind":"first"}"#.to_owned(),
        format!(r#"{{"kind":"second","padding":"{padding}"}}"#),
        r#"{"kind":"third"}"#.to_owned(),
        r#"{"kind":"fourth"}"#.to_owned(),
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())?;
    let preshredded = typed_value_variant_array()?;
    // Use independent buffers: slicing a large Arrow buffer can retain the full allocation.
    let one = |start, len| -> VortexResult<ArrayRef> {
        let strings = json.slice(start, len);
        ParquetVariant::from_arrow_variant(&json_to_variant(&strings)?, &session.arrow())
    };
    let chunks = [
        preshredded.clone(),
        one(0, 1)?,
        preshredded,
        one(1, 2)?,
        one(3, 1)?,
    ];
    let dtype = raw.dtype().clone();
    let input = ChunkedArray::try_new(chunks, dtype)?.into_array();
    let calls = Arc::new(AtomicUsize::new(0));
    let policy = CheckShreddingSample {
        rows,
        expected: raw.slice(0..expected_len)?,
        calls: Arc::clone(&calls),
    };
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(
            WriteStrategyBuilder::from_session(&session)
                .with_variant_shredding(policy)
                .build(),
        )
        .write(&mut bytes, input.to_array_stream())
        .await?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let read = session
        .open_options()
        .open_buffer(bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    let mut ctx = session.create_execution_ctx();
    assert_eq!(read.len(), input.len());
    for row in 0..input.len() {
        assert!(variant_scalars_equal(
            &read.execute_scalar(row, &mut ctx)?,
            &input.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}

/// A column policy applies only to the selected Variant. Siblings retain the default,
/// including when the default is to leave raw input unshredded.
#[rstest]
#[case::default_policy(true, false)]
#[case::nested_override(true, true)]
#[case::only_nested_column(false, true)]
#[tokio::test]
async fn test_file_variant_shredding_infers_independent_column_schemas(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] infer_by_default: bool,
    #[case] fixed_payload: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let payload_rows = writer_rows(&session)?;
    let tag_json: ArrowArrayRef = Arc::new(StringArray::from(vec![
        r#"{"tag":"alpha"}"#,
        r#"{"tag":"beta"}"#,
        r#"{"tag":"gamma"}"#,
    ]));
    let other_rows =
        ParquetVariant::from_arrow_variant(&json_to_variant(&tag_json)?, &session.arrow())?;
    let event = VxStruct::from_fields(&[("payload", payload_rows)])?.into_array();
    let table = VxStruct::from_fields(&[("event", event), ("other", other_rows)])?.into_array();
    let input = ChunkedArray::try_new(vec![table.clone(), table.clone()], table.dtype().clone())?
        .into_array();

    let mut builder = WriteStrategyBuilder::from_session(&session);
    if infer_by_default {
        builder = builder.with_variant_shredding(InferredShredding::default());
    }
    if fixed_payload {
        let schema = DType::struct_(
            [("kind", DType::Utf8(Nullability::Nullable))],
            Nullability::Nullable,
        );
        builder = builder
            .with_variant_shredding_for(field_path!(event.payload), FixedShredding::new(schema));
    }
    let strategy = builder.build();
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(bytes)?;
    let fields = file.footer().layout().children()?;
    let payload_layout = &fields[0].children()?[0];
    let other_layout = &fields[1];
    assert!(payload_layout.is::<VariantLayoutEncoding>());
    assert_eq!(other_layout.is::<VariantLayoutEncoding>(), infer_by_default);

    let payload_shredded = payload_layout
        .as_::<VariantLayoutEncoding>()
        .load_shredded_dtype(file.segment_source().as_ref(), &session)
        .await?;
    assert!(payload_shredded.as_struct_fields().field("kind").is_some());
    assert!(payload_shredded.as_struct_fields().field("tag").is_none());
    assert_eq!(
        payload_shredded
            .as_struct_fields()
            .field("commit")
            .is_some(),
        !fixed_payload
    );
    if infer_by_default {
        let other_shredded = other_layout
            .as_::<VariantLayoutEncoding>()
            .load_shredded_dtype(file.segment_source().as_ref(), &session)
            .await?;
        assert!(other_shredded.as_struct_fields().field("tag").is_some());
        assert!(other_shredded.as_struct_fields().field("kind").is_none());
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn policy_respects_write_edition(
    #[values(false, true)] allow_layout: bool,
) -> VortexResult<()> {
    let session = file_session_with_layout_edition(allow_layout)?;
    crate::initialize(&session);
    let raw = writer_rows(&session)?;
    let dtype = raw.dtype().clone();
    let schema = DType::struct_(
        [("kind", DType::Utf8(Nullability::Nullable))],
        Nullability::Nullable,
    );
    let shredded = VariantShred::try_new(raw.clone(), schema)?
        .into_array()
        .execute::<VariantArray>(&mut session.create_execution_ctx())?
        .into_array();
    let input = ChunkedArray::try_new(vec![shredded, raw.clone(), raw], dtype)?.into_array();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(move |_sample: &ArrayRef, _ctx: &mut ExecutionCtx| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        })
        .build();
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(allow_layout));
    Ok(())
}

/// When later chunks drift in shape, type, new fields, or transition from unshredded scalars
/// to objects, `InferredShredding` re-samples at its interval and writes a new `VariantLayout`
/// run with the adapted schema while preserving every value.
#[rstest]
#[case::shape_shift(
    &[r#"{"a":"x"}"#, r#"{"a":"y"}"#],
    &[r#"{"b":"p"}"#, r#"{"b":"q"}"#],
    Some(&["a"][..]),
    &["b"][..],
)]
#[case::type_drift(
    &[r#"{"a":"x","b":"y"}"#, r#"{"a":"w","b":"v"}"#],
    &[r#"{"a":42,"b":"z"}"#, r#"{"a":"again","b":"u"}"#, r#"{"a":99,"b":"u"}"#],
    Some(&["a", "b"][..]),
    &["b"][..],
)]
#[case::additive_drift(
    &[r#"{"a":"x"}"#, r#"{"a":"y"}"#],
    &[r#"{"a":"x","extra":"p"}"#, r#"{"a":"y","extra":"q"}"#],
    Some(&["a"][..]),
    &["a", "extra"][..],
)]
#[case::unshredded_recovery(
    &["1", "2"],
    &[r#"{"a":"hello"}"#, r#"{"a":"world"}"#],
    None,
    &["a"][..],
)]
#[tokio::test]
async fn inferred_shredding_adapts_to_schema_drift(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] first_rows: &[&str],
    #[case] second_rows: &[&str],
    #[case] expected_first_fields: Option<&[&str]>,
    #[case] expected_second_fields: &[&str],
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let make_chunk = |rows: &[&str]| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())
    };
    let c0 = make_chunk(first_rows)?;
    let c1 = make_chunk(second_rows)?;
    let input =
        ChunkedArray::try_new([c0, c1], DType::Variant(Nullability::NonNullable))?.into_array();

    let policy = InferredShredding::default()
        .with_max_sampled_rows(first_rows.len())
        .with_resample_interval(first_rows.len() as u64);
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(policy)
        .build();
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;

    let file = session.open_options().open_buffer(bytes)?;
    let runs = file.footer().layout().children()?;
    assert_eq!(runs.len(), 2);

    match expected_first_fields {
        Some(names) => {
            assert!(runs[0].is::<VariantLayoutEncoding>());
            let dtype = runs[0]
                .as_::<VariantLayoutEncoding>()
                .load_shredded_dtype(file.segment_source().as_ref(), &session)
                .await?;
            let actual_names: Vec<_> = dtype
                .as_struct_fields()
                .names()
                .iter()
                .map(|n| n.as_ref())
                .collect();
            assert_eq!(actual_names, names);
        }
        None => assert!(!runs[0].is::<VariantLayoutEncoding>()),
    }

    assert!(runs[1].is::<VariantLayoutEncoding>());
    let second_dtype = runs[1]
        .as_::<VariantLayoutEncoding>()
        .load_shredded_dtype(file.segment_source().as_ref(), &session)
        .await?;
    let second_names: Vec<_> = second_dtype
        .as_struct_fields()
        .names()
        .iter()
        .map(|n| n.as_ref())
        .collect();
    assert_eq!(second_names, expected_second_fields);

    let read = file.scan()?.into_array_stream()?.read_all().await?;
    let mut ctx = session.create_execution_ctx();
    assert_eq!(read.len(), input.len());
    for row in 0..input.len() {
        assert!(variant_scalars_equal(
            &read.execute_scalar(row, &mut ctx)?,
            &input.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}

/// A refresh that spans chunks or ends at EOF still produces one layout for a stable schema.
#[rstest]
#[case::within_chunk(2)]
#[case::cross_chunk(3)]
#[case::short_at_eof(5)]
#[tokio::test]
async fn resample_keeps_single_run_when_schema_is_unchanged(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] sample_rows: usize,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let make_chunk = |rows: &[&str]| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())
    };
    let input = ChunkedArray::try_new(
        [
            make_chunk(&[r#"{"a":"x"}"#, r#"{"a":"y"}"#])?,
            make_chunk(&[r#"{"a":"z"}"#, r#"{"a":"w"}"#])?,
            make_chunk(&[r#"{"a":"v"}"#, r#"{"a":"u"}"#])?,
        ],
        DType::Variant(Nullability::NonNullable),
    )?
    .into_array();

    let policy = InferredShredding::default()
        .with_max_sampled_rows(sample_rows)
        .with_resample_interval(2);
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(policy)
        .build();
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;

    let file = session.open_options().open_buffer(bytes)?;
    assert!(file.footer().layout().is::<VariantLayoutEncoding>());
    let read = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(read, input, &mut session.create_execution_ctx());
    Ok(())
}

#[rstest]
#[case::inferred(true)]
#[case::fixed(false)]
#[tokio::test]
async fn writer_shreds_parquet_variant_beside_constant_chunks(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] inferred: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let json: ArrowArrayRef = Arc::new(StringArray::from(WRITER_ROWS.to_vec()));
    let raw =
        ParquetVariant::from_arrow_variant_nullable(&json_to_variant(&json)?, &session.arrow())?;
    let dtype = raw.dtype().clone();
    let null_run = ConstantArray::new(Scalar::null(dtype.clone()), 2).into_array();
    let scalar_run =
        ConstantArray::new(Scalar::variant(Scalar::from(42i32)).cast(&dtype)?, 2).into_array();
    let input = ChunkedArray::try_new(
        [null_run, raw.slice(0..1)?, scalar_run, raw.slice(1..3)?],
        dtype,
    )?
    .into_array();

    let builder = WriteStrategyBuilder::from_session(&session);
    let strategy = if inferred {
        builder
            .with_variant_shredding(InferredShredding::default())
            .build()
    } else {
        let schema = DType::struct_(
            [("kind", DType::Utf8(Nullability::Nullable))],
            Nullability::Nullable,
        );
        builder
            .with_variant_shredding(FixedShredding::new(schema))
            .build()
    };

    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;

    let file = session.open_options().open_buffer(bytes)?;
    assert!(
        file.footer()
            .layout()
            .children()?
            .iter()
            .any(|child| child.is::<VariantLayoutEncoding>())
    );
    let read = file.scan()?.into_array_stream()?.read_all().await?;
    let mut ctx = session.create_execution_ctx();
    assert_eq!(read.len(), input.len());
    for row in 0..input.len() {
        assert!(variant_scalars_equal(
            &read.execute_scalar(row, &mut ctx)?,
            &input.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}
