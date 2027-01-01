// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
use parquet_variant::VariantBuilderExt;
use parquet_variant::VariantDecimal4;
use parquet_variant_compute::VariantArrayBuilder;
use parquet_variant_compute::json_to_variant;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray as VxStruct;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::field_path;
use vortex_array::scalar::Scalar;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_buffer::BitBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::col;
use vortex_expr::get_item;
use vortex_expr::is_not_null;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::FixedShredding;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_layout::LayoutRef;
use vortex_layout::layouts::variant::Variant as VariantLayoutEncoding;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::file_session_with_layout_edition;
use super::typed_value_variant_array;
use crate::InferredShredding;
use crate::ParquetVariant;
use crate::Reshred;

const WRITER_ROWS: [&str; 3] = [
    r#"{"kind":"commit","n":1,"commit":{"collection":"post"},"mixed":1}"#,
    r#"{"kind":"identity","n":2,"mixed":"two"}"#,
    r#"{"kind":"commit","n":3,"commit":{"collection":"like"}}"#,
];

fn file_session() -> VortexResult<VortexSession> {
    let session = file_session_with_layout_edition(true)?;
    vortex_functions::initialize(&session);
    crate::initialize(&session);
    Ok(session)
}

fn variants(session: &VortexSession, rows: &[&str]) -> VortexResult<ArrayRef> {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
    ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())
}

fn kind_schema() -> DType {
    DType::struct_(
        [("kind", DType::Utf8(Nullability::Nullable))],
        Nullability::Nullable,
    )
}

async fn write_file(
    session: &VortexSession,
    input: &ArrayRef,
    builder: WriteStrategyBuilder,
) -> VortexResult<VortexFile> {
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(builder.build())
        .write(&mut bytes, input.to_array_stream())
        .await?;
    session.open_options().open_buffer(bytes)
}

async fn shredded_fields(file: &VortexFile, layout: &LayoutRef) -> VortexResult<FieldNames> {
    let dtype = layout
        .as_::<VariantLayoutEncoding>()
        .load_shredded_dtype(file.segment_source().as_ref(), file.session())
        .await?;
    Ok(dtype.as_struct_fields().names().clone())
}

// Compare logical values across runs whose physical shredding can differ.
async fn assert_variant_rows(file: &VortexFile, expected: &ArrayRef) -> VortexResult<()> {
    let read = file.scan()?.into_array_stream()?.read_all().await?;
    let mut ctx = file.session().create_execution_ctx();
    assert_eq!(read.len(), expected.len());
    for row in 0..expected.len() {
        assert!(
            variant_scalars_equal(
                &read.execute_scalar(row, &mut ctx)?,
                &expected.execute_scalar(row, &mut ctx)?
            ),
            "Variant mismatch at row {row}"
        );
    }
    Ok(())
}

#[rstest]
#[case::fixed(false)]
#[case::lookahead(true)]
#[tokio::test]
async fn shreds_a_deferred_take_inside_canonical_storage(
    #[case] lookahead: bool,
) -> VortexResult<()> {
    let session = file_session()?;
    let raw = variants(&session, &WRITER_ROWS)?;
    // Narrowing can fail, so the optimizer must defer the take even though these indices fit.
    let indices = buffer![2u32, 1]
        .into_array()
        .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
    let taken = VariantArray::try_new(raw.take(indices)?, None)?.into_array();
    let builder = WriteStrategyBuilder::from_session(&session);
    let (input, builder, expected) = if lookahead {
        // The first row alone has no fields to infer.
        let first = variants(&session, &["{}"])?;
        (
            ChunkedArray::from_iter([first, taken]).into_array(),
            builder.with_variant_shredding(InferredShredding::default()),
            variants(&session, &["{}", WRITER_ROWS[2], WRITER_ROWS[1]])?,
        )
    } else {
        (
            taken,
            builder.with_variant_shredding(FixedShredding::new(kind_schema())),
            variants(&session, &[WRITER_ROWS[2], WRITER_ROWS[1]])?,
        )
    };
    let file = write_file(&session, &input, builder).await?;
    let layout = file.footer().layout();
    assert!(layout.is::<VariantLayoutEncoding>());
    assert!(
        shredded_fields(&file, layout)
            .await?
            .iter()
            .any(|name| name.as_ref() == "kind")
    );
    assert_variant_rows(&file, &expected).await
}

#[tokio::test]
async fn inferred_integer_preserves_decimal_boolean_reads() -> VortexResult<()> {
    let session = file_session()?;
    let mut rows = VariantArrayBuilder::new(2);
    rows.new_object().with_field("n", 1_i64).finish();
    rows.new_object()
        .with_field("n", VariantDecimal4::try_new(4, 0)?)
        .finish();
    let raw = ParquetVariant::from_arrow_variant(&rows.build(), &session.arrow())?;
    let query = variant_get(
        root(),
        VariantPath::field("n"),
        Some(DType::Bool(Nullability::Nullable)),
    );
    let mut ctx = session.create_execution_ctx();
    let expected = raw.clone().apply(&query)?.execute::<ArrayRef>(&mut ctx)?;
    assert_arrays_eq!(
        expected.clone(),
        BoolArray::from_iter([Some(true), None]),
        &mut ctx
    );

    let builder = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(InferredShredding::default().with_max_sampled_rows(1));
    let file = write_file(&session, &raw, builder).await?;
    assert_eq!(shredded_fields(&file, file.footer().layout()).await?, ["n"]);
    let scanned = file
        .scan()?
        .with_projection(query.bind(file.dtype())?)
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(scanned, expected, &mut ctx);
    assert_variant_rows(&file, &raw).await
}

#[tokio::test]
async fn file_scan_preserves_shredded_and_residual_paths() -> VortexResult<()> {
    let session = file_session()?;
    let unshredded = variants(&session, &WRITER_ROWS)?;
    let builder = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(InferredShredding::default());
    let file = write_file(&session, &unshredded, builder).await?;
    assert!(file.footer().layout().is::<VariantLayoutEncoding>());

    let utf8 = DType::Utf8(Nullability::Nullable);
    let i64 = DType::Primitive(PType::I64, Nullability::Nullable);
    let mut ctx = session.create_execution_ctx();
    for (path, dtype) in [
        (VariantPath::field("kind"), utf8.clone()),
        (
            VariantPath::new(["commit".into(), "collection".into()]),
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
async fn inferred_schema_spans_input_chunks(#[case] split: bool) -> VortexResult<()> {
    let session = file_session()?;
    let raw = variants(
        &session,
        &[
            r#"{}"#,
            r#"{"kind":"push","id":1}"#,
            r#"{"kind":"fetch","id":2}"#,
        ],
    )?;
    let input = if split {
        ChunkedArray::from_iter([raw.slice(0..1)?, raw.slice(1..3)?]).into_array()
    } else {
        raw.clone()
    };
    let builder = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(InferredShredding::default());
    let file = write_file(&session, &input, builder).await?;
    let read = file.scan()?.into_array_stream()?.read_all().await?;
    let mut ctx = session.create_execution_ctx();
    let variant = read.execute::<VariantArray>(&mut ctx)?;
    let shredded = variant
        .shredded()
        .ok_or_else(|| vortex_err!("missing shredded kind"))?;
    assert!(shredded.dtype().as_struct_fields().field("kind").is_some());
    assert_arrays_eq!(variant, raw, &mut ctx);
    Ok(())
}

/// The two visible rows in the sample determine the schema. Values under null parents
/// and the next visible row must not contribute fields, even across a chunk boundary.
#[rstest]
#[case::one_chunk(false)]
#[case::cross_chunk(true)]
#[tokio::test]
async fn inferred_schema_skips_hidden_variant_rows(#[case] split: bool) -> VortexResult<()> {
    let session = file_session()?;
    let raw = variants(
        &session,
        &[
            r#"{"hidden":"first"}"#,
            r#"{"kind":"push"}"#,
            r#"{"hidden":"second"}"#,
            r#"{"tag":"post"}"#,
            r#"{"late":"outside the sample"}"#,
        ],
    )?;
    let validity = Validity::from(BitBuffer::from_iter([false, true, false, true, true]));
    let event = VxStruct::try_new(["payload"].into(), [raw], 5, validity)?.into_array();
    let table = VxStruct::from_fields(&[("event", event)])?.into_array();
    let input = if split {
        ChunkedArray::from_iter([table.slice(0..2)?, table.slice(2..5)?]).into_array()
    } else {
        table.clone()
    };

    let builder = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(InferredShredding::default().with_max_sampled_rows(2));
    let file = write_file(&session, &input, builder).await?;
    // The nullable event stores its validity before its payload.
    let payload = &file.footer().layout().children()?[0].children()?[1];
    assert_eq!(shredded_fields(&file, payload).await?, ["kind", "tag"]);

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
    #[case] sample_rows: usize,
    #[case] expected_len: usize,
    #[case] large_chunk: bool,
) -> VortexResult<()> {
    let session = file_session()?;
    let padding = if large_chunk {
        "x".repeat(1 << 20)
    } else {
        String::new()
    };
    let second = format!(r#"{{"kind":"second","padding":"{padding}"}}"#);
    let rows = [
        r#"{"kind":"first"}"#,
        second.as_str(),
        r#"{"kind":"third"}"#,
        r#"{"kind":"fourth"}"#,
    ];
    let preshredded = typed_value_variant_array()?;
    // Parse each chunk separately so small chunks do not retain the large Arrow buffer.
    let input = ChunkedArray::from_iter([
        preshredded.clone(),
        variants(&session, &rows[..1])?,
        preshredded,
        variants(&session, &rows[1..3])?,
        variants(&session, &rows[3..])?,
    ])
    .into_array();
    let calls = Arc::new(AtomicUsize::new(0));
    let policy = CheckShreddingSample {
        rows: sample_rows,
        expected: variants(&session, &rows)?.slice(0..expected_len)?,
        calls: Arc::clone(&calls),
    };
    let builder = WriteStrategyBuilder::from_session(&session).with_variant_shredding(policy);
    let file = write_file(&session, &input, builder).await?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_variant_rows(&file, &input).await
}

/// A column policy applies only to the selected Variant. Siblings retain the default,
/// including when the default is to leave raw input unshredded.
#[rstest]
#[case::default_policy(true, false)]
#[case::nested_override(true, true)]
#[case::only_nested_column(false, true)]
#[tokio::test]
async fn column_overrides_preserve_sibling_policies(
    #[case] infer_by_default: bool,
    #[case] fixed_payload: bool,
) -> VortexResult<()> {
    let session = file_session()?;
    let payload_rows = variants(&session, &WRITER_ROWS)?;
    let other_rows = variants(
        &session,
        &[
            r#"{"tag":"alpha"}"#,
            r#"{"tag":"beta"}"#,
            r#"{"tag":"gamma"}"#,
        ],
    )?;
    let event = VxStruct::from_fields(&[("payload", payload_rows)])?.into_array();
    let table = VxStruct::from_fields(&[("event", event), ("other", other_rows)])?.into_array();
    let input = ChunkedArray::from_iter([table.clone(), table]).into_array();

    let mut builder = WriteStrategyBuilder::from_session(&session);
    if infer_by_default {
        builder = builder.with_variant_shredding(InferredShredding::default());
    }
    if fixed_payload {
        builder = builder.with_variant_shredding_for(
            field_path!(event.payload),
            FixedShredding::new(kind_schema()),
        );
    }
    let file = write_file(&session, &input, builder).await?;
    let fields = file.footer().layout().children()?;
    let payload = shredded_fields(&file, &fields[0].children()?[0]).await?;
    assert!(payload.find("kind").is_some());
    assert!(payload.find("tag").is_none());
    assert_eq!(payload.find("commit").is_some(), !fixed_payload);
    if infer_by_default {
        assert_eq!(shredded_fields(&file, &fields[1]).await?, ["tag"]);
    } else {
        assert!(!fields[1].is::<VariantLayoutEncoding>());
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
    let raw = variants(&session, &WRITER_ROWS)?;
    let shredded = VariantShred::try_new(raw.clone(), kind_schema())?
        .into_array()
        .execute::<VariantArray>(&mut session.create_execution_ctx())?
        .into_array();
    let input = ChunkedArray::from_iter([shredded, raw.clone(), raw]).into_array();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let builder = WriteStrategyBuilder::from_session(&session).with_variant_shredding(
        move |_sample: &ArrayRef, _ctx: &mut ExecutionCtx| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        },
    );
    write_file(&session, &input, builder).await?;
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(allow_layout));
    Ok(())
}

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
    #[case] first_rows: &[&str],
    #[case] second_rows: &[&str],
    #[case] expected_first_fields: Option<&[&str]>,
    #[case] expected_second_fields: &[&str],
) -> VortexResult<()> {
    let session = file_session()?;
    let input = ChunkedArray::from_iter([
        variants(&session, first_rows)?,
        variants(&session, second_rows)?,
    ])
    .into_array();
    let policy = InferredShredding::default()
        .with_max_sampled_rows(first_rows.len())
        .with_resample_interval(first_rows.len() as u64);
    let builder = WriteStrategyBuilder::from_session(&session).with_variant_shredding(policy);
    let file = write_file(&session, &input, builder).await?;
    let runs = file.footer().layout().children()?;
    assert_eq!(runs.len(), 2);
    if let Some(names) = expected_first_fields {
        assert_eq!(shredded_fields(&file, &runs[0]).await?, names);
    } else {
        assert!(!runs[0].is::<VariantLayoutEncoding>());
    }
    assert_eq!(
        shredded_fields(&file, &runs[1]).await?,
        expected_second_fields
    );
    assert_variant_rows(&file, &input).await
}

/// A refresh that spans chunks or ends at EOF still produces one layout for a stable schema.
#[rstest]
#[case::within_chunk(2)]
#[case::cross_chunk(3)]
#[case::short_at_eof(5)]
#[tokio::test]
async fn resample_keeps_single_run_when_schema_is_unchanged(
    #[case] sample_rows: usize,
) -> VortexResult<()> {
    let session = file_session()?;
    let input = ChunkedArray::from_iter([
        variants(&session, &[r#"{"a":"x"}"#, r#"{"a":"y"}"#])?,
        variants(&session, &[r#"{"a":"z"}"#, r#"{"a":"w"}"#])?,
        variants(&session, &[r#"{"a":"v"}"#, r#"{"a":"u"}"#])?,
    ])
    .into_array();
    let policy = InferredShredding::default()
        .with_max_sampled_rows(sample_rows)
        .with_resample_interval(2);
    let builder = WriteStrategyBuilder::from_session(&session).with_variant_shredding(policy);
    let file = write_file(&session, &input, builder).await?;
    assert!(file.footer().layout().is::<VariantLayoutEncoding>());
    let read = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(read, input, &mut session.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn key_statistics_do_not_decode_deeply_nested_arrays() -> VortexResult<()> {
    let session = file_session()?;
    // Wrap a Variant null in 129 singleton arrays with two-byte offsets.
    let mut value = vec![0u8];
    for _ in 0..129 {
        let mut array = vec![0x07, 1, 0, 0];
        array.extend_from_slice(&u16::try_from(value.len())?.to_le_bytes());
        array.extend(value);
        value = array;
    }
    let input = ParquetVariant::try_new(
        Validity::NonNullable,
        VarBinViewArray::from_iter_bin([EMPTY_VARIANT_METADATA_BYTES]).into_array(),
        Some(VarBinViewArray::from_iter_bin([value]).into_array()),
        None,
    )?
    .into_array();
    let file = write_file(
        &session,
        &input,
        WriteStrategyBuilder::from_session(&session),
    )
    .await?;
    assert_eq!(file.row_count(), 1);
    Ok(())
}

#[rstest]
#[case::root(false, false)]
#[case::nested(true, false)]
#[case::nullable_parent(true, true)]
#[tokio::test]
async fn variant_keys_prune_only_zones_missing_the_field(
    #[case] nested: bool,
    #[case] nullable: bool,
) -> VortexResult<()> {
    let session = file_session()?;
    let first = variants(&session, &[r#"{"kind":"a","early":"yes"}"#])?;
    let second = variants(
        &session,
        &[
            r#"{"kind":"b","late":"yes"}"#,
            r#"{"kind":"c","other":"value"}"#,
            r#"{"kind":"d","other":null}"#,
            r#"{"kind":"e","late":"end"}"#,
        ],
    )?;
    let (input, column) = if nested {
        let wrap = |payload: ArrayRef| -> VortexResult<ArrayRef> {
            let validity = if nullable {
                Validity::from_iter((0..payload.len()).map(|i| i != 1))
            } else {
                Validity::NonNullable
            };
            let event = VxStruct::try_from_iter_with_validity([("payload", payload)], validity)?
                .into_array();
            Ok(VxStruct::from_fields(&[("event", event)])?.into_array())
        };
        (
            ChunkedArray::from_iter([wrap(first)?, wrap(second)?]),
            get_item("payload", col("event")),
        )
    } else {
        (ChunkedArray::from_iter([first, second]), root())
    };
    let input = input.into_array();
    let builder = WriteStrategyBuilder::from_session(&session)
        .with_row_block_size(2)
        .with_variant_shredding(FixedShredding::new(kind_schema()));
    let file = write_file(&session, &input, builder).await?;
    let reader = file.layout_reader()?;
    // The first zone straddles input chunks. The final zone has only one row.
    for (field, kept) in [
        ("early", [true, true, false, false, false]),
        ("late", [true, true, false, false, true]),
        ("absent", [false; 5]),
        ("kind", [true; 5]),
    ] {
        let get = variant_get(
            column.clone(),
            VariantPath::field(field),
            Some(DType::Utf8(Nullability::Nullable)),
        );
        let expr = is_not_null(get).bind(file.dtype())?;
        let actual = reader
            .pruning_evaluation(&(0..5), &expr, Mask::new_true(5))?
            .await?;
        assert_eq!(actual, Mask::from_iter(kept), "{field}");
    }
    Ok(())
}

#[rstest]
#[case::inferred(true, false)]
#[case::fixed(false, false)]
#[case::reshred_fixed(false, true)]
#[tokio::test]
async fn writer_shreds_parquet_variant_beside_constant_chunks(
    #[case] inferred: bool,
    #[case] reshred: bool,
) -> VortexResult<()> {
    let session = file_session()?;
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(WRITER_ROWS));
    let raw =
        ParquetVariant::from_arrow_variant_nullable(&json_to_variant(&json)?, &session.arrow())?;
    let dtype = raw.dtype().clone();
    let null_run = ConstantArray::new(Scalar::null(dtype.clone()), 2).into_array();
    let scalar_run =
        ConstantArray::new(Scalar::variant(Scalar::from(42i32)).cast(&dtype)?, 2).into_array();
    let input = ChunkedArray::from_iter([null_run, raw.slice(0..1)?, scalar_run, raw.slice(1..3)?])
        .into_array();

    let builder = WriteStrategyBuilder::from_session(&session);
    let builder = if inferred {
        builder.with_variant_shredding(InferredShredding::default())
    } else if reshred {
        builder.with_variant_shredding(Reshred(FixedShredding::new(kind_schema())))
    } else {
        builder.with_variant_shredding(FixedShredding::new(kind_schema()))
    };
    let file = write_file(&session, &input, builder).await?;
    assert!(
        file.footer()
            .layout()
            .children()?
            .iter()
            .any(|child| child.is::<VariantLayoutEncoding>())
    );
    assert_variant_rows(&file, &input).await
}

#[tokio::test]
async fn compaction_can_preserve_replace_or_remove_shredding() -> VortexResult<()> {
    let session = file_session()?;
    let raw = variants(&session, &WRITER_ROWS)?;
    let builder = || WriteStrategyBuilder::from_session(&session);
    let original = write_file(
        &session,
        &raw,
        builder().with_variant_shredding(InferredShredding::default()),
    )
    .await?;
    let input = original.scan()?.into_array_stream()?.read_all().await?;
    let fixed = FixedShredding::new(kind_schema());

    let preserved = write_file(
        &session,
        &input,
        builder().with_variant_shredding(fixed.clone()),
    )
    .await?;
    assert_eq!(
        shredded_fields(&preserved, preserved.footer().layout()).await?,
        ["commit", "kind", "n"]
    );

    let inferred = write_file(
        &session,
        &input,
        builder().with_variant_shredding(Reshred(InferredShredding::default())),
    )
    .await?;
    assert_eq!(
        shredded_fields(&inferred, inferred.footer().layout()).await?,
        ["commit", "kind", "n"]
    );
    assert_variant_rows(&inferred, &raw).await?;

    struct Deferred;
    impl VariantShreddingPolicy for Deferred {
        fn sample_rows(&self, _: u64, _: Option<&VariantArray>) -> Option<usize> {
            None
        }

        fn schema(&self, _: &ArrayRef, _: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
            unreachable!("a deferred sample must not select a schema")
        }
    }
    let deferred = write_file(
        &session,
        &input,
        builder().with_variant_shredding(Reshred(Deferred)),
    )
    .await?;
    assert_eq!(
        shredded_fields(&deferred, deferred.footer().layout()).await?,
        ["commit", "kind", "n"]
    );
    assert_variant_rows(&deferred, &raw).await?;

    let replaced = write_file(
        &session,
        &input,
        builder().with_variant_shredding(Reshred(fixed)),
    )
    .await?;
    assert_eq!(
        shredded_fields(&replaced, replaced.footer().layout()).await?,
        ["kind"]
    );
    assert_variant_rows(&replaced, &raw).await?;

    let plain = write_file(
        &session,
        &input,
        builder().with_variant_shredding(Reshred(InferredShredding::default().with_max_fields(0))),
    )
    .await?;
    assert!(!plain.footer().layout().is::<VariantLayoutEncoding>());
    assert_variant_rows(&plain, &raw).await?;

    let root = write_file(
        &session,
        &input,
        builder().with_variant_shredding(Reshred(FixedShredding::new(input.dtype().clone()))),
    )
    .await?;
    assert!(!root.footer().layout().is::<VariantLayoutEncoding>());
    assert_variant_rows(&root, &raw).await
}

#[tokio::test]
async fn compaction_samples_typed_and_residual_fields_across_batches() -> VortexResult<()> {
    let session = file_session()?;
    // Skipping the typed second row would make rare appear in 100% of the sample.
    let rows = [r#"{"kind":"one","rare":"x"}"#, r#"{"kind":"two"}"#];
    let raw = variants(&session, &rows)?;
    let typed = VariantShred::try_new(raw.slice(1..2)?, kind_schema())?
        .into_array()
        .execute::<VariantArray>(&mut session.create_execution_ctx())?;
    let input = ChunkedArray::from_iter([raw.slice(0..1)?, typed.into_array()]).into_array();
    let policy = InferredShredding::default().with_min_presence_percent(100);
    let builder =
        WriteStrategyBuilder::from_session(&session).with_variant_shredding(Reshred(policy));
    let file = write_file(&session, &input, builder).await?;
    assert_eq!(
        shredded_fields(&file, file.footer().layout()).await?,
        ["kind"]
    );
    assert_variant_rows(&file, &raw).await
}

#[tokio::test]
async fn inference_samples_across_each_chunk_and_keeps_unsampled_residuals() -> VortexResult<()> {
    let session = file_session()?;
    let first = variants(
        &session,
        &[
            r#"{"a":"one"}"#,
            r#"{"a":"two","rare":"present"}"#,
            r#"{"b":"three"}"#,
            r#"{"b":"four"}"#,
        ],
    )?;
    let last = variants(&session, &[r#"{"c":"five"}"#])?;
    let input = ChunkedArray::from_iter([first, last]).into_array();
    let policy = InferredShredding::default()
        .with_max_sampled_rows(2)
        .with_resample_interval(1);
    let builder = WriteStrategyBuilder::from_session(&session).with_variant_shredding(policy);
    let file = write_file(&session, &input, builder).await?;
    let runs = file.footer().layout().children()?;
    assert_eq!(runs.len(), 2);
    assert_eq!(shredded_fields(&file, &runs[0]).await?, ["a", "b"]);
    assert_eq!(shredded_fields(&file, &runs[1]).await?, ["c"]);
    for name in ["a", "b", "c", "rare", "absent"] {
        let expr = variant_get(
            root(),
            VariantPath::field(name),
            Some(DType::Utf8(Nullability::Nullable)),
        );
        let actual = file
            .scan()?
            .with_projection(expr.bind(file.dtype())?)
            .into_array_stream()?
            .read_all()
            .await?;
        let expected = input.clone().apply(&expr)?;
        assert_arrays_eq!(actual, expected, &mut session.create_execution_ctx());
    }
    assert_variant_rows(&file, &input).await
}
