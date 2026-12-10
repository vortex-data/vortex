// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeMap;
use std::collections::VecDeque;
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
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::field_path;
use vortex_array::scalar::Scalar;
use vortex_array::stream::ArrayStreamExt;
use vortex_arrow::ArrowSessionExt;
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

/// Like `variant_scalars_equal`, but treats signed integers of different widths (`I8`..`I64`)
/// with the same value as equal, matching Parquet Variant shredding widening small JSON integers
/// into `Int64`.
fn variant_scalars_equal_with_int_widening(lhs: &Scalar, rhs: &Scalar) -> bool {
    if lhs.is_null() || rhs.is_null() {
        return lhs.is_null() && rhs.is_null();
    }
    match (lhs.dtype(), rhs.dtype()) {
        (DType::Variant(_), DType::Variant(_)) => {
            match (lhs.as_variant().value(), rhs.as_variant().value()) {
                (Some(l), Some(r)) => variant_scalars_equal_with_int_widening(l, r),
                (None, None) => true,
                _ => false,
            }
        }
        (DType::Struct(..), DType::Struct(..)) => {
            let lhs_struct = lhs.as_struct();
            let rhs_struct = rhs.as_struct();
            let lhs_names = lhs_struct.names();
            let rhs_names = rhs_struct.names();
            if lhs_names.len() != rhs_names.len() {
                return false;
            }
            let Some(lhs_fields) = lhs_struct.fields_iter() else {
                return false;
            };
            let mut rhs_indices: BTreeMap<&str, VecDeque<usize>> = BTreeMap::new();
            for (idx, name) in rhs_names.iter().enumerate() {
                rhs_indices.entry(name.as_ref()).or_default().push_back(idx);
            }
            lhs_names.iter().zip(lhs_fields).all(|(name, lhs_field)| {
                let Some(rhs_idx) = rhs_indices
                    .get_mut(name.as_ref())
                    .and_then(VecDeque::pop_front)
                else {
                    return false;
                };
                rhs_struct
                    .field_by_idx(rhs_idx)
                    .is_some_and(|rhs_field| {
                        variant_scalars_equal_with_int_widening(&lhs_field, &rhs_field)
                    })
            })
        }
        (DType::Primitive(lp, _), DType::Primitive(rp, _))
            if lp.is_signed_int() && rp.is_signed_int() =>
        {
            lhs.as_primitive().as_::<i64>() == rhs.as_primitive().as_::<i64>()
        }
        _ => variant_scalars_equal(lhs, rhs),
    }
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
        assert!(variant_scalars_equal_with_int_widening(
            &variant.execute_scalar(row, &mut ctx)?,
            &raw.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}

struct CheckShreddingSample {
    rows: usize,
    expected: ArrayRef,
    calls: Arc<AtomicUsize>,
}

impl VariantShreddingPolicy for CheckShreddingSample {
    fn sample_rows(&self, _column: &FieldPath) -> usize {
        self.rows
    }

    fn schema(
        &self,
        column: &FieldPath,
        sample: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        assert!(column.is_root());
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
        assert!(variant_scalars_equal_with_int_widening(
            &read.execute_scalar(row, &mut ctx)?,
            &input.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}

/// A single policy sees logical paths, regardless of chunking or the physical storage tree.
#[rstest]
#[case::both(true, true)]
#[case::payload_only(true, false)]
#[case::other_only(false, true)]
#[case::neither(false, false)]
#[tokio::test]
async fn test_file_variant_shredding_for_each_field(
    parquet_variant_file_session: VortexResult<VortexSession>,
    #[case] shred_payload: bool,
    #[case] shred_other: bool,
) -> VortexResult<()> {
    let session = parquet_variant_file_session?;
    crate::initialize(&session);
    let raw = writer_rows(&session)?;
    let event = VxStruct::from_fields(&[("payload", raw.clone())])?.into_array();
    let table = VxStruct::from_fields(&[("event", event), ("other", raw)])?.into_array();
    let input = ChunkedArray::try_new(vec![table.clone(), table.clone()], table.dtype().clone())?
        .into_array();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let schema = DType::struct_(
        [("kind", DType::Utf8(Nullability::Nullable))],
        Nullability::Nullable,
    );
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_variant_shredding(move |column: &FieldPath| {
            count.fetch_add(1, Ordering::Relaxed);
            let enabled = if *column == field_path!(event.payload) {
                shred_payload
            } else if *column == field_path!(other) {
                shred_other
            } else {
                return Err(vortex_err!("unexpected logical column {column}"));
            };
            Ok(enabled.then(|| schema.clone()))
        })
        .build();
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(bytes)?;
    let fields = file.footer().layout().children()?;
    assert_eq!(
        fields[0].children()?[0].is::<VariantLayoutEncoding>(),
        shred_payload
    );
    assert_eq!(fields[1].is::<VariantLayoutEncoding>(), shred_other);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn path_policy_respects_write_edition(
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
        .with_variant_shredding(move |column: &FieldPath| {
            assert!(column.is_root());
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
        assert!(variant_scalars_equal_with_int_widening(
            &read.execute_scalar(row, &mut ctx)?,
            &input.execute_scalar(row, &mut ctx)?
        ));
    }
    Ok(())
}
