// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

mod backpressure;
mod scan_metrics;

use std::fs;
use std::io;
use std::iter;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::LazyLock;

use bytes::Bytes;
use flatbuffers::FlatBufferBuilder;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::pin_mut;
#[cfg(feature = "object_store")]
use object_store::ObjectStoreExt;
#[cfg(feature = "object_store")]
use object_store::memory::InMemory;
#[cfg(feature = "object_store")]
use object_store::path::Path;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use tempfile::tempdir;
use tokio::sync::watch;
use vortex_aggregates::approx_distinct::ApproxDistinct;
use vortex_aggregates::approx_distinct::ApproxDistinctOptions;
use vortex_aggregates::first::First;
use vortex_aggregates::is_compound_sorted::IsCompoundSorted;
use vortex_aggregates::is_compound_sorted::IsCompoundSortedOptions;
use vortex_aggregates::is_compound_sorted::SortDirection;
use vortex_aggregates::last::Last;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::sum_v2::SumV2;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::MapBuilder;
use vortex_array::dtype::BigCast;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::MapDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::PType::I32;
use vortex_array::dtype::StructFields;
use vortex_array::dtype::i256;
use vortex_array::field_path;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_array::match_each_decimal_value_type;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_array::scalar_fn::builtin::pack::PackOptions;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::string::StringDictScheme;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_decimal_byte_parts::DecimalByteParts;
use vortex_decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::PREVIEW;
use vortex_edition::UNSTABLE;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::and;
use vortex_expr::cast;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::gt_eq;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::lt_eq;
use vortex_expr::mask;
use vortex_expr::or;
use vortex_expr::root;
use vortex_functions::expr::is_nan;
use vortex_functions::expr::is_null;
use vortex_functions::expr::lower;
use vortex_functions::expr::select;
use vortex_io::IoBuf;
use vortex_io::VortexWrite;
#[cfg(feature = "object_store")]
use vortex_io::object_store::ObjectStoreWrite;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::RuntimeSession;
use vortex_io::std_file::FileWrite;
use vortex_layout::DynLayout;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::constant::ConstantStrategy;
use vortex_layout::layouts::dict::DictLayoutEncoding;
use vortex_layout::layouts::file_stats::AggregateStats;
use vortex_layout::layouts::flat::Flat;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::layouts::zoned::LegacyStats;
use vortex_layout::layouts::zoned::Zoned;
use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::layouts::zoned::writer::ZonedStrategy;
use vortex_layout::scan::scan_builder::ScanBuilder;
use vortex_layout::scan::split_by::DEFAULT_MAX_SPLIT_ROWS;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::scan::v2::ScanBuilder as V2ScanBuilder;
use vortex_layout::session::LayoutSession;
use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_session::VortexSession;
use vortex_temporal::arrays::TemporalArray;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_temporal::datetime::TimestampOptions;
use vortex_zigzag::ZigZag;

use crate::MAX_METADATA_SEGMENTS;
use crate::MAX_POSTSCRIPT_SIZE;
use crate::OpenOptionsSessionExt;
use crate::V1_FOOTER_FBS_SIZE;
use crate::VERSION;
use crate::VortexFile;
use crate::WriteOptionsSessionExt;
use crate::flatbuffers::footer as fb;
use crate::footer::SegmentSpec;
use crate::v2::ScanDriver;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    vortex_temporal::initialize(&session);
    crate::register_default_encodings(&session);
    vortex_functions::initialize(&session);
    crate::enable_all_registered_array_encodings(&session);

    session
});

fn pruning_aggregate_fns() -> Vec<AggregateFnRef> {
    [Stat::Min, Stat::Max, Stat::NullCount, Stat::NaNCount]
        .into_iter()
        .filter_map(vortex_aggregates::stat_aggregate_fn)
        .collect()
}

/// The value the file statistics entry `aggregates` resolves for `stat`.
fn stat_value(aggregates: &AggregateStats, stat: Stat) -> Precision<ScalarValue> {
    let aggregate_fn = vortex_aggregates::stat_aggregate_fn(stat)
        .vortex_expect("test only uses stats with an aggregate fn");
    aggregates.get(&aggregate_fn).and_then(Scalar::into_value)
}

fn strict_sorted(indices: Buffer<u64>) -> StrictSortedBuffer<u64> {
    StrictSortedBuffer::try_new(indices).expect("test indices should be strictly increasing")
}

fn bind_scan_expr(file: &VortexFile, expr: Expression) -> BoundExpression {
    expr.bind(file.dtype())
        .and_then(|expr| expr.optimize_recursive())
        .vortex_expect("scan expression should bind")
}

#[tokio::test]
async fn test_eof_values() {
    // this test exists as a reminder to think about whether we should increment the version
    // when we change the footer
    assert_eq!(VERSION, 1);
    assert_eq!(V1_FOOTER_FBS_SIZE, 32);
}

// Optional encodings can change compression choices. The footer lists every permitted wire ID,
// so adding one can increase the file size for the same input.
#[rstest]
#[case::default(
    BtrBlocksCompressorBuilder::from_session(&SESSION),
    if cfg!(feature = "zstd") { 70_228 } else { 70_164 }
)]
#[cfg_attr(
    feature = "zstd",
    case::compact(
        BtrBlocksCompressorBuilder::from_session(&SESSION).with_compact(),
        55_324
    )
)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_stock_ticker_file_size(
    #[case] compressor: BtrBlocksCompressorBuilder,
    #[case] expected_size: u64,
) -> VortexResult<()> {
    // Same stock-ticker distribution as the Python IO doctest, with a fixed Rust RNG seed.
    let mut rng = StdRng::seed_from_u64(0);
    let array = PrimitiveArray::from_iter((0..100_000i64).map(|i| rng.random_range(i..=i + 10)))
        .into_array();
    let directory = tempdir()?;
    let path = directory.path().join("stock_ticker.vortex");
    let mut writer = FileWrite::create(&path, TokioRuntime::current()).await?;
    SESSION
        .write_options()
        .with_strategy(
            crate::strategy::WriteStrategyBuilder::from_session(&SESSION)
                .with_btrblocks_builder(compressor)
                .build(),
        )
        .write(&mut writer, array.clone().to_array_stream())
        .await?;
    writer.shutdown().await?;

    let file = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(fs::read(&path)?))?;
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    assert_eq!(fs::metadata(path)?.len(), expected_size);
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_read_simple() {
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
    ])
    .into_array();

    let numbers = ChunkedArray::from_iter([
        buffer![1u32, 2, 3, 4].into_array(),
        buffer![5u32, 6, 7, 8].into_array(),
    ])
    .into_array();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)]).unwrap();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.clone().into_array().to_array_stream())
        .await
        .unwrap();

    let stream = SESSION
        .open_options()
        .open_buffer(buf)
        .unwrap()
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap();
    pin_mut!(stream);

    let mut chunks = Vec::new();

    while let Some(array) = stream.next().await {
        let array = array.unwrap();
        chunks.push(array);
    }

    let result = ChunkedArray::try_new(chunks, st.dtype().clone()).unwrap();
    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_scan_row_range_past_the_end() -> VortexResult<()> {
    // Several chunks, so that the file uses the chunked layout.
    const CHUNK: u32 = 100_000;
    let chunked = ChunkedArray::from_iter(
        (0..3).map(|i| PrimitiveArray::from_iter(i * CHUNK..(i + 1) * CHUNK).into_array()),
    )
    .into_array();
    let rows: u64 = (3 * CHUNK).into();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, chunked.to_array_stream())
        .await?;
    let scan = SESSION.open_options().open_buffer(buf)?.scan()?.prepare()?;

    for range in [rows - 5..rows + 100, rows + 5..rows + 9, 0..rows + 1] {
        assert!(scan.execute_array_stream(Some(range)).is_err());
    }

    let tail = scan
        .execute_array_stream(Some(rows - 5..rows))?
        .read_all()
        .await?;
    assert_eq!(tail.len(), 5);
    Ok(())
}

#[rstest]
#[case::non_nullable(Validity::NonNullable)]
#[case::partially_valid(Validity::from_iter([true, false, true, true, false]))]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_decimal_widen_default_writer_roundtrip(
    #[case] validity: Validity,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal_dtype = DecimalDType::new(18, 2);
    let values = DecimalArray::new(
        buffer![-125i16, 50, 0, 250, 900],
        DecimalDType::new(4, 2),
        validity.clone(),
        &mut ctx,
    );
    let dtype = DType::Decimal(decimal_dtype, validity.nullability());
    let widened = WidenArray::try_new(values.into_array(), dtype)?.into_array();
    let array = StructArray::from_fields(&[("decimal", widened)])?.into_array();
    let expected_values = DecimalArray::new(
        buffer![-125i64, 50, 0, 250, 900],
        decimal_dtype,
        validity,
        &mut ctx,
    );
    let expected = StructArray::from_fields(&[("decimal", expected_values.into_array())])?;

    let actual = write_read_roundtrip(array).await?;

    assert_arrays_eq!(actual, expected, &mut ctx);

    Ok(())
}

#[rstest]
#[case::constant(FixedSizeBinaryArray::from_iter([[1, 2, 3, 4]; 100], 4))]
#[case::non_nullable(FixedSizeBinaryArray::from_iter(
    (0u8..100).map(|i| [i, i.wrapping_mul(7), 3, 255 - i]),
    4,
))]
#[case::nullable(FixedSizeBinaryArray::from_option_iter(
    (0u8..100).map(|i| (i % 3 != 0).then_some([i; 5])),
    5,
))]
#[case::zero_width(FixedSizeBinaryArray::from_option_iter(
    (0..10).map(|i| (i % 2 == 0).then_some([0u8; 0])),
    0,
))]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_fixed_size_binary_file_round_trip(
    #[case] values: FixedSizeBinaryArray,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let expected = StructArray::from_fields(&[("fsb", values.into_array())])?;

    let actual = write_read_roundtrip(expected.clone().into_array()).await?;

    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::zero_width(0)]
#[case::four_byte_alignment(4)]
#[case::wide_odd(33)]
#[case::wide_power_of_two(64)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn flat_fixed_size_binary_round_trips_through_both_scans(
    #[case] width: u8,
) -> VortexResult<()> {
    let rows = [
        Some((0..width).collect::<Vec<_>>()),
        None,
        Some((0..width).rev().collect()),
    ];
    let expected = FixedSizeBinaryArray::from_option_iter(rows, width.into()).into_array();

    // Bypass compression so both scans read the FixedSizeBinary encoding even at width zero.
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut buf, expected.to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    let v1 = file.scan()?.into_array_stream()?.read_all().await?;

    let scan = V2ScanBuilder::new(SESSION.clone(), file.scan_file());
    let driver = ScanDriver::new(TokioRuntime::current(), 1, true);
    let v2 = ArrayStreamAdapter::new(scan.dtype().clone(), driver.run(scan))
        .read_all()
        .await?;

    let mut ctx = SESSION.create_execution_ctx();
    for actual in [v1, v2] {
        assert_eq!(actual.encoding_id(), expected.encoding_id());
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_fixed_size_binary_filtered_file_round_trip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let make_chunk = |rows: &[Option<[u8; 3]>]| -> VortexResult<ArrayRef> {
        let bytes = FixedSizeBinaryArray::from_option_iter(rows.iter().copied(), 3).into_array();
        let nested = StructArray::from_fields(&[("key", bytes)])?;
        Ok(StructArray::from_fields(&[("nested", nested.into_array())])?.into_array())
    };
    let below_filter = [
        None,                     // A leading null.
        Some([0x7f, 0xff, 0xff]), // The greatest value with the first byte below 0x80.
        None,                     // A null between valid values.
        Some([0x7f, 0xff, 0xfe]), // An out-of-order value.
    ];
    let just_above_boundary = Some([0x80, 0x00, 0x01]);
    let higher_first_byte = Some([0xff, 0x00, 0x00]);
    let above_filter = [
        just_above_boundary, // The last byte decides the comparison.
        None,                // A null between matches.
        higher_first_byte,   // The first byte decides the comparison.
        None,                // A trailing null.
    ];
    let first_chunk = make_chunk(&below_filter)?;
    let dtype = first_chunk.dtype().clone();
    let table =
        ChunkedArray::try_new([first_chunk, make_chunk(&above_filter)?], dtype)?.into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .with_strategy(
            // Keep each chunk in a separate block so the scan can prune the first one.
            crate::WriteStrategyBuilder::from_session(&SESSION)
                .with_row_block_size(below_filter.len())
                .with_data_block_target_bytes(None)
                .build(),
        )
        .write(&mut buf, table.clone().to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(buf)?;
    let full = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(full, table, &mut ctx);

    let key = get_item("key", col("nested"));
    let literal = |bytes: [u8; 3]| {
        lit(Scalar::fixed_size_binary(
            ByteBuffer::copy_from(bytes),
            Nullability::NonNullable,
        ))
    };
    let filter = gt(key.clone(), literal([0x80, 0, 0]));
    assert!(!file.can_prune(&filter)?);
    assert!(file.can_prune(&gt(key, literal([0xff, 0xff, 0xff])))?);

    let selected = file
        .scan()?
        .with_filter(bind_scan_expr(&file, filter))
        .into_array_stream()?
        .read_all()
        .await?;
    let expected = make_chunk(&[just_above_boundary, higher_first_byte])?;
    assert_arrays_eq!(selected, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_integer_widen_file_round_trip() -> VortexResult<()> {
    let values = buffer![-7i8, 0, 42].into_array();
    let array = WidenArray::try_new(values, DType::from(PType::I64))?.into_array();
    let mut file_bytes = ByteBufferMut::empty();

    // Bypass compression so the writer sees the Widen supplied by the caller.
    SESSION
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut file_bytes, array.to_array_stream())
        .await?;

    let actual = SESSION
        .open_options()
        .open_buffer(file_bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;

    assert!(
        actual
            .depth_first_traversal()
            .any(|array| array.is::<Widen>())
    );
    assert_arrays_eq!(
        actual,
        buffer![-7i64, 0, 42].into_array(),
        &mut SESSION.create_execution_ctx()
    );

    Ok(())
}

/// Wide decimals split into multi-part arrays only when the writer allows the v2 format. The
/// default writer allows every registered encoding once editions are disabled; a strategy built
/// from the session keeps the enabled editions' restrictions regardless.
#[rstest]
#[case::default_writer(false, false)]
#[case::custom_layout(true, false)]
#[case::explicit_compressor(true, true)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn decimal_writer_uses_default_or_session_restrictions(
    #[values(false, true)] use_i256: bool,
    #[case] custom_strategy: bool,
    #[case] explicit_compressor: bool,
) -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;

    let array = if use_i256 {
        DecimalArray::new(
            (0..1024u128)
                .map(|i| i256::from_parts(i * 17, 1i128 << 70))
                .collect::<Buffer<i256>>(),
            DecimalDType::new(76, 2),
            Validity::NonNullable,
            &mut session.create_execution_ctx(),
        )
    } else {
        DecimalArray::new(
            (0..1024i128)
                .map(|i| (1i128 << 70) + i * 17)
                .collect::<Buffer<i128>>(),
            DecimalDType::new(38, 2),
            Validity::NonNullable,
            &mut session.create_execution_ctx(),
        )
    }
    .into_array();
    let strategy = crate::strategy::WriteStrategyBuilder::from_session(&session)
        .with_row_block_size(256)
        .with_data_block_target_bytes(None);
    let strategy = if explicit_compressor {
        strategy.with_btrblocks_builder(BtrBlocksCompressorBuilder::from_session(&session))
    } else {
        strategy
    }
    .build();

    for disable_editions in [false, true] {
        let mut options = session.write_options();
        if custom_strategy {
            options = options.with_strategy(Arc::clone(&strategy));
        }
        let options = if disable_editions {
            options.disable_editions()
        } else {
            options
        };
        let mut buffer = ByteBufferMut::empty();
        options
            .write(&mut buffer, array.clone().to_array_stream())
            .await?;
        let actual = session
            .open_options()
            .open_buffer(buffer)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;
        let uses_v2 = actual.depth_first_traversal().any(|array| {
            array
                .as_opt::<DecimalByteParts>()
                .is_some_and(|parts| !parts.lower_parts().is_empty())
        });
        assert_eq!(uses_v2, disable_editions && !custom_strategy);
        assert_arrays_eq!(array, actual, &mut session.create_execution_ctx());
    }
    Ok(())
}

/// Low-cardinality decimal columns of every values width are written as dict layouts and read back
/// unchanged, including their nulls.
#[rstest]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn low_cardinality_decimal_uses_dict_layout(
    #[values(2, 4, 9, 18, 38, 76)] precision: u8,
    #[values(false, true)] nullable: bool,
) -> VortexResult<()> {
    const LEN: usize = 16_384;
    let decimal_dtype = DecimalDType::new(precision, 2);
    let distinct = [12i64, -98, 42, 55];
    let validity = if nullable {
        Validity::from_iter((0..LEN).map(|i| i % 11 != 0))
    } else {
        Validity::NonNullable
    };
    let decimal = match_each_decimal_value_type!(decimal_dtype.canonical_values_type(), |T| {
        let values = (0..LEN)
            .map(|i| {
                <T as BigCast>::from(distinct[(i * 7 + i / 3) % distinct.len()])
                    .vortex_expect("value fits the precision")
            })
            .collect::<Buffer<T>>();
        DecimalArray::new(
            values,
            decimal_dtype,
            validity,
            &mut SESSION.create_execution_ctx(),
        )
    });
    let array = StructArray::from_fields(&[("decimal", decimal.into_array())])?.into_array();

    let mut buffer = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .write(&mut buffer, array.clone().to_array_stream())
        .await?;
    assert!(layout_has_dict(summary.footer().layout().as_ref()));

    let actual = SESSION
        .open_options()
        .open_buffer(buffer)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// A wide decimal with unique values is not dictionary encoded by the dict layout, but its byte
/// parts are still compressed with every scheme. The low-cardinality most significant part is a
/// [`Widen`] over narrow values, and those values can use an integer dictionary.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn rejected_decimal_keeps_nested_int_dict() -> VortexResult<()> {
    let distinct = [3i128, -5, 7, 11];
    let values = (0..16_384usize)
        .map(|i| {
            (distinct[(i * 7 + i / 3) % distinct.len()] << 64) + i128::try_from(i * 31).unwrap()
        })
        .collect::<Buffer<i128>>();
    let decimal = DecimalArray::new(
        values,
        DecimalDType::new(38, 2),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    );
    let array = StructArray::from_fields(&[("decimal", decimal.into_array())])?.into_array();

    let mut buffer = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .disable_editions()
        .write(&mut buffer, array.clone().to_array_stream())
        .await?;
    assert!(!layout_has_dict(summary.footer().layout().as_ref()));

    let actual = SESSION
        .open_options()
        .open_buffer(buffer)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    let has_dict_msp = actual.depth_first_traversal().any(|array| {
        array.as_opt::<DecimalByteParts>().is_some_and(|parts| {
            parts
                .msp()
                .as_opt::<Widen>()
                .is_some_and(|msp| msp.values().is::<Dict>())
        })
    });
    assert!(
        has_dict_msp,
        "expected a Widen msp over dict-encoded values in {}",
        actual.display_tree()
    );
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_round_trip_many_types() {
    let mut ctx = SESSION.create_execution_ctx();
    let strings = VarBinArray::from(vec!["ab", "foo", "bar"]).into_array();

    let numbers = buffer![1u32, 2, 3].into_array();

    let decimal_2 = DecimalArray::new(
        buffer![100i8, 10i8, 2i8],
        DecimalDType::new(2, 1),
        Validity::from_iter([false, true, false]),
        &mut ctx,
    )
    .into_array();

    let decimal_4 = DecimalArray::new(
        buffer![100i16, 10i16, 2i16],
        DecimalDType::new(4, 2),
        Validity::from_iter([false, true, false]),
        &mut ctx,
    )
    .into_array();

    let decimal_9 = DecimalArray::new(
        buffer![100i32, 10i32, 2i32],
        DecimalDType::new(9, 2),
        Validity::from_iter([false, true, false]),
        &mut ctx,
    )
    .into_array();

    let decimal_17 = DecimalArray::new(
        buffer![100i64, 10i64, 20234i64],
        DecimalDType::new(17, 2),
        Validity::from_iter([false, true, false]),
        &mut ctx,
    )
    .into_array();

    let decimal_35 = DecimalArray::new(
        buffer![100i128, 139348340i128, 23943942i128],
        DecimalDType::new(35, 2),
        Validity::from_iter([true, false, false]),
        &mut ctx,
    )
    .into_array();

    let st = StructArray::from_fields(&[
        ("strings", strings),
        ("numbers", numbers),
        ("decimal_2", decimal_2),
        ("decimal_4", decimal_4),
        ("decimal_9", decimal_9),
        ("decimal_17", decimal_17),
        ("decimal_35", decimal_35),
    ])
    .unwrap();
    let dtype = st.dtype().clone();
    let mut buf = ByteBufferMut::empty();

    SESSION
        .write_options()
        .write(&mut buf, st.clone().into_array().to_array_stream())
        .await
        .unwrap();

    let chunks: Vec<_> = SESSION
        .open_options()
        .open_buffer(buf)
        .unwrap()
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let read = ChunkedArray::try_new(chunks, dtype).unwrap();

    assert_arrays_eq!(read, st, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_read_chunked_lists() {
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
    ])
    .into_array();

    let numbers = ChunkedArray::from_iter([
        buffer![1u32, 2, 3, 4].into_array(),
        buffer![5u32, 6, 7, 8].into_array(),
    ])
    .into_array();

    let lists = ChunkedArray::from_iter([
        ListArray::from_iter_slow::<i32, _>(
            vec![vec![11, 12], vec![21, 22], vec![31, 32], vec![41, 42]],
            Arc::new(I32.into()),
        )
        .unwrap()
        .into_array(),
        ListArray::from_iter_slow::<i64, _>(
            vec![vec![51, 52], vec![61, 62], vec![71, 72], vec![81, 82]],
            Arc::new(I32.into()),
        )
        .unwrap()
        .into_array(),
    ])
    .into_array();

    let st =
        StructArray::from_fields(&[("strings", strings), ("numbers", numbers), ("lists", lists)])
            .unwrap();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.clone().into_array().to_array_stream())
        .await
        .unwrap();

    let result = SESSION
        .open_options()
        .open_buffer(buf)
        .unwrap()
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();
    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_read_projection() {
    let mut ctx = SESSION.create_execution_ctx();
    let strings_expected = ["ab", "foo", "bar", "baz", "ab", "foo", "bar", "baz"];
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(strings_expected[..4].to_vec()).into_array(),
        VarBinArray::from(strings_expected[4..].to_vec()).into_array(),
    ])
    .into_array();
    let strings_dtype = strings.dtype().clone();

    let numbers_expected = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let numbers = ChunkedArray::from_iter([
        Buffer::copy_from(&numbers_expected[..4]).into_array(),
        Buffer::copy_from(&numbers_expected[4..]).into_array(),
    ])
    .into_array();
    let numbers_dtype = numbers.dtype().clone();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)]).unwrap();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();
    let array = file
        .scan()
        .unwrap()
        .with_projection(bind_scan_expr(&file, select(["strings"], root())))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();

    assert_eq!(
        array.dtype(),
        &DType::Struct(
            StructFields::new(["strings"].into(), vec![strings_dtype]),
            Nullability::NonNullable,
        )
    );

    let actual = array
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(0)
        .clone();
    let expected = VarBinArray::from(strings_expected.to_vec()).into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);

    let array = file
        .scan()
        .unwrap()
        .with_projection(bind_scan_expr(&file, select(["numbers"], root())))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();

    assert_eq!(
        array.dtype(),
        &DType::Struct(
            StructFields::new(["numbers"].into(), vec![numbers_dtype]),
            Nullability::NonNullable,
        )
    );

    let actual = array
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(0)
        .clone();
    let expected = Buffer::copy_from(numbers_expected).into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn unequal_batches() {
    let mut ctx = SESSION.create_execution_ctx();
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "bob"]).into_array(),
        VarBinArray::from(vec!["baz", "ab", "foo", "bar", "baz", "alice"]).into_array(),
    ])
    .into_array();

    let numbers = ChunkedArray::from_iter([
        buffer![1u32, 2, 3, 4, 5].into_array(),
        buffer![6u32, 7, 8, 9, 10].into_array(),
    ])
    .into_array();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)]).unwrap();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.clone().into_array().to_array_stream())
        .await
        .unwrap();

    let stream = SESSION
        .open_options()
        .open_buffer(buf)
        .unwrap()
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap();
    pin_mut!(stream);

    let mut chunks = Vec::new();

    while let Some(array) = stream.next().await {
        let array = array.unwrap();
        chunks.push(array.clone());

        let numbers = array
            .execute::<StructArray>(&mut ctx)
            .unwrap()
            .unmasked_field_by_name("numbers")
            .unwrap()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        assert_eq!(numbers.ptype(), PType::U32);
    }
    let result = ChunkedArray::try_new(chunks, st.dtype().clone()).unwrap();
    assert_arrays_eq!(result, st, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn write_chunked() {
    let strings = VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array();
    let string_dtype = strings.dtype().clone();
    let strings_chunked = ChunkedArray::try_new(iter::repeat_n(strings, 4), string_dtype)
        .unwrap()
        .into_array();
    let numbers = buffer![1u32, 2, 3, 4].into_array();
    let numbers_dtype = numbers.dtype().clone();
    let numbers_chunked = ChunkedArray::try_new(iter::repeat_n(numbers, 4), numbers_dtype)
        .unwrap()
        .into_array();
    let st = StructArray::try_new(
        ["strings", "numbers"].into(),
        vec![strings_chunked, numbers_chunked],
        16,
        Validity::NonNullable,
    )
    .unwrap()
    .into_array();
    let st_dtype = st.dtype().clone();

    let chunked_st = ChunkedArray::try_new(iter::repeat_n(st, 3), st_dtype)
        .unwrap()
        .into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, chunked_st.to_array_stream())
        .await
        .unwrap();

    let stream = SESSION
        .open_options()
        .open_buffer(buf)
        .unwrap()
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap();
    pin_mut!(stream);

    let mut chunks = Vec::new();
    while let Some(array) = stream.next().await {
        chunks.push(array.unwrap());
    }
    let result = ChunkedArray::try_new(chunks, chunked_st.dtype().clone()).unwrap();
    assert_arrays_eq!(result, chunked_st, &mut SESSION.create_execution_ctx());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_empty_varbin_array_roundtrip() {
    let empty = VarBinArray::from(Vec::<&str>::new()).into_array();

    let st = StructArray::from_fields(&[("a", empty)]).unwrap();
    let dtype = st.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let result = file
        .scan()
        .unwrap()
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();

    assert_eq!(result.len(), 0);
    assert_eq!(result.dtype(), &dtype);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn issue_5385_filter_casted_column() {
    let array = StructArray::try_from_iter([("x", buffer![1u8, 2, 3, 4, 5])])
        .unwrap()
        .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();
    let result = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            eq(
                cast(
                    get_item("x", root()),
                    DType::Primitive(PType::U16, Nullability::NonNullable),
                ),
                lit(1u16),
            ),
        ))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();

    assert_arrays_eq!(
        result,
        StructArray::try_from_iter([("x", buffer![1u8])]).unwrap(),
        &mut SESSION.create_execution_ctx()
    );
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn filter_string() {
    let mut ctx = SESSION.create_execution_ctx();
    let names_orig = VarBinArray::from_iter(
        vec![Some("Joseph"), None, Some("Angela"), Some("Mikhail"), None],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let ages_orig =
        PrimitiveArray::from_option_iter([Some(25), Some(31), None, Some(57), None]).into_array();
    let st = StructArray::try_new(
        ["name", "age"].into(),
        vec![names_orig, ages_orig],
        5,
        Validity::NonNullable,
    )
    .unwrap()
    .into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();
    let result: Vec<_> = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            eq(get_item("name", root()), lit("Joseph")),
        ))
        .into_array_stream()
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(result.len(), 1);
    let names_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(0)
        .clone();
    let names_expected =
        VarBinArray::from_iter(vec![Some("Joseph")], DType::Utf8(Nullability::Nullable))
            .into_array();
    assert_arrays_eq!(names_actual, names_expected, &mut ctx);

    let ages_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(1)
        .clone();
    let ages_expected = PrimitiveArray::from_option_iter([Some(25i32)]).into_array();
    assert_arrays_eq!(ages_actual, ages_expected, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn filter_or() {
    let mut ctx = SESSION.create_execution_ctx();
    let names = VarBinArray::from_iter(
        vec![Some("Joseph"), None, Some("Angela"), Some("Mikhail"), None],
        DType::Utf8(Nullability::Nullable),
    );
    let ages = PrimitiveArray::from_option_iter([Some(25), Some(31), None, Some(57), None]);
    let st = StructArray::try_new(
        ["name", "age"].into(),
        vec![names.into_array(), ages.into_array()],
        5,
        Validity::NonNullable,
    )
    .unwrap()
    .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();
    let result: Vec<_> = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            or(
                eq(get_item("name", root()), lit("Angela")),
                and(
                    gt_eq(get_item("age", root()), lit(20)),
                    lt_eq(get_item("age", root()), lit(30)),
                ),
            ),
        ))
        .into_array_stream()
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(result.len(), 1);
    let names_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(0)
        .clone();
    let names_expected = VarBinArray::from_iter(
        vec![Some("Joseph"), Some("Angela")],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    assert_arrays_eq!(names_actual, names_expected, &mut ctx);

    let ages_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(1)
        .clone();
    let ages_expected = PrimitiveArray::from_option_iter([Some(25i32), None]).into_array();
    assert_arrays_eq!(ages_actual, ages_expected, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn filter_and() {
    let mut ctx = SESSION.create_execution_ctx();
    let names = VarBinArray::from_iter(
        vec![Some("Joseph"), None, Some("Angela"), Some("Mikhail"), None],
        DType::Utf8(Nullability::Nullable),
    );
    let ages = PrimitiveArray::from_option_iter([Some(25), Some(31), None, Some(57), None]);
    let st = StructArray::try_new(
        ["name", "age"].into(),
        vec![names.into_array(), ages.into_array()],
        5,
        Validity::NonNullable,
    )
    .unwrap()
    .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();
    let result: Vec<_> = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            and(
                gt(get_item("age", root()), lit(21)),
                lt_eq(get_item("age", root()), lit(33)),
            ),
        ))
        .into_array_stream()
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(result.len(), 1);
    let names_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(0)
        .clone();
    let names_expected = VarBinArray::from_iter(
        vec![Some("Joseph"), None],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    assert_arrays_eq!(names_actual, names_expected, &mut ctx);

    let ages_actual = result[0]
        .clone()
        .execute::<StructArray>(&mut ctx)
        .unwrap()
        .unmasked_field(1)
        .clone();
    let ages_expected = PrimitiveArray::from_option_iter([Some(25i32), Some(31i32)]).into_array();
    assert_arrays_eq!(ages_actual, ages_expected, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_with_indices_simple() {
    let mut ctx = SESSION.create_execution_ctx();
    let expected_numbers_split: Vec<Buffer<i16>> = (0..5).map(|_| (0_i16..100).collect()).collect();
    let expected_array = StructArray::from_fields(&[(
        "numbers",
        ChunkedArray::from_iter(
            expected_numbers_split
                .iter()
                .cloned()
                .map(IntoArray::into_array),
        )
        .into_array(),
    )])
    .unwrap();
    let expected_numbers: Vec<i16> = expected_numbers_split.into_iter().flatten().collect();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, expected_array.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    // test no indices
    let actual_kept_array = file
        .scan()
        .unwrap()
        .with_row_indices(strict_sorted(Buffer::<u64>::empty()))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    assert_eq!(actual_kept_array.len(), 0);

    // test a few indices
    let kept_indices = [0_u64, 3, 99, 100, 101, 399, 400, 401, 499];

    let actual_kept_array = file
        .scan()
        .unwrap()
        .with_row_indices(strict_sorted(Buffer::from_iter(kept_indices)))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();
    let actual_kept_numbers_array = actual_kept_array.unmasked_field(0);

    let expected_kept_numbers: Vec<i16> = kept_indices
        .iter()
        .map(|&x| expected_numbers[x as usize])
        .collect();
    let expected_array = Buffer::copy_from(&expected_kept_numbers).into_array();
    assert_arrays_eq!(actual_kept_numbers_array, expected_array, &mut ctx);

    // test all indices
    let actual_array = file
        .scan()
        .unwrap()
        .with_row_indices(strict_sorted((0u64..500).collect::<Buffer<_>>()))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();
    let actual_numbers_array = actual_array.unmasked_field(0).clone();
    let expected_array = Buffer::copy_from(&expected_numbers).into_array();
    assert_arrays_eq!(actual_numbers_array, expected_array, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_with_indices_on_two_columns() {
    let mut ctx = SESSION.create_execution_ctx();
    let strings_expected = ["ab", "foo", "bar", "baz", "ab", "foo", "bar", "baz"];
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(strings_expected[..4].to_vec()).into_array(),
        VarBinArray::from(strings_expected[4..].to_vec()).into_array(),
    ])
    .into_array();

    let numbers_expected = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let numbers = ChunkedArray::from_iter([
        Buffer::copy_from(&numbers_expected[..4]).into_array(),
        Buffer::copy_from(&numbers_expected[4..]).into_array(),
    ])
    .into_array();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)]).unwrap();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let kept_indices = [0_u64, 3, 7];
    let array = file
        .scan()
        .unwrap()
        .with_row_indices(strict_sorted(Buffer::from_iter(kept_indices)))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    let strings_actual = array.unmasked_field(0).clone();
    let strings_expected_vec: Vec<&str> = kept_indices
        .iter()
        .map(|&x| strings_expected[x as usize])
        .collect();
    let strings_expected_array = VarBinArray::from(strings_expected_vec).into_array();
    assert_arrays_eq!(strings_actual, strings_expected_array, &mut ctx);

    let numbers_actual = array.unmasked_field(1).clone();
    let numbers_expected_vec: Vec<u32> = kept_indices
        .iter()
        .map(|&x| numbers_expected[x as usize])
        .collect();
    let numbers_expected_array = Buffer::copy_from(&numbers_expected_vec).into_array();
    assert_arrays_eq!(numbers_actual, numbers_expected_array, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_with_indices_and_with_row_filter_simple() {
    let mut ctx = SESSION.create_execution_ctx();
    let expected_numbers_split: Vec<Buffer<i16>> = (0..5).map(|_| (0_i16..100).collect()).collect();
    let expected_array = StructArray::from_fields(&[(
        "numbers",
        ChunkedArray::from_iter(
            expected_numbers_split
                .iter()
                .cloned()
                .map(IntoArray::into_array),
        )
        .into_array(),
    )])
    .unwrap();
    let expected_numbers: Vec<i16> = expected_numbers_split.into_iter().flatten().collect();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, expected_array.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let actual_kept_array = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            gt(get_item("numbers", root()), lit(50_i16)),
        ))
        .with_row_indices(strict_sorted(Buffer::empty()))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    assert_eq!(actual_kept_array.len(), 0);

    // test a few indices
    let kept_indices = [0u64, 3, 99, 100, 101, 399, 400, 401, 499];

    let actual_kept_array = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            gt(get_item("numbers", root()), lit(50_i16)),
        ))
        .with_row_indices(strict_sorted(Buffer::from_iter(kept_indices)))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    let actual_kept_numbers_array = actual_kept_array.unmasked_field(0);

    let expected_kept_numbers: Buffer<i16> = kept_indices
        .iter()
        .map(|&x| expected_numbers[x as usize])
        .filter(|&x| x > 50)
        .collect();
    let expected_array = expected_kept_numbers.into_array();
    assert_arrays_eq!(actual_kept_numbers_array, expected_array, &mut ctx);

    // test all indices
    let actual_array = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            gt(get_item("numbers", root()), lit(50_i16)),
        ))
        .with_row_indices(strict_sorted((0..500).collect::<Buffer<_>>()))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    let actual_numbers_array = actual_array.unmasked_field(0).clone();
    let expected_filtered: Buffer<i16> = expected_numbers
        .iter()
        .filter(|&&x| x > 50)
        .cloned()
        .collect();
    let expected_numbers_array = expected_filtered.into_array();
    assert_arrays_eq!(actual_numbers_array, expected_numbers_array, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn filter_string_chunked() {
    let mut ctx = SESSION.create_execution_ctx();
    let name_chunk1 =
        VarBinViewArray::from_iter_nullable_str([Some("Joseph"), Some("James"), Some("Angela")])
            .into_array();
    let age_chunk1 = PrimitiveArray::from_option_iter([Some(25_i32), Some(31), None]).into_array();
    let name_chunk2 = VarBinViewArray::from_iter_nullable_str([
        Some("Pharrell".to_owned()),
        Some("Khalil".to_owned()),
        Some("Mikhail".to_owned()),
        None,
    ])
    .into_array();
    let age_chunk2 =
        PrimitiveArray::from_option_iter([Some(57_i32), Some(18), None, Some(32)]).into_array();

    let chunk1 = StructArray::from_fields(&[("name", name_chunk1), ("age", age_chunk1)])
        .unwrap()
        .into_array();
    let chunk2 = StructArray::from_fields(&[("name", name_chunk2), ("age", age_chunk2)])
        .unwrap()
        .into_array();
    let dtype = chunk1.dtype().clone();

    let array = ChunkedArray::try_new(vec![chunk1, chunk2], dtype)
        .unwrap()
        .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let actual_array = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            eq(get_item("name", root()), lit("Joseph")),
        ))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    assert_eq!(actual_array.len(), 1);
    let names_actual = actual_array.unmasked_field(0).clone();
    let names_expected =
        VarBinArray::from_iter(vec![Some("Joseph")], DType::Utf8(Nullability::Nullable))
            .into_array();
    assert_arrays_eq!(names_actual, names_expected, &mut ctx);

    let ages_actual = actual_array.unmasked_field(1).clone();
    let ages_expected = PrimitiveArray::from_option_iter([Some(25i32)]).into_array();
    assert_arrays_eq!(ages_actual, ages_expected, &mut ctx);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_pruning_with_or() {
    let mut ctx = SESSION.create_execution_ctx();
    let letter_chunk1 = VarBinViewArray::from_iter_nullable_str([
        Some("A".to_owned()),
        Some("B".to_owned()),
        Some("D".to_owned()),
    ])
    .into_array();
    let number_chunk1 =
        PrimitiveArray::from_option_iter([Some(25_i32), Some(31), None]).into_array();
    let letter_chunk2 = VarBinViewArray::from_iter_nullable_str([
        Some("G".to_owned()),
        Some("I".to_owned()),
        Some("J".to_owned()),
        None,
    ])
    .into_array();
    let number_chunk2 =
        PrimitiveArray::from_option_iter([Some(4_i32), Some(18), None, Some(21)]).into_array();
    let letter_chunk3 = VarBinViewArray::from_iter_nullable_str([
        Some("L".to_owned()),
        None,
        Some("O".to_owned()),
        Some("P".to_owned()),
    ])
    .into_array();
    let number_chunk3 =
        PrimitiveArray::from_option_iter([Some(10_i32), Some(15), None, Some(22)]).into_array();
    let letter_chunk4 = VarBinViewArray::from_iter_nullable_str([
        Some("X".to_owned()),
        Some("Y".to_owned()),
        Some("Z".to_owned()),
    ])
    .into_array();
    let number_chunk4 =
        PrimitiveArray::from_option_iter([Some(66_i32), Some(77), Some(88)]).into_array();

    let chunk1 = StructArray::from_fields(&[("letter", letter_chunk1), ("number", number_chunk1)])
        .unwrap()
        .into_array();
    let chunk2 = StructArray::from_fields(&[("letter", letter_chunk2), ("number", number_chunk2)])
        .unwrap()
        .into_array();
    let chunk3 = StructArray::from_fields(&[("letter", letter_chunk3), ("number", number_chunk3)])
        .unwrap()
        .into_array();
    let chunk4 = StructArray::from_fields(&[("letter", letter_chunk4), ("number", number_chunk4)])
        .unwrap()
        .into_array();
    let dtype = chunk1.dtype().clone();

    let array = ChunkedArray::try_new(vec![chunk1, chunk2, chunk3, chunk4], dtype)
        .unwrap()
        .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let actual_array = file
        .scan()
        .unwrap()
        .with_filter(bind_scan_expr(
            &file,
            or(
                lt_eq(get_item("letter", root()), lit("J")),
                lt(get_item("number", root()), lit(25)),
            ),
        ))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap()
        .execute::<StructArray>(&mut ctx)
        .unwrap();

    assert_eq!(actual_array.len(), 10);
    let letters_actual = actual_array.unmasked_field(0).clone();
    let letters_expected = VarBinViewArray::from_iter_nullable_str([
        Some("A".to_owned()),
        Some("B".to_owned()),
        Some("D".to_owned()),
        Some("G".to_owned()),
        Some("I".to_owned()),
        Some("J".to_owned()),
        None,
        Some("L".to_owned()),
        None,
        Some("P".to_owned()),
    ])
    .into_array();
    assert_arrays_eq!(letters_actual, letters_expected, &mut ctx);

    let numbers_actual = actual_array.unmasked_field(1).clone();
    let numbers_expected = PrimitiveArray::from_option_iter([
        Some(25_i32),
        Some(31),
        None,
        Some(4),
        Some(18),
        None,
        Some(21),
        Some(10),
        Some(15),
        Some(22),
    ])
    .into_array();
    assert_arrays_eq!(numbers_actual, numbers_expected, &mut ctx);
}

#[tokio::test]
async fn test_repeated_projection() {
    let mut ctx = SESSION.create_execution_ctx();
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
    ])
    .into_array();

    let single_column_array = StructArray::from_fields(&[("strings", strings.clone())])
        .unwrap()
        .into_array();

    let expected = StructArray::from_fields(&[("strings", strings.clone()), ("strings", strings)])
        .unwrap()
        .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, single_column_array.into_array().to_array_stream())
        .await
        .unwrap();

    let file = SESSION.open_options().open_buffer(buf).unwrap();

    let actual = file
        .scan()
        .unwrap()
        .with_projection(bind_scan_expr(
            &file,
            select(["strings", "strings"], root()),
        ))
        .into_array_stream()
        .unwrap()
        .read_all()
        .await
        .unwrap();

    assert_arrays_eq!(actual, expected, &mut ctx);
}

async fn chunked_file() -> VortexResult<VortexFile> {
    let array = ChunkedArray::from_iter([
        buffer![0, 1, 2].into_array(),
        buffer![3, 4, 5].into_array(),
        buffer![6, 7, 8].into_array(),
    ])
    .into_array();

    let mut writer = vec![];
    SESSION
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    let buffer: Bytes = writer.into();
    SESSION.open_options().open_buffer(buffer)
}

#[tokio::test]
async fn basic_file_roundtrip() -> VortexResult<()> {
    let vxf = chunked_file().await?;
    let result = vxf.scan()?.into_array_stream()?.read_all().await?;

    let expected = buffer![0i32, 1, 2, 3, 4, 5, 6, 7, 8].into_array();
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn file_excluding_dtype() -> VortexResult<()> {
    let array = ChunkedArray::from_iter([
        buffer![0, 1, 2].into_array(),
        buffer![3, 4, 5].into_array(),
        buffer![6, 7, 8].into_array(),
    ])
    .into_array();
    let dtype = array.dtype().clone();

    let mut writer = vec![];
    SESSION
        .write_options()
        .exclude_dtype()
        .write(&mut writer, array.to_array_stream())
        .await?;
    let buffer: Bytes = writer.into();

    // Fail to open without DType.
    let vxf = SESSION.open_options().open_buffer(buffer.clone());
    assert!(vxf.is_err(), "Opening without DType should fail");

    let vxf = SESSION
        .open_options()
        .with_dtype(dtype.clone())
        .open_buffer(buffer)?;
    assert_eq!(vxf.dtype(), &dtype);
    assert_eq!(vxf.row_count(), 9);

    Ok(())
}

#[tokio::test]
async fn open_with_unknown_field_dtype_tag_fails() -> VortexResult<()> {
    use vortex_array::dtype::flatbuffers as dtype_fb;

    let array = StructArray::try_new(
        [""].into(),
        vec![BoolArray::from_iter(Vec::<bool>::new()).into_array()],
        0,
        Validity::NonNullable,
    )?
    .into_array();
    let mut writer = vec![];
    SESSION
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;

    let dtype_bytes = array.dtype().write_flatbuffer_bytes()?;
    let dtype_bytes: &[u8] = dtype_bytes.as_ref();
    let segment = writer
        .windows(dtype_bytes.len())
        .position(|window| window == dtype_bytes)
        .expect("the dtype segment is written verbatim");
    let field = flatbuffers::root::<dtype_fb::DType>(dtype_bytes)?
        .type__as_struct_()
        .and_then(|struct_| struct_.dtypes())
        .expect("a struct dtype")
        .get(0);
    let tag =
        field._tab.loc() + usize::from(field._tab.vtable().get(dtype_fb::DType::VT_TYPE_TYPE));
    assert_eq!(dtype_bytes[tag], dtype_fb::Type::Bool.0);

    writer[segment + tag] = 200;
    let err = SESSION
        .open_options()
        .open_buffer(Bytes::from(writer))
        .err()
        .expect("a corrupt field dtype must fail to open, not panic on scan");
    assert!(err.to_string().contains("Unknown DType variant"), "{err}");

    Ok(())
}

#[tokio::test]
async fn file_take() -> VortexResult<()> {
    let vxf = chunked_file().await?;
    let result = vxf
        .scan()?
        .with_row_indices(StrictSortedBuffer::try_new(buffer![0, 1, 8])?)
        .into_array_stream()?
        .read_all()
        .await?;

    let expected = buffer![0i32, 1, 8].into_array();
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

    Ok(())
}

/// A filtered scan over a field of a nullable struct returns the rows of the logical column. The
/// field stores values under the struct's null rows that would match each predicate, and its zone
/// maps leave them out, so no zone is kept or pruned because of a hidden value.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn scan_filters_nullable_struct_field_by_logical_values() -> VortexResult<()> {
    const ROWS: i32 = 20_000;
    // `s` is null in the last 5,000 rows except the very last, so `s.a > 15_000` matches one row
    // and `is_null(s.a)` matches 4,999.
    let values = PrimitiveArray::from_iter(0..ROWS).into_array();
    let s_validity = Validity::from_iter((0..ROWS).map(|i| i < 15_000 || i == ROWS - 1));
    let s = StructArray::try_new(["a"].into(), vec![values], ROWS as usize, s_validity)?;
    let array = StructArray::from_fields(&[("s", s.into_array())])?.into_array();

    let s_a = get_item("a", get_item("s", root()));
    let count = |filter: Expression| {
        let array = array.clone();
        async move {
            let result = round_trip(&array, |scan| {
                Ok(scan.with_filter(filter.bind(array.dtype())?.optimize_recursive()?))
            })
            .await?;
            VortexResult::Ok(result.len())
        }
    };
    assert_eq!(count(gt(s_a.clone(), lit(15_000i32))).await?, 1);
    assert_eq!(count(is_null(s_a)).await?, 4_999);
    Ok(())
}

/// The fields of a nullable top-level struct are null wherever the struct is null, so `age`'s 99
/// under the struct's last null row is left out of its statistics and counted as null.
#[tokio::test]
async fn write_nullable_top_level_struct() -> VortexResult<()> {
    let ages = PrimitiveArray::from_option_iter([Some(25), Some(31), None, Some(57), Some(99)]);
    let row_validity = BoolArray::from_iter([true, true, false, true, false]).into_array();

    let array = StructArray::try_new(
        ["age"].into(),
        vec![ages.into_array()],
        5,
        Validity::Array(row_validity),
    )?
    .into_array();

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .include_nested_statistics()
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut buf, array.to_array_stream())
        .await?;

    let stats = summary
        .footer()
        .statistics()
        .expect("file statistics should be present");
    let (root_stats, _) = stats
        .get_by_path(&FieldPath::root())
        .expect("root struct should have its own null-count stats entry");
    assert_eq!(
        stat_value(root_stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(2u64))
    );
    let (age, _) = stats.get_by_path(&field_path!(age)).expect("age entry");
    assert_logical_age_stats(age);

    let file = SESSION.open_options().open_buffer(ByteBuffer::from(buf))?;
    let stats = file
        .file_stats()
        .expect("file statistics should be present");
    let (age, _) = stats.get_by_path(&field_path!(age)).expect("age entry");
    assert_logical_age_stats(age);

    Ok(())
}

/// `age` is `[25, 31, null, 57, null]` once the struct's null rows are null.
fn assert_logical_age_stats(age: &AggregateStats) {
    assert_eq!(
        stat_value(age, Stat::NullCount),
        Precision::exact(ScalarValue::from(2u64))
    );
    assert_eq!(
        stat_value(age, Stat::Min),
        Precision::exact(ScalarValue::from(25i32))
    );
    assert_eq!(
        stat_value(age, Stat::Max),
        Precision::exact(ScalarValue::from(57i32))
    );
}

#[tokio::test]
async fn exclude_legacy_statistics_empties_legacy_but_keeps_nested() -> VortexResult<()> {
    let inner = StructArray::try_new(
        ["b"].into(),
        vec![PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array()],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    let c = PrimitiveArray::from_iter([4i32, 5, 6]).into_array();
    let array = StructArray::try_new(["a", "c"].into(), vec![inner, c], 3, Validity::NonNullable)?
        .into_array();

    let mut buf_with_legacy = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut buf_with_legacy, array.to_array_stream())
        .await?;

    let mut buf_without_legacy = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .include_nested_statistics()
        .with_file_statistics(pruning_aggregate_fns())
        .exclude_legacy_statistics()
        .write(&mut buf_without_legacy, array.to_array_stream())
        .await?;

    assert!(
        buf_without_legacy.len() < buf_with_legacy.len(),
        "excluding legacy statistics should shrink the footer"
    );

    // Nested stats should still be fully populated and resolvable by path.
    let stats = summary
        .footer()
        .statistics()
        .expect("file statistics should be present");
    let (b_stats, _) = stats
        .get_by_path(&field_path!(a.b))
        .expect("nested field stats should still resolve by path");
    assert_eq!(
        stat_value(b_stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(1u64))
    );

    // Readers that predate nested stats reject a file whose `field_stats` doesn't have one entry
    // per top-level field, so the excluded legacy stats are still written, empty.
    let bytes = stats.write_flatbuffer_bytes()?;
    let fb =
        flatbuffers::root::<fb::FileStatistics>(bytes.as_ref()).vortex_expect("valid flatbuffer");
    let field_stats = fb.field_stats().vortex_expect("field_stats is written");
    assert_eq!(field_stats.len(), 2);
    assert!(
        field_stats
            .iter()
            .all(|stats| stats.min().is_none() && stats.null_count().is_none())
    );

    Ok(())
}

/// Both the nested and the legacy file statistics record the uncompressed size only when the
/// enabled editions include it, or when editions are disabled.
#[rstest]
#[case::core(false, false, false)]
#[case::preview(true, false, true)]
#[case::editions_disabled(false, true, true)]
#[tokio::test]
async fn uncompressed_size_follows_editions(
    #[case] preview: bool,
    #[case] disable_editions: bool,
    #[case] recorded: bool,
) -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;
    if preview {
        session.enable_edition(PREVIEW)?;
    }

    let c = PrimitiveArray::from_iter([4i32, 5, 6]).into_array();
    let array = StructArray::try_new(["c"].into(), vec![c], 3, Validity::NonNullable)?.into_array();
    let options = session.write_options().include_nested_statistics();
    let options = if disable_editions {
        options.disable_editions()
    } else {
        options
    };
    let mut buf = ByteBufferMut::empty();
    let summary = options.write(&mut buf, array.to_array_stream()).await?;

    let three_i32 = recorded.then_some(12u64);
    let stats = summary
        .footer()
        .statistics()
        .expect("file statistics should be present");
    let (c_stats, _) = stats.get_by_path(&field_path!(c)).expect("c entry");
    assert_eq!(
        stat_value(c_stats, Stat::UncompressedSizeInBytes),
        three_i32.map_or(Precision::Absent, |size| Precision::exact(
            ScalarValue::from(size)
        ))
    );

    let bytes = stats.write_flatbuffer_bytes()?;
    let fb =
        flatbuffers::root::<fb::FileStatistics>(bytes.as_ref()).vortex_expect("valid flatbuffer");
    let field_stats = fb.field_stats().vortex_expect("field_stats is written");
    assert_eq!(field_stats.get(0).uncompressed_size_in_bytes(), three_i32);

    Ok(())
}

#[tokio::test]
async fn nested_statistics_are_excluded_by_default() -> VortexResult<()> {
    let inner = StructArray::try_new(
        ["b"].into(),
        vec![PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array()],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    let c = PrimitiveArray::from_iter([4i32, 5, 6]).into_array();
    let array = StructArray::try_new(["a", "c"].into(), vec![inner, c], 3, Validity::NonNullable)?
        .into_array();

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut buf, array.to_array_stream())
        .await?;

    let stats = summary
        .footer()
        .statistics()
        .expect("file statistics should be present");
    let bytes = stats.write_flatbuffer_bytes()?;
    let fb =
        flatbuffers::root::<fb::FileStatistics>(bytes.as_ref()).vortex_expect("valid flatbuffer");
    assert!(fb.entry_sets().is_none());
    assert!(fb.partials().is_none());
    assert_eq!(
        fb.field_stats()
            .vortex_expect("field_stats is written")
            .len(),
        2
    );

    // Readers fall back to the legacy layout: top-level fields only.
    let file = SESSION.open_options().open_buffer(ByteBuffer::from(buf))?;
    let stats = file
        .file_stats()
        .expect("file statistics should be present");
    assert!(stats.get_by_path(&field_path!(a.b)).is_none());
    let (a_stats, _) = stats.get_by_path(&field_path!(a)).expect("a entry");
    assert_eq!(
        stat_value(a_stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(0u64))
    );
    let (c_stats, _) = stats.get_by_path(&field_path!(c)).expect("c entry");
    assert_eq!(
        stat_value(c_stats, Stat::Min),
        Precision::exact(ScalarValue::from(4i32))
    );

    Ok(())
}

#[tokio::test]
async fn exclude_legacy_statistics_without_nested_omits_statistics() -> VortexResult<()> {
    let array = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .exclude_legacy_statistics()
        .write(&mut buf, array.to_array_stream())
        .await?;
    assert!(summary.footer().statistics().is_none());
    Ok(())
}

async fn round_trip(
    array: &ArrayRef,
    f: impl FnOnce(ScanBuilder<ArrayRef>) -> VortexResult<ScanBuilder<ArrayRef>>,
) -> VortexResult<ArrayRef> {
    let mut writer = vec![];
    SESSION
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    let buffer: Bytes = writer.into();

    let vxf = SESSION
        .open_options()
        .with_dtype(array.dtype().clone())
        .open_buffer(buffer)?;

    assert_eq!(vxf.dtype(), array.dtype());
    assert_eq!(vxf.row_count(), array.len() as u64);

    f(vxf.scan()?)?.into_array_stream()?.read_all().await
}

#[tokio::test]
async fn write_nullable_nested_struct() -> VortexResult<()> {
    let nested_dtype = DType::struct_(
        [(
            "nested_field",
            DType::Primitive(PType::F16, Nullability::Nullable),
        )],
        Nullability::Nullable,
    );

    let struct_ = ConstantArray::new(Scalar::null(nested_dtype.clone()), 3).into_array();

    let array = StructArray::try_new(
        ["struct"].into(),
        vec![struct_.into_array()],
        3,
        Validity::NonNullable,
    )?
    .into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let result = round_trip(&array, Ok)
        .await?
        .execute::<StructArray>(&mut ctx)?;

    assert_eq!(result.len(), 3);
    assert_eq!(result.struct_fields().nfields(), 1);
    assert!(result.all_valid(&mut ctx)?);

    let nested_struct = result
        .unmasked_field_by_name("struct")?
        .clone()
        .execute::<StructArray>(&mut ctx)?;
    assert_eq!(nested_struct.dtype(), &nested_dtype);
    assert_eq!(nested_struct.len(), 3);
    assert!(nested_struct.all_invalid(&mut ctx)?);

    Ok(())
}

#[tokio::test]
async fn scan_empty_fields() -> VortexResult<()> {
    let array = (0..10000).collect::<PrimitiveArray>();
    let projection = Pack
        .new_expr(
            PackOptions {
                names: Default::default(),
                nullability: Nullability::Nullable,
            },
            [],
        )
        .bind(array.dtype())?
        .optimize_recursive()?;

    let result = round_trip(&array.clone().into_array(), |scan| {
        Ok(scan.with_projection(projection))
    })
    .await?;

    let expected =
        StructArray::try_new(Default::default(), vec![], array.len(), Validity::AllValid)?;
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn test_into_tokio_array_stream() -> VortexResult<()> {
    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
    ])
    .into_array();

    let numbers = ChunkedArray::from_iter([
        buffer![1u32, 2, 3, 4].into_array(),
        buffer![5u32, 6, 7, 8].into_array(),
    ])
    .into_array();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.clone().into_array().to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(buf)?;
    let stream = file.scan().unwrap().into_array_stream()?;
    let array = stream.read_all().await?;

    assert_arrays_eq!(array, st, &mut SESSION.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn test_array_stream_no_double_dict_encode() -> VortexResult<()> {
    let num_vals = 2048;
    // Alternating and far apart, so neither runs nor bit widths pack them tighter than a
    // dictionary.
    let array =
        PrimitiveArray::from_iter((0..num_vals).map(|i| [1_000_000_000i64, 2_000_000_000][i % 2]))
            .into_array();
    let mut buf = Vec::new();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let read_array = file.scan()?.into_array_stream()?.read_all().await?;

    let dict = read_array
        .as_opt::<Dict>()
        .expect("expected root to be dictionary");
    assert!(
        !dict.codes().is::<Dict>(),
        "dictionary codes should not be dictionary encoded"
    );
    Ok(())
}

#[tokio::test]
async fn test_writer_basic_push() -> VortexResult<()> {
    let strings = VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array();
    let numbers = buffer![1u32, 2, 3, 4].into_array();
    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)])?.into_array();
    let dtype = st.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push(st.clone()).await?;
    let summary = writer.finish().await?;

    assert_eq!(summary.row_count(), 4);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn test_writer_multiple_pushes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk1 =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?.into_array();
    let chunk2 =
        StructArray::from_fields(&[("numbers", buffer![4u32, 5, 6].into_array())])?.into_array();
    let chunk3 =
        StructArray::from_fields(&[("numbers", buffer![7u32, 8, 9].into_array())])?.into_array();

    let dtype = chunk1.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push(chunk1).await?;
    writer.push(chunk2).await?;
    writer.push(chunk3).await?;

    let summary = writer.finish().await?;
    assert_eq!(summary.row_count(), 9);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_eq!(result.len(), 9);
    let numbers = result
        .execute::<StructArray>(&mut ctx)?
        .unmasked_field_by_name("numbers")?
        .clone();
    let expected = buffer![1u32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
    assert_arrays_eq!(numbers, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
async fn test_writer_push_stream() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk1 =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?.into_array();
    let chunk2 =
        StructArray::from_fields(&[("numbers", buffer![4u32, 5, 6].into_array())])?.into_array();

    let dtype = chunk1.dtype().clone();

    let stream = futures::stream::iter(vec![Ok(chunk1), Ok(chunk2)]);
    let sendable_stream = ArrayStreamExt::boxed(ArrayStreamAdapter::new(dtype.clone(), stream));

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push_stream(sendable_stream).await?;

    let summary = writer.finish().await?;
    assert_eq!(summary.row_count(), 6);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_eq!(result.len(), 6);
    let numbers = result
        .execute::<StructArray>(&mut ctx)?
        .unmasked_field_by_name("numbers")?
        .clone();
    let expected = buffer![1u32, 2, 3, 4, 5, 6].into_array();
    assert_arrays_eq!(numbers, expected, &mut ctx);

    Ok(())
}

/// Publishes how many bytes it has received.
struct WatchedWrite(watch::Sender<u64>);

impl VortexWrite for WatchedWrite {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        let len = buffer.as_slice().len() as u64;
        self.0.send_modify(|bytes| *bytes += len);
        Ok(buffer)
    }

    async fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn shutdown(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn test_spawn_writer_writes_between_pushes() -> VortexResult<()> {
    let chunks: Vec<ArrayRef> = (0..8u32)
        .map(|chunk| PrimitiveArray::from_iter(chunk * 1024..(chunk + 1) * 1024).into_array())
        .collect();
    let dtype = chunks[0].dtype().clone();
    // Writes each chunk as one segment as soon as the chunk arrives.
    let strategy: Arc<dyn LayoutStrategy> =
        Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));

    let mut expected = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_strategy(Arc::clone(&strategy))
        .write(
            &mut expected,
            ChunkedArray::from_iter(chunks.clone())
                .into_array()
                .to_array_stream(),
        )
        .await?;
    let segments_end = summary
        .footer()
        .segments_end()
        .vortex_expect("segment ends fit in u64");

    let (bytes_send, mut bytes_received) = watch::channel(0);
    let mut writer = SESSION
        .write_options()
        .with_strategy(strategy)
        .spawn_writer(WatchedWrite(bytes_send), dtype);
    for chunk in chunks {
        writer.push(chunk).await?;
    }

    bytes_received
        .wait_for(|bytes| *bytes >= segments_end)
        .await
        .map_err(|_| vortex_err!("The write dropped its sink"))?;

    let summary = writer.finish().await?;
    assert_eq!(summary.size(), expected.len() as u64);
    Ok(())
}

#[rstest]
#[case::default_buffer(None, false)]
#[case::small_buffer(Some(16 << 10), true)]
#[case::no_buffer(Some(0), true)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_column_buffer_bytes_writes_chunks_while_open(
    #[case] column_buffer_bytes: Option<u64>,
    #[case] expect_written_while_open: bool,
) -> VortexResult<()> {
    const CHUNK_ROWS: u64 = 1024;

    fn keep_uncompressed(chunk: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        Ok(chunk.clone())
    }

    // A single column of 64 chunks of 8 KiB, 512 KiB in all: less than twice the default buffer,
    // which therefore holds every chunk until the write finishes.
    let chunks: Vec<ArrayRef> = (0..64)
        .map(|i| PrimitiveArray::from_iter(i * CHUNK_ROWS..(i + 1) * CHUNK_ROWS).into_array())
        .collect();
    let dtype = chunks[0].dtype().clone();

    let mut builder = crate::strategy::WriteStrategyBuilder::from_session(&SESSION)
        .with_compressor(keep_uncompressed)
        .with_row_block_size(CHUNK_ROWS as usize)
        .with_data_block_target_bytes(None);
    if let Some(bytes) = column_buffer_bytes {
        builder = builder.with_column_buffer_bytes(bytes);
    }

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION
        .write_options()
        .with_strategy(builder.build())
        .writer(&mut buf, dtype.clone());
    for chunk in &chunks {
        writer.push(chunk.clone()).await?;
    }
    let written_while_open = writer.bytes_written() > crate::MAGIC_BYTES.len() as u64;
    writer.finish().await?;
    assert_eq!(written_while_open, expect_written_while_open);

    let actual = SESSION
        .open_options()
        .open_buffer(buf)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    let expected = ChunkedArray::try_new(chunks, dtype)?;
    assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn test_encoding_registered_after_write_options() -> VortexResult<()> {
    // A session that does not know about ZigZag yet.
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    // Configure the options before the encoding is registered; `write` is what snapshots the
    // session's encodings, so registering in between must still be honoured.
    let options = session
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()));
    vortex_zigzag::initialize(&session);
    crate::enable_all_registered_array_encodings(&session);

    let array = ZigZag::try_new(buffer![1u32, 2, 3, 4].into_array())?.into_array();
    let dtype = array.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    options.write(&mut buf, array.to_array_stream()).await?;

    let chunks: Vec<_> = session
        .open_options()
        .open_buffer(buf)?
        .scan()?
        .into_array_stream()?
        .try_collect()
        .await?;
    let read = ChunkedArray::try_new(chunks, dtype)?.into_array();
    let mut ctx = session.create_execution_ctx();
    assert_arrays_eq!(read, buffer![-1i32, 1, -2, 2].into_array(), &mut ctx);

    Ok(())
}

#[tokio::test]
async fn test_writer_empty_chunks() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let empty = StructArray::from_fields(&[(
        "numbers",
        PrimitiveArray::new::<u32>(buffer![], Validity::NonNullable).into_array(),
    )])?
    .into_array();
    let non_empty =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2].into_array())])?.into_array();

    let dtype = empty.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push(empty.clone()).await?;
    writer.push(non_empty).await?;
    writer.push(empty).await?;

    let summary = writer.finish().await?;
    assert_eq!(summary.row_count(), 2);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_eq!(result.len(), 2);
    let numbers = result
        .execute::<StructArray>(&mut ctx)?
        .unmasked_field_by_name("numbers")?
        .clone();
    let expected = buffer![1u32, 2].into_array();
    assert_arrays_eq!(numbers, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
async fn test_writer_mixed_push_and_stream() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk1 =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2].into_array())])?.into_array();
    let chunk2 =
        StructArray::from_fields(&[("numbers", buffer![3u32, 4].into_array())])?.into_array();
    let chunk3 =
        StructArray::from_fields(&[("numbers", buffer![5u32, 6].into_array())])?.into_array();

    let dtype = chunk1.dtype().clone();

    let stream = futures::stream::iter(vec![Ok(chunk2.clone())]);
    let sendable_stream = ArrayStreamExt::boxed(ArrayStreamAdapter::new(dtype.clone(), stream));

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push(chunk1).await?;
    writer.push_stream(sendable_stream).await?;
    writer.push(chunk3).await?;

    let summary = writer.finish().await?;
    assert_eq!(summary.row_count(), 6);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_eq!(result.len(), 6);
    let numbers = result
        .execute::<StructArray>(&mut ctx)?
        .unmasked_field_by_name("numbers")?
        .clone();
    let expected = buffer![1u32, 2, 3, 4, 5, 6].into_array();
    assert_arrays_eq!(numbers, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
async fn test_writer_with_complex_types() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let strings = VarBinArray::from(vec!["hello", "world", "test"]).into_array();
    let numbers = buffer![100i32, 200, 300].into_array();
    let lists = ListArray::from_iter_slow::<i32, _>(
        vec![vec![1, 2], vec![3, 4, 5], vec![6]],
        Arc::new(I32.into()),
    )?;

    let chunk = StructArray::from_fields(&[
        ("strings", strings),
        ("numbers", numbers),
        ("lists", lists.into_array()),
    ])?
    .into_array();

    let dtype = chunk.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().writer(&mut buf, dtype.clone());

    writer.push(chunk.clone()).await?;
    let footer = writer.finish().await?;

    assert_eq!(footer.row_count(), 3);

    let file = SESSION.open_options().open_buffer(buf)?;
    let result = file.scan()?.into_array_stream()?.read_all().await?;

    assert_arrays_eq!(result, chunk, &mut ctx);

    Ok(())
}

/// Write `array` through the full compress/zone pipeline and read the whole thing back. `SESSION`
/// enables the `vortex.list` layout, so lists are decomposed.
async fn write_read_roundtrip(array: ArrayRef) -> VortexResult<ArrayRef> {
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await?;
    SESSION
        .open_options()
        .open_buffer(buf)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await
}

#[tokio::test]
async fn sparse_nested_struct_runs_preserve_constant_fields() -> VortexResult<()> {
    let batch = |float, validity| {
        let float = PrimitiveArray::from_option_iter([float; 2]);
        let inner = StructArray::try_from_iter_with_validity(
            [
                ("float", float.into_array()),
                ("required", ConstantArray::new(7i32, 2).into_array()),
            ],
            Validity::from_iter([true, false]),
        )?;
        StructArray::try_from_iter_with_validity([("inner", inner)], validity)
            .map(IntoArray::into_array)
    };
    let present = batch(Some(0.0f64), Validity::AllValid)?;
    let absent = batch(None, Validity::AllInvalid)?;
    let input =
        ChunkedArray::from_iter([absent.clone(), present, absent.clone(), absent]).into_array();

    // Validity records one chunk per batch. A constant leaf gets one flat layout for all batches.
    let chunked = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
    let constant = ConstantStrategy::new(chunked.clone(), FlatLayoutStrategy::default());
    let strategy = TableStrategy::new(Arc::new(chunked), Arc::new(constant));
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(strategy))
        .write(&mut buf, input.to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(buf)?;
    let root = file.footer().layout();
    assert_eq!(root.slot(0)?.expect("validity").children()?.len(), 3);
    let inner = root.slot(1)?.expect("inner");
    for slot in [1, 2] {
        assert!(inner.slot(slot)?.expect("field").is::<Flat>());
    }
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, input, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// A `list<list<i32>>` column round-trips through the `TableStrategy` dispatcher, exercising list
/// decomposition recursing into itself (the outer list's `elements` are themselves lists).
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn nested_list_of_list_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let inner = ListArray::try_new(
        buffer![1i32, 2, 3, 4, 5, 6].into_array(),
        buffer![0u32, 2, 5, 5, 6].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let outer = ListArray::try_new(
        inner,
        buffer![0u32, 2, 4].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let st = StructArray::from_fields(&[("nested", outer)])?.into_array();

    let result = write_read_roundtrip(st.clone()).await?;
    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
#[case::empty_lists(Validity::NonNullable)]
#[case::nullable_empty_lists(Validity::AllValid)]
#[case::null_lists(Validity::AllInvalid)]
#[case::mixed_empty_and_null(
    Validity::Array(BoolArray::from_iter([true, false]).into_array())
)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn nested_empty_list_roundtrip(#[case] validity: Validity) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let inner = ListArray::try_new(
        PrimitiveArray::new::<i32>(buffer![], Validity::NonNullable).into_array(),
        buffer![0u32].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let outer = ListArray::try_new(inner, buffer![0u32, 0, 0].into_array(), validity, &mut ctx)?
        .into_array();
    let array = StructArray::from_fields(&[("nested", outer)])?.into_array();

    let result = write_read_roundtrip(array.clone()).await?;
    assert_arrays_eq!(result, array, &mut ctx);
    Ok(())
}

/// The list writer drops the elements of null lists, of lists under null struct rows, and
/// elements no list references, and writes those lists as empty. The column reads back
/// unchanged.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn lists_with_absent_elements_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Lists [1, 2], [null, 3] (null), [4], [5, 6] over elements that start and end with an
    // unreferenced element.
    let elements = PrimitiveArray::from_option_iter([
        Some(0i32),
        Some(1),
        Some(2),
        None,
        Some(3),
        Some(4),
        Some(5),
        Some(6),
        Some(7),
    ])
    .into_array();
    let lists = ListArray::try_new(
        elements,
        buffer![1u32, 3, 5, 6, 8].into_array(),
        Validity::from_iter([true, false, true, true]),
        &mut ctx,
    )?
    .into_array();
    let array = StructArray::try_new(
        ["lists"].into(),
        vec![lists],
        4,
        Validity::from_iter([true, true, false, true]),
    )?
    .into_array();

    let result = write_read_roundtrip(array.clone()).await?;
    assert_arrays_eq!(result, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

type MapEntryFixture<'a> = (i32, Option<&'a str>);
type MapRowFixture<'a> = Option<Vec<MapEntryFixture<'a>>>;

fn map_array_from_rows(rows: &[MapRowFixture<'_>], keys_sorted: bool) -> VortexResult<ArrayRef> {
    let map_dtype = MapDType::try_new(
        DType::Primitive(I32, Nullability::NonNullable),
        DType::Utf8(Nullability::Nullable),
        keys_sorted,
    )?;
    let dtype = DType::Map(map_dtype.clone(), Nullability::Nullable);
    let mut builder = MapBuilder::<u64, u64>::with_capacity_in(
        map_dtype,
        Nullability::Nullable,
        rows.len(),
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );

    for row in rows {
        let scalar = match row {
            Some(entries) => {
                let entries = entries
                    .iter()
                    .map(|(key, value)| {
                        let key = Scalar::primitive(*key, Nullability::NonNullable);
                        let value = value.map_or_else(
                            || Scalar::null(DType::Utf8(Nullability::Nullable)),
                            |value| Scalar::utf8(value, Nullability::Nullable),
                        );
                        (key, value)
                    })
                    .collect::<Vec<_>>();
                Scalar::try_map(dtype.clone(), entries)?
            }
            None => Scalar::null(dtype.clone()),
        };
        builder.append_value(scalar.as_map())?;
    }

    Ok(builder.finish_into_map().into_array())
}

/// A struct containing a Map column crosses the list layout strategy without changing map
/// nullability, empty rows, duplicate keys, or scalar values.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn struct_with_map_column_roundtrip() -> VortexResult<()> {
    let maps = map_array_from_rows(
        &[
            Some(vec![(1, Some("one")), (2, None)]),
            None,
            Some(vec![]),
            Some(vec![(1, Some("dup-old")), (1, Some("dup-new"))]),
        ],
        false,
    )?;
    let st = StructArray::from_fields(&[
        ("id", buffer![10i32, 20, 30, 40].into_array()),
        ("attrs", maps),
    ])?
    .into_array();

    let result = write_read_roundtrip(st.clone()).await?;
    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());

    Ok(())
}

/// A `struct<{ items: list<struct<{a,b}>>? }>` column round-trips, exercising list decomposition
/// recursing into struct decomposition (list `elements` are structs) plus a nullable list validity
/// child.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn nested_struct_list_struct_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let inner_struct = StructArray::from_fields(&[
        ("a", buffer![1i32, 2, 3, 4, 5].into_array()),
        ("b", buffer![10i32, 20, 30, 40, 50].into_array()),
    ])?
    .into_array();
    let items = ListArray::try_new(
        inner_struct,
        buffer![0u32, 2, 5, 5].into_array(),
        Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
        &mut ctx,
    )?
    .into_array();
    let st = StructArray::from_fields(&[("items", items)])?.into_array();

    let result = write_read_roundtrip(st.clone()).await?;
    assert_arrays_eq!(result, st, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn unreadable_file_statistics_do_not_fail_the_open() -> VortexResult<()> {
    let array =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?.into_array();
    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await?;

    // Overwrite the statistics segment so it no longer parses.
    let stats = summary
        .footer()
        .statistics()
        .vortex_expect("file statistics were written")
        .write_flatbuffer_bytes()?;
    let start = buf
        .windows(stats.len())
        .position(|window| window == stats.as_slice())
        .vortex_expect("statistics segment is in the file");
    buf[start..start + stats.len()].fill(0xff);

    let file = SESSION.open_options().open_buffer(buf)?;
    assert!(file.file_stats().is_none());
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
#[case::legacy(false)]
#[case::nested(true)]
#[tokio::test]
async fn variant_file_stats_preserve_footer_positions(#[case] nested: bool) -> VortexResult<()> {
    let value = Scalar::null(DType::Variant(Nullability::Nullable));
    let array = StructArray::from_fields(&[
        ("v", ConstantArray::new(value, 2).into_array()),
        ("ids", buffer![7i32, 3].into_array()),
    ])?;
    let mut options = SESSION
        .write_options()
        .disable_editions()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()));
    if nested {
        options = options.include_nested_statistics();
    }

    let mut buf = ByteBufferMut::empty();
    options
        .write(&mut buf, array.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let stats = file.file_stats().expect("file statistics");
    let (v, _) = stats.get_by_path(&field_path!(v)).expect("Variant slot");
    assert_eq!(
        stat_value(v, Stat::NullCount),
        Precision::exact(ScalarValue::from(2u64))
    );
    let (ids, _) = stats.get_by_path(&field_path!(ids)).expect("ids entry");
    assert_eq!(
        stat_value(ids, Stat::Min),
        Precision::exact(ScalarValue::from(3i32))
    );
    Ok(())
}

#[tokio::test]
async fn nested_variant_file_stats_keep_first_last_and_sibling_min() -> VortexResult<()> {
    let first = First.bind(EmptyOptions);
    let last = Last.bind(EmptyOptions);
    let min = vortex_aggregates::stat_aggregate_fn(Stat::Min).expect("min");
    let selection = [first.clone(), min.clone(), last.clone()];
    let first_value = Scalar::variant(Scalar::from(true)).into_nullable();
    let last_value = Scalar::variant(Scalar::from(42i32)).into_nullable();
    let values = ChunkedArray::from_iter([
        ConstantArray::new(first_value.clone(), 1).into_array(),
        ConstantArray::new(last_value.clone(), 1).into_array(),
    ]);
    let payload = StructArray::from_fields(&[("v", values.into_array())])?;
    let input = StructArray::from_fields(&[
        ("payload", payload.into_array()),
        ("ids", buffer![7i32, 3].into_array()),
    ])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .disable_editions()
        .include_nested_statistics()
        .exclude_legacy_statistics()
        .with_field_file_statistics(field_path!(payload.v), selection.to_vec())
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut buf, input.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let stats = file.file_stats().expect("nested statistics");
    let (variant_stats, _) = stats
        .get_by_path(&field_path!(payload.v))
        .expect("payload.v");
    // Variant has no min state. Its slot must not consume the partial for Last.
    assert!(
        variant_stats
            .iter()
            .map(|stat| stat.aggregate_fn())
            .eq(selection.iter())
    );
    assert_eq!(variant_stats.get(&min), Precision::Absent);
    let expr = get_item("v", col("payload")).bind(file.dtype())?;
    let projected = file
        .expression_stats(&expr)
        .await?
        .expect("payload.v statistics");
    assert_eq!(projected.get(&first), variant_stats.get(&first));
    assert_eq!(projected.get(&last), variant_stats.get(&last));
    assert_eq!(variant_stats.get(&first), Precision::exact(first_value));
    assert_eq!(variant_stats.get(&last), Precision::exact(last_value));
    let (ids, _) = stats.get_by_path(&field_path!(ids)).expect("ids");
    assert_eq!(
        stat_value(ids, Stat::Min),
        Precision::exact(ScalarValue::from(3i32))
    );
    Ok(())
}

/// `ApproxDistinct` is only written when the unstable edition is enabled. Its sketches merge
/// across chunks, so values repeated in several chunks count once and nulls do not count.
#[rstest]
#[case::core(false)]
#[case::unstable(true)]
#[tokio::test]
async fn approx_distinct_needs_the_unstable_edition(#[case] unstable: bool) -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;
    if unstable {
        session.enable_edition(UNSTABLE)?;
    }

    let approx_distinct = ApproxDistinct.bind(ApproxDistinctOptions::default());
    let dtype = DType::struct_(
        [("numbers", DType::Primitive(I32, Nullability::Nullable))],
        Nullability::NonNullable,
    );
    let chunks = [
        vec![Some(1), Some(2), None, Some(3)],
        vec![Some(3), Some(4), None],
        vec![Some(4), Some(5), Some(1)],
    ]
    .into_iter()
    .map(|chunk| {
        let numbers = PrimitiveArray::from_option_iter(chunk).into_array();
        Ok(StructArray::from_fields(&[("numbers", numbers)])?.into_array())
    })
    .collect::<VortexResult<Vec<_>>>()?;
    let array = ChunkedArray::try_new(chunks, dtype)?.into_array();
    let mut buf = ByteBufferMut::empty();
    let written = session
        .write_options()
        .include_nested_statistics()
        .with_file_statistics(vec![approx_distinct.clone()])
        .write(&mut buf, array.to_array_stream())
        .await;

    if !unstable {
        let error = written.err().vortex_expect("the write is not permitted");
        assert!(
            error
                .to_string()
                .contains("vortex.approx_distinct.hll not permitted"),
            "{error}"
        );
        return Ok(());
    }
    written?;
    let source = session.open_options().open_buffer(buf)?.data_source()?;
    let partial = source
        .field_statistic(&field_path!(numbers), &approx_distinct)
        .await?
        .as_exact()
        .expect("stored partial");
    let mut accumulator =
        approx_distinct.accumulator(&DType::Primitive(I32, Nullability::Nullable))?;
    accumulator.combine_partials(&partial)?;
    assert_eq!(
        accumulator.final_scalar()?,
        Scalar::primitive(5_u64, Nullability::NonNullable)
    );
    Ok(())
}

#[tokio::test]
async fn file_data_source_returns_mergeable_partials() -> VortexResult<()> {
    let sum = SumV2.bind(NumericalAggregateOpts::default());
    let array =
        StructArray::from_fields(&[("numbers", buffer![1_i32, 2, 3].into_array())])?.into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .disable_editions()
        .with_file_statistics(vec![sum.clone()])
        .write(&mut buf, array.to_array_stream())
        .await?;
    let source = SESSION.open_options().open_buffer(buf)?.data_source()?;
    let partial = source
        .field_statistic(&field_path!(numbers), &sum)
        .await?
        .as_exact()
        .expect("stored partial");
    let mut accumulator = sum.accumulator(&I32.into())?;
    accumulator.combine_partials(&partial)?;
    accumulator.combine_partials(&partial)?;
    assert_eq!(
        accumulator.final_scalar()?,
        Scalar::primitive(12_i64, Nullability::Nullable)
    );
    Ok(())
}

#[tokio::test]
async fn test_writer_with_statistics() -> VortexResult<()> {
    let array = StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3, 4, 5].into_array())])?
        .into_array();

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION
        .write_options()
        .with_file_statistics(pruning_aggregate_fns())
        .writer(&mut buf, array.dtype().clone());

    writer.push(array).await?;
    let summary = writer.finish().await?;

    let statistics = summary.footer().statistics().expect("requested statistics");
    assert_eq!(statistics.aggregates().len(), 1);
    let (stats, _) = statistics.get(0);
    assert_eq!(
        stat_value(stats, Stat::Min),
        Precision::exact(ScalarValue::from(1u32))
    );
    assert_eq!(
        stat_value(stats, Stat::Max),
        Precision::exact(ScalarValue::from(5u32))
    );
    assert_eq!(
        stat_value(stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(0u64))
    );
    assert_eq!(summary.row_count(), 5);

    Ok(())
}

#[cfg(feature = "object_store")]
#[rstest]
#[case::empty(0)]
#[case::small(17)]
#[case::multipart(10 * 1024 * 1024 + 13)]
#[tokio::test]
async fn test_object_store_deferred_publication(#[case] rows: u64) -> VortexResult<()> {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let path = Path::from("deferred.vortex");
    let mut writer = ObjectStoreWrite::new(Arc::clone(&store), &path)
        .await?
        .with_concurrency(4);
    let array =
        StructArray::from_fields(&[("numbers", Buffer::from_iter(7..rows + 7).into_array())])?
            .into_array();
    let summary = SESSION
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut writer, array.clone().to_array_stream())
        .await?;

    assert_eq!(summary.row_count(), rows);
    assert!(store.head(&path).await.is_err());
    assert!(writer.put_result().is_none());
    if rows == 0 {
        writer.abort().await?;
        assert!(store.head(&path).await.is_err());
        return Ok(());
    }
    let statistics = summary.footer().statistics().expect("requested statistics");
    let (stats, _) = statistics.get(0);
    assert_eq!(
        stat_value(stats, Stat::Min),
        Precision::exact(ScalarValue::from(7u64))
    );
    assert_eq!(
        stat_value(stats, Stat::Max),
        Precision::exact(ScalarValue::from(rows + 6))
    );
    assert_eq!(
        stat_value(stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(0u64))
    );

    writer.shutdown().await?;
    let bytes = store.get(&path).await?.bytes().await?;
    assert_eq!(bytes.len() as u64, summary.size());
    let file = SESSION
        .open_options()
        .open_buffer(ByteBuffer::copy_from(bytes))?;
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
#[case::legacy_only(false)]
#[case::nested(true)]
#[tokio::test]
async fn field_file_statistics_record_only_the_selected_fields(
    #[case] nested: bool,
) -> VortexResult<()> {
    let array = StructArray::from_fields(&[
        ("a", buffer![1u32, 2, 3].into_array()),
        ("b", buffer![4u32, 5, 6].into_array()),
    ])?
    .into_array();

    let mut buf = ByteBufferMut::empty();
    let mut options = SESSION
        .write_options()
        .with_file_statistics(vec![])
        .with_field_file_statistics(
            FieldPath::from_name("a"),
            vec![
                vortex_aggregates::stat_aggregate_fn(Stat::Max)
                    .vortex_expect("max has an aggregate fn"),
            ],
        );
    if nested {
        options = options.include_nested_statistics();
    }
    options.write(&mut buf, array.to_array_stream()).await?;

    let file = SESSION.open_options().open_buffer(buf)?;
    let file_stats = file
        .file_stats()
        .vortex_expect("file statistics were written");
    let (a, _) = file_stats.get(0);
    assert_eq!(
        stat_value(a, Stat::Max),
        Precision::exact(ScalarValue::from(3u32))
    );
    assert!(stat_value(a, Stat::Min).is_absent());
    assert!(stat_value(a, Stat::NullCount).is_absent());
    let (b, _) = file_stats.get(1);
    assert!(b.is_empty());

    Ok(())
}

#[tokio::test]
async fn field_file_statistics_reject_unknown_fields() -> VortexResult<()> {
    let array = StructArray::from_fields(&[("a", buffer![1u32, 2, 3].into_array())])?.into_array();

    let result = SESSION
        .write_options()
        .with_field_file_statistics(FieldPath::from_name("missing"), pruning_aggregate_fns())
        .write(ByteBufferMut::empty(), array.to_array_stream())
        .await;
    assert!(result.is_err());

    Ok(())
}

/// Assert that `IsCompoundSorted` is written in the
/// file stats, and also check that nothing was written
/// as zone stats.
#[tokio::test]
async fn file_footer_contains_is_compound_sorted() -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    crate::register_default_encodings(&session);
    session.aggregate_fns().register(IsCompoundSorted);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;

    let numbers = [1u32, 2, 3, 4, 5];
    let array = StructArray::new(
        FieldNames::from(["numbers"]),
        [Buffer::copy_from(numbers).into_array()],
        numbers.len(),
        Validity::AllValid,
    )
    .into_array();

    let aggregate = IsCompoundSorted.bind(IsCompoundSortedOptions::new([(
        "numbers",
        SortDirection::Asc,
    )]));

    let mut buf = ByteBufferMut::empty();
    let mut writer = session
        .write_options()
        .with_file_statistics(vec![aggregate.clone()])
        .include_nested_statistics()
        .disable_editions()
        .writer(&mut buf, array.dtype().clone());

    for chunk in numbers.chunks(2) {
        let chunk = StructArray::new(
            FieldNames::from(["numbers"]),
            [Buffer::copy_from(chunk).into_array()],
            chunk.len(),
            Validity::AllValid,
        );
        writer.push(chunk.into_array()).await?;
    }

    let summary = writer.finish().await?;
    let statistics = summary
        .footer()
        .statistics()
        .vortex_expect("statistics were written");
    let (root_stats, _) = statistics
        .get_by_path(&FieldPath::root())
        .vortex_expect("root statistics were written");

    assert_eq!(
        root_stats.get(&aggregate),
        Precision::exact(Scalar::bool(true, Nullability::NonNullable)),
    );

    Ok(())
}

#[tokio::test]
async fn file_sum_is_absent_when_a_chunk_overflows() -> VortexResult<()> {
    let dtype = DType::Struct(
        StructFields::from_iter([("numbers", DType::from(PType::I64))]),
        Nullability::NonNullable,
    );
    let mut buf = ByteBufferMut::empty();
    // `Sum` is not in the core editions.
    let mut writer = SESSION
        .write_options()
        .disable_editions()
        .with_file_statistics(vec![
            vortex_aggregates::stat_aggregate_fn(Stat::Sum)
                .vortex_expect("sum has an aggregate fn"),
        ])
        .writer(&mut buf, dtype);

    // The first chunk overflows, so the file sum must not be the second chunk's sum of 2.
    for chunk in [buffer![i64::MAX, 1], buffer![2i64]] {
        writer
            .push(StructArray::from_fields(&[("numbers", chunk.into_array())])?.into_array())
            .await?;
    }

    let summary = writer.finish().await?;
    let footer_stats = summary
        .footer()
        .statistics()
        .vortex_expect("file statistics were requested");
    let (numbers, _) = footer_stats.get(0);
    assert!(stat_value(numbers, Stat::Sum).is_absent());

    let file = SESSION.open_options().open_buffer(buf)?;
    let file_stats = file
        .file_stats()
        .vortex_expect("file statistics were written");
    let (numbers, _) = file_stats.get(0);
    assert!(stat_value(numbers, Stat::Sum).is_absent());

    Ok(())
}

#[tokio::test]
async fn default_string_stats_are_inexact_bounds_after_reopening() -> VortexResult<()> {
    // The default string min/max are byte-bounded, and the footer doesn't record whether a bound
    // was truncated, so even a value within the bound reads back as inexact.
    let long = "x".repeat(100);
    let array = StructArray::from_fields(&[
        (
            "short",
            VarBinViewArray::from_iter_str(["apple", "banana"]).into_array(),
        ),
        (
            "long",
            VarBinViewArray::from_iter_str(["a", long.as_str()]).into_array(),
        ),
    ])?
    .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .write(&mut buf, array.to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(ByteBuffer::from(buf))?;
    let stats = file
        .file_stats()
        .expect("file statistics should be present");

    let (short, _) = stats.get_by_path(&field_path!(short)).expect("short stats");
    assert_eq!(
        stat_value(short, Stat::Max),
        Precision::inexact(ScalarValue::from("banana"))
    );
    assert_eq!(
        stat_value(short, Stat::Min),
        Precision::inexact(ScalarValue::from("apple"))
    );

    let (long, _) = stats.get_by_path(&field_path!(long)).expect("long stats");
    assert!(stat_value(long, Stat::Max).as_inexact().is_some());
    assert_eq!(
        stat_value(long, Stat::Min),
        Precision::inexact(ScalarValue::from("a"))
    );

    Ok(())
}

#[tokio::test]
async fn test_file_metadata_roundtrip() -> VortexResult<()> {
    let array =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?.into_array();
    let small = ByteBuffer::copy_from(b"{\"source\":\"test\"}");
    let large = ByteBuffer::copy_from(vec![7u8; usize::from(MAX_POSTSCRIPT_SIZE) + 1024]);
    let empty = ByteBuffer::empty_aligned(vortex_buffer::Alignment::new(16));
    let aligned = ByteBuffer::copy_from_aligned(b"aligned", vortex_buffer::Alignment::new(64));

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_metadata_segment("json", ByteBuffer::copy_from(b"old"))
        .with_metadata_segment("json", small.clone()) // last write wins
        .with_metadata_segment("large", large.clone())
        .with_metadata_segment("empty", empty)
        .with_metadata_segment("aligned", aligned.clone())
        .write(&mut buf, array.to_array_stream())
        .await?;

    assert_eq!(summary.footer().metadata_segments().count(), 4);
    // The footer holds only locators, so its size does not grow with the large value.
    assert!(summary.footer().approx_byte_size().unwrap() < large.len());
    for (_key, locator) in summary.footer().metadata_segments() {
        assert!(locator.alignment.is_offset_aligned(locator.offset as usize));
    }

    let bytes = ByteBuffer::from(buf);

    let default = SESSION.open_options().open_buffer(bytes.clone())?;
    assert_eq!(default.row_count(), 3);
    assert_eq!(default.metadata_segments().count(), 0);
    assert!(default.metadata_segment("json").is_none());

    let segments_end = summary
        .footer()
        .segments_end()
        .expect("valid segment ranges");
    assert_eq!(
        segments_end,
        summary.footer().metadata_segment("large").unwrap().offset + large.len() as u64
    );
    let mut deserializer = crate::Footer::deserializer(
        ByteBuffer::copy_from(&bytes[segments_end as usize..]),
        SESSION.clone(),
    )
    .with_size(summary.size());
    let crate::footer::DeserializeStep::Done(footer) = deserializer.deserialize()? else {
        panic!("the tail after the segments must contain the footer");
    };
    assert_eq!(footer.segments_end(), Some(segments_end));
    assert_eq!(footer.metadata_segments().count(), 4);

    // Neither footer nor metadata reads may re-enter the caller's executor.
    let options = SESSION.open_options().include_metadata();
    let file = futures::executor::block_on(async { options.open_buffer(bytes.clone()) })?;
    assert_eq!(file.metadata_segments().count(), 4);
    assert_eq!(
        file.metadata_segment("json").map(ByteBuffer::as_slice),
        Some(small.as_slice())
    );
    assert_eq!(
        file.metadata_segment("large").map(ByteBuffer::as_slice),
        Some(large.as_slice())
    );
    assert!(
        file.metadata_segment("empty")
            .vortex_expect("empty")
            .is_empty()
    );
    let resolved_aligned = file.metadata_segment("aligned").vortex_expect("aligned");
    assert_eq!(resolved_aligned.as_slice(), aligned.as_slice());
    assert!(resolved_aligned.is_aligned(vortex_buffer::Alignment::new(64)));
    assert!(file.metadata_segment("missing").is_none());

    // Resolved values are copied out, not sliced from the file buffer.
    let file_range = {
        let s = bytes.as_ptr() as usize;
        s..s + bytes.len()
    };
    let resolved = file.metadata_segment("json").vortex_expect("json");
    assert!(!file_range.contains(&(resolved.as_ptr() as usize)));

    Ok(())
}

#[tokio::test]
async fn test_file_metadata_added_at_finish() -> VortexResult<()> {
    let dtype = DType::Struct(
        StructFields::from_iter([("numbers", DType::from(PType::U32))]),
        Nullability::NonNullable,
    );

    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION
        .write_options()
        .with_metadata_segment("schema", ByteBuffer::copy_from(b"create"))
        .with_metadata_segment("bloom", ByteBuffer::copy_from(b"placeholder"))
        .writer(&mut buf, dtype);

    writer
        .push(
            StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?
                .into_array(),
        )
        .await?;

    // The finish-time value replaces the create-time value for the same key.
    let summary = writer
        .finish_with_metadata([
            ("bloom", ByteBuffer::copy_from(b"bloom-bits")),
            ("min_key", ByteBuffer::copy_from(b"a")),
        ])
        .await?;
    assert_eq!(summary.footer().metadata_segments().count(), 3);

    let file = SESSION
        .open_options()
        .include_metadata()
        .open_buffer(ByteBuffer::from(buf))?;
    assert_eq!(file.row_count(), 3);
    assert_eq!(file.metadata_segments().count(), 3);
    assert_eq!(
        file.metadata_segment("schema").map(ByteBuffer::as_slice),
        Some(b"create".as_slice())
    );
    assert_eq!(
        file.metadata_segment("bloom").map(ByteBuffer::as_slice),
        Some(b"bloom-bits".as_slice())
    );
    assert_eq!(
        file.metadata_segment("min_key").map(ByteBuffer::as_slice),
        Some(b"a".as_slice())
    );

    Ok(())
}

#[tokio::test]
async fn test_deferred_metadata_with_stream_write() -> VortexResult<()> {
    let array =
        StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3].into_array())])?.into_array();

    let options = SESSION.write_options();
    let deferred = options.deferred_metadata();

    // The write reads the handle only after the input stream ends, so a stream can add segments
    // while it produces chunks.
    let stream = array.to_array_stream().map(move |chunk| {
        deferred.insert("seen", ByteBuffer::copy_from(b"yes"));
        chunk
    });
    let stream = ArrayStreamAdapter::new(array.dtype().clone(), stream);

    let mut buf = ByteBufferMut::empty();
    options.write(&mut buf, stream).await?;

    let file = SESSION
        .open_options()
        .include_metadata()
        .open_buffer(ByteBuffer::from(buf))?;
    assert_eq!(
        file.metadata_segment("seen").map(ByteBuffer::as_slice),
        Some(b"yes".as_slice())
    );

    Ok(())
}

#[tokio::test]
async fn test_file_metadata_added_at_finish_is_validated() -> VortexResult<()> {
    let dtype = DType::Struct(
        StructFields::from_iter([("numbers", DType::from(PType::U32))]),
        Nullability::NonNullable,
    );

    // Each set is in the limits, but the merged set has one segment too many.
    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION
        .write_options()
        .with_metadata_segments(
            (0..MAX_METADATA_SEGMENTS).map(|idx| (format!("create-{idx}"), ByteBuffer::empty())),
        )
        .writer(&mut buf, dtype);

    writer
        .push(StructArray::from_fields(&[("numbers", buffer![1u32].into_array())])?.into_array())
        .await?;

    let Err(error) = writer
        .finish_with_metadata([("finish", ByteBuffer::empty())])
        .await
    else {
        panic!("the merged metadata must be rejected");
    };
    assert!(
        error.to_string().contains("metadata segments"),
        "unexpected error: {error}"
    );

    Ok(())
}

fn with_invalid_metadata_alignment(bytes: &ByteBuffer, exponent: u8) -> ByteBuffer {
    let eof_offset = bytes.len() - crate::EOF_SIZE;
    let postscript_len =
        u16::from_le_bytes(bytes[eof_offset + 2..eof_offset + 4].try_into().unwrap()) as usize;
    let postscript_offset = eof_offset - postscript_len;
    let old = flatbuffers::root::<fb::Postscript>(&bytes[postscript_offset..eof_offset]).unwrap();

    let copy_segment = |segment: fb::PostscriptSegment<'_>| {
        (
            segment.offset(),
            segment.length(),
            segment.alignment_exponent(),
        )
    };
    let dtype = old.dtype().map(copy_segment);
    let layout = copy_segment(old.layout().unwrap());
    let statistics = old.statistics().map(copy_segment);
    let footer = copy_segment(old.footer().unwrap());
    let metadata = old.metadata().unwrap().get(0);
    let metadata_key = metadata.key().to_string();
    let metadata_segment = copy_segment(metadata.segment());

    fn create_segment<'a>(
        fbb: &mut FlatBufferBuilder<'a>,
        (offset, length, alignment_exponent): (u64, u32, u8),
    ) -> flatbuffers::WIPOffset<fb::PostscriptSegment<'a>> {
        fb::PostscriptSegment::create(
            fbb,
            &fb::PostscriptSegmentArgs {
                offset,
                length,
                alignment_exponent,
                _compression: None,
                _encryption: None,
            },
        )
    }

    let mut fbb = FlatBufferBuilder::new();
    let dtype = dtype.map(|segment| create_segment(&mut fbb, segment));
    let layout = create_segment(&mut fbb, layout);
    let statistics = statistics.map(|segment| create_segment(&mut fbb, segment));
    let footer = create_segment(&mut fbb, footer);
    let key = fbb.create_string(&metadata_key);
    let invalid_segment =
        create_segment(&mut fbb, (metadata_segment.0, metadata_segment.1, exponent));
    let metadata = fb::PostscriptMetadata::create(
        &mut fbb,
        &fb::PostscriptMetadataArgs {
            key: Some(key),
            segment: Some(invalid_segment),
        },
    );
    let metadata = fbb.create_vector(&[metadata]);
    let postscript = fb::Postscript::create(
        &mut fbb,
        &fb::PostscriptArgs {
            dtype,
            layout: Some(layout),
            statistics,
            footer: Some(footer),
            metadata: Some(metadata),
        },
    );
    fbb.finish_minimal(postscript);
    let postscript = fbb.finished_data();

    let mut corrupted =
        ByteBufferMut::with_capacity(postscript_offset + postscript.len() + crate::EOF_SIZE);
    corrupted.extend_from_slice(&bytes[..postscript_offset]);
    corrupted.extend_from_slice(postscript);
    corrupted.extend_from_slice(&VERSION.to_le_bytes());
    corrupted.extend_from_slice(&(postscript.len() as u16).to_le_bytes());
    corrupted.extend_from_slice(&crate::MAGIC_BYTES);
    corrupted.freeze()
}

#[tokio::test]
async fn test_file_metadata_malformed_alignment_returns_error_on_default_open() -> VortexResult<()>
{
    let mut output = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_metadata_segment("key", ByteBuffer::copy_from(b"value"))
        .write(&mut output, buffer![1u32].into_array().to_array_stream())
        .await?;
    let corrupted = with_invalid_metadata_alignment(&ByteBuffer::from(output), 64);

    for include_metadata in [false, true] {
        let result = SESSION
            .open_options()
            .with_include_metadata(include_metadata)
            .open_buffer(corrupted.clone());
        let error = match result {
            Ok(_) => panic!("invalid alignment exponent must fail open"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("Alignment exponent"));
    }

    Ok(())
}

#[tokio::test]
async fn test_timestamp_unit_mismatch_fails_binding() -> VortexResult<()> {
    let ts_array = buffer![1000i64].into_array();
    let temporal = TemporalArray::new_timestamp(ts_array, TimeUnit::Milliseconds, None);

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, temporal.into_array().to_array_stream())
        .await?;

    let filter_expr = gt(
        root(),
        lit(Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Seconds,
                tz: None,
            },
            Scalar::from(1i64),
        )),
    );

    let file = SESSION.open_options().open_buffer(buf)?;
    let error = filter_expr
        .bind(file.dtype())
        .expect_err("timestamp filter units must match the file dtype when binding");
    assert!(
        error
            .to_string()
            .contains("Comparison requires equal dtypes ignoring nullability")
    );

    Ok(())
}

/// Collect all segment byte offsets reachable from a layout node.
fn collect_segment_offsets(layout: &dyn DynLayout, segment_specs: &[SegmentSpec]) -> Vec<u64> {
    let mut result = Vec::new();
    collect_segment_offsets_inner(layout, segment_specs, &mut result);
    result
}

fn collect_segment_offsets_inner(
    layout: &dyn DynLayout,
    segment_specs: &[SegmentSpec],
    result: &mut Vec<u64>,
) {
    for seg_id in layout.segment_ids() {
        result.push(segment_specs[*seg_id as usize].offset);
    }
    for child in layout.children().unwrap() {
        collect_segment_offsets_inner(child.as_ref(), segment_specs, result);
    }
}

/// Assert that all offsets in `before` are less than all offsets in `after`.
fn assert_offsets_ordered(before: &[u64], after: &[u64], context: &str) {
    let max_before = before
        .iter()
        .max()
        .expect("before segments must be present");
    let min_after = after.iter().min().expect("after segments must be present");
    assert!(
        max_before < min_after,
        "{context}: expected all 'before' offsets < all 'after' offsets, but max before = {max_before} >= min after = {min_after}"
    );
}

/// Whether any node in the layout tree is a dict layout.
fn layout_has_dict(layout: &dyn DynLayout) -> bool {
    layout.encoding_id().as_ref() == "vortex.dict"
        || layout
            .children()
            .unwrap()
            .iter()
            .any(|child| layout_has_dict(child.as_ref()))
}

/// Rows in the [`large_flat_file`] fixture; spans the sub-split threshold.
const FLAT_N_ROWS: u64 = 250_000;

/// A single flat (unchunked) [`FLAT_N_ROWS`]-row layout with alternating-sign values, so filters
/// select rows on both sides of any split boundary. Returns the opened file and original array.
async fn large_flat_file() -> VortexResult<(VortexFile, ArrayRef)> {
    let values =
        Buffer::from_iter((0..FLAT_N_ROWS as i32).map(|i| if i % 2 == 0 { i } else { -i }))
            .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut buf, values.to_array_stream())
        .await?;

    Ok((SESSION.open_options().open_buffer(buf)?, values))
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_large_flat_chunk_scan_subdivides_splits() -> VortexResult<()> {
    // A single flat (unchunked) 250k-row layout spans the 100k sub-split threshold, so the scan
    // must decode it as multiple row-range splits.
    let mut ctx = SESSION.create_execution_ctx();
    let (file, values) = large_flat_file().await?;

    // Sub-division caps each split at DEFAULT_MAX_SPLIT_ROWS while tiling the file exactly.
    let splits = file.splits()?;
    assert!(splits.len() > 1, "expected sub-divided splits: {splits:?}");
    assert!(
        splits
            .iter()
            .all(|r| r.end - r.start <= DEFAULT_MAX_SPLIT_ROWS)
    );
    assert_eq!(splits.first().map(|r| r.start), Some(0));
    assert_eq!(splits.last().map(|r| r.end), Some(FLAT_N_ROWS));
    assert!(splits.windows(2).all(|w| w[0].end == w[1].start));

    // A full scan across the sub-splits returns the original rows.
    let result = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(result, values, &mut ctx);

    // A filtered scan crossing sub-split boundaries selects exactly the matching rows.
    let result = file
        .scan()?
        .with_filter(bind_scan_expr(&file, gt(root(), lit(0i32))))
        .into_array_stream()?
        .read_all()
        .await?;
    let expected =
        Buffer::from_iter((0..FLAT_N_ROWS as i32).filter(|i| i % 2 == 0 && *i > 0)).into_array();
    assert_arrays_eq!(result, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_layout_split_keeps_large_chunk_whole() -> VortexResult<()> {
    // The same over-wide single chunk as above, scanned with `SplitBy::Layout`: the scan follows
    // the layout's chunk boundaries exactly, so the file decodes as one batch.
    let mut ctx = SESSION.create_execution_ctx();
    let (file, values) = large_flat_file().await?;

    let mut chunks: Vec<ArrayRef> = file
        .scan()?
        .with_split_by(SplitBy::Layout)
        .into_array_stream()?
        .try_collect()
        .await?;
    assert_eq!(chunks.len(), 1, "expected a single un-split chunk");
    assert_arrays_eq!(chunks.remove(0), values, &mut ctx);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_sub_splitting_max_rows_caps_scan_batches() -> VortexResult<()> {
    // A custom `max_rows` tiles the 250k-row chunk into five evenly sized batches.
    const MAX_ROWS: u64 = 50_000;
    let (file, values) = large_flat_file().await?;

    let chunks: Vec<ArrayRef> = file
        .scan()?
        .with_split_by(SplitBy::LayoutSubSplitting { max_rows: MAX_ROWS })
        .into_array_stream()?
        .try_collect()
        .await?;
    assert_eq!(chunks.len(), (FLAT_N_ROWS / MAX_ROWS) as usize);
    assert!(chunks.iter().all(|c| c.len() as u64 <= MAX_ROWS));

    let result = ChunkedArray::try_new(chunks, file.dtype().clone())?;
    assert_arrays_eq!(result, values, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
#[case::unaligned(33_333)]
#[case::exceeds_file(300_000)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_flat_chunk_scan_with_row_count_splits(
    #[case] rows_per_split: usize,
) -> VortexResult<()> {
    // Fixed-size splits ignore chunk boundaries entirely, so scans must produce identical
    // results whether the split size straddles the chunk arbitrarily or exceeds the file's
    // row count (a single split).
    let mut ctx = SESSION.create_execution_ctx();
    let (file, values) = large_flat_file().await?;

    let result = file
        .scan()?
        .with_split_by(SplitBy::RowCount(rows_per_split))
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(result, values, &mut ctx);

    let result = file
        .scan()?
        .with_split_by(SplitBy::RowCount(rows_per_split))
        .with_filter(bind_scan_expr(&file, gt(root(), lit(0i32))))
        .into_array_stream()?
        .read_all()
        .await?;
    let expected =
        Buffer::from_iter((0..FLAT_N_ROWS as i32).filter(|i| i % 2 == 0 && *i > 0)).into_array();
    assert_arrays_eq!(result, expected, &mut ctx);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_string_chunks_stay_fine_grained_under_split_cap() -> VortexResult<()> {
    // Default writing targets ~1MiB uncompressed blocks, so ~120-byte strings chunk at a few
    // thousand rows (~8k with today's defaults). These natural boundaries sit far below the
    // sub-split cap, and SplitBy::LayoutSubSplitting must pass them through untouched.
    let mut ctx = SESSION.create_execution_ctx();
    const N_ROWS: usize = 40_000;
    let strings = VarBinArray::from_iter(
        (0..N_ROWS).map(|i| Some(format!("{i:0>120}"))),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let st = StructArray::from_fields(&[("s", strings)])?.into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(buf)?;

    let splits = file.splits()?;
    assert!(
        splits.len() > 1,
        "expected multiple natural chunks: {splits:?}"
    );
    assert!(
        splits
            .iter()
            .all(|r| r.end - r.start < DEFAULT_MAX_SPLIT_ROWS / 4),
        "string chunks should stay fine-grained, nowhere near the split cap: {splits:?}"
    );
    assert_eq!(splits.first().map(|r| r.start), Some(0));
    assert_eq!(splits.last().map(|r| r.end), Some(N_ROWS as u64));
    assert!(splits.windows(2).all(|w| w[0].end == w[1].start));

    let result = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(result, st, &mut ctx);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_segment_ordering_dict_codes_before_values() -> VortexResult<()> {
    // Create low-cardinality strings to trigger dict encoding, plus an integer column.
    let n = 100_000;
    let values: Vec<&str> = (0..n).map(|i| ["alpha", "beta", "gamma"][i % 3]).collect();
    let strings = VarBinArray::from(values).into_array();
    let numbers = PrimitiveArray::from_iter(0..n as i32).into_array();

    let st = StructArray::from_fields(&[("strings", strings), ("numbers", numbers)])?;

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;

    let footer = summary.footer();
    let segment_specs = footer.segment_map();
    let root = footer.layout();

    // Walk the layout tree and find all dict layouts.
    // Verify codes segments come before values segments in byte order within each run.
    fn check_dict_ordering(layout: &dyn DynLayout, segment_specs: &[SegmentSpec]) {
        if layout.encoding_id().as_ref() == "vortex.dict" {
            // child 0 = values, child 1 = codes
            let values_offsets =
                collect_segment_offsets(layout.slot(0).unwrap().unwrap().as_ref(), segment_specs);
            let codes_offsets =
                collect_segment_offsets(layout.slot(1).unwrap().unwrap().as_ref(), segment_specs);

            assert_offsets_ordered(
                &codes_offsets,
                &values_offsets,
                "dict: codes should come before values",
            );
        }

        for child in layout.children().unwrap() {
            check_dict_ordering(child.as_ref(), segment_specs);
        }
    }

    assert!(
        layout_has_dict(root.as_ref()),
        "fixture must produce a dict layout"
    );
    check_dict_ordering(root.as_ref(), segment_specs);

    Ok(())
}

#[rstest]
#[case::default(None, 2 << 20, PType::U16, &[65_535, 2])]
#[case::last_u16(Some(65_536), 2 << 20, PType::U16, &[65_536, 1])]
#[case::first_u32(Some(65_537), 2 << 20, PType::U32, &[65_537])]
#[case::byte_limit(Some(u32::MAX), 32_768 * 16, PType::U32, &[32_768, 32_768, 1])]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn dict_entry_and_byte_limits(
    #[case] max_len: Option<u32>,
    #[case] max_bytes: usize,
    #[case] code_type: PType,
    #[case] expected_lengths: &[u64],
) -> VortexResult<()> {
    // A low-cardinality probe selects the dictionary layout. Each distinct string
    // fits in a 16-byte view, so the byte limit gives an exact entry count.
    let array = VarBinViewArray::from_iter_str(
        (0..8192)
            .map(|i| i % 3)
            .chain(0..65_537)
            .map(|i| i.to_string()),
    )
    .into_array();
    let mut builder =
        crate::WriteStrategyBuilder::from_session(&SESSION).with_dict_max_bytes(max_bytes);
    if let Some(max_len) = max_len {
        builder = builder.with_dict_max_len(max_len);
    }
    let mut bytes = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(builder.build())
        .write(&mut bytes, array.to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(bytes)?;
    let mut lengths = Vec::new();
    for layout in file.footer().layout().depth_first_traversal() {
        let layout = layout?;
        if layout.is::<DictLayoutEncoding>() {
            let children = layout.children()?;
            lengths.push(children[0].row_count());
            assert_eq!(
                children[1].dtype(),
                &DType::Primitive(code_type, Nullability::NonNullable)
            );
        }
    }
    assert_eq!(lengths, expected_lengths);
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, array, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn dict_probe_honours_configured_compressor() -> VortexResult<()> {
    // Low-cardinality strings so the default cascade picks a dictionary.
    let n = 32_768;
    let values: Vec<&str> = (0..n).map(|i| ["alpha", "beta", "gamma"][i % 3]).collect();
    let strings = VarBinArray::from(values).into_array();

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_strategy(crate::strategy::WriteStrategyBuilder::from_session(&SESSION).build())
        .write(&mut buf, strings.clone().to_array_stream())
        .await?;
    assert!(
        layout_has_dict(summary.footer().layout().as_ref()),
        "default builder should produce a dict layout for low-cardinality strings"
    );

    let no_string_dict =
        BtrBlocksCompressorBuilder::from_session(&SESSION).exclude_schemes([StringDictScheme.id()]);
    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_strategy(
            crate::strategy::WriteStrategyBuilder::from_session(&SESSION)
                .with_btrblocks_builder(no_string_dict)
                .build(),
        )
        .write(&mut buf, strings.to_array_stream())
        .await?;
    assert!(
        !layout_has_dict(summary.footer().layout().as_ref()),
        "excluding StringDict from the configured compressor should disable the dict layout"
    );

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn probe_compressor_override_is_independent() -> VortexResult<()> {
    // Low-cardinality strings the default cascade would dict-encode.
    let n = 32_768;
    let values: Vec<&str> = (0..n).map(|i| ["alpha", "beta", "gamma"][i % 3]).collect();
    let strings = VarBinArray::from(values).into_array();

    let probe_without_dict = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .exclude_schemes([StringDictScheme.id()])
        .build();

    let mut buf = ByteBufferMut::empty();
    let summary = SESSION
        .write_options()
        .with_strategy(
            crate::strategy::WriteStrategyBuilder::from_session(&SESSION)
                .with_probe_compressor(probe_without_dict)
                .build(),
        )
        .write(&mut buf, strings.to_array_stream())
        .await?;
    assert!(
        !layout_has_dict(summary.footer().layout().as_ref()),
        "probe override should disable the dict layout independently of the data/stats compressor"
    );

    Ok(())
}

/// The zone lengths of the zone maps that `layout` or a layout beneath it holds, if any.
fn zone_lens(layout: &dyn DynLayout) -> VortexResult<Vec<usize>> {
    if let Some(zoned) = layout.as_opt::<Zoned>() {
        let zone_maps = zoned.zone_maps().iter();
        return Ok(zone_maps.map(|zone_map| zone_map.zone_len()).collect());
    }
    for child in layout.children()? {
        let zone_lens = zone_lens(child.as_ref())?;
        if !zone_lens.is_empty() {
            return Ok(zone_lens);
        }
    }
    Ok(Vec::new())
}

/// A column with several zone maps is written as `vortex.zoned.v2`, which only the unstable
/// edition permits. The file then reads back with every zone map, and a filter returns the
/// matching rows.
#[rstest]
#[case::core(false)]
#[case::unstable(true)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn several_zone_maps_need_the_unstable_edition(#[case] unstable: bool) -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;
    if unstable {
        session.enable_edition(UNSTABLE)?;
    }

    let column = PrimitiveArray::from_iter(0..64i32).into_array();
    let array = StructArray::from_fields(&[("a", column)])?.into_array();
    let rows = |rows: u32| NonZeroU32::new(rows).vortex_expect("non zero");
    let options = NumericalAggregateOpts::skip_nans();
    let zone_maps = [
        ZoneMapOptions::new(rows(8), [Max.bind(options)]),
        ZoneMapOptions::new(rows(24), [Min.bind(options)]),
    ];
    let zoned = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions::default().with_default_zone_maps(zone_maps),
    );
    let strategy = crate::strategy::WriteStrategyBuilder::from_session(&session)
        .with_field_writer(FieldPath::from_name("a"), Arc::new(zoned))
        .build();

    let mut buffer = ByteBufferMut::empty();
    let written = session
        .write_options()
        .with_strategy(strategy)
        .write(&mut buffer, array.to_array_stream())
        .await;

    if !unstable {
        let error = written.err().vortex_expect("the write is not permitted");
        assert!(
            error.to_string().contains("need layout vortex.zoned.v2"),
            "{error}"
        );
        return Ok(());
    }
    written?;
    let file = session.open_options().open_buffer(buffer)?;
    assert_eq!(zone_lens(file.footer().layout().as_ref())?, [8, 24]);
    let filter = and(
        gt_eq(get_item("a", root()), lit(20i32)),
        lt(get_item("a", root()), lit(28i32)),
    );
    let actual = file
        .scan()?
        .with_filter(bind_scan_expr(&file, filter))
        .into_array_stream()?
        .read_all()
        .await?;
    let expected =
        StructArray::from_fields(&[("a", PrimitiveArray::from_iter(20..28i32).into_array())])?;
    assert_arrays_eq!(
        actual,
        expected.into_array(),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[tokio::test]
async fn overflowing_zone_poisoning_sum_preserves_other_slots() -> VortexResult<()> {
    let sum = vortex_aggregates::stat_aggregate_fn(Stat::Sum).expect("sum");
    let count = vortex_aggregates::stat_aggregate_fn(Stat::NullCount).expect("null count");
    let strategy = ZonedStrategy::new(
        FlatLayoutStrategy::default(),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions::default().with_default_zone_maps([ZoneMapOptions::new(
            NonZeroU32::new(2).unwrap(),
            [sum.clone(), count.clone()],
        )]),
    );
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .disable_editions()
        .exclude_legacy_statistics()
        .with_strategy(Arc::new(strategy))
        .write(
            &mut buf,
            buffer![i64::MAX, 1, 2].into_array().to_array_stream(),
        )
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let stats = file
        .expression_stats(&root().bind(file.dtype())?)
        .await?
        .expect("zone statistics");
    assert_eq!(stats.iter().count(), 2);
    assert!(stats.get(&sum).is_absent());
    assert_eq!(stats.get(&count), Precision::exact(Scalar::from(0u64)));
    Ok(())
}

#[rstest]
#[case::fine(false)]
#[case::whole_column(true)]
#[tokio::test]
async fn all_null_zone_slots(#[case] whole_column: bool) -> VortexResult<()> {
    let first = First.bind(EmptyOptions);
    let last = Last.bind(EmptyOptions);
    let count = vortex_aggregates::stat_aggregate_fn(Stat::NullCount).expect("null count");
    let aggregates = [first.clone(), last.clone(), count.clone()];
    let mut options = ZonedLayoutOptions::default()
        .with_default_zone_maps([ZoneMapOptions::new(NonZeroU32::MIN, aggregates.clone())]);
    if whole_column {
        options = options.with_file_stats_aggregates(aggregates.clone());
    }
    let strategy = ZonedStrategy::new(
        FlatLayoutStrategy::default(),
        FlatLayoutStrategy::default(),
        options,
    );
    let input = ConstantArray::new(
        Scalar::null(DType::Primitive(I32, Nullability::Nullable)),
        3,
    );
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .disable_editions()
        .exclude_legacy_statistics()
        .with_strategy(Arc::new(strategy))
        .write(&mut buf, input.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let stats = file
        .expression_stats(&root().bind(file.dtype())?)
        .await?
        .expect("zone statistics");
    assert!(
        stats
            .iter()
            .map(|stat| stat.aggregate_fn())
            .eq(aggregates.iter())
    );
    assert_eq!(stats.get(&first), Precision::Absent);
    assert_eq!(stats.get(&last), Precision::Absent);
    assert_eq!(stats.get(&count), Precision::exact(Scalar::from(3u64)));
    Ok(())
}

#[rstest]
#[case::fine_zones(false, false, false)]
#[case::whole_column(true, false, false)]
#[case::whole_column_with_footer(true, true, false)]
#[case::list_with_footer(true, true, true)]
#[tokio::test]
async fn variant_file_stats_use_zone_partials(
    #[case] whole_column: bool,
    #[case] legacy: bool,
    #[case] nested: bool,
) -> VortexResult<()> {
    let mut options = ZonedLayoutOptions::with_one_default_zone(NonZeroU32::MIN);
    if whole_column {
        options = options.with_file_stats();
    }
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        options,
    );
    let variant = Scalar::variant(Scalar::from(true));
    let value = if nested {
        Scalar::list(
            variant.dtype().clone(),
            vec![variant],
            Nullability::Nullable,
        )
    } else {
        variant.into_nullable()
    };
    let dtype = value.dtype().clone();
    let input = ChunkedArray::try_new(
        vec![
            ConstantArray::new(value, 2).into_array(),
            ConstantArray::new(Scalar::null(dtype.clone()), 1).into_array(),
        ],
        dtype,
    )?;
    let mut buf = ByteBufferMut::empty();
    let mut writer = SESSION.write_options().disable_editions();
    if !legacy {
        writer = writer.exclude_legacy_statistics();
    }
    writer
        .with_strategy(Arc::new(strategy))
        .write(&mut buf, input.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let stats = file
        .expression_stats(&root().bind(file.dtype())?)
        .await?
        .vortex_expect("Variant statistics");
    assert_eq!(
        stat_value(&stats, Stat::NullCount),
        Precision::exact(ScalarValue::from(1u64))
    );
    if !legacy {
        // Unrestricted writes include a key filter only on the Variant leaf.
        assert_eq!(stats.iter().count(), if nested { 1 } else { 2 });
        assert_eq!(
            stats.iter().any(|stat| stat
                .aggregate_fn()
                .is::<vortex_aggregates::variant_keys::VariantKeys>()),
            !nested
        );
    }
    Ok(())
}

/// Whole-column file-statistics zone maps in `vortex.zoned.v2` answer `VortexFile::expression_stats`
/// and `VortexFile::can_prune_bound_async` for top-level and nested struct fields without legacy
/// footer `FileStatistics`, and also fall back to rolling up single-zone-map files.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn multi_zone_file_stats_expression_stats_and_pruning() -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;
    session.enable_edition(UNSTABLE)?;

    let ids =
        PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(30)]).into_array();
    let ts =
        PrimitiveArray::from_option_iter([Some(100i64), Some(250), None, Some(900)]).into_array();
    let nested = StructArray::from_fields(&[("ts", ts)])?.into_array();
    let visible = BoolArray::from_iter([false, true, true, false]).into_array();
    let array = StructArray::from_fields(&[("id", ids), ("nested", nested), ("visible", visible)])?
        .into_array();

    let strategy = crate::strategy::WriteStrategyBuilder::from_session(&session)
        .with_row_block_size(2)
        .with_file_stats_zone_maps()
        .build();

    let mut buffer = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .exclude_legacy_statistics()
        .write(&mut buffer, array.to_array_stream())
        .await?;

    let file = session.open_options().open_buffer(buffer)?;
    assert!(
        file.file_stats().is_none(),
        "legacy footer statistics should be omitted"
    );

    let min_agg = Min.bind(NumericalAggregateOpts::skip_nans());
    let max_agg = Max.bind(NumericalAggregateOpts::skip_nans());
    let null_agg = vortex_aggregates::null_count::NullCount.bind(EmptyOptions);

    // Top-level `id` via 1-row zones_0.
    let id_expr = get_item("id", root()).bind(file.dtype())?;
    let id_stats = file
        .expression_stats(&id_expr)
        .await?
        .vortex_expect("id stats");
    assert_eq!(
        id_stats
            .get(&min_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i32>()),
        Some(10)
    );
    assert_eq!(
        id_stats
            .get(&max_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i32>()),
        Some(30)
    );
    assert_eq!(
        id_stats
            .get(&null_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<u64>()),
        Some(1)
    );

    // The same mask a nullable shredded parent introduces can hide both extrema.
    let masked = mask(get_item("id", root()), get_item("visible", root())).bind(file.dtype())?;
    let bounds = file
        .expression_stats(&masked)
        .await?
        .vortex_expect("masked bounds");
    assert_eq!(bounds.get(&min_agg), id_stats.get(&min_agg).into_inexact());
    assert_eq!(bounds.get(&max_agg), id_stats.get(&max_agg).into_inexact());
    assert!(bounds.get(&null_agg).is_absent());
    assert!(
        bounds
            .iter()
            .map(|stat| stat.aggregate_fn())
            .eq(id_stats.iter().map(|stat| stat.aggregate_fn()))
    );

    // Widening cast `cast(id, i64)` preserves exact min/max/null_count.
    let id_i64_expr = cast(
        get_item("id", root()),
        DType::Primitive(PType::I64, Nullability::Nullable),
    )
    .bind(file.dtype())?;
    let id_i64_stats = file
        .expression_stats(&id_i64_expr)
        .await?
        .vortex_expect("casted id stats");
    assert_eq!(
        id_i64_stats
            .get(&max_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i64>()),
        Some(30)
    );

    // Nested struct field `nested.ts`.
    let ts_expr = get_item("ts", get_item("nested", root())).bind(file.dtype())?;
    let ts_stats = file
        .expression_stats(&ts_expr)
        .await?
        .vortex_expect("nested.ts stats");
    assert_eq!(
        ts_stats
            .get(&min_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i64>()),
        Some(100)
    );
    assert_eq!(
        ts_stats
            .get(&max_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i64>()),
        Some(900)
    );
    assert_eq!(
        ts_stats
            .get(&null_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<u64>()),
        Some(1)
    );

    // Whole-file pruning via 1-row zones_0 (prunes out-of-range, keeps in-range).
    let out_of_range =
        lt(get_item("ts", get_item("nested", root())), lit(100i64)).bind(file.dtype())?;
    assert!(file.can_prune_bound_async(&out_of_range).await?);

    let in_range =
        gt_eq(get_item("ts", get_item("nested", root())), lit(500i64)).bind(file.dtype())?;
    assert!(!file.can_prune_bound_async(&in_range).await?);

    // Standard single-zone-map `vortex.zoned` file (no whole-column map): `expression_stats`
    // rolls up the multi-row zone table automatically.
    let mut single_zone_buf = ByteBufferMut::empty();
    let single_zone_strategy = crate::strategy::WriteStrategyBuilder::from_session(&session)
        .with_row_block_size(2)
        .build();
    session
        .write_options()
        .with_strategy(single_zone_strategy)
        .exclude_legacy_statistics()
        .write(&mut single_zone_buf, array.to_array_stream())
        .await?;
    let single_zone_file = session.open_options().open_buffer(single_zone_buf)?;
    let rolled_ts_stats = single_zone_file
        .expression_stats(&ts_expr)
        .await?
        .vortex_expect("rolled-up nested.ts stats");
    assert_eq!(
        rolled_ts_stats
            .get(&min_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i64>()),
        Some(100)
    );
    assert_eq!(
        rolled_ts_stats
            .get(&max_agg)
            .as_exact()
            .and_then(|s| s.as_primitive().as_::<i64>()),
        Some(900)
    );
    Ok(())
}

#[rstest]
#[case::embedded_dtype(false)]
#[case::external_dtype(true)]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_segment_ordering_zonemaps_after_data(
    #[case] exclude_dtype: bool,
) -> VortexResult<()> {
    // Create a multi-column struct with enough rows to produce zone maps.
    let n = 100_000;
    let values: Vec<&str> = (0..n).map(|i| ["alpha", "beta", "gamma"][i % 3]).collect();
    let strings = VarBinArray::from(values).into_array();
    let numbers = PrimitiveArray::from_iter(0..n as i32).into_array();
    let floats = PrimitiveArray::from_iter((0..n).map(|i| i as f64 * 0.1)).into_array();

    let st = StructArray::from_fields(&[
        ("strings", strings),
        ("numbers", numbers),
        ("floats", floats),
    ])?;
    let dtype = st.dtype().clone();

    let mut buf = ByteBufferMut::empty();
    let mut options = SESSION.write_options();
    if exclude_dtype {
        options = options.exclude_dtype();
    }
    let summary = options
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;

    let footer = summary.footer();
    let segment_specs = footer.segment_map();
    let root = footer.layout();

    // Find all zoned layouts and verify data segments come before zone map segments.
    fn check_zoned_ordering(layout: &dyn DynLayout, segment_specs: &[SegmentSpec]) {
        if layout.is::<Zoned>() || layout.is::<LegacyStats>() {
            // child 0 = data, child 1 = zones
            let data_offsets =
                collect_segment_offsets(layout.slot(0).unwrap().unwrap().as_ref(), segment_specs);
            let zones_offsets =
                collect_segment_offsets(layout.slot(1).unwrap().unwrap().as_ref(), segment_specs);

            assert_offsets_ordered(
                &data_offsets,
                &zones_offsets,
                "zoned: data should come before zones",
            );
        }

        for child in layout.children().unwrap() {
            check_zoned_ordering(child.as_ref(), segment_specs);
        }
    }

    check_zoned_ordering(root.as_ref(), segment_specs);

    // Additionally: all zone map segments across all columns should appear after
    // all data segments across all columns.
    let mut all_data_offsets = Vec::new();
    let mut all_zones_offsets = Vec::new();

    fn collect_all_zoned(
        layout: &dyn DynLayout,
        segment_specs: &[SegmentSpec],
        all_data: &mut Vec<u64>,
        all_zones: &mut Vec<u64>,
    ) {
        if layout.is::<Zoned>() || layout.is::<LegacyStats>() {
            // child 0 = data, child 1 = zones
            all_data.extend(collect_segment_offsets(
                layout.slot(0).unwrap().unwrap().as_ref(),
                segment_specs,
            ));
            all_zones.extend(collect_segment_offsets(
                layout.slot(1).unwrap().unwrap().as_ref(),
                segment_specs,
            ));
            return;
        }
        for child in layout.children().unwrap() {
            collect_all_zoned(child.as_ref(), segment_specs, all_data, all_zones);
        }
    }

    collect_all_zoned(
        root.as_ref(),
        segment_specs,
        &mut all_data_offsets,
        &mut all_zones_offsets,
    );

    assert_offsets_ordered(
        &all_data_offsets,
        &all_zones_offsets,
        "global: all data segments should come before all zone map segments",
    );

    let segments_end = footer.segments_end().expect("valid segment ranges");
    assert!(
        all_zones_offsets
            .iter()
            .all(|offset| *offset < segments_end)
    );
    assert_eq!(buf.len() as u64, summary.size());
    let mut deserializer = crate::Footer::deserializer(
        ByteBuffer::copy_from(&buf[segments_end as usize..]),
        SESSION.clone(),
    )
    .with_size(summary.size())
    .with_some_dtype(exclude_dtype.then_some(dtype));
    let crate::footer::DeserializeStep::Done(footer) = deserializer.deserialize()? else {
        panic!("the tail after the segments must contain the footer");
    };
    let mut recovered_data_offsets = Vec::new();
    let mut recovered_zones_offsets = Vec::new();
    collect_all_zoned(
        footer.layout().as_ref(),
        footer.segment_map(),
        &mut recovered_data_offsets,
        &mut recovered_zones_offsets,
    );
    assert_eq!(recovered_data_offsets, all_data_offsets);
    assert_eq!(recovered_zones_offsets, all_zones_offsets);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_composite_predicates() -> VortexResult<()> {
    // Regression test for `can_prune` after `ScalarFnConstantRule` was removed
    // (#7575): composite falsification trees no longer constant-fold during
    // execution, so `can_prune` must read the one-row evaluated result instead
    // of requiring a `Columnar::Constant`. `Eq` is affected too: its
    // falsification is internally `or(min > lit, lit > max)`.
    let st = StructArray::from_fields(&[
        ("age", buffer![15i32, 18, 22, 25].into_array()),
        ("price", buffer![120i32, 130, 140, 150].into_array()),
    ])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    // Bare comparisons: falsified directly by min/max stats.
    assert!(file.can_prune(&gt(col("age"), lit(30)))?);
    assert!(file.can_prune_bound(&gt(col("age"), lit(30)).bind(file.dtype())?)?);
    assert!(!file.can_prune_bound(&gt(col("age"), lit(20)).bind(file.dtype())?)?);
    let other_dtype = DType::struct_(
        [("age", DType::Primitive(I32, Nullability::NonNullable))],
        Nullability::NonNullable,
    );
    assert!(
        file.can_prune_bound(&gt(col("age"), lit(30)).bind(&other_dtype)?)
            .is_err()
    );
    assert!(file.can_prune(&lt(col("price"), lit(100)))?);

    // Composite predicates whose falsifications are boolean trees.
    assert!(file.can_prune(&and(gt(col("age"), lit(30)), lt(col("price"), lit(100))))?);
    assert!(file.can_prune(&or(gt(col("age"), lit(30)), lt(col("age"), lit(10))))?);
    assert!(file.can_prune(&eq(col("age"), lit(5)))?);

    // Non-falsifiable controls: rows may match, so pruning must refuse.
    assert!(!file.can_prune(&gt(col("age"), lit(20)))?);
    assert!(!file.can_prune(&eq(col("age"), lit(18)))?);
    assert!(!file.can_prune(&and(gt(col("age"), lit(20)), gt(col("price"), lit(100))))?);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_null_predicates() -> VortexResult<()> {
    let st = StructArray::from_fields(&[
        (
            "never_null",
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), Some(3)]).into_array(),
        ),
        (
            "always_null",
            PrimitiveArray::from_option_iter::<i32, _>([None, None, None]).into_array(),
        ),
        (
            "sometimes_null",
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array(),
        ),
    ])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    assert!(file.can_prune(&is_null(col("never_null")))?);
    assert!(!file.can_prune(&is_not_null(col("never_null")))?);

    assert!(file.can_prune(&is_not_null(col("always_null")))?);
    assert!(!file.can_prune(&is_null(col("always_null")))?);

    assert!(!file.can_prune(&is_null(col("sometimes_null")))?);
    assert!(!file.can_prune(&is_not_null(col("sometimes_null")))?);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_nested_struct_field() -> VortexResult<()> {
    // Regression test for vortex-data/vortex#6389: whole-file stats now cover nested struct
    // fields, not just top-level ones, so `can_prune` should resolve `person.age`.
    let person = StructArray::from_fields(&[("age", buffer![15i32, 18, 22, 25].into_array())])?;
    let st = StructArray::try_new(
        ["person"].into(),
        vec![person.into_array()],
        4,
        Validity::NonNullable,
    )?;

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    let age = get_item("age", col("person"));
    assert!(file.can_prune(&gt(age.clone(), lit(30)))?);
    assert!(!file.can_prune(&gt(age, lit(20)))?);

    Ok(())
}

/// Whole-file pruning over a field of a nullable struct uses logical statistics: values under null
/// struct rows do not prevent pruning, and null struct rows prevent `is_null` from pruning even
/// when the stored child field has no nulls.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_nullable_struct_field() -> VortexResult<()> {
    let s = StructArray::try_new(
        ["a"].into(),
        vec![buffer![10i32, 100, 20, 200].into_array()],
        4,
        Validity::from_iter([true, false, true, false]),
    )?;
    let st = StructArray::try_new(["s"].into(), vec![s.into_array()], 4, Validity::NonNullable)?;

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .write(&mut buf, st.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    let s_a = get_item("a", col("s"));
    assert!(file.can_prune(&gt(s_a.clone(), lit(50)))?);
    assert!(!file.can_prune(&gt(s_a.clone(), lit(15)))?);
    assert!(!file.can_prune(&is_null(s_a))?);

    Ok(())
}

async fn scan_matching(file: &VortexFile, predicate: Expression) -> VortexResult<ArrayRef> {
    file.scan()?
        .with_filter(bind_scan_expr(file, predicate))
        .into_array_stream()?
        .read_all()
        .await
}

/// Only the second `request` has its own statistics entry. The first inherits nullability from
/// `outer` when read, so checking the expression's type cannot tell the two apart.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_duplicate_struct_names() -> VortexResult<()> {
    let request = |validity| {
        StructArray::try_new(
            ["method"].into(),
            vec![VarBinViewArray::from_iter_nullable_str([Some("GET")]).into_array()],
            1,
            validity,
        )
    };
    let first = request(Validity::NonNullable)?;
    let literal = Scalar::struct_(first.dtype().clone(), [Scalar::from("GET").into_nullable()]);
    let outer = StructArray::try_new(
        ["request", "request"].into(),
        vec![
            first.into_array(),
            request(Validity::AllInvalid)?.into_array(),
        ],
        1,
        Validity::AllValid,
    )?;
    let input = StructArray::from_fields(&[("outer", outer.into_array())])?.into_array();
    let request = get_item("request", col("outer"));
    for leaf_stats in [true, false] {
        let mut writer = SESSION
            .write_options()
            .include_nested_statistics()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()));
        if !leaf_stats {
            writer = writer.with_field_file_statistics(field_path!(outer.request.method), vec![]);
        }
        let mut buf = ByteBufferMut::empty();
        let summary = writer
            .write(&mut buf, input.clone().to_array_stream())
            .await?;
        let file = SESSION.open_options().open_buffer(buf)?;
        for stats in [summary.footer().statistics(), file.file_stats()] {
            let stats = stats.expect("nested file statistics");
            assert!(stats.get_by_path(&field_path!(outer.request)).is_none());
            assert!(
                stats
                    .get_by_path(&field_path!(outer.request.method))
                    .is_some()
            );
        }
        for (filter, expected) in [
            (eq(request.clone(), lit(literal.clone())), 1),
            (eq(get_item("method", request.clone()), lit("GET")), 1),
            (is_not_null(request.clone()), 1),
            (is_null(request.clone()), 0),
        ] {
            assert!(!file.can_prune(&filter)? || expected == 0, "{filter}");
            assert_eq!(
                scan_matching(&file, filter.clone()).await?.len(),
                expected,
                "{filter}"
            );
        }
    }
    Ok(())
}

/// A field name resolves to the first field that has it, so pruning must use that field's
/// statistics.
#[rstest]
#[case::later_all_null([Some("GET"), None], [None, None])]
#[case::later_out_of_range([Some("GET"), None], [Some("PUT"), Some("PUT")])]
#[case::first_out_of_range([Some("PUT"), Some("PUT")], [Some("GET"), None])]
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_duplicate_field_names(
    #[case] first: [Option<&str>; 2],
    #[case] later: [Option<&str>; 2],
) -> VortexResult<()> {
    let request = StructArray::try_new(
        ["method", "method"].into(),
        vec![
            VarBinViewArray::from_iter_nullable_str(first).into_array(),
            VarBinViewArray::from_iter_nullable_str(later).into_array(),
        ],
        first.len(),
        Validity::NonNullable,
    )?;
    let input = StructArray::from_fields(&[("request", request.into_array())])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .exclude_legacy_statistics()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut buf, input.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let filter = eq(get_item("method", col("request")), lit("GET"));
    let matches = first.iter().flatten().filter(|v| **v == "GET").count();

    assert_eq!(file.can_prune(&filter)?, matches == 0);
    assert_eq!(scan_matching(&file, filter).await?.len(), matches);
    Ok(())
}

async fn lower_pruning_file(values: Vec<Option<String>>) -> VortexResult<VortexFile> {
    let array = VarBinViewArray::from_iter_nullable_str(values).into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await?;
    SESSION.open_options().open_buffer(buf)
}

#[rstest]
#[case::constant_final_sigma(&[Some("ΟΣ"), None, Some("ΟΣ")], "οσα", true)]
#[case::constant_final_sigma_match(&[Some("ΟΣ"), None, Some("ΟΣ")], "ος", false)]
#[case::constant_expanding_match(&[Some("İ"), None], "i\u{307}", false)]
#[case::constant_expanding(&[Some("İ"), None], "i", true)]
#[case::shared_prefix(&[Some("Namespace-000"), Some("Namespace-001")], "namespace-007", true)]
#[case::shared_prefix_match(&[Some("Namespace-000"), Some("Namespace-001")], "namespace-001", false)]
#[case::prefix_of_max(&[Some("prefix"), Some("prefix-long")], "other", true)]
// Lowercase is not monotonic, even on ASCII input.
#[case::non_monotonic(&[Some("Z"), Some("a")], "a", false)]
#[case::uppercase_range(&[Some("A"), Some("Z")], "m", false)]
#[case::mixed_case_range(&[Some("z"), Some("K")], "k", false)]
#[case::non_ascii_divergence(&[Some("a"), Some("É")], "zzz", false)]
#[tokio::test]
async fn test_can_prune_lower_eq(
    #[case] values: &[Option<&str>],
    #[case] target: &str,
    #[case] prunable: bool,
) -> VortexResult<()> {
    let file = lower_pruning_file(values.iter().map(|v| v.map(str::to_owned)).collect()).await?;
    assert_eq!(file.can_prune(&eq(lower(root()), lit(target)))?, prunable);
    assert_eq!(file.can_prune(&eq(lit(target), lower(root())))?, prunable);
    Ok(())
}

#[tokio::test]
async fn test_can_prune_lower_range() -> VortexResult<()> {
    let file = lower_pruning_file(vec![
        Some("Namespace-000".into()),
        Some("Namespace-009".into()),
    ])
    .await?;
    assert!(file.can_prune(&lt(lower(root()), lit("namespace-000")))?);
    assert!(!file.can_prune(&lt_eq(lower(root()), lit("namespace-000")))?);
    assert!(file.can_prune(&gt(lower(root()), lit("namespace-00:")))?);
    assert!(!file.can_prune(&gt(lower(root()), lit("namespace-005")))?);
    Ok(())
}

/// Long values can have truncated min/max stats, which must not make the bounds unsound.
#[tokio::test]
async fn test_can_prune_lower_truncated_stats() -> VortexResult<()> {
    let value = "X".repeat(200);
    let file = lower_pruning_file(vec![Some(value.clone()), Some(value)]).await?;
    assert!(!file.can_prune(&eq(lower(root()), lit("x".repeat(200))))?);
    assert!(file.can_prune(&eq(lower(root()), lit("y".repeat(200))))?);
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_can_prune_three_level_nested_struct_field() -> VortexResult<()> {
    // Regression test for vortex-data/vortex#6389: whole-file stats resolve field paths at
    // arbitrary nesting depth, not just one level.
    let struct_z = StructArray::from_fields(&[("z", buffer![15i32, 18, 22, 25].into_array())])?;
    let struct_y = StructArray::try_new(
        ["y"].into(),
        vec![struct_z.into_array()],
        4,
        Validity::NonNullable,
    )?;
    let struct_x = StructArray::try_new(
        ["x"].into(),
        vec![struct_y.into_array()],
        4,
        Validity::NonNullable,
    )?;

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .include_nested_statistics()
        .write(&mut buf, struct_x.into_array().to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    let z_field = get_item("z", get_item("y", col("x")));
    assert!(file.can_prune(&gt(z_field.clone(), lit(30)))?);
    assert!(!file.can_prune(&gt(z_field, lit(20)))?);

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn repro_8166_binary_gt_all_ff_max() -> VortexResult<()> {
    use vortex_buffer::ByteBuffer;

    let mut ctx = SESSION.create_execution_ctx();

    let empty: Vec<u8> = vec![];
    let chunk0: Vec<Vec<u8>> = vec![
        vec![0x1d, 0x00],
        empty.clone(),
        vec![0x1d, 0x10, 0x9d, 0x08],
        empty.clone(),
        empty.clone(),
        empty.clone(),
        empty.clone(),
        empty.clone(),
        empty.clone(),
    ];
    let chunk1: Vec<Vec<u8>> = vec![
        empty.clone(),
        empty.clone(),
        vec![0x40],
        empty.clone(),
        empty.clone(),
        empty.clone(),
        empty.clone(),
        empty.clone(),
        vec![0x24],
        vec![0x43, 0xff],
    ];
    let mut big = vec![0xffu8; 112];
    big[89] = 0x03;
    let mut chunk2: Vec<Vec<u8>> = vec![empty.clone(); 10];
    chunk2[8] = big.clone();

    let bin = DType::Binary(Nullability::NonNullable);
    let mk_struct = |vals: Vec<Vec<u8>>| -> VortexResult<ArrayRef> {
        let yyw = VarBinArray::from_vec(vals, bin.clone()).into_array();
        Ok(StructArray::from_fields(&[("yyw", yyw)])?.into_array())
    };
    let array =
        ChunkedArray::from_iter([mk_struct(chunk0)?, mk_struct(chunk1)?, mk_struct(chunk2)?])
            .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.to_array_stream())
        .await?;

    let mut literal = vec![0x6fu8; 5];
    literal.extend(iter::repeat_n(0xffu8, 57));
    literal.push(0x98);
    assert_eq!(literal.len(), 63);

    let filter = gt(
        get_item("yyw", root()),
        lit(Scalar::binary(
            ByteBuffer::from(literal),
            Nullability::NonNullable,
        )),
    );

    let file = SESSION.open_options().open_buffer(buf)?;
    let filter = filter.bind(file.dtype())?.optimize_recursive()?;
    let result = file
        .scan()?
        .with_filter(filter)
        .into_array_stream()?
        .read_all()
        .await?;

    assert_arrays_eq!(result, mk_struct(vec![big])?, &mut ctx);
    Ok(())
}

/// The sparse values cut from a mostly-null column with runs of nulls must not keep a lazy filter
/// over its compressed validity as theirs: the writer cannot serialize it.
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn null_dominated_clustered_f32_writes() -> VortexResult<()> {
    let values = PrimitiveArray::from_option_iter(
        (0..262_144u32).map(|i| ((i / 64) % 20 == 0).then_some(i as f32)),
    );
    let st = StructArray::from_fields(&[("v", values.into_array())])?;
    let stream = st.into_array().to_array_stream();
    SESSION
        .write_options()
        .write(&mut ByteBufferMut::empty(), stream)
        .await?;
    Ok(())
}
#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn test_splits_follow_only_the_masked_fields() -> VortexResult<()> {
    // The strings chunk at a few thousand rows, and the integers fit in one chunk. The splits of
    // the integer column alone must not follow the chunks of the strings.
    const N_ROWS: usize = 40_000;
    let strings = VarBinArray::from_iter(
        (0..N_ROWS).map(|i| Some(format!("{i:0>120}"))),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let numbers = Buffer::from_iter(0..N_ROWS as i32).into_array();
    let st = StructArray::from_fields(&[("s", strings), ("n", numbers)])?.into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, st.to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(buf)?;

    let strings_only = file.splits_for(&[FieldMask::Prefix(FieldPath::from_name("s"))])?;
    let numbers_only = file.splits_for(&[FieldMask::Prefix(FieldPath::from_name("n"))])?;

    assert!(
        strings_only.len() > 1,
        "expected multiple string chunks: {strings_only:?}"
    );
    assert!(
        numbers_only.len() < strings_only.len(),
        "the splits of `n` should not follow the chunks of `s`: {numbers_only:?}"
    );

    for splits in [&strings_only, &numbers_only] {
        assert_eq!(splits.first().map(|r| r.start), Some(0));
        assert_eq!(splits.last().map(|r| r.end), Some(N_ROWS as u64));
        assert!(splits.windows(2).all(|w| w[0].end == w[1].start));
    }

    Ok(())
}

mod writer_terminal_error_tests {
    use std::future::Future;
    use std::io;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::stream::ArrayStreamAdapter;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_io::IoBuf;
    use vortex_io::VortexWrite;

    use super::SESSION;
    use crate::WriteOptionsSessionExt;

    fn make_chunk(values: &[u32]) -> VortexResult<ArrayRef> {
        Ok(
            StructArray::from_fields(&[("numbers", Buffer::copy_from(values).into_array())])?
                .into_array(),
        )
    }

    async fn expect_replayed<T>(fut: impl Future<Output = VortexResult<T>>, msg: &str) {
        let Err(err) = tokio::time::timeout(Duration::from_secs(2), fut)
            .await
            .expect("call hung after terminal error")
        else {
            panic!("expected replayed error containing {msg:?}, got Ok");
        };
        assert!(err.to_string().contains(msg), "unexpected error: {err}");
    }

    struct FailingWrite {
        write_calls: Arc<AtomicUsize>,
        message: &'static str,
    }

    impl VortexWrite for FailingWrite {
        async fn write_all<B: IoBuf>(&mut self, _buffer: B) -> io::Result<B> {
            self.write_calls.fetch_add(1, Ordering::SeqCst);
            Err(io::Error::new(io::ErrorKind::BrokenPipe, self.message))
        }

        async fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }

        async fn shutdown(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spawned(true)]
    #[tokio::test]
    async fn test_writer_push_replays_terminal_error(#[case] spawn: bool) -> VortexResult<()> {
        let chunk = make_chunk(&[1, 2, 3])?;
        let dtype = chunk.dtype().clone();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let msg = "controlled push sink failure";
        let sink = FailingWrite {
            write_calls: Arc::clone(&write_calls),
            message: msg,
        };

        let options = SESSION.write_options();
        let mut writer = if spawn {
            options.spawn_writer(sink, dtype.clone())
        } else {
            options.writer(sink, dtype.clone())
        };
        let mut first_err = None;
        // `bounded(1)` plus `futures::select!` branch order can let the first push buffer before
        // the writer task polls the failing sink, so push until the terminal error surfaces.
        for _ in 0..4 {
            if let Err(err) = writer.push(chunk.clone()).await {
                first_err = Some(err);
                break;
            }
        }
        assert!(
            first_err
                .expect("expected sink failure")
                .to_string()
                .contains(msg)
        );
        let calls_after_failure = write_calls.load(Ordering::SeqCst);

        expect_replayed(writer.push(chunk.clone()), msg).await;
        assert_eq!(write_calls.load(Ordering::SeqCst), calls_after_failure);

        let stream = ArrayStreamExt::boxed(ArrayStreamAdapter::new(
            dtype,
            futures::stream::iter(vec![Ok(chunk)]),
        ));
        expect_replayed(writer.push_stream(stream), msg).await;
        assert_eq!(write_calls.load(Ordering::SeqCst), calls_after_failure);

        expect_replayed(writer.finish(), msg).await;
        assert_eq!(write_calls.load(Ordering::SeqCst), calls_after_failure);
        Ok(())
    }
}

#[tokio::test]
async fn test_narrowing_cast_filter_over_row_subset() -> VortexResult<()> {
    let n = 64u64;
    let ints: Vec<i64> = (0..n as i64)
        .map(|i| if i < 32 { i } else { 5_000_000_000 + i })
        .collect();
    let table = StructArray::from_fields(&[("a", PrimitiveArray::from_iter(ints).into_array())])?
        .into_array();

    let filter = eq(
        cast(col("a"), DType::Primitive(I32, Nullability::NonNullable)),
        lit(5i32),
    );

    for with_file_stats in [true, false] {
        let mut buf = ByteBufferMut::empty();
        let mut options = SESSION.write_options();
        if !with_file_stats {
            options = options.with_file_statistics(Vec::new());
        }
        options
            .with_strategy(
                crate::WriteStrategyBuilder::from_session(&SESSION)
                    .with_row_block_size(16)
                    .with_data_block_target_bytes(None)
                    .build(),
            )
            .write(&mut buf, table.to_array_stream())
            .await?;
        let file = SESSION.open_options().open_buffer(buf)?;
        let bound = filter.bind(file.dtype())?.optimize_recursive()?;
        let projection = col("a").bind(file.dtype())?.optimize_recursive()?;

        let in_range = file
            .scan()?
            .with_filter(bound.clone())
            .with_projection(projection.clone())
            .with_row_range(0..32)
            .into_array_stream()?
            .read_all()
            .await?
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(in_range.as_slice::<i64>(), &[5]);

        let indices = StrictSortedBuffer::try_new(Buffer::from_iter([3u64, 5, 9]))?;
        let by_indices = file
            .scan()?
            .with_filter(bound.clone())
            .with_projection(projection.clone())
            .with_row_indices(indices)
            .into_array_stream()?
            .read_all()
            .await?
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(by_indices.as_slice::<i64>(), &[5]);

        let overflow_err = file
            .scan()?
            .with_filter(bound)
            .with_projection(projection)
            .with_row_range(32..64)
            .into_array_stream()?
            .read_all()
            .await
            .expect_err("selecting overflowing rows must still fail the narrowing cast");
        assert!(
            overflow_err
                .to_string()
                .contains("Cannot cast 5000000032i64 to i32"),
            "unexpected error: {overflow_err}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_fallible_cast_does_not_shortcut_nan_count_satisfier() -> VortexResult<()> {
    let table =
        StructArray::from_fields(&[("f", PrimitiveArray::from_iter([f64::NAN; 16]).into_array())])?
            .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, table.to_array_stream())
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;

    let filter = is_nan(cast(
        cast(col("f"), DType::Primitive(I32, Nullability::NonNullable)),
        DType::Primitive(PType::F64, Nullability::NonNullable),
    ));
    let bound = filter.bind(file.dtype())?.optimize_recursive()?;
    let err = file
        .scan()?
        .with_filter(bound)
        .into_array_stream()?
        .read_all()
        .await
        .expect_err("is_nan over fallible float-to-int cast must not shortcut via NaNCount");
    assert!(
        err.to_string().contains("Cannot cast f64 to i32"),
        "unexpected error: {err}"
    );
    Ok(())
}
