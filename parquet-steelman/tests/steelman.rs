// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integration tests for `parquet-steelman`.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::tests_outside_test_module)]

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef;
use arrow_array::BinaryArray;
use arrow_array::BinaryViewArray;
use arrow_array::BooleanArray;
use arrow_array::Date32Array;
use arrow_array::Decimal128Array;
use arrow_array::DictionaryArray;
use arrow_array::FixedSizeBinaryArray;
use arrow_array::FixedSizeListArray;
use arrow_array::Float32Array;
use arrow_array::Float64Array;
use arrow_array::Int8Array;
use arrow_array::Int16Array;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::LargeBinaryArray;
use arrow_array::LargeStringArray;
use arrow_array::ListArray;
use arrow_array::MapArray;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::StructArray;
use arrow_array::TimestampMicrosecondArray;
use arrow_array::UInt8Array;
use arrow_array::UInt16Array;
use arrow_array::UInt32Array;
use arrow_array::UInt64Array;
use arrow_array::builder::Int64Builder;
use arrow_array::builder::ListBuilder;
use arrow_array::builder::MapBuilder;
use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::types::Float64Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::TimeUnit;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ArrowReaderMetadata;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::basic::Encoding;
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::properties::EnabledStatistics;
use parquet::file::properties::WriterVersion;
use parquet_steelman::CompressionProfile;
use parquet_steelman::FAST_DATA_PAGE_ROW_COUNT_LIMIT;
use parquet_steelman::FAST_DATA_PAGE_SIZE_LIMIT;
use parquet_steelman::Result;
use parquet_steelman::RowOrder;
use parquet_steelman::SteelmanOptions;
use parquet_steelman::SteelmanWriter;
use parquet_steelman::learn_sort_columns;
use parquet_steelman::sort_batches_for_compression;
use parquet_steelman::write_parquet_async;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;

fn read_all_batches(bytes: Bytes) -> Result<Vec<RecordBatch>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?.build()?;
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(batches)
}

fn read_all_batches_with_view_types(bytes: Bytes) -> Result<Vec<RecordBatch>> {
    let metadata = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::default())?;
    let view_schema = Arc::new(Schema::new_with_metadata(
        metadata
            .schema()
            .fields()
            .iter()
            .map(|field| {
                let data_type = match field.data_type() {
                    DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
                    DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
                    other => other.clone(),
                };
                field.as_ref().clone().with_data_type(data_type)
            })
            .collect::<Vec<_>>(),
        metadata.schema().metadata().clone(),
    ));
    let metadata = ArrowReaderMetadata::try_new(
        Arc::clone(metadata.metadata()),
        ArrowReaderOptions::new().with_schema(view_schema),
    )?;
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, metadata).build()?;
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(batches)
}

fn build_diverse_batch(rows: usize) -> Result<RecordBatch> {
    let mut rng = StdRng::seed_from_u64(42);

    let i8_col = Int8Array::from_iter((0..rows).map(|i| (i % 7 != 0).then_some((i % 120) as i8)));
    let i16_col = Int16Array::from_iter_values((0..rows).map(|i| (i * 3) as i16));
    let i32_col = Int32Array::from_iter_values((0..rows).map(|i| i as i32));
    let i64_mono = Int64Array::from_iter_values((0..rows).map(|i| 1_700_000_000 + (i as i64) * 5));
    let i64_rand = Int64Array::from_iter_values((0..rows).map(|_| rng.random::<i64>()));
    let u8_col = UInt8Array::from_iter_values((0..rows).map(|i| (i % 251) as u8));
    let u16_col = UInt16Array::from_iter_values((0..rows).map(|i| (i % 1000) as u16));
    let u32_col = UInt32Array::from_iter_values((0..rows).map(|i| i as u32));
    let u64_col = UInt64Array::from_iter_values((0..rows).map(|_| rng.random::<u64>()));

    let f32_col = Float32Array::from_iter((0..rows).map(|i| match i % 10 {
        0 => None,
        1 => Some(f32::NAN),
        2 => Some(-0.0_f32),
        3 => Some(0.0_f32),
        4 => Some(f32::INFINITY),
        5 => Some(f32::NEG_INFINITY),
        _ => Some(rng.random::<f32>() * 1_000.0),
    }));
    let f64_col = Float64Array::from_iter((0..rows).map(|i| match i % 11 {
        0 => None,
        1 => Some(f64::NAN),
        2 => Some(-0.0_f64),
        3 => Some(0.0_f64),
        4 => Some(f64::INFINITY),
        5 => Some(f64::NEG_INFINITY),
        _ => Some(rng.random::<f64>() * 1e6),
    }));

    let bool_col = BooleanArray::from_iter((0..rows).map(|i| (i % 9 != 0).then_some(i % 3 == 0)));
    let utf8_col = StringArray::from_iter((0..rows).map(|i| {
        (i % 13 != 0).then(|| format!("https://example.org/catalog/item/{:06}/detail", i / 2))
    }));
    let large_utf8 = LargeStringArray::from_iter_values((0..rows).map(|i| {
        let categories = ["alpha", "beta", "gamma", "delta"];
        categories[i % categories.len()]
    }));
    let utf8_view =
        StringViewArray::from_iter((0..rows).map(|i| {
            (i % 5 != 0).then(|| format!("short_or_longer_view_payload_value_{}", i % 64))
        }));
    let binary_col = BinaryArray::from_iter(
        (0..rows)
            .map(|i| (i % 8 != 0).then(|| format!("bin-prefix-{:04}-payload", i).into_bytes())),
    );
    let large_binary = LargeBinaryArray::from_iter_values(
        (0..rows).map(|i| vec![(i % 256) as u8, ((i * 7) % 256) as u8, 0xAA, 0xBB]),
    );
    let binary_view = BinaryViewArray::from_iter(
        (0..rows).map(|i| (i % 6 != 0).then(|| format!("bview_{:016x}", i % 32).into_bytes())),
    );
    let fixed_bin = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        (0..rows).map(|i| (i % 17 != 0).then_some([0u8, 0, 0, 0, (i % 16) as u8, 1, 2, 3])),
        8,
    )?;

    let dec128 = Decimal128Array::from_iter(
        (0..rows).map(|i| (i % 10 != 0).then_some((i as i128) * 100 - 50_000)),
    )
    .with_precision_and_scale(18, 4)?;

    let date32 = Date32Array::from_iter_values((0..rows).map(|i| 19_000 + (i / 10) as i32));
    let ts_us = TimestampMicrosecondArray::from_iter_values(
        (0..rows).map(|i| 1_700_000_000_000_000 + (i as i64) * 1_000),
    )
    .with_timezone("UTC");

    let dict_keys = Int32Array::from_iter_values((0..rows).map(|i| (i % 4) as i32));
    let dict_vals = StringArray::from(vec!["red", "green", "blue", "yellow"]);
    let dict_col = DictionaryArray::<Int32Type>::try_new(dict_keys, Arc::new(dict_vals))?;

    let all_null = Int64Array::from(vec![None; rows]);

    // Nested Struct
    let struct_fields = Fields::from(vec![
        Field::new("s_int", DataType::Int64, true),
        Field::new("s_str", DataType::Utf8, true),
    ]);
    let s_int = Arc::new(Int64Array::from_iter(
        (0..rows).map(|i| (i % 4 != 0).then_some(i as i64)),
    )) as ArrayRef;
    let s_str = Arc::new(StringArray::from_iter(
        (0..rows).map(|i| (i % 3 != 0).then(|| format!("nested_{}", i % 16))),
    )) as ArrayRef;
    let struct_col = StructArray::try_new(struct_fields.clone(), vec![s_int, s_str], None)?;

    // Nested List<Int64>
    let mut list_builder = ListBuilder::new(Int64Builder::new());
    for row in 0..rows {
        if row % 7 == 0 {
            list_builder.append_null();
        } else {
            for elem in 0..(row % 4) {
                list_builder.values().append_value((row * 10 + elem) as i64);
            }
            list_builder.append(true);
        }
    }
    let list_col: ListArray = list_builder.finish();

    // FixedSizeList<Int32, 2>
    let fsl_values = Int32Array::from_iter_values((0..rows * 2).map(|i| i as i32));
    let fsl_field = Arc::new(Field::new("item", DataType::Int32, false));
    let fsl_col =
        FixedSizeListArray::try_new(Arc::clone(&fsl_field), 2, Arc::new(fsl_values), None)?;

    // Map<Utf8, Int64>
    let mut map_builder = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    for row in 0..rows {
        map_builder.keys().append_value(format!("k{}", row % 5));
        map_builder.values().append_value(row as i64);
        map_builder.append(true)?;
    }
    let map_col: MapArray = map_builder.finish();

    let schema = Arc::new(Schema::new(vec![
        Field::new("i8", DataType::Int8, true),
        Field::new("i16", DataType::Int16, false),
        Field::new("i32", DataType::Int32, false),
        Field::new("i64_mono", DataType::Int64, false),
        Field::new("i64_rand", DataType::Int64, false),
        Field::new("u8", DataType::UInt8, false),
        Field::new("u16", DataType::UInt16, false),
        Field::new("u32", DataType::UInt32, false),
        Field::new("u64", DataType::UInt64, false),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("bool", DataType::Boolean, true),
        Field::new("utf8", DataType::Utf8, true),
        Field::new("large_utf8", DataType::LargeUtf8, false),
        Field::new("utf8_view", DataType::Utf8View, true),
        Field::new("binary", DataType::Binary, true),
        Field::new("large_binary", DataType::LargeBinary, false),
        Field::new("binary_view", DataType::BinaryView, true),
        Field::new("fixed_bin", DataType::FixedSizeBinary(8), true),
        Field::new("dec128", DataType::Decimal128(18, 4), true),
        Field::new("date32", DataType::Date32, false),
        Field::new(
            "ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new(
            "dict_str",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        ),
        Field::new("all_null", DataType::Int64, true),
        Field::new("nested_struct", DataType::Struct(struct_fields), false),
        Field::new(
            "nested_list",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
        Field::new("nested_fsl", DataType::FixedSizeList(fsl_field, 2), false),
        Field::new("nested_map", map_col.data_type().clone(), false),
    ]));

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(i8_col),
            Arc::new(i16_col),
            Arc::new(i32_col),
            Arc::new(i64_mono),
            Arc::new(i64_rand),
            Arc::new(u8_col),
            Arc::new(u16_col),
            Arc::new(u32_col),
            Arc::new(u64_col),
            Arc::new(f32_col),
            Arc::new(f64_col),
            Arc::new(bool_col),
            Arc::new(utf8_col),
            Arc::new(large_utf8),
            Arc::new(utf8_view),
            Arc::new(binary_col),
            Arc::new(large_binary),
            Arc::new(binary_view),
            Arc::new(fixed_bin),
            Arc::new(dec128),
            Arc::new(date32),
            Arc::new(ts_us),
            Arc::new(dict_col),
            Arc::new(all_null),
            Arc::new(struct_col),
            Arc::new(list_col),
            Arc::new(fsl_col),
            Arc::new(map_col),
        ],
    )?;
    Ok(batch)
}

#[rstest]
#[case::fast_v1(CompressionProfile::Fast, WriterVersion::PARQUET_1_0)]
#[case::fast_v2(CompressionProfile::Fast, WriterVersion::PARQUET_2_0)]
#[case::compact_v1(CompressionProfile::Compact, WriterVersion::PARQUET_1_0)]
#[case::compact_v2(CompressionProfile::Compact, WriterVersion::PARQUET_2_0)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_roundtrip_all_arrow_types_preserve_order(
    #[case] profile: CompressionProfile,
    #[case] version: WriterVersion,
) -> Result<()> {
    let batch = build_diverse_batch(1_200)?;
    let schema = batch.schema();
    let split = vec![batch.slice(0, 500), batch.slice(500, 700)];

    let options = match profile {
        CompressionProfile::Fast => SteelmanOptions::fast(),
        CompressionProfile::Compact => SteelmanOptions::compact(),
    }
    .with_writer_version(version)
    .with_max_row_group_row_count(600);

    let writer = SteelmanWriter::new(options)?;
    let mut buf = Vec::new();
    let report = writer
        .write_to_vec(Arc::clone(&schema), split, &mut buf)
        .await?;

    assert_eq!(report.bytes_written, buf.len());
    assert_eq!(report.row_groups.len(), 2);
    assert_eq!(report.row_groups[0].num_rows, 600);
    assert_eq!(report.row_groups[1].num_rows, 600);

    let bytes = Bytes::from(buf);
    let read = read_all_batches(bytes.clone())?;
    let actual = arrow_select::concat::concat_batches(&schema, &read)?;

    // Exact column-by-column equality (including float bit patterns for NaN and -0.0).
    assert_eq!(actual.num_rows(), batch.num_rows());
    assert_eq!(actual.num_columns(), batch.num_columns());
    for col_idx in 0..batch.num_columns() {
        let name = schema.field(col_idx).name();
        let expected_col = batch.column(col_idx);
        let actual_col = actual.column(col_idx);
        match expected_col.data_type() {
            DataType::Float32 => {
                let exp = expected_col.as_primitive::<Float32Type>();
                let act = actual_col.as_primitive::<Float32Type>();
                assert_eq!(exp.nulls(), act.nulls(), "nulls mismatch on {name}");
                for i in 0..exp.len() {
                    if exp.is_valid(i) {
                        assert_eq!(
                            exp.value(i).to_bits(),
                            act.value(i).to_bits(),
                            "f32 bit mismatch at row {i} on {name}"
                        );
                    }
                }
            }
            DataType::Float64 => {
                let exp = expected_col.as_primitive::<Float64Type>();
                let act = actual_col.as_primitive::<Float64Type>();
                assert_eq!(exp.nulls(), act.nulls(), "nulls mismatch on {name}");
                for i in 0..exp.len() {
                    if exp.is_valid(i) {
                        assert_eq!(
                            exp.value(i).to_bits(),
                            act.value(i).to_bits(),
                            "f64 bit mismatch at row {i} on {name}"
                        );
                    }
                }
            }
            _ => assert_eq!(actual_col, expected_col, "mismatch on column {name}"),
        }
    }

    // Also verify reading with view-type schema projection (matching compress-bench).
    let view_batches = read_all_batches_with_view_types(bytes)?;
    let total_view_rows: usize = view_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_view_rows, batch.num_rows());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_fast_profile_guardrails_and_page_index() -> Result<()> {
    let rows = 65_000usize;
    let ints = Int64Array::from_iter_values(0..rows as i64);
    let strs = StringArray::from_iter_values((0..rows).map(|i| format!("category_{}", i % 50)));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("cat", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ints), Arc::new(strs)])?;

    let options = SteelmanOptions::fast();
    let mut buf = Vec::new();
    let report = write_parquet_async(Arc::clone(&schema), vec![batch], &options, &mut buf).await?;

    assert_eq!(report.row_groups.len(), 1);
    for recipe in &report.row_groups[0].column_recipes {
        assert_eq!(recipe.statistics_enabled, EnabledStatistics::Page);
        assert_eq!(
            recipe.data_page_row_count_limit,
            FAST_DATA_PAGE_ROW_COUNT_LIMIT
        );
        assert_eq!(recipe.data_page_size_limit, FAST_DATA_PAGE_SIZE_LIMIT);
    }

    // Verify page index (both column index and offset index) is present and readable.
    let bytes = Bytes::from(buf);
    let reader_opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
    let meta = ArrowReaderMetadata::load(&bytes, reader_opts)?;
    let page_index = meta.metadata().page_index().expect("page index present");
    assert!(page_index.has_column_indexes());
    assert!(page_index.has_offset_indexes());

    // 65,000 rows with 20,000-row page limit should produce >= 3 pages per column.
    let offset_idx = page_index
        .offset_index(0, 0)
        .expect("offset index for col 0");
    assert!(
        offset_idx.page_locations().len() >= 3,
        "expected >= 3 pages for 65,000 rows, got {}",
        offset_idx.page_locations().len()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_fast_profile_adaptive_dictionary_and_encodings() -> Result<()> {
    let rows = 20_000usize;
    let mut rng = StdRng::seed_from_u64(123);

    // 1. Medium-NDV string column whose dictionary exceeds 64 KiB (2,000 varied ~72B strings
    //    sampled randomly 10x each -> Steelman adapts dict limit > 64 KiB and keeps dictionary!).
    let vocab: Vec<String> = (0..2_000)
        .map(|idx| {
            let part0: u64 = rng.random();
            let part1: u64 = rng.random();
            let part2: u64 = rng.random();
            format!("{part0:016x}-{part1:016x}-{part2:016x}-item-{idx:04}")
        })
        .collect();
    let med_dict_strings = StringArray::from_iter_values(
        (0..rows).map(|_| vocab[rng.random_range(0..vocab.len())].as_str()),
    );

    // 2. Unique high-NDV strings with shared prefix -> dict disabled, DELTA_BYTE_ARRAY chosen.
    let prefixed_unique = StringArray::from_iter_values((0..rows).map(|i| {
        format!("https://cdn.example.com/assets/2026/12/region-us-east-1/obj-{i:08}.parquet")
    }));

    // 3. Monotonic timestamps -> dict disabled, DELTA_BINARY_PACKED chosen.
    let mono_ts = Int64Array::from_iter_values((0..rows).map(|i| 1_700_000_000 + (i as i64) * 7));

    // 4. Random wide Int64 -> dict disabled, NOT DELTA_BINARY_PACKED.
    let rand_i64 = Int64Array::from_iter_values((0..rows).map(|_| rng.random::<i64>()));

    // 5. Continuous scientific floats -> dict disabled, BYTE_STREAM_SPLIT chosen.
    let floats = Float64Array::from_iter_values((0..rows).map(|i| (i as f64) * 0.123_456_7 + 1.0));

    // 6. Skewed small-span Int32 (like Bimbo/statpopgen) -> BYTE_STREAM_SPLIT beats DICT/PLAIN.
    let small_span_i32 = Int32Array::from_iter_values((0..rows).map(|_| {
        let roll: u32 = rng.random_range(0..100);
        if roll < 80 {
            rng.random_range(0..16)
        } else {
            rng.random_range(16..240)
        }
    }));

    // 7. Repeated currency doubles (like Bimbo:Venta_hoy) -> avoids blind BSS blow-up.
    let prices: Vec<f64> = (0..64)
        .map(|i| ((i as f64) * 1.37 + 0.99).round() * 0.25 + 10.0)
        .collect();
    let repeated_doubles = Float64Array::from_iter_values(
        (0..rows).map(|_| prices[rng.random_range(0..prices.len())]),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("med_dict", DataType::Utf8, false),
        Field::new("prefixed_unique", DataType::Utf8, false),
        Field::new("mono_ts", DataType::Int64, false),
        Field::new("rand_i64", DataType::Int64, false),
        Field::new("floats", DataType::Float64, false),
        Field::new("small_span_i32", DataType::Int32, false),
        Field::new("repeated_doubles", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(med_dict_strings),
            Arc::new(prefixed_unique),
            Arc::new(mono_ts),
            Arc::new(rand_i64),
            Arc::new(floats),
            Arc::new(small_span_i32),
            Arc::new(repeated_doubles),
        ],
    )?;

    let mut buf = Vec::new();
    let report = write_parquet_async(
        Arc::clone(&schema),
        vec![batch],
        &SteelmanOptions::fast(),
        &mut buf,
    )
    .await?;
    let recipes = &report.row_groups[0].column_recipes;

    assert!(
        recipes[0].dictionary_enabled && recipes[0].dictionary_page_size_limit > 64 * 1024,
        "expected adaptive dict > 64 KiB for med_dict, got {:?}",
        recipes[0]
    );
    assert!(
        !recipes[1].dictionary_enabled && recipes[1].encoding == Encoding::DELTA_BYTE_ARRAY,
        "expected non-dict DELTA_BYTE_ARRAY for prefixed_unique, got {:?}",
        recipes[1]
    );
    assert!(
        !recipes[2].dictionary_enabled && recipes[2].encoding == Encoding::DELTA_BINARY_PACKED,
        "expected non-dict DELTA_BINARY_PACKED for mono_ts, got {:?}",
        recipes[2]
    );
    assert!(
        !recipes[3].dictionary_enabled && recipes[3].encoding != Encoding::DELTA_BINARY_PACKED,
        "expected wide random ints to avoid DELTA_BINARY_PACKED, got {:?}",
        recipes[3]
    );
    assert!(
        !recipes[4].dictionary_enabled && recipes[4].encoding == Encoding::BYTE_STREAM_SPLIT,
        "expected non-dict BYTE_STREAM_SPLIT for floats, got {:?}",
        recipes[4]
    );
    assert!(
        !recipes[5].dictionary_enabled && recipes[5].encoding == Encoding::BYTE_STREAM_SPLIT,
        "expected BYTE_STREAM_SPLIT to win on skewed small-span i32, got {:?}",
        recipes[5]
    );
    assert!(
        recipes[6].dictionary_enabled || recipes[6].encoding != Encoding::BYTE_STREAM_SPLIT,
        "expected repeated currency doubles to avoid blind BSS blow-up, got {:?}",
        recipes[6]
    );

    // Verify metadata confirms med_dict actually stayed dictionary encoded without fallback.
    let meta = ArrowReaderMetadata::load(&Bytes::from(buf), ArrowReaderOptions::default())?;
    let col0_meta = meta.metadata().row_group(0).column(0);
    assert!(
        col0_meta.dictionary_page_offset().is_some(),
        "med_dict should retain its dictionary page"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_empty_and_all_null_batches() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Utf8, true),
    ]));

    // 1. Zero batches.
    let mut empty_buf = Vec::new();
    let empty_report = write_parquet_async(
        Arc::clone(&schema),
        Vec::new(),
        &SteelmanOptions::fast(),
        &mut empty_buf,
    )
    .await?;
    assert_eq!(empty_report.row_groups.len(), 0);
    let read_empty = read_all_batches(Bytes::from(empty_buf))?;
    assert!(read_empty.is_empty());

    // 2. All-null batch in both Fast and Compact.
    let null_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![None; 256])),
            Arc::new(StringArray::from(vec![Option::<&str>::None; 256])),
        ],
    )?;
    for options in [SteelmanOptions::fast(), SteelmanOptions::compact()] {
        let mut buf = Vec::new();
        write_parquet_async(
            Arc::clone(&schema),
            vec![null_batch.clone()],
            &options,
            &mut buf,
        )
        .await?;
        let read = read_all_batches(Bytes::from(buf))?;
        let actual = arrow_select::concat::concat_batches(&schema, &read)?;
        assert_eq!(actual, null_batch);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_learned_sort_multiset_equality_and_size_reduction() -> Result<()> {
    let rows = 10_000usize;
    let mut rng = StdRng::seed_from_u64(99);

    let countries = ["US", "DE", "JP", "GB", "FR", "CA", "BR", "AU"];
    let categories = [
        "books", "music", "tech", "home", "sports", "food", "auto", "art", "toys", "health",
    ];
    let mut country_vals = Vec::with_capacity(rows);
    let mut country_dup_vals = Vec::with_capacity(rows);
    let mut cat_vals = Vec::with_capacity(rows);
    let mut const_vals = Vec::with_capacity(rows);
    let mut metric_vals = Vec::with_capacity(rows);

    for _ in 0..rows {
        let country_idx = rng.random_range(0..countries.len());
        let cat_idx = rng.random_range(0..categories.len());
        country_vals.push(countries[country_idx]);
        // 100% correlated with country: learn_sort_columns should skip this redundant column.
        country_dup_vals.push(format!("code_{country_idx}"));
        cat_vals.push(categories[cat_idx]);
        const_vals.push(42i64);
        metric_vals.push(rng.random_range(0..10_000i64));
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("country", DataType::Utf8, false),
        Field::new("country_code", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("constant", DataType::Int64, false),
        Field::new("metric", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(country_vals)),
            Arc::new(StringArray::from(country_dup_vals)),
            Arc::new(StringArray::from(cat_vals)),
            Arc::new(Int64Array::from(const_vals)),
            Arc::new(Int64Array::from(metric_vals)),
        ],
    )?;

    let learned = learn_sort_columns(std::slice::from_ref(&batch));
    assert!(!learned.is_empty(), "should find low-NDV sort keys");
    assert!(
        !learned.iter().any(|spec| spec.column_name == "constant"),
        "constant column should not be selected: {learned:?}"
    );
    // Country and country_code are 1-to-1 correlated; at most one should be selected.
    let country_keys = learned
        .iter()
        .filter(|spec| spec.column_name == "country" || spec.column_name == "country_code")
        .count();
    assert_eq!(
        country_keys, 1,
        "correlated duplicate key should be skipped: {learned:?}"
    );

    // Standalone helper preserves exact row multiset.
    let sorted_batches = sort_batches_for_compression(std::slice::from_ref(&batch))?;
    let sorted_concat = arrow_select::concat::concat_batches(&schema, &sorted_batches)?;
    assert_eq!(row_multiset(&batch), row_multiset(&sorted_concat));

    // LearnedSort writer preserves row multiset AND shrinks output vs Preserve.
    let mut unsorted_buf = Vec::new();
    let unsorted_report = write_parquet_async(
        Arc::clone(&schema),
        vec![batch.clone()],
        &SteelmanOptions::fast().with_row_order(RowOrder::Preserve),
        &mut unsorted_buf,
    )
    .await?;

    let mut sorted_buf = Vec::new();
    let sorted_report = write_parquet_async(
        Arc::clone(&schema),
        vec![batch.clone()],
        &SteelmanOptions::fast().with_row_order(RowOrder::LearnedSort),
        &mut sorted_buf,
    )
    .await?;

    assert!(
        !sorted_report.row_groups[0].sort_columns.is_empty(),
        "report should record learned sort columns"
    );
    assert!(
        sorted_report.bytes_written < unsorted_report.bytes_written,
        "expected LearnedSort ({}) to be smaller than Preserve ({})",
        sorted_report.bytes_written,
        unsorted_report.bytes_written
    );

    let decoded_sorted = read_all_batches(Bytes::from(sorted_buf))?;
    let decoded_concat = arrow_select::concat::concat_batches(&schema, &decoded_sorted)?;
    assert_eq!(row_multiset(&batch), row_multiset(&decoded_concat));
    Ok(())
}

#[test]
fn test_learned_sort_falls_back_when_no_low_ndv_key_helps() -> Result<()> {
    let rows = 2_000usize;
    let mut rng = StdRng::seed_from_u64(7);

    // All-unique high-cardinality columns -> should fall back to empty sort spec.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Float64, false),
    ]));
    let unique_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|_| rng.random::<i64>()),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|_| rng.random::<f64>()),
            )),
        ],
    )?;
    assert!(learn_sort_columns(std::slice::from_ref(&unique_batch)).is_empty());

    // Already clustered/sorted low-NDV column -> should also fall back to empty sort spec.
    let already_sorted_schema = Arc::new(Schema::new(vec![
        Field::new("bucket", DataType::Int32, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let already_sorted = RecordBatch::try_new(
        Arc::clone(&already_sorted_schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|i| (i / 250) as i32),
            )),
            Arc::new(Int64Array::from_iter_values(0..rows as i64)),
        ],
    )?;
    assert!(learn_sort_columns(&[already_sorted]).is_empty());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_per_row_group_recipe_adaptation() -> Result<()> {
    // Row group 0: 8 wide random 64-bit IDs sampled randomly -> dictionary wins clearly.
    // Row group 1: unique monotonic integers -> non-dictionary DELTA_BINARY_PACKED.
    let mut rng = StdRng::seed_from_u64(55);
    let wide_ids: Vec<i64> = (0..8).map(|_| rng.random::<i64>()).collect();
    let schema = Arc::new(Schema::new(vec![Field::new("val", DataType::Int64, false)]));
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(
            (0..2_000).map(|_| wide_ids[rng.random_range(0..wide_ids.len())]),
        ))],
    )?;
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(
            (0..2_000).map(|i| 10_000 + (i as i64) * 3),
        ))],
    )?;

    let options = SteelmanOptions::fast().with_max_row_group_row_count(2_000);
    let mut buf = Vec::new();
    let report = write_parquet_async(
        Arc::clone(&schema),
        vec![rg0.clone(), rg1.clone()],
        &options,
        &mut buf,
    )
    .await?;

    assert_eq!(report.row_groups.len(), 2);
    assert!(
        report.row_groups[0].column_recipes[0].dictionary_enabled,
        "RG 0 should use dictionary encoding, got {:?}",
        report.row_groups[0].column_recipes[0]
    );
    assert!(
        !report.row_groups[1].column_recipes[0].dictionary_enabled
            && report.row_groups[1].column_recipes[0].encoding == Encoding::DELTA_BINARY_PACKED,
        "RG 1 should switch to non-dict DELTA_BINARY_PACKED, got {:?}",
        report.row_groups[1].column_recipes[0]
    );

    let read = read_all_batches(Bytes::from(buf))?;
    let actual = arrow_select::concat::concat_batches(&schema, &read)?;
    let expected = arrow_select::concat::concat_batches(&schema, &[rg0, rg1])?;
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_invalid_options_rejected() {
    let zero_rg = SteelmanOptions::fast().with_max_row_group_row_count(0);
    assert!(SteelmanWriter::new(zero_rg).is_err());

    let tiny_dict = SteelmanOptions::fast().with_max_dictionary_page_size_limit(1024);
    assert!(SteelmanWriter::new(tiny_dict).is_err());

    let zero_stats_trunc = SteelmanOptions::fast().with_statistics_truncate_length(Some(0));
    assert!(SteelmanWriter::new(zero_stats_trunc).is_err());

    let zero_idx_trunc = SteelmanOptions::fast().with_column_index_truncate_length(Some(0));
    assert!(SteelmanWriter::new(zero_idx_trunc).is_err());

    let bad_zstd = SteelmanOptions::fast().with_fast_zstd_level(999);
    assert!(SteelmanWriter::new(bad_zstd).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_winning_dict_headroom_and_no_uncompressed_dict() -> Result<()> {
    let rows = 20_000usize;
    let mut rng = StdRng::seed_from_u64(314);

    // Column 0: 200 distinct random strings repeated ~100x -> dictionary wins and gets generous
    // >= 2 MiB headroom (not a tight 2x estimate that risks mid-RG spills).
    let str_vocab: Vec<String> = (0..200)
        .map(|idx| format!("provider-{idx:04}-{:016x}", rng.random::<u64>()))
        .collect();
    let str_col = StringArray::from_iter_values(
        (0..rows).map(|_| str_vocab[rng.random_range(0..str_vocab.len())].as_str()),
    );

    // Column 1: 64 high-entropy 64-bit identifiers (like NPI) where a tiny sample dictionary
    // might not shrink under Zstd frame overhead -> must NEVER pair dictionary with UNCOMPRESSED.
    let id_vocab: Vec<i64> = (0..64).map(|_| rng.random::<i64>()).collect();
    let id_col = Int64Array::from_iter_values(
        (0..rows).map(|_| id_vocab[rng.random_range(0..id_vocab.len())]),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("provider", DataType::Utf8, false),
        Field::new("npi", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(str_col), Arc::new(id_col)],
    )?;

    let mut buf = Vec::new();
    let report = write_parquet_async(
        Arc::clone(&schema),
        vec![batch],
        &SteelmanOptions::fast(),
        &mut buf,
    )
    .await?;

    for recipe in &report.row_groups[0].column_recipes {
        assert!(
            recipe.dictionary_enabled,
            "expected dictionary to win for {}, got {recipe:?}",
            recipe.column_path
        );
        assert!(
            recipe.dictionary_page_size_limit >= 2 * 1024 * 1024,
            "expected >= 2 MiB dictionary headroom for {}, got {}",
            recipe.column_path,
            recipe.dictionary_page_size_limit
        );
        assert_ne!(
            recipe.compression,
            Compression::UNCOMPRESSED,
            "winning dictionary must never pair with UNCOMPRESSED for {}",
            recipe.column_path
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_locally_clustered_strata_avoids_dict_collapse() -> Result<()> {
    // Models stackoverflow-postlinks CreationDate/PostId: values repeat ~4x locally inside each
    // stratum with zero overlap across distant strata. Naive half/full NDV collapses to ~2k,
    // whereas stratified cross-stratum NDV detects ~12,500 distinct values and skips dictionary.
    let rows = 50_000usize;
    let clustered_strings = StringArray::from_iter_values((0..rows).map(|row| {
        let block = row / 4;
        format!("2026-01-01T00:00:{block:08}-clustered-payload-value-{block:012}")
    }));

    let schema = Arc::new(Schema::new(vec![Field::new(
        "creation_date",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(clustered_strings)])?;

    let mut buf = Vec::new();
    let report = write_parquet_async(
        Arc::clone(&schema),
        vec![batch.clone()],
        &SteelmanOptions::fast(),
        &mut buf,
    )
    .await?;

    let recipe = &report.row_groups[0].column_recipes[0];
    assert!(
        !recipe.dictionary_enabled,
        "clustered disjoint-stratum strings should avoid dictionary blow-up, got {recipe:?}"
    );
    let read = read_all_batches(Bytes::from(buf))?;
    let actual = arrow_select::concat::concat_batches(&schema, &read)?;
    assert_eq!(actual, batch);
    Ok(())
}

#[test]
fn test_learned_sort_rejects_presorted_timeseries_and_pk_tables() -> Result<()> {
    let rows = 10_000usize;
    let mut rng = StdRng::seed_from_u64(2026);

    let mut order_ids = Vec::with_capacity(rows);
    let mut timestamps = Vec::with_capacity(rows);
    let mut sensor_a = Vec::with_capacity(rows);
    let mut sensor_b = Vec::with_capacity(rows);
    let mut sensor_c = Vec::with_capacity(rows);
    let mut status = Vec::with_capacity(rows);
    let mut channel = Vec::with_capacity(rows);

    let mut val_a = 10_000i64;
    let mut val_b = 50_000i64;
    let mut val_c = 1_000.0f64;
    let statuses = ["new", "paid", "shipped", "done", "cancelled"];
    let channels = [
        "web", "ios", "android", "api", "store", "phone", "b2b", "pos",
    ];

    for idx in 0..rows {
        order_ids.push(1_000_000 + idx as i64);
        timestamps.push(1_700_000_000 + (idx as i64) * 60);
        val_a += rng.random_range(-2..=2);
        val_b += rng.random_range(-3..=3);
        val_c += rng.random_range(-1..=1) as f64 * 0.05;
        sensor_a.push(val_a);
        sensor_b.push(val_b);
        sensor_c.push(val_c);
        status.push(statuses[rng.random_range(0..statuses.len())]);
        channel.push(channels[rng.random_range(0..channels.len())]);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int64, false),
        Field::new("unix_ts", DataType::Int64, false),
        Field::new("sensor_a", DataType::Int64, false),
        Field::new("sensor_b", DataType::Int64, false),
        Field::new("sensor_c", DataType::Float64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("channel", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(order_ids)),
            Arc::new(Int64Array::from(timestamps)),
            Arc::new(Int64Array::from(sensor_a)),
            Arc::new(Int64Array::from(sensor_b)),
            Arc::new(Float64Array::from(sensor_c)),
            Arc::new(StringArray::from(status)),
            Arc::new(StringArray::from(channel)),
        ],
    )?;

    let learned = learn_sort_columns(&[batch]);
    assert!(
        learned.is_empty(),
        "expected sample-compression gate to reject scrambling pre-sorted time-series/PK table, got {learned:?}"
    );
    Ok(())
}

fn row_multiset(batch: &RecordBatch) -> BTreeMap<(String, String, String, i64, i64), usize> {
    let c0 = batch.column(0).as_string::<i32>();
    let c1 = batch.column(1).as_string::<i32>();
    let c2 = batch.column(2).as_string::<i32>();
    let c3 = batch.column(3).as_primitive::<Int64Type>();
    let c4 = batch.column(4).as_primitive::<Int64Type>();
    let mut counts = BTreeMap::new();
    for idx in 0..batch.num_rows() {
        let key = (
            c0.value(idx).to_string(),
            c1.value(idx).to_string(),
            c2.value(idx).to_string(),
            c3.value(idx),
            c4.value(idx),
        );
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}
