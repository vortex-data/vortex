// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests that compatible schema evolution and dictionary type preservation work across files.

use std::sync::Arc;

use arrow_array::record_batch;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use datafusion::arrow::array::ArrayRef as ArrowArrayRef;
use datafusion::arrow::array::DictionaryArray;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::array::StructArray;
use datafusion::arrow::datatypes::UInt16Type;
use datafusion::arrow::datatypes::UInt32Type;
use datafusion::assert_batches_sorted_eq;
use datafusion_common::assert_batches_eq;
use datafusion_common::create_array;
use datafusion_expr::col;
use datafusion_expr::lit;
use datafusion_functions::expr_fn::get_field;

use crate::common_tests::TestSessionContext;

fn dict_u32_type() -> DataType {
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8))
}

fn dict_u32(values: &[&str]) -> ArrowArrayRef {
    Arc::new(DictionaryArray::<UInt32Type>::from_iter(
        values.iter().copied(),
    ))
}

fn dict_u16(values: &[&str]) -> ArrowArrayRef {
    Arc::new(DictionaryArray::<UInt16Type>::from_iter(
        values.iter().copied(),
    ))
}

fn dict_field(name: &str, key: DataType, nullable: bool) -> Field {
    Field::new_dictionary(name, key, DataType::Utf8, nullable)
}

fn struct_col(fields: Vec<Field>, arrays: Vec<ArrowArrayRef>) -> ArrowArrayRef {
    Arc::new(StructArray::new(Fields::from(fields), arrays, None))
}

fn utf8_field(name: &str) -> Field {
    Field::new(name, DataType::Utf8, true)
}

#[tokio::test]
async fn test_filter_with_schema_evolution() -> anyhow::Result<()> {
    for projection_pushdown in [false, true] {
        let ctx = TestSessionContext::new(projection_pushdown);

        // Disjoint columns with inferred external table schema.
        ctx.write_arrow_batch(
            "disjoint/file1.vortex",
            &record_batch!(("a", Utf8, vec![Some("one"), Some("two"), Some("three")]))?,
        )
        .await?;
        ctx.write_arrow_batch(
            "disjoint/file2.vortex",
            &record_batch!(("b", Utf8, vec![Some("four"), Some("five"), Some("six")]))?,
        )
        .await?;
        ctx.session
            .sql("CREATE EXTERNAL TABLE disjoint_tbl STORED AS vortex LOCATION '/disjoint/'")
            .await?;
        let table = ctx.session.table("disjoint_tbl").await?;
        assert_eq!(
            table.schema().as_arrow(),
            &Schema::new(vec![
                Field::new("a", DataType::Utf8View, true),
                Field::new("b", DataType::Utf8View, true),
            ])
        );
        let result = table.filter(col("a").is_not_null())?.collect().await?;
        assert_batches_sorted_eq!(
            [
                "+-------+---+",
                "| a     | b |",
                "+-------+---+",
                "| one   |   |",
                "| three |   |",
                "| two   |   |",
                "+-------+---+",
            ],
            &result
        );

        // Reordered columns + Int16 -> Int32 upcast with explicit external table schema.
        ctx.write_arrow_batch(
            "ordered/file1.vortex",
            &record_batch!(("a", Int32, vec![Some(1), Some(3), Some(5)]))?,
        )
        .await?;
        ctx.write_arrow_batch(
            "ordered/file2.vortex",
            &record_batch!(
                ("b", Utf8, vec![Some("two"), Some("four"), Some("six")]),
                ("a", Int16, vec![Some(2), Some(4), Some(6)])
            )?,
        )
        .await?;
        ctx.session
            .sql(
                "CREATE EXTERNAL TABLE ordered_tbl (a INT, b STRING) STORED AS vortex LOCATION '/ordered/'",
            )
            .await?;

        let table = ctx.session.table("ordered_tbl").await?;
        let by_b = table
            .clone()
            .filter(col("b").eq(lit("two")))?
            .collect()
            .await?;
        assert_batches_eq!(
            [
                "+---+-----+",
                "| a | b   |",
                "+---+-----+",
                "| 2 | two |",
                "+---+-----+"
            ],
            &by_b
        );

        let by_a = table.filter(col("a").gt_eq(lit(3i16)))?.collect().await?;
        assert_batches_sorted_eq!(
            [
                "+---+------+",
                "| a | b    |",
                "+---+------+",
                "| 3 |      |",
                "| 4 | four |",
                "| 5 |      |",
                "| 6 | six  |",
                "+---+------+",
            ],
            &by_a
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_filter_schema_evolution_struct_fields() -> anyhow::Result<()> {
    let host01 = RecordBatch::try_from_iter([
        (
            "hostname",
            create_array!(Utf8, vec![Some("h1"); 2]) as ArrowArrayRef,
        ),
        (
            "payload",
            struct_col(
                vec![Field::new("uptime", DataType::Int64, true)],
                vec![create_array!(Int64, vec![1i64, 2])],
            ),
        ),
    ])?;
    let host02 = RecordBatch::try_from_iter([
        (
            "hostname",
            create_array!(Utf8, vec![Some("h2"); 2]) as ArrowArrayRef,
        ),
        (
            "payload",
            struct_col(
                vec![
                    Field::new("uptime", DataType::Int64, true),
                    utf8_field("instance"),
                ],
                vec![
                    create_array!(Int64, vec![10i64, 20]),
                    create_array!(Utf8, vec![Some("c6i"), Some("m5")]),
                ],
            ),
        ),
    ])?;
    let f1 = RecordBatch::try_from_iter([(
        "labels",
        struct_col(
            vec![utf8_field("region"), utf8_field("service")],
            vec![
                create_array!(Utf8, vec![Some("us-east"), Some("us-west")]),
                create_array!(Utf8, vec![Some("api"), Some("api")]),
            ],
        ),
    )])?;
    let f2 = RecordBatch::try_from_iter([(
        "labels",
        struct_col(
            vec![
                utf8_field("service"),
                utf8_field("instance"),
                utf8_field("job"),
            ],
            vec![
                create_array!(Utf8, vec![Some("api"), Some("api")]),
                create_array!(Utf8, vec![Some("host-0"), Some("host-1")]),
                create_array!(Utf8, vec![Some("scraper"), Some("scraper")]),
            ],
        ),
    )])?;
    let target_schema = Arc::new(Schema::new(vec![Field::new(
        "labels",
        DataType::Struct(Fields::from(vec![
            utf8_field("region"),
            utf8_field("service"),
            utf8_field("instance"),
            utf8_field("job"),
        ])),
        true,
    )]));

    for projection_pushdown in [false, true] {
        let ctx = TestSessionContext::new(projection_pushdown);
        ctx.write_arrow_batch("nested/host01.vortex", &host01)
            .await?;
        ctx.write_arrow_batch("nested/host02.vortex", &host02)
            .await?;

        let provider = ctx
            .table_provider("nested", "/nested/", host02.schema())
            .await?;
        let table = ctx.session.read_table(provider)?;
        let all = table.clone().collect().await?;
        assert_batches_sorted_eq!(
            [
                "+----------+-----------------------------+",
                "| hostname | payload                     |",
                "+----------+-----------------------------+",
                "| h1       | {uptime: 1, instance: }     |",
                "| h1       | {uptime: 2, instance: }     |",
                "| h2       | {uptime: 10, instance: c6i} |",
                "| h2       | {uptime: 20, instance: m5}  |",
                "+----------+-----------------------------+",
            ],
            &all
        );
        let filtered = table
            .filter(
                get_field(col("payload"), "instance")
                    .eq(lit("c6i"))
                    .or(get_field(col("payload"), "uptime").lt(lit(10))),
            )?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+----------+-----------------------------+",
                "| hostname | payload                     |",
                "+----------+-----------------------------+",
                "| h1       | {uptime: 1, instance: }     |",
                "| h1       | {uptime: 2, instance: }     |",
                "| h2       | {uptime: 10, instance: c6i} |",
                "+----------+-----------------------------+",
            ],
            &filtered
        );

        ctx.write_arrow_batch("reorder/f1.vortex", &f1).await?;
        ctx.write_arrow_batch("reorder/f2.vortex", &f2).await?;
        let reorder_tbl = ctx
            .table_provider("reorder", "/reorder/", Arc::clone(&target_schema))
            .await?;
        let reordered = ctx
            .session
            .read_table(reorder_tbl)?
            .select(vec![
                get_field(col("labels"), "region").alias("region"),
                get_field(col("labels"), "service").alias("service"),
                get_field(col("labels"), "instance").alias("instance"),
                get_field(col("labels"), "job").alias("job"),
            ])?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+---------+---------+----------+---------+",
                "| region  | service | instance | job     |",
                "+---------+---------+----------+---------+",
                "| us-east | api     |          |         |",
                "| us-west | api     |          |         |",
                "|         | api     | host-0   | scraper |",
                "|         | api     | host-1   | scraper |",
                "+---------+---------+----------+---------+",
            ],
            &reordered
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_schema_evolution_struct_of_dict() -> anyhow::Result<()> {
    let file1 = RecordBatch::try_from_iter([(
        "my_struct",
        struct_col(
            vec![
                dict_field("a", DataType::UInt16, true),
                dict_field("b", DataType::UInt16, true),
            ],
            vec![dict_u16(&["x1", "y1"]), dict_u16(&["p1", "q1"])],
        ),
    )])?;
    let file2 = RecordBatch::try_from_iter([(
        "my_struct",
        struct_col(
            vec![
                dict_field("a", DataType::UInt32, true),
                dict_field("b", DataType::UInt32, true),
                dict_field("c", DataType::UInt32, true),
            ],
            vec![
                dict_u32(&["x2", "y2"]),
                dict_u32(&["p2", "q2"]),
                dict_u32(&["a2", "b2"]),
            ],
        ),
    )])?;
    let read_schema = Arc::new(Schema::new(vec![Field::new(
        "my_struct",
        file2.schema().field(0).data_type().clone(),
        true,
    )]));

    for projection_pushdown in [false, true] {
        let ctx = TestSessionContext::new(projection_pushdown);
        ctx.write_arrow_batch("dict_evol/file1.vortex", &file1)
            .await?;
        ctx.write_arrow_batch("dict_evol/file2.vortex", &file2)
            .await?;

        let provider = ctx
            .table_provider("tbl", "/dict_evol/", Arc::clone(&read_schema))
            .await?;
        let filtered = ctx
            .session
            .read_table(provider)?
            .filter(
                get_field(col("my_struct"), "a")
                    .eq(lit("x1"))
                    .or(get_field(col("my_struct"), "a").eq(lit("x2"))),
            )?
            .collect()
            .await?;
        assert_eq!(filtered[0].schema(), read_schema);
        assert_batches_sorted_eq!(
            [
                "+-----------------------+",
                "| my_struct             |",
                "+-----------------------+",
                "| {a: x1, b: p1, c: }   |",
                "| {a: x2, b: p2, c: a2} |",
                "+-----------------------+",
            ],
            &filtered
        );
    }
    Ok(())
}

/// Top-level and nested struct Dictionary columns preserve `Dictionary(UInt32, Utf8)` across
/// explicit-schema DataFrame scans, SQL queries, and `CREATE EXTERNAL TABLE`.
#[tokio::test]
async fn test_dictionary_type_preservation() -> anyhow::Result<()> {
    let labels_fields = vec![
        dict_field("comm", DataType::UInt32, true),
        dict_field("node", DataType::UInt32, true),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "labels",
            DataType::Struct(Fields::from(labels_fields.clone())),
            false,
        ),
        Field::new("value", DataType::Int64, false),
        dict_field("producer", DataType::UInt32, false),
        dict_field("sample_type", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            struct_col(
                labels_fields,
                vec![
                    dict_u32(&["proc_a", "proc_b", "proc_a"]),
                    dict_u32(&["node_1", "node_1", "node_2"]),
                ],
            ),
            create_array!(Int64, vec![Some(100i64), Some(200), Some(300)]),
            dict_u32(&["agent", "agent", "agent"]),
            dict_u32(&["samples", "samples", "samples"]),
        ],
    )?;

    for projection_pushdown in [false, true] {
        let ctx = TestSessionContext::new(projection_pushdown);
        ctx.write_arrow_batch("files/data.vortex", &batch).await?;

        let provider = ctx
            .table_provider("stacktraces", "/files/", Arc::clone(&schema))
            .await?;
        ctx.session
            .register_table("stacktraces", Arc::clone(&provider))?;

        let df_top = ctx
            .session
            .read_table(provider)?
            .filter(col("producer").eq(lit("agent")))?
            .select(vec![col("producer"), col("sample_type")])?
            .collect()
            .await?;
        assert_eq!(df_top[0].schema().field(0).data_type(), &dict_u32_type());
        assert_eq!(df_top[0].schema().field(1).data_type(), &dict_u32_type());

        let sql_nested = ctx
            .session
            .sql(
                "SELECT value, labels.comm FROM stacktraces \
                 WHERE producer = 'agent' AND sample_type = 'samples'",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(
            sql_nested[0].schema().field(1).data_type(),
            &dict_u32_type()
        );
        assert_batches_eq!(
            [
                "+-------+--------------------------+",
                "| value | stacktraces.labels[comm] |",
                "+-------+--------------------------+",
                "| 100   | proc_a                   |",
                "| 200   | proc_b                   |",
                "| 300   | proc_a                   |",
                "+-------+--------------------------+",
            ],
            &sql_nested
        );

        ctx.session
            .sql("CREATE EXTERNAL TABLE ext_traces STORED AS vortex LOCATION '/files/'")
            .await?;
        let ext = ctx
            .session
            .sql(
                "SELECT value, sample_type FROM ext_traces \
                 WHERE producer = 'agent' AND sample_type = 'samples'",
            )
            .await?
            .collect()
            .await?;
        assert_batches_eq!(
            [
                "+-------+-------------+",
                "| value | sample_type |",
                "+-------+-------------+",
                "| 100   | samples     |",
                "| 200   | samples     |",
                "| 300   | samples     |",
                "+-------+-------------+",
            ],
            &ext
        );
    }
    Ok(())
}
