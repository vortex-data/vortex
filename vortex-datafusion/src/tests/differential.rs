// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Differential SQL property tests comparing Vortex scans (`scan_v2 = false`,
//! `scan_v2 = true`, and [`crate::v2::VortexTable`]) against DataFusion's [`MemTable`].

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::BooleanArray;
use arrow_array::Decimal128Array;
use arrow_array::Float64Array;
use arrow_array::Int32Array;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::builder::Int32Builder;
use arrow_array::builder::ListBuilder;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use datafusion::datasource::MemTable;
use datafusion::datasource::listing::ListingOptions;
use datafusion::datasource::listing::ListingTable;
use datafusion::datasource::listing::ListingTableConfig;
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use datafusion::prelude::SessionContext;
use datafusion_common::arrow::compute::concat_batches;
use hegel::TestCase;
use hegel::generators as gs;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use tokio::runtime::Runtime;
use url::Url;
use vortex::VortexSessionDefault;
use vortex::array::iter::ArrayIteratorAdapter;
use vortex::array::iter::ArrayIteratorExt;
use vortex::buffer::ByteBufferMut;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_utils::aliases::hash_map::HashMap;

use crate::VortexFormat;
use crate::VortexTableOptions;
use crate::v2::VortexTable;

static RT: LazyLock<Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
});
static VX_SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::default);
static SHARED_CTX: LazyLock<(Arc<InMemory>, SessionContext)> = LazyLock::new(|| {
    let store = Arc::new(InMemory::new());
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(2))
        .with_object_store(
            &Url::try_from("file://").expect("valid url"),
            Arc::<InMemory>::clone(&store),
        )
        .build();
    (store, SessionContext::new_with_state(state))
});
static CASE_ID: AtomicUsize = AtomicUsize::new(0);

const INTS: &[i32] = &[-10, -1, 0, 1, 5, 42, i32::MAX / 2];
const FLOATS: &[f64] = &[-1.5, -0.0, 0.0, 1.5, 42.0, f64::NAN, -100.25];
const DECS: &[i128] = &[-12_345, -100, 0, 100, 99_999];
const STRS: &[&str] = &["", "a", "b", "alpha", "beta"];

fn table_schema() -> SchemaRef {
    let st = Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Utf8, true),
    ]);
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("i", DataType::Int32, true),
        Field::new("f", DataType::Float64, true),
        Field::new("d", DataType::Decimal128(10, 2), true),
        Field::new("s", DataType::Utf8, true),
        Field::new("b", DataType::Boolean, true),
        Field::new("st", DataType::Struct(st), true),
        Field::new("ls", DataType::List(item), true),
    ]))
}

fn draw_opt<T: Copy>(tc: &TestCase, populated: bool, pool: &[T]) -> Option<T> {
    if !populated || !tc.draw(gs::booleans()) {
        return None;
    }
    Some(pool[tc.draw(gs::integers::<usize>().max_value(pool.len() - 1))])
}

fn draw_chunk(tc: &TestCase, schema: &SchemaRef, next_id: &mut i32) -> anyhow::Result<RecordBatch> {
    // 0: empty chunk, 1: all-null nullable columns chunk, 2..=4: populated chunk.
    let kind = tc.draw(gs::integers::<u8>().max_value(4));
    let len = match kind {
        0 => 0,
        1 => tc.draw(gs::integers::<usize>().min_value(1).max_value(5)),
        _ => tc.draw(gs::integers::<usize>().min_value(1).max_value(8)),
    };
    let start_id = *next_id;
    *next_id += i32::try_from(len)?;
    let pop = kind >= 2;

    let (mut iv, mut fv, mut dv, mut sv, mut bv) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut sx, mut sy, mut sv_mask) = (Vec::new(), Vec::new(), Vec::new());
    let mut lb = ListBuilder::new(Int32Builder::new());

    for _ in 0..len {
        iv.push(draw_opt(tc, pop, INTS));
        fv.push(draw_opt(tc, pop, FLOATS));
        dv.push(draw_opt(tc, pop, DECS));
        sv.push(draw_opt(tc, pop, STRS));
        bv.push(if pop {
            tc.draw(gs::optional(gs::booleans()))
        } else {
            None
        });
        sv_mask.push(pop && tc.draw(gs::booleans()));
        sx.push(draw_opt(tc, pop, INTS));
        sy.push(draw_opt(tc, pop, STRS));
        if pop && tc.draw(gs::booleans()) {
            for _ in 0..tc.draw(gs::integers::<usize>().max_value(3)) {
                lb.values().append_option(draw_opt(tc, true, INTS));
            }
            lb.append(true);
        } else {
            lb.append_null();
        }
    }

    let DataType::Struct(st_fields) = schema.field(6).data_type() else {
        unreachable!()
    };
    let st = StructArray::new(
        st_fields.clone(),
        vec![
            Arc::new(Int32Array::from(sx)),
            Arc::new(StringArray::from(sy)),
        ],
        Some(sv_mask.into()),
    );
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from_iter_values(start_id..*next_id)),
            Arc::new(Int32Array::from(iv)),
            Arc::new(Float64Array::from(fv)),
            Arc::new(Decimal128Array::from(dv).with_precision_and_scale(10, 2)?),
            Arc::new(StringArray::from(sv)),
            Arc::new(BooleanArray::from(bv)),
            Arc::new(st) as ArrowArrayRef,
            Arc::new(lb.finish()),
        ],
    )?)
}

fn draw_atom(tc: &TestCase) -> String {
    let op = tc.draw(gs::sampled_from(vec!["=", "<>", "<", "<=", ">", ">="]));
    match tc.draw(gs::integers::<u8>().max_value(14)) {
        0 => format!("i {op} {}", tc.draw(gs::sampled_from(vec![-10, 0, 5, 42]))),
        1 => "i IS NULL".into(),
        2 => "i IS NOT NULL".into(),
        3 => "i IN (-10, 0, 5)".into(),
        4 => format!(
            "f {op} {}",
            tc.draw(gs::sampled_from(vec!["-1.5", "-0.0", "0.0", "1.5"]))
        ),
        5 => "f IS NULL".into(),
        6 => format!(
            "d {op} CAST({} AS DECIMAL(10, 2))",
            tc.draw(gs::sampled_from(vec!["-123.45", "0.00", "1.00"]))
        ),
        7 => format!(
            "s {op} '{}'",
            tc.draw(gs::sampled_from(vec!["", "a", "alpha"]))
        ),
        8 => "s IN ('a', 'beta')".into(),
        9 => format!("b = {}", tc.draw(gs::sampled_from(vec!["TRUE", "FALSE"]))),
        10 => "b IS NULL".into(),
        11 => format!("st.x {op} {}", tc.draw(gs::sampled_from(vec![-1, 0, 5]))),
        12 => "st IS NOT NULL".into(),
        13 => format!(
            "i + 5 {op} {}",
            tc.draw(gs::sampled_from(vec![-5, 5, 7, 10, 47]))
        ),
        _ => "ls IS NOT NULL".into(),
    }
}

fn draw_predicate(tc: &TestCase) -> String {
    let mut expr = draw_atom(tc);
    if tc.draw(gs::booleans()) {
        let conj = tc.draw(gs::sampled_from(vec!["AND", "OR"]));
        expr = format!("({expr}) {conj} ({})", draw_atom(tc));
    }
    if tc.draw(gs::booleans()) {
        expr = format!("NOT ({expr})");
    }
    expr
}

fn collect_limit_rows(batches: &[RecordBatch]) -> Vec<(i32, Option<i32>, Option<String>)> {
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("id");
        let ints = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("i");
        let strs = batch
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("s");
        for row in 0..batch.num_rows() {
            rows.push((
                ids.value(row),
                (!ints.is_null(row)).then(|| ints.value(row)),
                (!strs.is_null(row)).then(|| strs.value(row).to_owned()),
            ));
        }
    }
    rows
}

fn assert_batches_semantically_eq(
    actual: &RecordBatch,
    expected: &RecordBatch,
    label: &str,
    query: &str,
) {
    assert_eq!(
        actual.num_columns(),
        expected.num_columns(),
        "{label} cols for `{query}`"
    );
    assert_eq!(
        actual.num_rows(),
        expected.num_rows(),
        "{label} rows for `{query}`"
    );
    for c in 0..actual.num_columns() {
        let (a, e) = (actual.column(c), expected.column(c));
        assert_eq!(a.data_type(), e.data_type(), "{label} dtype for `{query}`");
        if let (Some(af), Some(ef)) = (
            a.as_any().downcast_ref::<Float64Array>(),
            e.as_any().downcast_ref::<Float64Array>(),
        ) {
            for r in 0..actual.num_rows() {
                assert_eq!(
                    af.is_null(r),
                    ef.is_null(r),
                    "{label} float null for `{query}`"
                );
                if !af.is_null(r) {
                    let (av, ev) = (af.value(r), ef.value(r));
                    assert!(
                        (av.is_nan() && ev.is_nan()) || av.to_bits() == ev.to_bits(),
                        "{label} float: {av:?} vs {ev:?}"
                    );
                }
            }
        } else {
            assert_eq!(
                a.as_ref(),
                e.as_ref(),
                "{label} col {c} mismatch for `{query}`"
            );
        }
    }
}

enum QuerySpec {
    Exact(String),
    UnorderedLimit { pred: String, limit: usize },
}

fn replace_table(
    ctx: &SessionContext,
    name: &str,
    table: Arc<dyn datafusion::datasource::TableProvider>,
) -> anyhow::Result<()> {
    ctx.deregister_table(name)?;
    ctx.register_table(name, table)?;
    Ok(())
}

async fn sql_batches(ctx: &SessionContext, sql: &str) -> anyhow::Result<Vec<RecordBatch>> {
    Ok(ctx.sql(sql).await?.collect().await?)
}

async fn run_differential_case(
    schema: SchemaRef,
    chunks: Vec<RecordBatch>,
    zone_len: usize,
    spec: &QuerySpec,
) -> anyhow::Result<()> {
    let vx_dtype = VX_SESSION.arrow().from_arrow_schema(&schema)?;
    let vx_chunks: Vec<_> = chunks
        .iter()
        .map(|b| {
            VX_SESSION
                .arrow()
                .from_arrow_record_batch(b.clone(), &schema)
        })
        .collect::<Result<_, _>>()?;
    let stream =
        ArrayIteratorAdapter::new(vx_dtype, vx_chunks.into_iter().map(Ok)).into_array_stream();

    let strategy = WriteStrategyBuilder::from_session(&VX_SESSION)
        .with_row_block_size(zone_len)
        .with_data_block_target_bytes(None)
        .build();
    let mut vx_bytes = ByteBufferMut::empty();
    VX_SESSION
        .write_options()
        .with_strategy(strategy)
        .write(&mut vx_bytes, stream)
        .await?;
    let vx_bytes = vx_bytes.freeze();

    let (store, ctx) = &*SHARED_CTX;
    let id = CASE_ID.fetch_add(1, Ordering::Relaxed);
    let path = ObjectPath::from(format!("diff_{id}.vortex"));
    store
        .put(&path, vx_bytes.clone().into_bytes().into())
        .await?;

    let mem_chunks: Vec<_> = chunks.into_iter().filter(|b| b.num_rows() > 0).collect();
    replace_table(
        ctx,
        "oracle",
        Arc::new(MemTable::try_new(Arc::clone(&schema), vec![mem_chunks])?),
    )?;

    let url = ListingTableUrl::parse(format!("file:///diff_{id}.vortex"))?;
    for (name, scan_v2) in [("vx_v1", false), ("vx_v2", true)] {
        let opts = VortexTableOptions {
            scan_v2,
            projection_pushdown: true,
            predicate_pushdown: true,
            ..Default::default()
        };
        let fmt = Arc::new(VortexFormat::new_with_options(VX_SESSION.clone(), opts));
        let cfg = ListingTableConfig::new(url.clone())
            .with_listing_options(ListingOptions::new(fmt))
            .with_schema(Arc::clone(&schema));
        replace_table(ctx, name, Arc::new(ListingTable::try_new(cfg)?))?;
    }

    let vx_file = VX_SESSION.open_options().open_buffer(vx_bytes)?;
    replace_table(
        ctx,
        "vx_direct",
        Arc::new(VortexTable::new(
            vx_file.data_source()?,
            VX_SESSION.clone(),
            Arc::clone(&schema),
        )),
    )?;

    let targets = ["vx_v1", "vx_v2", "vx_direct"];
    match spec {
        QuerySpec::Exact(query) => {
            let exp_df = ctx.sql(&query.replace("{t}", "oracle")).await?;
            let out_schema = Arc::new(exp_df.schema().as_arrow().clone());
            let expected = concat_batches(&out_schema, &exp_df.collect().await?)?;
            for target in targets {
                let act_df = ctx.sql(&query.replace("{t}", target)).await?;
                let act_schema = Arc::new(act_df.schema().as_arrow().clone());
                assert_eq!(
                    act_schema.as_ref(),
                    out_schema.as_ref(),
                    "{target} schema for `{query}`"
                );
                let actual = concat_batches(&act_schema, &act_df.collect().await?)?;
                assert_batches_semantically_eq(&actual, &expected, target, query);
            }
        }
        QuerySpec::UnorderedLimit { pred, limit } => {
            let expected_rows: HashMap<i32, (Option<i32>, Option<String>)> = collect_limit_rows(
                &sql_batches(ctx, &format!("SELECT id, i, s FROM oracle WHERE {pred}")).await?,
            )
            .into_iter()
            .map(|(id, i, s)| (id, (i, s)))
            .collect();
            let expected_len = expected_rows.len().min(*limit);
            for target in targets {
                let sql = format!("SELECT id, i, s FROM {target} WHERE {pred} LIMIT {limit}");
                let rows = collect_limit_rows(&sql_batches(ctx, &sql).await?);
                assert_eq!(rows.len(), expected_len, "{target} LIMIT count for `{sql}`");
                let mut seen = HashMap::with_capacity(rows.len());
                for (id, i, s) in rows {
                    assert!(
                        seen.insert(id, ()).is_none(),
                        "{target} dup id {id} for `{sql}`"
                    );
                    let expected = expected_rows
                        .get(&id)
                        .unwrap_or_else(|| panic!("{target} bad id {id} for `{sql}`"));
                    assert_eq!(
                        &(i, s),
                        expected,
                        "{target} row mismatch for id {id} in `{sql}`"
                    );
                }
            }
        }
    }

    store.delete(&path).await?;
    Ok(())
}

#[hegel::test(test_cases = 20)]
fn test_sql_differential_memtable_oracle(tc: TestCase) {
    let schema = table_schema();
    let num_chunks = tc.draw(gs::integers::<usize>().min_value(2).max_value(5));
    let mut next_id = 0i32;
    let chunks: Vec<_> = (0..num_chunks)
        .map(|_| draw_chunk(&tc, &schema, &mut next_id).expect("chunk"))
        .collect();
    let zone_len = tc.draw(gs::integers::<usize>().min_value(2).max_value(6));
    let pred = draw_predicate(&tc);

    let spec = match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => {
            let mut cols = vec!["id"];
            for c in [
                "i",
                "f",
                "d",
                "s",
                "b",
                "st",
                "st.x AS sx",
                "st.y AS sy",
                "ls",
                "COALESCE(i, 0) + 1 AS i_plus",
            ] {
                if tc.draw(gs::booleans()) {
                    cols.push(c);
                }
            }
            let proj = cols.join(", ");
            QuerySpec::Exact(
                match tc.draw(gs::optional(gs::integers::<usize>().max_value(6))) {
                    Some(k) => {
                        format!("SELECT {proj} FROM {{t}} AS t WHERE {pred} ORDER BY id LIMIT {k}")
                    }
                    None => format!("SELECT {proj} FROM {{t}} AS t WHERE {pred} ORDER BY id"),
                },
            )
        }
        1 => QuerySpec::Exact(if tc.draw(gs::booleans()) {
            format!(
                "SELECT b, COUNT(*), COUNT(i), MIN(i), MAX(i), SUM(i), MIN(d), MAX(d) FROM {{t}} AS t WHERE {pred} GROUP BY b ORDER BY b NULLS LAST"
            )
        } else {
            format!(
                "SELECT COUNT(*), COUNT(i), MIN(i), MAX(i), SUM(i), MIN(d), MAX(d), MIN(s), MAX(s) FROM {{t}} AS t WHERE {pred}"
            )
        }),
        _ => QuerySpec::UnorderedLimit {
            pred,
            limit: tc.draw(gs::integers::<usize>().max_value(5)),
        },
    };

    RT.block_on(run_differential_case(schema, chunks, zone_len, &spec))
        .expect("differential SQL case must match MemTable oracle");
}
