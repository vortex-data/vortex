// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Metadata;
use arrow_schema::Schema;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use datafusion_common::Result as DFResult;
use datafusion_common::config::ConfigOptions;
use datafusion_expr::ScalarUDF;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::expressions as df_expr;
use rstest::rstest;

use super::column_uses;
use crate::convert::exprs::ProcessedProjection;
use crate::convert::exprs::raw_projection;
use crate::row_index;

fn int(name: &str, nullable: bool) -> Field {
    Field::new(name, DataType::Int32, nullable)
}

/// Struct `s` and `t` are prunable; `ext` (extension), `dup` (duplicate child names), and `m` (map)
/// are not.
static SCHEMA: LazyLock<Schema> = LazyLock::new(|| {
    let inner = Fields::from(vec![
        Field::new("label", DataType::Utf8, true),
        int("other", false),
    ]);
    let s = Fields::from(vec![
        Field::new("inner", DataType::Struct(inner), true),
        int("x", false),
        int("y", true),
    ]);
    let entries = Field::new(
        "entries",
        DataType::Struct(vec![Field::new("key", DataType::Utf8, false), int("value", true)].into()),
        false,
    );

    Schema::new(vec![
        int("id", false),
        Field::new("s", DataType::Struct(s), true),
        Field::new("t", DataType::Struct(vec![int("a", false)].into()), false),
        Field::new(
            "ext",
            DataType::Struct(vec![int("a", false), int("b", false)].into()),
            true,
        )
        .with_metadata(
            [(EXTENSION_TYPE_NAME_KEY.to_owned(), "test.ext".to_owned())]
                .into_iter()
                .collect::<Metadata>(),
        ),
        Field::new(
            "dup",
            DataType::Struct(vec![int("a", false), int("a", false), int("b", false)].into()),
            true,
        ),
        Field::new("m", DataType::Map(Arc::new(entries), false), true),
    ])
});

fn get_field(source: Arc<dyn PhysicalExpr>, keys: &[&str]) -> DFResult<Arc<dyn PhysicalExpr>> {
    let mut args = vec![source];
    args.extend(keys.iter().map(|key| df_expr::lit(*key)));
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        args,
        &SCHEMA,
        Arc::new(ConfigOptions::new()),
    )?))
}

/// Read a dotted `path` such as `s.inner.label` with one flattened `get_field` call, or read its
/// column if it has no keys.
fn read(path: &str) -> DFResult<Arc<dyn PhysicalExpr>> {
    let mut names = path.split('.');
    let column = names.next().unwrap_or_default();
    let keys = names.collect::<Vec<_>>();
    let column = Arc::new(df_expr::Column::new_with_schema(column, &SCHEMA)?);
    if keys.is_empty() {
        return Ok(column);
    }

    get_field(column, &keys)
}

fn run_raw_projection(
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    residual_filter: Option<Arc<dyn PhysicalExpr>>,
) -> DFResult<ProcessedProjection> {
    let projection = exprs
        .into_iter()
        .enumerate()
        .map(|(idx, expr)| ProjectionExpr::new(expr, format!("c{idx}")))
        .collect::<Vec<_>>();

    raw_projection(
        &SCHEMA,
        ProjectionExprs::from(projection),
        residual_filter.as_ref(),
    )
}

#[rstest]
#[case::leaf(&["s.inner.label"], "pack(s: pack(inner: $.s.inner{label}))")]
#[case::two_leaves(&["s.inner.label", "s.x"], "pack(s: pack(inner: $.s.inner{label}, x: $.s.x))")]
#[case::whole_children(&["s.x", "s.y"], "pack(s: $.s{x, y})")]
#[case::every_child(&["s.inner", "s.x", "s.y"], "pack(s: $.s{inner, x, y})")]
#[case::every_leaf(
    &["s.inner.label", "s.inner.other", "s.x", "s.y"],
    "pack(s: pack(inner: $.s.inner{label, other}, x: $.s.x, y: $.s.y))"
)]
#[case::bare_and_field(&["s", "s.x"], "pack(s: $.s)")]
#[case::two_structs(&["s.x", "t.a"], "pack(s: $.s{x}, t: $.t{a})")]
#[case::extension(&["ext.a"], "pack(ext: $.ext)")]
#[case::duplicate_names(&["dup.b"], "pack(dup: $.dup)")]
#[case::map(&["m.key"], "pack(m: $.m)")]
fn test_raw_projection_reads_used_children(
    #[case] paths: &[&str],
    #[case] expected: &str,
) -> DFResult<()> {
    let exprs = paths
        .iter()
        .map(|path| read(path))
        .collect::<DFResult<_>>()?;
    assert_eq!(
        run_raw_projection(exprs, None)?.scan_projection.to_string(),
        expected
    );
    Ok(())
}

/// Unflattened nested `get_field`, non-field uses, residual filters, row index, and bounds errors.
#[test]
fn test_raw_projection_edge_cases() -> DFResult<()> {
    // Inner call returns all of `s.inner` to the outer call.
    let nested = get_field(read("s.inner")?, &["label"])?;
    assert_eq!(
        run_raw_projection(vec![nested], None)?
            .scan_projection
            .to_string(),
        "pack(s: $.s{inner})"
    );

    // Non-field use of `s` reads the whole struct.
    let is_null = Arc::new(df_expr::IsNullExpr::new(read("s")?));
    assert_eq!(
        run_raw_projection(vec![read("s.x")?, is_null], None)?
            .scan_projection
            .to_string(),
        "pack(s: $.s)"
    );

    // Residual filter fields merge with projection fields.
    let residual = Arc::new(df_expr::IsNullExpr::new(read("s.y")?));
    assert_eq!(
        run_raw_projection(vec![read("s.x")?], Some(residual))?
            .scan_projection
            .to_string(),
        "pack(s: $.s{x, y})"
    );

    // Row index is appended after pruned struct columns.
    let with_row_idx = run_raw_projection(vec![read("s.x")?, row_index()], None)?;
    assert_eq!(
        with_row_idx.scan_projection.to_string(),
        "pack(s: $.s{x}, __vortex_row_index: #row_idx)"
    );
    assert_eq!(
        with_row_idx.leftover_projection.as_ref()[1]
            .expr
            .to_string(),
        "__vortex_row_index@1"
    );

    // A column whose index names another field resolves by name.
    let stale: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("t", 0));
    assert_eq!(
        column_uses([&stale], &SCHEMA)?
            .into_keys()
            .collect::<Vec<_>>(),
        vec![SCHEMA.index_of("t")?]
    );

    // Out-of-bounds column index is rejected.
    let missing: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Column::new("missing", SCHEMA.fields().len()));
    assert_eq!(
        column_uses([&missing], &SCHEMA)
            .unwrap_err()
            .strip_backtrace(),
        "Execution error: Column missing@6 is out of bounds"
    );

    Ok(())
}
