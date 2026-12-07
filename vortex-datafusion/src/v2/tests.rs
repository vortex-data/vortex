// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use anyhow::anyhow;
use arrow_array::ArrayRef;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::ListArray;
use arrow_array::MapArray;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::cast::AsArray;
use arrow_array::record_batch as arrow_record_batch;
use arrow_array::types::Float64Type;
use arrow_array::types::Int32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::extension::Json as ArrowJson;
use arrow_schema::extension::Uuid as ArrowUuid;
use datafusion::assert_batches_eq;
use datafusion::prelude::SessionContext;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::buffer::OffsetBuffer;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::arrow::compute::filter_record_batch;
use datafusion_common::config::ConfigOptions;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::TreeNode;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::source::DataSource;
use datafusion_datasource::source::DataSourceExec;
use datafusion_expr::Operator;
use datafusion_expr::col;
use datafusion_functions::core::expr_ext::FieldAccessor;
use datafusion_functions::core::get_field;
use datafusion_functions::string::expr_fn::upper;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::planner::logical2physical;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::displayable;
use datafusion_physical_plan::expressions as df_expr;
use datafusion_physical_plan::expressions::lit as df_lit;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::filter_pushdown::PushedDown;
use futures::TryStreamExt;
use rstest::rstest;
use vortex::VortexSessionDefault;
use vortex::buffer::ByteBufferMut;
use vortex::dtype::Nullability;
use vortex::dtype::session::DTypeSessionExt;
use vortex::editions::ComponentKind;
use vortex::editions::Edition;
use vortex::editions::EditionId;
use vortex::editions::EditionInclusion;
use vortex::editions::EditionSessionExt;
use vortex::expr::Expression;
use vortex::expr::lit as vortex_lit;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::scan::DataSourceRef;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ext_metadata::encode_arrow_ext_metadata;

use super::VortexDataSource;
use super::VortexTable;
use crate::common_tests::AnyStorage;
use crate::convert::DefaultExpressionConverter;
use crate::convert::ExpressionConverter;
use crate::convert::exprs::mixed_tests::lookup;
use crate::convert::exprs::mixed_tests::routed;

async fn vortex_source() -> anyhow::Result<VortexDataSource> {
    let batch =
        arrow_array::record_batch!(("a", Int32, vec![1, 2, 3]), ("b", Int32, vec![30, 10, 20]))?;
    vortex_source_from_batch(batch).await
}

async fn vortex_source_from_batch(batch: RecordBatch) -> anyhow::Result<VortexDataSource> {
    vortex_source_from_batch_with_session(batch, &VortexSession::default()).await
}

async fn vortex_source_from_batch_with_session(
    batch: RecordBatch,
    session: &VortexSession,
) -> anyhow::Result<VortexDataSource> {
    let schema = batch.schema();
    let data_source = data_source_from_batch(batch, session).await?;

    Ok(VortexDataSource::builder(data_source, session.clone())
        .with_arrow_schema(schema)
        .build()
        .await?)
}

/// Build a file-backed source so tests can supply a schema independently of the imported batch.
async fn data_source_from_batch(
    batch: RecordBatch,
    session: &VortexSession,
) -> anyhow::Result<DataSourceRef> {
    let schema = batch.schema();
    let array = session.arrow().from_arrow_record_batch(batch, &schema)?;
    let mut buffer = ByteBufferMut::empty();
    session
        .write_options()
        .write(&mut buffer, array.to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(buffer)?;
    Ok(file.data_source()?)
}

#[tokio::test]
async fn projection_filters_use_scan_schema() -> anyhow::Result<()> {
    let source = vortex_source().await?;
    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(Arc::new(df_expr::Column::new("b", 1)), "b"),
        ProjectionExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                Operator::Modulo,
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
            )),
            "odd",
        ),
    ]);
    let projected = source
        .try_swapping_with_projection(&projection)?
        .ok_or_else(|| anyhow!("projection was not swapped"))?;
    let supported: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("b", 0)),
        Operator::Gt,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(15)))),
    ));
    let modular: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("odd", 1)),
        Operator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
    ));

    let pushed = projected.try_pushdown_filters(vec![supported, modular], &ConfigOptions::new())?;
    assert!(matches!(
        pushed.filters.as_slice(),
        [PushedDown::Yes, PushedDown::Yes]
    ));
    let updated = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not added to the source"))?;
    let plan = Arc::new(DataSourceExec::new(updated)) as Arc<dyn ExecutionPlan>;
    let ctx = SessionContext::new();
    let batches = datafusion_physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert_batches_eq!(
        [
            "+----+-----+",
            "| b  | odd |",
            "+----+-----+",
            "| 30 | 1   |",
            "| 20 | 1   |",
            "+----+-----+",
        ],
        &batches
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn projection_preserves_arrow_types(
    #[values(false, true)] fallback: bool,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(
        ("a", Int32, vec![1, 2, 3]),
        ("s", Utf8, vec![Some("one"), None, Some("three")])
    )?;
    let source = vortex_source_from_batch(batch).await?;
    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(Arc::new(df_expr::Column::new("s", 1)), "text"),
        ProjectionExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                if fallback {
                    Operator::Modulo
                } else {
                    Operator::Plus
                },
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
            )),
            "n",
        ),
    ]);
    let projected = source
        .try_swapping_with_projection(&projection)?
        .ok_or_else(|| anyhow!("projection was not swapped"))?;
    let plan = Arc::new(DataSourceExec::new(projected)) as Arc<dyn ExecutionPlan>;
    let expected_schema = plan.schema();
    let ctx = SessionContext::new();
    let batches = datafusion_physical_plan::collect(plan, ctx.task_ctx()).await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    for batch in &batches {
        assert_eq!(batch.schema(), expected_schema);
    }
    let expected = if fallback {
        arrow_array::record_batch!(
            ("text", Utf8, vec![Some("one"), None, Some("three")]),
            ("n", Int32, vec![1, 0, 1])
        )?
    } else {
        arrow_array::record_batch!(
            ("text", Utf8, vec![Some("one"), None, Some("three")]),
            ("n", Int32, vec![3, 4, 5])
        )?
    };
    let actual = concat_batches(&expected_schema, &batches)?;
    assert_eq!(actual.columns(), expected.columns());
    Ok(())
}

#[tokio::test]
async fn statistics_follow_filter_and_fetch() -> anyhow::Result<()> {
    let source = vortex_source().await?;
    let filter = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        Operator::Gt,
        df_expr::lit(1_i32),
    ));
    let filtered = source
        .try_pushdown_filters(vec![filter], &ConfigOptions::new())?
        .updated_node
        .expect("filter accepted");
    let limited = filtered.with_fetch(Some(1)).expect("fetch accepted");
    assert_eq!(
        limited.partition_statistics(None)?.num_rows,
        Precision::Inexact(1)
    );
    let rejected = limited.try_pushdown_filters(
        vec![
            df_expr::lit(false),
            Arc::new(DynamicFilterPhysicalExpr::new(vec![], df_expr::lit(false))),
        ],
        &ConfigOptions::new(),
    )?;
    assert!(matches!(
        rejected.filters.as_slice(),
        [PushedDown::No, PushedDown::No]
    ));
    assert!(rejected.updated_node.is_none());
    Ok(())
}

#[rstest]
#[case(Operator::And, vec![30, 20], vec![30], vec![20], vec![])]
#[case(Operator::Or, vec![30, 10, 20], vec![30, 20], vec![30, 20], vec![30, 20])]
#[tokio::test]
async fn dynamic_filters_refresh_projected_bounds_and_keep_residuals(
    #[case] operator: Operator,
    #[case] unrestricted: Vec<i32>,
    #[case] above_bound: Vec<i32>,
    #[case] equal_bound: Vec<i32>,
    #[case] modular_bound: Vec<i32>,
) -> anyhow::Result<()> {
    let source = vortex_source()
        .await?
        .try_swapping_with_projection(&ProjectionExprs::from(vec![ProjectionExpr::new(
            Arc::new(df_expr::Column::new("b", 1)),
            "value",
        )]))?
        .unwrap();
    let column = Arc::new(df_expr::Column::new("value", 0)) as Arc<dyn PhysicalExpr>;
    let above = |value| {
        Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&column),
            Operator::Gt,
            df_expr::lit(value),
        )) as Arc<dyn PhysicalExpr>
    };
    let bound = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&column)],
        df_expr::lit(true),
    ));
    let pushed = source.try_pushdown_filters(
        vec![Arc::new(df_expr::BinaryExpr::new(
            above(15_i32),
            operator,
            Arc::clone(&bound) as Arc<dyn PhysicalExpr>,
        ))],
        &ConfigOptions::new(),
    )?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::No]));
    let source = pushed.updated_node.unwrap();
    assert!(source.with_fetch(Some(1)).is_none());
    let mut visited = false;
    source.apply_expressions(&mut |expression| {
        expression.apply(|expr| {
            visited |= expr.is::<DynamicFilterPhysicalExpr>();
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    assert!(visited);
    // A non-native dynamic predicate now runs in the DF callback, retaining the
    // static restriction and the outer Boolean operator.
    let modular = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&column),
            Operator::Modulo,
            df_expr::lit(2_i32),
        )),
        Operator::Eq,
        df_expr::lit(1_i32),
    ));
    for (predicate, expected) in [
        (df_expr::lit(true), unrestricted.clone()),
        (above(25_i32), above_bound),
        (
            Arc::new(df_expr::BinaryExpr::new(
                Arc::clone(&column),
                Operator::Eq,
                df_expr::lit(20_i32),
            )) as Arc<dyn PhysicalExpr>,
            equal_bound,
        ),
        (modular as Arc<dyn PhysicalExpr>, modular_bound),
    ] {
        let stream = source.open(0, SessionContext::new().task_ctx())?;
        let schema = stream.schema();
        bound.update(predicate)?;
        let batch = concat_batches(&schema, &stream.try_collect::<Vec<_>>().await?)?;
        assert_eq!(
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            expected
        );
    }
    Ok(())
}

// A residual cannot recover rows dropped by a partially converted filter. The pushed comparison
// makes `-0.0` equal to `+0.0`, as DataFusion does, so both zero rows must survive the scan and
// the residual filter.
#[rstest]
#[case::static_filter(false)]
#[case::dynamic_filter(true)]
#[tokio::test]
async fn floating_filters_keep_signed_zero_matches(#[case] is_dynamic: bool) -> anyhow::Result<()> {
    let source = vortex_source_from_batch(arrow_array::record_batch!(
        ("value", Float64, vec![-0.0, 0.0]),
        ("id", Int32, vec![1, 1])
    )?)
    .await?;
    let value = Arc::new(df_expr::Column::new("value", 0)) as Arc<dyn PhysicalExpr>;
    let id = Arc::new(df_expr::Column::new("id", 1)) as Arc<dyn PhysicalExpr>;
    let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&value), Arc::clone(&id)],
        df_expr::lit(true),
    ));
    let predicate = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::BinaryExpr::new(
            value,
            Operator::Eq,
            df_expr::lit(0.0_f64),
        )),
        Operator::And,
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                id,
                Operator::Modulo,
                df_expr::lit(2_i32),
            )),
            Operator::Eq,
            df_expr::lit(1_i32),
        )),
    )) as Arc<dyn PhysicalExpr>;
    let predicate = if is_dynamic {
        predicate
    } else {
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("value", 0)),
            Operator::Eq,
            df_expr::lit(0.0_f64),
        )) as Arc<dyn PhysicalExpr>
    };
    let offered = if is_dynamic {
        Arc::clone(&dynamic) as Arc<dyn PhysicalExpr>
    } else {
        Arc::clone(&predicate)
    };
    let pushed = source.try_pushdown_filters(vec![offered], &ConfigOptions::new())?;
    let source = pushed.updated_node.unwrap_or_else(|| Arc::new(source));
    dynamic.update(Arc::clone(&predicate))?;
    let residual = Arc::new(FilterExec::try_new(
        predicate,
        Arc::new(DataSourceExec::new(source)),
    )?);
    let batches =
        datafusion_physical_plan::collect(residual, SessionContext::new().task_ctx()).await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    Ok(())
}

/// Extension dtypes covered by both static and dynamic filter tests.
enum ExtensionFilterType {
    Uuid,
    Json,
}

/// The struct that holds the value column in the nested extension tests.
#[derive(Clone, Copy, Debug)]
enum Parent {
    Plain,
    /// An extension type without plugins, so that its export is its storage.
    Extension,
}

/// Input values and Arrow metadata shared by the static and dynamic extension filter tests.
struct ExtensionFilterFixture {
    session: VortexSession,
    batch: RecordBatch,
    /// Storage-typed literals in batch order, with a null in the final row.
    values: Vec<ScalarValue>,
}

impl ExtensionFilterFixture {
    fn new(extension_type: ExtensionFilterType) -> anyhow::Result<Self> {
        let session = VortexSession::default();
        vortex_json::initialize(&session);

        let (field, values) = match extension_type {
            ExtensionFilterType::Uuid => {
                let mut field = Field::new("value", DataType::FixedSizeBinary(16), true);
                field.try_with_extension_type(ArrowUuid)?;

                (
                    field,
                    vec![
                        ScalarValue::FixedSizeBinary(16, Some(b"0123456789abcde1".to_vec())), //
                        ScalarValue::FixedSizeBinary(16, Some(b"0123456789abcde2".to_vec())), //
                        ScalarValue::FixedSizeBinary(16, Some(b"0123456789abcde3".to_vec())), //
                        ScalarValue::FixedSizeBinary(16, None),                               //
                    ],
                )
            }
            ExtensionFilterType::Json => {
                let mut field = Field::new("value", DataType::Utf8, true);
                field.try_with_extension_type(ArrowJson::default())?;

                (
                    field,
                    vec![
                        ScalarValue::Utf8(Some(r#"{"x":1}"#.into())), //
                        ScalarValue::Utf8(Some(r#"{"x":2}"#.into())), //
                        ScalarValue::Utf8(Some(r#"{"x":3}"#.into())), //
                        ScalarValue::Utf8(None),                      //
                    ],
                )
            }
        };

        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                field,
            ])),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
                ScalarValue::iter_to_array(values.iter().cloned())?,
            ],
        )?;

        Ok(Self {
            session,
            batch,
            values,
        })
    }

    fn column(&self) -> Arc<dyn PhysicalExpr> {
        Arc::new(df_expr::Column::new(self.batch.schema().field(1).name(), 1))
    }

    fn literal(&self, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(df_expr::Literal::new(self.values[index].clone()))
    }

    fn comparison(&self, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(df_expr::BinaryExpr::new(
            self.column(),
            Operator::Eq,
            self.literal(index),
        ))
    }

    fn membership(&self) -> anyhow::Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(df_expr::InListExpr::try_new(
            self.column(),
            vec![self.literal(1), self.literal(1)],
            false,
            &self.batch.schema(),
        )?))
    }

    async fn source(&self) -> anyhow::Result<VortexDataSource> {
        vortex_source_from_batch_with_session(self.batch.clone(), &self.session).await
    }

    /// Moves the value column into a `parent` struct, beside a `key` field that copies `id`.
    ///
    /// [`Parent::Extension`] registers [`AnyStorage`] and enables a test edition that permits it,
    /// so the fixture can write and read `parent` as an extension value.
    fn nested_batch(&self, parent: Parent) -> anyhow::Result<RecordBatch> {
        let schema = self.batch.schema();
        let fields = Fields::from(vec![
            Field::new("key", DataType::Int32, false),
            schema.field(1).clone(),
        ]);
        let mut parent_field = Field::new_struct("parent", fields.clone(), false);
        if matches!(parent, Parent::Extension) {
            let storage = self
                .session
                .arrow()
                .from_arrow_datatype(parent_field.data_type(), Nullability::NonNullable)?;
            let parent_dtype = AnyStorage::dtype(storage)?;
            self.session.dtypes().register(AnyStorage);

            let edition = EditionId::new("datafusion-test", 2026, 11, 0);
            let editions = self.session.editions();
            editions.declare_edition(Edition {
                id: edition,
                immutable: true,
                min_library_version: None,
            })?;
            editions.declare_inclusion(EditionInclusion::new(
                ComponentKind::DType,
                &parent_dtype.id(),
                edition,
            ))?;
            self.session.enable_edition(edition)?;

            parent_field
                .metadata_mut()
                .extend(encode_arrow_ext_metadata(&parent_dtype)?);
        }

        let parents = StructArray::try_new(
            fields,
            vec![
                Arc::clone(self.batch.column(0)),
                Arc::clone(self.batch.column(1)),
            ],
            None,
        )?;
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(vec![schema.field(0).clone(), parent_field])),
            vec![Arc::clone(self.batch.column(0)), Arc::new(parents)],
        )?)
    }
}

/// Reads `parent.<name>` from a batch that [`ExtensionFilterFixture::nested_batch`] built.
fn parent_field_expr(schema: &Schema, name: &str) -> anyhow::Result<Arc<dyn PhysicalExpr>> {
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        get_field(),
        vec![
            Arc::new(df_expr::Column::new("parent", 1)),
            df_expr::lit(name),
        ],
        schema,
        Arc::new(ConfigOptions::new()),
    )?))
}

/// Collects row identifiers so the tests compare the scan restriction separately from its residual.
async fn scan_ids(plan: Arc<dyn ExecutionPlan>) -> anyhow::Result<Vec<i32>> {
    let batches = datafusion_physical_plan::collect(plan, SessionContext::new().task_ctx()).await?;

    Ok(batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect())
}

#[rstest]
#[case::uuid(ExtensionFilterType::Uuid)]
#[case::json(ExtensionFilterType::Json)]
#[tokio::test]
async fn test_extension_comparison_literals_are_pushed_down(
    #[case] extension_type: ExtensionFilterType,
    #[values(false, true)] reverse_operands: bool,
) -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(extension_type)?;
    let (left, right) = if reverse_operands {
        (fixture.literal(1), fixture.column())
    } else {
        (fixture.column(), fixture.literal(1))
    };

    let filter = Arc::new(df_expr::BinaryExpr::new(left, Operator::Eq, right));
    let pushed = fixture
        .source()
        .await?
        .try_pushdown_filters(vec![filter], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));
    let source = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not pushed"))?;

    assert_eq!(scan_ids(Arc::new(DataSourceExec::new(source))).await?, [2]);

    Ok(())
}

#[rstest]
#[case::uuid(ExtensionFilterType::Uuid)]
#[case::json(ExtensionFilterType::Json)]
#[tokio::test]
async fn test_extension_membership_literals_are_pushed_down(
    #[case] extension_type: ExtensionFilterType,
) -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(extension_type)?;
    let pushed = fixture
        .source()
        .await?
        .try_pushdown_filters(vec![fixture.membership()?], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));
    let source = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not pushed"))?;

    assert_eq!(scan_ids(Arc::new(DataSourceExec::new(source))).await?, [2]);

    Ok(())
}

#[rstest]
#[case::uuid(ExtensionFilterType::Uuid)]
#[case::json(ExtensionFilterType::Json)]
#[tokio::test]
async fn test_dynamic_extension_literals_refresh_and_keep_residuals(
    #[case] extension_type: ExtensionFilterType,
) -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(extension_type)?;
    let bound = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![fixture.column()],
        df_expr::lit(true),
    ));
    let pushed = fixture.source().await?.try_pushdown_filters(
        vec![Arc::clone(&bound) as Arc<dyn PhysicalExpr>],
        &ConfigOptions::new(),
    )?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::No]));
    let source = pushed
        .updated_node
        .ok_or_else(|| anyhow!("dynamic filter was not pushed"))?;
    let distinct = Arc::new(df_expr::BinaryExpr::new(
        fixture.column(),
        Operator::IsNotDistinctFrom,
        fixture.literal(1),
    ));

    for (predicate, expected_scan, expected_result) in [
        (df_expr::lit(true), vec![1, 2, 3, 4], vec![1, 2, 3, 4]), //
        (fixture.comparison(0), vec![1], vec![1]),                //
        (fixture.comparison(2), vec![3], vec![3]),                //
        (fixture.comparison(3), vec![], vec![]),                  //
        (fixture.membership()?, vec![2], vec![2]),                //
        (distinct as Arc<dyn PhysicalExpr>, vec![2], vec![2]),    //
    ] {
        bound.update(predicate)?;
        let scan = Arc::new(DataSourceExec::new(Arc::clone(&source))) as Arc<dyn ExecutionPlan>;
        assert_eq!(scan_ids(Arc::clone(&scan)).await?, expected_scan);

        let residual = Arc::new(FilterExec::try_new(
            Arc::clone(&bound) as Arc<dyn PhysicalExpr>,
            scan.reset_state()?,
        )?);
        assert_eq!(scan_ids(residual).await?, expected_result);
    }

    Ok(())
}

/// The V2 source has no schema adapter, so a projection over an extension column must produce
/// batches with exactly the plan schema.
#[tokio::test]
async fn test_extension_projection_preserves_arrow_type() -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(ExtensionFilterType::Json)?;
    let projection = ProjectionExprs::from(vec![ProjectionExpr::new(fixture.column(), "value")]);
    let projected = fixture
        .source()
        .await?
        .try_swapping_with_projection(&projection)?
        .ok_or_else(|| anyhow!("projection was not swapped"))?;
    let plan = Arc::new(DataSourceExec::new(projected)) as Arc<dyn ExecutionPlan>;
    let plan_schema = plan.schema();

    let batches = datafusion_physical_plan::collect(plan, SessionContext::new().task_ctx()).await?;
    for batch in &batches {
        assert_eq!(batch.schema(), plan_schema);
    }

    let actual = concat_batches(&plan_schema, &batches)?;
    assert_eq!(actual.column(0), fixture.batch.column(1));

    Ok(())
}

#[tokio::test]
async fn test_build_rejects_extension_column_over_plain() -> anyhow::Result<()> {
    let session = VortexSession::default();
    vortex_json::initialize(&session);

    let batch = arrow_array::record_batch!(("value", Utf8, vec![r#"{"x":1}"#]))?;
    let data_source = data_source_from_batch(batch, &session).await?;

    let mut json_field = Field::new("value", DataType::Utf8, true);
    json_field.try_with_extension_type(ArrowJson::default())?;

    let error = VortexDataSource::builder(data_source, session)
        .with_arrow_schema(Arc::new(Schema::new(vec![json_field])))
        .build()
        .await
        .expect_err("the plain column must not scan as Json");
    assert!(
        error.to_string().contains(
            "Field value must name no Arrow extension type for Vortex DType utf8?, got Arrow extension type arrow.json"
        ),
        "{error}"
    );

    Ok(())
}

/// Nullable `Int32` fields with the given names.
fn int_fields(names: &[&str]) -> Fields {
    names
        .iter()
        .map(|name| Field::new(*name, DataType::Int32, true))
        .collect()
}

/// The schema `{id, s: {struct_children}, l: [{element_children}], extra_columns}`.
fn struct_and_list_schema(
    struct_children: &[&str],
    element_children: &[&str],
    extra_columns: &[&str],
) -> Schema {
    let element_field =
        Field::new_list_field(DataType::Struct(int_fields(element_children)), false);
    let mut fields = vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Struct(int_fields(struct_children)), false),
        Field::new_list("l", element_field, false),
    ];
    fields.extend(
        extra_columns
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, true)),
    );

    Schema::new(fields)
}

/// The source has no adapter that fills a missing field with nulls, so the builder must reject a
/// declared field that the source does not store, at any depth.
#[rstest]
#[case::matching(          &["a", "c"],      &["a"],      &[],        None)]
#[case::column(            &["a", "c"],      &["a"],      &["extra"], Some("extra"))]
#[case::struct_child(      &["a", "b", "c"], &["a"],      &[],        Some("s.b"))]
#[case::list_element_child(&["a", "c"],      &["a", "b"], &[],        Some("l.item.b"))]
#[tokio::test]
async fn test_build_rejects_declared_fields_missing_from_source(
    #[case] struct_children: &[&str],
    #[case] element_children: &[&str],
    #[case] extra_columns: &[&str],
    #[case] unstored_path: Option<&str>,
) -> anyhow::Result<()> {
    let stored_schema = struct_and_list_schema(&["a", "c"], &["a"], &[]);
    let stored_element_children = int_fields(&["a"]);
    let element_field =
        Field::new_list_field(DataType::Struct(stored_element_children.clone()), false);
    let elements = StructArray::new(
        stored_element_children,
        vec![Arc::new(Int32Array::from(vec![5, 6]))],
        None,
    );
    let batch = RecordBatch::try_new(
        Arc::new(stored_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StructArray::new(
                int_fields(&["a", "c"]),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(Int32Array::from(vec![3, 4])),
                ],
                None,
            )),
            Arc::new(ListArray::try_new(
                Arc::new(element_field),
                OffsetBuffer::from_lengths([1, 1]),
                Arc::new(elements),
                None,
            )?),
        ],
    )?;
    let session = VortexSession::default();
    let data_source = data_source_from_batch(batch, &session).await?;

    let declared_schema = struct_and_list_schema(struct_children, element_children, extra_columns);
    let result = VortexDataSource::builder(data_source, session)
        .with_arrow_schema(Arc::new(declared_schema))
        .build()
        .await;
    match unstored_path {
        None => {
            result?;
        }
        Some(unstored_path) => {
            let error = result.expect_err("the builder must reject an unstored declared field");
            let expected =
                format!("Arrow field {unstored_path} must be stored in the Vortex data source");
            assert!(error.to_string().contains(&expected), "{error}");
        }
    }

    Ok(())
}

/// The schema `{m: map<key_label: Int32, value_label: {value_children}>}`.
fn map_schema(key_label: &str, value_label: &str, value_children: &[&str]) -> Schema {
    Schema::new(vec![Field::new_map(
        "m",
        "entries",
        Field::new(key_label, DataType::Int32, false),
        Field::new(
            value_label,
            DataType::Struct(int_fields(value_children)),
            true,
        ),
        false,
        false,
    )])
}

/// Map entries pair the key and value by position, so a repeated label must not make the builder
/// check the value against the key.
#[rstest]
#[case::matching(       "key", "value", &["a"],      None)]
#[case::value_child(    "key", "value", &["a", "b"], Some("m.entries.value.b"))]
#[case::repeated_labels("x",   "x",     &["a", "b"], Some("m.entries.x.b"))]
#[tokio::test]
async fn test_build_rejects_map_values_missing_from_source(
    #[case] key_label: &str,
    #[case] value_label: &str,
    #[case] value_children: &[&str],
    #[case] unstored_path: Option<&str>,
) -> anyhow::Result<()> {
    let stored_schema = Arc::new(map_schema("key", "value", &["a"]));
    let DataType::Map(entries_field, _) = stored_schema.field(0).data_type() else {
        unreachable!("map_schema declares `m` as a map");
    };
    let DataType::Struct(entry_fields) = entries_field.data_type() else {
        unreachable!("Field::new_map declares the entries as a struct");
    };
    let values = StructArray::new(
        int_fields(&["a"]),
        vec![Arc::new(Int32Array::from(vec![5, 6]))],
        None,
    );
    let entries = StructArray::new(
        entry_fields.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(values)],
        None,
    );
    let map = MapArray::try_new(
        Arc::clone(entries_field),
        OffsetBuffer::from_lengths([1, 1]),
        entries,
        None,
        false,
    )?;
    let batch = RecordBatch::try_new(Arc::clone(&stored_schema), vec![Arc::new(map)])?;
    let session = VortexSession::default();
    let data_source = data_source_from_batch(batch, &session).await?;

    let declared_schema = map_schema(key_label, value_label, value_children);
    let result = VortexDataSource::builder(data_source, session)
        .with_arrow_schema(Arc::new(declared_schema))
        .build()
        .await;
    match unstored_path {
        None => {
            result?;
        }
        Some(unstored_path) => {
            let error = result.expect_err("the builder must reject an unstored declared field");
            let expected =
                format!("Arrow field {unstored_path} must be stored in the Vortex data source");
            assert!(error.to_string().contains(&expected), "{error}");
        }
    }

    Ok(())
}

/// A comparison on an extension field of a plain struct can be converted natively. The DataFusion
/// shim pushes the comparison through an extension parent.
#[rstest]
#[case::plain(Parent::Plain)]
#[case::extension(Parent::Extension)]
#[tokio::test]
async fn test_nested_extension_comparison_pushdown(
    #[case] parent: Parent,
    #[values(ExtensionFilterType::Uuid, ExtensionFilterType::Json)]
    extension_type: ExtensionFilterType,
) -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(extension_type)?;
    let batch = fixture.nested_batch(parent)?;
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        parent_field_expr(&batch.schema(), "value")?,
        Operator::Eq,
        fixture.literal(1),
    ));
    let source = vortex_source_from_batch_with_session(batch, &fixture.session).await?;

    let pushed = source.try_pushdown_filters(vec![predicate], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));
    let source = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not pushed"))?;

    assert_eq!(scan_ids(Arc::new(DataSourceExec::new(source))).await?, [2]);

    Ok(())
}

/// A plain field of an extension struct reads through its storage in the scan, both in a filter
/// and in a projection.
#[tokio::test]
async fn test_get_field_through_extension_storage_is_pushed_down() -> anyhow::Result<()> {
    let fixture = ExtensionFilterFixture::new(ExtensionFilterType::Uuid)?;
    let batch = fixture.nested_batch(Parent::Extension)?;
    let key = parent_field_expr(&batch.schema(), "key")?;
    let source = vortex_source_from_batch_with_session(batch, &fixture.session).await?;

    let filter: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&key),
        Operator::Eq,
        df_expr::lit(2i32),
    ));
    let pushed = source.try_pushdown_filters(vec![filter], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));
    let filtered = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not pushed"))?;
    assert_eq!(
        scan_ids(Arc::new(DataSourceExec::new(filtered))).await?,
        [2]
    );

    let projection = ProjectionExprs::from(vec![ProjectionExpr::new(key, "key")]);
    let projected = source
        .try_swapping_with_projection(&projection)?
        .ok_or_else(|| anyhow!("projection was not swapped"))?;
    assert_eq!(
        scan_ids(Arc::new(DataSourceExec::new(projected))).await?,
        [1, 2, 3, 4]
    );

    Ok(())
}

#[tokio::test]
async fn test_double_projection_swap_composes_against_current_output() -> anyhow::Result<()> {
    let source = vortex_source().await?;
    let col = |name: &str, idx| Arc::new(df_expr::Column::new(name, idx)) as Arc<dyn PhysicalExpr>;
    let bin = |l, op, r| Arc::new(df_expr::BinaryExpr::new(l, op, r)) as Arc<dyn PhysicalExpr>;
    let swap = |src: &dyn DataSource,
                exprs: Vec<(&str, Arc<dyn PhysicalExpr>)>|
     -> anyhow::Result<Arc<dyn DataSource>> {
        let proj = ProjectionExprs::from(
            exprs
                .into_iter()
                .map(|(alias, expr)| ProjectionExpr::new(expr, alias))
                .collect::<Vec<_>>(),
        );
        src.try_swapping_with_projection(&proj)?
            .ok_or_else(|| anyhow!("projection was not swapped"))
    };
    let collect = |src: Arc<dyn DataSource>| async move {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(DataSourceExec::new(src));
        datafusion_physical_plan::collect(plan, SessionContext::new().task_ctx()).await
    };

    // Reversing and renaming columns, then selecting `a@0` (original `b`).
    let reversed = swap(&source, vec![("a", col("b", 1)), ("b", col("a", 0))])?;
    let selected = swap(reversed.as_ref(), vec![("out", col("a", 0))])?;
    assert_batches_eq!(
        [
            "+-----+", //
            "| out |", //
            "+-----+", //
            "| 30  |", //
            "| 10  |", //
            "| 20  |", //
            "+-----+", //
        ],
        &collect(selected).await?
    );

    // Composing a literal alongside a renamed column.
    let renamed = swap(&source, vec![("x", col("b", 1))])?;
    let with_lit = swap(
        renamed.as_ref(),
        vec![("one", df_expr::lit(1_i32)), ("y", col("x", 0))],
    )?;
    assert_batches_eq!(
        [
            "+-----+----+",
            "| one | y  |",
            "+-----+----+",
            "| 1   | 30 |",
            "| 1   | 10 |",
            "| 1   | 20 |",
            "+-----+----+",
        ],
        &collect(with_lit).await?
    );

    // Unsupported first swap (leftover projection), composed with a second swap + filter pushdown,
    // and also with the unsupported column dropped.
    let leftover = swap(
        &source,
        vec![
            ("b_val", col("b", 1)),
            (
                "odd",
                bin(col("a", 0), Operator::Modulo, df_expr::lit(2_i32)),
            ),
        ],
    )?;
    let composed = swap(
        leftover.as_ref(),
        vec![
            (
                "odd_plus_10",
                bin(col("odd", 1), Operator::Plus, df_expr::lit(10_i32)),
            ),
            ("b_out", col("b_val", 0)),
        ],
    )?;
    let pushed = composed.try_pushdown_filters(
        vec![bin(col("b_out", 1), Operator::Gt, df_expr::lit(15_i32))],
        &ConfigOptions::new(),
    )?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));
    assert_batches_eq!(
        [
            "+-------------+-------+",
            "| odd_plus_10 | b_out |",
            "+-------------+-------+",
            "| 11          | 30    |",
            "| 11          | 20    |",
            "+-------------+-------+",
        ],
        &collect(
            pushed
                .updated_node
                .ok_or_else(|| anyhow!("filter not pushed"))?
        )
        .await?
    );

    let dropped = swap(leftover.as_ref(), vec![("b_only", col("b_val", 0))])?;
    assert_batches_eq!(
        [
            "+--------+",
            "| b_only |",
            "+--------+",
            "| 30     |",
            "| 10     |",
            "| 20     |",
            "+--------+",
        ],
        &collect(dropped).await?
    );

    // Supported first swap followed by an unsupported second swap.
    let pushed_first = swap(
        &source,
        vec![
            ("a1", bin(col("a", 0), Operator::Plus, df_expr::lit(1_i32))),
            ("b1", col("b", 1)),
        ],
    )?;
    let unsupported_second = swap(
        pushed_first.as_ref(),
        vec![
            (
                "a1_odd",
                bin(col("a1", 0), Operator::Modulo, df_expr::lit(2_i32)),
            ),
            ("b2", col("b1", 1)),
        ],
    )?;
    assert_batches_eq!(
        [
            "+--------+----+",
            "| a1_odd | b2 |",
            "+--------+----+",
            "| 0      | 30 |",
            "| 1      | 10 |",
            "| 0      | 20 |",
            "+--------+----+",
        ],
        &collect(unsupported_second).await?
    );

    Ok(())
}

#[tokio::test]
async fn test_repeated_projection_does_not_duplicate_volatile_expr() -> anyhow::Result<()> {
    let session = VortexSession::default();
    let batch = arrow_array::record_batch!(("a", Int32, vec![1, 2, 3, 4, 5]))?;
    let schema = batch.schema();
    let data_source = data_source_from_batch(batch, &session).await?;
    let table = Arc::new(VortexTable::new(data_source, session, schema));

    let ctx = SessionContext::new();
    ctx.register_table("t", table)?;

    let batches = ctx
        .sql("SELECT r AS x, r AS y FROM (SELECT random() AS r FROM t) AS s")
        .await?
        .collect()
        .await?;

    let mut row_count = 0usize;
    for batch in &batches {
        let xs = batch.column(0).as_primitive::<Float64Type>().values();
        let ys = batch.column(1).as_primitive::<Float64Type>().values();
        assert_eq!(xs, ys);
        row_count += batch.num_rows();
    }
    assert_eq!(row_count, 5);
    Ok(())
}

struct AdvisoryConverter(Arc<AtomicUsize>);

impl ExpressionConverter for AdvisoryConverter {
    fn try_convert(
        &self,
        _expr: &Arc<dyn PhysicalExpr>,
        _schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        Ok(None)
    }

    fn try_convert_dynamic(
        &self,
        _expr: &Arc<dyn PhysicalExpr>,
        _schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Some(vortex_lit(true)))
    }
}

#[tokio::test]
async fn dynamic_filter_uses_advisory_conversion_and_keeps_residual() -> anyhow::Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let session = VortexSession::default();
    let batch = arrow_record_batch!(("a", Int32, vec![1, 2, 3]))?;
    let schema = batch.schema();
    let source = VortexDataSource::builder(data_source_from_batch(batch, &session).await?, session)
        .with_arrow_schema(schema)
        .with_expression_converter(Arc::new(AdvisoryConverter(Arc::clone(&calls))))
        .build()
        .await?;
    let filter = Arc::new(DynamicFilterPhysicalExpr::new(vec![], df_lit(true)));
    let pushed = source.try_pushdown_filters(vec![filter], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::No]));
    assert!(pushed.updated_node.is_some());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let exact = source.try_pushdown_filters(vec![df_lit(true)], &ConfigOptions::new())?;
    assert!(exact.updated_node.is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}

/// A filter on a kept field converts against the narrowed scan output and reads the field through
/// the narrowed struct.
#[tokio::test]
async fn test_filter_pushes_down_over_pruned_struct() -> anyhow::Result<()> {
    let strings = |values: [&str; 2]| Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
    let utf8 = |name: &str| Field::new(name, DataType::Utf8, false);
    let s = StructArray::try_new(
        vec![utf8("a"), utf8("b")].into(),
        vec![strings(["sa1", "sa2"]), strings(["sb1", "sb2"])],
        None,
    )?;
    let t = StructArray::try_new(
        vec![utf8("a"), utf8("x")].into(),
        vec![strings(["ta1", "ta2"]), strings(["tx1", "tx2"])],
        None,
    )?;
    let batch = RecordBatch::try_from_iter([
        ("s", Arc::new(s) as ArrayRef),
        ("t", Arc::new(t) as ArrayRef),
    ])?;
    let schema = batch.schema();
    let session = VortexSession::default();
    let converter = Arc::new(DefaultExpressionConverter::new(session.clone()).native_only());
    let source = VortexDataSource::builder(data_source_from_batch(batch, &session).await?, session)
        .with_arrow_schema(Arc::clone(&schema))
        .with_expression_converter(converter)
        .build()
        .await?;

    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(logical2physical(&col("s").field("a"), &schema), "s_a"),
        ProjectionExpr::new(
            logical2physical(&upper(col("t").field("x")), &schema),
            "upper_t_x",
        ),
    ]);
    let projected = source
        .try_swapping_with_projection(&projection)?
        .ok_or_else(|| anyhow!("projection was not swapped"))?;
    let filter: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("s_a", 0)),
        Operator::Eq,
        df_expr::lit("sa2"),
    ));
    let pushed = projected.try_pushdown_filters(vec![filter], &ConfigOptions::new())?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::Yes]));

    let filtered = pushed
        .updated_node
        .ok_or_else(|| anyhow!("filter was not added to the source"))?;
    let plan = Arc::new(DataSourceExec::new(filtered)) as Arc<dyn ExecutionPlan>;
    let display = displayable(plan.as_ref()).one_line().to_string();
    let batches = datafusion_physical_plan::collect(plan, SessionContext::new().task_ctx()).await?;

    assert!(
        display.contains(
            "projection=pack(s: $.s{a}, t: $.t{x}), \
             filter=(pack(s: $.s{a}, t: $.t{x}).s.a = \"sa2\")"
        ),
        "{display}"
    );
    assert_batches_eq!(
        [
            "+-----+-----------+",
            "| s_a | upper_t_x |",
            "+-----+-----------+",
            "| sa2 | TX2       |",
            "+-----+-----------+",
        ],
        &batches
    );

    Ok(())
}

#[tokio::test]
async fn dynamic_df_expression_case_refreshes_after_projection() -> anyhow::Result<()> {
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(2),
                None,
                Some(3),
                Some(4),
            ])) as ArrayRef,
        ),
        (
            "payload",
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
        ),
    ])?;
    let source = vortex_source_from_batch(batch.clone())
        .await?
        .try_swapping_with_projection(&ProjectionExprs::from(vec![
            ProjectionExpr::new(Arc::new(df_expr::Column::new("id", 0)), "value"),
            ProjectionExpr::new(Arc::new(df_expr::Column::new("payload", 1)), "payload"),
        ]))?
        .unwrap();
    let reference = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, true),
            Field::new("payload", DataType::Int64, false),
        ])),
        batch.columns().to_vec(),
    )?;
    let column = Arc::new(df_expr::Column::new("value", 0)) as Arc<dyn PhysicalExpr>;
    let bound = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&column)],
        df_expr::lit(true),
    ));
    let pushed = source.try_pushdown_filters(
        vec![Arc::clone(&bound) as Arc<dyn PhysicalExpr>],
        &ConfigOptions::new(),
    )?;
    assert!(matches!(pushed.filters.as_slice(), [PushedDown::No]));
    let source = pushed.updated_node.unwrap();
    for predicate in [
        lookup(Arc::new(Int64Array::from(vec![1])), Arc::clone(&column))?,
        routed(column)?,
    ] {
        let expected = predicate
            .evaluate(&reference)?
            .into_array_of_size(reference.num_rows())?;
        let expected = filter_record_batch(&reference, expected.as_boolean())?;
        let stream = source.open(0, SessionContext::new().task_ctx())?;
        let schema = stream.schema();
        bound.update(predicate)?;
        let actual = concat_batches(&schema, &stream.try_collect::<Vec<_>>().await?)?;
        assert_eq!(actual, expected);
    }
    Ok(())
}
