// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Physical plan rewrite for small unordered `LIMIT` queries over Vortex tables.

use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_physical_plan::limit::GlobalLimitExec;
use datafusion_physical_plan::limit::LocalLimitExec;

use crate::VortexSource;

/// Maximum `LIMIT` fetch size eligible for collapsing multi-partition file groups into a single
/// sequential group.
const MAX_SEQUENTIAL_LIMIT_FETCH: usize = 10_000;

/// Optimizes small unordered `GlobalLimitExec(fetch = K, skip = 0)` or
/// `CoalescePartitionsExec(fetch = K)` nodes directly above a Vortex [`DataSourceExec`] by
/// collapsing `file_groups` into a single sequential [`FileGroup`].
///
/// Without this rewrite, DataFusion launches one partition stream per file group concurrently,
/// eagerly opening and reading footers/chunks from many files before stopping once `K` rows are
/// produced. Collapsing to one sequential group with `with_limit(Some(fetch))` lets the earliest
/// file(s) satisfy `LIMIT K` without opening the remaining files.
pub fn optimize_vortex_limit(
    plan: &Arc<dyn ExecutionPlan>,
) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
    let (fetch, source_plan, wrap_global) = if let Some(gl) = plan.downcast_ref::<GlobalLimitExec>()
    {
        let Some(fetch) = gl.fetch() else {
            return Ok(None);
        };
        if gl.skip() != 0 || fetch == 0 || fetch > MAX_SEQUENTIAL_LIMIT_FETCH {
            return Ok(None);
        }
        let coal = gl.input().downcast_ref::<CoalescePartitionsExec>();
        let after_coal = coal.map_or_else(|| gl.input(), CoalescePartitionsExec::input);
        let local_limit = after_coal.downcast_ref::<LocalLimitExec>();
        let source_plan = local_limit.map_or(after_coal, LocalLimitExec::input);
        (fetch, source_plan, true)
    } else if let Some(coal) = plan.downcast_ref::<CoalescePartitionsExec>() {
        let Some(fetch) = coal.fetch() else {
            return Ok(None);
        };
        if fetch == 0 || fetch > MAX_SEQUENTIAL_LIMIT_FETCH {
            return Ok(None);
        }
        let local_limit = coal.input().downcast_ref::<LocalLimitExec>();
        let source_plan = local_limit.map_or_else(|| coal.input(), LocalLimitExec::input);
        (fetch, source_plan, false)
    } else {
        return Ok(None);
    };

    let Some(source_exec) = source_plan.downcast_ref::<DataSourceExec>() else {
        return Ok(None);
    };
    let Some(fsc) = source_exec.data_source().downcast_ref::<FileScanConfig>() else {
        return Ok(None);
    };
    if fsc.file_source().downcast_ref::<VortexSource>().is_none() || fsc.file_groups.len() <= 1 {
        return Ok(None);
    }

    let all_files: Vec<PartitionedFile> = fsc
        .file_groups
        .iter()
        .flat_map(|g| g.files().iter().cloned())
        .collect();
    let new_fsc = FileScanConfigBuilder::from(fsc.clone())
        .with_file_groups(vec![FileGroup::new(all_files)])
        .with_limit(Some(fetch))
        .build();
    let new_source: Arc<dyn ExecutionPlan> = Arc::new(DataSourceExec::new(Arc::new(new_fsc)));
    if wrap_global {
        Ok(Some(Arc::new(GlobalLimitExec::new(
            new_source,
            0,
            Some(fetch),
        ))))
    } else {
        Ok(Some(Arc::new(
            CoalescePartitionsExec::new(new_source).with_fetch(Some(fetch)),
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Int64Array;
    use arrow_array::RecordBatch;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use datafusion_datasource::file_scan_config::FileScanConfig;
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion_physical_plan::collect;
    use datafusion_physical_plan::limit::GlobalLimitExec;
    use datafusion_physical_plan::limit::LocalLimitExec;

    use super::*;
    use crate::common_tests::TestSessionContext;

    async fn make_multi_file_source(
        ctx: &TestSessionContext,
        num_files: usize,
        rows_per_file: i64,
    ) -> anyhow::Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        for file_idx in 0..num_files {
            let start = file_idx as i64 * rows_per_file;
            let ids = Arc::new(Int64Array::from_iter_values(start..start + rows_per_file));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ids])?;
            ctx.write_arrow_batch(format!("files/part_{file_idx}.vortex"), &batch)
                .await?;
        }
        let provider = ctx
            .table_provider("limit_tbl", "/files/", schema.as_ref().clone())
            .await?;
        let df = ctx.session.read_table(provider)?;
        let plan = df.create_physical_plan().await?;
        Ok(plan)
    }

    #[tokio::test]
    async fn collapses_global_limit_file_groups_into_single_group() -> anyhow::Result<()> {
        let ctx = TestSessionContext::new(true);
        let source = make_multi_file_source(&ctx, 4, 25).await?;
        let local: Arc<dyn ExecutionPlan> = Arc::new(LocalLimitExec::new(source, 10));
        let coalesce: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(local));
        let global: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(coalesce, 0, Some(10)));

        let rewritten = optimize_vortex_limit(&global)?
            .expect("small GlobalLimitExec over multi-group VortexSource should rewrite");

        let gl = rewritten
            .downcast_ref::<GlobalLimitExec>()
            .expect("outer node remains GlobalLimitExec");
        let ds = gl
            .input()
            .downcast_ref::<DataSourceExec>()
            .expect("input is collapsed DataSourceExec");
        let fsc = ds
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("FileScanConfig");
        assert_eq!(fsc.file_groups.len(), 1);
        assert_eq!(fsc.file_groups[0].len(), 4);
        assert_eq!(fsc.limit, Some(10));

        let batches = collect(rewritten, ctx.session.task_ctx()).await?;
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 10);
        Ok(())
    }

    #[tokio::test]
    async fn collapses_coalesce_partitions_with_fetch() -> anyhow::Result<()> {
        let ctx = TestSessionContext::new(true);
        let source = make_multi_file_source(&ctx, 3, 20).await?;
        let local: Arc<dyn ExecutionPlan> = Arc::new(LocalLimitExec::new(source, 7));
        let coalesce: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(local).with_fetch(Some(7)));

        let rewritten = optimize_vortex_limit(&coalesce)?.expect(
            "small CoalescePartitionsExec(fetch) over multi-group VortexSource should rewrite",
        );

        let coal = rewritten
            .downcast_ref::<CoalescePartitionsExec>()
            .expect("outer node remains CoalescePartitionsExec");
        assert_eq!(coal.fetch(), Some(7));
        let ds = coal
            .input()
            .downcast_ref::<DataSourceExec>()
            .expect("input is collapsed DataSourceExec");
        let fsc = ds
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("FileScanConfig");
        assert_eq!(fsc.file_groups.len(), 1);
        assert_eq!(fsc.file_groups[0].len(), 3);
        assert_eq!(fsc.limit, Some(7));

        let batches = collect(rewritten, ctx.session.task_ctx()).await?;
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 7);
        Ok(())
    }

    #[tokio::test]
    async fn skips_ineligible_limits() -> anyhow::Result<()> {
        let ctx = TestSessionContext::new(true);
        let source = make_multi_file_source(&ctx, 3, 10).await?;

        // Non-zero skip is not rewritten.
        let with_skip: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::clone(&source), 5, Some(10)));
        assert!(optimize_vortex_limit(&with_skip)?.is_none());

        // Fetch above threshold is not rewritten.
        let large_fetch: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(
            Arc::clone(&source),
            0,
            Some(MAX_SEQUENTIAL_LIMIT_FETCH + 1),
        ));
        assert!(optimize_vortex_limit(&large_fetch)?.is_none());

        // Zero fetch is not rewritten.
        let zero_fetch: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(source, 0, Some(0)));
        assert!(optimize_vortex_limit(&zero_fetch)?.is_none());

        // Single-file table (1 file group) is not rewritten.
        let single_ctx = TestSessionContext::new(true);
        let single_source = make_multi_file_source(&single_ctx, 1, 10).await?;
        let single_limit: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(single_source, 0, Some(5)));
        assert!(optimize_vortex_limit(&single_limit)?.is_none());
        Ok(())
    }
}
