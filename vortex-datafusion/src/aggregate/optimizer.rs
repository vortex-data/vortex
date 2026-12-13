// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::Transformed;
use datafusion_common::tree_node::TreeNode;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_session::PhysicalOptimizerRule;

use super::VortexDistinctCountExec;
use super::VortexFusedDistinctExec;
use super::VortexFusedSingleAggExec;
use super::VortexPartialAggregateExec;

/// Pushes supported grouped aggregates into Vortex V2 file scans.
///
/// Register this rule after DataFusion's default physical optimizers with
/// `SessionStateBuilder::with_physical_optimizer_rule(Arc::new(VortexAggregatePushdown))`.
/// The rule visits children first so a final aggregate can recognize a rewritten partial
/// aggregate and a bounded sort can then push its limit into the fused aggregate.
#[derive(Debug)]
pub struct VortexAggregatePushdown;

impl PhysicalOptimizerRule for VortexAggregatePushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_up(|node| {
                if let Some(agg) = node.downcast_ref::<AggregateExec>() {
                    if let Some(fused) = VortexPartialAggregateExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexFusedDistinctExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexFusedSingleAggExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexDistinctCountExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                }
                if let Some(sort) = node.downcast_ref::<SortExec>()
                    && let Some(updated) = VortexFusedSingleAggExec::try_push_top_k(sort)?
                {
                    return Ok(Transformed::yes(updated));
                }
                Ok(Transformed::no(node))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "vortex_aggregate_pushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
