// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused plans for repeated projections of the same immutable resident file.

use std::ops::Range;
use std::sync::Arc;
use std::sync::Weak;

use parking_lot::Mutex;
use vortex::array::ArrayRef;
use vortex::array::expr::BoundExpression;
use vortex::dtype::DecimalType;
use vortex::dtype::PType;
use vortex::functions::select::Select;
use vortex::layout::LayoutReader;
use vortex::layout::scan::scan_builder::referenced_field_masks;
use vortex::layout::scan::split_by::SplitBy;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::pack::Pack;
use vortex_cuda_driver::CudaContext;

use crate::CudaDispatchMode;
use crate::CudaExecutionCtx;
use crate::CudaMemoryPool;
use crate::DictionaryExport;
use crate::IntegrationOptions;
use crate::VarBinExportLayout;
use crate::fused_filter::FusedScan;

// Allow large multi-split tables (e.g. 36–256 layout splits across several active projections)
// to retain prepared fused plans and device-resident split trees without thrashing their own LRU.
const MAX_PLANS: usize = 512;
const MAX_BOUNDARIES: usize = 1024 * 1024;

#[derive(Default)]
pub(super) struct ResidentPlans {
    device_resident: bool,
    plans: Mutex<Vec<PlanEntry>>,
    batches: Mutex<Vec<BatchEntry>>,
    boundaries: Mutex<Vec<(BoundExpression, Arc<[u64]>)>>,
}

struct PlanEntry {
    key: PlanKey,
    context: Weak<CudaContext>,
    pool: Option<Weak<dyn CudaMemoryPool>>,
    plan: Arc<Mutex<FusedScan>>,
}

#[derive(Clone, PartialEq)]
struct BatchKey {
    projection: BoundExpression,
    rows: Range<u64>,
    batching: SplitBy,
}

struct BatchEntry {
    key: BatchKey,
    batches: Arc<[ArrayRef]>,
}

#[derive(PartialEq)]
struct PlanKey {
    projection: BoundExpression,
    rows: Range<u64>,
    batching: SplitBy,
    fields: Vec<String>,
    integer: Vec<(String, PType)>,
    decimal: Vec<(String, DecimalType)>,
    dictionaries: Option<Vec<String>>,
    dictionary_policy: DictionaryExport,
    varbin: VarBinExportLayout,
    integration: IntegrationOptions,
    dispatch: CudaDispatchMode,
    require_gpu: bool,
}

#[derive(Clone)]
pub(crate) struct ResidentScanRequest {
    plans: Arc<ResidentPlans>,
    projection: BoundExpression,
    range: Range<u64>,
    batching: SplitBy,
}

fn projection_only(expr: &BoundExpression) -> bool {
    (expr.is_root() || expr.is::<Select>() || expr.is::<GetItem>() || expr.is::<Pack>())
        && expr.children().iter().all(projection_only)
}

impl ResidentPlans {
    pub(super) fn new(device_resident: bool) -> Self {
        Self {
            device_resident,
            ..Self::default()
        }
    }

    pub(super) fn request(
        self: &Arc<Self>,
        reader: &dyn LayoutReader,
        projection: &BoundExpression,
        range: &Range<u64>,
        batching: SplitBy,
    ) -> Option<ResidentScanRequest> {
        if range.is_empty() || range.end > reader.row_count() || !projection_only(projection) {
            return None;
        }
        let points = self.boundaries(reader, projection)?;
        let start = points.binary_search(&range.start).ok()?;
        let end = points.binary_search(&range.end).ok()?;
        match batching {
            SplitBy::Layout => {}
            SplitBy::LayoutSubSplitting { max_rows }
                if max_rows > 0
                    && points[start..=end]
                        .windows(2)
                        .all(|p| p[1] - p[0] <= max_rows) => {}
            _ => return None,
        }
        Some(ResidentScanRequest {
            plans: Arc::clone(self),
            projection: projection.clone(),
            range: range.clone(),
            batching,
        })
    }

    fn boundaries(
        &self,
        reader: &dyn LayoutReader,
        projection: &BoundExpression,
    ) -> Option<Arc<[u64]>> {
        let lookup = |entries: &[(BoundExpression, Arc<[u64]>)]| {
            entries
                .iter()
                .find(|(expr, _)| expr == projection)
                .map(|(_, points)| Arc::clone(points))
        };
        if let Some(points) = lookup(&self.boundaries.lock()) {
            return Some(points);
        }
        let masks = referenced_field_masks(projection, None).ok()?;
        let points: Arc<[u64]> = SplitBy::Layout
            .splits_bounded(reader, &(0..reader.row_count()), &masks, MAX_BOUNDARIES)
            .ok()?
            .into();
        let mut entries = self.boundaries.lock();
        if let Some(existing) = lookup(&entries) {
            return Some(existing);
        }
        if entries.len() < 32
            && entries.iter().map(|(_, p)| p.len()).sum::<usize>() + points.len() <= MAX_BOUNDARIES
        {
            entries.push((projection.clone(), Arc::clone(&points)));
        }
        Some(points)
    }
}

impl ResidentScanRequest {
    pub(crate) fn rows(&self) -> u64 {
        self.range.end - self.range.start
    }

    pub(crate) fn plan(
        &self,
        ctx: &CudaExecutionCtx,
        fields: Vec<String>,
    ) -> Option<Arc<Mutex<FusedScan>>> {
        let integration = ctx.cuda_session().integration_options();
        if !integration.prepared_scans {
            return None;
        }
        let key = PlanKey {
            projection: self.projection.clone(),
            rows: self.range.clone(),
            batching: self.batching,
            fields,
            integer: ctx.integer_export_fields.clone(),
            decimal: ctx.decimal_export_fields.clone(),
            dictionaries: ctx.dictionary_export_fields.clone(),
            dictionary_policy: ctx.cuda_session().dictionary_export(),
            varbin: ctx.cuda_session().varbin_export_layout(),
            integration,
            dispatch: ctx.dispatch_mode(),
            require_gpu: ctx.require_gpu_decode(),
        };
        let context = Arc::downgrade(ctx.stream().context());
        let pool = ctx.stream().1.as_ref().map(Arc::downgrade);
        let mut plans = self.plans.plans.lock();
        let position = plans.iter().position(|entry| {
            entry.key == key
                && Weak::ptr_eq(&entry.context, &context)
                && match (&entry.pool, &pool) {
                    (Some(a), Some(b)) => Weak::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                }
        });
        if let Some(index) = position {
            let entry = plans.remove(index);
            let plan = Arc::clone(&entry.plan);
            plans.push(entry);
            return Some(plan);
        }
        let evicted = (plans.len() == MAX_PLANS).then(|| plans.remove(0));
        let plan = Arc::default();
        plans.push(PlanEntry {
            key,
            context,
            pool,
            plan: Arc::clone(&plan),
        });
        drop(plans);
        // Device-buffer destructors can call the host allocator.
        drop(evicted);
        Some(plan)
    }

    pub(crate) fn can_cache_batches(&self, ctx: &CudaExecutionCtx) -> bool {
        self.plans.device_resident && ctx.cuda_session().integration_options().prepared_scans
    }

    pub(crate) fn cached_batches(&self, ctx: &CudaExecutionCtx) -> Option<Arc<[ArrayRef]>> {
        if !self.can_cache_batches(ctx) {
            return None;
        }
        let key = self.batch_key();
        let mut entries = self.plans.batches.lock();
        let index = entries.iter().position(|entry| entry.key == key)?;
        let entry = entries.remove(index);
        let batches = Arc::clone(&entry.batches);
        entries.push(entry);
        Some(batches)
    }

    pub(crate) fn store_batches(&self, batches: Arc<[ArrayRef]>) {
        if !self.plans.device_resident {
            return;
        }
        let key = self.batch_key();
        let mut entries = self.plans.batches.lock();
        if let Some(index) = entries.iter().position(|entry| entry.key == key) {
            let mut entry = entries.remove(index);
            entry.batches = batches;
            entries.push(entry);
            return;
        }
        let evicted = (entries.len() == MAX_PLANS).then(|| entries.remove(0));
        entries.push(BatchEntry { key, batches });
        drop(entries);
        drop(evicted);
    }

    fn batch_key(&self) -> BatchKey {
        BatchKey {
            projection: self.projection.clone(),
            rows: self.range.clone(),
            batching: self.batching,
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::expr::root;

    use super::*;

    fn test_request(plans: &Arc<ResidentPlans>, split: u64) -> VortexResult<ResidentScanRequest> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        Ok(ResidentScanRequest {
            plans: Arc::clone(plans),
            projection: root().bind(&dtype)?,
            range: split * 1024..(split + 1) * 1024,
            batching: SplitBy::Layout,
        })
    }

    #[test]
    fn resident_batches_cache_many_splits_only_when_device_resident() -> VortexResult<()> {
        let device_plans = Arc::new(ResidentPlans::new(true));
        for split in 0..48u64 {
            let req = test_request(&device_plans, split)?;
            let batch: Arc<[ArrayRef]> =
                vec![PrimitiveArray::from_iter([i32::try_from(split)?]).into_array()].into();
            req.store_batches(batch);
        }
        assert_eq!(device_plans.batches.lock().len(), 48);

        let host_plans = Arc::new(ResidentPlans::new(false));
        let host_req = test_request(&host_plans, 0)?;
        host_req.store_batches(vec![PrimitiveArray::from_iter([1i32]).into_array()].into());
        assert!(host_plans.batches.lock().is_empty());
        Ok(())
    }
}
