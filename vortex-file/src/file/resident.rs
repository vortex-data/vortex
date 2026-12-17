// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_layout::ArrayFuture;
use vortex_layout::LayoutReader;
use vortex_layout::LayoutReaderRef;
use vortex_layout::RowSplits;
use vortex_layout::SplitRange;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::segment_hints::SegmentHintCollector;
use vortex_mask::Mask;

/// Forward operations to the original reader while opting into inline scan preparation.
pub(super) struct ResidentReader(pub(super) LayoutReaderRef);

impl LayoutReader for ResidentReader {
    fn is_resident(&self) -> bool {
        true
    }

    fn name(&self) -> &Arc<str> {
        self.0.name()
    }

    fn dtype(&self) -> &DType {
        self.0.dtype()
    }

    fn as_any(&self) -> &dyn Any {
        self.0.as_any()
    }

    fn row_count(&self) -> u64 {
        self.0.row_count()
    }

    fn can_prune_file(&self, expr: &BoundExpression) -> VortexResult<bool> {
        self.0.can_prune_file(expr)
    }

    fn scan_metadata_declined(&self, reason: &str) {
        self.0.scan_metadata_declined(reason)
    }

    fn scan_metadata(
        &self,
        projection: &BoundExpression,
        range: &Range<u64>,
        batching: SplitBy,
    ) -> Option<Arc<dyn Any + Send + Sync>> {
        self.0.scan_metadata(projection, range, batching)
    }

    fn evaluate_filter_together(&self) -> bool {
        self.0.evaluate_filter_together()
    }

    fn register_splits(
        &self,
        fields: &[FieldMask],
        range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.0.register_splits(fields, range, splits)
    }

    fn register_segment_hints(
        &self,
        fields: &[FieldMask],
        range: &SplitRange,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<()> {
        self.0.register_segment_hints(fields, range, hints)
    }

    fn split_pruning_is_statistics(&self, expr: &BoundExpression) -> VortexResult<bool> {
        self.0.split_pruning_is_statistics(expr)
    }

    fn split_pruning_evaluation(
        &self,
        range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.0.split_pruning_evaluation(range, expr, mask)
    }

    fn pruning_evaluation(
        &self,
        range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.0.pruning_evaluation(range, expr, mask)
    }

    fn filter_evaluation(
        &self,
        range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        self.0.filter_evaluation(range, expr, mask)
    }

    fn projection_evaluation(
        &self,
        range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        self.0.projection_evaluation(range, expr, mask)
    }
}
