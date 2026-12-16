// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Delegates classic reads to the storage reader and reconstructs extension values on demand.

use std::any::Any;
use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::try_join;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ExtensionArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_functions::expr::bound_ext_pack_root;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::ExtensionLayout;
use crate::ArrayFuture;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::expr_cache::WeakExprCache;
use crate::segments::SegmentSource;

/// Reader for [`ExtensionLayout`].
pub(super) struct ExtensionReader {
    layout: ExtensionLayout,
    name: Arc<str>,
    session: VortexSession,
    storage: LayoutReaderRef,
    storage_root: BoundExpression,
    /// Reuse the rebound tree across splits because the storage reader caches by tree identity.
    rebound: WeakExprCache<Option<BoundExpression>>,
}

impl ExtensionReader {
    pub(super) fn try_new(
        layout: ExtensionLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<Self> {
        let storage = layout.storage()?.new_reader(
            format!("{name}.storage").into(),
            segment_source,
            session,
            ctx,
        )?;
        let storage_root = BoundExpression::new_root(layout.ext_dtype().storage_dtype().clone());

        Ok(Self {
            layout,
            name,
            session: session.clone(),
            storage,
            storage_root,
            rebound: WeakExprCache::with_shard_amount(8),
        })
    }

    /// Returns `expr` rebound to the storage, or `None` when it reads the extension values.
    fn storage_expr(&self, expr: &BoundExpression) -> VortexResult<Option<BoundExpression>> {
        if expr.is_root() {
            return Ok(None);
        }

        if let Some(rebound) = self.rebound.get_cloned(expr) {
            return Ok(rebound);
        }

        // Detach identity so an unchanged expression such as a literal does not keep its own weak
        // cache key alive.
        let rebound = rebind_to_storage(expr, self.layout.ext_dtype())?
            .map(|rebound| rebound.detach_identity());

        Ok(self.rebound.get_or_insert_with(expr, || rebound))
    }

    /// Reads the storage of the rows `mask` selects and wraps it back into extension values.
    fn project_values(
        &self,
        row_range: &Range<u64>,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let storage = self
            .storage
            .projection_evaluation(row_range, &self.storage_root, mask)?;
        let ext_dtype = self.layout.ext_dtype().clone();

        Ok(async move {
            let storage = storage.await?;

            Ok(ExtensionArray::try_new(ext_dtype, storage)?.into_array())
        }
        .boxed())
    }

    /// A conjunction can rule out rows with either side. A disjunction needs both sides,
    /// including when a nested predicate still needs the whole extension.
    fn can_prune_with(
        &self,
        expr: &BoundExpression,
        supports: &impl Fn(&BoundExpression) -> VortexResult<bool>,
    ) -> VortexResult<bool> {
        if let Some(storage_expr) = self.storage_expr(expr)? {
            return supports(&storage_expr);
        }

        match expr.as_opt::<Boolean>() {
            Some(BooleanOperator::And) => Ok(self.can_prune_with(expr.child(0), supports)?
                || self.can_prune_with(expr.child(1), supports)?),
            Some(BooleanOperator::Or) => Ok(self.can_prune_with(expr.child(0), supports)?
                && self.can_prune_with(expr.child(1), supports)?),
            None => Ok(false),
        }
    }

    fn eval_pruning(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
        split_only: bool,
    ) -> VortexResult<MaskFuture> {
        if mask.all_false() {
            return Ok(MaskFuture::ready(mask));
        }

        if let Some(storage_expr) = self.storage_expr(expr)? {
            return if split_only {
                self.storage
                    .split_pruning_evaluation(row_range, &storage_expr, mask)
            } else {
                self.storage
                    .pruning_evaluation(row_range, &storage_expr, mask)
            };
        }

        let Some(operator @ (BooleanOperator::And | BooleanOperator::Or)) =
            expr.as_opt::<Boolean>().copied()
        else {
            return Ok(MaskFuture::ready(mask));
        };

        // The storage reader requests zone maps before its futures are polled.
        if operator == BooleanOperator::Or {
            for child in expr.children() {
                if !self.can_prune_with(child, &|_| Ok(true))? {
                    return Ok(MaskFuture::ready(mask));
                }
            }
        }

        let lhs = self.eval_pruning(row_range, &expr.children()[0], mask.clone(), split_only)?;
        let rhs = self.eval_pruning(row_range, &expr.children()[1], mask.clone(), split_only)?;

        Ok(MaskFuture::new(mask.len(), async move {
            let (lhs, rhs) = try_join!(lhs, rhs)?;
            let combined = if operator == BooleanOperator::And {
                &lhs & &rhs
            } else {
                &lhs | &rhs
            };

            Ok(mask.bitand(&combined))
        }))
    }
}

impl LayoutReader for ExtensionReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn can_prune_file(&self, expr: &BoundExpression) -> VortexResult<bool> {
        self.can_prune_with(expr, &|storage_expr| {
            self.storage.can_prune_file(storage_expr)
        })
    }

    fn split_pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.eval_pruning(row_range, expr, mask, true)
    }

    fn split_pruning_is_statistics(&self, expr: &BoundExpression) -> VortexResult<bool> {
        if let Some(storage_expr) = self.storage_expr(expr)? {
            return self.storage.split_pruning_is_statistics(&storage_expr);
        }

        match expr.as_opt::<Boolean>().copied() {
            Some(BooleanOperator::And | BooleanOperator::Or) => Ok(self
                .split_pruning_is_statistics(&expr.children()[0])?
                && self.split_pruning_is_statistics(&expr.children()[1])?),
            _ => Ok(true),
        }
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        if field_mask.is_empty() {
            return Ok(());
        }

        // Field paths stop at the extension. An exact match on its root needs every storage field.
        self.storage
            .register_splits(&[FieldMask::All], split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.eval_pruning(row_range, expr, mask, false)
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if let Some(storage_expr) = self.storage_expr(expr)? {
            return self
                .storage
                .filter_evaluation(row_range, &storage_expr, mask);
        }

        let len = mask.len();
        let input = mask.clone();
        let values = self.project_values(row_range, mask)?;
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(len, async move {
            let (input, values) = try_join!(input, values)?;
            let predicate = values
                .apply_bound(&expr)?
                .fill_null(false)?
                .execute::<Mask>(&mut session.create_execution_ctx())?;

            Ok(input.intersect_by_rank(&predicate))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        if let Some(storage_expr) = self.storage_expr(expr)? {
            return self
                .storage
                .projection_evaluation(row_range, &storage_expr, mask);
        }

        let values = self.project_values(row_range, mask)?;
        if expr.is_root() {
            return Ok(values);
        }

        let expr = expr.clone();

        Ok(async move { values.await?.apply_bound(&expr) }.boxed())
    }
}

/// Rebinds `expr` from an extension root to its storage root via [`ExtPack`] optimization.
///
/// Returns `None` if any use of the root still requires reconstructing extension values.
///
/// [`ExtPack`]: vortex_functions::ext_pack::ExtPack
pub(super) fn rebind_to_storage(
    expr: &BoundExpression,
    ext_dtype: &ExtDTypeRef,
) -> VortexResult<Option<BoundExpression>> {
    let packed = bound_ext_pack_root(ext_dtype.clone());
    let substituted = expr
        .clone()
        .transform_down(|node| {
            if !node.is_root() {
                return Ok(Transformed::no(node));
            }

            Ok(Transformed {
                value: packed.clone(),
                order: TraversalOrder::Skip,
                changed: true,
            })
        })?
        .into_inner();

    let optimized = match substituted.try_optimize_recursive()? {
        Some(optimized) if optimized.dtype() == expr.dtype() => optimized,
        _ => substituted,
    };

    if contains_expr(&optimized, &packed) {
        return Ok(None);
    }

    Ok(Some(optimized))
}

fn contains_expr(expr: &BoundExpression, target: &BoundExpression) -> bool {
    expr == target
        || expr
            .children()
            .iter()
            .any(|child| contains_expr(child, target))
}
