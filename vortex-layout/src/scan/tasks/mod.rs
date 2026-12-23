// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Split scanning task implementation.

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use bit_vec::BitVec;
use futures::FutureExt;
use futures::future::BoxFuture;
use futures::future::Either;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::expr::BoundExpression;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_scan::row_mask::RowMask;
use vortex_session::VortexSession;

use crate::LayoutReaderRef;
use crate::scan::filter::FilterExpr;
use crate::scan::metrics::ScanRecorder;

/// This future returns the projected rows of one split or `None`.
pub(crate) type SplitFuture = BoxFuture<'static, VortexResult<Option<ArrayRef>>>;

/// The caller must exclude empty masks before task construction.
pub(crate) fn split_exec(ctx: &Arc<TaskContext>, read_mask: RowMask) -> VortexResult<SplitFuture> {
    prepare_split(ctx, read_mask, false)
}

/// A stream builds all its splits together. If the footer supplied the zone tables, register
/// the surviving projections together too, before any filter starts reading data.
pub(super) fn stream_split(
    ctx: &Arc<TaskContext>,
    read_mask: RowMask,
) -> VortexResult<SplitFuture> {
    let eager = ctx.filter.as_ref().is_some_and(|filter| {
        let rows = read_mask.row_range();
        filter.conjuncts().iter().enumerate().all(|(i, expr)| {
            filter.dynamic_updates(i).is_none() && ctx.reader.can_prune_without_io(&rows, expr)
        })
    });
    prepare_split(ctx, read_mask, eager)
}

fn prepare_split(
    ctx: &Arc<TaskContext>,
    read_mask: RowMask,
    eager: bool,
) -> VortexResult<SplitFuture> {
    if ctx.recorder.is_some() {
        split_exec_inner::<true>(ctx, read_mask, eager)
    } else {
        split_exec_inner::<false>(ctx, read_mask, eager)
    }
}

fn split_exec_inner<const TRACK_COUNTERS: bool>(
    ctx: &Arc<TaskContext>,
    read_mask: RowMask,
    eager: bool,
) -> VortexResult<SplitFuture> {
    let row_range = read_mask.row_range();
    let row_mask = read_mask.mask().clone();
    if ctx.filter.is_none() {
        return split_projection::<TRACK_COUNTERS>(ctx, &row_range, row_mask);
    }
    let prepare = prepare_filtered::<TRACK_COUNTERS>(Arc::clone(ctx), row_range, row_mask);
    if !eager {
        return Ok(attempted::<TRACK_COUNTERS>(ctx, async move {
            prepare.await?.await
        }));
    }

    // Resume pending pruning in the split task. Never wait for I/O during construction.
    let mut prepare = Box::pin(prepare);
    match prepare.as_mut().now_or_never() {
        Some(task) => Ok(attempted::<TRACK_COUNTERS>(ctx, task?)),
        None => Ok(attempted::<TRACK_COUNTERS>(ctx, async move {
            prepare.await?.await
        })),
    }
}

/// Project the rows selected by an already-evaluated `mask`.
fn split_projection<const TRACK_COUNTERS: bool>(
    ctx: &Arc<TaskContext>,
    row_range: &Range<u64>,
    mask: Mask,
) -> VortexResult<SplitFuture> {
    if mask.all_false() {
        return Ok(futures::future::ready(Ok(None)).boxed());
    }
    let projection =
        ctx.reader
            .projection_evaluation(row_range, &ctx.projection, MaskFuture::ready(mask))?;
    let session = ctx.session.clone();
    Ok(attempted::<TRACK_COUNTERS>(
        ctx,
        projection.map(move |array| array?.optimize_ctx(&session).map(Some)),
    ))
}

/// With recording enabled, this future counts the split when its task first runs.
fn attempted<const TRACK_COUNTERS: bool>(
    ctx: &Arc<TaskContext>,
    split: impl Future<Output = VortexResult<Option<ArrayRef>>> + Send + 'static,
) -> SplitFuture {
    if !TRACK_COUNTERS {
        return split.boxed();
    }
    let ctx = Arc::clone(ctx);
    async move {
        ctx.count::<TRACK_COUNTERS>(ScanRecorder::attempt_split);
        split.await
    }
    .boxed()
}

async fn prepare_filtered<const TRACK_COUNTERS: bool>(
    ctx: Arc<TaskContext>,
    row_range: Range<u64>,
    mut mask: Mask,
) -> VortexResult<impl Future<Output = VortexResult<Option<ArrayRef>>> + Send + 'static> {
    let filter = ctx.filter.as_ref().vortex_expect("filter exists");
    let mut dynamic_versions = vec![None; filter.conjuncts().len()];
    for (idx, version) in dynamic_versions.iter_mut().enumerate() {
        // Recheck dynamic conjuncts that change between pruning and evaluation.
        *version = filter.dynamic_updates(idx).map(|du| du.version());
        match prune_conjunct::<TRACK_COUNTERS>(
            &ctx,
            filter,
            idx,
            version.is_some(),
            &row_range,
            mask,
        )
        .await?
        {
            Pruning::Keep(kept) => mask = kept,
            Pruning::Reject(reason) => {
                // Count a rejection only when the task runs, even if pruning was ready.
                return Ok(Either::Left(async move {
                    ctx.count::<TRACK_COUNTERS>(reason);
                    Ok(None)
                }));
            }
        }
    }

    // Even unpolled projections can widen a nearby read. Register them only for splits
    // that survived pruning, but before polling the filter so their data can coalesce.
    let filter_mask = build_filter_mask::<TRACK_COUNTERS>(&ctx, &row_range, mask, dynamic_versions);
    let projection =
        ctx.reader
            .projection_evaluation(&row_range, &ctx.projection, filter_mask.clone())?;
    Ok(Either::Right(async move {
        if filter_mask.await?.all_false() {
            return Ok(None);
        }
        projection.await?.optimize_ctx(&ctx.session).map(Some)
    }))
}

fn build_filter_mask<const TRACK_COUNTERS: bool>(
    ctx: &Arc<TaskContext>,
    row_range: &Range<u64>,
    mut mask: Mask,
    mut dynamic_versions: Vec<Option<u64>>,
) -> MaskFuture {
    let ctx = Arc::clone(ctx);
    let row_range = row_range.clone();
    MaskFuture::new(mask.len(), async move {
        let reader = &ctx.reader;
        let filter = ctx.filter.as_ref().vortex_expect("filter exists");
        // Now we loop through the conjuncts in the preferred order and evaluate them.
        let mut remaining = BitVec::from_elem(filter.conjuncts().len(), true);
        while let Some(idx) = filter.next_conjunct(&remaining) {
            remaining.set(idx, false);
            let conjunct = &filter.conjuncts()[idx];

            // If the dynamic expression has changed since pruning, re-run the pruning.
            // Store the dynamic update once to avoid TOCTOU race condition
            let current_version = filter.dynamic_updates(idx).map(|du| du.version());
            if let Some(dv) = current_version
                && dynamic_versions[idx].is_none_or(|v| v < dv)
            {
                // The dynamic expression has been updated, re-run the pruning.
                dynamic_versions[idx] = Some(dv);
                let len = mask.len();
                match prune_conjunct::<TRACK_COUNTERS>(&ctx, filter, idx, true, &row_range, mask)
                    .await?
                {
                    Pruning::Keep(kept) => mask = kept,
                    Pruning::Reject(reason) => {
                        ctx.count::<TRACK_COUNTERS>(reason);
                        return Ok(Mask::new_false(len));
                    }
                }
            }

            let input_true_count = mask.true_count();
            let conjunct_mask = reader
                .filter_evaluation(&row_range, conjunct, MaskFuture::ready(mask))?
                .await?;
            filter.report_selectivity(
                idx,
                conditional_selectivity(input_true_count, conjunct_mask.true_count()),
            );

            // Filter evaluations return a mask already intersected with the input mask.
            mask = conjunct_mask;
            if mask.all_false() {
                ctx.count::<TRACK_COUNTERS>(ScanRecorder::empty_split_after_predicate);
                return Ok(mask);
            }
        }

        Ok(mask)
    })
}

enum Pruning {
    Keep(Mask),
    Reject(fn(&ScanRecorder)),
}

/// Applies whole-file statistics for a dynamic conjunct, then split statistics.
async fn prune_conjunct<const TRACK_COUNTERS: bool>(
    ctx: &TaskContext,
    filter: &FilterExpr,
    idx: usize,
    dynamic: bool,
    row_range: &Range<u64>,
    mask: Mask,
) -> VortexResult<Pruning> {
    let conjunct = &filter.conjuncts()[idx];

    // Static conjuncts are checked against whole-file statistics once per execution.
    // The reader caches the proof for each dynamic version.
    if dynamic && ctx.reader.can_prune_file(conjunct)? {
        return Ok(Pruning::Reject(ScanRecorder::prune_file));
    }

    let conjunct_mask = ctx
        .reader
        .split_pruning_evaluation(row_range, conjunct, mask.clone())?
        .await?;
    let mask = mask.bitand(&conjunct_mask);
    if !mask.all_false() {
        return Ok(Pruning::Keep(mask));
    }
    if TRACK_COUNTERS && !ctx.reader.split_pruning_is_statistics(conjunct)? {
        return Ok(Pruning::Reject(ScanRecorder::empty_split_after_predicate));
    }
    Ok(Pruning::Reject(ScanRecorder::prune_split))
}

fn conditional_selectivity(input_true_count: usize, output_true_count: usize) -> f64 {
    debug_assert!(input_true_count > 0);
    debug_assert!(output_true_count <= input_true_count);
    output_true_count as f64 / input_true_count as f64
}

/// Information needed to execute a single split task.
///
/// Row selection is evaluated before creating a split task so it's not included
pub(crate) struct TaskContext {
    /// The shared filter expression.
    pub filter: Option<Arc<FilterExpr>>,
    /// The layout reader.
    pub reader: LayoutReaderRef,
    /// The projection expression to apply to gather the scanned rows.
    pub projection: BoundExpression,
    /// The session the projected arrays are optimized with before the scan returns them.
    pub(crate) session: VortexSession,
    /// Records the events of this execution, or `None` when the scan has no usage sink.
    pub(super) recorder: Option<ScanRecorder>,
}

impl TaskContext {
    #[inline]
    pub(super) fn count<const TRACK_COUNTERS: bool>(&self, update: impl FnOnce(&ScanRecorder)) {
        if TRACK_COUNTERS && let Some(recorder) = &self.recorder {
            update(recorder);
        }
    }
}

#[cfg(test)]
mod tests;
