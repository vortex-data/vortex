// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use bit_vec::BitVec;
use rustc_hash::FxHashSet;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Bool;
use vortex_array::arrays::Constant;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_expr::stats::StatsSessionExt;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::between::Between;
use vortex_functions::between::find_between;
use vortex_io::request::IoBatch;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoIntent;
use vortex_io::request::IoRequest;
use vortex_io::request::IoRequestId;
use vortex_io::request::IoResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::FILTERED_ROWS_PER_CHUNK;
use super::PreparedScan;
use super::SegmentLocation;
use super::SelectedRows;
use super::adaptor::AdaptorStep;
use super::adaptor::Piece;
use super::adaptor::ScanAdaptor;
use super::projection::ProjectionPlanner;
use super::segment_target;
use crate::execution::filter_expr::FilterExpr;
use crate::execution::pipeline::Scan;
use crate::execution::pipeline::Split;
use crate::plan::Eval;
use crate::plan::FilterPlan;
use crate::plan::PlanRef;
use crate::plan::RowIdx;
use crate::plan::Zoned;
use crate::plan::builtins::zoned::contains_stat_fn;
use crate::plan::optimize;
use crate::plan::plan_row_idx_expression;
use crate::planning::planner::Planner;
use crate::planning::planner::PlannerOutput;
use crate::planning::planner::State;
use crate::source::SegmentId;

/// Plans and adaptive conjunct ordering shared by every chunk of a scan.
pub struct FilterPlans {
    expression: FilterExpr,
    predicates: Vec<PlanRef>,
    /// A metadata-only pruning plan per conjunct, where the conjunct has one.
    pruning: Vec<Option<PlanRef>>,
}

impl FilterPlans {
    /// Plans `expression`'s conjuncts over `root`.
    ///
    /// With `skip_unselective_dynamic`, a dynamic conjunct that kept almost every row on its last
    /// chunks is switched off, skipping both its zone pruning and its evaluation, until its dynamic
    /// values change. Only enable it when the producer of the dynamic expressions applies them
    /// again. [`find_between`] only merges comparisons against literals, so a switched-off
    /// conjunct never carries a static restriction with it.
    pub(crate) fn new(
        expression: BoundExpression,
        root: &PlanRef,
        session: &VortexSession,
        skip_unselective_dynamic: bool,
    ) -> VortexResult<Self> {
        let expression = if session.stats().has_rewrite_for(Between.id()) {
            find_between(expression)?
        } else {
            expression
        };
        let expression =
            FilterExpr::new(expression).with_skip_unselective_dynamic(skip_unselective_dynamic);
        let predicates = expression
            .conjuncts()
            .iter()
            .map(|expr| {
                // Keep the selection visible to the predicate's leaves when planning reads.
                optimize(
                    plan_row_idx_expression(expr.clone(), root.clone(), session)?,
                    session,
                )
            })
            .collect::<VortexResult<_>>()?;
        let pruning = expression
            .conjuncts()
            .iter()
            .map(|expr| {
                expr.falsify(session)?
                    .map(|pruning| {
                        optimize(
                            plan_row_idx_expression(pruning, root.clone(), session)?,
                            session,
                        )
                    })
                    .transpose()
            })
            .map(|plan| {
                let plan = plan?;
                match plan {
                    Some(plan) if metadata_only(&plan)? => Ok(Some(plan)),
                    _ => Ok(None),
                }
            })
            .collect::<VortexResult<_>>()?;
        Ok(Self {
            expression,
            predicates,
            pruning,
        })
    }

    /// Whether dynamic conjuncts that keep almost every row are switched off.
    pub(crate) fn skips_unselective_dynamic(&self) -> bool {
        self.expression.skips_unselective_dynamic()
    }

    /// Whether the conjunct is a dynamic conjunct that is currently switched off.
    #[cfg(test)]
    pub(crate) fn is_switched_off(&self, conjunct_idx: usize) -> bool {
        self.expression.is_switched_off(conjunct_idx)
    }

    /// The pruning plans of every conjunct that has one.
    #[cfg(test)]
    pub(crate) fn pruning(&self) -> impl Iterator<Item = &PlanRef> {
        self.pruning.iter().flatten()
    }

    /// The pruning plans worth running before a scan of `rows` rows.
    ///
    /// A scan of at most one filtered chunk evaluates its conjuncts on that chunk next, so
    /// pruning it first saves little and delays the chunk. Pruning a dynamic conjunct such as a
    /// join's key bounds also proves its current predicate over the zones again. Without those
    /// plans, TPC-DS at SF1, whose join probes are mostly scans of one chunk, ran 3% faster, and
    /// SF10 was unchanged.
    pub(crate) fn pruning_over(&self, rows: u64) -> impl Iterator<Item = &PlanRef> {
        let small = rows <= FILTERED_ROWS_PER_CHUNK as u64;
        self.pruning
            .iter()
            .enumerate()
            .filter(move |(idx, _)| !small || self.expression.dynamic_updates(*idx).is_none())
            .filter(|(idx, _)| !self.expression.is_switched_off(*idx))
            .filter_map(|(_, plan)| plan.as_ref())
    }
}

/// A pruning plan must not fetch data, materialize row indices, or execute unresolved statistics
/// when its requested statistics are unavailable.
fn metadata_only(plan: &PlanRef) -> VortexResult<bool> {
    if plan
        .as_opt::<Zoned>()
        .is_some_and(|zoned| zoned.is_pruning())
    {
        return Ok(true);
    }
    if plan.is_data_source() || plan.is::<RowIdx>() {
        return Ok(false);
    }
    if let Some(eval) = plan.as_opt::<Eval>()
        && contains_stat_fn(eval.expression())?
    {
        return Ok(false);
    }
    for child in plan.children() {
        if !metadata_only(child?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Evaluates a chunk's conjuncts over its selected rows, then hands the mask to projection.
///
/// The first compute starts the reads of every conjunct's segments for the selected rows and
/// announces the projection's, so the conjuncts run back to back and the projection's reads
/// coalesce with them. Conjuncts run in the order the shared [`FilterExpr`] picks.
pub(super) struct FilterPlanner {
    scan: Arc<PreparedScan>,
    selected: Option<SelectedRows>,
    filter: Arc<FilterPlans>,
    remaining: BitVec,
    /// The conjunct being evaluated, its dynamic version when it has one, and its scan.
    active: Option<(usize, Option<u64>, ScanAdaptor)>,
    pieces: Vec<Mask>,
    announced: bool,
    /// Ids for hints, counting down from `u32::MAX` so they never meet an adaptor's fetch ids.
    next_hint: u32,
}

/// The segments `plans` read over `rows` under `mask`, each once, in id order. Compiling finds
/// them without IO.
pub(super) fn segments_read<'a>(
    session: &VortexSession,
    plans: impl Iterator<Item = &'a PlanRef>,
    rows: Range<u64>,
    mask: &Mask,
) -> VortexResult<Vec<SegmentId>> {
    let mut segments = Vec::new();
    for plan in plans {
        segments.extend(Scan::segments(session, plan, rows.clone(), mask)?);
    }
    segments.sort_unstable();
    segments.dedup();
    Ok(segments)
}

impl FilterPlanner {
    pub(super) fn new(scan: Arc<PreparedScan>, selected: SelectedRows) -> Self {
        let filter = Arc::clone(scan.filter.as_ref().vortex_expect("filter plans exist"));
        Self {
            remaining: BitVec::from_elem(filter.predicates.len(), true),
            scan,
            selected: Some(selected),
            filter,
            active: None,
            pieces: Vec::new(),
            announced: false,
            next_hint: u32::MAX,
        }
    }
}

/// Publishes a hint for each of `segments` not in `seen`, and adds it there.
pub(super) fn hint(
    locations: &[SegmentLocation],
    next_hint: &mut u32,
    intent: IoIntent,
    segments: &[SegmentId],
    seen: &mut FxHashSet<SegmentId>,
    batch: &mut IoBatch,
) {
    for &segment in segments {
        if !seen.insert(segment) {
            continue;
        }
        batch.push(IoRequest {
            intent,
            request: IoRequestId(*next_hint),
            target: segment_target(&locations[*segment as usize]),
        });
        *next_hint -= 1;
    }
}

/// Executes a scan's boolean piece to a mask, nulls as false.
pub(super) fn piece_mask(session: &VortexSession, piece: Piece) -> VortexResult<Mask> {
    if let Some(mask) = try_ready_piece_mask(&piece.array)? {
        return Ok(mask);
    }
    let mut ctx = session.create_execution_ctx();
    piece.array.fill_null(false)?.execute::<Mask>(&mut ctx)
}

/// Avoid expression execution for already computed host Boolean pieces. Encoded values and
/// validity, and device buffers, retain the ordinary execution path.
fn try_ready_piece_mask(array: &ArrayRef) -> VortexResult<Option<Mask>> {
    if !array.dtype().is_boolean() {
        return Ok(None);
    }
    let len = array.len();
    if let Some(constant) = array.as_opt::<Constant>() {
        return Ok(Some(Mask::new(
            len,
            constant.scalar().as_bool().value().unwrap_or(false),
        )));
    }
    let Some(boolean) = array.as_opt::<Bool>() else {
        return Ok(None);
    };
    let Some(bits) = host_bool_bits(boolean) else {
        return Ok(None);
    };
    let mask = match boolean.validity()? {
        Validity::NonNullable | Validity::AllValid => Mask::from_buffer(bits),
        Validity::AllInvalid => Mask::new_false(len),
        Validity::Array(validity) => {
            if validity.dtype().is_nullable() {
                return Ok(None);
            }
            let Some(validity_bits) = validity.as_opt::<Bool>().and_then(host_bool_bits) else {
                return Ok(None);
            };
            Mask::from_buffer(bits & validity_bits)
        }
    };
    Ok(Some(mask))
}

fn host_bool_bits(array: ArrayView<'_, Bool>) -> Option<BitBuffer> {
    let parts = array.data().clone().into_parts(array.len());
    parts.bits.is_on_host().then(|| {
        BitBuffer::new_with_offset(parts.bits.unwrap_host(), array.len(), parts.meta.offset())
    })
}

impl IoConsumer for FilterPlanner {
    fn set_io_result(&mut self, request: IoRequestId, result: IoResult) {
        if let Some((_, _, adaptor)) = &mut self.active {
            adaptor.set_io_result(request, result);
        }
    }
}

impl Planner for FilterPlanner {
    fn state(&self) -> State {
        if self.selected.is_none() {
            return State::Done;
        }
        match &self.active {
            Some((_, _, adaptor)) if adaptor.state() != State::Done => adaptor.state(),
            _ => State::NeedsCompute,
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        let Some(selected) = &mut self.selected else {
            return Ok(PlannerOutput::Done);
        };
        if !self.announced {
            self.announced = true;
            let session = &self.scan.session;
            let rows = selected.scope.rows.clone();
            let expression = &self.filter.expression;
            let predicates = segments_read(
                session,
                self.filter
                    .predicates
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !expression.is_switched_off(*idx))
                    .map(|(_, plan)| plan),
                rows.clone(),
                &selected.mask,
            )?;
            let projection = segments_read(
                session,
                std::iter::once(&self.scan.projection),
                rows,
                &selected.mask,
            )?;
            let mut batch = Vec::new();
            let mut seen = FxHashSet::default();
            let locations = &self.scan.locations;
            hint(
                locations,
                &mut self.next_hint,
                IoIntent::Prefetch,
                &predicates,
                &mut seen,
                &mut batch,
            );
            hint(
                locations,
                &mut self.next_hint,
                IoIntent::Announce,
                &projection,
                &mut seen,
                &mut batch,
            );
            if !batch.is_empty() {
                return Ok(PlannerOutput::NeedsIO(batch));
            }
        }
        if let Some((index, version, adaptor)) = &mut self.active {
            if adaptor.state() != State::Done {
                return Ok(match adaptor.compute()? {
                    AdaptorStep::Yield => PlannerOutput::Continue,
                    AdaptorStep::NeedsIO(batch) => PlannerOutput::NeedsIO(batch),
                    AdaptorStep::Piece(piece) => {
                        self.pieces.push(piece_mask(&self.scan.session, piece)?);
                        PlannerOutput::Continue
                    }
                });
            }
            let input = selected.mask.true_count();
            let result = Mask::concat(self.pieces.iter())?;
            vortex_ensure_eq!(result.len(), input);
            selected.mask = selected.mask.intersect_by_rank(&result);
            tracing::debug!(
                row_start = selected.scope.rows.start,
                row_end = selected.scope.rows.end,
                input_rows = input,
                output_rows = selected.mask.true_count(),
                conjunct = *index,
                "v2 filter conjunct evaluated"
            );
            let selectivity = selected.mask.true_count() as f64 / input as f64;
            self.filter
                .expression
                .report_selectivity(*index, selectivity);
            if let Some(version) = version {
                self.filter
                    .expression
                    .report_dynamic_selectivity(*index, *version, selectivity);
            }
            self.active = None;
            self.pieces.clear();
        }
        if selected.mask.all_false() {
            self.selected = None;
            return Ok(PlannerOutput::Done);
        }
        while let Some(index) = self.filter.expression.next_conjunct(&self.remaining) {
            self.remaining.set(index, false);
            // Sampled before evaluating, so an update during evaluation is not credited to it.
            let version = self.filter.expression.dynamic_version(index);
            if let Some(version) = version
                && self
                    .filter
                    .expression
                    .skips_dynamic_conjunct(index, version)
            {
                tracing::debug!(
                    row_start = selected.scope.rows.start,
                    row_end = selected.scope.rows.end,
                    conjunct = index,
                    "v2 filter conjunct switched off"
                );
                continue;
            }
            let predicate = self.filter.predicates[index].clone();
            // For dense selections, evaluate the vectorized predicate before gathering rows.
            let predicate = if !selected.mask.all_true()
                && selected.mask.true_count().saturating_mul(2) >= selected.mask.len()
            {
                FilterPlan::new(predicate).into_plan()
            } else {
                predicate
            };
            let scan = Scan::try_new(
                self.scan.session.clone(),
                predicate,
                vec![Split {
                    rows: selected.scope.rows.clone(),
                    mask: selected.mask.clone(),
                }],
            )?
            .with_row_offset(self.scan.row_offset)
            .with_value_cache(self.scan.values.clone());
            self.active = Some((
                index,
                version,
                ScanAdaptor::new(scan, Arc::clone(&self.scan.locations)),
            ));
            return Ok(PlannerOutput::Continue);
        }
        let selected = self.selected.take().vortex_expect("selected rows exist");
        Ok(PlannerOutput::Planner(
            selected.scope.clone(),
            Box::new(ProjectionPlanner::new(Arc::clone(&self.scan), selected)),
        ))
    }
}

#[cfg(test)]
mod tests;
