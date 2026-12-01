// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The plans of a scan of one file: its parts, and each part's chunks.
//!
//! A part is a span between chunk boundaries of the columns the scan reads. Its chain prunes the
//! part with the filter's zone maps, as the filter stands when a worker claims it, so a dynamic
//! conjunct such as a top-N's bound prunes later parts harder, and ends by expanding into the
//! part's chunks over the rows pruning kept. A chunk's chain runs the filter's conjuncts and the
//! projection and ends in morsels.

use std::ops::Range;
use std::sync::Arc;

use vortex_array::buffer::BufferHandle;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_mask::Mask;

use super::PreparedScan;
use super::chunk::ChunkGrid;
use super::prune::PruneStep;
use super::selection::plan_selection;
use super::units::at_least_units;
use super::units::units;
use crate::plan::Concat;
use crate::plan::PlanRef;
use crate::planning::step::State;
use crate::planning::step::Step;
use crate::planning::step::StepOutput;
use crate::planning::step::WorkScope;
use crate::planning::unit::UnitPlan;
use crate::planning::unit::WorkRange;

/// The root range of a scan of `scan`: its parts plan.
pub fn parts_range(scan: Arc<PreparedScan>) -> VortexResult<WorkRange> {
    let rows = scan.rows().clone();
    parts_over(scan, rows)
}

/// The parts plan of `scan` over `rows` of its row domain.
pub(super) fn parts_over(scan: Arc<PreparedScan>, rows: Range<u64>) -> VortexResult<WorkRange> {
    let boundaries = chunk_boundaries(&scan)?;
    let parts = units(rows, &boundaries, None);
    Ok(PartsPlan::range(scan, parts))
}

/// The sorted chunk boundaries of the columns `scan` reads, in the file's row domain: the row
/// offsets of every [`Concat`] in its projection and filter plans that spans the file's rows.
///
/// A plan's children are searched where they span the same rows as it, so zone tables and
/// dictionary values are skipped. A [`Concat`]'s children are not searched, so a column chunked
/// within its chunks contributes only its outer boundaries.
fn chunk_boundaries(scan: &PreparedScan) -> VortexResult<Vec<u64>> {
    let mut boundaries = Vec::new();
    concat_offsets(&scan.projection, &mut boundaries)?;
    if let Some(filter) = &scan.filter {
        for predicate in filter.predicates() {
            concat_offsets(predicate, &mut boundaries)?;
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    Ok(boundaries)
}

fn concat_offsets(plan: &PlanRef, boundaries: &mut Vec<u64>) -> VortexResult<()> {
    if let Some(concat) = plan.as_opt::<Concat>() {
        boundaries.extend_from_slice(concat.row_offsets());
        return Ok(());
    }
    for child in plan.children() {
        let child = child?;
        if child.row_count() == plan.row_count() {
            concat_offsets(child, boundaries)?;
        }
    }
    Ok(())
}

/// Running sums of per-unit weights, so a range of units weighs in constant time.
struct Weights(Vec<u64>);

impl Weights {
    fn new(weights: impl Iterator<Item = u64>) -> Self {
        let mut sums = vec![0];
        let mut total = 0u64;
        for weight in weights {
            total = total.saturating_add(weight);
            sums.push(total);
        }
        Self(sums)
    }

    fn of(&self, units: Range<u32>) -> u64 {
        let end = (units.end as usize).min(self.0.len() - 1);
        let start = (units.start as usize).min(end);
        self.0[end] - self.0[start]
    }
}

/// The parts of a scan: spans between chunk boundaries of the columns it reads, in row order.
struct PartsPlan {
    scan: Arc<PreparedScan>,
    parts: Vec<Range<u64>>,
    weights: Weights,
}

impl PartsPlan {
    /// The range of every part of `parts` that the scan's selection selects rows of. A part with
    /// more chunks than a plan can number is cut on the chunk grid.
    fn range(scan: Arc<PreparedScan>, parts: Vec<Range<u64>>) -> WorkRange {
        let max_rows = u64::from(u32::MAX).saturating_mul(scan.chunk_rows as u64);
        let selected: Vec<(Range<u64>, u64)> = parts
            .into_iter()
            .flat_map(|part| {
                let pieces = (part.end - part.start).div_ceil(max_rows);
                (0..pieces).map(move |piece| {
                    let start = part.start + piece * max_rows;
                    start..start.saturating_add(max_rows).min(part.end)
                })
            })
            .map(|part| {
                let rows = scan.selection().row_count_in_range(&part);
                (part, rows)
            })
            .filter(|(_, rows)| *rows > 0)
            .collect();
        let weights = Weights::new(selected.iter().map(|(_, rows)| *rows));
        let parts: Vec<_> = selected.into_iter().map(|(part, _)| part).collect();
        let units = u32::try_from(parts.len()).vortex_expect("a scan has fewer than 2^32 parts");
        let object = Some(scan.object());
        WorkRange::new(
            object,
            Arc::new(Self {
                scan,
                parts,
                weights,
            }),
            0..units,
        )
    }
}

impl UnitPlan for PartsPlan {
    fn step(&self, unit: u32) -> Option<(WorkScope, Box<dyn Step>)> {
        let part = self.parts.get(unit as usize)?.clone();
        let scope = WorkScope {
            file_ordinal: 0,
            rows: part.clone(),
        };
        let scan = Arc::clone(&self.scan);
        let chunks = {
            let scan = Arc::clone(&scan);
            let part = part.clone();
            move |kept: Option<Mask>| ChunksPlan::range(scan, part, kept)
        };
        let step: Box<dyn Step> = if scan.filter().is_some() {
            Box::new(PruneStep::new(
                scan,
                part,
                Box::new(move |kept| Ok(StepOutput::Expand(chunks(kept)))),
            ))
        } else {
            Box::new(ExpandStep(Some(chunks(None))))
        };
        Some((scope, step))
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        self.weights.of(units)
    }

    fn expands(&self) -> bool {
        true
    }

    fn recut(&self, units: Range<u32>, pieces: usize) -> Option<WorkRange> {
        let parts = self.parts.get(units.start as usize..units.end as usize)?;
        if parts.len() >= pieces {
            return None;
        }
        let cut = at_least_units(parts.to_vec(), None, pieces);
        (cut.len() > parts.len()).then(|| Self::range(Arc::clone(&self.scan), cut))
    }
}

/// A step that expands into a range it was given, without reading.
struct ExpandStep(Option<WorkRange>);

impl IoConsumer for ExpandStep {
    fn set_io_result(&mut self, _request: IoRequestId, _result: BufferHandle) {}
}

impl Step for ExpandStep {
    fn state(&self) -> State {
        if self.0.is_some() {
            State::NeedsCompute
        } else {
            State::Done
        }
    }

    fn compute(&mut self) -> VortexResult<StepOutput> {
        Ok(self.0.take().map_or(StepOutput::Done, StepOutput::Expand))
    }
}

/// The chunks of one part, over the rows its pruning kept.
pub(super) struct ChunksPlan {
    scan: Arc<PreparedScan>,
    /// The part's first row, where `kept` starts.
    first_row: u64,
    chunks: ChunkGrid,
    /// The rows of the part that zone pruning kept, or `None` when nothing was pruned.
    kept: Option<Mask>,
}

impl ChunksPlan {
    /// The range of the chunks of `part`, given the rows of it pruning `kept`.
    pub(super) fn range(
        scan: Arc<PreparedScan>,
        part: Range<u64>,
        kept: Option<Mask>,
    ) -> WorkRange {
        let chunks = ChunkGrid::new(part.clone(), scan.chunk_rows);
        let units = u32::try_from(chunks.len()).vortex_expect("a part has fewer than 2^32 chunks");
        let object = Some(scan.object());
        WorkRange::new(
            object,
            Arc::new(Self {
                scan,
                first_row: part.start,
                chunks,
                kept,
            }),
            0..units,
        )
    }
}

impl UnitPlan for ChunksPlan {
    fn step(&self, unit: u32) -> Option<(WorkScope, Box<dyn Step>)> {
        let scope = WorkScope {
            file_ordinal: 0,
            rows: self.chunks.chunk(u64::from(unit)),
        };
        let kept = self.kept.as_ref().map(|kept| (kept, self.first_row));
        plan_selection(&self.scan, scope, self.scan.selection(), kept)
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        if units.is_empty() {
            return 0;
        }
        let rows = self
            .chunks
            .span(u64::from(units.start)..u64::from(units.end));
        match &self.kept {
            Some(kept) => {
                let offset = |row: u64| {
                    usize::try_from(row - self.first_row).vortex_expect("a pruned part fits usize")
                };
                kept.slice(offset(rows.start)..offset(rows.end))
                    .true_count() as u64
            }
            None => self.scan.selection().row_count_in_range(&rows),
        }
    }

    fn expands(&self) -> bool {
        false
    }
}
