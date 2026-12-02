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
use super::SelectedRows;
use super::chunk::ChunkGrid;
use super::prune::DynamicPrunePlanner;
use super::prune::PrunePlanner;
use super::selection::select_chunk;
use super::units::at_least_units;
use super::units::units;
use crate::plan::Concat;
use crate::plan::PlanRef;
use crate::planning::planner::Planner;
use crate::planning::planner::PlannerOutput;
use crate::planning::planner::State;
use crate::planning::planner::WorkScope;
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

/// The sorted row offsets at which every chunked column `scan` reads has a chunk boundary, in
/// the file's row domain. A column is chunked by a [`Concat`] in the projection or filter plans
/// that spans the file's rows.
///
/// A plan's children are searched where they span the same rows as it, so zone tables and
/// dictionary values are skipped. A [`Concat`]'s children are not searched, so a column chunked
/// within its chunks contributes only its outer boundaries.
///
/// Cutting only where every column has a boundary means no unit cuts a chunk of any column, so no
/// two units decode, or filter, the same chunk. Cutting at the union instead cost 20-23% more CPU
/// on TPC-H SF10 q6 and q15, where lineitem's columns chunk at 131K and 262K rows.
fn chunk_boundaries(scan: &PreparedScan) -> VortexResult<Vec<u64>> {
    let mut columns = Vec::new();
    concat_offsets(&scan.projection, &mut columns)?;
    if let Some(filter) = &scan.filter {
        for predicate in filter.predicates() {
            concat_offsets(predicate, &mut columns)?;
        }
    }
    let mut columns = columns.into_iter();
    let Some(mut shared) = columns.next() else {
        return Ok(Vec::new());
    };
    shared.sort_unstable();
    shared.dedup();
    for mut column in columns {
        column.sort_unstable();
        shared.retain(|boundary| column.binary_search(boundary).is_ok());
    }
    Ok(shared)
}

/// Appends the row offsets of each [`Concat`] spanning `plan`'s rows, one list per column.
fn concat_offsets(plan: &PlanRef, columns: &mut Vec<Vec<u64>>) -> VortexResult<()> {
    if let Some(concat) = plan.as_opt::<Concat>() {
        columns.push(concat.row_offsets().to_vec());
        return Ok(());
    }
    for child in plan.children() {
        let child = child?;
        if child.row_count() == plan.row_count() {
            concat_offsets(child, columns)?;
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
    fn planner(&self, unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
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
        let planner: Box<dyn Planner> = if scan.filter().is_some() {
            Box::new(PrunePlanner::new(
                scan,
                part,
                Box::new(move |kept| Ok(PlannerOutput::Expand(chunks(kept)))),
            ))
        } else {
            Box::new(ExpandPlanner(Some(chunks(None))))
        };
        Some((scope, planner))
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

/// A planner that expands into a range it was given, without reading.
struct ExpandPlanner(Option<WorkRange>);

impl IoConsumer for ExpandPlanner {
    fn set_io_result(&mut self, _request: IoRequestId, _result: BufferHandle) {}
}

impl Planner for ExpandPlanner {
    fn state(&self) -> State {
        if self.0.is_some() {
            State::NeedsCompute
        } else {
            State::Done
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        Ok(self
            .0
            .take()
            .map_or(PlannerOutput::Done, PlannerOutput::Expand))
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
    /// The dynamic versions of the filter's conjuncts when the part's pruning finished, when a
    /// dynamic conjunct has a pruning plan.
    dynamic_versions: Option<Vec<Option<u64>>>,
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
        let dynamic_versions = scan
            .filter
            .as_ref()
            .filter(|filter| filter.has_dynamic_pruning())
            .map(|filter| filter.dynamic_versions());
        WorkRange::new(
            object,
            Arc::new(Self {
                scan,
                first_row: part.start,
                chunks,
                kept,
                dynamic_versions,
            }),
            0..units,
        )
    }
}

impl ChunksPlan {
    /// The planner of a chunk's selected rows: pruning them again first when a dynamic
    /// conjunct's values changed since the part's pruning finished.
    fn chunk_planner(&self, selected: SelectedRows) -> Box<dyn Planner> {
        let moved = match (&self.scan.filter, &self.dynamic_versions) {
            (Some(filter), Some(versions)) => {
                filter.moved_dynamic_pruning(versions, self.scan.skip_unselective_dynamic)
            }
            _ => Vec::new(),
        };
        if moved.is_empty() {
            self.scan.split_planner(selected)
        } else {
            Box::new(DynamicPrunePlanner::new(
                Arc::clone(&self.scan),
                selected,
                moved,
            ))
        }
    }
}

impl UnitPlan for ChunksPlan {
    fn planner(&self, unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
        let scope = WorkScope {
            file_ordinal: 0,
            rows: self.chunks.chunk(u64::from(unit)),
        };
        let kept = self.kept.as_ref().map(|kept| (kept, self.first_row));
        let selected = select_chunk(scope, self.scan.selection(), kept)?;
        let scope = selected.scope.clone();
        Some((scope, self.chunk_planner(selected)))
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
