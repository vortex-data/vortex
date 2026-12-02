// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! V2's [`DataSourceScan`]: a root range of work, opened as one [`Work`] shared by its workers.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream;
use vortex_array::dtype::DType;
use vortex_array::stats::Precision;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::request::IoScheduler;

use crate::DataSourceScan;
use crate::DataSourceScanRef;
use crate::PartitionStream;
use crate::exec::ExhaustedFlag;
use crate::exec::RowLimit;
use crate::exec::ScanExec;
use crate::execution::parts_range;
use crate::planning::unit::WorkRange;
use crate::planning::work::Work;
use crate::planning::worker::DEFAULT_READ_AHEAD_BYTES;
use crate::planning::worker::Worker;
use crate::prepare::PreparedScan;

/// A scan of a root range of work.
///
/// [`open`](DataSourceScan::open) seeds one [`Work`] with the root range: each stream of the
/// returned [`ScanExec`] is a worker that claims units of it, computes on the thread polling it,
/// and reads through a session of the scan's scheduler. [`split`](DataSourceScan::split) cuts the
/// root range into contiguous pieces by weight and reads nothing.
pub struct PlanScan {
    dtype: DType,
    root: WorkRange,
    scheduler: Arc<IoScheduler>,
    ordered: bool,
    /// The rows the scan's limit allows, for pieces that each apply it.
    limit_rows: Option<u64>,
    limit: RowLimit,
    read_ahead: u64,
}

impl PlanScan {
    /// A scan producing `dtype` from the units of `root`, whose planners read through `scheduler`.
    pub fn new(dtype: DType, root: WorkRange, scheduler: Arc<IoScheduler>) -> Self {
        Self {
            dtype,
            root,
            scheduler,
            ordered: false,
            limit_rows: None,
            limit: RowLimit::new(None),
            read_ahead: DEFAULT_READ_AHEAD_BYTES,
        }
    }

    /// The scan of a prepared file scan's parts.
    pub fn prepared(scan: PreparedScan) -> VortexResult<Self> {
        let dtype = scan.projection.dtype().clone();
        let scheduler = Arc::clone(scan.scheduler());
        let root = parts_range(Arc::new(scan))?;
        Ok(Self::new(dtype, root, scheduler))
    }

    /// Whether each stream returns its rows in order. Streams are not ordered among themselves,
    /// so a host that needs the scan in order reads one stream of each piece of a split, in turn.
    pub fn with_ordered(mut self, ordered: bool) -> Self {
        self.ordered = ordered;
        self
    }

    /// Returns at most `limit` rows. The streams of one opened scan share the limit; the pieces
    /// of an ordered scan's split each apply it, and the host trims their concatenation.
    pub fn with_limit(mut self, limit: Option<u64>) -> Self {
        self.limit_rows = limit;
        self.limit = RowLimit::new(limit);
        self
    }

    /// The bytes each stream's reads may hold, in flight or delivered, before it stops claiming
    /// units: how far one stream's reads run ahead of its compute. Each stream has its own budget,
    /// so a scan opened as `n` streams may hold `n` times this. Defaults to 32 MiB.
    pub fn with_read_ahead(mut self, bytes: u64) -> Self {
        self.read_ahead = bytes;
        self
    }

    fn piece(&self, units: Range<u32>, root: &WorkRange) -> Self {
        Self {
            dtype: self.dtype.clone(),
            root: root.with_units(units),
            scheduler: Arc::clone(&self.scheduler),
            ordered: self.ordered,
            limit_rows: self.limit_rows,
            limit: if self.ordered {
                RowLimit::new(self.limit_rows)
            } else {
                self.limit.clone()
            },
            read_ahead: self.read_ahead,
        }
    }
}

impl DataSourceScan for PlanScan {
    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn partition_count(&self) -> Precision<usize> {
        Precision::Absent
    }

    fn partitions(self: Box<Self>) -> PartitionStream {
        stream::once(async {
            Err(vortex_err!(
                "a V2 plan scan has no partitions: open or split it"
            ))
        })
        .boxed()
    }

    fn open(self: Box<Self>) -> VortexResult<ScanExec> {
        let exhausted = ExhaustedFlag::new();
        let work = Work::new(self.root, exhausted.clone());
        let progress = Arc::clone(&work);
        let (scheduler, limit, ordered, read_ahead) =
            (self.scheduler, self.limit, self.ordered, self.read_ahead);
        Ok(ScanExec::new(
            self.dtype,
            exhausted,
            Arc::new(move || {
                Worker::new(Arc::clone(&work), &scheduler, limit.clone(), ordered)
                    .with_read_ahead(read_ahead)
                    .boxed()
            }),
        )
        .with_progress(Arc::new(move || progress.progress())))
    }

    fn split(self: Box<Self>, n: NonZeroUsize) -> VortexResult<Vec<DataSourceScanRef>> {
        let root = if (self.root.len() as usize) < n.get() {
            self.root
                .plan
                .recut(self.root.units.clone(), n.get())
                .unwrap_or_else(|| self.root.clone())
        } else {
            self.root.clone()
        };
        Ok(pieces(&root, n.get())
            .into_iter()
            .map(|units| Box::new(self.piece(units, &root)) as DataSourceScanRef)
            .collect())
    }

    fn row_count(&self) -> Precision<u64> {
        Precision::Inexact(self.root.weight())
    }
}

/// The units of `root` cut into at most `n` contiguous, non-empty pieces of about equal weight,
/// or of equal unit counts when nothing weighs anything. A root with no units is one empty piece.
fn pieces(root: &WorkRange, n: usize) -> Vec<Range<u32>> {
    let units = root.units.clone();
    let count = units.end - units.start;
    let pieces = u32::try_from(n).unwrap_or(u32::MAX).min(count).max(1);
    let total = root.weight();
    let weight = |end: u32| -> u64 {
        if total == 0 {
            u64::from(end - units.start)
        } else {
            root.plan.weight(units.start..end)
        }
    };
    let total = weight(units.end);
    let mut cuts = Vec::with_capacity(pieces as usize);
    let mut start = units.start;
    for piece in 1..pieces {
        let goal = u128::from(total) * u128::from(piece) / u128::from(pieces);
        // The first cut whose prefix reaches the goal, leaving a unit for every later piece.
        let (mut lo, mut hi) = (start + 1, units.end - (pieces - piece));
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if u128::from(weight(mid)) >= goal {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        cuts.push(start..lo);
        start = lo;
    }
    cuts.push(start..units.end);
    cuts
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use rstest::rstest;

    use super::pieces;
    use crate::planning::planner::Planner;
    use crate::planning::planner::WorkScope;
    use crate::planning::unit::UnitPlan;
    use crate::planning::unit::WorkRange;

    struct Weighted(Vec<u64>);

    impl UnitPlan for Weighted {
        fn planner(&self, _unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
            None
        }

        fn weight(&self, units: Range<u32>) -> u64 {
            units.map(|unit| self.0[unit as usize]).sum()
        }

        fn expands(&self) -> bool {
            false
        }
    }

    #[rstest]
    #[case::even(vec![1; 8], 4, vec![0..2, 2..4, 4..6, 6..8])]
    #[case::more_pieces_than_units(vec![1; 3], 8, vec![0..1, 1..2, 2..3])]
    #[case::by_weight(vec![10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 2, vec![0..1, 1..11])]
    #[case::weightless(vec![0; 4], 2, vec![0..2, 2..4])]
    #[case::empty(vec![], 3, vec![0..0])]
    fn pieces_are_contiguous_and_balanced(
        #[case] weights: Vec<u64>,
        #[case] n: usize,
        #[case] expected: Vec<Range<u32>>,
    ) {
        let units = u32::try_from(weights.len()).unwrap_or(u32::MAX);
        let root = WorkRange::new(None, Arc::new(Weighted(weights)), 0..units);
        assert_eq!(pieces(&root, n), expected);
    }
}
