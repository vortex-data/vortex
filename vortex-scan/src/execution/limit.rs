// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! EXPERIMENT: a scan's row limit, as a budget its planners reserve their surviving rows from.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use vortex_error::VortexExpect;

use super::SelectedRows;

/// A limit of any `rows` rows, shared by every planner that can contribute rows to a scan.
///
/// A planner reserves where it learns which of its rows survive, just before it builds their
/// projection: the chunk planner for a scan without a filter, a chunk's filter planner once its
/// conjuncts have run. Only granted rows are projected.
#[derive(Clone)]
pub struct RowLimit(Arc<Budget>);

struct Budget {
    rows: u64,
    remaining: AtomicU64,
}

impl RowLimit {
    /// A limit of `rows` rows: those that reserve first.
    pub fn new(rows: u64) -> Self {
        Self(Arc::new(Budget {
            rows,
            remaining: AtomicU64::new(rows),
        }))
    }

    /// The rows the limit grants in all.
    pub fn rows(&self) -> u64 {
        self.0.rows
    }

    /// The rows granted so far.
    pub fn granted(&self) -> u64 {
        self.0.rows - self.0.remaining.load(Ordering::Relaxed)
    }

    /// Whether every row has been granted, so no more work can contribute one.
    pub fn is_spent(&self) -> bool {
        self.0.remaining.load(Ordering::Relaxed) == 0
    }

    /// Reserves up to `rows` rows, and returns how many the limit grants.
    pub fn reserve(&self, rows: u64) -> u64 {
        self.0
            .remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                Some(remaining.saturating_sub(rows))
            })
            .ok()
            .vortex_expect("a row reservation always updates the budget")
            .min(rows)
    }

    /// Reserves the rows `selected` selects, and returns the earliest of them the limit grants,
    /// bounded to their span, or `None` when it grants none.
    pub(super) fn grant(&self, selected: SelectedRows) -> Option<SelectedRows> {
        let survivors = selected.mask.true_count();
        if survivors == 0 {
            return None;
        }
        let granted = self.reserve(survivors as u64);
        if granted >= survivors as u64 {
            return Some(selected);
        }
        let granted = usize::try_from(granted).vortex_expect("fewer rows than the chunk selects");
        SelectedRows::narrowed(selected.scope, selected.mask.limit(granted))
    }
}

/// EXPERIMENT: counters of the work a scan did, read by the limit experiment.
pub mod probe {
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    /// Chunks whose filter started.
    pub static FILTER_CHUNKS: AtomicU64 = AtomicU64::new(0);
    /// Rows a conjunct evaluation started over.
    pub static FILTER_ROWS: AtomicU64 = AtomicU64::new(0);
    /// Rows a projection morsel started over.
    pub static PROJECTED_ROWS: AtomicU64 = AtomicU64::new(0);

    /// Reads and resets the counters: filter chunks, filter rows, projected rows.
    pub fn take() -> (u64, u64, u64) {
        (
            FILTER_CHUNKS.swap(0, Ordering::Relaxed),
            FILTER_ROWS.swap(0, Ordering::Relaxed),
            PROJECTED_ROWS.swap(0, Ordering::Relaxed),
        )
    }
}
