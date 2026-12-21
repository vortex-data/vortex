// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A scan's row limit, as a budget its planners reserve their surviving rows from.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use vortex_error::VortexExpect;

use super::SelectedRows;

/// A limit of `rows` rows, shared by every planner that can contribute rows to a scan.
///
/// No planner sees the batches another produces, so the limit is a budget. A planner reserves
/// from it where it learns which of its rows survive, just before it builds their projection:
/// the chunk planner for a scan without a filter, and a chunk's filter planner once its conjuncts
/// have run. Only granted rows are projected, so the scan returns exactly the limit's rows, or
/// every surviving row when there are fewer.
///
/// The limit grants the rows that reserve first. Without a filter that is the scan's first rows,
/// because the chunk planner reserves in row order. With one it is the rows of whichever chunks
/// finish their filter first.
#[derive(Clone)]
pub(crate) struct RowLimit(Arc<Budget>);

struct Budget {
    rows: u64,
    remaining: AtomicU64,
}

impl RowLimit {
    pub(crate) fn new(rows: u64) -> Self {
        Self(Arc::new(Budget {
            rows,
            remaining: AtomicU64::new(rows),
        }))
    }

    /// The rows the limit grants in all.
    pub(crate) fn rows(&self) -> u64 {
        self.0.rows
    }

    /// Whether every row has been granted, so no more work can contribute one.
    pub(crate) fn is_spent(&self) -> bool {
        self.0.remaining.load(Ordering::Relaxed) == 0
    }

    /// Reserves up to `rows` rows, and returns how many the limit grants.
    fn reserve(&self, rows: u64) -> u64 {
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
