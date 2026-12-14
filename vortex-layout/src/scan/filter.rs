// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use parking_lot::Mutex;
use vortex_error::VortexResult;
use vortex_functions::like::Like;
pub(crate) use vortex_scan::execution::filter_expr::*;

/// The fraction of its input rows at or above which an evaluation of a LIKE unit is unselective,
/// together with [`UNSELECTIVE_LIKE_SPLIT_SELECTIVITY`].
const UNSELECTIVE_LIKE_SELECTIVITY: f64 = 0.3;

/// The share of a split's selected rows that has to remain after a LIKE unit for its evaluation
/// to be unselective. Rows that earlier units removed count as remaining.
const UNSELECTIVE_LIKE_SPLIT_SELECTIVITY: f64 = 0.5;

/// Consecutive unselective evaluations after which a LIKE unit is switched off.
const UNSELECTIVE_LIKE_SPLITS: u32 = 4;

/// While a LIKE unit is switched off, every this-many-th split still evaluates it, so that it is
/// switched on again where it becomes selective.
const UNSELECTIVE_LIKE_PROBE_INTERVAL: u32 = 32;

/// Switches off the units of a filter whose conjuncts all contain a LIKE once they keep most rows.
///
/// A LIKE costs a pass over the strings of a split, or over their dictionary, however few rows
/// reach it. Once most of a split's rows remain after it, the rows it removes no longer repay that
/// pass. Skipping a unit makes the scan return rows the filter rejects, so a scan only does this
/// when its caller applies the filter to the returned rows again. Such a scan builds its filter
/// with [`FilterExpr::with_separate_likes`], so each of these units is a single conjunct and the
/// other conjuncts over its column stay on. Every execution of a scan records here.
pub(crate) struct UnselectiveLikes {
    /// The state of each unit whose conjuncts all contain a LIKE, `None` for the other units.
    units: Vec<Option<Mutex<LikeUnit>>>,
}

#[derive(Default)]
struct LikeUnit {
    /// Consecutive unselective evaluations.
    streak: u32,
    /// The splits that have reached the unit since it was switched off.
    skipped: u32,
}

impl UnselectiveLikes {
    pub(crate) fn new(filter: &FilterExpr) -> VortexResult<Self> {
        let units = (0..filter.conjuncts().len())
            .map(|unit| {
                let mut members = filter.members(unit).iter();
                Ok(members
                    .try_fold(true, |all, member| {
                        VortexResult::Ok(all && member.contains::<Like>()?)
                    })?
                    .then(Mutex::default))
            })
            .collect::<VortexResult<_>>()?;
        Ok(Self { units })
    }

    /// Whether the split about to evaluate the unit skips it. While the unit is switched off, each
    /// call counts a split, and every [`UNSELECTIVE_LIKE_PROBE_INTERVAL`]-th one evaluates it.
    pub(crate) fn skips(&self, unit: usize) -> bool {
        let Some(state) = &self.units[unit] else {
            return false;
        };
        let mut state = state.lock();
        if state.streak < UNSELECTIVE_LIKE_SPLITS {
            return false;
        }
        state.skipped = state.skipped.wrapping_add(1);
        !state
            .skipped
            .is_multiple_of(UNSELECTIVE_LIKE_PROBE_INTERVAL)
    }

    /// Records an evaluation of the unit: the fraction of its input rows it kept, and the share of
    /// the split's selected rows that remain after it.
    pub(crate) fn report(&self, unit: usize, selectivity: f64, split_selectivity: f64) {
        let Some(state) = &self.units[unit] else {
            return;
        };
        let mut state = state.lock();
        if selectivity >= UNSELECTIVE_LIKE_SELECTIVITY
            && split_selectivity >= UNSELECTIVE_LIKE_SPLIT_SELECTIVITY
        {
            state.streak = state.streak.saturating_add(1);
        } else {
            *state = LikeUnit::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::StructFields;
    use vortex_error::VortexResult;
    use vortex_expr::col;
    use vortex_expr::lit;
    use vortex_functions::expr::like;

    use super::FilterExpr;
    use super::UNSELECTIVE_LIKE_PROBE_INTERVAL;
    use super::UNSELECTIVE_LIKE_SPLITS;
    use super::UnselectiveLikes;

    fn likes() -> VortexResult<UnselectiveLikes> {
        let dtype = DType::Struct(
            StructFields::from_iter([("s", DType::Utf8(Nullability::NonNullable))]),
            Nullability::NonNullable,
        );
        UnselectiveLikes::new(&FilterExpr::new(like(col("s"), lit("%x%")).bind(&dtype)?))
    }

    #[test]
    fn switched_off_unit_is_probed_every_interval() -> VortexResult<()> {
        let likes = likes()?;
        for _ in 0..UNSELECTIVE_LIKE_SPLITS {
            assert!(!likes.skips(0));
            likes.report(0, 0.9, 0.9);
        }

        let probes = (0..2 * UNSELECTIVE_LIKE_PROBE_INTERVAL)
            .filter(|_| !likes.skips(0))
            .count();
        assert_eq!(probes, 2);
        Ok(())
    }

    /// A unit stays on while either the share of its input or the share of the split it keeps is
    /// small.
    #[test]
    fn needs_both_shares_to_switch_off() -> VortexResult<()> {
        let likes = likes()?;
        for (selectivity, split_selectivity) in [(0.9, 0.2), (0.2, 0.9)] {
            for _ in 0..UNSELECTIVE_LIKE_SPLITS {
                likes.report(0, selectivity, split_selectivity);
            }
            assert!(!likes.skips(0));
        }
        Ok(())
    }
}
