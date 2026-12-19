// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use parking_lot::Mutex;
use tracing::debug;
pub(crate) use vortex_scan::execution::filter_expr::*;

/// Evaluations that reject no rows after which a unit is skipped.
const USELESS_EVALUATIONS: u32 = 4;
/// A skipped unit is evaluated on every this many splits. Not a power of two, so that the probes
/// do not keep landing on the same part of a periodic pattern.
const PROBE_INTERVAL: u32 = 31;

/// Switches off the static filter units that have rejected no rows, for a caller that applies the
/// filter to the returned rows again. Shared by all executions of a scan.
#[derive(Default)]
pub(crate) struct UselessConjuncts {
    units: Mutex<Vec<Unit>>,
}

#[derive(Default)]
struct Unit {
    /// Set once an evaluation rejects a row. The unit is then never skipped.
    rejected_rows: bool,
    evaluations: u32,
    splits_since_probe: u32,
}

impl UselessConjuncts {
    /// Counts a split that reaches `unit` and returns whether that split skips it.
    pub(crate) fn skips(&self, unit: usize) -> bool {
        let mut units = self.units.lock();
        let unit = get_unit(&mut units, unit);
        if unit.rejected_rows || unit.evaluations < USELESS_EVALUATIONS {
            return false;
        }
        unit.splits_since_probe += 1;
        if unit.splits_since_probe == PROBE_INTERVAL {
            unit.splits_since_probe = 0;
            return false;
        }
        true
    }

    pub(crate) fn report(&self, unit: usize, rejected_rows: bool) {
        let mut units = self.units.lock();
        let state = get_unit(&mut units, unit);
        if state.rejected_rows {
            return;
        }
        if rejected_rows {
            state.rejected_rows = true;
            if state.evaluations >= USELESS_EVALUATIONS {
                debug!(unit, "filter conjunct switched on");
            }
        } else {
            state.evaluations = state.evaluations.saturating_add(1);
            if state.evaluations == USELESS_EVALUATIONS {
                debug!(unit, "filter conjunct switched off");
            }
        }
    }
}

fn get_unit(units: &mut Vec<Unit>, unit: usize) -> &mut Unit {
    if units.len() <= unit {
        units.resize_with(unit + 1, Unit::default);
    }
    &mut units[unit]
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;

    use super::PROBE_INTERVAL;
    use super::USELESS_EVALUATIONS;
    use super::UselessConjuncts;

    /// A unit is skipped only after it rejected no rows in its first evaluations, and then on all
    /// splits but one in `PROBE_INTERVAL`.
    #[vortex_hegel::test]
    fn skips_a_unit_only_while_it_rejected_no_rows(tc: TestCase) {
        let splits = tc.draw(gs::vecs(gs::integers::<usize>().max_value(2)).max_size(300));
        let useless = UselessConjuncts::default();
        // Per unit, its evaluations, whether one rejected a row, and the skips since the last.
        let mut model = [(0, false, 0); 3];
        for unit in splits {
            let (evaluations, rejected, skips) = &mut model[unit];
            let useless_so_far = !*rejected && *evaluations >= USELESS_EVALUATIONS;
            let skipped = useless.skips(unit);
            assert_eq!(skipped, useless_so_far && *skips < PROBE_INTERVAL - 1);
            if skipped {
                *skips += 1;
                continue;
            }
            *skips = 0;
            *evaluations += 1;
            let rejects = tc.draw(gs::weighted_booleans(0.1));
            *rejected |= rejects;
            useless.report(unit, rejects);
        }
    }
}
