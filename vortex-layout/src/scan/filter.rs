// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::time::Duration;

use parking_lot::Mutex;
pub(crate) use vortex_scan::execution::filter_expr::*;

const UNPROFITABLE_EVALUATIONS: u32 = 4;
const PROBE_INTERVAL: u32 = 32;
/// The caller's own check of a row, in evaluations of the unit on that row.
const CALLER_CHECK_COST: usize = 2;

/// Switches off the units of a filter that cost a scan more than the rows they reject save, for
/// a caller that applies the filter to the returned rows again. Shared by all executions of a scan.
pub(crate) struct UnprofitableConjuncts {
    state: Mutex<State>,
}

struct State {
    /// `None` for a unit with dynamic expressions, which is always evaluated.
    units: Vec<Option<Unit>>,
    output_rows: u64,
    output_time: Duration,
}

#[derive(Clone, Copy, Default)]
struct Unit {
    unprofitable_evaluations: u32,
    skipped_splits: u32,
}

impl UnprofitableConjuncts {
    pub(crate) fn new(filter: &FilterExpr) -> Self {
        let units = (0..filter.conjuncts().len())
            .map(|unit| filter.dynamic_updates(unit).is_none().then(Unit::default))
            .collect();
        Self {
            state: Mutex::new(State {
                units,
                output_rows: 0,
                output_time: Duration::ZERO,
            }),
        }
    }

    /// Whether a split skips `unit`. A switched-off unit is still evaluated on every
    /// `PROBE_INTERVAL`-th split.
    pub(crate) fn skips(&self, unit: usize) -> bool {
        let mut state = self.state.lock();
        let Some(unit) = &mut state.units[unit] else {
            return false;
        };
        if unit.unprofitable_evaluations < UNPROFITABLE_EVALUATIONS {
            return false;
        }
        unit.skipped_splits = unit.skipped_splits.wrapping_add(1);
        !unit.skipped_splits.is_multiple_of(PROBE_INTERVAL)
    }

    pub(crate) fn report(&self, unit: usize, elapsed: Duration, input: usize, output: usize) {
        let mut state = self.state.lock();
        let unprofitable = state.unprofitable(elapsed, input, output);
        let Some(unit) = &mut state.units[unit] else {
            return;
        };
        if unprofitable {
            unit.unprofitable_evaluations = unit.unprofitable_evaluations.saturating_add(1);
        } else {
            *unit = Unit::default();
        }
    }

    /// Records `elapsed` of projecting or mapping returned rows, of which `rows` are new.
    pub(crate) fn record_output(&self, rows: usize, elapsed: Duration) {
        let mut state = self.state.lock();
        state.output_rows += rows as u64;
        state.output_time += elapsed;
    }
}

impl State {
    fn unprofitable(&self, elapsed: Duration, input: usize, output: usize) -> bool {
        let rejected = input.saturating_sub(output);
        if rejected == 0 {
            return true;
        }
        // The caller's checks that a rejected row spares repay part of the evaluation, the
        // projection it spares must repay the rest.
        let Some(unpaid_rows) = input.checked_sub(CALLER_CHECK_COST * rejected) else {
            return false;
        };
        if self.output_rows == 0 {
            return false;
        }
        let unpaid = elapsed.as_secs_f64() * unpaid_rows as f64 / input as f64;
        let saved = self.output_time.as_secs_f64() * rejected as f64 / self.output_rows as f64;
        unpaid > saved
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rstest::rstest;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_error::VortexResult;
    use vortex_expr::root;

    use super::FilterExpr;
    use super::PROBE_INTERVAL;
    use super::UNPROFITABLE_EVALUATIONS;
    use super::UnprofitableConjuncts;

    fn one_unit() -> VortexResult<UnprofitableConjuncts> {
        let filter = root().bind(&DType::Bool(Nullability::NonNullable))?;
        Ok(UnprofitableConjuncts::new(&FilterExpr::new(filter)))
    }

    fn report_evaluations(units: &UnprofitableConjuncts, elapsed: Duration, kept: usize) {
        for _ in 0..UNPROFITABLE_EVALUATIONS {
            units.report(0, elapsed, 1000, kept);
        }
    }

    /// Returned rows cost 100ns each, evaluations are of 1000 rows.
    #[rstest]
    #[case::rejects_nothing(0, 1000, true)]
    #[case::costly_and_keeps_most(50, 950, true)]
    #[case::cheap_and_keeps_most(1, 950, false)]
    #[case::cheap_and_keeps_almost_all(1, 999, true)]
    #[case::costly_and_rejects_half(1_000_000, 500, false)]
    fn skips_units_that_cost_more_than_they_save(
        #[case] micros: u64,
        #[case] kept: usize,
        #[case] skipped: bool,
    ) -> VortexResult<()> {
        let units = one_unit()?;
        units.record_output(1000, Duration::from_micros(100));
        report_evaluations(&units, Duration::from_micros(micros), kept);
        assert_eq!(units.skips(0), skipped);
        Ok(())
    }

    #[test]
    fn probes_a_skipped_unit() -> VortexResult<()> {
        let units = one_unit()?;
        report_evaluations(&units, Duration::ZERO, 1000);
        let probes = (0..2 * PROBE_INTERVAL).filter(|_| !units.skips(0)).count();
        assert_eq!(probes, 2);

        units.report(0, Duration::ZERO, 1000, 0);
        assert!(!units.skips(0));
        Ok(())
    }
}
