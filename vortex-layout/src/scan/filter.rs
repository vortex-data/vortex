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

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::and;
    use vortex_expr::col;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_functions::expr::dynamic;

    use super::FilterExpr;
    use super::PROBE_INTERVAL;
    use super::UNPROFITABLE_EVALUATIONS;
    use super::UnprofitableConjuncts;

    const STATIC: usize = 0;
    const DYNAMIC: usize = 1;

    /// `a > 1 AND b < <dynamic>`.
    fn conjuncts() -> VortexResult<UnprofitableConjuncts> {
        let int = DType::Primitive(PType::I32, Nullability::NonNullable);
        let dtype = DType::Struct(
            StructFields::from_iter([("a", int.clone()), ("b", int.clone())]),
            Nullability::NonNullable,
        );
        let b_dynamic = dynamic(
            CompareOperator::Lt,
            || Some(5i32.into()),
            int,
            true,
            col("b"),
        );
        let filter = and(gt(col("a"), lit(1i32)), b_dynamic).bind(&dtype)?;
        Ok(UnprofitableConjuncts::new(&FilterExpr::new(filter)))
    }

    fn report_streak(conjuncts: &UnprofitableConjuncts, micros: u64, input: usize, output: usize) {
        for _ in 0..UNPROFITABLE_EVALUATIONS {
            conjuncts.report(STATIC, Duration::from_micros(micros), input, output);
        }
    }

    /// A returned row costs 100ns.
    #[rstest]
    #[case::rejects_nothing(0, 1000, true)]
    #[case::expensive_and_keeps_most(50, 950, true)]
    #[case::cheap_and_keeps_most(1, 950, false)]
    #[case::cheap_and_keeps_almost_all(1, 999, true)]
    #[case::expensive_and_rejects_half(1_000_000, 500, false)]
    #[case::expensive_and_keeps_few(1_000_000, 10, false)]
    fn unit_is_switched_off_when_it_costs_more_than_it_saves(
        #[case] micros: u64,
        #[case] output: usize,
        #[case] switched_off: bool,
    ) -> VortexResult<()> {
        let conjuncts = conjuncts()?;
        conjuncts.record_output(1000, Duration::from_micros(100));
        report_streak(&conjuncts, micros, 1000, output);

        assert_eq!(conjuncts.skips(STATIC), switched_off);
        Ok(())
    }

    #[test]
    fn unit_stays_on_until_rows_are_returned() -> VortexResult<()> {
        let conjuncts = conjuncts()?;
        report_streak(&conjuncts, 50, 1000, 950);
        assert!(!conjuncts.skips(STATIC));

        conjuncts.record_output(1000, Duration::from_micros(100));
        report_streak(&conjuncts, 50, 1000, 950);
        assert!(conjuncts.skips(STATIC));
        Ok(())
    }

    #[test]
    fn profitable_probe_switches_the_unit_on_again() -> VortexResult<()> {
        let conjuncts = conjuncts()?;
        report_streak(&conjuncts, 1, 1000, 1000);
        let probes = (0..2 * PROBE_INTERVAL)
            .filter(|_| !conjuncts.skips(STATIC))
            .count();
        assert_eq!(probes, 2);

        conjuncts.report(STATIC, Duration::from_micros(1), 1000, 0);
        assert!(!conjuncts.skips(STATIC));
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 50)]
    fn skipping_is_bounded(tc: TestCase) {
        let conjuncts = conjuncts().vortex_expect("filter binds");
        let rejects_half = tc.draw(gs::booleans());
        let mut skipped = 0;
        for _ in 0..tc.draw(gs::integers::<usize>().max_value(200)) {
            let nanos = tc.draw(gs::integers::<u64>().max_value(1_000_000_000));
            let elapsed = Duration::from_nanos(nanos);
            let input = tc.draw(gs::integers::<usize>().min_value(1).max_value(100_000));
            let most = if rejects_half { input / 2 } else { input };
            let output = tc.draw(gs::integers::<usize>().max_value(most));

            assert!(!conjuncts.skips(DYNAMIC));
            conjuncts.report(DYNAMIC, elapsed, input, output);
            if conjuncts.skips(STATIC) {
                skipped += 1;
                assert!(!rejects_half && skipped < PROBE_INTERVAL);
            } else {
                skipped = 0;
                conjuncts.report(STATIC, elapsed, input, output);
            }
            conjuncts.record_output(output, elapsed);
        }
    }
}
