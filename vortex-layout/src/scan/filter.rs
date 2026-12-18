// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::poll_fn;
use std::pin::pin;
use std::time::Duration;
use std::time::Instant;

use parking_lot::Mutex;
use tracing::debug;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_error::VortexResult;
use vortex_mask::Mask;
pub(crate) use vortex_scan::execution::filter_expr::*;

const UNPROFITABLE_STREAK: u32 = 4;
const PROBE_INTERVAL: u32 = 32;
/// The caller's own check of a row, in evaluations of the unit on that row.
const CALLER_CHECK_COST: usize = 2;

/// Switches off the static units of a filter that cost a scan more than the rows they reject
/// save, for a caller that applies the filter to the returned rows again. Shared by all
/// executions of a scan.
#[derive(Default)]
pub(crate) struct UnprofitableConjuncts {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    units: Vec<Unit>,
    output_rows: u64,
    output_time: Duration,
}

#[derive(Default)]
struct Unit {
    unprofitable_streak: u32,
    splits_since_probe: u32,
}

impl UnprofitableConjuncts {
    /// Counts a split that reaches `unit` and returns whether that split skips it.
    pub(crate) fn skip_split(&self, unit: usize) -> bool {
        let mut state = self.state.lock();
        let unit = state.unit(unit);
        if unit.unprofitable_streak < UNPROFITABLE_STREAK {
            return false;
        }
        unit.splits_since_probe += 1;
        if unit.splits_since_probe == PROBE_INTERVAL {
            unit.splits_since_probe = 0;
            return false;
        }
        true
    }

    pub(crate) async fn evaluate(
        &self,
        unit: usize,
        input: usize,
        evaluation: MaskFuture,
    ) -> VortexResult<Mask> {
        let (mask, elapsed) = timed(evaluation).await;
        let mask = mask?;
        self.report(unit, elapsed, input, mask.true_count());
        Ok(mask)
    }

    pub(crate) async fn project(
        &self,
        projection: impl Future<Output = VortexResult<ArrayRef>>,
    ) -> VortexResult<ArrayRef> {
        let (array, elapsed) = timed(projection).await;
        let array = array?;
        self.record_output(array.len(), elapsed);
        Ok(array)
    }

    pub(crate) fn map_output<A>(&self, map: impl FnOnce() -> VortexResult<A>) -> VortexResult<A> {
        let start = Instant::now();
        let mapped = map();
        self.record_output(0, start.elapsed());
        mapped
    }

    fn report(&self, unit: usize, elapsed: Duration, input: usize, output: usize) {
        let mut state = self.state.lock();
        let unprofitable = state.is_unprofitable(elapsed, input, output);
        let unit_state = state.unit(unit);
        if unprofitable {
            unit_state.unprofitable_streak = unit_state.unprofitable_streak.saturating_add(1);
            if unit_state.unprofitable_streak == UNPROFITABLE_STREAK {
                debug!(unit, "filter conjunct switched off");
            }
        } else {
            if unit_state.unprofitable_streak >= UNPROFITABLE_STREAK {
                debug!(unit, "filter conjunct switched on");
            }
            *unit_state = Unit::default();
        }
    }

    fn record_output(&self, rows: usize, elapsed: Duration) {
        self.state.lock().record_output(rows, elapsed);
    }
}

impl State {
    fn record_output(&mut self, rows: usize, elapsed: Duration) {
        self.output_rows += rows as u64;
        self.output_time += elapsed;
    }

    fn unit(&mut self, unit: usize) -> &mut Unit {
        if self.units.len() <= unit {
            self.units.resize_with(unit + 1, Unit::default);
        }
        &mut self.units[unit]
    }

    /// `elapsed > rejected * (row_cost + CALLER_CHECK_COST * elapsed / input)`.
    fn is_unprofitable(&self, elapsed: Duration, input: usize, output: usize) -> bool {
        let rejected = input - output;
        if rejected == 0 {
            return true;
        }
        // In integers, so that a unit that rejects at least half of its rows is never unprofitable.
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

/// Awaits `future` and sums the time of its polls, so that waits for I/O do not count.
async fn timed<F: Future>(future: F) -> (F::Output, Duration) {
    let mut future = pin!(future);
    let mut elapsed = Duration::ZERO;
    let output = poll_fn(|cx| {
        let start = Instant::now();
        let output = future.as_mut().poll(cx);
        elapsed += start.elapsed();
        output
    })
    .await;
    (output, elapsed)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rstest::rstest;

    use super::PROBE_INTERVAL;
    use super::UNPROFITABLE_STREAK;
    use super::UnprofitableConjuncts;

    fn report_streak(units: &UnprofitableConjuncts, elapsed: Duration, kept: usize) {
        for _ in 0..UNPROFITABLE_STREAK {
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
    ) {
        let units = UnprofitableConjuncts::default();
        units.record_output(1000, Duration::from_micros(100));
        report_streak(&units, Duration::from_micros(micros), kept);
        assert_eq!(units.skip_split(0), skipped);
    }

    #[test]
    fn probes_a_skipped_unit() {
        let units = UnprofitableConjuncts::default();
        report_streak(&units, Duration::ZERO, 1000);
        let probes = (0..2 * PROBE_INTERVAL)
            .filter(|_| !units.skip_split(0))
            .count();
        assert_eq!(probes, 2);

        units.report(0, Duration::ZERO, 1000, 0);
        assert!(!units.skip_split(0));
    }
}
