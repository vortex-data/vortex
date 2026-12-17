// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Opt-in, fixed-cardinality attribution of source construction and native scan planning.
//! Timings are elapsed wall nanoseconds, including async waits, not CPU or IO utilization.

use std::any::Any;
use std::sync::Arc;
use std::time::Instant;

use vortex_metrics::Counter;
use vortex_metrics::MetricsRegistry;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;

/// A fixed stage of attempt-local source construction or scan planning.
#[derive(Clone, Copy)]
pub enum PlanningStage {
    /// Full multi-file source construction.
    Source,
    /// File discovery.
    Discovery,
    /// Filesystem open, including warm-footer attempts.
    PhysicalOpen,
    /// Vortex open using a cached or freshly read footer.
    FooterOpen,
    /// Construction of a fresh layout reader.
    Reader,
    /// Projection and predicate dependency derivation.
    FieldMasks,
    /// Native boundary collection and subdivision.
    NativeSplits,
}

/// Fixed aggregate events, without file, path, query, or device labels.
#[derive(Clone, Copy)]
pub enum PlanningEvent {
    /// Footer found in the session cache.
    FooterHit,
    /// Footer absent from the session cache.
    FooterMiss,
    /// Sparse selection supplied scan ranges.
    SparsePath,
    /// Caller supplied natural boundaries.
    PrecomputedPath,
    /// Native boundary planning selected.
    NativePath,
    /// Bounded native planning refused its reservation budget.
    BudgetRefusal,
    /// Successful native boundary count, after deduplication/subdivision.
    Boundaries,
    /// Logical bytes in successful native boundary output (not peak memory).
    BoundaryBytes,
}

#[derive(Debug)]
struct StageMetrics {
    attempts: Counter,
    success: Counter,
    failure: Counter,
    cancelled: Counter,
    wall_ns: Counter,
}

/// Install with `session.with_some(PlanningMetrics::new(registry))` to enable attribution.
/// Construct once per session and reuse its fixed handles across attempts. Metrics retain no
/// source, reader, future, error or identity. Absent this variable, scopes do not read a clock.
#[derive(Clone, Debug)]
pub struct PlanningMetrics {
    stages: Arc<[StageMetrics; 7]>,
    events: Arc<[Counter; 8]>,
}

impl PlanningMetrics {
    /// Register the fixed set of counters in the caller's existing registry.
    pub fn new(registry: &dyn MetricsRegistry) -> Self {
        let stages = [
            "source",
            "discovery",
            "physical_open",
            "footer_open",
            "reader",
            "field_masks",
            "native_splits",
        ];
        let events = [
            "footer_hit",
            "footer_miss",
            "sparse_path",
            "precomputed_path",
            "native_path",
            "budget_refusal",
            "boundaries",
            "boundary_bytes",
        ];
        Self {
            stages: Arc::new(stages.map(|stage| {
                let counter = |suffix| {
                    registry.register_counter(format!("planning.{stage}.{suffix}").into(), vec![])
                };
                StageMetrics {
                    attempts: counter("attempts"),
                    success: counter("success"),
                    failure: counter("failure"),
                    cancelled: counter("cancelled"),
                    wall_ns: counter("wall_ns"),
                }
            })),
            events: Arc::new(events.map(|event| {
                registry.register_counter(format!("planning.{event}").into(), vec![])
            })),
        }
    }

    /// Record a fixed event when attribution is enabled.
    pub fn record(session: &VortexSession, event: PlanningEvent, count: u64) {
        if let Some(metrics) = session.get_opt::<Self>() {
            metrics.events[event as usize].add(count);
        }
    }
}

impl SessionVar for PlanningMetrics {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Attempt scope. Dropping an unfinished scope records cancellation/unwind; call `finish` on
/// both success and error paths to distinguish completion from cancellation. Nested wall times
/// overlap and must not be summed as exclusive costs.
pub struct PlanningScope {
    state: Option<(PlanningMetrics, PlanningStage, Instant)>,
    finished: bool,
}

impl PlanningScope {
    /// Begin an attributed stage only when its session variable is installed.
    pub fn new(session: &VortexSession, stage: PlanningStage) -> Self {
        let state = session.get_opt::<PlanningMetrics>().map(|metrics| {
            metrics.stages[stage as usize].attempts.add(1);
            ((*metrics).clone(), stage, Instant::now())
        });
        Self {
            state,
            finished: false,
        }
    }

    /// Complete a stage, preserving the original result and error type.
    pub fn finish<T, E>(mut self, result: Result<T, E>) -> Result<T, E> {
        if let Some((metrics, stage, _)) = &self.state {
            let stage = &metrics.stages[*stage as usize];
            if result.is_ok() {
                stage.success.add(1);
            } else {
                stage.failure.add(1);
            }
        }
        self.finished = true;
        result
    }
}

impl Drop for PlanningScope {
    fn drop(&mut self) {
        if let Some((metrics, stage, start)) = &self.state {
            let stage = &metrics.stages[*stage as usize];
            stage
                .wall_ns
                .add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
            if !self.finished {
                stage.cancelled.add(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_metrics::DefaultMetricsRegistry;
    use vortex_metrics::MetricValue;

    use super::*;

    #[test]
    fn planning_attribution_fixed_handles_and_absent_scope() {
        let session = VortexSession::empty();
        let absent = PlanningScope::new(&session, PlanningStage::Source);
        assert!(absent.state.is_none());
        let registry = DefaultMetricsRegistry::default();
        session.register(PlanningMetrics::new(&registry));
        let count = registry.snapshot().len();
        for _ in 0..100 {
            PlanningScope::new(&session, PlanningStage::Source)
                .finish(Ok::<_, ()>(()))
                .unwrap();
            let _cancelled = PlanningScope::new(&session, PlanningStage::Source);
        }
        let snapshot = registry.snapshot();
        assert_eq!(snapshot.len(), count);
        assert_eq!(count, 43);
        for suffix in ["success", "cancelled"] {
            let metric = snapshot
                .iter()
                .find(|m| m.name().as_ref() == format!("planning.source.{suffix}"))
                .unwrap();
            let MetricValue::Counter(counter) = metric.value() else {
                panic!("counter")
            };
            assert_eq!(counter.value(), 100);
        }
    }
}
