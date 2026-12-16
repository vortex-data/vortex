// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Read-time pruning support for zoned layouts.

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::OnceLock;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
#[cfg(test)]
use std::sync::atomic::Ordering;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use parking_lot::RwLock;
use tracing::trace;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_error::SharedVortexResult;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::Layout;
use crate::LazyReaderChildren;
use crate::VTable;
use crate::expr_cache::WeakExprCache;
use crate::layouts::SharedFutureSlot;
use crate::layouts::is_shared_future_usable;
use crate::layouts::zoned::ZoneMapSpec;
use crate::layouts::zoned::zone_map::ZoneMap;

type SharedZoneMap = Shared<BoxFuture<'static, SharedVortexResult<ZoneMap>>>;
pub(super) type SharedPruningResult =
    Shared<BoxFuture<'static, SharedVortexResult<Arc<PruningResult>>>>;
type PredicateCache = Arc<OnceLock<Option<BoundExpression>>>;

/// The futures that one zone map prunes a filter with.
#[derive(Clone)]
pub(super) struct PruningFutures {
    /// The read of the zone table, which every filter over the zone map shares.
    pub(super) zone_map: SharedZoneMap,
    /// The zones that the zone map prunes for the filter, evaluated once this is polled.
    pub(super) result: SharedPruningResult,
}

impl PruningFutures {
    /// Whether neither future has failed. A result that was never polled is unusable too if its
    /// zone map failed to read.
    fn is_usable(&self) -> bool {
        is_shared_future_usable(&self.zone_map) && is_shared_future_usable(&self.result)
    }
}

/// The state a reader prunes with for one zone map of a layout.
pub(super) struct PruningState {
    /// The index of the zones child among the children of the layout.
    zones_child: usize,
    zone_count: usize,
    row_count: u64,
    dtype: DType,
    spec: ZoneMapSpec,
    /// Reads the zones child as the table of `spec`.
    zones_projection: BoundExpression,
    lazy_children: Arc<LazyReaderChildren>,
    session: VortexSession,
    pruning_futures: LazyLock<WeakExprCache<Option<PruningFutures>>>,
    zone_map: SharedFutureSlot<ZoneMap>,
    pruning_predicates: LazyLock<WeakExprCache<PredicateCache>>,
    #[cfg(test)]
    pub(super) evaluations: Arc<AtomicUsize>,
}

impl PruningState {
    /// Creates the pruning state of one zone map of `layout`, whose children `lazy_children`
    /// reads and whose child `zones_child` holds `zone_map` once it is read through
    /// `zones_projection`.
    pub(super) fn try_new<V: VTable>(
        layout: &Layout<V>,
        zone_map: &ZoneMapSpec,
        zones_child: usize,
        zones_projection: Expression,
        lazy_children: Arc<LazyReaderChildren>,
        session: VortexSession,
    ) -> VortexResult<Self> {
        let row_count = layout.row_count();
        let zone_len = zone_map.zone_len() as u64;
        let zone_count = usize::try_from(layout.children().child_row_count(zones_child))?;

        // A zone count that disagrees with `row_count` / `zone_len` would index past the mask.
        vortex_ensure!(
            zone_len > 0,
            "zoned layout reader requires a non-zero zone length"
        );
        vortex_ensure_eq!(
            zone_count as u64,
            row_count.div_ceil(zone_len),
            "zoned layout zone count must cover {row_count} rows of {zone_len}-row zones"
        );

        Ok(Self {
            zones_child,
            zone_count,
            row_count,
            dtype: layout.dtype().clone(),
            spec: zone_map.clone(),
            zones_projection: zones_projection.bind(&V::child_dtype(layout, zones_child)?)?,
            lazy_children,
            session,
            pruning_futures: LazyLock::new(|| WeakExprCache::with_shard_amount(8)),
            zone_map: Default::default(),
            #[cfg(test)]
            evaluations: Default::default(),
            pruning_predicates: LazyLock::new(|| WeakExprCache::with_shard_amount(8)),
        })
    }

    /// The number of rows in each zone, except possibly the last.
    pub(super) fn zone_len(&self) -> u64 {
        self.spec.zone_len() as u64
    }

    /// The futures the zone map prunes `expr` with, or `None` if `expr` has no pruning predicate
    /// that reads a statistic the zone map stores. A zone map cannot prune any other filter, so
    /// its table is not read for one.
    ///
    /// Calling this registers the read of the zone table with the segment source. The read
    /// starts once either future is polled, and the predicate is evaluated only once the result
    /// is, so a caller can read several zone maps at once and evaluate only those it needs.
    pub(super) fn pruning_futures(&self, expr: &BoundExpression) -> Option<PruningFutures> {
        self.pruning_futures.get_or_insert_valid_with(
            expr,
            |entry| entry.as_ref().is_none_or(PruningFutures::is_usable),
            || {
                let dynamic_updates = DynamicExprUpdates::new(expr);
                match self.pruning_predicate(expr) {
                    None => {
                        trace!(%expr, "no pruning predicate");
                        None
                    }
                    Some(predicate) => {
                        trace!(%expr, ?predicate, "constructed pruning predicate");
                        let expr = expr.detach_identity();
                        let zone_map = self.zone_map();
                        let session = self.session.clone();

                        #[cfg(test)]
                        let evaluations = Arc::clone(&self.evaluations);
                        Some(PruningFutures {
                            zone_map: zone_map.clone(),
                            result: async move {
                                let zone_map = zone_map.await?;
                                let lowered = zone_map.lower_stats(predicate.clone()).and_then(
                                    |lowered_predicate| {
                                        #[cfg(test)]
                                        evaluations.fetch_add(1, Ordering::Relaxed);
                                        let mask =
                                            zone_map.prune_lowered(&lowered_predicate, &session)?;
                                        Ok((lowered_predicate, mask))
                                    },
                                );
                                let (lowered_predicate, initial_mask) = lowered.map_err(|err| {
                                    err.with_context(format!(
                                        "While evaluating pruning predicate {} (derived from {})",
                                        predicate, expr
                                    ))
                                })?;

                                Ok(Arc::new(PruningResult {
                                    zone_map,
                                    lowered_predicate,
                                    dynamic_updates,
                                    latest_result: RwLock::new((0, initial_mask)),
                                    session,
                                }))
                            }
                            .boxed()
                            .shared(),
                        })
                    }
                }
            },
        )
    }

    /// The pruning predicate of `expr`, or `None` if it has none, or one that reads no statistic
    /// the zone map stores.
    fn pruning_predicate(&self, expr: &BoundExpression) -> Option<BoundExpression> {
        self.pruning_predicates
            .get_or_insert_with(expr, || Arc::new(OnceLock::new()))
            .get_or_init(|| {
                let predicate = match expr.falsify(&self.session) {
                    Ok(predicate) => predicate?.detach_identity(),
                    Err(error) => {
                        trace!(%expr, %error, "failed to construct stats rewrite predicate");
                        return None;
                    }
                };
                // A predicate whose statistics fail to bind is kept, so that it fails where the
                // zone map is evaluated.
                self.spec
                    .stores_stat_of(&self.dtype, &predicate)
                    .unwrap_or(true)
                    .then_some(predicate)
            })
            .clone()
    }

    fn zone_map(&self) -> SharedZoneMap {
        self.zone_map.get_or_init(move || {
            let zone_count = self.zone_count;
            let zones_reader = self
                .lazy_children
                .get(self.zones_child)
                .vortex_expect("failed to get zone child");
            let zones_eval = zones_reader
                .projection_evaluation(
                    &(0..zone_count as u64),
                    &self.zones_projection,
                    MaskFuture::new_true(zone_count),
                )
                .vortex_expect("Failed construct zone map evaluation");
            let session = self.session.clone();
            let zone_len = self.zone_len();
            let row_count = self.row_count;
            let dtype = self.dtype.clone();
            let aggregate_fns = Arc::clone(self.spec.aggregate_fns());

            async move {
                let mut ctx = session.create_execution_ctx();
                let zones_array = zones_eval.await?.execute::<StructArray>(&mut ctx)?;
                ZoneMap::try_new(dtype, zones_array, aggregate_fns, zone_len, row_count)
            }
            .map_err(Arc::new)
            .boxed()
            .shared()
        })
    }
}

pub(super) struct PruningResult {
    zone_map: ZoneMap,
    lowered_predicate: BoundExpression,
    dynamic_updates: Option<DynamicExprUpdates>,
    latest_result: RwLock<(u64, Mask)>,
    session: VortexSession,
}

impl PruningResult {
    pub(super) fn mask(&self) -> VortexResult<Mask> {
        let Some(dynamic_updates) = &self.dynamic_updates else {
            return Ok(self.latest_result.read().1.clone());
        };

        let version = dynamic_updates.version();

        {
            let read_guard = self.latest_result.read();
            if read_guard.0 >= version {
                return Ok(read_guard.1.clone());
            }
        }

        let mut guard = self.latest_result.write();
        if guard.0 >= version {
            return Ok(guard.1.clone());
        }

        trace!(
            version,
            predicate = %self.lowered_predicate,
            "recomputing pruning mask"
        );

        let next_mask = self
            .zone_map
            .prune_lowered(&self.lowered_predicate, &self.session)
            .map_err(|err| {
                err.with_context(format!(
                    "While evaluating pruning predicate {}",
                    self.lowered_predicate
                ))
            })?;
        *guard = (version, next_mask.clone());

        Ok(next_mask)
    }
}
