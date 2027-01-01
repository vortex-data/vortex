// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Logical leases, independent of how the front end manages TCP sockets.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::Config;
use crate::Mode;
use crate::Network;
use crate::model::draw;

#[derive(Debug, Default)]
struct Connections {
    next: u64,
    idle: Vec<u64>,
    requests: BTreeMap<u64, u64>,
    // For each key, count open GETs and record when the last one finished.
    seen: BTreeMap<u64, (usize, Instant)>,
}

#[derive(Debug)]
pub(crate) struct Router {
    epoch: Instant,
    options: Network,
    seed: u64,
    connections: Mutex<Connections>,
    pool: Option<Arc<Semaphore>>,
    partitions: Vec<Arc<Semaphore>>,
    count: usize,
}

pub(crate) struct Lease {
    router: Arc<Router>,
    _permits: [Option<OwnedSemaphorePermit>; 2],
    cold_key: Option<u64>,
    pub connection: u64,
    pub shard: usize,
    pub delay: Duration,
    pub queued: Duration,
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.router.pool.is_some() {
            let mut conn = self.router.connections.lock();
            conn.idle.push(self.connection);
            if let Some(key) = self.cold_key
                && let Some((active, finished)) = conn.seen.get_mut(&key)
            {
                *active -= 1;
                *finished = Instant::now();
            }
        }
    }
}

impl Router {
    pub fn new(config: &Config, seed: u64) -> anyhow::Result<Self> {
        let options = config.network.clone();
        let limit = config.max_connections.map_or(128, |n| n.get());
        let count = options.shards.map_or(1, |n| n.get());
        anyhow::ensure!(
            limit <= Semaphore::MAX_PERMITS && count <= 65536,
            "Invalid connection or shard count"
        );
        anyhow::ensure!(
            options.list_page_size.is_none_or(|n| n.get() <= 1000),
            "Use 1 to 1000 entries per LIST page"
        );
        anyhow::ensure!(
            options.cold_after_ms.is_none() || options.cold_extra_ms.is_some(),
            "Cold interval requires a cold penalty"
        );
        anyhow::ensure!(
            config.mode != Mode::Local || options == Network::default(),
            "local mode disables network effects"
        );
        let partitions = if let Some(cap) = options.shard_connections {
            anyhow::ensure!(
                cap.get() <= Semaphore::MAX_PERMITS,
                "Invalid shard connection count"
            );
            (0..count)
                .map(|_| Arc::new(Semaphore::new(cap.get())))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            epoch: Instant::now(),
            options,
            seed,
            connections: Mutex::default(),
            pool: (config.mode != Mode::Local).then(|| Arc::new(Semaphore::new(limit))),
            partitions,
            count,
        })
    }

    fn shard(&self, key: &str) -> usize {
        if self.count == 1 {
            return 0;
        }
        let depth = self.options.prefix_depth.unwrap_or(0);
        let group = if depth == 0 {
            key
        } else {
            key.match_indices('/')
                .nth(depth - 1)
                .map_or(key, |(end, _)| &key[..end])
        };
        usize::try_from(draw(self.seed, group, "shard", 0) % self.count as u64).unwrap_or_default()
    }

    pub async fn acquire(self: &Arc<Self>, key: &str, operation: &str) -> Lease {
        let arrival = Instant::now();
        let shard = self.shard(key);
        // Wait for the shard first so a hot prefix cannot occupy unrelated slots.
        let mut permits = [None, None];
        for (target, pool) in permits
            .iter_mut()
            .zip([self.partitions.get(shard), self.pool.as_ref()])
        {
            if let Some(pool) = pool {
                let Ok(permit) = Arc::clone(pool).acquire_owned().await else {
                    unreachable!("the simulator never closes its private semaphores")
                };
                *target = Some(permit);
            }
        }
        let now = Instant::now();
        let cfg = &self.options;
        let mut conn = self.connections.lock();
        let mut ms = u64::from(cfg.shard_latency_ms.unwrap_or_default());
        let id = if self.pool.is_none() {
            0
        } else if let Some(id) = conn.idle.pop() {
            id
        } else {
            conn.next += 1;
            ms += u64::from(cfg.connection_setup_ms.unwrap_or_default());
            conn.next
        };
        let jitter = |limit: Option<u32>, label: &str, token: u64, window: u64| {
            limit.map_or(0, |n| {
                draw(self.seed ^ token, label, "delay", window) % (u64::from(n) + 1)
            })
        };
        let window = u64::try_from(
            self.epoch.elapsed().as_millis()
                / u128::from(cfg.shard_window_ms.map_or(100, |n| n.get())),
        )
        .unwrap_or(u64::MAX);
        ms += jitter(cfg.connection_jitter_ms, "connection", id, 0);
        if cfg.request_jitter_ms.is_some() {
            let token = draw(self.seed, key, operation, 0);
            let ordinal = conn.requests.entry(token).or_default();
            ms += jitter(cfg.request_jitter_ms, "request", token, *ordinal);
            *ordinal = ordinal.wrapping_add(1);
        }
        ms += jitter(cfg.shard_jitter_ms, "shard", shard as u64, window);
        let cold_key = cfg
            .cold_extra_ms
            .filter(|_| operation == "GET")
            .map(|penalty| {
                let token = draw(self.seed, key, "cold", 0);
                let cold = conn.seen.get(&token).is_none_or(|&(active, finished)| {
                    active == 0
                        && cfg.cold_after_ms.is_some_and(|n| {
                            now.duration_since(finished) >= Duration::from_millis(n.get().into())
                        })
                });
                if cold {
                    ms += u64::from(penalty);
                }
                conn.seen.entry(token).or_insert((0, now)).0 += 1;
                token
            });
        Lease {
            cold_key,
            router: Arc::clone(self),
            _permits: permits,
            connection: id,
            shard,
            delay: Duration::from_millis(ms),
            queued: now - arrival,
        }
    }
}
