// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Request latency and body pacing are independent of the backing store.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use parking_lot::Mutex;
use tokio::sync::Mutex as AsyncMutex;
use tokio::sync::OwnedMutexGuard;
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio::time::sleep_until;

use crate::Config;
use crate::Mode;
use crate::config::Table;
use crate::model::Profile;
use crate::model::draw;

#[derive(Debug)]
pub(crate) struct Pacing {
    pub(crate) config: Config,
    table: Table,
    pub(crate) seed: u64,
    profile: Option<Profile>,
    ordinals: Mutex<BTreeMap<u64, u64>>,
    link: Option<(u32, Arc<AsyncMutex<Instant>>)>,
    shards: Vec<(u32, Arc<AsyncMutex<Instant>>)>,
}

// Keep at most one frame in service per link. Queued frames have no
// reservation, and dropping a pending frame charges only elapsed time.
struct Reservation(OwnedMutexGuard<Instant>);

impl Drop for Reservation {
    fn drop(&mut self) {
        *self.0 = (*self.0).min(Instant::now());
    }
}

pub(crate) struct Schedule {
    cursor: Option<(Instant, Instant)>,
    start: Instant,
    pub header: Instant,
    first: Instant,
    first_chunk_bytes: u64,
    transfer: Duration,
    cap: Option<u32>,
    pub load_band: Option<u64>,
}

fn transfer_time(bytes: u64, mib_s: u32) -> Duration {
    Duration::from_secs_f64(bytes as f64 / (f64::from(mib_s) * 1_048_576.0))
}

fn pick<T: Copy>(values: &[T], hash: u64) -> T {
    values[usize::try_from(hash % values.len() as u64).unwrap_or_default()]
}

impl Pacing {
    pub fn new(mut config: Config) -> anyhow::Result<Self> {
        if config.mode == Mode::Local {
            anyhow::ensure!(
                config.latency_ms.is_none()
                    && config.head_latency_ms.is_none()
                    && config.list_latency_ms.is_none()
                    && config.connection_mib_s.is_none()
                    && config.total_mib_s.is_none()
                    && config.max_connections.is_none(),
                "local mode does not apply latency, rate or connection limits"
            );
        }
        let table = Table::load(&config)?;
        let mut profile = if config.mode == Mode::Empirical {
            Some(Profile::load(config.profile.as_deref())?)
        } else {
            None
        };
        let seed = config
            .seed
            .or_else(|| profile.as_ref().map(|p| p.seed))
            .unwrap_or(20261027);
        if let Some(profile) = &mut profile {
            profile.seed = seed;
            // Preserve explicit overrides, including zero for a warm pool.
            config.network.connection_setup_ms = config
                .network
                .connection_setup_ms
                .or(profile.connection_setup_ms);
        }
        let link = config
            .total_mib_s
            .map(|rate| (rate.get(), Arc::new(AsyncMutex::new(Instant::now()))));
        let mut shards = Vec::new();
        if let Some(rate) = config.network.shard_mib_s {
            let n = config.network.shards.map_or(1, |n| n.get());
            anyhow::ensure!(n <= 65536, "Too many shards");
            shards.extend((0..n).map(|_| (rate.get(), Arc::new(AsyncMutex::new(Instant::now())))));
        }
        Ok(Self {
            config,
            table,
            seed,
            profile,
            ordinals: Mutex::default(),
            link,
            shards,
        })
    }

    fn ordinal(&self, key: &str, operation: &str) -> u64 {
        let token = draw(self.seed, key, operation, 0);
        let mut counts = self.ordinals.lock();
        let count = counts.entry(token).or_default();
        let ordinal = *count;
        *count = count.wrapping_add(1);
        ordinal
    }

    pub fn load_window(&self) -> Duration {
        if self.profile.as_ref().is_some_and(|p| p.steady_state)
            && self.config.latency_ms != Some(0)
        {
            Duration::from_millis(1)
        } else {
            Duration::ZERO
        }
    }

    pub fn metadata(&self, key: &str, list: bool) -> Duration {
        if self.config.mode == Mode::Local {
            return Duration::ZERO;
        }
        let override_ms = if list {
            self.config.list_latency_ms
        } else {
            self.config.head_latency_ms
        };
        if let Some(ms) = override_ms {
            return Duration::from_millis(ms.into());
        }
        if self.config.mode == Mode::Fixed {
            return Duration::from_millis(self.config.latency_ms.unwrap_or(26).into());
        }
        let operation = if list { "LIST" } else { "HEAD" };
        let hash = draw(self.seed, key, operation, self.ordinal(key, operation));
        if let Some(profile) = &self.profile {
            let samples = if list {
                &profile.list_us
            } else {
                &profile.head_us
            };
            if !samples.is_empty() {
                return Duration::from_micros(pick(samples, hash));
            }
        }
        let samples = if list {
            &self.table.list_ms
        } else {
            &self.table.head_ms
        };
        Duration::from_secs_f64(pick(samples, hash) / 1000.0)
    }

    pub fn get(
        &self,
        start: Instant,
        key: &str,
        range: &Range<u64>,
        active: u64,
    ) -> anyhow::Result<Schedule> {
        let bytes = range.end - range.start;
        let cap = self.config.connection_mib_s.map(|v| v.get());
        let latency = self
            .config
            .latency_ms
            .map(|ms| Duration::from_millis(ms.into()));
        if let Some(profile) = &self.profile {
            let range_key = format!("{}..{}", range.start, range.end);
            let timing = profile.timing(
                key,
                &range_key,
                bytes,
                active,
                self.ordinal(key, &range_key),
            )?;
            let header = start + latency.unwrap_or_else(|| Duration::from_micros(timing.header_us));
            let first = header + Duration::from_micros(timing.gap_us);
            let transfer = Duration::from_micros(timing.transfer_us);
            first
                .checked_add(transfer)
                .context("Invalid phase deadline")?;
            return Ok(Schedule {
                cursor: None,
                start,
                header,
                first,
                first_chunk_bytes: timing.first_chunk_bytes,
                transfer,
                load_band: Some(timing.load_band),
                cap,
            });
        }
        let (delay, rate) = match self.config.mode {
            Mode::Distribution => {
                let tag = format!("{}..{}", range.start, range.end);
                let hash = draw(self.seed, key, &tag, self.ordinal(key, &tag));
                (
                    Duration::from_secs_f64(pick(&self.table.get_ms, hash) / 1000.0),
                    self.table.connection_mib_s.get(),
                )
            }
            Mode::Local => (Duration::ZERO, 125),
            _ => (Duration::from_millis(26), 125),
        };
        let header = start + latency.unwrap_or(delay);
        let transfer = if self.config.mode == Mode::Local {
            Duration::ZERO
        } else {
            transfer_time(bytes, cap.unwrap_or(rate))
        };
        Ok(Schedule {
            cursor: None,
            start,
            header,
            first: header,
            first_chunk_bytes: 0,
            transfer,
            load_band: None,
            cap: None,
        })
    }

    // Reserve only the next frame, after it becomes eligible. A slow stream must
    // never hold the entire link while waiting for its own service delay.
    pub async fn pace(
        &self,
        schedule: &mut Schedule,
        shard: usize,
        offset: u64,
        end: u64,
        length: u64,
    ) -> bool {
        let mut deadline = schedule.deadline(end, length);
        if let Some(rate) = schedule.cap {
            // Empirical time-to-first-byte includes the first chunk. Count
            // every byte against the whole request and only the rest after it.
            deadline = deadline.max(schedule.start + transfer_time(end, rate)).max(
                schedule.first
                    + transfer_time(end.saturating_sub(schedule.first_chunk_bytes), rate),
            );
        }
        let budget = Duration::from_millis(self.config.network.burst_ms.unwrap_or(5).into());
        // Track service on this stream independently of the shared link.
        // Contention must not bank credit for a later uncapped burst.
        let nominal = deadline;
        // Uncapped empirical samples describe absolute arrival times. If the
        // reader stops polling, already arrived bytes stay available to it.
        if let Some((previous, reserved)) = schedule.cursor
            && (schedule.load_band.is_none()
                || schedule.cap.is_some()
                || self.link.is_some()
                || !self.shards.is_empty())
        {
            let floor = Instant::now().checked_sub(budget).unwrap_or(schedule.start);
            let cost = nominal.duration_since(previous);
            deadline = deadline.max(reserved.max(floor) + cost);
        }
        if self.link.is_some() || !self.shards.is_empty() {
            // Drive shared service independently of the consumer. Pausing
            // the stream cannot pin either lock past delivery. Dropping it
            // aborts the in-flight frame and returns its unused bandwidth.
            let limits = [self.shards.get(shard).cloned(), self.link.clone()];
            // A learned first-byte delay already includes receiving the first
            // chunk. Allow its reservation to overlap that delay, subject to
            // the same bounded catch-up budget as every other frame.
            let earliest = if schedule.load_band.is_some() && offset == 0 {
                schedule.start
            } else {
                schedule.first
            };
            let mut frame = JoinSet::new();
            frame.spawn(async move {
                let mut reservations = [None, None];
                for (slot, limit) in reservations.iter_mut().zip(limits) {
                    let Some((rate, clock)) = limit else { continue };
                    let cost = transfer_time(end - offset, rate);
                    let eligible = deadline.checked_sub(cost).unwrap_or(earliest).max(earliest);
                    wait_until(eligible).await;
                    let mut next = clock.lock_owned().await;
                    let floor = Instant::now().checked_sub(budget).unwrap_or(earliest);
                    *next = (*next).max(floor).max(eligible) + cost;
                    deadline = *next;
                    *slot = Some(Reservation(next));
                }
                if let Some(shard) = &mut reservations[0] {
                    *shard.0 = deadline;
                }
                let waited = deadline > Instant::now();
                wait_until(deadline).await;
                (deadline, waited && deadline.elapsed() > budget)
            });
            let (delivered, late) = match frame.join_next().await {
                Some(Ok(result)) => result,
                Some(Err(err)) => std::panic::resume_unwind(err.into_panic()),
                None => unreachable!("one frame was scheduled"),
            };
            schedule.cursor = Some((nominal, delivered));
            return late;
        }
        schedule.cursor = Some((nominal, deadline));
        // A deadline already past on entry is consumer backpressure, not
        // timer overshoot. Only count late wakeups from a scheduled wait.
        if deadline <= Instant::now() {
            return false;
        }
        sleep_until(deadline).await;
        deadline.elapsed() > budget
    }
}

pub(super) async fn wait_until(deadline: Instant) {
    if Instant::now() < deadline {
        sleep_until(deadline).await;
    }
}

// The same delivery quantum applies to every backing store.
pub(super) const FRAME_BYTES: usize = 8 * 1024;

impl Schedule {
    // Never coalesce an observed first chunk with later bytes.
    pub fn frame_size(&self, offset: u64, length: u64) -> usize {
        let boundary = if offset < self.first_chunk_bytes {
            self.first_chunk_bytes.min(length)
        } else {
            length
        };
        usize::try_from(boundary - offset)
            .unwrap_or(usize::MAX)
            .min(FRAME_BYTES)
    }

    fn deadline(&self, end: u64, length: u64) -> Instant {
        // The SDK's first chunk may cover several simulator frames. Only
        // subsequent bytes incur the observed remaining transfer cost.
        if end == length {
            return self.first + self.transfer;
        }
        if end <= self.first_chunk_bytes {
            return self.first;
        }
        self.first
            + self.transfer.mul_f64(
                (end - self.first_chunk_bytes) as f64 / (length - self.first_chunk_bytes) as f64,
            )
    }
}
