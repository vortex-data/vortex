// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use serde::Deserialize;
use serde::Serialize;

use crate::Metrics;

/// Select the timing model independently of the backing store.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Replay joint GET phase observations by size and load (default Vortex S3).
    #[default]
    Empirical,
    /// Constant latency plus transfer time (default 26 ms and 125 MiB/s).
    Fixed,
    /// Independent operation latency tables and a constant transfer rate.
    Distribution,
    /// No simulated delays or admission limit.
    Local,
}

/// Simulation settings. The default uses the bundled Vortex S3 observations.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Request timing model.
    pub mode: Mode,
    /// JSON profile for empirical or distribution mode.
    pub profile: Option<PathBuf>,
    /// Override GET header latency (and fixed-mode metadata defaults), in milliseconds.
    pub latency_ms: Option<u32>,
    /// Override HEAD latency in milliseconds.
    pub head_latency_ms: Option<u32>,
    /// Override latency per LIST page in milliseconds.
    pub list_latency_ms: Option<u32>,
    /// Override per-stream rate in MiB/s. In empirical mode this caps sampled throughput.
    pub connection_mib_s: Option<NonZeroU32>,
    /// Share an optional GET bandwidth budget across all streams in MiB/s.
    pub total_mib_s: Option<NonZeroU32>,
    /// Concurrent simulated requests, including those streaming a body (default 128).
    pub max_connections: Option<NonZeroUsize>,
    /// Additional network effects. Empirical profiles can supply connection setup.
    pub network: Network,
    /// Deterministic draw seed (default from profile or 20261027).
    pub seed: Option<u64>,
    /// Receive final counters when the last store handle and response are released.
    #[serde(skip)]
    pub on_finish: Option<fn(&Metrics)>,
}

/// Equal-weight operation latency samples for a simple custom model.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Table {
    #[serde(default, rename = "source")]
    _source: String,
    #[serde(default, rename = "description")]
    _description: String,
    pub get_ms: Vec<f64>,
    pub head_ms: Vec<f64>,
    pub list_ms: Vec<f64>,
    pub connection_mib_s: NonZeroU32,
}

impl Table {
    pub fn load(config: &Config) -> anyhow::Result<Self> {
        let table: Self = match (config.mode, &config.profile) {
            (Mode::Distribution, Some(path)) => serde_json::from_slice(&std::fs::read(path)?)?,
            (Mode::Fixed | Mode::Local, Some(_)) => {
                anyhow::bail!("profile requires empirical or distribution mode")
            }
            _ => serde_json::from_str(include_str!("../profiles/s3-standard.json"))?,
        };
        for values in [&table.get_ms, &table.head_ms, &table.list_ms] {
            anyhow::ensure!(
                !values.is_empty() && values.iter().all(|ms| (0.0..=3_600_000.0).contains(ms)),
                "Each operation requires samples between zero and one hour in milliseconds"
            );
        }
        Ok(table)
    }
}

/// Opt-in sensitivity experiments, layered on top of the chosen profile.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Network {
    /// Extra latency on first use of each simulated pool slot. Zero overrides a learned cost.
    pub connection_setup_ms: Option<u32>,
    /// Maximum persistent latency penalty per simulated connection.
    pub connection_jitter_ms: Option<u32>,
    /// Maximum independent extra latency per operation.
    pub request_jitter_ms: Option<u32>,
    /// Number of logical key groups (default 1).
    pub shards: Option<NonZeroUsize>,
    /// Group by first N path components. Zero hashes the whole key.
    pub prefix_depth: Option<usize>,
    /// Base additional latency per shard.
    pub shard_latency_ms: Option<u32>,
    /// Maximum additional latency shared by requests on a shard.
    pub shard_jitter_ms: Option<u32>,
    /// Duration of each shard jitter draw (default 100 ms).
    pub shard_window_ms: Option<NonZeroU32>,
    /// Concurrent request ceiling per shard.
    pub shard_connections: Option<NonZeroUsize>,
    /// Maximum shared body throughput per shard in MiB/s.
    pub shard_mib_s: Option<NonZeroU32>,
    /// Extra latency for the first GET of a key.
    pub cold_extra_ms: Option<u32>,
    /// Make a key cold again after this idle interval.
    pub cold_after_ms: Option<NonZeroU32>,
    /// Maximum entries per LIST page (default 1000).
    pub list_page_size: Option<NonZeroUsize>,
    /// Maximum unused time credit per shared link (default 5 ms).
    pub burst_ms: Option<u32>,
}
