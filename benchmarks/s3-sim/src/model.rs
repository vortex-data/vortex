// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Joint response phase sampling from the Vortex S3 measurement study.

use std::fs;
use std::path::Path;

use anyhow::Context;
use serde::Deserialize;
use serde::Serialize;

const LEGACY_INFLIGHT: [u64; 5] = [1, 4, 16, 64, u64::MAX];

/// A frozen empirical model of response headers, first bytes and remaining transfer cost.
///
/// Samples store integer microseconds, source byte length and exact integer probability mass.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    // Version 1 carried a single metadata estimate. Replay uses the operation tables.
    #[serde(default, rename = "metadata_header_us")]
    _legacy_metadata: Option<u64>,
    profile_version: u64,
    #[serde(default)]
    pub(crate) steady_state: bool,
    #[serde(default)]
    pub(crate) connection_setup_ms: Option<u32>,
    pub(crate) seed: u64,
    #[serde(default)]
    pub(crate) head_us: Vec<u64>,
    #[serde(default)]
    pub(crate) list_us: Vec<u64>,
    bands: Vec<Band>,
    training: serde_json::Value,
}

// Header, first-byte gap, remaining duration, source bytes, weight,
// and (from version 2) the first observed SDK chunk size.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Sample(u64, u64, u64, u64, u64, #[serde(default)] u64);

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Band {
    max_bytes: u64,
    observations: u64,
    samples: Vec<Sample>,
    concurrency: Vec<Load>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Load {
    max_inflight: u64,
    observations: u64,
    samples: Vec<Sample>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Timing {
    pub header_us: u64,
    pub load_band: u64,
    pub gap_us: u64,
    pub first_chunk_bytes: u64,
    pub transfer_us: u64,
}

impl Profile {
    /// Loads and validates a learned profile with at least two recorded real measurement windows.
    pub(super) fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let profile: Self = match path {
            Some(path) => serde_json::from_slice(&fs::read(path)?)?,
            None => serde_json::from_slice(include_bytes!("../profiles/ci-us-east-1-c8gd16.json"))?,
        };
        profile.validate()?;
        anyhow::ensure!(
            path.is_some() || profile.training["collection_scope"] != "single_host",
            "A single-host profile requires explicit profile selection"
        );
        anyhow::ensure!(
            profile.training["measurement_windows"]
                .as_array()
                .is_some_and(|w| w.iter().any(|window| window != &w[0])),
            "A learned profile requires at least two distinct real measurement windows"
        );
        Ok(profile)
    }

    fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            matches!(self.profile_version, 1 | 2) && !self.bands.is_empty(),
            "Unsupported or empty model profile"
        );
        anyhow::ensure!(
            self.head_us
                .iter()
                .chain(&self.list_us)
                .all(|&us| us <= 3_600_000_000),
            "Metadata delay exceeds one hour"
        );
        anyhow::ensure!(
            self.bands
                .windows(2)
                .all(|w| w[0].max_bytes < w[1].max_bytes),
            "Size bands must increase"
        );
        for band in &self.bands {
            anyhow::ensure!(band.max_bytes > 0, "Size bounds must be positive");
            validate_samples(&band.samples, band.observations)?;
            anyhow::ensure!(
                band.concurrency
                    .windows(2)
                    .all(|w| w[0].max_inflight < w[1].max_inflight),
                "Concurrency bands must increase"
            );
            for load in &band.concurrency {
                anyhow::ensure!(load.max_inflight > 0, "Invalid concurrency band");
                validate_samples(&load.samples, load.observations)?;
            }
        }
        Ok(())
    }

    pub(super) fn timing(
        &self,
        path: &str,
        range: &str,
        bytes: u64,
        inflight: u64,
        ordinal: u64,
    ) -> anyhow::Result<Timing> {
        let band = self
            .bands
            .iter()
            .find(|b| bytes <= b.max_bytes)
            .or_else(|| self.bands.last())
            .context("No size band")?;
        let loads = &band.concurrency;
        let load = if self.profile_version == 1
            && loads
                .iter()
                .all(|l| LEGACY_INFLIGHT.contains(&l.max_inflight))
        {
            // Sparse v1 profiles fell back to the last populated lower bucket.
            let upper = LEGACY_INFLIGHT
                .iter()
                .find(|&&n| inflight <= n)
                .context("Invalid in-flight count")?;
            loads
                .iter()
                .rev()
                .find(|l| l.max_inflight <= *upper)
                .or_else(|| loads.first())
        } else {
            // The learner records inclusive upper bounds for each size band.
            loads
                .iter()
                .find(|l| inflight <= l.max_inflight)
                .or_else(|| loads.last())
        };
        let samples = load.map_or(&band.samples, |load| &load.samples);
        let total = load.map_or(band.observations, |load| load.observations);
        let hash = draw(self.seed, path, range, ordinal);
        let mut draw = hash % total;
        let sample = samples
            .iter()
            .find(|sample| {
                if draw < sample.4 {
                    true
                } else {
                    draw -= sample.4;
                    false
                }
            })
            .context("Invalid sample mass")?;
        // A single-chunk sample has no separate streaming rate. Extrapolate
        // only extra bytes at its observed whole-body rate, excluding headers.
        let transfer = if sample.5 == sample.3 {
            let body = u128::from(sample.1 + sample.2);
            u128::from(sample.2)
                + body * u128::from(bytes.saturating_sub(sample.3)) / u128::from(sample.3)
        } else {
            u128::from(sample.2) * u128::from(bytes.saturating_sub(sample.5))
                / u128::from(sample.3 - sample.5)
        };
        Ok(Timing {
            header_us: sample.0,
            load_band: load.map_or(0, |l| l.max_inflight),
            gap_us: sample.1,
            first_chunk_bytes: sample.5.min(bytes),
            transfer_us: u64::try_from(transfer)
                .context("Extrapolated transfer cost exceeds model limits")?,
        })
    }
}

pub(crate) fn draw(seed: u64, path: &str, range: &str, ordinal: u64) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in path
        .bytes()
        .chain([0])
        .chain(range.bytes())
        .chain(seed.to_le_bytes())
        .chain(ordinal.to_le_bytes())
    {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
    hash ^= hash >> 31;
    hash
}

fn validate_samples(samples: &[Sample], observations: u64) -> anyhow::Result<()> {
    let mass = samples.iter().try_fold(0u64, |sum, sample| {
        anyhow::ensure!(
            sample.3 > 0 && sample.4 > 0 && sample.5 <= sample.3,
            "Samples need positive byte size and probability mass"
        );
        anyhow::ensure!(
            [sample.0, sample.1, sample.2]
                .iter()
                .all(|value| *value <= 3_600_000_000),
            "Observed phase exceeds one hour"
        );
        sum.checked_add(sample.4)
            .context("Probability mass overflow")
    })?;
    anyhow::ensure!(
        !samples.is_empty() && observations == mass,
        "Empirical probability mass must match observations"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> anyhow::Result<Profile> {
        Ok(serde_json::from_value(serde_json::json!({
            "profile_version": 1, "seed": 42, "metadata_header_us": 100,
            "training": {}, "bands": [{"max_bytes": 1024, "observations": 3,
                "samples": [[10, 20, 30, 100, 2], [100, 200, 300, 100, 1]], "concurrency": []}]
        }))?)
    }

    #[test]
    fn integer_mass_preserves_joint_phases_and_byte_cost() -> anyhow::Result<()> {
        let profile = profile()?;
        profile.validate()?;
        let mut slow = 0;
        for ordinal in 0..1000 {
            let timing = profile.timing("file", "0..200", 200, 1, ordinal)?;
            assert_eq!(timing.gap_us, timing.header_us * 2);
            assert_eq!(timing.transfer_us, timing.header_us * 6);
            slow += usize::from(timing.header_us == 100);
            assert_eq!(timing, profile.timing("file", "0..200", 200, 1, ordinal)?);
        }
        assert!((250..420).contains(&slow));
        Ok(())
    }

    #[test]
    fn sparse_profiles_reuse_the_highest_available_lower_band() -> anyhow::Result<()> {
        let mut profile = profile()?;
        assert_eq!(profile.timing("k", "r", 100, 1, 0)?.load_band, 0);
        profile.bands[0].concurrency.push(Load {
            max_inflight: 64,
            observations: 1,
            samples: vec![Sample(500, 0, 0, 100, 1, 0)],
        });
        assert_eq!(profile.timing("k", "r", 100, 1, 0)?.load_band, 64);
        profile.bands[0].concurrency.insert(
            0,
            Load {
                max_inflight: 1,
                observations: 1,
                samples: vec![Sample(10, 0, 0, 100, 1, 0)],
            },
        );
        assert_eq!(profile.timing("k", "r", 100, 4, 0)?.load_band, 1);
        for inflight in [64, 65, 128] {
            let timing = profile.timing("k", "r", 100, inflight, 0)?;
            assert_eq!(timing.header_us, 500);
            assert_eq!(timing.load_band, 64);
        }
        Ok(())
    }

    #[test]
    fn moderate_load_does_not_draw_from_saturated_requests() -> anyhow::Result<()> {
        let mut profile = profile()?;
        profile.profile_version = 2;
        profile.bands[0].concurrency = [1, 8, 16, 24, 32, 64]
            .map(|upper| Load {
                max_inflight: upper,
                observations: 1,
                samples: vec![Sample(upper, 0, 0, 100, 1, 0)],
            })
            .to_vec();
        profile.validate()?;
        for (load, expected) in [
            (1, 1),
            (4, 8),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 24),
            (24, 24),
            (25, 32),
            (33, 64),
            (128, 64),
        ] {
            let timing = profile.timing("k", "r", 100, load, 0)?;
            assert_eq!(timing.header_us, expected);
            assert_eq!(timing.load_band, expected);
        }
        Ok(())
    }

    #[test]
    fn transfer_scaling_excludes_the_first_chunk() -> anyhow::Result<()> {
        let mut profile = profile()?;
        profile.bands[0].samples = vec![Sample(10, 20, 300, 400, 3, 100)];
        assert_eq!(profile.timing("k", "r", 200, 1, 0)?.transfer_us, 100);
        assert_eq!(profile.timing("k", "r", 50, 1, 0)?.transfer_us, 0);
        profile.bands[0].samples = vec![Sample(10, 20, 5, 100, 3, 100)];
        assert_eq!(profile.timing("k", "r", 100, 1, 0)?.transfer_us, 5);
        assert_eq!(profile.timing("k", "r", 300, 1, 0)?.transfer_us, 55);
        Ok(())
    }

    #[test]
    fn incomplete_or_overflowing_probability_mass_is_invalid() -> anyhow::Result<()> {
        let mut model = profile()?;
        model.bands[0].samples[0].4 = 0;
        assert!(model.validate().is_err());
        let mut model = profile()?;
        model.bands[0].observations = 4;
        assert!(model.validate().is_err());
        let mut model = profile()?;
        model.bands[0].samples[0].3 = 0;
        assert!(model.validate().is_err());
        Ok(())
    }
}
