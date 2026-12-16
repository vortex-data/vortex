// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compatibility with binned 0.1.0-unstable.2. Replace this module with imports
//! from binned once spiraldb/binned#37 is released.

use binned::POW2_EBITS;
use binned::learn_bins_dp;
use binned::pow2_sym;

/// Strategy selected by `BinnedIntScheme` for encoding an integer column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-two bins for nonnegative values.
    Pow2,
    /// Learned contiguous bins with an explicit table.
    Explicit,
}

pub(super) struct BinStats {
    pub(super) counts: [u64; 256],
    pub(super) residual_bits: u64,
    pub(super) explicit_bins: usize,
}

impl BinStats {
    pub(super) fn pow2(values: impl IntoIterator<Item = u64>) -> Self {
        let mut counts = [0; 256];
        let mut residual_bits = 0;
        for value in values {
            let id = usize::from(pow2_sym(value));
            counts[id] += 1;
            residual_bits += u64::from(POW2_EBITS[id]);
        }
        Self {
            counts,
            residual_bits,
            explicit_bins: 0,
        }
    }

    pub(super) fn learned(
        sample: &mut [u64],
        total_values: usize,
        scratch: &mut [u64],
    ) -> Option<Self> {
        sample.sort_unstable();
        let min = *sample.first()?;
        let max = *sample.last()?;
        let training = if sample.len() <= scratch.len() {
            &mut *sample
        } else {
            if scratch.len() < 2 {
                return None;
            }
            let intervals = scratch.len() - 1;
            for (i, point) in scratch.iter_mut().enumerate() {
                *point = sample[i * (sample.len() - 1) / intervals];
            }
            scratch
        };
        let (lowers, widths) = learn_bins_dp(training, total_values, min, max);
        let mut counts = [0; 256];
        let mut residual_bits = 0;
        let mut start = 0;
        for (id, &width) in widths.iter().enumerate() {
            let end = match lowers.get(id + 1) {
                Some(&next) => start + sample[start..].partition_point(|&v| v < next),
                None => sample.len(),
            };
            counts[id] = (end - start) as u64;
            residual_bits += counts[id] * u64::from(width);
            start = end;
        }
        Some(Self {
            counts,
            residual_bits,
            explicit_bins: lowers.len(),
        })
    }

    /// Estimate the learned histogram without running the full partition search.
    /// Start at the encoder's candidate boundaries, then merge adjacent ranges.
    pub(super) fn estimate_learned(sample: &mut [u64], total_values: usize) -> Option<Self> {
        if sample.is_empty() {
            return None;
        }
        sample.sort_unstable();
        let mut edges = candidate_offsets(sample);
        let width = |l: usize, r: usize| u64::BITS - (sample[r - 1] - sample[l]).leading_zeros();

        // Compare costs in sample bits. The common log2(sample.len()) term cancels.
        let overhead = 80.0 * sample.len() as f64 / total_values.max(1) as f64;
        let cost = |l: usize, r: usize| {
            let count = (r - l) as f64;
            count * (f64::from(width(l, r)) - count.log2()) + overhead
        };
        let merge_cost = |w: &[usize]| cost(w[0], w[2]) - cost(w[0], w[1]) - cost(w[1], w[2]);
        let mut costs: Vec<_> = edges.windows(3).map(merge_cost).collect();
        while !costs.is_empty() {
            let best = costs.iter().copied().fold(f64::INFINITY, f64::min);
            if edges.len() <= MAX_DP_BINS + 1 && best >= 0.0 {
                break;
            }
            let i = costs.iter().position(|&c| c == best)?;
            edges.remove(i + 1);
            costs.remove(i);
            // Only the costs of the two neighbouring boundaries changed.
            if i > 0 {
                costs[i - 1] = merge_cost(&edges[i - 1..]);
            }
            if i < costs.len() {
                costs[i] = merge_cost(&edges[i..]);
            }
        }

        let mut counts = [0; 256];
        let mut residual_bits = 0;
        let mut explicit_bins = 0;
        for pair in edges.windows(2) {
            let (l, r) = (pair[0], pair[1]);
            // Reserve an ID for an unobserved gap, as the encoder does.
            if l > 0 && sample[l] - sample[l - 1] > 1 {
                explicit_bins += 1;
            }
            let count = (r - l) as u64;
            counts[explicit_bins] = count;
            residual_bits += count * u64::from(width(l, r));
            explicit_bins += 1;
        }
        Some(Self {
            counts,
            residual_bits,
            explicit_bins,
        })
    }
}

// Match the candidate budget in binned 0.1.0-unstable.2.
const MAX_DP_BINS: usize = 120;
const MAX_SPLITTERS: usize = 220;
const QUANTILES: usize = 160;

fn candidate_offsets(sample: &[u64]) -> Vec<usize> {
    let mut cuts: Vec<_> = (1..QUANTILES)
        .map(|i| sample[i * sample.len() / QUANTILES])
        .collect();
    let threshold = (sample.len() / 300).max(2);
    for run in sample.chunk_by(|a, b| a == b) {
        if run.len() >= threshold {
            cuts.push(run[0]);
            if let Some(end) = run[0].checked_add(1) {
                cuts.push(end);
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    let count = cuts.len().min(MAX_SPLITTERS);
    // Preserve the learner's rounding when thinning a long splitter list.
    let stride = cuts.len() as f64 / count as f64;
    let mut edges = Vec::with_capacity(count + 2);
    edges.push(0);
    let mut start = 0;
    for i in 0..count {
        let cut = cuts[(i as f64 * stride) as usize];
        let len = sample[start..].partition_point(|&v| v < cut);
        if len > 0 {
            start += len;
            edges.push(start);
        }
    }
    if start < sample.len() {
        edges.push(sample.len());
    }
    edges
}
