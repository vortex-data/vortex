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
}
