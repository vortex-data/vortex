// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Density thresholds for the portable shuffle kernels on NEON.

use super::Kernel;
use super::generic;

/// Choose the widths and densities where a NEON shuffle beats scalar selection.
pub(super) fn select_kernel<T, const IN_PLACE: bool>(density: f64) -> Option<Kernel> {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return None;
    }

    match size_of::<T>() {
        1 if density >= 0.15 => Some(generic::compress::<1, IN_PLACE>),
        2 if density >= 0.15 => Some(generic::compress::<2, IN_PLACE>),
        4 if density >= 0.30 => Some(generic::compress::<4, IN_PLACE>),
        8 if (0.50..0.80).contains(&density) => Some(generic::compress::<8, IN_PLACE>),
        _ => None,
    }
}
