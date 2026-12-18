// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Density thresholds for the portable shuffle kernels on NEON.

use super::Kernel;
use super::generic::compress_generic_8;
use super::generic::compress_generic_16;
use super::generic::compress_generic_32;
use super::generic::compress_generic_64;

/// Choose the widths and densities where a NEON shuffle beats scalar selection.
pub(super) fn select_kernel<T, const IN_PLACE: bool>(density: f64) -> Option<Kernel> {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return None;
    }

    match size_of::<T>() {
        1 if density >= 0.15 => Some(compress_generic_8::<IN_PLACE>),
        2 if density >= 0.15 => Some(compress_generic_16::<IN_PLACE>),
        4 if density >= 0.30 => Some(compress_generic_32::<IN_PLACE>),
        8 if (0.50..0.80).contains(&density) => Some(compress_generic_64::<IN_PLACE>),
        _ => None,
    }
}
