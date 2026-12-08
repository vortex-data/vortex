// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stable selection from packed, least-significant-bit-first masks.

#[cfg_attr(feature = "_test-native-select", path = "native.rs")]
mod backend;

pub use backend::SelectPlan;
pub use backend::SelectScratch;

#[cfg(test)]
mod tests;
