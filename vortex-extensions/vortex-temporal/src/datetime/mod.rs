// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Datetime extension DTypes, compatible with Apache Arrow.
//!
//! This module owns temporal metadata types and their shared count, unit, and rounding logic.

mod counts;
pub use counts::map_counts;

mod date;
pub use date::*;

mod duration;
pub use duration::*;

mod matcher;
pub use matcher::*;

mod rounding;
pub use rounding::*;

mod time;
pub use time::*;

mod timestamp;
pub use timestamp::*;

mod unit;
pub use unit::*;

#[cfg(test)]
mod tests;
