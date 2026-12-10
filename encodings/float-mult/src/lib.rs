// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lossless floating-point multiplier split encoding (`vortex.float_mult`).
//!
//! A [`FloatMultArray`] splits IEEE-754 `f32` or `f64` values relative to a finite, nonzero
//! multiplier `base` into:
//! - `primary`: rounded integer multiples encoded in order-preserving unsigned integers (`u32` for
//!   `f32`, `u64` for `f64`), carrying the array's validity.
//! - `secondary` (optional): signed ULP adjustments with zero shifted to the unsigned midpoint
//!   (`1 << 31` for `u32`, `1 << 63` for `u64`), omitted when every adjustment is zero.

pub use array::FloatMult;
pub use array::FloatMultArray;
pub use array::FloatMultArrayExt;
pub use array::FloatMultArraySlotsExt;
pub use array::FloatMultData;
pub use array::FloatMultSlots;
pub use array::FloatMultSlotsView;
pub use estimate::estimate_float_mult_base;
pub use estimate::estimate_float_mult_constant_base;
pub use plugin::FloatMultMetadata;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

mod array;
mod estimate;
mod plugin;
mod rules;
mod slice;

#[cfg(test)]
mod tests;

/// Initialize the `FloatMult` encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(FloatMult, FloatMult);
    rules::register_parent_rules(session);
}
