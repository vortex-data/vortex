// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stable filtering with packed, least-significant-bit-first masks.

#[path = "embedded.rs"]
mod backend;

pub use backend::FilterElement;
pub use backend::FilterPlan;
#[cfg(any(test, feature = "_test-harness"))]
pub use backend::FilterScratch;

// Keep the supported payloads identical for both backends.
impl FilterElement for u8 {}
impl FilterElement for i8 {}
impl FilterElement for u16 {}
impl FilterElement for i16 {}
impl FilterElement for u32 {}
impl FilterElement for i32 {}
impl FilterElement for u64 {}
impl FilterElement for i64 {}
impl FilterElement for f32 {}
impl FilterElement for f64 {}
impl FilterElement for i128 {}
impl FilterElement for vortex::dtype::i256 {}

#[cfg(test)]
mod tests;
