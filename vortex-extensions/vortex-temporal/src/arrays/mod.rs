// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed wrappers for temporal extension arrays.
//!
//! These wrappers expose temporal metadata alongside the underlying extension array storage.

mod temporal;
pub use temporal::TemporalArray;
pub use temporal::TemporalData;
