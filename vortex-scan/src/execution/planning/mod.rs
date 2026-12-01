// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Composable scan planning through explicit IO and CPU state machines.
//!
//! Steps and morsels are `Send` and move between threads with the worker that owns them;
//! stage-specific phases remain private to those implementations. A scan's work is data: ranges
//! of units of a [`UnitPlan`](unit::UnitPlan), whose steps exist only once a worker claims them.

pub mod morsel;
pub mod next;
pub mod step;
pub mod unit;
pub(crate) mod work;
pub(crate) mod worker;

#[cfg(test)]
pub(crate) mod tests;
